"""Measure synchronous execution with pretokenized, step-scheduled requests."""

import hashlib
import json
import platform
import time
from statistics import median

from .scheduler import KVCapacityError
from .text import open_engine


class _Arrivals:
    """FIFO admission with a reproducible schedule independent of device speed."""

    def __init__(self, inputs, max_tokens, arrival_steps):
        self.inputs = inputs
        self.max_tokens = max_tokens
        self.requests = [
            {"arrival_step": step, "token_ids": [], "kv_blocked": False}
            for step in arrival_steps
        ]
        self.arrived = self.admitted = self.peak_queue = self.peak_active = 0
        self.blocked_at = None

    def admit(self, engine, step, started):
        active, revision = engine.admission_state
        if not active:
            # Empty steps are logical offsets, not artificial sleep time.
            step = max(step, self.requests[self.admitted]["arrival_step"])
        now = (time.perf_counter() - started) * 1000 if step else 0.0
        while self.arrived < len(self.inputs):
            request = self.requests[self.arrived]
            if request["arrival_step"] > step:
                break
            request["arrival_ms"] = now
            self.arrived += 1

        while (
            self.admitted < self.arrived
            and active < engine.bridge.max_requests
            and self.blocked_at != (active, revision)
        ):
            i = self.admitted
            request = self.requests[i]
            before = time.perf_counter()
            try:
                engine.submit_tokens(str(i), self.inputs[i], max_tokens=self.max_tokens)
            except KVCapacityError:
                self.blocked_at = active, revision
                request["kv_blocked"] = True
                break
            request["admitted_step"] = step
            request["queue_ms"] = (before - started) * 1000 - request["arrival_ms"]
            self.blocked_at = None
            active += 1
            self.admitted += 1
        self.peak_active = max(self.peak_active, active)
        self.peak_queue = max(self.peak_queue, self.arrived - self.admitted)
        return step


def _measure(engine, inputs, max_tokens, arrival_steps):
    import torch

    bridge = engine.bridge
    cuda = engine.capabilities["device"] == "cuda"
    bridge.backend.synchronize()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    phases = {
        name: {
            "steps": 0,
            "elapsed_ms": 0.0,
            "prompt_tokens": 0,
            "computed_prompt_tokens": 0,
            "output_tokens": 0,
        }
        for name in ("prefill", "mixed", "decode")
    }
    cache = getattr(bridge.backend, "prefix_cache", None)
    previous_hidden = cache.hidden_hits if cache else 0
    previous_shared = getattr(bridge.backend, "shared_prompt_tokens", 0)
    chunks, chunk_steps, computed_chunks = [], [], []
    arrivals = _Arrivals(inputs, max_tokens, arrival_steps)
    attention = getattr(bridge.backend, "attention", None)
    peak_kv = getattr(attention, "pool_bytes", None)
    step = 0
    started = time.perf_counter()
    while arrivals.admitted < len(inputs) or engine.active_requests:
        if arrivals.admitted < len(inputs):
            step = arrivals.admit(engine, step, started)
        # Time the same fenced prepare/execute/publish boundary as the worker.
        before = time.perf_counter()
        plan = bridge.prepare()
        bridge.execute(plan)
        if peak_kv is not None:
            peak_kv = max(peak_kv, attention.pool_bytes)
        events = engine.finish_plan(plan)
        now = time.perf_counter()
        elapsed = (now - started) * 1000
        prompts = [row for row in plan.rows if row.prompt]
        if prompts:
            chunk_steps.append(step)
            chunks.append(
                [
                    [int(row.handle.request_id), row.position, len(row.token_ids)]
                    for row in prompts
                ]
            )
            phase = phases["prefill" if len(prompts) == len(plan.rows) else "mixed"]
            scheduled = sum(len(row.token_ids) for row in prompts)
            shared = getattr(bridge.backend, "shared_prompt_tokens", 0)
            phase["prompt_tokens"] += scheduled
            hidden = cache.hidden_hits if cache else 0
            computed = (
                scheduled - (shared - previous_shared) - (hidden - previous_hidden)
            )
            computed_chunks.append(computed)
            phase["computed_prompt_tokens"] += computed
            previous_shared, previous_hidden = shared, hidden
        else:
            phase = phases["decode"]
        phase["steps"] += 1
        phase["elapsed_ms"] += (now - before) * 1000
        for event in events:
            request = arrivals.requests[int(event.handle.request_id)]
            latency = elapsed - request["arrival_ms"]
            if event.token_ids:
                request.setdefault("ttft_ms", latency)
                request["token_ids"].extend(event.token_ids)
                phase["output_tokens"] += len(event.token_ids)
            if event.finish_reason:
                request.update(finish_reason=event.finish_reason, latency_ms=latency)
        step += 1

    for name, phase in phases.items():
        if name != "mixed":
            tokens = phase["prompt_tokens" if name == "prefill" else "output_tokens"]
            ms = phase["elapsed_ms"]
            phase["tokens_per_second"] = tokens * 1000 / ms if ms else None
            if name == "prefill":
                phase["computed_tokens_per_second"] = (
                    phase["computed_prompt_tokens"] * 1000 / ms if ms else None
                )
    total = sum(len(req["token_ids"]) for req in arrivals.requests)
    metrics = getattr(bridge.backend, "metrics", None)
    return {
        "cohort_ms": elapsed,
        "output_tokens_per_second": total * 1000 / elapsed,
        "phases": phases,
        "peak_active_requests": arrivals.peak_active,
        "peak_queued_requests": arrivals.peak_queue,
        "peak_kv_bytes_at_step_boundary": peak_kv,
        "prefill_steps": chunk_steps,
        "prefill_chunks": chunks,
        "prefill_computed_tokens": computed_chunks,
        "requests": arrivals.requests,
        "backend_metrics": metrics() if metrics is not None else {},
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if cuda
        else None,
    }


def benchmark(
    config, prompts, *, max_tokens, runs, warmup, raw=False, arrival_steps=None
):
    """Benchmark greedy text generation. Keep loading and tokenization out of TTFT."""
    import torch
    import transformers

    if not prompts or max_tokens < 1 or runs < 1 or warmup < 0:
        raise ValueError(
            "benchmark requires prompts, positive max_tokens and runs, and nonnegative warmup"
        )
    if arrival_steps is None:
        arrival_steps = [0] * len(prompts)
    if (
        len(arrival_steps) != len(prompts)
        or any(type(step) is not int for step in arrival_steps)
        or arrival_steps[0] != 0
        or any(a > b for a, b in zip(arrival_steps, arrival_steps[1:]))
    ):
        raise ValueError(
            "--arrival-steps requires one step per prompt in nondecreasing order, starting at 0"
        )
    started = time.perf_counter()
    with open_engine(config) as engine:
        engine.bridge.backend.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
        inputs = [
            engine.encode_prompt(prompt)
            if raw
            else engine.encode_chat(
                [{"role": "user", "content": prompt}],
            )
            for prompt in prompts
        ]
        for _ in range(warmup):
            _measure(engine, inputs, max_tokens, arrival_steps)
        samples = [
            _measure(engine, inputs, max_tokens, arrival_steps) for _ in range(runs)
        ]

    def output(sample):
        return [(r["finish_reason"], r["token_ids"]) for r in sample["requests"]]

    first = output(samples[0])
    return {
        "checkpoint": config.checkpoint.name,
        "input_format": "raw" if raw else "chat",
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
            "cuda_device": torch.cuda.get_device_name()
            if config.device == "cuda"
            else None,
        },
        "capabilities": engine.capabilities,
        "load_ms": load_ms,
        "prefill_chunk": config.prefill_chunk,
        "arrival_steps": list(arrival_steps),
        "max_tokens": max_tokens,
        "warmup": warmup,
        "inputs": [
            {
                "prompt_tokens": len(ids),
                "token_ids_sha256": hashlib.sha256(
                    json.dumps(ids).encode()
                ).hexdigest(),
            }
            for ids in inputs
        ],
        "identical_outputs": (
            all(output(s) == first for s in samples[1:]) if runs > 1 else None
        ),
        "median_cohort_ms": median(s["cohort_ms"] for s in samples),
        "median_ttft_ms": median(r["ttft_ms"] for s in samples for r in s["requests"]),
        "median_queue_ms": median(
            r["queue_ms"] for s in samples for r in s["requests"]
        ),
        "median_output_tokens_per_second": median(
            s["output_tokens_per_second"] for s in samples
        ),
        "runs": samples,
    }
