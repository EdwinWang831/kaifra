"""DeepInfer extension lifecycle and adapter for its single-rank C++ scheduler."""

import os
import sys
import time
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace

from .dispatch import BridgeError, Plan, WorkRow, _BatchScheduler


def extension_file(directory):
    return next(
        (
            p
            for suffix in EXTENSION_SUFFIXES
            if (p := directory / ("_C" + suffix)).is_file()
        ),
        None,
    )


class NativeScheduler:
    # The native module caches process-wide settings and uses the default group.
    _process_lock = Lock()

    def __init__(self, source, extension_dir=None):
        self.source = Path(source).resolve()
        self.extension_dir = Path(extension_dir or self.source / "deepinfer").resolve()
        self._temporary = None
        self._owns_group = False
        self._owns_context = False
        self._worker_thread = None
        self._environment = {}
        self.opened = False

    def open(self):
        if not self._process_lock.acquire(blocking=False):
            raise RuntimeError(
                "another Kaifra native scheduler is active in this process"
            )
        self._owns_context = True
        try:
            binary = extension_file(self.extension_dir)
            if binary is None:
                raise ValueError(
                    "DeepInfer extension for this Python was not found in "
                    + str(self.extension_dir)
                )
            settings = {
                "DEEPINFER_USE_NEXTN_DECODE": "0",
                "DEEPINFER_ACCELERATOR": "nvidia",
            }
            if "deepinfer._C" in sys.modules and any(
                os.environ.get(key) not in (None, value)
                for key, value in settings.items()
            ):
                raise RuntimeError(
                    "the loaded DeepInfer extension has incompatible settings"
                )
            self._environment = {key: os.environ.get(key) for key in settings}
            os.environ.update(settings)

            import torch
            import torch.distributed as dist

            self.torch, self.dist = torch, dist
            sys.path.insert(0, str(self.source))
            try:
                import deepinfer

                if (
                    Path(deepinfer.__file__).resolve().parent
                    != self.source / "deepinfer"
                ):
                    raise ValueError("a different DeepInfer source is already loaded")
                path = str(self.extension_dir)
                deepinfer.__path__.insert(0, path)
                try:
                    import deepinfer._C as extension
                    from deepinfer._C import engine
                    from deepinfer.environ import envs
                    from deepinfer.sampling_params import SamplingParams
                finally:
                    deepinfer.__path__.remove(path)
            finally:
                sys.path.remove(str(self.source))
            if Path(extension.__file__).resolve() != binary.resolve():
                raise ValueError("a different DeepInfer extension is already loaded")
            if (
                envs.DEEPINFER_USE_NEXTN_DECODE != 0
                or envs.DEEPINFER_ACCELERATOR != "nvidia"
            ):
                raise RuntimeError(
                    "DeepInfer cached incompatible accelerator or decoding settings"
                )
            self.core, self.sampling_class = engine, SamplingParams
            if not dist.is_initialized():
                self._temporary = TemporaryDirectory(prefix="kaifra-gloo-")
                dist.init_process_group(
                    "gloo",
                    init_method=Path(self._temporary.name, "init").as_uri(),
                    rank=0,
                    world_size=1,
                )
                self._owns_group = True
            elif dist.get_world_size() != 1 or dist.get_backend() != "gloo":
                raise ValueError("Kaifra requires a single-rank Gloo process group")
            self.group = dist.group.WORLD
            self.metadata = {
                "backend": "gloo",
                "world_size": 1,
                "owns_process_group": self._owns_group,
            }
            self.opened = True
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            raise RuntimeError("native scheduler is still owned by a live worker")
        if not self._owns_context:
            return
        if self._owns_group:
            self.dist.destroy_process_group()
            self._owns_group = False
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        for key, value in self._environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._environment.clear()
        self.opened = self._owns_context = False
        self._process_lock.release()

    def bind_worker(self, thread):
        previous = self._worker_thread
        if not self.opened or (
            previous is not None and previous.is_alive() and previous is not thread
        ):
            raise RuntimeError("native scheduler cannot change its active worker")
        self._worker_thread = thread

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()


class SchedulerBridge(_BatchScheduler):
    def __init__(
        self,
        core,
        torch,
        group,
        sampling_class,
        backend,
        *,
        vocab_size,
        eos_ids,
        capacity=128,
        max_requests=2,
        token_budget=32,
    ):
        if group.size() != 1:
            raise ValueError("the scheduler requires a single-rank group")
        if os.environ.get("DEEPINFER_USE_NEXTN_DECODE") != "0":
            raise BridgeError("the scheduler requires target-only decoding")
        self.core, self.torch, self.sampling_class = core, torch, sampling_class
        super().__init__(
            backend,
            vocab_size=vocab_size,
            eos_ids=eos_ids,
            capacity=capacity,
            max_requests=max_requests,
            token_budget=token_budget,
        )
        self.sequence_id = 0
        # DeepInfer stops allocating above a 90% watermark. Reserve logical
        # blocks for every admitted context, including chunked prompts.
        accounted_blocks = 1 + max_requests * ((capacity + 15) // 16 + 2)
        self.block_count = (10 * accounted_blocks + 8) // 9
        self.blocks = core.BlockManager(self.block_count)
        self.pool = core.SequenceMetadataPool()
        config = SimpleNamespace(
            max_model_len=capacity,
            runtime_max_model_len=capacity,
            max_num_batched_tokens=token_budget,
            max_num_seqs=max_requests,
            stop_preempted_request=True,
            chunked_prefill=True,
            engine_type=0,
            prefill_attempt_interval=1,
            prefill_any_attempt_interval=1,
        )
        self.native = core.Scheduler(
            16,
            self.blocks,
            None,
            min(self.eos_ids),
            group,
            config,
            0,
            0,
            capacity * max_requests,
            None,
            [],
            1,
            vocab_size,
            False,
        )

    def _terminal(self, seq):
        return seq.status not in (
            self.core.SequenceStatus.WAITING,
            self.core.SequenceStatus.RUNNING,
            self.core.SequenceStatus.SWAPPED,
        )

    def add(self, request_id, prompt_ids, max_tokens, *, sampler=None):
        import numpy as np

        handle, ids = self._new_request(request_id, prompt_ids, max_tokens)
        self.sequence_id += 1
        # DeepInfer commits one already sampled token. Its own sampling
        # configuration stays greedy even when the model backend samples.
        params = self.sampling_class(
            temperature=0,
            max_tokens=max_tokens,
            ignore_eos=False,
            eos_id=min(self.eos_ids),
            seq_seed=0,
        )
        prompt = np.asarray(ids, dtype=np.int32)
        seq = self.core.Sequence(
            self.sequence_id,
            prompt,
            prompt,
            None,
            16,
            request_id,
            "kaifra",
            params,
            time.time() * 1000,
            None,
        )
        state = self._create_state(handle, sampler, ids, max_tokens)
        try:
            self.native.add_sequence(seq)
        except Exception:
            # Admission may have partly changed native accounting. Never reuse
            # this scheduler after a failed native call, even before dispatch.
            self.poisoned = True
            self.backend.release(handle, state)
            raise
        self.requests[request_id] = dict(
            handle=handle, seq=seq, state=state, cancelled=False, prompt_ids=ids
        )
        self.slots[handle.slot] = handle
        return handle

    def cancel(self, handle):
        self._ready()
        entry = self._entry(handle)
        if self._terminal(entry["seq"]):
            raise BridgeError("request already terminal")
        entry["cancelled"] = True
        self.native.abort_sequence([handle.request_id])
        # A prepared prompt is no longer in native waiting/running queues.
        entry["seq"].status = self.core.SequenceStatus.FINISHED_ABORTED

    def _retire(self, *, stopped=None):
        if stopped is not None:
            self._entry(stopped)[
                "seq"
            ].status = self.core.SequenceStatus.FINISHED_STOPPED
        leased = {r.handle for r in self.pending.rows} if self.pending else set()
        for request_id, entry in list(self.requests.items()):
            if not self._terminal(entry["seq"]) or entry["handle"] in leased:
                continue
            seq = entry["seq"]
            handle = entry["handle"]
            # Materialize the native history only once, at retirement. The
            # runtime checks the generated prefix against its published events.
            tokens = seq.data.get_token_ids()
            prompt = entry["prompt_ids"]
            if tuple(tokens[: len(prompt)]) != prompt:
                self.poisoned = True
                raise BridgeError("native prompt prefix changed")
            self.completed[handle] = dict(
                token_ids=tokens[len(prompt) :],
                processed_position=seq.num_cached_tokens,
                status=str(seq.status),
                cancelled=entry["cancelled"],
            )
            self.native.free_seq(seq)
            self.backend.release(handle, entry["state"])
            self.slots[handle.slot] = None
            del self.requests[request_id]

    def prepare(self):
        self._ready()
        if self.pending is not None:
            raise BridgeError("previous plan not completed")
        self._retire()
        try:
            metadata, output = self.native.schedule(self.pool)
        except BaseException:
            self.poisoned = True
            raise
        if any(
            getattr(output, name).size
            for name in ("clone_states", "clone_blocks", "zero_states")
        ):
            self.poisoned = True
            raise BridgeError("unsupported native cache clone/zero operation")
        rows = []
        for meta, seq in zip(metadata, output.scheduled_seqs, strict=True):
            entry = self.requests[meta.request_id]
            start = seq.num_cached_tokens
            row = self._work_row(meta, seq, entry)
            if self.backend.position(entry["state"]) != start:
                self.poisoned = True
                raise BridgeError("native/device committed position mismatch")
            rows.append(row)
        self.serial += 1
        plan = Plan(self.owner, self.serial, tuple(rows), metadata, output)
        self.pending = plan
        return plan

    def _work_row(self, meta, seq, entry):
        start = seq.num_cached_tokens
        end = start + meta.seqlen_q
        prompt = entry["prompt_ids"]
        data = seq.data
        # Target-only decode always consumes the one committed token beyond
        # the KV cursor. get_token_ids() would copy the whole context per row.
        if meta.is_prompt:
            valid = (
                0 <= start < end <= len(prompt)
                and data.get_len() == len(prompt)
                and meta.is_last_prompt_chunk == (end == len(prompt))
            )
        else:
            valid = (
                start >= len(prompt) and meta.seqlen_q == 1 and data.get_len() == end
            )
        if not valid or meta.seqlen_k != end:
            self.poisoned = True
            raise BridgeError("native token/position metadata mismatch")
        ids = prompt[start:end] if meta.is_prompt else (data.get_last_token_id(),)
        return WorkRow(
            entry["handle"], start, ids, meta.is_prompt, meta.is_last_prompt_chunk
        )

    def progress(self, handle):
        entry = self._entry(handle)
        seq = entry["seq"]
        count = seq.data.get_len() - len(entry["prompt_ids"])
        token = seq.data.get_last_token_id() if count else None
        return count, token, seq.num_cached_tokens

    def complete(self, plan):
        self._plan(plan)
        if not plan.executed:
            raise BridgeError("backend fence not completed")
        try:
            accepted = self.torch.empty(0, dtype=self.torch.int32, device="cpu")
            tokens = self.torch.tensor(
                plan.predictions, dtype=self.torch.int32, device="cpu"
            )
            _, pushed = self.native.process_outputs(
                plan.native_output, accepted, tokens, None
            )
            pushed = list(map(int, pushed))
            for row, count in zip(plan.rows, pushed, strict=True):
                entry = self._entry(row.handle)
                seq = entry["seq"]
                before = len(entry["prompt_ids"]) if row.prompt else row.position + 1
                if count not in (0, 1) or seq.data.get_len() != before + count:
                    raise BridgeError("target-only native publication count differs")
                if count and row.prompt and not row.last_prompt_chunk:
                    raise BridgeError(
                        "native scheduler published an intermediate prompt token"
                    )
                if entry["cancelled"]:
                    if count != 0:
                        raise BridgeError("cancelled request published output")
                else:
                    if seq.num_cached_tokens != self.backend.position(entry["state"]):
                        raise BridgeError(
                            "native/device position diverged at completion"
                        )
                    if count and seq.data.get_last_token_id() in self.eos_ids:
                        seq.status = self.core.SequenceStatus.FINISHED_STOPPED
            self.pool.release(plan.metadata)
            self.pending = None
            self._retire()
            return pushed
        except Exception:
            self.poisoned = True
            raise

    def drain(self, max_steps=2048):
        for _ in range(max_steps):
            if not self.requests and not self.native.has_unfinished_seqs():
                return
            self.step()
        raise BridgeError("scheduler made no bounded progress")

    def close(self):
        self._ready()
        if self.pending is not None:
            raise BridgeError("cannot close with an unfinished plan")
        for entry in list(self.requests.values()):
            if not self._terminal(entry["seq"]):
                self.cancel(entry["handle"])
        self.drain()
        if self.blocks.get_num_free_blocks() != self.block_count - 1:
            raise BridgeError("native logical blocks leaked")
        self.closed = True
