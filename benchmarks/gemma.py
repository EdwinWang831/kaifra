"""Compare offline Gemma 3 batches. Run each engine in its own environment."""

import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from statistics import median


def inputs(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = []
    for subject in ("English", "Greek", "Dutch", "Italian"):
        lines = [
            f"Section {i} introduces {subject} words and phrases for lesson {i + 1}."
            for i in range(1, 80)
        ]
        text = "\n".join([*lines, "Section 80 introduces"])
        tokens = tokenizer.encode(text, add_special_tokens=False)
        prompts.append([tokenizer.bos_token_id, *tokens[-511:]])
    if any(len(row) != 512 for row in prompts):
        raise ValueError("Expected four 512-token inputs")
    return prompts


def load_engine(args, stack):
    if args.engine == "kaifra":
        from kaifra import ServiceConfig, open_engine

        config = ServiceConfig(
            args.model,
            backend="native",
            device="cuda",
            dtype="bfloat16",
            max_requests=4,
            capacity=2048,
            prefill_chunk=2048,
            cuda_graph=args.cuda_graph,
        )
        engine = stack.enter_context(open_engine(config))

        def generate(ids):
            outputs = engine.generate(ids, max_tokens=32)
            return [list(row.token_ids) for row in outputs]

    elif args.engine == "vllm":
        from vllm import LLM, SamplingParams

        # Capture decode only. Keep compiler optimizations off in both runs.
        options = {}
        if args.cuda_graph:
            options["compilation_config"] = {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4],
            }
        engine = LLM(
            model=str(args.model),
            dtype="bfloat16",
            max_model_len=2048,
            enable_prefix_caching=False,
            enforce_eager=not args.cuda_graph,
            max_num_batched_tokens=2048,
            max_num_seqs=4,
            kv_cache_memory_bytes=512 * 2**20,
            gpu_memory_utilization=0.25,
            generation_config="vllm",
            **options,
        )
        params = SamplingParams(temperature=0.0, max_tokens=32)

        def generate(ids):
            prompts = [{"prompt_token_ids": row} for row in ids]
            outputs = engine.generate(prompts, params, use_tqdm=False)
            return [list(row.outputs[0].token_ids) for row in outputs]

    else:
        import sglang as sgl

        engine = sgl.Engine(
            model_path=str(args.model),
            dtype="bfloat16",
            context_length=2048,
            max_running_requests=4,
            max_prefill_tokens=2048,
            chunked_prefill_size=2048,
            disable_cuda_graph=not args.cuda_graph,
            cuda_graph_backend_prefill="disabled",
            disable_radix_cache=True,
            mem_fraction_static=0.25,
            max_total_tokens=8192,
        )
        stack.callback(engine.shutdown)

        def generate(ids):
            outputs = engine.generate(
                input_ids=ids,
                sampling_params={"temperature": 0.0, "max_new_tokens": 32},
            )
            return [list(row["output_ids"]) for row in outputs]

    return generate


def measure(generate, batch):
    for _ in range(2):
        generate([row.copy() for row in batch])
    samples = []
    for _ in range(5):
        rows = [row.copy() for row in batch]
        start = time.perf_counter()
        tokens = generate(rows)
        elapsed = (time.perf_counter() - start) * 1000
        if len(tokens) != len(batch) or any(len(row) != 32 for row in tokens):
            raise ValueError(
                "Early stop or missing output, expected 32 tokens per request"
            )
        samples.append({"tokens": tokens, "ms": elapsed})
    return {
        "batch": len(batch),
        "median_ms": median(sample["ms"] for sample in samples),
        "samples": samples,
    }


def compare(paths, repeat=None):
    groups = []
    for files in (paths, repeat):
        if not files:
            continue
        rows = [json.loads(p.read_text()) for p in files]
        group = {r["engine"]: r for r in rows}
        if set(group) != {"kaifra", "sglang", "vllm"}:
            raise ValueError("Provide one report per engine in each round")
        groups.append(group)
    reports = [r for group in groups for r in group.values()]
    for field in ("inputs_sha256", "model_weights_sha256", "cuda_graph", "torch"):
        if len({r[field] for r in reports}) != 1:
            raise ValueError(f"Different {field} across reports")
    for name in groups[0]:
        if len({(g[name]["version"], g[name]["transformers"]) for g in groups}) != 1:
            raise ValueError(f"Different software versions across {name} rounds")
    summaries = []
    for i, size in enumerate((1, 4)):
        expected = reports[0]["runs"][i]["samples"][0]["tokens"]
        if len(expected) != size or any(len(row) != 32 for row in expected):
            raise ValueError("Expected exactly 32 tokens per request")
        for report in reports:
            run = report["runs"][i]
            if run["batch"] != size or len(run["samples"]) != 5:
                raise ValueError("Unexpected batch or run count")
            if any(s["tokens"] != expected for s in run["samples"]):
                raise ValueError(f"Output tokens differ at batch size {size}")
        for name in groups[0]:
            times = [s["ms"] for g in groups for s in g[name]["runs"][i]["samples"]]
            if any(not math.isfinite(t) or t <= 0 for t in times):
                raise ValueError("Expected positive finite timings")
            ms = median(times)
            summaries.append(
                f"{name:7}  batch {size}  n={len(times)}  {ms:.2f} ms  {32000 * size / ms:.1f} output tokens/s"
            )
    print("\n".join(summaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("engine", choices=("kaifra", "vllm", "sglang"))
    run.add_argument("model", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--cuda-graph", action="store_true")
    comparison = commands.add_parser("compare")
    comparison.add_argument("reports", type=Path, nargs=3)
    comparison.add_argument("--repeat", type=Path, nargs=3)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.reports, args.repeat)
        return

    prompts = inputs(args.model)
    with (args.model / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    with ExitStack() as stack:
        generate = load_engine(args, stack)
        report = {
            "engine": args.engine,
            "version": version(args.engine),
            "torch": version("torch"),
            "transformers": version("transformers"),
            "inputs_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "model_weights_sha256": digest,
            "cuda_graph": args.cuda_graph,
            "runs": [measure(generate, prompts[:n]) for n in (1, 4)],
        }
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
