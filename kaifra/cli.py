"""Check, run, benchmark or serve a local text checkpoint."""

import argparse
import json
from pathlib import Path

from .config import (
    ATTENTION_IMPLS,
    DEVICES,
    DTYPES,
    EXECUTION_BACKENDS,
    KV_LAYOUTS,
    PREFILL_BUDGETS,
    ServiceConfig,
    inspect_checkpoint,
)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kaifra", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="local Gemma 3 text, Qwen2/Qwen3, Llama or Mistral checkpoint directory",
    )
    paths.add_argument(
        "--scheduler",
        choices=["auto", "kaifra", "deepinfer"],
        default="auto",
        help="auto uses Kaifra unless --deepinfer-source is supplied",
    )
    paths.add_argument(
        "--deepinfer-source",
        type=Path,
        help="root of the optional DeepInfer checkout",
    )
    paths.add_argument(
        "--deepinfer-extension",
        type=Path,
        help="directory containing the compiled _C module (defaults to the checkout's deepinfer directory)",
    )
    commands.add_parser(
        "doctor", parents=[paths], help="check checkpoint and native extension files"
    )
    runtime = argparse.ArgumentParser(add_help=False, parents=[paths])
    runtime.add_argument("--device", choices=DEVICES, default="cuda")
    runtime.add_argument(
        "--dtype",
        choices=DTYPES,
        default="auto",
        help="model and KV precision (auto follows the checkpoint)",
    )
    runtime.add_argument(
        "--backend",
        choices=EXECUTION_BACKENDS,
        default="auto",
        help=(
            "native batches dense Qwen2/Qwen3, Llama, Mistral and Gemma 3 text. "
            "auto keeps Gemma on transformers and uses native for the other families."
        ),
    )
    runtime.add_argument(
        "--attention",
        dest="attention_impl",
        choices=ATTENTION_IMPLS,
        default="auto",
        help="metal decodes directly from a bounded paged KV cache on MPS",
    )
    runtime.add_argument(
        "--kv-layout",
        choices=KV_LAYOUTS,
        default="static",
        help="grouped separates length classes; paged supports live copy-on-write prefixes",
    )
    runtime.add_argument(
        "--kv-cache-mib",
        type=int,
        help="limit resident paged KV storage in MiB, excluding model and workspace",
    )
    runtime.add_argument(
        "--share-prefill",
        action="store_true",
        help="compute identical prompt chunks once per native batch",
    )
    runtime.add_argument(
        "--prefill-budget",
        choices=PREFILL_BUDGETS,
        default="scheduled",
        help="count scheduled tokens or charge shared prefill only once (requires --share-prefill)",
    )
    runtime.add_argument(
        "--prefix-cache",
        action="store_true",
        help="reuse exact token prefixes with the Kaifra scheduler and native KV storage",
    )
    runtime.add_argument(
        "--metal-kernels",
        action="store_true",
        help="use native MPS kernels for RoPE, Gemma normalization and supported Llama projections",
    )
    runtime.add_argument(
        "--cuda-graph",
        action="store_true",
        help="reuse CUDA graphs for native decode and retain KV buffers between requests",
    )
    runtime.add_argument(
        "--capacity",
        type=int,
        default=2048,
        help="maximum prompt plus output tokens per request",
    )
    runtime.add_argument(
        "--prefill-chunk",
        type=int,
        default=128,
        help="prompt token budget per scheduler step",
    )
    serve = commands.add_parser(
        "serve", parents=[runtime], help="start the loopback inference server"
    )
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--model",
        help="HTTP model identifier (defaults to the model family name)",
    )
    serve.add_argument(
        "--max-requests", type=int, default=2, help="maximum running requests (1..64)"
    )
    serve.add_argument(
        "--queue-size", type=int, default=4, help="additional pending request capacity"
    )
    serve.add_argument(
        "--admission-timeout",
        type=float,
        default=30,
        help="seconds to wait for a running slot",
    )
    offline = argparse.ArgumentParser(add_help=False, parents=[runtime])
    offline.add_argument(
        "--max-requests",
        type=int,
        help="concurrency cap (default one slot per prompt, up to 64)",
    )
    offline.add_argument(
        "--raw", action="store_true", help="skip chat template rendering"
    )
    offline.add_argument("--max-tokens", type=int, default=32)
    generate = commands.add_parser(
        "generate",
        parents=[offline],
        help="generate local text without starting a server",
    )
    generate.add_argument(
        "--prompt",
        action="append",
        required=True,
        help="one prompt per request (repeatable)",
    )
    generate.add_argument("--temperature", type=float, default=0)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--top-k", type=int)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--stop", action="append", help="stop string (up to four)")
    generate.add_argument(
        "--json",
        action="store_true",
        help="include token IDs, counts and finish reasons",
    )
    bench = commands.add_parser(
        "bench", parents=[offline], help="measure synchronous inference and print JSON"
    )
    bench.add_argument(
        "--prompt",
        action="append",
        help="one prompt per request (repeatable)",
    )
    bench.add_argument(
        "--arrival-steps",
        help="comma-separated step numbers, one per prompt (default all arrive at 0)",
    )
    bench.add_argument("--warmup", type=int, default=1, help="unmeasured cohorts")
    bench.add_argument("--runs", type=int, default=3, help="measured cohorts")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if (mib := args.pop("kv_cache_mib", None)) is not None:
        args["kv_cache_bytes"] = mib * 1024 * 1024
    if command in ("generate", "bench"):
        raw = args.pop("raw")
        prompts = args.pop("prompt") or ["Count from 1 to 100, one number per line."]
        limit = args.pop("max_tokens")
        if limit < 1:
            parser.error("--max-tokens must be positive")
        if args["max_requests"] is None:
            args["max_requests"] = min(len(prompts), 64)
    if command == "generate":
        as_json = args.pop("json")
        sampling = {
            key: args.pop(key)
            for key in ("temperature", "top_p", "top_k", "seed", "stop")
        }
    if command == "bench":
        arrivals = args.pop("arrival_steps")
        if arrivals is not None:
            try:
                arrivals = [int(step) for step in arrivals.split(",")]
            except ValueError:
                parser.error("--arrival-steps must contain comma-separated integers")
        runs, warmup = args.pop("runs"), args.pop("warmup")
        if runs < 1 or warmup < 0:
            parser.error("--runs must be positive and --warmup must be nonnegative")
    try:
        config = ServiceConfig(**args)
    except ValueError as exc:
        parser.error(str(exc))
    if command == "doctor":
        model_type, checks = inspect_checkpoint(config)
        print(
            json.dumps(
                {
                    "files_ready": all(checks.values()),
                    "model_type": model_type,
                    "scheduler": config.scheduler_name,
                    "checks": checks,
                },
                indent=2,
            )
        )
        return 0 if all(checks.values()) else 1

    if command == "generate":
        from .text import open_engine

        try:
            with open_engine(config) as engine:
                inputs = (
                    prompts
                    if raw
                    else (
                        engine.encode_chat([{"role": "user", "content": prompt}])
                        for prompt in prompts
                    )
                )
                results = engine.generate(inputs, max_tokens=limit, **sampling)
        except ValueError as exc:
            parser.error(str(exc))
        if as_json:
            outputs = [
                dict(
                    text=e.text,
                    token_ids=e.token_ids,
                    finish_reason=e.finish_reason,
                    prompt_tokens=e.prompt_tokens,
                    completion_tokens=e.completion_tokens,
                )
                for e in results
            ]
            print(
                json.dumps(
                    dict(capabilities=engine.capabilities, outputs=outputs),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            for event in results:
                print(event.text)
        return 0

    if command == "bench":
        from .benchmark import benchmark

        try:
            report = benchmark(
                config,
                prompts,
                max_tokens=limit,
                runs=runs,
                warmup=warmup,
                raw=raw,
                arrival_steps=arrivals,
            )
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0

    from .server import run_service
    from .text import open_text_service

    with open_text_service(config) as service:
        run_service(service)
    return 0
