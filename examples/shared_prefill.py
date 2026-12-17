"""Four questions about one document, with and without in-batch prefill sharing."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

from kaifra import ServiceConfig
from kaifra.benchmark import benchmark


def measure(config, prompts):
    report = benchmark(config, prompts, max_tokens=8, warmup=1, runs=5)
    samples = report["runs"]
    computed = median(sum(run["prefill_computed_tokens"]) for run in samples)
    kv_mib = median(run["peak_kv_bytes_at_step_boundary"] for run in samples) / 2**20
    print(
        f"{'shared' if config.share_prefill else 'baseline':8}  {computed:5} prefill tokens  "
        f"{kv_mib:5.2f} MiB peak KV  {report['median_ttft_ms']:7.2f} ms TTFT  "
        f"{report['median_cohort_ms']:7.2f} ms batch"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument(
        "--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto"
    )
    parser.add_argument(
        "--output", type=Path, help="write both full benchmark reports as JSON"
    )
    args = parser.parse_args()

    document = "\n".join(
        f"Shelf {i:02d} holds {2 * i + 7} books." for i in range(1, 49)
    )
    prompts = [
        f"{document}\nHow many books are on shelf {i}? Give just the number."
        for i in (12, 24, 36, 48)
    ]
    config = ServiceConfig(
        args.checkpoint,
        device=args.device,
        dtype=args.dtype,
        backend="native",
        max_requests=len(prompts),
        prefill_chunk=256,
        kv_layout="paged",
    )
    baseline = measure(config, prompts)
    shared = measure(replace(config, share_prefill=True), prompts)
    if args.output:
        args.output.write_text(
            json.dumps({"baseline": baseline, "shared": shared}, indent=2)
        )

    if baseline["inputs"] != shared["inputs"]:
        raise SystemExit("Tokenized inputs differ.")
    matches = total = 0
    for a, b in zip(baseline["runs"], shared["runs"], strict=True):
        if a["prefill_chunks"] != b["prefill_chunks"]:
            raise SystemExit("Prefill schedules differ.")
        for left, right in zip(a["requests"], b["requests"], strict=True):
            total += 1
            matches += (left["token_ids"], left["finish_reason"]) == (
                right["token_ids"],
                right["finish_reason"],
            )
    print(f"Matching token IDs and finish reasons: {matches}/{total}")
    if matches != total:
        raise SystemExit(
            "Outputs differ. Check the per-request results before comparing timings."
        )


if __name__ == "__main__":
    main()
