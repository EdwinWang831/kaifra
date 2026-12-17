"""Compare shared prefill budgets on 12 batches of four questions on Apple Silicon."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from kaifra import ServiceConfig, open_engine
from kaifra.benchmark import _measure


def batches():
    templates = (
        (
            "Section {n} lists {z} library items.",
            "How many items are in section {n}? Reply with the number.",
        ),
        ("第{n}层有{z}间教室。", "第{n}层有多少间教室？请只写数字。"),
    )
    for count in (9, 23, 41, 57, 82, 95):
        for line, question in templates:
            doc = "\n".join(line.format(n=n, z=n + 12) for n in range(1, count + 1))
            yield [doc + "\n" + question.format(n=k) for k in (2, 4, 7, 9)]


def measure(config):
    with open_engine(config) as engine:
        inputs = [
            [engine.encode_chat([{"role": "user", "content": p}]) for p in batch]
            for batch in batches()
        ]
        _measure(engine, inputs[0], 8, [0] * 4)
        rows = [_measure(engine, ids, 8, [0] * 4) for ids in inputs]
    for row, ids in zip(rows, inputs, strict=True):
        if len(row["requests"]) != len(ids):
            raise ValueError("Missing request")
        if max(row["prefill_computed_tokens"]) > config.prefill_chunk:
            raise ValueError("Prefill budget exceeded")
    return inputs, rows


def outputs(rows):
    return [
        (req["token_ids"], req["finish_reason"])
        for row in rows
        for req in row["requests"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--static", action="store_true")
    layout.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    baseline = ServiceConfig(
        args.checkpoint,
        backend="native",
        device="mps",
        dtype=args.dtype,
        capacity=2048,
        prefill_chunk=256,
        max_requests=4,
        kv_layout="static" if args.static else "paged",
        metal_kernels=args.metal,
        attention_impl="metal" if args.metal else "auto",
        kv_cache_bytes=96 << 20 if args.metal else None,
    )
    shared = replace(baseline, share_prefill=True)
    inputs, independent = measure(baseline)
    reports = {"independent": independent}
    for budget in ("scheduled", "computed"):
        ids, rows = measure(replace(shared, prefill_budget=budget))
        if ids != inputs:
            raise ValueError("Tokenized inputs differ")
        reports[budget] = rows
    if args.output:
        args.output.write_text(json.dumps(reports, indent=2))
    reference = outputs(reports["independent"])
    for name, rows in reports.items():
        pairs = zip(reference, outputs(rows), strict=True)
        mismatches = [divmod(i, 4) for i, (a, b) in enumerate(pairs) if a != b]
        steps = sum(len(r["prefill_steps"]) for r in rows)
        tokens = sum(sum(r["prefill_computed_tokens"]) for r in rows)
        print(
            f"{name:11} {steps} steps  {tokens} tokens  "
            f"{len(reference) - len(mismatches)}/{len(reference)} matching outputs"
        )
        if mismatches:
            print("Different outputs (batch, request), zero-based:", mismatches)


if __name__ == "__main__":
    main()
