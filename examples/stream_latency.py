"""Time the first text and final SSE marker from a local Kaifra server."""

import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
from statistics import median
from time import perf_counter

from kaifra import ServiceConfig
from kaifra.text import open_text_service


def stream(address, payload):
    conn = HTTPConnection(*address, timeout=30)
    first_ms = usage = finish = None
    pieces = []
    try:
        started = perf_counter()
        conn.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read()!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done_ms = (perf_counter() - started) * 1000
                break
            event = json.loads(value)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                if text := choice.get("text"):
                    if first_ms is None:
                        first_ms = (perf_counter() - started) * 1000
                    pieces.append(text)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        else:
            raise RuntimeError("Stream ended before [DONE]")
    finally:
        conn.close()
    if first_ms is None or not usage or finish not in {"length", "stop"}:
        raise RuntimeError("Incomplete completion")
    return ("".join(pieces), finish, usage), (first_ms, done_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    args = parser.parse_args()
    config = ServiceConfig(
        args.checkpoint, port=0, model="local", device=args.device, backend="native",
        dtype="bfloat16" if args.device == "mps" else "float32",
    )
    body = dict(
        model="local", prompt="The sun rises in the east and", temperature=0,
        max_tokens=16, stream=True, stream_options={"include_usage": True},
    )
    payload = json.dumps(body).encode()
    timings = []
    with open_text_service(config) as service:
        address = service.server.server_address
        for _ in range(3):
            reference, _ = stream(address, payload)
        for _ in range(20):
            output, sample = stream(address, payload)
            if output != reference:
                raise RuntimeError("Text, finish reason or token counts changed")
            timings.append(sample)
    print(json.dumps({
        "device": args.device, "dtype": config.dtype, "request": body,
        "warmup": 3, "usage": reference[2], "finish_reason": reference[1],
        "median_first_text_ms": median(t[0] for t in timings),
        "median_done_ms": median(t[1] for t in timings),
        "samples_first_text_and_done_ms": timings,
    }, indent=2))


if __name__ == "__main__":
    main()
