<p align="center">
  <img src="docs/images/kaifra.svg" width="100%" alt="Kaifra inference engine. Nine shared chunks of 64 tokens fan out into four separate 46-token suffixes.">
</p>

<p align="center">
  <a href="README.md">中文</a> · <a href="#quickstart">Quickstart</a> · <a href="docs/engine.md">Design</a> · <a href="docs/usage.md">API</a> · <a href="benchmarks/README.md">Benchmarks</a>
</p>

**Kaifra is a single-machine LLM inference engine written in Python and PyTorch.** It batches requests as they arrive. When several prompts start with the same document, they can share computation and KV pages. Each request keeps its own sampling, stopping and cancellation state.

The native backend loads Safetensors directly for Gemma 3 text, dense Qwen2 / 2.5 / 3, Llama and classic Mistral. It runs on CPU, Apple Silicon and NVIDIA GPUs.

## Four questions, one document

The [example](examples/shared_prefill.py) sends four requests about the same inventory. Each 622-token prompt asks for a book count on one of four shelves (12, 24, 36 and 48).

With `--share-prefill`, Kaifra computes one 64-token chunk per step for nine steps, then processes the four distinct suffixes separately.

That takes prefill from 4 × 622 = 2,488 tokens to 9 × 64 + 4 × 46 = 760, **a 69.5% reduction in tokens computed**.

| Apple M5 | Separate | Shared |
| --- | ---: | ---: |
| Prefill tokens | 2,488 | **760** |
| Peak KV (MiB) | 56.25 | **22.50** |
| First token (ms) | 310.40 | **193.22** |
| Batch time (ms) | 467.83 | **351.87** |

Both runs used SmolLM2-135M-Instruct on MPS in BF16, with prefix caching off. Times are medians. KV usage was sampled at step boundaries. With the same inputs and scheduled chunks, **all 20 pairs matched in output token IDs and finish reasons**.

<details>
<summary>Measurement and reproduction</summary>

Apple M5, PyTorch 2.15.0, Transformers 5.27.1, native backend, paged KV. The scheduler had 256 tokens per step under the default `scheduled` policy. Each request generated at most eight tokens. The independent run came first. Each configuration ran one warm-up batch and five timed batches.

The first-token median spans 20 requests. The batch median spans five batches. [Timing](kaifra/benchmark.py) begins with pretokenized input and excludes model loading, tokenization and HTTP. The KV figure measures the pool at step boundaries and excludes weights, temporary tensors and allocator overhead.

After the [quickstart](#quickstart), run this on Apple Silicon. Add `--output results.json` to inspect each step, output and timing. Timings vary between runs. Check output agreement separately.

```sh
python examples/shared_prefill.py --checkpoint "$CHECKPOINT" \
  --device mps --dtype bfloat16
```

[Scheduling and precision](docs/usage.md#共享预填充的两种预算) · [Shared prefill and branching](docs/engine.md#同批共享与分叉)

</details>

## Why eight KV pages?

Each KV page holds 128 positions. The 576 tokens processed together fill four pages and half of a fifth. When the questions diverge, each request needs a writable tail page. All four can still reference the same four full pages.

![Physical KV pages after prefill. Four sets of five pages become four shared pages and four private tails.](docs/images/kv-pages.svg)

Each rectangle is a physical page. Teal marks the common prefix, orange the individual suffixes and grey the unused space. Each page occupies 2.8125 MiB in this example, and sharing cuts the page count from 20 to 8. [Copy-on-write implementation](kaifra/models/paged.py) · [Page tests](tests/test_paged_kv.py)

## Quickstart

Start at the repository root with Python 3.12 and a [PyTorch](https://pytorch.org/get-started/locally/) build for your platform. Generate a first response on CPU with a pinned [SmolLM2 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). The built-in scheduler needs no C++ extension.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .

export CHECKPOINT="$HOME/.cache/kaifra/SmolLM2-135M-Instruct"
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  model.safetensors config.json generation_config.json tokenizer.json \
  tokenizer_config.json special_tokens_map.json vocab.json merges.txt \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --local-dir "$CHECKPOINT"

kaifra generate --checkpoint "$CHECKPOINT" \
  --device cpu --dtype float32 --max-tokens 16 \
  --prompt "What is the capital of France?"
```

Run the same four requests on CPU. The FP32 cache takes more space than BF16. The script checks scheduled chunks, token IDs and finish reasons.

```sh
python examples/shared_prefill.py --checkpoint "$CHECKPOINT" \
  --device cpu --dtype float32
```

<details>
<summary>Start a local server and stream a response</summary>

```sh
kaifra serve --checkpoint "$CHECKPOINT" --device cpu --dtype float32 \
  --backend native --max-requests 4 --prefill-chunk 256 \
  --kv-layout paged --share-prefill
```

After `READY` appears, run the following command in another terminal.

```sh
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama","prompt":"The capital of France is","max_tokens":16,"stream":true}'
```

The server also accepts `/v1/chat/completions`. Inspect `/ready` for the active backend and device, and `/metrics` for KV and scheduling counters. [HTTP API](docs/usage.md#http-接口) · [Python API](docs/usage.md#python-接口)

</details>

## Follow a request through the code

| Question | Implementation | Tests |
| --- | --- | --- |
| How does decode continue as requests arrive? | [Scheduler](kaifra/scheduler.py) · [Dispatch](kaifra/dispatch.py) | [Scheduling](tests/test_kaifra_scheduler.py) · [Commit checks](tests/test_batched_bridge.py) |
| Which chunks can use one forward pass? | [Runner](kaifra/models/runner.py) · [Prefix matching](kaifra/models/prefix.py) | [Shared prefill](tests/test_shared_prefill.py) · [Prefix cache](tests/test_prefix_cache.py) |
| How do requests sample and stop independently? | [Sampling](kaifra/sampling.py) · [Runtime](kaifra/runtime.py) | [Seeds](tests/test_sampling.py) · [Stop strings](tests/test_stop.py) |
| When can a disconnected client’s slot be reused? | [HTTP](kaifra/http.py) · [Worker](kaifra/worker.py) | [Disconnects](tests/test_service.py) · [Handle reuse](tests/test_worker.py) |

<details>
<summary>Model execution, Apple Metal and CUDA Graphs</summary>

- **Model execution.** The [dense decoder](kaifra/models/dense.py) and [Gemma](kaifra/models/gemma.py) share the [attention and KV interface](kaifra/models/attention.py). Gemma defaults to the Transformers reference backend. Select `--backend native` for batched execution. DeepInfer is an optional scheduler adapter. [Implementation and dependencies](docs/engine.md#实现与复用边界)
- **Apple GPU.** The [Metal kernels](kaifra/models/metal.py) can read paged KV directly on supported configurations. See the [Metal guide](docs/engine.md#apple-metal) and [tests](tests/test_metal.py) for head dimensions and execution paths. The M5 comparison above ran with custom Metal kernels off.
- **NVIDIA GPU.** [CUDA Graphs](kaifra/models/cuda_graph.py) replay decode-only batches with the static KV layout. A separate [offline GB10 comparison](benchmarks/README.md) used Gemma 3 270M IT in BF16, four requests, 512 input tokens and 32 greedy output tokens per request. With shared prefill and prefix caching off, graph replay reduced Kaifra’s median batch time from 284.01 ms to 190.19 ms. The [benchmark script](benchmarks/gemma.py) includes the corresponding vLLM and SGLang configurations.

</details>

### Verification

```sh
python -m unittest -v
python examples/stream_latency.py --checkpoint "$CHECKPOINT" --device cpu
```

The [streaming example](examples/stream_latency.py) times the first nonempty text fragment and the final stream marker from the client, including tokenization and loopback HTTP. [Test guide](docs/usage.md#验证) · [Source and wheel checks](tools/verify_package.py)

[Apache License 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
