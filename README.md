<p align="center">
  <img src="docs/images/kaifra.svg" width="100%" alt="Kaifra 单机推理引擎。九个共享的 64-token 块分出四条独立的请求，每条还需处理 46 个 token。">
</p>

<p align="center">
  <a href="README.en.md">English</a> · <a href="#快速开始">快速开始</a> · <a href="docs/engine.md">架构</a> · <a href="docs/usage.md">API</a> · <a href="benchmarks/README.md">基准</a>
</p>

**Kaifra 是用 Python 和 PyTorch 实现的单机大模型推理引擎。** 它把陆续到达的请求合成批次。多条请求读同一份文档时，可以共用前缀计算和 KV 缓存，同时保留各自的采样、停止和取消状态。

原生后端直接加载 Safetensors，支持 Gemma 3 文本版、稠密 Qwen2 / 2.5 / 3、Llama 和经典 Mistral，可在 CPU、Apple Silicon 和 NVIDIA GPU 上运行。

## 四个问题，一份文档

在[这个示例](examples/shared_prefill.py)中，四条请求读同一份清单，分别问第 12、24、36、48 号书架有几本书。每条输入有 622 个 token。

开启 `--share-prefill` 后，前九步每步只计算一个共享的 64-token 块。最后一步，四条请求各自处理余下的 46 个 token。

原来需要计算 4 × 622 = 2,488 个 token。现在只需计算 9 × 64 + 4 × 46 = 760 个，**预填充计算量减少了 69.5%**。

| Apple M5 | 独立 | 共享 |
| --- | ---: | ---: |
| 预填充 token 数 | 2,488 | **760** |
| KV 峰值（MiB） | 56.25 | **22.50** |
| 首 token（ms） | 310.40 | **193.22** |
| 整批耗时（ms） | 467.83 | **351.87** |

使用 SmolLM2-135M-Instruct、MPS 和 BF16，关闭跨请求前缀缓存。时间取中位数，KV 峰值在调度步边界采集。两组输入和调度分块相同，**20 对输出的 token ID 和结束原因全部一致**。

<details>
<summary>测量方法与复现命令</summary>

在 Apple M5 上使用 PyTorch 2.15.0、Transformers 5.27.1、原生后端和分页 KV。每步预算为 256 个 token，采用默认的 `scheduled` 策略。每条请求最多生成 8 个 token。先测独立计算，再开启共享。每组预热 1 批，计时 5 批。

首 token 延迟取 20 条请求的中位数，整批耗时取 5 批的中位数。[计时](kaifra/benchmark.py)从提交已分词的输入开始，不含加载、分词或 HTTP。KV 峰值只统计步边界的 KV 池，不含权重、临时张量或设备分配器开销。

完成[快速开始](#快速开始)后，在 Apple Silicon 上运行下列命令。追加 `--output results.json` 可检查每步分块、输出和计时。相同配置下的耗时也会波动，输出一致性应单独核对。

```sh
python examples/shared_prefill.py --checkpoint "$CHECKPOINT" \
  --device mps --dtype bfloat16
```

[分块策略与精度限制](docs/usage.md#共享预填充的两种预算) · [同批共享与分叉](docs/engine.md#同批共享与分叉)

</details>

## KV 缓存为什么只需 8 页？

每个 KV 页可存 128 个位置。共享的 576 个 token 填满四页，另占第五页的一半。四条请求继续写入时，只需为各自保留独立的尾页，前四页仍然共用。

![预填充结束后的物理 KV 页。左边四组各五页，右边四个共享页和四个独立尾页。](docs/images/kv-pages.svg)

每个矩形代表一个物理页。绿色是相同的前缀，橙色是各自处理的尾段，灰色是空位。这个例子中每页占 2.8125 MiB，因此同批共享把 KV 占用从 20 页降到 8 页。[写时复制实现](kaifra/models/paged.py) · [分页回归测试](tests/test_paged_kv.py)

## 快速开始

从仓库根目录执行。需要 Python 3.12 和适合本机的 [PyTorch](https://pytorch.org/get-started/locally/)。下面用固定版本的 [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) 在 CPU 上生成第一段文本。默认调度器无需编译 C++ 扩展。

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

在 CPU 上运行同一个四请求对照。FP32 的 KV 占用与上面的 BF16 不同，脚本会自动核对分块、输出 token 和结束原因。

```sh
python examples/shared_prefill.py --checkpoint "$CHECKPOINT" \
  --device cpu --dtype float32
```

<details>
<summary>启动本地服务，读取第一条流式响应</summary>

```sh
kaifra serve --checkpoint "$CHECKPOINT" --device cpu --dtype float32 \
  --backend native --max-requests 4 --prefill-chunk 256 \
  --kv-layout paged --share-prefill
```

看到 `READY` 后，在另一个终端运行以下命令。

```sh
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama","prompt":"The capital of France is","max_tokens":16,"stream":true}'
```

服务也支持 `/v1/chat/completions`。通过 `/ready` 查看实际后端与设备，通过 `/metrics` 查看 KV 和调度指标。[HTTP 接口](docs/usage.md#http-接口) · [Python 接口](docs/usage.md#python-接口)

</details>

## 沿着一条请求读源码

| 问题 | 实现 | 验证 |
| --- | --- | --- |
| 新请求加入时，已有请求如何继续解码？ | [调度器](kaifra/scheduler.py) · [批次提交](kaifra/dispatch.py) | [调度](tests/test_kaifra_scheduler.py) · [执行](tests/test_batched_bridge.py) |
| 哪些提示词块可以共用一次前向？ | [执行器](kaifra/models/runner.py) · [前缀匹配](kaifra/models/prefix.py) | [同批共享](tests/test_shared_prefill.py) · [前缀缓存](tests/test_prefix_cache.py) |
| 如何让每条输出独立采样、停止？ | [采样](kaifra/sampling.py) · [运行时](kaifra/runtime.py) | [随机种子](tests/test_sampling.py) · [停止串](tests/test_stop.py) |
| 客户端断开时，何时可以安全回收槽位？ | [HTTP](kaifra/http.py) · [工作线程](kaifra/worker.py) | [断连](tests/test_service.py) · [句柄复用](tests/test_worker.py) |

<details>
<summary>模型实现、Apple Metal 与 CUDA Graph</summary>

- **模型前向。** [稠密解码器](kaifra/models/dense.py)和 [Gemma](kaifra/models/gemma.py) 复用同一套[注意力与 KV 接口](kaifra/models/attention.py)。Gemma 默认使用 Transformers 参考路径，需显式指定 `--backend native` 才会使用 Kaifra 批处理。DeepInfer 是可选的调度适配器。[实现边界](docs/engine.md#实现与复用边界)
- **Apple GPU。** [Metal 核函数](kaifra/models/metal.py)可以直接按页读取 KV。启用条件和支持的头维度见 [Metal 文档](docs/engine.md#apple-metal)和[测试](tests/test_metal.py)。上面的 M5 对照没有启用自定义 Metal 核函数。
- **NVIDIA GPU。** [CUDA Graph](kaifra/models/cuda_graph.py) 只回放静态 KV 布局的纯解码批次。另一次 [GB10 离线对照](benchmarks/README.md)使用 Gemma 3 270M IT、BF16、4 条请求，每条输入 512 个 token、贪心生成 32 个。关闭同批共享与前缀缓存，开启解码图后，Kaifra 的整批耗时中位数从 284.01 ms 降到 190.19 ms。对照脚本和 vLLM、SGLang 的配置见[基准代码](benchmarks/gemma.py)。

</details>

### 验证

```sh
python -m unittest -v
python examples/stream_latency.py --checkpoint "$CHECKPOINT" --device cpu
```

[流式示例](examples/stream_latency.py)从客户端计时到收到首段非空文本和结束标记，包含分词与本机 HTTP 开销。[测试说明](docs/usage.md#验证) · [源码包和 wheel 检查](tools/verify_package.py)

[Apache License 2.0](LICENSE) · [第三方归属](THIRD_PARTY_NOTICES.md)
