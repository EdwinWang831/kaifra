# Gemma 3 离线推理对照

在一台 DGX Spark 上，用同一份 Gemma 3 270M IT 权重，分别向三个引擎提交 1 条或 4 条请求。每条输入 512 个 token，贪心生成 32 个 token。单独开启解码 CUDA Graph 后，Kaifra 的四请求整批耗时中位数从 **284.01 ms 降到 190.19 ms**。

| 引擎 | CUDA Graph | 单请求耗时 | 四请求整批耗时 | 四请求总输出速率 |
| --- | --- | ---: | ---: | ---: |
| Kaifra | 关闭 | 251.08 ms | 284.01 ms | 450.7 token/s |
| vLLM | 关闭 | 313.88 ms | 375.60 ms | 340.8 token/s |
| SGLang | 关闭 | 242.09 ms | 269.76 ms | 474.5 token/s |
| Kaifra | 仅解码 | 158.93 ms | 190.19 ms | 673.0 token/s |
| vLLM | 仅解码 | 200.31 ms | 207.46 ms | 617.0 token/s |
| SGLang | 仅解码 | 131.12 ms | 146.30 ms | 874.9 token/s |

每种批量先预热两次，再计时五次。关闭图时各测一轮。仅解码图先按 vLLM、SGLang、Kaifra 的顺序测试，再反向重启各引擎复测，表格取全部十次耗时的中位数。四请求的两轮中位数分别为 Kaifra 191.18 / 178.03 ms，vLLM 205.96 / 211.20 ms，SGLang 145.76 / 146.83 ms。

合计 225 条计时请求，按输入逐条对照，三个引擎在两种模式下返回的 32 个 token ID 全部一致。样本使用四段合成的重复文本，单请求只测第一段。这项检查只验证这些输入的生成一致性，无法说明回答质量。

## 测量范围

- 在 Python 端传入已分词的 ID，从调用同步生成接口计时到拿到整批输出 ID。包含预填充、解码、引擎内部的文本处理及进程间通信，排除模型加载、外部分词和 HTTP。四请求总输出速率用 128 除以整批耗时的秒数，包含预填充时间。
- 单卡 NVIDIA GB10，驱动 `580.173.02`，PyTorch `2.13.0+cu130`，BF16，`OMP_NUM_THREADS=2`。各引擎串行运行。上下文上限和预填充预算均为 2,048 个 token，最多 4 条请求，关闭跨请求前缀缓存，Kaifra 也关闭同批共享。
- Kaifra `0.2.1` 使用本仓库构建的原生后端和静态 KV。vLLM `0.1.dev20073+g8e685d198` 使用 512 MiB KV、关闭编译优化，图模式为 `FULL_DECODE_ONLY`。SGLang `0.0.0.dev0+qwen38.27b.g561c8f3` 设置 `max_total_tokens=8192`，禁用预填充图。Kaifra 和 SGLang 使用 Transformers `5.12.1`，vLLM 使用 `5.15.1`。
- 各引擎的内核、显存分配、图覆盖范围和进程模型有差异。[完整参数](gemma.py) 针对上述开发版本。表格只描述这一组小模型和固定批次，无法推断其他模型、长上下文或在线并发服务的表现。

## 复现

在仓库根目录，先在装好 CUDA 版 PyTorch 的 Kaifra 环境中安装项目，下载固定版本的[模型](https://huggingface.co/unsloth/gemma-3-270m-it/tree/23cf460f6bb16954176b3ddcc8d4f250501458a9)。

```sh
python -m pip install .
export MODEL="$HOME/.cache/kaifra/gemma-3-270m-it"
hf download unsloth/gemma-3-270m-it --revision 23cf460f6bb16954176b3ddcc8d4f250501458a9 \
  model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json added_tokens.json chat_template.jinja --local-dir "$MODEL"
```

切到 `benchmarks/`，在各引擎自己的环境中执行对应的一行。共用同一台空闲机器、模型目录和结果目录。SGLang 的 `cuda_graph_backend_prefill` 和 vLLM 的编译选项依赖具体版本。

```sh
export OMP_NUM_THREADS=2
python gemma.py run vllm   "$MODEL" v-graph.json --cuda-graph
python gemma.py run sglang "$MODEL" s-graph.json --cuda-graph
python gemma.py run kaifra "$MODEL" k-graph.json --cuda-graph
```

去掉 `--cuda-graph` 并把文件名中的 `graph` 改为 `eager` 可测关闭图的配置。保留该选项、反向执行并改名为 `*-repeat.json` 可复测解码图。每次执行都会写入指定文件。

```sh
python gemma.py compare k-eager.json v-eager.json s-eager.json
python gemma.py compare k-graph.json v-graph.json s-graph.json \
  --repeat k-repeat.json v-repeat.json s-repeat.json
```

比较只需 Python 标准库。单轮时省略 `--repeat`。脚本会检查权重、输入、图模式、PyTorch 版本、批量、采样次数和所有输出 ID，再从逐次耗时重算中位数。跨轮汇总还会检查同一引擎和 Transformers 的版本。复测时请另行确认硬件一致。

| 本次测量的 SHA-256 | 值 |
| --- | --- |
| `model.safetensors` | `700b710a9a99c295ed546647aa81cacf9f81f4c573ea2be613a0e2517a44afab` |
| 四条输入 ID 的 JSON | `5094cbac816a316a4d2b678982417861be09704be740081c008e854d0015295e` |
