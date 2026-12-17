# 运行 Kaifra

[项目首页](../README.md) · [引擎实现](engine.md) · [Python 接口](#python-接口) · [HTTP 接口](#http-接口) · [性能复测](#性能复测) · [验证](#验证)

## 安装与模型选择

使用 Python 3.12 和适用于本机的 [PyTorch](https://pytorch.org/get-started/locally/)。CPU、Apple Silicon 的 MPS 和 NVIDIA CUDA 均有运行入口。使用默认调度器无需编译扩展或创建分布式进程组。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
# 按本机平台安装 PyTorch 后，在仓库根目录执行
python -m pip install .
```

准备包含 tokenizer 和 safetensors 权重的本地检查点。聊天接口需要检查点自带默认聊天模板，基础模型可以直接进行文本续写。下面用小型 Llama 架构模型试跑，已有本地模型时可跳过下载。

```sh
export CHECKPOINT="$HOME/.cache/kaifra/SmolLM2-135M-Instruct"
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  model.safetensors config.json generation_config.json tokenizer.json \
  tokenizer_config.json special_tokens_map.json vocab.json merges.txt \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir "$CHECKPOINT"
kaifra doctor --checkpoint "$CHECKPOINT"
kaifra generate --checkpoint "$CHECKPOINT" --device cpu --dtype float32 --prompt "What is the capital of France?"
kaifra serve --checkpoint "$CHECKPOINT" --device cpu --dtype float32 --backend native
```

`kaifra generate` 在本地直接返回文本，结束时释放引擎。可以重复传入 `--prompt`，由 `--max-requests` 控制并发。默认把每条输入当成独立的用户消息，基础模型使用 `--raw` 续写。加 `--json` 返回实际模型类型、执行配置、输出文本、token ID、用量和结束原因。

缺少默认聊天模板的检查点也可以用同一个引擎。下面的 TinyMistral 检查点采用 32 个 token 的滑窗，名称含 Instruct，但该版本未提供默认聊天模板。

```sh
export MISTRAL_CHECKPOINT="$HOME/.cache/kaifra/TinyMistral-248M-v2-Instruct"
hf download Locutusque/TinyMistral-248M-v2-Instruct --revision e1d2b432bc5fa3d932ccb6d34f5ba685d5fa1e16 \
  --local-dir "$MISTRAL_CHECKPOINT"
kaifra generate --checkpoint "$MISTRAL_CHECKPOINT" --device cpu --raw \
  --kv-layout paged --kv-cache-mib 6 --prompt "Once upon a time" --max-tokens 32
```

已有 Gemma 3 纯文本权重时，设置 `GEMMA_CHECKPOINT` 为本地模型目录。下面两条命令按设备任选一条。

```sh
kaifra serve --checkpoint "$GEMMA_CHECKPOINT" --device mps --backend native --prefix-cache
kaifra serve --checkpoint "$GEMMA_CHECKPOINT" --device cuda --backend native \
  --max-requests 4 --prefill-chunk 256 --cuda-graph
```

同一模型服务多个包含相同长文档的问题时，可以让后到的请求复用已算好的提示词。下面把**常驻 KV 页**限制在 128 MiB，最多同时运行四条请求。

```sh
kaifra serve --checkpoint "$GEMMA_CHECKPOINT" --device mps --backend native \
  --kv-layout paged --kv-cache-mib 128 --prefix-cache --share-prefill \
  --max-requests 4 --prefill-chunk 256
```

`doctor` 只检查文件和基础配置。服务加载成功后打印 `READY`，默认绑定 `127.0.0.1:8000`，提供两个运行槽位和四个排队名额。每个请求的输入与输出合计最多 2048 个 token。用 `--model` 指定 API 模型名，其他选项见 `kaifra serve --help`。

| 检查点示例 | `model_type` | 默认 API 模型名 | `--backend auto` |
| --- | --- | --- | --- |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | `llama` | `llama` | Kaifra 批处理 |
| [TinyMistral-248M-v2-Instruct](https://huggingface.co/Locutusque/TinyMistral-248M-v2-Instruct) | `mistral` | `mistral` | Kaifra 批处理 |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `qwen3` | `qwen` | Kaifra 批处理 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `qwen2` | `qwen` | Kaifra 批处理 |
| [Gemma 3 270M IT](https://huggingface.co/google/gemma-3-270m-it) | `gemma3_text` | `gemma` | Transformers 逐请求 |

`--backend native` 对表中各架构都使用 Kaifra 批处理。Gemma 默认保留原参考路径，使用原生批处理、前缀复用或 CUDA Graph 时请显式指定 `native`。`--backend transformers` 可以对照逐请求的 Transformers 前向。

## Python 接口

```python
import os
from pathlib import Path

from kaifra import ServiceConfig, open_engine

config = ServiceConfig(Path(os.environ["CHECKPOINT"]), device="cpu", backend="native")
with open_engine(config) as engine:
    prompts = [
        engine.encode_chat([{"role": "user", "content": "用一句话解释引力。"}]),
        engine.encode_chat([{"role": "user", "content": "What color is the sky?"}]),
    ]
    for result in engine.generate(prompts, max_tokens=64):
        print(result.text, result.finish_reason)
```

`generate()` 接受一条原始字符串，或由原始字符串、token ID 序列组成的一批输入。它要求引擎空闲，自动按槽位和 KV 预算补充请求，按输入顺序返回完整结果列表。可传入生成器逐条准备输入。直接传入字符串会按检查点设置添加特殊 token，调用 `encode_chat()` 会渲染聊天模板并添加生成提示。每条输入独立使用同一套采样设置和可选种子。

如果需要边生成边读取、动态添加请求或取消请求，可以自己推进调度。

```python
with open_engine(config) as engine:
    engine.submit("example", [{"role": "user", "content": "What is gravity?"}], max_tokens=64)
    for event in engine.drain():
        print(event.token_ids, event.text, event.finish_reason)
```

同步接口由调用方执行 `step()` 或迭代 `drain()` 推进调度。用 `engine.submit_prompt("id", "Once upon a time", max_tokens=32)` 续写原始文本，按检查点设置添加特殊 token。用 `submit_tokens()` 直接传入 token ID 时不再添加特殊 token。三种请求共用调度和取消机制。用提交时返回的句柄调用 `engine.cancel(handle)` 后继续推进调度，直至收到取消事件。同步接口的同时在途请求数受 `max_requests` 限制。

默认 `stream=True` 时，每个事件给出新增的 `token_ids` 和当前完整文本快照。只拼接新增的 ID，文本直接取最新快照。支持增量解码的快速分词器会分别保留各请求的解码状态，可能延迟显示尚不稳定的字节片段。结束或取消时对已提交 token 做完整解码。`stream=False` 只在结束时发布一次完整结果。

## HTTP 接口

```sh
curl -s http://127.0.0.1:8000/v1/models
curl -N -i http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama","messages":[{"role":"user","content":"Say hello in French."}],"temperature":0.7,"top_p":0.9,"top_k":40,"seed":7,"max_tokens":96,"stream":true,"stream_options":{"include_usage":true}}'
```

原始续写使用 `/v1/completions`，返回 `choices[0].text`。`prompt` 接收一条字符串或一维 token ID 列表。默认最多续写 16 个 token，聊天接口默认 128 个。用 `/ready` 的 `capabilities.chat_template` 判断能否使用聊天接口。

```sh
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama","prompt":"Once upon a time","max_tokens":32,"stop":["\n\n"]}'
```

把示例中的 `model` 换为实际服务名。流式响应使用 SSE 发送文本增量，以 `[DONE]` 结束。省略 `stream` 可以一次取回回答和 token 用量。要取消正在执行的流，在另一个终端将响应头 `X-Request-Id` 的值传给 `/cancel`。

```sh
curl -s http://127.0.0.1:8000/cancel \
  -H 'Content-Type: application/json' -d '{"request_id":"<X-Request-Id>"}'
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/metrics
```

HTTP 客户端需要在收到响应前保持连接。服务按每个连接一条请求处理，读完请求体后收到 EOF 会视为取消，包括客户端只关闭发送方向的情况。排队中的请求可直接退出，已提交的设备操作完成后才会回收对应的 KV。生成结束前断开也可能遇到回答已生成完的情况。

Python 和 HTTP 支持相同的采样参数。默认 `temperature=0` 使用贪心，温度范围为 0 到 2。开启采样后，先按可选正整数 `top_k` 筛选，再按 `top_p` 截断累计概率，范围为 `(0, 1]`，默认 1。`top_k=1` 等同贪心。`seed` 是可选的 64 位有符号整数。每个请求独立推进随机序列。BF16 下，分块、批次形状、注意力实现和设备都可能改变相近的候选分数。固定种子也可能产生不同的 token。

`stop` 接收一个非空字符串或 1 至 4 个非空字符串。匹配到停止串时，文本在串之前截断，结束原因为 `stop`。流式输出暂存尚有可能构成停止串的末尾。Python 事件中的 ID 和 HTTP 用量计入触发停止的 token，因此单独解码全部 ID 可能比可见文本长。

## 本机流式计时

在安装后的环境里，使用快速开始中的 SmolLM2 检查点。脚本启动临时本机服务，结束后关闭。CPU 使用 FP32，MPS 使用 BF16。

```sh
python examples/stream_latency.py --checkpoint "$CHECKPOINT" --device cpu
python examples/stream_latency.py --checkpoint "$CHECKPOINT" --device mps
```

[示例](../examples/stream_latency.py)先预热 3 次，再逐条发送 20 次相同的贪心续写请求，每次新建连接，最多生成 16 个 token。计时从客户端发起请求到首个非空文本片段和最终 `[DONE]` 标记。两项均包括本机 HTTP、分词及流式解析，排除模型加载。每次输出的文本、结束原因及用量须与最后一次预热一致，否则脚本报错。文本分片可能跨越多个 token，因此首段文本延迟不能直接替代引擎内部的首 token 延迟。

## 性能复测

[同批共享实验](../examples/shared_prefill.py) 用四个不同问题测量同一份文档。脚本先运行基线，再用相同配置开启 `share_prefill`，两组都关闭跨请求前缀缓存。每组预热一批，测五批。可加 `--output results.json` 查看输入摘要、调度分块、每步计算量、输出 ID、结束原因和计时。

```sh
python examples/shared_prefill.py --checkpoint "$CHECKPOINT" --device cpu --dtype float32
```

脚本要求两组输入摘要和预填充分块相同，逐请求比较完整的输出 ID 与结束原因，遇到差异会以非零状态退出。四个问题重复五轮，衡量固定负载下的计算开销与输出一致性。模型回答是否正确需要另外评测。

同一份清单和四个问题在 Apple M5 上的复测如下。使用 PyTorch 2.15.0 和 Transformers 5.27.1，`--backend native`，每步预算为 256 个 token。设备和精度可以用示例的 `--device`、`--dtype` 指定。

| 模型 | 设备 | 精度 | 独立 / 共享预填充 token 数 | 输出一致的请求对 |
| --- | --- | --- | ---: | ---: |
| SmolLM2-135M-Instruct | MPS | BF16 | 2,488 / 760 | 20 / 20 |
| SmolLM2-135M-Instruct | CPU | FP32 | 2,488 / 760 | 20 / 20 |
| Gemma 3 270M IT | MPS | FP32 | 2,212 / 676 | 20 / 20 |
| Gemma 3 270M IT | MPS | BF16 | 2,212 / 676 | 20 / 20 |

Gemma 3 在 BF16 下曾有 5 对输出从第 7 个 token 开始分叉。逐层对照定位到第 6 层 K 向量的归一化。MPS 对大小不同的张量采用了不同的浮点求和顺序。共享预填充跨过这个大小边界时，Kaifra 给计算均方值的临时张量补零行，求均值后裁掉补充的行。独立计算路径和实际写入的 KV 行数沿用原逻辑。[实现](../kaifra/models/gemma.py) · [回归测试](../tests/test_metal.py)

用独立安装的 Kaifra 在 M5 上复测 Gemma BF16。开启共享后，调度步边界的 KV 峰值从 45 MiB 降到 18 MiB，首 token 延迟中位数从 203.52 ms 降到 120.55 ms，整批耗时中位数从 301.01 ms 降到 220.94 ms。此处比较 Kaifra 内部的两种设置。[DGX Spark 三引擎对照](../benchmarks/README.md) 使用另一组输入，关闭了同批共享。

### 共享预填充的两种预算

[扩展对照](../benchmarks/prefill.py) 用 6 种文档长度、中文和英文两种模板，每批问 4 个问题，每条最多生成 8 个 token。M5 上每种配置预热一批，再对 12 批分别运行一次。脚本选用分页布局，每步预算 256 个 token。下表汇总 12 批的预填充步数，并逐请求比较输出 ID 和结束原因。两种精度各用自身的独立计算结果作基准。

| 模型 | 共享策略 | 预填充步数 | BF16 一致 | FP32 一致 |
| --- | --- | ---: | ---: | ---: |
| Gemma 3 270M IT | `scheduled` | 118 | 48 / 48 | 48 / 48 |
| Gemma 3 270M IT | `computed` | 43 | 45 / 48 | 48 / 48 |
| SmolLM2-135M-Instruct | `scheduled` | 147 | 48 / 48 | 48 / 48 |
| SmolLM2-135M-Instruct | `computed` | 50 | 45 / 48 | 48 / 48 |

`--share-prefill` 默认使用 `scheduled`，这组输入的分块和独立计算相同。`computed` 用节省的预算扩大共享分块，可能改变浮点求和顺序，仍是实验选项。以上结果只覆盖给定设备和输入。复测时请核对分块和输出，脚本会列出差异所在的批次和请求。

```sh
python benchmarks/prefill.py "$GEMMA_CHECKPOINT" --output gemma-bf16.json
python benchmarks/prefill.py "$GEMMA_CHECKPOINT" --dtype float32 --output gemma-fp32.json
```

替换为 SmolLM2 目录即可复测另外两行。Gemma BF16 加 `--static` 使用静态 KV，加 `--metal` 使用直接分页注意力与 96 MiB 缓存预算。两个选项分别测试时，`scheduled` 都得到 48 / 48 一致。

### 自定义负载

`kaifra bench` 使用同步引擎的贪心生成路径，每个 `--prompt` 对应一条请求，默认同时到达。使用 `--raw` 可以直接测试原始续写，跳过聊天模板。默认预热一轮、测量三轮。下面的命令在两轮以上测量相同输入，检查输出 token 和结束原因是否一致。

```sh
kaifra bench --checkpoint "$CHECKPOINT" --device cpu --backend native \
  --prompt "Count from 1 to 100." --prompt "What is a solar eclipse?" \
  --prefill-chunk 32 --max-tokens 32 --warmup 1 --runs 5 > bench.json
```

用 `--arrival-steps` 设定各请求到达前已完成的调度步数，首项为 0，后续步数不能递减。所有请求均已完成时直接推进到下一次到达，无额外等待。用 `--max-requests` 限制并发，超出槽位或分页预算的请求按到达顺序等待。下面第二条请求会在第一步完成后到达。

```sh
kaifra bench --checkpoint "$GEMMA_CHECKPOINT" --device mps --backend native \
  --kv-layout paged --prefix-cache --kv-cache-mib 64 --prefill-chunk 16 \
  --prompt "The library opens at 9 am and closes at 6 pm. When does it open?" \
  --prompt "The library opens at 9 am and closes at 6 pm. When does it close?" \
  --arrival-steps 0,1 --max-requests 2 --max-tokens 16 --warmup 0 --runs 1
```

- `load_ms` 单独计时。模板渲染和分词在测量前完成。每条请求从到达起计时，`queue_ms` 为到提交前的等待时间，`ttft_ms` 和 `latency_ms` 分别为首个 token 事件和请求结束的时间，均含等待。`cohort_ms` 为整批完成时间。包含引擎的文本解码，排除 HTTP 开销。
- `phases` 将纯预填充、混合和纯解码步骤分开。预填充的 `tokens_per_second` 按调度的输入量计算，排除已跳过的前缀。`computed_prompt_tokens` 和 `computed_tokens_per_second` 进一步扣除同批共享及末层隐藏向量命中省下的计算。解码速率只包括完全没有预填充的步骤。没有此类步骤时速率为 `null`。整体输出速率包含预填充时间。
- `prefill_steps` 和 `prefill_chunks` 按步骤记录预填充的调度步号、请求序号、起点和宽度。`prefill_computed_tokens` 按相同步序记录扣除共享和缓存命中后实际参与预填充的 token 数，混合步中仅计提示词部分。每条请求的 `kv_blocked` 表示曾因 KV 预算等待。`peak_active_requests` 和 `peak_queued_requests` 是各轮调度时的峰值。
- `peak_kv_bytes_at_step_boundary` 按每轮开始和执行完成、回收前的常驻 KV 取最大值。`backend_metrics` 是每轮结束时的引擎累计计数和当前用量，包含预热。`cuda_peak_allocated_bytes` 是该轮 PyTorch 分配峰值，包含权重，仅 CUDA 有值。
- 核对输入 ID 摘要、实际分块、精度、并发、结束原因和输出 ID 后再比较速度。`identical_outputs` 只比较本次命令的测量轮，单轮时为 `null`。测前缀冷启动时用 `--prefix-cache --warmup 0` 保留首轮数据。报告包含可还原生成文本的 ID，请谨慎分享。

## 验证

在装好依赖的仓库根目录，可按模块缩小检查范围。常用的测试入口如下。

| 目标 | 命令 |
| --- | --- |
| 全量发现 | `python -m unittest -v` |
| 本机 HTTP、断连与取消 | `python -m unittest tests.test_api tests.test_service tests.test_worker` |
| 调度与分页缓存 | `python -m unittest tests.test_kaifra_scheduler tests.test_paged_kv tests.test_kv_pool` |
| 共享提示词与前缀复用 | `python -m unittest tests.test_shared_prefill tests.test_prefix_cache` |
| 安装包回归 | `python tools/verify_package.py` |

[安装包检查](../tools/verify_package.py)需要 uv 和 Python 3.12 或更高版本。它通过项目声明的 setuptools 构建源码包与 wheel，检查文档、示例、测试和 Metal 源文件是否完整。在临时环境安装 wheel 后，从仓库外调用两个命令行入口并运行随源码包分发的测试。依赖已缓存时可用 `UV_OFFLINE=1` 禁用下载。脚本不上传构建产物。

运行标准测试会使用临时生成的微型权重和本地 HTTP 服务。设置检查点路径后会增加真实模型的逐 token 对照、并发聊天和取消验证。使用 `KAIFRA_TEST_SCHEDULER` 切换调度器，DeepInfer 模式需设置 `KAIFRA_TEST_DEEPINFER_SOURCE`，独立构建还需设置 `KAIFRA_TEST_DEEPINFER_EXTENSION`。可用 `KAIFRA_TEST_KV_LAYOUT=grouped` 测试分组布局，或 `KAIFRA_TEST_KV_LAYOUT=paged KAIFRA_TEST_KV_CACHE_MIB=256` 测试分页预算。原生 CUDA 默认布局可额外设置 `KAIFRA_TEST_CUDA_GRAPH=1`，原生 MPS 可设置 `KAIFRA_TEST_METAL_KERNELS=1`，在分页布局和显式预算下还可设置 `KAIFRA_TEST_ATTENTION=metal`。

```sh
python -m unittest discover -s tests
KAIFRA_TEST_CHECKPOINT="$CHECKPOINT" KAIFRA_TEST_DEVICE=cpu \
  KAIFRA_TEST_SCHEDULER=kaifra KAIFRA_TEST_BACKEND=native \
  python -m unittest discover -s tests -p test_text_integration.py -v
```
