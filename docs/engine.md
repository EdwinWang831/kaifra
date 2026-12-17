# 引擎实现

[项目首页](../README.md) · [使用指南](usage.md) · [KV 缓存](#kv-缓存) · [分页预算和排队](#分页预算和排队) · [Apple Metal](#apple-metal) · [CUDA Graph](#cuda-graph)

## 一轮推理如何执行

1. [运行时](../kaifra/runtime.py) 接受文本或 token ID，给每条请求分配带代次的句柄。HTTP 请求先通过[工作线程](../kaifra/worker.py)排队，同步 Python 接口由调用方推进。
2. [调度器](../kaifra/scheduler.py) 的 `prepare()` 先为正在解码的请求留出预算，再给新请求分配提示词块，生成本轮的 `Plan`。
3. [批次执行层](../kaifra/dispatch.py) 检查计划的所有权，过滤已取消的请求，把活跃行交给模型。[原生执行器](../kaifra/models/runner.py) 将只写 KV 的中间块与需要 logits 的请求分开，合并可以共享的块，按请求顺序恢复隐藏向量，再独立采样。
4. 执行层校验返回数量、token ID 与写入位置。调度器的 `complete()` 提交进度。执行期间取消的请求会丢弃本轮预测，等设备完成后再释放其槽位。[取消与槽位复用测试](../tests/test_kaifra_scheduler.py)

### 从请求到流式输出

```mermaid
flowchart TD
    A["HTTP / SSE"] --> B["AsyncWorker · 排队和准入"]
    B --> C["KaifraEngine · 请求句柄和事件"]
    D["同步 Python 调用"] --> C
    C --> E{"调度器"}
    E --> F["内置 KaifraScheduler"]
    E --> G["可选 DeepInfer 适配器"]
    F --> H["Plan · 本轮的槽位和 token 范围"]
    G --> H
    H --> I["dispatch · 排除已取消行"]
    I --> J["原生批处理或 Transformers 前向"]
    J --> K["校验行数、位置与预测"]
    K --> L["complete · 提交进度，回收已结束的请求"]
    L --> M["finish_plan · 发布输出或结束事件"]
```

**取消与释放有两个时间点。** 客户端断开时，工作线程登记取消。如果本轮计划还在使用这个槽位，调度器要等执行结束再释放它。内部句柄带有槽位代次，旧句柄无法取消同一 ID 的后续请求。HTTP 的 `/cancel` 只接收当前请求 ID，调用方应为每次请求使用不同 ID。可对照[真实 HTTP 断连测试](../tests/test_service.py)和[工作线程测试](../tests/test_worker.py)。这两组测试用可控的设备替身检查先后关系。

### 设备与布局

| 路径 | 启用条件 | 验证入口 |
| --- | --- | --- |
| 标准原生批处理 | CPU、MPS 或 CUDA，使用支持的文本检查点 | [模型对照](../tests/test_text_integration.py) |
| Metal 直接分页注意力 | 原生 MPS、分页布局、显式 KV 预算和支持的头维度 | [分页与分叉](../tests/test_paged_kv.py) · [Metal 核函数](../tests/test_metal.py) |
| CUDA Graph 回放 | 原生 CUDA、静态布局、纯解码批次 | [图失效与槽位复用](../tests/test_native_qwen.py) |
| DeepInfer 调度适配器 | 兼容的原生扩展和单进程通信环境 | [配置与兼容性](../tests/test_config.py) · [原生接入](#可选的-deepinfer-调度器) |

## 实现与复用边界

| 层次 | Kaifra 负责 | 外部依赖 |
| --- | --- | --- |
| 服务和运行时 | 请求句柄、排队、取消、事件发布、HTTP、指标 | Python 标准库 |
| 调度 | 内置连续批处理、分块预算、请求回收、可选调度桥 | 选择 DeepInfer 时由其 C++ 调度器和逻辑块管理器做调度 |
| 原生模型 | 检查并打包权重、解码器层、RoPE、归一化、按需输出投影 | Safetensors 读取权重，Gemma 复用 Transformers 的 AutoConfig 和激活函数 |
| 模型执行 | 批次组织、KV 分配与更新、滑窗、前缀匹配、图缓存、采样，可选的 Metal 分页注意力、旋转位置编码和 Gemma 归一化核函数 | PyTorch 张量、矩阵乘法、SDPA、CUDA Graph、MPS 和 Metal 编译接口 |
| 文本和参考后端 | 模板调用、逐请求增量解码和统一提交逻辑 | Transformers、Tokenizers、Jinja，参考路径还使用 Transformers 模型前向 |

四个原生模型家族共用 [执行器](../kaifra/models/runner.py)、[注意力和 KV 存储](../kaifra/models/attention.py)、[权重加载](../kaifra/models/weights.py) 和 [采样](../kaifra/sampling.py)。Qwen、Llama 和 Mistral 共用 [稠密解码器](../kaifra/models/dense.py)。[Gemma](../kaifra/models/gemma.py) 实现其嵌入缩放、归一化、局部与全局注意力交替等差异。原生后端直接读单文件或分片 safetensors，无需先构造完整 Transformers 模型。

`--scheduler auto` 默认使用内置 `kaifra`，提供 `--deepinfer-source` 时沿用 DeepInfer。内置调度器先为每个解码请求保留一个 token，再把剩余的 `--prefill-chunk` 预算均分给预填充请求，短请求用不完的份额在同轮分给长请求。两种调度器共用执行、取消和提交检查。查看 `/ready` 中的 `capabilities` 可以确认实际调度器、后端、设备、注意力实现及缓存设置。

原生路径单独处理不产生输出的中间提示词块，省去其词表投影。单 token 解码按 KV 物理位置成批访问，静态布局的稀疏槽位按步长分组。起点相同、等长且槽位连续的预填充也可以合批。其余情况共享投影，按请求计算注意力。Qwen、Llama 和 Mistral 读取检查点的重复惩罚参数，历史包含完整提示词。默认 `--dtype auto` 跟随检查点。也可用 `--dtype float32`、`bfloat16` 或 `float16` 同时指定权重和 KV 精度，需设备支持。

`--attention auto` 在 CPU 和 MPS 上的原生 Llama 以及 Transformers 后端采用 `eager`，其他原生路径采用 `sdpa`。也可分别指定两种实现进行对照。MPS BF16 的 eager 路径保留单查询注意力的头布局，解码时把连续等长请求分组，减少填充及接近并列的候选出现数值偏差的机会。异长批次可能增加调用次数。

当前原生后端支持未量化的因果文本模型和默认全维 RoPE。各架构的注意力限制如下。

- Llama 使用全注意力，另支持 Llama 3 的 RoPE 频率缩放。
- 经典 Mistral 各层统一使用滑窗或全注意力。`sliding_window` 缺省为 4096，显式设为 `null` 时使用全注意力。暂不支持 Mixtral 或 Mistral 3 多模态模型。
- Qwen2 和 Qwen3 默认使用全注意力。启用 `use_sliding_window` 后读取逐层的 `layer_types`。缺少该字段时，从索引 `max_window_layers` 开始使用滑窗，层索引从 0 起算。
- Gemma 3 仅支持 `gemma3_text`，允许局部和全局注意力交替，暂不支持多模态输入和 logit softcapping。

## KV 缓存

滑窗层在处理足够宽的预填充块时，按 128 或 256 个查询分组。每组只访问覆盖这些查询的键和值，各层复用同一份小掩码。全局注意力层仍然读取完整历史。这项优化不改变调度器的分块和输出顺序。

- `--kv-layout static` 为默认布局。按需扩大 KV 池，滑窗层使用环形缓冲区，只保留一个窗口。如果增大序列长度时所有活动请求都在本批且没有保留前缀，可以同时回收空闲槽位。请求句柄不随物理位置变化。
- `--kv-layout grouped` 适合长短请求共存、内存紧张的情况。根据输入长度加输出上限划分容量档，最小档为 256，向上按 2 的幂取整并受上下文上限约束。各档按实际进度独立扩容，共用线性投影。不同档需要分开调用注意力，可能降低解码速度。此选项仅用于原生后端，当前不能与前缀复用或 CUDA Graph 组合。
- `--kv-layout paged` 使用 [分页存储](../kaifra/models/paged.py)，每页最多 128 个位置。全局层与滑窗层分开管理，滑窗层按页释放旧历史。预填充块跨过整个窗口时，直接读取本块投影，只把仍需保留的尾部页写进 KV 池。共享页在分叉写入时才复制。默认在每层按需拼接历史，再交给 PyTorch SDPA 或 eager 计算注意力。无共享时这一步可能增加开销。Apple GPU 可选用直接读页的解码核函数。仅支持原生后端，不能与 CUDA Graph 同用。
- `--share-prefill` 合并同一轮中历史相同、当前块相同且在同一 KV 池的预填充，包含最后一块。四条同时到达的相同短提示词可以只做一次主干前向。内置调度器按组分配均分后的剩余预算，若余量不够整组推进一个 token，会留给其他组或空置，避免拆散相同前缀。静态及分组布局复制 KV，分页布局共享页。输出投影前按请求顺序恢复隐藏向量，每条请求独立应用惩罚、采样和停止条件。未一起计算的历史不会在后续重新合并。可单独开启，也可与前缀缓存同时使用。
- `--prefix-cache` 需要内置调度器和原生后端。正常结束的请求将已处理的历史保留在空闲槽位，取消的请求不保留。分页布局还可复用活跃请求中已提交的提示词，排除执行中的计划、已取消的请求和生成的后缀。匹配按 token ID 进行。提示词完整命中且历史可恢复时，复用末层隐藏向量，再按本次请求执行输出投影、惩罚和采样。仅在允许会话之间共享缓存的可信环境中开启。
- 分页布局同时开启 `--prefix-cache` 和 `--kv-cache-mib` 时，依次提交不同文档也可保留多份历史。正在运行和空闲的槽位总数最多为 `--max-requests`。相同提示词或续写优先复用原槽位，其他文档可在空闲槽位分叉，超出预算时优先淘汰最早空闲的文档。不设置预算时不会为保留空闲历史额外扩充槽位。
- 静态布局下，滑窗层额外备份最多一个滑窗的旧 KV，CPU BF16 跨滑窗的部分命中按调度预算对齐。分页布局开启前缀缓存时多留一页滑窗历史。MPS BF16 的 Llama 在引擎空闲时，对超过一个分块的提示词按完整分块复用，完整命中仍可直接复用末层隐藏向量。历史不够时会缩短命中范围或重新计算。复用可能改变分块和批次形状，BF16 下即使贪心解码也可能改变输出。

### 同批共享与分叉

[四请求示例](../examples/shared_prefill.py)使用 SmolLM2 分词后，每条输入有 622 个 token。调度器按请求分配每步 256 个 token 的预算，四条请求各分到 64 个。前九步的内容完全相同，[前缀匹配](../kaifra/models/prefix.py)将每步的四行合为一行。最后一步四个问题不同，各自计算剩余 46 个 token。实际预填充合计 `9 × 64 + 4 × 46 = 760` 个 token。

分页布局让四条请求引用同一组 KV 页。分叉后，完整的共享页仍可共用，需要继续写入的尾页才复制。已经分叉的两条历史即使后来出现相同的文本，也会各自计算。[共享前向测试](../tests/test_shared_prefill.py) · [分页与写时复制测试](../tests/test_paged_kv.py)

`--prefill-budget scheduled` 是默认策略。实验选项 `--prefill-budget computed` 需要内置调度器及 `--share-prefill`，允许同组请求合用原本分给各行的预算，推进至共同前缀末端或预算上限。它会改变分块形状，低精度下可能改变输出。首页对照使用默认策略。

### 分页预算和排队

`--kv-cache-mib` 接受正整数，对应 Python 的 `ServiceConfig(kv_layout="paged", kv_cache_bytes=...)`，默认不设置上限。调度前按提示词长度和 `max_tokens` 估计最后一个写入位置。估计包含滑窗、分块和可能的写时复制。复用已写满的前缀页时，只有确认该页会一直保留到各自的最后一次写入，才会合并预留。未写满或滑窗内可能释放的页仍按各请求独占计算。预算不足时优先淘汰最早空闲的前缀。

单条请求超出预算会抛出 `ValueError`，HTTP 返回 400。只有并发时才超出预算，HTTP 会按到达顺序排队，已有请求结束或新的前缀页写满后重试。队列满或超过 `--admission-timeout` 返回 429。同步提交会抛出 `kaifra.KVCapacityError`，可以继续 `step()` 推进已有请求，等 `engine.admission_state` 变化后重试。该异常不会使引擎失效。

默认在最后一个请求退出时释放 KV，开启前缀缓存或 CUDA Graph 时可能保留至关闭。Metal 分页注意力会预分配缓存并保留至引擎关闭。预算和 KV 指标仅涵盖常驻的键值张量。权重、临时拼接、激活、隐藏向量、图和设备分配器开销仍需另留内存。以下指标来自 `/metrics`，表中省略统一的 `kaifra_` 前缀。

| 指标 | 含义 |
| --- | --- |
| `kv_pool_bytes`、`kv_pool_peak_bytes` | 当前在用 KV 页或槽位容量与运行以来的峰值，含保留的前缀 |
| `kv_page_size` | 每页的 token 数。全滑窗模型按窗口缩短页长，通常在 32 到 128 之间，且不超过上下文容量 |
| `kv_arena_bytes`、`paged_direct_tokens_total` | 直接分页解码预分配的字节数和直接读页的累计 token 数，含单 token 提示词块 |
| `metal_matvec_tokens_total` | 在不同长度的解码请求之间共享投影权重读取的累计 token 数 |
| `kv_cache_budget_bytes`、`kv_reserved_bytes` | 配置的分页上限和活跃请求的预留总量 |
| `kv_shared_reserved_bytes_saved` | 已写满且可长期保留的共享前缀页省去的重复预留 |
| `kv_shared_bytes_saved`、`kv_pages_copied_total` | 当前共享页节省的字节和累计写时复制页数 |
| `kv_cache_evictions_total`、`kv_admission_waits_total` | 预算触发的额外空闲前缀淘汰数和因 KV 预算等待过的请求数 |
| `prefix_cache_hits_total`、`prefix_cache_live_hits_total` | 命中总次数及其中命中活跃请求的次数 |
| `prefix_cache_tokens_total`、`prefix_cache_hidden_hits_total` | 跳过调度的前缀 token 数及另外省去末 token 前向的次数 |
| `prefill_shared_tokens_total` | 同批合并省去的预填充 token 数，含最后一块 |
| `admission_seconds_sum`、`admission_seconds_count` | 成功接收请求从进入工作队列到拿到句柄的累计秒数和次数，含分词 |
| `admission_cancelled_total`、`requests_cancelled_total` | 取得句柄前撤回的请求数、执行中成功取消的请求数。等待超时另计入 `admission_timeouts_total` |

## Apple Metal

`--device mps --backend native --metal-kernels` 开启 [Kaifra 的 Metal 核函数](../kaifra/models/metal.py)。需要提供 `torch.mps.compile_shader` 的 PyTorch。该选项把所有原生架构的 Q、K 旋转位置编码合到一次调用里，并合并 Gemma 归一化的缩放和类型转换。均方值仍由 PyTorch 以 FP32 计算。默认关闭，编译失败时直接报错。去掉此选项即可对照同一设备上的普通 PyTorch 路径。

`--attention metal` 可独立开启 [直接分页解码](../kaifra/models/paged.metal)，也可与 `--metal-kernels` 组合。要求原生 MPS、`torch.mps.compile_shader`、分页布局、显式缓存预算，注意力头维度须为 32、64、128 或 256。启动时按预算分配一块 KV 存储，向下取整到单层整页，至少能容纳各层一页。实际分配看 `kv_arena_bytes`，其中使用量看 `kv_pool_bytes`。

```sh
kaifra generate --checkpoint "$GEMMA_CHECKPOINT" --backend native --device mps \
  --kv-layout paged --kv-cache-mib 64 --attention metal --metal-kernels \
  --prompt "What is the capital of France?" --json
```

单 token 查询直接读取页表、写入新 KV。通常用一次在线 softmax 完成注意力。BF16 Llama 为保留 eager 的分数与概率舍入，在两次 Metal 调用间用 PyTorch 做 FP32 softmax，暂存与上下文长度成正比的分数和概率。多 token 预填充仍按模型默认方式运行。短请求未必更快，接近并列的候选也可能因浮点求和顺序产生不同输出。可用相同分块和缓存设置对照 `--attention auto`。

同时开启 `--metal-kernels` 和 `--attention metal` 时，BF16 Llama 的 2 至 4 条异长纯解码请求可以使用[批量矩阵向量乘法](../kaifra/models/matvec.metal)。每条请求沿用单行投影的累加顺序，多条请求共享权重读取。要求投影无偏置，隐藏维度与前馈层中间维度都是 8 的倍数。其他异长 BF16 Llama 请求继续按长度分组。

## CUDA Graph

`--cuda-graph` 可在原生 CUDA 后端显式开启。纯解码批次按实际槽位序列、上下文长度档和滑窗状态缓存至多 8 张图，支持连续和稀疏槽位。预填充和混合批次仍走普通执行。新形状有预热和捕获开销，KV 扩容前会清空图。解码器内部 Python 钩子只在执行 Python 前向时触发，输出头和采样仍按实际请求执行。

`/metrics` 提供 `kaifra_cuda_graph_captures_total`、`kaifra_cuda_graph_replays_total`、`kaifra_cuda_graph_evictions_total` 和 `kaifra_cuda_graph_entries`。捕获失败会报告执行错误。

## 可选的 DeepInfer 调度器

[DeepInfer 适配器](../kaifra/native.py) 负责加载扩展、管理单进程 Gloo 通信组、转换 C++ 调度结果及回收逻辑块。它与内置调度器共用同一套批次执行校验。需要 Linux、支持 Gloo 的 PyTorch、匹配的 CUDA 工具链以及 C++20 编译器。已有独立构建目录时，用 `--deepinfer-extension` 指向包含 `_C*.so` 的目录。[兼容源码](https://github.com/deepseek-ai/DeepInfer/tree/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01)

```sh
python -m pip install setuptools wheel ninja
export DEEPINFER_SRC="$VIRTUAL_ENV/DeepInfer"
git clone https://github.com/deepseek-ai/DeepInfer.git "$DEEPINFER_SRC"
git -C "$DEEPINFER_SRC" checkout 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01
(cd "$DEEPINFER_SRC" && DEEPINFER_ACCELERATOR=nvidia python setup.py build_ext --inplace)
kaifra serve --checkpoint "$CHECKPOINT" --deepinfer-source "$DEEPINFER_SRC" --device cuda
```
