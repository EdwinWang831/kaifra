"""Service settings and file checks for local text checkpoints."""

import json
from dataclasses import dataclass
from pathlib import Path

from .native import extension_file

QWEN_CAUSAL_LMS = {"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM"}
DENSE_CAUSAL_LMS = {
    **QWEN_CAUSAL_LMS,
    "llama": "LlamaForCausalLM",
    "mistral": "MistralForCausalLM",
}
MODEL_FAMILIES = {
    "gemma3_text": "gemma",
    **{kind: "qwen" if kind in QWEN_CAUSAL_LMS else kind for kind in DENSE_CAUSAL_LMS},
}
DEVICES = ("cuda", "cpu", "mps")
DTYPES = ("auto", "float32", "bfloat16", "float16")
ATTENTION_IMPLS = ("auto", "sdpa", "eager", "metal")
KV_LAYOUTS = ("static", "grouped", "paged")
PREFILL_BUDGETS = ("scheduled", "computed")
EXECUTION_BACKENDS = ("auto", "native", "transformers")


@dataclass(frozen=True)
class ServiceConfig:
    checkpoint: Path
    deepinfer_source: Path | None = None
    deepinfer_extension: Path | None = None
    device: str = "cuda"
    port: int = 8000
    model: str | None = None
    capacity: int = 2048
    max_requests: int = 2
    queue_size: int = 4
    prefill_chunk: int = 128
    admission_timeout: float = 30.0
    backend: str = "auto"
    cuda_graph: bool = False
    scheduler: str = "auto"
    prefix_cache: bool = False
    attention_impl: str = "auto"
    kv_layout: str = "static"
    share_prefill: bool = False
    dtype: str = "auto"
    kv_cache_bytes: int | None = None
    metal_kernels: bool = False
    prefill_budget: str = "scheduled"

    @property
    def scheduler_name(self):
        if self.scheduler != "auto":
            return self.scheduler
        return "deepinfer" if self.deepinfer_source is not None else "kaifra"

    def __post_init__(self):
        if self.scheduler not in ("auto", "kaifra", "deepinfer"):
            raise ValueError("scheduler must be auto, kaifra, or deepinfer")
        if self.deepinfer_source is None and (
            self.scheduler == "deepinfer" or self.deepinfer_extension is not None
        ):
            raise ValueError("DeepInfer requires --deepinfer-source")
        if self.device not in DEVICES:
            raise ValueError("device must be cpu, cuda or mps")
        if self.dtype not in DTYPES:
            raise ValueError("dtype must be auto, float32, bfloat16 or float16")
        if self.attention_impl not in ATTENTION_IMPLS:
            raise ValueError(f"attention_impl must be one of {ATTENTION_IMPLS}")
        if self.backend not in EXECUTION_BACKENDS:
            raise ValueError("backend must be auto, native, or transformers")
        if type(self.metal_kernels) is not bool:
            raise ValueError("metal_kernels must be a boolean")
        if self.metal_kernels and (
            self.device != "mps" or self.backend == "transformers"
        ):
            raise ValueError("Metal kernels require --device mps and a native backend")
        if self.kv_layout not in KV_LAYOUTS:
            raise ValueError("kv_layout must be static, grouped or paged")
        if self.kv_cache_bytes is not None:
            if type(self.kv_cache_bytes) is not int or self.kv_cache_bytes <= 0:
                raise ValueError("KV cache budget must be a positive integer")
            if self.kv_layout != "paged":
                raise ValueError("KV cache budget requires --kv-layout paged")
        if type(self.share_prefill) is not bool:
            raise ValueError("share_prefill must be a boolean")
        if self.share_prefill and self.backend == "transformers":
            raise ValueError("shared prefill requires a native backend")
        if self.prefill_budget not in PREFILL_BUDGETS:
            raise ValueError("prefill budget must be scheduled or computed")
        if self.prefill_budget == "computed" and (
            not self.share_prefill or self.scheduler_name != "kaifra"
        ):
            raise ValueError(
                "computed prefill budget requires --share-prefill and --scheduler kaifra"
            )
        if self.kv_layout == "paged" and (
            self.backend == "transformers" or self.cuda_graph
        ):
            raise ValueError("paged KV requires a native backend without CUDA graphs")
        if self.attention_impl == "metal" and (
            self.device != "mps" or self.kv_cache_bytes is None
        ):
            raise ValueError(
                "Metal attention requires --device mps --kv-layout paged --kv-cache-mib N"
            )
        if self.kv_layout == "grouped" and (
            self.backend == "transformers" or self.prefix_cache or self.cuda_graph
        ):
            raise ValueError(
                "grouped KV requires a native backend without prefix reuse or CUDA graphs"
            )
        if type(self.prefix_cache) is not bool:
            raise ValueError("prefix_cache must be a boolean")
        if self.prefix_cache and (
            self.scheduler_name != "kaifra" or self.backend == "transformers"
        ):
            raise ValueError(
                "prefix reuse requires --scheduler kaifra and a native backend"
            )
        if type(self.cuda_graph) is not bool:
            raise ValueError("cuda_graph must be a boolean")
        if self.cuda_graph and (
            self.device != "cuda" or self.backend == "transformers"
        ):
            raise ValueError("CUDA graphs require --device cuda and a native backend")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("port must be in 0..65535")
        if type(self.capacity) is not int or not 16 <= self.capacity <= 131072:
            raise ValueError("context capacity must be in 16..131072, including output")
        if type(self.max_requests) is not int or not 1 <= self.max_requests <= 64:
            raise ValueError("max requests must be in 1..64")
        if type(self.queue_size) is not int or not 0 <= self.queue_size <= 128:
            raise ValueError("queue size must be in 0..128")
        if (
            type(self.prefill_chunk) is not int
            or self.prefill_chunk < 16
            or self.prefill_chunk % 16
        ):
            raise ValueError("prefill chunk must be a positive multiple of 16")
        if self.prefill_chunk < self.max_requests:
            raise ValueError("prefill chunk must be at least max requests")
        if not 0 < self.admission_timeout <= 300:
            raise ValueError("admission timeout must be in (0, 300] seconds")
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model.strip()
        ):
            raise ValueError("served model name must be nonempty")


def _has_weights(checkpoint):
    if (checkpoint / "model.safetensors").is_file():
        return True
    try:
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        mapping = index["weight_map"]
        return (
            isinstance(mapping, dict)
            and bool(mapping)
            and all(
                isinstance(shard, str)
                and shard.endswith(".safetensors")
                and (checkpoint / shard).is_file()
                for shard in set(mapping.values())
            )
        )
    except (OSError, UnicodeError, ValueError, TypeError, KeyError):
        return False


def inspect_checkpoint(config):
    checkpoint = config.checkpoint
    try:
        model = json.loads((checkpoint / "config.json").read_text())
    except (OSError, UnicodeError, ValueError):
        model = {}
    if not isinstance(model, dict):
        model = {}
    model_type = model.get("model_type")
    if not isinstance(model_type, str):
        model_type = None
    if model_type in DENSE_CAUSAL_LMS:
        family = MODEL_FAMILIES[model_type]
        architectures = model.get("architectures")
        model_checks = {
            f"{family}_causal_lm_config": architectures is None
            or (
                isinstance(architectures, list)
                and DENSE_CAUSAL_LMS[model_type] in architectures
            ),
            "unquantized_weights": not model.get("quantization_config"),
        }
    else:
        model_checks = {"gemma3_text_config": model_type == "gemma3_text"}
    checks = {
        **model_checks,
        "tokenizer": (checkpoint / "tokenizer.json").is_file(),
        "safetensors_weights": _has_weights(checkpoint),
    }
    if config.scheduler_name == "deepinfer":
        source = config.deepinfer_source / "deepinfer"
        checks["deepinfer_source"] = (source / "__init__.py").is_file()
        checks["deepinfer_extension"] = (
            extension_file(config.deepinfer_extension or source) is not None
        )
    return model_type, checks


def inspect_files(config):
    return inspect_checkpoint(config)[1]
