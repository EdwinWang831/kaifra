"""Standalone native PyTorch model implementations and batched runners."""

from .gemma import NativeGemmaForCausalLM, load_native_gemma_backend
from .llama import LlamaConfig, NativeLlamaForCausalLM, load_native_llama_backend
from .mistral import (
    MistralConfig,
    NativeMistralForCausalLM,
    load_native_mistral_backend,
)
from .qwen import (
    NativeQwenForCausalLM,
    NativeQwenModel,
    QwenConfig,
    load_qwen_model,
)
from .runner import (
    AttentionBackend,
    AttentionBatchMeta,
    BatchedTextBackend,
    NativeRequestState,
    StaticSDPAAttentionBackend,
    load_native_qwen_backend,
)

NATIVE_BACKENDS = {
    "gemma": load_native_gemma_backend,
    "llama": load_native_llama_backend,
    "mistral": load_native_mistral_backend,
    "qwen": load_native_qwen_backend,
}

__all__ = [
    "AttentionBackend",
    "AttentionBatchMeta",
    "BatchedTextBackend",
    "LlamaConfig",
    "MistralConfig",
    "NATIVE_BACKENDS",
    "NativeGemmaForCausalLM",
    "NativeLlamaForCausalLM",
    "NativeMistralForCausalLM",
    "NativeQwenForCausalLM",
    "NativeQwenModel",
    "NativeRequestState",
    "QwenConfig",
    "StaticSDPAAttentionBackend",
    "load_native_gemma_backend",
    "load_native_llama_backend",
    "load_native_mistral_backend",
    "load_native_qwen_backend",
    "load_qwen_model",
]
