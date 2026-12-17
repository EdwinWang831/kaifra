"""Qwen2 and Qwen3 adapters for the native dense decoder."""

from pathlib import Path

import torch

from .dense import (
    DenseConfig,
    DenseForCausalLM,
    RMSNorm,
    load_dense_model,
)
from .dense import DenseModel as NativeQwenModel

__all__ = [
    "NativeQwenForCausalLM",
    "NativeQwenModel",
    "QwenConfig",
    "RMSNorm",
    "load_qwen_model",
]


class QwenConfig(DenseConfig):
    supported_types = ("qwen2", "qwen3")


class NativeQwenForCausalLM(DenseForCausalLM):
    """Qwen2 with projection biases or Qwen3 with query/key normalization."""


def load_qwen_model(
    checkpoint: str | Path,
    device: str | torch.device,
    *,
    dtype: str | torch.dtype = "auto",
    max_rope_len: int | None = None,
) -> NativeQwenForCausalLM:
    return load_dense_model(
        NativeQwenForCausalLM,
        QwenConfig.from_checkpoint(checkpoint),
        checkpoint,
        device,
        dtype=dtype,
        max_rope_len=max_rope_len,
    )
