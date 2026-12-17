"""Rotary position embeddings for packed text batches."""

import math
from dataclasses import dataclass
from typing import Self

import torch
from torch import nn


@dataclass(frozen=True)
class Llama3Scaling:
    factor: float
    low: float
    high: float
    original_context: int

    @classmethod
    def from_dict(cls, config: dict) -> Self:
        values = [
            config.get(k) for k in ("factor", "low_freq_factor", "high_freq_factor")
        ]
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
            raise ValueError("invalid Llama 3 RoPE frequency factors")
        factor, low, high = values
        context = config.get("original_max_position_embeddings")
        if factor < 1 or not 0 < low < high or type(context) is not int or context < 1:
            raise ValueError("invalid Llama 3 RoPE scaling or original context")
        return cls(factor, low, high, context)

    def apply(self, frequencies: torch.Tensor) -> torch.Tensor:
        # Short wavelengths stay intact. Long wavelengths stretch by factor,
        # with a linear blend based on cycles in the original context.
        cycles = self.original_context / (2 * math.pi / frequencies)
        blend = ((cycles - self.low) / (self.high - self.low)).clamp(0, 1)
        return (1 - blend) * frequencies / self.factor + blend * frequencies


class RotaryEmbedding(nn.Module):
    """Precomputed FP32-generated rotary cos/sin tables for ragged batches."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        rope_theta: float,
        *,
        initial_len: int,
        device: torch.device,
        dtype: torch.dtype,
        scaling: Llama3Scaling | None = None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = float(rope_theta)
        self._dtype = dtype
        # MPS pow rounds some inverse frequencies differently from the CPU
        # constants used by Transformers. The phase error grows with position.
        freq_device = torch.device("cpu") if device.type == "mps" else device
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32, device=freq_device)
                / head_dim
            )
        )
        if scaling is not None:
            inv_freq = scaling.apply(inv_freq)
        self.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
        self._table_len = 0
        self.register_buffer(
            "cos_cache",
            torch.empty(0, head_dim, device=device, dtype=dtype),
            persistent=False,
        )
        self.register_buffer(
            "sin_cache",
            torch.empty(0, head_dim, device=device, dtype=dtype),
            persistent=False,
        )
        self._build_cache(min(max_position_embeddings, max(1, initial_len)))

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cache = emb.cos().to(dtype=self._dtype)
        self.sin_cache = emb.sin().to(dtype=self._dtype)
        self._table_len = seq_len

    def forward(
        self, positions: torch.Tensor, max_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if max_pos >= self._table_len:
            if max_pos >= self.max_position_embeddings:
                raise ValueError("position exceeds max_position_embeddings")
            new_len = min(
                self.max_position_embeddings,
                max(max_pos + 1, self._table_len * 2),
            )
            self._build_cache(new_len)
        return (
            self.cos_cache[positions].unsqueeze(1),
            self.sin_cache[positions].unsqueeze(1),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)
