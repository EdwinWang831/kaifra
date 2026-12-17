"""Shared operations for packed text models."""

import torch
import torch.nn.functional as F

_HAS_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype")


def down_projection(features: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Wide FFN reductions on CUDA can round differently for a single row and
    # a batch. Keep the result in FP32 until the final cast without changing
    # process-wide cuBLAS settings. Older PyTorch versions lack out_dtype.
    if _HAS_MM_OUT_DTYPE and features.is_cuda and features.dtype == torch.bfloat16:
        return torch.mm(features, weight.T, out_dtype=torch.float32).to(features.dtype)
    return F.linear(features, weight)


def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Use the reference matmul shapes and rounding for multi-token attention."""
    _, heads, width, dim = q.shape
    if enable_gqa:
        groups = heads // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    # Separating these operations preserves the checkpoint dtype at each
    # rounding boundary. Fused SDPA can pick a different near-tied token.
    scores = (q @ k.transpose(-1, -2)) * (dim**-0.5 if scale is None else scale)
    if is_causal:
        attn_mask = torch.ones(
            width, k.shape[2], dtype=torch.bool, device=q.device
        ).tril_()
    if attn_mask is not None:
        scores.masked_fill_(~attn_mask, float("-inf"))
    probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return probs @ v
