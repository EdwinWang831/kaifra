"""Request-local categorical sampling shared by both model backends."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Sampler:
    temperature: float
    top_p: float
    top_k: int | None
    rng: Random


def make_sampler(temperature=0, top_p=1.0, top_k=None, seed=None) -> Sampler | None:
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a number in [0, 2]")
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("top_p must be a number in (0, 1]")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer")
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < 1 << 63):
        raise ValueError("seed must be a signed 64-bit integer")
    if temperature == 0 or top_k == 1:
        return None
    # Random(-n) and Random(n) otherwise have identical streams.
    rng = Random(None if seed is None else seed % (1 << 64))
    return Sampler(float(temperature), float(top_p), top_k, rng)


def sample_tokens(scores: torch.Tensor, samplers: list[Sampler | None]) -> torch.Tensor:
    """Return one token per row after repetition penalties, in scheduler order."""
    if not any(samplers):
        return scores.argmax(dim=-1)

    import torch

    groups = {}
    for row, sampler in enumerate(samplers):
        if sampler is not None:
            key = (sampler.temperature, sampler.top_p, sampler.top_k)
            # Draw once per request, independent of slot order or other requests.
            # A 24-bit fraction stays strictly below 1 in FP32.
            groups.setdefault(key, []).append(
                (row, sampler.rng.getrandbits(24) * 2**-24)
            )
    result = None
    for (temperature, top_p, top_k), rows in groups.items():
        whole_batch = len(rows) == len(samplers)
        indices, draws = zip(*rows, strict=True)
        if whole_batch:
            logits = scores
        else:
            if result is None:
                result = scores.argmax(dim=-1)
            index = torch.tensor(indices, device=scores.device, dtype=torch.long)
            logits = scores.index_select(0, index)

        token_ids = None
        if top_k is not None and top_k < scores.shape[-1]:
            logits, token_ids = logits.topk(top_k, dim=-1)
        elif top_p < 1:
            logits, token_ids = logits.sort(dim=-1, descending=True, stable=True)

        # Inverse CDF avoids drawing a vocabulary-sized noise tensor per row.
        # Center before scaling so low temperatures cannot overflow the maximum.
        values = logits.float()
        centered = values - values.amax(dim=-1, keepdim=True)
        weights = (centered / max(temperature, torch.finfo(torch.float32).tiny)).exp_()
        cdf = weights.cumsum(dim=-1)
        mass = cdf[:, -1:]
        if top_p < 1:
            last = torch.searchsorted(cdf, mass * top_p)
            mass = cdf.gather(1, last)
        uniform = torch.tensor(draws, device=scores.device, dtype=torch.float32)[
            :, None
        ]
        pick = torch.searchsorted(cdf, mass * uniform, right=True)
        if token_ids is not None:
            pick = token_ids.gather(1, pick)
        if whole_batch:
            return pick.flatten()
        result.index_copy_(0, index, pick.flatten())
    return result
