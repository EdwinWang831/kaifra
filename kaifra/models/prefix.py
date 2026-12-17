"""Exact token-prefix matching within a prefill batch and across idle KV slots."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from itertools import chain

import torch

_TOKEN_BYTES = array("Q").itemsize


def prefix_key(ids) -> bytes:
    """An exact, fixed-width key for validated, nonnegative torch.long IDs."""
    return array("Q", ids).tobytes()


def _common_length(key: bytes, other: bytes, low: int, high: int) -> int:
    """Search only the unverified portion, always splitting at a token boundary."""
    if other.startswith(key[: high * _TOKEN_BYTES]):
        return high
    while high - low > 1:
        mid = (low + high) // 2
        start = low * _TOKEN_BYTES
        if other.startswith(key[start : mid * _TOKEN_BYTES], start):
            low = mid
        else:
            high = mid
    return low


@dataclass(frozen=True)
class WindowBackup:
    """Old ring entries overwritten by a prompt tail and its generated tokens."""

    start: int
    indices: torch.Tensor
    values: tuple[torch.Tensor, ...]

    @classmethod
    def save(cls, buffers: tuple[torch.Tensor, ...], start: int, end: int):
        window = buffers[0].shape[1]
        count = min(end - start, window)
        indices = torch.arange(start, start + count, device=buffers[0].device) % window
        return cls(start, indices, tuple(b.index_select(1, indices) for b in buffers))

    def restore(self, buffers: tuple[torch.Tensor, ...], position: int) -> None:
        # Writes before the fork are still part of this prefix. Restore only
        # the displaced older keys beyond it, in their original physical slots.
        offset = max(0, position - self.start)
        for dest, src in zip(buffers, self.values, strict=True):
            dest.index_copy_(1, self.indices[offset:], src[:, offset:])


@dataclass(frozen=True)
class CachedPrefix:
    key: bytes
    # Active requests already know their full prompt. Only committed KV is valid.
    length: int
    backup: WindowBackup | None
    prompt_size: int
    prompt_hidden: torch.Tensor | None
    earliest: int = 0

    def reusable(self, length: int, window: int) -> int:
        if length < self.earliest:
            return 0
        # A query at n needs only window-1 old keys. The current ring can
        # always serve the last cached token or the next one.
        if not window or self.length <= window or length >= self.length - 1:
            return length
        if self.backup is None:
            return 0
        start = self.backup.start
        if start > window and length < start - 1:
            return 0
        # More than one wrap since the backup lost intermediate keys. Resume
        # at the backup instead of joining non-adjacent pieces of history.
        if self.length > start + window:
            return min(start, length)
        return length


@dataclass
class WindowPlan:
    """Window state for an admitted request, discarded on cancellation."""

    resume: int
    end: int
    restore_from: WindowBackup | None = None
    backup: WindowBackup | None = None


class SlotPrefixes:
    """A slot is reusable from successful retirement until its next admission."""

    def __init__(self, window: int):
        self.window = window
        self.entries: dict[int, CachedPrefix] = {}
        self.lookups = 0
        self.hits = 0
        self.reused = 0
        self.restores = 0
        self.hidden_hits = 0

    def match(
        self, key: bytes, *, alignment: int = 1, live=()
    ) -> tuple[int | None, int, torch.Tensor | None]:
        best_slot, best = None, 0
        size = len(key) // _TOKEN_BYTES
        needed = key[:_TOKEN_BYTES]
        # The scheduler still submits the last prompt token for a prediction.
        # An exact replay may already have both its KV and its final hidden row.
        limit = (size - 1) // alignment * alignment
        for slot, cached in chain(self.entries.items(), live):
            replay = (
                cached.prompt_hidden is not None
                and cached.prompt_size == size
                and cached.length >= size
                and cached.reusable(size, self.window) == size
                and cached.reusable(size - 1, self.window) == size - 1
            )
            end = size if replay else min(limit, cached.length)
            # A contender must match at least one more token than the current
            # best, including when an exact hidden replay wins a tie.
            if end <= best or not cached.key.startswith(needed):
                continue
            length = _common_length(key, cached.key, best + 1, end)
            if length == size:
                return slot, size - 1, cached.prompt_hidden
            length -= length % alignment
            length = cached.reusable(length, self.window)
            if length % alignment:
                # An older window backup can precede the desired boundary.
                length = cached.reusable(length - length % alignment, self.window)
            if length > best:
                best_slot, best = slot, length
                needed = key[: (best + 1) * _TOKEN_BYTES]
        return best_slot, best, None

    def take(
        self, slot: int, position: int, end: int, *, replay: bool
    ) -> WindowPlan | None:
        # A lookup may be retried while waiting for paged KV capacity.
        self.lookups += 1
        if position or replay:
            self.hits += 1
            self.reused += position
        cached = self.entries.pop(slot, None)
        if not self.window:
            return None
        plan = WindowPlan(position, end)
        if (not position and not replay) or cached is None or cached.backup is None:
            return plan
        saved = cached.backup
        if position < cached.length - 1:
            plan.restore_from = saved
        # Retain the old fork point through repeated requests if all potential
        # overwrites are covered, including those after the current prompt.
        if position >= saved.start and saved.indices.numel() >= min(
            self.window, end - saved.start
        ):
            plan.backup = saved
        return plan

    def metrics(self) -> dict[str, int]:
        return {
            "prefix_cache_lookups_total": self.lookups,
            "prefix_cache_hits_total": self.hits,
            "prefix_cache_tokens_total": self.reused,
            "prefix_cache_window_restores_total": self.restores,
            "prefix_cache_hidden_hits_total": self.hidden_hits,
            "prefix_cache_entries": len(self.entries),
        }


def coalesce_chunks(items, attention):
    """Group equal prompt chunks after identical history, preserving row order."""
    unique, groups, indices = [], {}, []
    for row, state in items:
        parent = state.shared_prefix
        state.shared_prefix = None
        if not row.prompt or (row.position and parent is None):
            indices.append(len(unique))
            unique.append((row, state))
            continue
        # The preceding shared update represents the entire common history.
        # Diverged or independently cached rows cannot rejoin.
        pool, slot = attention.physical_slot(state.slot)
        key = (pool, parent, row.token_ids)
        if key not in groups:
            groups[key] = (len(unique), [])
            unique.append((row, state))
        index, rows = groups[key]
        indices.append(index)
        rows.append((row, state, slot))

    copies = []
    for (pool, _, _), (_, rows) in groups.items():
        if len(rows) == 1:
            continue
        if not rows[0][0].last_prompt_chunk:
            tag = object()
            for _, state, _ in rows:
                state.shared_prefix = tag
        copies.append((pool, rows))
    return unique, copies, indices
