"""KV allocation and attention for packed text batches."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..sampling import Sampler
from ..scheduler import BridgeError, WorkRow
from .cuda_graph import DecodeGraphs
from .ops import eager_attention
from .prefix import WindowPlan

if TYPE_CHECKING:
    from transformers import Gemma3TextConfig

    from .dense import DenseConfig


@dataclass
class NativeRequestState:
    slot: int
    position: int = 0
    released: bool = False
    needs_seen_reset: bool = False
    cached_history: tuple[int, ...] = ()
    prompt_key: bytes = b""
    window_plan: WindowPlan | None = None
    sampler: Sampler | None = None
    shared_prefix: object | None = None
    prompt_hidden: torch.Tensor | None = None


@dataclass(frozen=True)
class _WindowTile:
    queries: slice
    keys: slice
    mask: torch.Tensor


PrefillMask = torch.Tensor | tuple[_WindowTile, ...] | None


@dataclass(frozen=True)
class _RowSlice:
    start: int
    end: int
    slot: int
    past_len: int
    q_len: int
    attn_mask: torch.Tensor | None
    local_mask: PrefillMask


@dataclass(frozen=True)
class AttentionBatchMeta:
    mode: str  # decode_contiguous, decode_sparse, prefill_homogeneous, ragged
    s_min: int = 0
    s_max: int = 0
    batch_size: int = 0
    max_kv_len: int = 0
    uniform_pos: int | None = None
    slot_idx: torch.Tensor | None = None
    pos_idx: torch.Tensor | None = None
    decode_mask: torch.Tensor | None = None
    prefill_mask: torch.Tensor | None = None
    q_len: int = 0
    rows: tuple[_RowSlice, ...] = ()
    local_pos_idx: torch.Tensor | None = None
    local_mask: PrefillMask = None
    runs: tuple[tuple[slice, slice], ...] = ()
    groups: tuple[
        tuple[slice, StaticSDPAAttentionBackend, AttentionBatchMeta], ...
    ] = ()


def _slot_runs(slots: list[int]) -> tuple[tuple[slice, slice], ...]:
    """Pair rows with strided KV views. Never copy history or read a vacant slot."""
    runs = []
    first = 0
    while first < len(slots):
        end = first + 1
        stride = slots[end] - slots[first] if end < len(slots) else 1
        while end < len(slots) and slots[end] - slots[end - 1] == stride:
            end += 1
        runs.append(
            (slice(first, end), slice(slots[first], slots[end - 1] + 1, stride))
        )
        first = end
    return tuple(runs)


class AttentionBackend:
    """Attention and KV storage interface shared by native decoders."""

    def allocate_slot(self) -> int:
        raise NotImplementedError

    def release_slot(self, slot: int) -> None:
        raise NotImplementedError

    def metrics(self) -> dict[str, int]:
        return {}

    @property
    def active_slot_count(self) -> int:
        raise NotImplementedError

    def prepare_batch(
        self, active_items: list[tuple[WorkRow, NativeRequestState]]
    ) -> AttentionBatchMeta:
        raise NotImplementedError

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_meta: AttentionBatchMeta,
    ) -> torch.Tensor:
        raise NotImplementedError


class TorchAttentionBackend(AttentionBackend):
    """Shared head layout, masks and PyTorch kernels for native KV storage."""

    def __init__(self, config, capacity, *, device, dtype, attention_impl):
        self._attend = (
            eager_attention
            if attention_impl == "eager"
            else F.scaled_dot_product_attention
        )
        scalar = getattr(config, "query_pre_attn_scalar", None)
        self.scale = scalar**-0.5 if scalar is not None else None
        self.sliding_layers = frozenset(
            i
            for i, kind in enumerate(getattr(config, "layer_types", ()))
            if kind == "sliding_attention"
        )
        self.window = config.sliding_window if self.sliding_layers else 0
        self.num_layers = config.num_hidden_layers
        self.all_local = len(self.sliding_layers) == self.num_layers
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.enable_gqa = self.num_heads != self.num_kv_heads
        # Fold GQA groups into query length to avoid expanding decode KV.
        # MPS eager matmul needs the original single-query shape to preserve
        # BF16 reductions near ties, even when the inputs are identical.
        self.decode_gqa = (
            self.enable_gqa and device.type == "mps" and attention_impl == "eager"
        )
        self.decode_shape = (
            (self.num_heads, 1, self.head_dim)
            if self.decode_gqa
            else (self.num_kv_heads, self.num_kv_groups, self.head_dim)
        )
        self.capacity = capacity
        self.device = device
        self.dtype = dtype

    def _causal_mask(self, past: int, width: int) -> torch.Tensor | None:
        if self.all_local and past + width > self.window:
            # No global layer consumes the full-length mask. Local queries
            # have a separate mask over at most window-1 previous keys.
            return None
        if width == 1 or (past == 0 and self._attend is not eager_attention):
            return None
        keys = torch.arange(past + width, device=self.device)
        # A chunk after cached tokens needs lower-right causal alignment.
        return (keys <= keys[past:, None])[None, None]

    def _local_mask(self, past: int, width: int) -> PrefillMask:
        if not self.window or width == 1 or past + width <= self.window:
            return None
        # Old keys are in chronological order for a multi-token chunk. Its
        # first query needs at most window-1 old keys, even after many wraps.
        offset = min(past, self.window - 1)
        if width >= max(512, 2 * self.window):
            # Share one small mask across all tiles and layers. Crop its
            # left edge when the first queries have less than a window of KV.
            tile = 128 if self.window <= 128 else 256
            history = self.window - 1
            keys = torch.arange(history + tile, device=self.device)
            queries = keys[history:, None]
            mask = ((keys <= queries) & (keys > queries - self.window))[None, None]
            tiles = []
            for start in range(0, width, tile):
                end = min(start + tile, width)
                first = start + offset - history
                tiles.append(
                    _WindowTile(
                        slice(start, end),
                        slice(max(0, first), end + offset),
                        mask[
                            :, :, : end - start, max(0, -first) : history + end - start
                        ],
                    )
                )
            return tuple(tiles)
        queries = torch.arange(offset, offset + width, device=self.device)
        keys = torch.arange(offset + width, device=self.device)
        allowed = (keys <= queries[:, None]) & (keys > queries[:, None] - self.window)
        return allowed[None, None]

    def _prefill(self, q, k, v, mask: PrefillMask):
        if isinstance(mask, tuple):
            return torch.cat(
                [
                    self._attend(
                        q[:, :, tile.queries],
                        k[:, :, tile.keys],
                        v[:, :, tile.keys],
                        attn_mask=tile.mask,
                        scale=self.scale,
                        enable_gqa=self.enable_gqa,
                    )
                    for tile in mask
                ],
                dim=2,
            )
        return self._attend(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None,
            scale=self.scale,
            enable_gqa=self.enable_gqa,
        )


class StaticSDPAAttentionBackend(TorchAttentionBackend):
    """Block-grown static slot KV pool backed by PyTorch SDPA (zero per-token cat)."""

    def __init__(
        self,
        config: DenseConfig | Gemma3TextConfig,
        capacity: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        graphs: DecodeGraphs | None = None,
        prefix_cache: bool = False,
        attention_impl: str = "sdpa",
    ):
        super().__init__(
            config, capacity, device=device, dtype=dtype, attention_impl=attention_impl
        )
        self.graphs = graphs
        self.retain_prefixes = prefix_cache
        self.k_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.v_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.num_slots = 0
        self.seq_cap = 0
        self.pool_bytes = 0
        self.pool_peak_bytes = 0
        self.pool_grows = 0
        self.pool_compactions = 0

        self._active_slots: set[int] = set()
        self._free_slots: list[int] = []
        self._next_slot = 0

    @property
    def active_slot_count(self) -> int:
        return len(self._active_slots)

    def metrics(self) -> dict[str, int]:
        return {
            "kv_pool_bytes": self.pool_bytes,
            "kv_pool_peak_bytes": self.pool_peak_bytes,
            "kv_pool_growths_total": self.pool_grows,
            "kv_pool_compactions_total": self.pool_compactions,
        }

    def allocate_slot(self, preferred: int | None = None, *, cached=()) -> int:
        if preferred is None and cached:
            # A miss consumes an empty slot first, then the oldest retired
            # prefix. Do not grow the pool just to retain an idle request.
            preferred = next(
                (slot for slot in self._free_slots if slot not in cached),
                next(iter(cached)),
            )
        if preferred is not None:
            self._free_slots.remove(preferred)
            heapq.heapify(self._free_slots)
            slot = preferred
        elif self._free_slots:
            slot = heapq.heappop(self._free_slots)
        else:
            slot = self._next_slot
            self._next_slot += 1
        self._active_slots.add(slot)
        return slot

    def release_slot(self, slot: int) -> None:
        if slot not in self._active_slots:
            return
        self._active_slots.remove(slot)
        if not self._active_slots and not self.retain_prefixes:
            if self.graphs is None:
                self.clear_storage()
            self._free_slots.clear()
            self._next_slot = 0
        else:
            heapq.heappush(self._free_slots, slot)

    def clear_storage(self) -> None:
        if self._active_slots:
            raise BridgeError("cannot clear KV storage with active requests")
        if self.graphs is not None:
            self.graphs.clear()
        self._free_slots.clear()
        self._next_slot = 0
        self.k_cache = [None] * self.num_layers
        self.v_cache = [None] * self.num_layers
        self.num_slots = 0
        self.seq_cap = 0
        self.pool_bytes = 0

    def _round_seq_cap(self, needed: int) -> int:
        if needed <= self.seq_cap:
            return self.seq_cap
        if self.seq_cap == 0:
            # Reserve decode headroom (+128) rounded to 256 so short/long prefills
            # followed by decode run with zero KV reallocations.
            target = max(256, ((needed + 128 + 255) // 256) * 256)
        else:
            step = self.seq_cap if self.seq_cap <= 1024 else 1024
            target = max(((needed + 128 + 255) // 256) * 256, self.seq_cap + step)
        if self.all_local and target >= self.window:
            # Once every ring is allocated, absolute position can advance
            # without reallocating KV or invalidating captured decoders.
            return self.capacity
        return min(self.capacity, max(needed, target))

    def compact_on_growth(
        self, items: list[tuple[WorkRow, NativeRequestState]], needed_seq_len: int
    ) -> slice | torch.Tensor | None:
        # Relocate slots only when the K/V pointers must change anyway. An
        # unscheduled request or an idle prefix can still own cached history.
        if (
            self.retain_prefixes
            or needed_seq_len <= self.seq_cap
            or len(items) >= self.num_slots
            or len(items) != self.active_slot_count
        ):
            return None
        states = sorted((state for _, state in items), key=lambda state: state.slot)
        if states[-1].slot >= self.num_slots:
            return None
        first, end = states[0].slot, states[-1].slot + 1
        keep = (
            slice(first, end)
            if end - first == len(states)
            else torch.tensor(
                [state.slot for state in states], dtype=torch.long, device=self.device
            )
        )
        self.ensure_capacity(len(states), needed_seq_len, keep=keep)
        for slot, state in enumerate(states):
            state.slot = slot
        self._free_slots.clear()
        self._next_slot = len(states)
        self._active_slots = set(range(self._next_slot))
        self.pool_compactions += 1
        return keep

    def ensure_capacity(
        self,
        needed_slots: int,
        needed_seq_len: int,
        *,
        keep: slice | torch.Tensor | None = None,
    ) -> None:
        if needed_seq_len > self.capacity:
            raise BridgeError("scheduled token range exceeds backend capacity")
        if needed_slots <= self.num_slots and needed_seq_len <= self.seq_cap:
            return
        # Graph nodes hold the previous KV addresses. Discard them before
        # replacing even one layer, including growth triggered by prefill.
        if self.graphs is not None:
            self.graphs.clear()
        new_slots = (
            needed_slots if keep is not None else max(self.num_slots, needed_slots)
        )
        new_seq_cap = self._round_seq_cap(needed_seq_len)
        old_slots = self.num_slots
        # Grow layer-by-layer with zero-init so padded/unwritten slots never hold NaN/Inf
        # and transient growth overhead is bounded to a single layer.
        for layer_idx in range(self.num_layers):
            length = new_seq_cap
            if layer_idx in self.sliding_layers:
                length = min(length, self.window)
                if new_slots == old_slots and self.seq_cap >= self.window:
                    continue
            shape = (new_slots, self.num_kv_heads, length, self.head_dim)
            new_k = torch.zeros(shape, dtype=self.dtype, device=self.device)
            new_v = torch.zeros_like(new_k)
            old_k = self.k_cache[layer_idx]
            if old_k is not None:
                old_v = self.v_cache[layer_idx]
                assert old_v is not None
                if keep is not None:
                    old_k, old_v = old_k[keep], old_v[keep]
                count, _, old_length, _ = old_k.shape
                new_k[:count, :, :old_length].copy_(old_k)
                new_v[:count, :, :old_length].copy_(old_v)
            self.k_cache[layer_idx] = new_k
            self.v_cache[layer_idx] = new_v
        self.num_slots = new_slots
        self.seq_cap = new_seq_cap
        # Track resident K/V tensors, excluding temporary copies and window backups.
        self.pool_bytes = sum(x.nbytes for x in self.k_cache + self.v_cache)
        self.pool_peak_bytes = max(self.pool_bytes, self.pool_peak_bytes)
        self.pool_grows += 1

    def window_buffers(self, slot: int) -> tuple[torch.Tensor, ...]:
        return tuple(
            cache[i][slot]
            for i in self.sliding_layers
            for cache in (self.k_cache, self.v_cache)
        )

    def physical_slot(self, slot: int):
        return self, slot

    def copy_prompt_chunk(self, source, destinations, past, width) -> None:
        """Give each sibling its own writes, including a wrapped local window."""
        for _, slots in _slot_runs(sorted(destinations)):
            for cache in self.k_cache + self.v_cache:
                assert cache is not None
                length = cache.shape[2]
                start = past % length
                if width >= length:
                    cache[slots].copy_(cache[source])
                else:
                    last = start + width
                    cache[slots, :, start:last].copy_(cache[source, :, start:last])
                    if last > length:
                        head = last - length
                        cache[slots, :, :head].copy_(cache[source, :, :head])

    def prepare_decode(
        self,
        slots: list[int],
        max_kv_len: int,
        positions: torch.Tensor | None,
        *,
        full_window: bool,
        slot_idx: torch.Tensor | None = None,
    ) -> AttentionBatchMeta:
        """Batched one-token queries in increasing physical slot order."""
        mask = None
        contiguous = slots[-1] - slots[0] + 1 == len(slots)
        if not contiguous and slot_idx is None:
            slot_idx = torch.tensor(slots, dtype=torch.long, device=self.device)
        if positions is not None:
            if slot_idx is None:
                slot_idx = torch.arange(slots[0], slots[-1] + 1, device=self.device)
            if not (self.all_local and full_window):
                extent = min(max_kv_len, self.window) if self.all_local else max_kv_len
                keys = torch.arange(extent, device=self.device)
                mask = (keys <= positions[:, None])[:, None, None, :]
        return AttentionBatchMeta(
            mode="decode_contiguous" if contiguous else "decode_sparse",
            s_min=slots[0],
            s_max=slots[-1] + 1,
            runs=() if contiguous else _slot_runs(slots),
            batch_size=len(slots),
            max_kv_len=max_kv_len,
            uniform_pos=max_kv_len - 1 if positions is None else None,
            slot_idx=slot_idx,
            pos_idx=positions,
            local_pos_idx=(
                positions % self.window
                if self.window and positions is not None and max_kv_len > self.window
                else positions
            ),
            decode_mask=mask,
            local_mask=(
                mask[..., : self.window]
                if self.window and mask is not None and not full_window
                else None
            ),
        )

    def prepare_batch(
        self, active_items: list[tuple[WorkRow, NativeRequestState]]
    ) -> AttentionBatchMeta:
        slots = [state.slot for _, state in active_items]
        past_lens = [row.position for row, _ in active_items]
        q_lens = [len(row.token_ids) for row, _ in active_items]
        kv_lens = [p + ql for p, ql in zip(past_lens, q_lens, strict=True)]

        needed_slots = max(max(slots), max(self._active_slots, default=0)) + 1
        self.ensure_capacity(needed_slots, max(kv_lens))

        batch_size = len(active_items)
        s_min = min(slots)
        s_max = max(slots) + 1
        in_slot_order = all(s == s_min + i for i, s in enumerate(slots))
        if all(ql == 1 for ql in q_lens) and (in_slot_order or slots == sorted(slots)):
            positions = None
            if min(past_lens) != max(past_lens):
                positions = torch.tensor(
                    past_lens, dtype=torch.long, device=self.device
                )
            return self.prepare_decode(
                slots,
                max(kv_lens),
                positions,
                full_window=min(kv_lens) >= self.window,
            )

        if (
            in_slot_order
            and all(p == past_lens[0] for p in past_lens)
            and q_lens[0] > 1
            and all(ql == q_lens[0] for ql in q_lens)
        ):
            return AttentionBatchMeta(
                mode="prefill_homogeneous",
                s_min=s_min,
                s_max=s_max,
                batch_size=batch_size,
                q_len=q_lens[0],
                uniform_pos=past_lens[0],
                prefill_mask=self._causal_mask(past_lens[0], q_lens[0]),
                local_mask=self._local_mask(past_lens[0], q_lens[0]),
            )

        rows: list[_RowSlice] = []
        offset = 0
        for slot, past_len, q_len in zip(slots, past_lens, q_lens, strict=True):
            rows.append(
                _RowSlice(
                    offset,
                    offset + q_len,
                    slot,
                    past_len,
                    q_len,
                    self._causal_mask(past_len, q_len),
                    self._local_mask(past_len, q_len),
                )
            )
            offset += q_len
        return AttentionBatchMeta(mode="ragged", rows=tuple(rows))

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_meta: AttentionBatchMeta,
    ) -> torch.Tensor:
        k_cache = self.k_cache[layer_idx]
        v_cache = self.v_cache[layer_idx]
        assert k_cache is not None and v_cache is not None

        local = layer_idx in self.sliding_layers
        if batch_meta.mode in ("decode_contiguous", "decode_sparse"):
            # RoPE has already encoded the absolute position. A single query
            # can read all valid ring entries in physical order without a roll.
            length = batch_meta.max_kv_len
            pos = batch_meta.uniform_pos
            mask = batch_meta.local_mask if local else batch_meta.decode_mask
            pos_idx = batch_meta.pos_idx
            if local and length > self.window:
                length = self.window
                pos_idx = batch_meta.local_pos_idx
                if pos is not None:
                    pos %= self.window
            if pos is not None:
                target = (
                    batch_meta.slot_idx
                    if batch_meta.runs
                    else slice(batch_meta.s_min, batch_meta.s_max)
                )
                k_cache[target, :, pos, :] = k
                v_cache[target, :, pos, :] = v
            else:
                k_cache[batch_meta.slot_idx, :, pos_idx, :] = k
                v_cache[batch_meta.slot_idx, :, pos_idx, :] = v

            q_grouped = q.reshape(batch_meta.batch_size, *self.decode_shape)
            if batch_meta.runs:
                parts = [
                    self._attend(
                        q_grouped[rows],
                        k_cache[slots, :, :length],
                        v_cache[slots, :, :length],
                        attn_mask=None if mask is None else mask[rows],
                        scale=self.scale,
                        enable_gqa=self.decode_gqa,
                    )
                    for rows, slots in batch_meta.runs
                ]
                out = parts[0] if len(parts) == 1 else torch.cat(parts)
                return out.reshape(batch_meta.batch_size, self.q_size)
            k_view = k_cache[batch_meta.s_min : batch_meta.s_max, :, :length, :]
            v_view = v_cache[batch_meta.s_min : batch_meta.s_max, :, :length, :]
            attn_out = self._attend(
                q_grouped,
                k_view,
                v_view,
                attn_mask=mask,
                scale=self.scale,
                is_causal=False,
                enable_gqa=self.decode_gqa,
            )
            return attn_out.reshape(batch_meta.batch_size, self.q_size)

        if batch_meta.mode == "prefill_homogeneous":
            b_size = batch_meta.batch_size
            q_len = batch_meta.q_len
            q_4d = q.reshape(b_size, q_len, self.num_heads, self.head_dim).transpose(
                1, 2
            )
            k_4d = k.reshape(b_size, q_len, self.num_kv_heads, self.head_dim).transpose(
                1, 2
            )
            v_4d = v.reshape(b_size, q_len, self.num_kv_heads, self.head_dim).transpose(
                1, 2
            )
            slots = slice(batch_meta.s_min, batch_meta.s_max)
            past = batch_meta.uniform_pos
            assert past is not None
            k_view = _append_kv(k_cache[slots], k_4d, past)
            v_view = _append_kv(v_cache[slots], v_4d, past)
            mask = batch_meta.prefill_mask
            if local and batch_meta.local_mask is not None:
                mask = batch_meta.local_mask
            attn_out = self._prefill(q_4d, k_view, v_view, mask)
            return attn_out.transpose(1, 2).reshape(b_size * q_len, self.q_size)

        out = q.new_empty((q.shape[0], self.q_size))
        for row in batch_meta.rows:
            tokens = slice(row.start, row.end)
            slot = slice(row.slot, row.slot + 1)
            k_full = _append_kv(
                k_cache[slot], k[tokens].transpose(0, 1).unsqueeze(0), row.past_len
            )
            v_full = _append_kv(
                v_cache[slot], v[tokens].transpose(0, 1).unsqueeze(0), row.past_len
            )
            if row.q_len == 1:
                q_grouped = q[row.start : row.end].reshape(1, *self.decode_shape)
                row_out = self._attend(
                    q_grouped,
                    k_full,
                    v_full,
                    scale=self.scale,
                    enable_gqa=self.decode_gqa,
                )
                out[row.start : row.end] = row_out.reshape(1, self.q_size)
            else:
                mask = row.attn_mask
                if local and row.local_mask is not None:
                    mask = row.local_mask
                row_out = self._prefill(
                    q[tokens].transpose(0, 1).unsqueeze(0), k_full, v_full, mask
                )
                out[tokens] = (
                    row_out.squeeze(0).transpose(0, 1).reshape(row.q_len, self.q_size)
                )
        return out


def _append_kv(cache: torch.Tensor, chunk: torch.Tensor, past: int) -> torch.Tensor:
    """Write [batch, heads, tokens, dim] and return keys/values for this step."""
    width, capacity = chunk.shape[2], cache.shape[2]
    end = past + width
    if end <= capacity:
        cache[:, :, past:end].copy_(chunk)
        return cache[:, :, :end]

    # Only sliding layers can outgrow their allocated cache. For prefill,
    # preserve the previous tail before overwriting entries needed by early
    # queries. Decode can attend to the ring directly, without concatenation.
    view = cache
    if width > 1:
        keep = min(past, capacity - 1)
        if keep:
            first = (past - keep) % capacity
            tail = cache[:, :, first : first + keep]
            head = cache[:, :, : keep - tail.shape[2]]
            view = torch.cat((tail, head, chunk), dim=2)
        else:
            view = chunk

    count = min(width, capacity)
    start = (end - count) % capacity
    n = min(count, capacity - start)
    recent = chunk[:, :, -count:]
    cache[:, :, start : start + n].copy_(recent[:, :, :n])
    if n < count:
        cache[:, :, : count - n].copy_(recent[:, :, n:])
    return view


class GroupedAttentionBackend(AttentionBackend):
    """Keep differently sized contexts in separate pools without splitting projections."""

    def __init__(self, config, capacity, *, device, dtype, attention_impl):
        self.config = config
        self.capacity = capacity
        self.device = device
        self.dtype = dtype
        self.attention_impl = attention_impl
        self.pools: dict[int, StaticSDPAAttentionBackend] = {}
        self.locations: dict[int, tuple[int, NativeRequestState]] = {}
        self.peak_bytes = 0
        self.grows = 0
        self.compactions = 0

    @property
    def active_slot_count(self) -> int:
        return len(self.locations)

    def allocate_slot(self, length: int | None = None) -> int:
        # The request limit selects a size class, not an up-front allocation.
        # Each class grows only as its requests actually consume positions.
        length = self.capacity if length is None else length
        size = min(self.capacity, max(256, 1 << (length - 1).bit_length()))
        if size not in self.pools:
            self.pools[size] = StaticSDPAAttentionBackend(
                self.config,
                size,
                device=self.device,
                dtype=self.dtype,
                attention_impl=self.attention_impl,
            )
        slot = next(
            i for i in range(len(self.locations) + 1) if i not in self.locations
        )
        local = NativeRequestState(self.pools[size].allocate_slot())
        self.locations[slot] = (size, local)
        return slot

    def release_slot(self, slot: int) -> None:
        size, local = self.locations.pop(slot)
        pool = self.pools[size]
        pool.release_slot(local.slot)
        if not pool.active_slot_count:
            del self.pools[size]

    @property
    def num_slots(self) -> int:
        return max(self.locations, default=-1) + 1

    def physical_slot(self, slot: int):
        size, local = self.locations[slot]
        return self.pools[size], local.slot

    def slot_order(self, slot: int) -> tuple[int, int]:
        size, local = self.locations[slot]
        return size, local.slot

    def prepare_batch(self, active_items):
        # Each run is a contiguous slice of the packed Q/K/V tensors. Keep
        # logical slots unchanged for sampling, cancellation and penalties.
        groups = []
        start = 0
        for size, rows in groupby(
            active_items, key=lambda x: self.locations[x[1].slot][0]
        ):
            items = [(row, self.locations[state.slot][1]) for row, state in rows]
            end = start + sum(len(row.token_ids) for row, _ in items)
            pool = self.pools[size]
            grows = pool.pool_grows
            needed = max(row.position + len(row.token_ids) for row, _ in items)
            if pool.compact_on_growth(items, needed) is not None:
                self.compactions += 1
            meta = pool.prepare_batch(items)
            self.grows += pool.pool_grows - grows
            groups.append((slice(start, end), pool, meta))
            start = end
        self.peak_bytes = max(self.peak_bytes, self.pool_bytes)
        return AttentionBatchMeta(mode="grouped", groups=tuple(groups))

    @property
    def pool_bytes(self):
        return sum(p.pool_bytes for p in self.pools.values())

    def metrics(self):
        return {
            "kv_pool_bytes": self.pool_bytes,
            "kv_pool_peak_bytes": self.peak_bytes,
            "kv_pool_growths_total": self.grows,
            "kv_pool_compactions_total": self.compactions,
            "kv_pool_groups": len(self.pools),
        }

    def forward(self, layer_idx, q, k, v, batch_meta):
        if len(batch_meta.groups) == 1:
            _, pool, meta = batch_meta.groups[0]
            return pool.forward(layer_idx, q, k, v, meta)
        return torch.cat(
            [
                pool.forward(layer_idx, q[rows], k[rows], v[rows], meta)
                for rows, pool, meta in batch_meta.groups
            ]
        )
