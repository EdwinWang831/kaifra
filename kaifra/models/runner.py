"""Packed text inference, decoding and sampling for native PyTorch models."""

from __future__ import annotations

import inspect
import math
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ..config import ATTENTION_IMPLS, KV_LAYOUTS
from ..sampling import Sampler, sample_tokens
from ..scheduler import BridgeError, WorkRow
from .attention import (
    AttentionBackend,
    AttentionBatchMeta as AttentionBatchMeta,
    GroupedAttentionBackend,
    NativeRequestState,
    StaticSDPAAttentionBackend,
)
from .cuda_graph import DecodeGraphs
from .dense import DenseConfig, DenseForCausalLM, load_dense_model
from .paged import PagedAttentionBackend
from .prefix import (
    CachedPrefix,
    SlotPrefixes,
    WindowBackup,
    coalesce_chunks,
    prefix_key,
)
from .qwen import load_qwen_model

if TYPE_CHECKING:
    from .gemma import NativeGemmaForCausalLM


def _build_sdpa_context_factory(device: torch.device):
    """Prefer Flash -> cuDNN -> Efficient -> Math SDPA on CUDA when supported.

    Without explicit priority, PyTorch's default SDPA dispatch skips cuDNN for
    boolean-masked GQA attention (chunked prefill with past_len > 0 and
    unequal-length batched decode) and falls back to slow MATH attention.
    """
    if device.type != "cuda":
        return nullcontext
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return nullcontext
    try:
        sig = inspect.signature(sdpa_kernel)
    except (TypeError, ValueError):
        return nullcontext
    if "set_priority" not in sig.parameters:
        return nullcontext
    priority = [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    return lambda: sdpa_kernel(priority, set_priority=True)


class BatchedTextBackend:
    """Native PyTorch ragged-batched execution backend for SchedulerBridge."""

    gpu_batch = True
    supports_sampling = True

    def __init__(
        self,
        model: DenseForCausalLM | NativeGemmaForCausalLM,
        capacity: int,
        *,
        penalty: float | None = None,
        attention: AttentionBackend | None = None,
        cuda_graph: bool = False,
        prefix_cache: bool = False,
        attention_impl: str = "auto",
        kv_layout: str = "static",
        share_prefill: bool = False,
        kv_cache_bytes: int | None = None,
    ):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if capacity > model.config.max_position_embeddings:
            raise ValueError(
                "configured token capacity exceeds the model context limit"
            )
        if penalty is None:
            self.repetition_penalty: float | None = None
        else:
            if isinstance(penalty, bool) or not isinstance(penalty, (int, float)):
                raise ValueError("repetition_penalty must be a positive number")
            val = float(penalty)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("repetition_penalty must be a finite positive number")
            self.repetition_penalty = None if val == 1.0 else val

        self.model = model
        self.config = model.config
        self.vocab_size = model.config.vocab_size
        self.max_position_embeddings = model.config.max_position_embeddings
        self.device = model.device
        self.dtype = model.dtype
        self.capacity = capacity
        if kv_layout not in KV_LAYOUTS:
            raise ValueError("kv_layout must be static, grouped or paged")
        if kv_cache_bytes is not None and (
            kv_layout != "paged"
            or type(kv_cache_bytes) is not int
            or kv_cache_bytes <= 0
        ):
            raise ValueError(
                "KV cache budget requires paged KV and a positive byte count"
            )
        if kv_layout == "paged" and (cuda_graph or attention is not None):
            raise ValueError("paged KV requires native attention without CUDA graphs")
        if kv_layout == "grouped" and (
            cuda_graph or prefix_cache or attention is not None
        ):
            raise ValueError(
                "grouped KV requires native attention without prefix reuse or CUDA graphs"
            )
        if share_prefill and attention is not None:
            raise ValueError("shared prefill requires native KV storage")
        self.live_prefixes = kv_layout == "paged" and prefix_cache
        self.prefix_revision = 0
        self.share_prefill = share_prefill
        self.shared_prompt_tokens = 0
        self.needs_request_shape = prefix_cache or kv_layout != "static"
        if cuda_graph and (self.device.type != "cuda" or attention is not None):
            raise ValueError(
                "CUDA graphs require the native CUDA static attention backend"
            )
        if prefix_cache and attention is not None:
            raise ValueError(
                "prefix reuse requires the native static attention backend"
            )
        if attention_impl not in ATTENTION_IMPLS:
            raise ValueError(f"attention_impl must be one of {ATTENTION_IMPLS}")
        if attention_impl == "metal" and kv_layout != "paged":
            raise ValueError("Metal attention requires paged KV")
        if attention is not None and attention_impl != "auto":
            raise ValueError(
                "a custom attention backend selects its own implementation"
            )
        if attention is not None:
            attention_impl = "custom"
        elif attention_impl == "auto":
            # Llama BF16 on CPU and MPS is sensitive to the softmax rounding
            # boundary even on very short prompts.
            attention_impl = (
                "eager"
                if self.config.model_type == "llama" and self.device.type != "cuda"
                else "sdpa"
            )
        self.attention_impl = attention_impl
        self._matvec = None
        self.matvec_tokens = 0
        self._graphs = DecodeGraphs(self.device) if cuda_graph else None
        self.attention: AttentionBackend
        if attention is not None:
            self.attention = attention
        elif kv_layout == "paged":
            self.attention = PagedAttentionBackend(
                model.config,
                capacity,
                device=self.device,
                dtype=self.dtype,
                attention_impl=attention_impl,
                prefix_cache=prefix_cache,
                kv_cache_bytes=kv_cache_bytes,
            )
        elif kv_layout == "grouped":
            self.attention = GroupedAttentionBackend(
                model.config,
                capacity,
                device=self.device,
                dtype=self.dtype,
                attention_impl=attention_impl,
            )
        else:
            self.attention = StaticSDPAAttentionBackend(
                model.config,
                capacity,
                device=self.device,
                dtype=self.dtype,
                graphs=self._graphs,
                prefix_cache=prefix_cache,
                attention_impl=attention_impl,
            )
        self.prefix_cache = (
            SlotPrefixes(0 if self.live_prefixes else self.attention.window)
            if prefix_cache
            else None
        )
        self._seen_pool: torch.Tensor | None = None
        self._sdpa_context = (
            _build_sdpa_context_factory(self.device)
            if self.attention_impl == "sdpa"
            else nullcontext
        )

    def enable_metal(self):
        from .metal import MetalKernels, MetalMatvec

        self.model.base_model.enable_metal(MetalKernels(self.dtype))
        cfg = self.config
        if (
            self.attention_impl == "metal"
            and self.dtype == torch.bfloat16
            and cfg.model_type == "llama"
            and not cfg.attention_bias
            and not cfg.o_proj_bias
            and cfg.hidden_size % 8 == cfg.intermediate_size % 8 == 0
        ):
            self._matvec = MetalMatvec()

    def create(
        self,
        _handle,
        *,
        prompt_ids: tuple[int, ...] | None = None,
        max_tokens: int | None = None,
        token_budget: int = 1,
        max_requests: int = 1,
        sampler: Sampler | None = None,
        active_prompts=(),
    ) -> NativeRequestState:
        position = 0
        history = ()
        key = b""
        window_plan = None
        prompt_hidden = None
        end = (
            len(prompt_ids) + max_tokens - 1
            if prompt_ids is not None and max_tokens is not None
            else self.capacity
        )
        paged = isinstance(self.attention, PagedAttentionBackend)
        if paged:
            chunk = min(len(prompt_ids), token_budget) if prompt_ids else end
            reservation = self.attention.reservation(end, chunk)
        if isinstance(self.attention, GroupedAttentionBackend):
            slot = self.attention.allocate_slot(end)
        elif self.prefix_cache is None:
            slot = (
                self.attention.allocate_slot(reservation=reservation)
                if paged
                else self.attention.allocate_slot()
            )
        else:
            preferred = None
            if prompt_ids is not None:
                # Preserve the cold final matmul width on sensitive BF16
                # paths. A live batch already changes the available budget.
                align_chunks = self.dtype == torch.bfloat16 and (
                    (
                        self.device.type == "cpu"
                        and 0 < self.prefix_cache.window < len(prompt_ids)
                    )
                    or (
                        self.device.type == "mps"
                        and self.config.model_type == "llama"
                        and len(prompt_ids) > token_budget
                        and not self.attention.active_slot_count
                    )
                )
                key = prefix_key(prompt_ids)
                preferred, position, prompt_hidden = self.prefix_cache.match(
                    key,
                    alignment=token_budget if align_chunks else 1,
                    live=self.attention.live_prefixes(active_prompts) if paged else (),
                )
                if self.repetition_penalty is not None:
                    history = (
                        prompt_ids
                        if prompt_hidden is not None
                        else prompt_ids[:position]
                    )
            if paged:
                length = position + int(prompt_hidden is not None)
                slot = self.attention.allocate_slot(
                    preferred,
                    length,
                    idle=self.prefix_cache.entries,
                    reservation=reservation,
                    max_slots=max_requests,
                )
            else:
                slot = self.attention.allocate_slot(
                    preferred, cached=self.prefix_cache.entries
                )
            window_plan = self.prefix_cache.take(
                slot, position, end, replay=prompt_hidden is not None
            )
        return NativeRequestState(
            slot=slot,
            position=position,
            needs_seen_reset=(self.repetition_penalty is not None),
            cached_history=history,
            prompt_key=key,
            window_plan=window_plan,
            prompt_hidden=prompt_hidden,
            sampler=sampler,
        )

    def remember_prefix(
        self, state: NativeRequestState, prompt: tuple[int, ...], tokens: list[int]
    ) -> None:
        # The final prediction has been published but never fed back to the model.
        if state.position != len(prompt) + len(tokens) - 1:
            raise BridgeError("cannot cache an uncommitted prefix")
        assert self.prefix_cache is not None
        assert state.prompt_hidden is not None
        self.prefix_cache.entries[state.slot] = CachedPrefix(
            (state.prompt_key or prefix_key(prompt)) + prefix_key(tokens[:-1]),
            state.position,
            state.window_plan.backup if state.window_plan is not None else None,
            len(prompt),
            state.prompt_hidden,
            self.attention.earliest(state.slot) if self.live_prefixes else 0,
        )

    def _prepare_windows(self, items: list[tuple[WorkRow, NativeRequestState]]) -> None:
        attention = self.attention
        assert isinstance(attention, StaticSDPAAttentionBackend)
        assert self.prefix_cache is not None
        for row, state in items:
            plan = state.window_plan
            assert plan is not None
            if plan.restore_from is not None:
                # Exact hits keep the last prompt token in the ring. A partial
                # hit rewrites that position in the next model forward.
                resume = row.position + int(state.prompt_hidden is not None)
                plan.restore_from.restore(attention.window_buffers(state.slot), resume)
                plan.restore_from = None
                self.prefix_cache.restores += 1
            # At the very first replayed position only window-1 keys may
            # remain. Wait until a write has made the entire ring valid.
            if (
                plan.backup is None
                and row.position > plan.resume
                and plan.end > row.position >= attention.window
                and (row.last_prompt_chunk or not row.prompt)
            ):
                plan.backup = WindowBackup.save(
                    attention.window_buffers(state.slot), row.position, plan.end
                )

    def position(self, state: NativeRequestState) -> int:
        return state.position

    def prefill_group(self, state: NativeRequestState):
        if state.position and state.shared_prefix is None:
            return None
        pool, _ = self.attention.physical_slot(state.slot)
        return pool, state.shared_prefix

    def release(self, _handle, state: NativeRequestState) -> None:
        if state.released:
            return
        state.released = True
        if isinstance(self.attention, PagedAttentionBackend):
            retain = (
                self.prefix_cache is not None
                and state.slot in self.prefix_cache.entries
            )
            self.attention.release_slot(state.slot, retain=retain)
        else:
            self.attention.release_slot(state.slot)
        if self.attention.active_slot_count == 0:
            self._seen_pool = None

    def metrics(self) -> dict[str, int]:
        stats = self._graphs.metrics() if self._graphs is not None else {}
        if isinstance(self.attention, AttentionBackend):
            stats.update(self.attention.metrics())
        if self.share_prefill:
            stats["prefill_shared_tokens_total"] = self.shared_prompt_tokens
        if self._matvec is not None:
            stats["metal_matvec_tokens_total"] = self.matvec_tokens
        if self.prefix_cache is not None:
            stats.update(self.prefix_cache.metrics())
        return stats

    def close(self) -> None:
        if isinstance(self.attention, PagedAttentionBackend):
            self.attention.close()
        elif self._graphs is not None or self.prefix_cache is not None:
            self.attention.clear_storage()
        if self.prefix_cache is not None:
            self.prefix_cache.entries.clear()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def advance(self, row: WorkRow, state: NativeRequestState) -> int | None:
        return self.execute_batch([(row, state)])[0]

    def _ensure_seen_capacity(self, needed_slots: int) -> torch.Tensor:
        if self._seen_pool is None:
            self._seen_pool = torch.zeros(
                (needed_slots, self.vocab_size),
                dtype=torch.bool,
                device=self.device,
            )
        elif needed_slots > self._seen_pool.shape[0]:
            new_pool = torch.zeros(
                (needed_slots, self.vocab_size),
                dtype=torch.bool,
                device=self.device,
            )
            new_pool[: self._seen_pool.shape[0]].copy_(self._seen_pool)
            self._seen_pool = new_pool
        return self._seen_pool

    def execute_batch(
        self, active_items: list[tuple[WorkRow, NativeRequestState]]
    ) -> list[int | None]:
        if not active_items:
            return []

        intermediate = []
        producing = []
        output_indices = []
        seen_slots: set[int] = set()
        max_end = 0
        # Validate the complete plan before any cache write, including rows
        # scheduled after an intermediate prompt chunk.
        for index, (row, state) in enumerate(active_items):
            if not isinstance(state, NativeRequestState) or state.released:
                raise BridgeError("invalid or released request state")
            if state.slot in seen_slots:
                raise BridgeError("duplicate active request in batch")
            seen_slots.add(state.slot)
            if row.position != state.position:
                raise BridgeError(
                    "model cache position differs from scheduled position"
                )
            if not row.token_ids:
                raise BridgeError("empty scheduled token chunk")
            max_end = max(max_end, row.position + len(row.token_ids))
            if max_end > self.capacity:
                raise BridgeError("scheduled token range exceeds backend capacity")
            if min(row.token_ids) < 0 or max(row.token_ids) >= self.vocab_size:
                raise BridgeError("scheduled token ID out of vocabulary range")
            if row.prompt and not row.last_prompt_chunk:
                intermediate.append((row, state))
            else:
                producing.append((row, state))
                output_indices.append(index)

        # Mixing a long intermediate chunk with a one-token prompt tail can
        # change BF16 reductions and the first greedy token. Group by whether
        # logits are needed, keeping a single device-to-host fence.
        results: list[int | None] = [None] * len(active_items)
        with torch.inference_mode(), self._sdpa_context():
            if isinstance(self.attention, StaticSDPAAttentionBackend):
                keep = self.attention.compact_on_growth(active_items, max_end)
                if keep is not None and self._seen_pool is not None:
                    self._seen_pool = self._seen_pool[keep]
            if self.prefix_cache is not None and self.prefix_cache.window:
                self._prepare_windows(active_items)
            if intermediate:
                self._forward_group(intermediate, predict=False)
            if producing:
                predicted = self._predict(producing)
                for index, token in zip(
                    output_indices, predicted.tolist(), strict=True
                ):
                    results[index] = token
            elif self.device.type == "cuda":
                # No sampling D2H copy fenced the cache writes before release.
                torch.cuda.current_stream(self.device).synchronize()
            elif self.device.type == "mps":
                torch.mps.synchronize()
        for row, state in active_items:
            state.position += len(row.token_ids)
            if (
                row.prompt
                and isinstance(self.attention, PagedAttentionBackend)
                and (self.live_prefixes or self.share_prefill)
            ):
                size = self.attention.page_size
                if row.position // size < state.position // size:
                    self.prefix_revision += 1
        return results

    def _predict(self, items):
        # Independent reductions can share weight reads across short ragged
        # batches without changing the single-row projection order.
        if (
            self._matvec is not None
            and len(items) in self._matvec.kernels
            and all(not row.prompt and len(row.token_ids) == 1 for row, _ in items)
            and len({row.position for row, _ in items}) > 1
        ):
            self.matvec_tokens += len(items)
            return self._forward_group(items, predict=True, linear=self._matvec)
        # With MPS BF16 eager attention a one-token decode can round differently
        # when packed alongside a long prompt tail or padded to another
        # decoder's length. Preserve its shape, including on live prefix hits.
        split_lengths = (
            self.device.type == "mps"
            and self.dtype == torch.bfloat16
            and (
                self.attention_impl == "eager"
                or (
                    self.attention_impl == "metal" and self.config.model_type == "llama"
                )
            )
            and len(items) > 1
        )
        if not split_lengths and self.prefix_cache is None:
            return self._forward_group(items, predict=True)

        def group(item):
            row, state = item
            if row.last_prompt_chunk and state.prompt_hidden is not None:
                return "replay"
            return row.position if split_lengths and len(row.token_ids) == 1 else None

        outputs = []
        for key, rows in groupby(items, key=group):
            batch = list(rows)
            if key == "replay":
                outputs.append(self._replay_prompt(batch))
            else:
                outputs.append(self._forward_group(batch, predict=True))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def _replay_prompt(self, items):
        # Re-project, apply this request's penalty and sample with its own RNG.
        # Never reuse a previous request's logits after sampling or its output.
        states = [state for _, state in items]
        hidden = torch.stack([state.prompt_hidden for state in states])
        seen = None
        if self.repetition_penalty is not None:
            slots = [state.slot for state in states]
            pool = self._reset_seen(items, slots)
            indices = torch.tensor(slots, device=self.device, dtype=torch.long)
            seen = pool.index_select(0, indices)
        self.prefix_cache.hidden_hits += len(items)
        return self._sample(hidden, seen, [state.sampler for state in states])

    def _copy_prompt_chunks(self, copies):
        for pool, rows in copies:
            (row, source, slot), *peers = rows
            pool.copy_prompt_chunk(
                slot, [s for _, _, s in peers], row.position, len(row.token_ids)
            )
            if self._seen_pool is not None:
                for _, peer, _ in peers:
                    self._seen_pool[peer.slot].copy_(self._seen_pool[source.slot])
                    peer.needs_seen_reset = False
            self.shared_prompt_tokens += len(peers) * len(row.token_ids)

    def _reset_seen(self, items, slots):
        pool = self._ensure_seen_capacity(
            max(max(slots) + 1, getattr(self.attention, "num_slots", 0))
        )
        for _, state in items:
            if state.needs_seen_reset:
                pool[state.slot].zero_()
                if state.cached_history:
                    prefix = torch.tensor(
                        state.cached_history, dtype=torch.long, device=self.device
                    )
                    pool[state.slot, prefix] = True
                    state.cached_history = ()
                state.needs_seen_reset = False
        return pool

    def _forward_group(
        self,
        items: list[tuple[WorkRow, NativeRequestState]],
        *,
        predict: bool,
        linear=None,
    ) -> torch.Tensor | None:
        # Sampling follows scheduler order, including after KV permutations.
        requested = items
        samplers = [state.sampler for _, state in items] if predict else []
        copies = []
        if self.share_prefill and (
            not predict or (len(items) > 1 and any(row.prompt for row, _ in items))
        ):
            items, copies, indices = coalesce_chunks(items, self.attention)
            if copies and isinstance(self.attention, PagedAttentionBackend):
                self.attention.detach_followers(copies)
        # Pack single-token batches in physical KV order once instead of
        # permuting queries and outputs at every decoder layer.
        restore = None
        if len(items) > 1 and all(len(row.token_ids) == 1 for row, _ in items):
            order = [state.slot for _, state in items]
            ordered = sorted(
                order,
                key=self.attention.slot_order
                if isinstance(self.attention, GroupedAttentionBackend)
                else None,
            )
            if order != ordered:
                rank = {slot: i for i, slot in enumerate(ordered)}
                restore = [rank[slot] for slot in order]
                items = sorted(items, key=lambda item: rank[item[1].slot])

        tokens = []
        positions = []
        ends = []
        slots = []
        max_pos = 0
        for row, state in items:
            tokens.extend(row.token_ids)
            end = row.position + len(row.token_ids)
            positions.extend(range(row.position, end))
            max_pos = max(max_pos, end - 1)
            ends.append(len(tokens) - 1)
            slots.append(state.slot)

        if (
            self._graphs is not None
            and len(tokens) == len(items)
            and all(
                not row.prompt and not state.needs_seen_reset for row, state in items
            )
        ):
            return self._graph_decode(
                slots, tokens, positions, max_pos, restore, samplers
            )

        meta = self.attention.prepare_batch(items)
        data = [tokens, positions]
        if restore is not None and predict:
            data.append(restore)
        packed = torch.tensor(data, dtype=torch.long).to(self.device)
        input_ids, position_ids = packed[0], packed[1]
        seen = None
        if self.repetition_penalty is not None:
            pool = self._reset_seen(items, slots)
            if meta.mode == "decode_contiguous":
                seen = pool[meta.s_min : meta.s_max]
                seen.scatter_(1, input_ids.unsqueeze(1), True)
            else:
                slot_idx = meta.slot_idx
                if slot_idx is None and (predict or len(tokens) == len(items)):
                    slot_idx = torch.tensor(slots, dtype=torch.long, device=self.device)
                if len(tokens) == len(items):
                    pool[slot_idx, input_ids] = True
                else:
                    start = 0
                    for slot, last in zip(slots, ends, strict=True):
                        pool[slot, input_ids[start : last + 1]] = True
                        start = last + 1
                if predict:
                    seen = pool.index_select(0, slot_idx)

        if not predict:
            gather = torch.empty(0, dtype=torch.long, device=self.device)
        elif restore is not None:
            # The LM head and any hooks must see the original scheduler order.
            gather = packed[2]
            if seen is not None:
                seen = seen.index_select(0, gather)
        elif len(tokens) == len(items):
            gather = None
        else:
            gather = torch.tensor(ends, dtype=torch.long, device=self.device)
        options = {"linear": linear} if linear is not None else {}
        if (
            copies
            and self.device.type == "mps"
            and self.dtype == torch.bfloat16
            and self.config.model_type == "gemma3_text"
        ):
            options["unshared_tokens"] = sum(len(row.token_ids) for row, _ in requested)
        hidden = self.model.base_model(
            input_ids,
            position_ids,
            max_pos,
            self.attention,
            meta,
            gather_indices=gather,
            **options,
        )
        if copies:
            self._copy_prompt_chunks(copies)
            if predict:
                # Restore duplicate rows before the output head. Each request
                # still owns its own sampling, stopping and cancellation state.
                expand = torch.tensor(indices, device=self.device, dtype=torch.long)
                hidden = hidden.index_select(0, expand)
                if seen is not None:
                    seen = seen.index_select(0, expand)
        if not predict:
            return None
        if self.prefix_cache is not None:
            # Gathered hidden rows are in scheduler order, even after a slot
            # permutation. Store one row per slot, never the whole batch.
            for i, (row, state) in enumerate(requested):
                if row.last_prompt_chunk:
                    state.prompt_hidden = hidden[i].clone()
        return self._sample(hidden, seen, samplers, linear=linear)

    def _graph_decode(
        self,
        slots: list[int],
        tokens: list[int],
        positions: list[int],
        max_pos: int,
        restore: list[int] | None,
        samplers: list[Sampler | None],
    ) -> torch.Tensor:
        attention = self.attention
        assert isinstance(attention, StaticSDPAAttentionBackend)
        assert self._graphs is not None
        size = len(tokens)
        attention.ensure_capacity(slots[-1] + 1, max_pos + 1)
        # Reuse a fixed masked attention extent as the live context grows.
        length = min(attention.seq_cap, max(256, 1 << max_pos.bit_length()))
        data = torch.tensor(
            [tokens, positions, restore or list(range(size)), slots], dtype=torch.long
        )

        # The local SDPA kernel can drop its padding mask once every row
        # has filled the window. This changes the graph, including on reuse.
        full_window = min(positions) + 1 >= attention.window

        def forward(packed):
            meta = attention.prepare_decode(
                slots, length, packed[1], full_window=full_window, slot_idx=packed[3]
            )
            return self.model.base_model(
                packed[0],
                packed[1],
                length - 1,
                attention,
                meta,
                gather_indices=packed[2],
            )

        packed, hidden = self._graphs.run(
            (tuple(slots), length, full_window), data, forward
        )
        # Sample once per real step. No request history or output head hooks
        # are consumed by warmup, and no graph points into the seen-token pool.
        seen = None
        if self.repetition_penalty is not None:
            assert self._seen_pool is not None
            if slots[-1] - slots[0] + 1 == size:
                seen = self._seen_pool[slots[0] : slots[-1] + 1]
                seen.scatter_(1, packed[0].unsqueeze(1), True)
            else:
                self._seen_pool[packed[3], packed[0]] = True
                seen = self._seen_pool.index_select(0, packed[3])
            if restore is not None:
                seen = seen.index_select(0, packed[2])
        return self._sample(hidden, seen, samplers)

    def _sample(
        self,
        hidden: torch.Tensor,
        seen: torch.Tensor | None,
        samplers: list[Sampler | None],
        *,
        linear=None,
    ) -> torch.Tensor:
        head = self.model.get_output_embeddings()
        scores = head(hidden) if linear is None else head(hidden, linear=linear)
        if seen is not None:
            penalty = self.repetition_penalty
            assert penalty is not None
            scores = scores.float()
            penalized = torch.where(scores < 0, scores * penalty, scores / penalty)
            scores = torch.where(seen, penalized, scores)
        return sample_tokens(scores, samplers)


def load_native_qwen_backend(
    checkpoint: str | Path,
    device: str | torch.device,
    capacity: int,
    *,
    penalty: float | None = None,
    dtype: str | torch.dtype = "auto",
    cuda_graph: bool = False,
    prefix_cache: bool = False,
    attention_impl: str = "auto",
    kv_layout: str = "static",
    share_prefill: bool = False,
    kv_cache_bytes: int | None = None,
) -> BatchedTextBackend:
    """Load a local unquantized dense Qwen2/Qwen3 checkpoint into BatchedTextBackend."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    model = load_qwen_model(
        checkpoint,
        device,
        dtype=dtype,
        max_rope_len=capacity,
    )
    return BatchedTextBackend(
        model,
        capacity,
        penalty=penalty,
        cuda_graph=cuda_graph,
        prefix_cache=prefix_cache,
        attention_impl=attention_impl,
        kv_layout=kv_layout,
        share_prefill=share_prefill,
        kv_cache_bytes=kv_cache_bytes,
    )


def load_dense_backend(
    config_class: type[DenseConfig],
    model_class: type[DenseForCausalLM],
    checkpoint: str | Path,
    device: str | torch.device,
    capacity: int,
    *,
    penalty: float | None = None,
    dtype: str | torch.dtype = "auto",
    cuda_graph: bool = False,
    prefix_cache: bool = False,
    attention_impl: str = "auto",
    kv_layout: str = "static",
    share_prefill: bool = False,
    kv_cache_bytes: int | None = None,
) -> BatchedTextBackend:
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    config = config_class.from_checkpoint(checkpoint)
    model = load_dense_model(
        model_class,
        config,
        checkpoint,
        device,
        dtype=dtype,
        max_rope_len=capacity,
    )
    return BatchedTextBackend(
        model,
        capacity,
        penalty=penalty,
        cuda_graph=cuda_graph,
        prefix_cache=prefix_cache,
        attention_impl=attention_impl,
        kv_layout=kv_layout,
        share_prefill=share_prefill,
        kv_cache_bytes=kv_cache_bytes,
    )
