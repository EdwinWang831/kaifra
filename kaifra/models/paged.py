"""Copy-on-write KV pages for shared prefixes and uneven request lengths."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby

import torch

from ..scheduler import BridgeError, KVCapacityError
from .attention import PrefillMask, TorchAttentionBackend
from .prefix import CachedPrefix, prefix_key

_Layers = torch.Tensor | tuple[torch.Tensor, ...]


@dataclass
class _Page:
    # All layers with the same attention extent share the page table.
    data: _Layers  # [layers, 2, kv_heads, page_tokens, head_dim]
    nbytes: int
    units: tuple[int, ...] = ()
    owners: int = 1
    pins: int = 0

    def segment(self, start, end):
        if isinstance(self.data, tuple):
            return tuple(t[:, :, start:end] for t in self.data)
        return self.data[:, :, :, start:end]

    def copy_prefix(self, source, end):
        if isinstance(self.data, tuple) or isinstance(source.data, tuple):
            for dst, src in zip(self.data, source.data, strict=True):
                dst[:, :, :end].copy_(src[:, :, :end])
        else:
            self.data[:, :, :, :end].copy_(source.data[:, :, :, :end])


class _Arena:
    """Address pages from a single device buffer, one layer per free unit.

    Local and global blocks contain different numbers of layers. Allocating
    units independently lets either group reuse any released space.
    """

    def __init__(self, count, shape, device, dtype):
        self.data = torch.empty((count, *shape), device=device, dtype=dtype)
        self.free = list(reversed(range(count)))

    def allocate(self, layers, nbytes):
        units = tuple(self.free.pop() for _ in range(layers))
        # Contiguous allocations retain cheap multi-layer views for prefill.
        if units == tuple(range(units[0], units[0] + layers)):
            data = self.data[units[0] : units[0] + layers]
        else:
            data = tuple(self.data[i] for i in units)
        return _Page(data, nbytes, units)


@dataclass
class _Reservation:
    private_bytes: int
    first_local: int
    pinned: list[_Page] = field(default_factory=list)


@dataclass(frozen=True)
class _Span:
    reads: list[_Layers | slice]
    writes: list[tuple[_Layers, slice]]
    mask: PrefillMask


@dataclass(frozen=True)
class _DirectSpan:
    table: torch.Tensor
    length: int


@dataclass(frozen=True)
class _Run:
    tokens: slice
    batch: int
    width: int
    spans: dict[bool, _Span | _DirectSpan]


@dataclass(frozen=True)
class _Batch:
    runs: list[_Run]
    mode = "paged"
    slot_idx = None


class PagedAttentionBackend(TorchAttentionBackend):
    """Refcounted KV blocks with portable attention or direct paged decoding."""

    def __init__(
        self,
        config,
        capacity,
        *,
        device,
        dtype,
        attention_impl,
        prefix_cache,
        kv_cache_bytes=None,
    ):
        # Keep each family's default prefill path for direct Metal decoding.
        llama = attention_impl == "metal" and config.model_type == "llama"
        super().__init__(
            config,
            capacity,
            device=device,
            dtype=dtype,
            attention_impl="eager" if llama else attention_impl,
        )
        self.page_size = min(128, capacity)
        if self.all_local:
            # No full-history layer needs large blocks. Avoid paying for
            # 128 positions per page when the entire window is much shorter.
            self.page_size = min(self.page_size, max(32, self.window))
        self.prefix_cache = prefix_cache
        self.indices = []
        self.counts = {}
        for layer in range(self.num_layers):
            local = layer in self.sliding_layers
            index = self.counts.get(local, 0)
            self.indices.append((local, index))
            self.counts[local] = index + 1
        self.tables: dict[int, dict[bool, dict[int, _Page]]] = {}
        self.active: dict[int, _Reservation] = {}
        self.reserved_bytes = 0
        self.budget = kv_cache_bytes
        self.evictions = 0
        self._slots = 0
        self._zero = torch.zeros((), device=device, dtype=dtype)
        self.bytes_per_token = (
            2 * self.num_kv_heads * self.head_dim * self._zero.element_size()
        )
        self.pool_bytes = self.peak_bytes = self.allocations = 0
        self.shared_bytes = self.copies = self.live_hits = self.live_tokens = 0
        self.arena = None
        self.direct = None
        self.direct_tokens = 0
        if attention_impl == "metal":
            from .metal import MetalPagedDecode

            if device.type != "mps" or kv_cache_bytes is None:
                raise ValueError("Metal attention requires MPS and a bounded KV cache")
            units = kv_cache_bytes // (self.page_size * self.bytes_per_token)
            if units < self.num_layers:
                raise ValueError("KV cache budget cannot hold one page per layer")
            self.direct = MetalPagedDecode(
                dtype,
                self.head_dim,
                self.page_size,
                self.scale,
                round_probs=llama and dtype == torch.bfloat16,
            )
            shape = (2, self.num_kv_heads, self.page_size, self.head_dim)
            self.arena = _Arena(units, shape, device, dtype)

    @property
    def active_slot_count(self):
        return len(self.active)

    @property
    def num_slots(self):
        return max(self.active, default=-1) + 1

    def metrics(self):
        stats = {
            "kv_pool_bytes": self.pool_bytes,
            "kv_pool_peak_bytes": self.peak_bytes,
            "kv_page_size": self.page_size,
            "kv_pages_allocated_total": self.allocations,
            "kv_pages_copied_total": self.copies,
            "kv_shared_bytes_saved": self.shared_bytes,
            "kv_reserved_bytes": self.reserved_bytes,
            "kv_shared_reserved_bytes_saved": sum(
                r.private_bytes for r in self.active.values()
            )
            - self.reserved_bytes,
            "kv_cache_evictions_total": self.evictions,
            "prefix_cache_live_hits_total": self.live_hits,
            "prefix_cache_live_tokens_total": self.live_tokens,
        }
        if self.budget is not None:
            stats["kv_cache_budget_bytes"] = self.budget
        if self.direct is not None:
            stats["kv_arena_bytes"] = self.arena.data.nbytes if self.arena else 0
            stats["paged_direct_tokens_total"] = self.direct_tokens
        return stats

    def _first_local(self, end):
        return max(0, end - self.window + 1) // self.page_size - int(self.prefix_cache)

    def reservation(self, end: int, chunk: int) -> _Reservation:
        """Plan for private pages up to the final KV write, before prefix matching."""
        size = self.page_size
        pages = (end + size - 1) // size
        layers = self.counts.get(False, 0) * pages
        if self.window:
            # Both the previous and the next window can be live during a
            # forward. A wide chunk between them never needs resident pages.
            span = self.window - 1 + size - 1
            retained = (span + size - 1) // size + int(self.prefix_cache)
            local_pages = min(
                (span + chunk + size - 1) // size + int(self.prefix_cache),
                2 * retained,
            )
            layers += self.counts[True] * min(pages, local_pages)
        required = layers * size * self.bytes_per_token
        if self.budget is not None and required > self.budget:
            raise ValueError(
                f"request requires {required} bytes of paged KV, budget is {self.budget} bytes"
            )
        return _Reservation(required, self._first_local(end))

    def _reserve(self, request, source, length):
        # A complete prefix page can only be charged once if both requests
        # must keep it through their last possible write. Shorter-lived local
        # pages and partial pages can still require private storage later.
        total = self.reserved_bytes + request.private_bytes
        parent = self.active.get(source)
        new_parent_pins = []
        if source is not None:
            for local, blocks in self.tables[source].items():
                for index, page in blocks.items():
                    if (index + 1) * self.page_size > length:
                        break
                    if local and index < request.first_local:
                        continue
                    if not page.pins:
                        if parent is None:
                            # Already paid for by this request. Do not charge
                            # another copy to an idle sibling in _trim_idle.
                            request.pinned.append(page)
                            continue
                        if local and index < parent.first_local:
                            continue
                        new_parent_pins.append(page)
                    request.pinned.append(page)
                    total -= page.nbytes
        if self.budget is not None and total > self.budget:
            raise KVCapacityError(
                f"paged KV reservations would require {total} bytes, budget is {self.budget} bytes"
            )
        # Only commit pins after the admission check. A failed retry cannot
        # retain a live page or steal a future writer's reservation.
        if new_parent_pins:
            parent.pinned.extend(new_parent_pins)
            for page in new_parent_pins:
                page.pins += 1
        for page in request.pinned:
            page.pins += 1
        self.reserved_bytes = total

    def _trim_idle(self, idle, selected):
        # Keep the newest idle entries that still fit. A shared page is
        # already paid for by its newest idle or pinned active owner.
        remaining = self.budget - self.reserved_bytes
        seen = set()
        for slot in reversed(tuple(idle)):
            if slot == selected:
                continue
            if remaining >= 0:
                for blocks in self.tables[slot].values():
                    for page in blocks.values():
                        if not page.pins and id(page) not in seen:
                            seen.add(id(page))
                            remaining -= page.nbytes
            if remaining < 0:
                del idle[slot]
                self._discard(slot)
                self.evictions += 1

    def _allocate(self, local):
        layers = self.counts[local]
        size = layers * self.page_size * self.bytes_per_token
        if self.budget is not None and self.pool_bytes + size > self.budget:
            raise BridgeError("paged KV allocation exceeded reserved storage")
        if self.arena is not None:
            page = self.arena.allocate(layers, size)
        else:
            shape = (layers, 2, self.num_kv_heads, self.page_size, self.head_dim)
            page = _Page(torch.empty(shape, dtype=self.dtype, device=self.device), size)
        self.allocations += 1
        self.pool_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.pool_bytes)
        return page

    def _drop(self, page):
        page.owners -= 1
        if page.owners:
            self.shared_bytes -= page.nbytes
        else:
            self.pool_bytes -= page.nbytes
            if self.arena is not None:
                self.arena.free.extend(reversed(page.units))

    def _discard(self, slot):
        for blocks in self.tables.pop(slot, {}).values():
            for page in blocks.values():
                self._drop(page)

    def _fork(self, slot, source, length):
        # Take references before dropping an idle destination. Source can
        # be the same slot when resuming or rewinding a completed request.
        tables = {local: {} for local in self.counts}
        if source is not None:
            for local, blocks in self.tables[source].items():
                for index, page in blocks.items():
                    if index * self.page_size >= length:
                        break
                    page.owners += 1
                    self.shared_bytes += page.nbytes
                    tables[local][index] = page
        self._discard(slot)
        self.tables[slot] = tables

    def allocate_slot(
        self, source=None, length=0, *, reservation, idle=None, max_slots=1
    ):
        self._reserve(reservation, source, length)
        if source is not None and source in self.active:
            self.live_hits += 1
            self.live_tokens += length
        # A replay or continuation refreshes its own entry. When a different
        # document only shares the chat header, fork it into a spare slot
        # instead of overwriting the document on every sequential request.
        bounded = self.budget is not None
        if (
            idle
            and source in idle
            and (not bounded or length >= idle[source].prompt_size)
        ):
            slot = source
        else:
            slot = next((i for i in range(self._slots) if i not in self.tables), None)
            if slot is None:
                if idle and (not bounded or self._slots >= max_slots):
                    slot = next(iter(idle))
                else:
                    slot = self._slots
                    self._slots += 1
        self._fork(slot, source, length)
        self.active[slot] = reservation
        if self.budget is not None and idle:
            self._trim_idle(idle, slot)
        return slot

    def earliest(self, slot):
        # A fork must have window-1 previous keys, even if its full-attention
        # history is still available from the beginning.
        first = next(iter(self.tables[slot].get(True, {})), 0)
        return first * self.page_size + self.window - 1 if first else 0

    def live_prefixes(self, active_prompts):
        for state, prompt in active_prompts:
            size = min(state.position, len(prompt))
            if size:
                yield (
                    state.slot,
                    CachedPrefix(
                        state.prompt_key or prefix_key(prompt),
                        size,
                        None,
                        len(prompt),
                        state.prompt_hidden,
                        self.earliest(state.slot),
                    ),
                )

    def release_slot(self, slot, *, retain=False):
        request = self.active.pop(slot)
        self.reserved_bytes -= request.private_bytes
        for page in request.pinned:
            page.pins -= 1
            if page.pins:
                self.reserved_bytes += page.nbytes
        if not retain:
            self._discard(slot)

    def clear_storage(self):
        if self.active:
            raise BridgeError("cannot clear KV storage with active requests")
        for slot in list(self.tables):
            self._discard(slot)

    def close(self):
        self.clear_storage()
        self.arena = None

    def physical_slot(self, slot):
        return self, slot

    def detach_followers(self, copies):
        # Finished pages stay in every table. Only the writable boundary must
        # lose its sibling references before the representative appends to it.
        for _, rows in copies:
            index, offset = divmod(rows[0][0].position, self.page_size)
            if not offset:
                continue
            for _, _, slot in rows[1:]:
                for blocks in self.tables[slot].values():
                    self._drop(blocks.pop(index))

    def copy_prompt_chunk(self, source, destinations, past, width):
        size = self.page_size
        end = past + width
        owners = [self.active[slot] for slot in (source, *destinations)]
        for local, blocks in self.tables[source].items():
            first = past // size
            peers = [self.tables[slot][local] for slot in destinations]
            if local:
                keep = self._first_local(end)
                for table in peers:
                    self._trim_local(table, keep)
                first = max(first, keep)
            for index in range(first, (end + size - 1) // size):
                page = blocks[index]
                for table in peers:
                    table[index] = page
                page.owners += len(peers)
                self.shared_bytes += page.nbytes * len(peers)
                # This page has just become immutable. Give back duplicate
                # reservations only for owners that cannot slide past it.
                if (index + 1) * size <= end:
                    stable = (
                        [r for r in owners if index >= r.first_local]
                        if local
                        else owners
                    )
                    if len(stable) >= 2:
                        for request in stable:
                            request.pinned.append(page)
                        page.pins += len(stable)
                        self.reserved_bytes -= page.nbytes * (len(stable) - 1)

    def _trim_local(self, blocks, keep):
        while blocks and (oldest := next(iter(blocks))) < keep:
            self._drop(blocks.pop(oldest))

    def _span(self, rows, local, width, offset, retired):
        size = self.page_size
        lengths = [row.position + width for row, _ in rows]
        if local:
            lengths = [min(n, self.window - 1 + width) for n in lengths]
        longest = max(lengths)
        reads, writes = [], []
        direct = width == 1 and self.direct is not None
        lines = []
        for (row, state), length in zip(rows, lengths, strict=True):
            past = row.position
            end = past + width
            start = end - length
            blocks = self.tables[state.slot][local]
            keep = self._first_local(end) if local else 0
            first = start // size
            skip = local and width > 1 and keep > past // size
            if skip:
                # The old boundary falls out of the window. Leave it intact
                # until every row plans its reads, and attend directly to the
                # projected input instead of writing and rereading lost pages.
                if start < past:
                    for index in range(first, (past + size - 1) // size):
                        base = index * size
                        reads.append(
                            blocks[index].segment(
                                max(0, start - base), min(size, past - base)
                            )
                        )
                    reads.append(slice(offset, offset + width))
                first = keep
            if direct:
                line = [start % size, length]
            for index in range(first, (end + size - 1) // size):
                base = index * size
                begin, limit = max(0, past - base), min(size, end - base)
                page = blocks.get(index)
                if page is None:
                    if begin:
                        raise BridgeError("missing KV page from prefix")
                    page = blocks[index] = self._allocate(local)
                elif begin < limit and page.owners > 1:
                    # Only the unfinished boundary block can be written
                    # by two branches. Full pages remain immutable.
                    new = self._allocate(local)
                    if begin:
                        new.copy_prefix(page, begin)
                    self.copies += 1
                    self._drop(page)
                    page = blocks[index] = new
                if direct:
                    line.extend(page.units)
                    continue
                if begin < limit:
                    src = slice(
                        offset + base + begin - past, offset + base + limit - past
                    )
                    writes.append((page.segment(begin, limit), src))
                if longest > width and not skip:
                    reads.append(page.segment(max(0, start - base), limit))
            if direct:
                lines.append(line)
            elif length < longest:
                # Never read uninitialized KV, even for masked columns.
                reads.append(
                    self._zero.expand(
                        self.counts[local],
                        2,
                        self.num_kv_heads,
                        longest - length,
                        self.head_dim,
                    )
                )
            offset += width
            if local and blocks and next(iter(blocks)) < keep:
                retired.append((blocks, keep))
        if direct:
            # Only pad the page table. The kernel skips invalid KV positions.
            stride = max(map(len, lines))
            for line in lines:
                line.extend([0] * (stride - len(line)))
            return _DirectSpan(
                torch.tensor(lines, device=self.device, dtype=torch.int32), longest
            )
        if min(lengths) != longest:
            valid = torch.tensor(lengths, device=self.device)
            mask = (torch.arange(longest, device=self.device) < valid[:, None])[
                :, None, None, :
            ]
        else:
            past = rows[0][0].position
            mask = self._local_mask(past, width) if local else None
            if mask is None:
                mask = self._causal_mask(past, width)
        return _Span(reads, writes, mask)

    def prepare_batch(self, active_items):
        runs = []
        retired = []
        offset = 0

        def shape(item):
            row, _ = item
            # Single-token queries can share attention within a page count,
            # bounding zero padding while batching staggered decoder positions.
            width = len(row.token_ids)
            if width == 1 and self.direct is not None:
                return 0, width
            return (
                row.position // self.page_size if width == 1 else row.position
            ), width

        for (_, width), pairs in groupby(active_items, key=shape):
            rows = list(pairs)
            end = offset + len(rows) * width
            spans = {
                local: self._span(rows, local, width, offset, retired)
                for local in self.counts
            }
            runs.append(_Run(slice(offset, end), len(rows), width, spans))
            if width == 1 and self.direct is not None:
                self.direct_tokens += len(rows)
            offset = end
        # A sliding window can drop a page read by this very forward.
        # Do not reassign its arena units while planning another row.
        for blocks, keep in retired:
            self._trim_local(blocks, keep)
        return _Batch(runs)

    def forward(self, layer_idx, q, k, v, batch_meta):
        local, layer = self.indices[layer_idx]
        outputs = []
        kv = None
        for run in batch_meta.runs:
            span = run.spans[local]
            if isinstance(span, _DirectSpan):
                out = self.direct(
                    q[run.tokens],
                    k[run.tokens],
                    v[run.tokens],
                    self.arena.data,
                    span.table,
                    layer,
                    self.counts[local],
                    span.length,
                )
                outputs.append(out.view(run.batch, self.q_size))
                continue
            if kv is None:
                kv = torch.stack((k, v)).transpose(1, 2)
            for target, tokens in span.writes:
                target[layer].copy_(kv[:, :, tokens])
            pages = span.reads
            # Portable SDPA accepts a contiguous sequence, not a block table.
            # Materialize one layer and one run, never the whole model's KV.
            if not pages:
                values = kv[:, :, run.tokens]
            elif len(pages) == 1:
                values = pages[0][layer]
            else:
                values = torch.cat(
                    [kv[:, :, p] if isinstance(p, slice) else p[layer] for p in pages],
                    dim=2,
                )
            keys, values = values.unflatten(2, (run.batch, -1)).transpose(1, 2)
            if run.width == 1:
                query = q[run.tokens].reshape(run.batch, *self.decode_shape)
                out = self._attend(
                    query,
                    keys,
                    values,
                    attn_mask=span.mask,
                    scale=self.scale,
                    enable_gqa=self.decode_gqa,
                )
            else:
                query = (
                    q[run.tokens].unflatten(0, (run.batch, run.width)).transpose(1, 2)
                )
                out = self._prefill(query, keys, values, span.mask).transpose(1, 2)
            outputs.append(out.reshape(-1, self.q_size))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
