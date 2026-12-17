"""Kaifra continuous batching and per-step prefill allocation."""

from .config import PREFILL_BUDGETS
from .dispatch import (
    BridgeError,
    KVCapacityError,
    Plan,
    RequestHandle,
    WorkRow,
    _BatchScheduler,
)
from .native import SchedulerBridge

# Retain the original import paths for the scheduler API.
__all__ = [
    "BridgeError",
    "KVCapacityError",
    "KaifraScheduler",
    "Plan",
    "RequestHandle",
    "SchedulerBridge",
    "WorkRow",
]


class KaifraScheduler(_BatchScheduler):
    """Continuous batching without a compiled scheduler or distributed group."""

    def __init__(self, backend, *, prefill_budget="scheduled", **limits):
        super().__init__(backend, **limits)
        if prefill_budget not in PREFILL_BUDGETS:
            raise ValueError("prefill budget must be scheduled or computed")
        if prefill_budget == "computed" and not getattr(
            backend, "share_prefill", False
        ):
            raise ValueError("computed prefill budget requires shared prefill")
        self.prefill_budget = prefill_budget

    def add(self, request_id, prompt_ids, max_tokens, *, sampler=None):
        handle, ids = self._new_request(request_id, prompt_ids, max_tokens)
        state = self._create_state(handle, sampler, ids, max_tokens)
        self.requests[request_id] = dict(
            handle=handle,
            state=state,
            cancelled=False,
            prompt_ids=ids,
            max_tokens=max_tokens,
            position=self.backend.position(state),
            tokens=[],
        )
        self.slots[handle.slot] = handle
        return handle

    def cancel(self, handle):
        self._ready()
        entry = self._entry(handle)
        if entry["cancelled"]:
            raise BridgeError("request already terminal")
        # A prepared or executing row keeps its slot until complete().
        entry["cancelled"] = True

    def progress(self, handle):
        entry = self._entry(handle)
        tokens = entry["tokens"]
        return len(tokens), tokens[-1] if tokens else None, entry["position"]

    def _retire(self, *, stopped=None):
        for request_id, entry in list(self.requests.items()):
            tokens = entry["tokens"]
            if entry["cancelled"]:
                status = "cancelled"
            elif entry["handle"] == stopped or (tokens and tokens[-1] in self.eos_ids):
                status = "stop"
            elif len(tokens) == entry["max_tokens"]:
                status = "length"
            else:
                continue
            handle = entry["handle"]
            if (
                not entry["cancelled"]
                and getattr(self.backend, "prefix_cache", None) is not None
            ):
                self.backend.remember_prefix(
                    entry["state"], entry["prompt_ids"], tokens
                )
            self.backend.release(handle, entry["state"])
            self.completed[handle] = dict(
                token_ids=tokens,
                processed_position=entry["position"],
                status=status,
                cancelled=entry["cancelled"],
            )
            self.slots[handle.slot] = None
            del self.requests[request_id]

    def _prefill_widths(self, prompts, budget):
        # Prompts are sorted by remaining length. Redistribute unused shares
        # until the rest all need at least one more token than their share.
        widths = []
        for i, entry in enumerate(prompts):
            share, spare = divmod(budget, len(prompts) - i)
            remaining = len(entry["prompt_ids"]) - entry["position"]
            if (
                remaining > share
                and spare
                and getattr(self.backend, "share_prefill", False)
            ):
                break
            width = min(remaining, share)
            widths.append(width)
            budget -= width
        else:
            return widths

        # Giving a single sibling one extra token would split the group for
        # the rest of its prompt. Distribute spare tokens to whole groups in
        # the usual tail-first order, keeping the logical step budget intact.
        groups = {}
        widths.extend([share] * (len(prompts) - i))
        for j in range(len(prompts) - 1, i - 1, -1):
            entry = prompts[j]
            pos = entry["position"]
            parent = entry["state"].shared_prefix
            key = (
                j
                if pos and parent is None
                else (parent, entry["prompt_ids"][pos : pos + share])
            )
            groups.setdefault(key, []).append(j)
        for group in groups.values():
            if len(group) <= spare:
                for j in group:
                    widths[j] += 1
                spare -= len(group)
                if not spare:
                    break
        return widths

    def _extend_shared_prefill(self, prompts, widths):
        # Each group can spend its own combined allowance once. Unrelated
        # rows keep their original shares, even when a group diverges early.
        groups = {}
        for index, (entry, width) in enumerate(zip(prompts, widths, strict=True)):
            pos, ids = entry["position"], entry["prompt_ids"]
            if pos + width == len(ids):
                continue
            group = self.backend.prefill_group(entry["state"])
            if group is not None:
                key = (group, pos, ids[pos : pos + width])
                groups.setdefault(key, []).append(index)

        for (_, pos, chunk), indices in groups.items():
            if len(indices) < 2:
                continue
            # The scheduler sorted shortest remaining prompts first. Never
            # combine a final chunk (needs logits) with an intermediate one.
            ids = prompts[indices[0]]["prompt_ids"]
            end = min(pos + len(chunk) * len(indices), len(ids))
            if len(prompts[indices[-1]]["prompt_ids"]) != len(ids):
                end = min(end, len(ids) - 1)
            start = pos + len(chunk)
            for index in indices[1:]:
                peer = prompts[index]["prompt_ids"]
                if ids[start:end] != peer[start:end]:
                    end = next(i for i in range(start, end) if ids[i] != peer[i])
            for index in indices:
                widths[index] = end - pos

    def prepare(self):
        self._ready()
        if self.pending is not None:
            raise BridgeError("previous plan not completed")
        try:
            self._retire()
            rows = []
            prompts = []
            # Reserve one token per decoder first. The remaining budget is
            # at least the number of prompts, so no admitted row can starve.
            for entry in self.requests.values():
                pos = entry["position"]
                if self.backend.position(entry["state"]) != pos:
                    raise BridgeError("scheduler/device committed position mismatch")
                if pos < len(entry["prompt_ids"]):
                    prompts.append(entry)
                else:
                    rows.append(
                        WorkRow(
                            entry["handle"], pos, (entry["tokens"][-1],), False, False
                        )
                    )

            budget = self.token_budget - len(rows)
            prompts.sort(key=lambda e: len(e["prompt_ids"]) - e["position"])
            widths = self._prefill_widths(prompts, budget)
            if self.prefill_budget == "computed" and len(prompts) > 1:
                self._extend_shared_prefill(prompts, widths)
            for entry, width in zip(prompts, widths, strict=True):
                prompt, pos = entry["prompt_ids"], entry["position"]
                end = pos + width
                rows.append(
                    WorkRow(
                        entry["handle"], pos, prompt[pos:end], True, end == len(prompt)
                    )
                )

            self.serial += 1
            self.pending = Plan(self.owner, self.serial, tuple(rows), None, None)
            return self.pending
        except Exception:
            self.poisoned = True
            raise

    def complete(self, plan):
        self._plan(plan)
        if not plan.executed:
            raise BridgeError("backend fence not completed")
        try:
            pushed = []
            for row, token in zip(plan.rows, plan.predictions, strict=True):
                entry = self._entry(row.handle)
                if entry["cancelled"]:
                    pushed.append(0)
                    continue
                entry["position"] = row.position + len(row.token_ids)
                publish = not row.prompt or row.last_prompt_chunk
                if publish:
                    entry["tokens"].append(token)
                pushed.append(int(publish))
            self.pending = None
            self._retire()
            return pushed
        except Exception:
            self.poisoned = True
            raise

    def drain(self, max_steps=2048):
        for _ in range(max_steps):
            if not self.requests:
                return
            self.step()
        if self.requests:
            raise BridgeError("scheduler made no bounded progress")

    def close(self):
        self._ready()
        if self.pending is not None:
            raise BridgeError("cannot close with an unfinished plan")
        for entry in self.requests.values():
            entry["cancelled"] = True
        self._retire()
        self.closed = True
