"""Request handles, step plans and fenced execution shared by both schedulers."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import uuid4


class BridgeError(RuntimeError):
    pass


class KVCapacityError(BridgeError):
    """The request fits on its own. Retry on retirement or prefix progress."""


@dataclass(frozen=True)
class RequestHandle:
    owner: str
    slot: int
    generation: int
    request_id: str


@dataclass(frozen=True)
class WorkRow:
    handle: RequestHandle
    position: int
    token_ids: tuple[int, ...]
    prompt: bool
    last_prompt_chunk: bool


@dataclass(eq=False)
class Plan:
    owner: str
    serial: int
    rows: tuple[WorkRow, ...]
    metadata: object
    native_output: object
    executed: bool = False
    predictions: tuple[int, ...] = ()


class _BatchScheduler:
    """Handle ownership, request validation and fenced dispatch for both schedulers."""

    def __init__(
        self,
        backend,
        *,
        vocab_size,
        eos_ids,
        capacity=128,
        max_requests=2,
        token_budget=32,
    ):
        self.backend = backend
        self.token_budget = token_budget
        self.vocab_size, self.eos_ids = vocab_size, frozenset(eos_ids)
        if not self.eos_ids or any(not 0 <= t < vocab_size for t in self.eos_ids):
            raise ValueError("invalid EOS set")
        if (
            type(max_requests) is not int
            or max_requests < 1
            or type(token_budget) is not int
            or token_budget < max_requests
        ):
            raise ValueError("token budget must be at least max_requests")
        self.capacity, self.max_requests = capacity, max_requests
        self.owner, self.serial = uuid4().hex, 0
        self.generations = [0] * max_requests
        self.slots = [None] * max_requests
        self.requests, self.completed = {}, {}
        self.pending, self.poisoned, self.closed = None, False, False

    def _ready(self):
        if self.closed or self.poisoned:
            raise BridgeError("bridge is closed or quarantined")

    def _entry(self, handle):
        if not isinstance(handle, RequestHandle) or handle.owner != self.owner:
            raise BridgeError("foreign handle")
        entry = self.requests.get(handle.request_id)
        if entry is None or entry["handle"] != handle:
            raise BridgeError("stale handle")
        return entry

    def _new_request(self, request_id, prompt_ids, max_tokens):
        self._ready()
        ids = tuple(prompt_ids)
        if (
            not isinstance(request_id, str)
            or not request_id
            or request_id in self.requests
        ):
            raise BridgeError("empty or duplicate request ID")
        if (
            not ids
            or any(type(t) is not int or not 0 <= t < self.vocab_size for t in ids)
            or type(max_tokens) is not int
            or max_tokens < 1
            or len(ids) + max_tokens > self.capacity
        ):
            raise ValueError("invalid token IDs or context/output budget")
        if None not in self.slots:
            raise BridgeError("request slots full")
        slot = self.slots.index(None)
        self.generations[slot] += 1
        handle = RequestHandle(self.owner, slot, self.generations[slot], request_id)
        return handle, ids

    def _create_state(self, handle, sampler, ids, max_tokens):
        kwargs = {}
        if getattr(self.backend, "needs_request_shape", False):
            kwargs.update(
                prompt_ids=ids, max_tokens=max_tokens, token_budget=self.token_budget
            )
        if getattr(self.backend, "live_prefixes", False):
            kwargs["max_requests"] = self.max_requests
            # Only committed prompt IDs are eligible. No cancelled, generated
            # or in-flight tokens participate in active prefix lookup.
            if self.pending is None:
                kwargs["active_prompts"] = (
                    (e["state"], e["prompt_ids"])
                    for e in self.requests.values()
                    if not e["cancelled"] and e["position"]
                )
        if sampler is not None:
            kwargs["sampler"] = sampler
        return self.backend.create(handle, **kwargs)

    def _plan(self, plan):
        self._ready()
        if plan is not self.pending or plan.owner != self.owner:
            raise BridgeError("stale or foreign plan")

    def _validate_prediction(self, row, state, token):
        if token is None and row.prompt and not row.last_prompt_chunk:
            # An intermediate prompt chunk has a placeholder, never a publication.
            token = 0
        if type(token) is not int or not 0 <= token < self.vocab_size:
            raise BridgeError("invalid backend token")
        if self.backend.position(state) != row.position + len(row.token_ids):
            raise BridgeError("backend failed to advance exactly the planned rows")
        return token

    def execute(self, plan):
        self._plan(plan)
        if plan.executed:
            raise BridgeError("plan already executed")
        try:
            execute_batch = getattr(self.backend, "execute_batch", None)
            if execute_batch is not None:
                predictions = [0] * len(plan.rows)
                active_indices = []
                active_items = []
                for index, row in enumerate(plan.rows):
                    entry = self._entry(row.handle)
                    if not entry["cancelled"]:
                        active_indices.append(index)
                        active_items.append((row, entry["state"]))
                if active_items:
                    batch_tokens = execute_batch(list(active_items))
                    if (
                        not isinstance(batch_tokens, Sequence)
                        or isinstance(batch_tokens, (str, bytes, bytearray))
                        or len(batch_tokens) != len(active_items)
                    ):
                        raise BridgeError(
                            "backend batch result length does not match active rows"
                        )
                    for index, (row, state), token in zip(
                        active_indices, active_items, batch_tokens, strict=True
                    ):
                        predictions[index] = self._validate_prediction(
                            row, state, token
                        )
            else:
                predictions = []
                for row in plan.rows:
                    entry = self._entry(row.handle)
                    if entry["cancelled"]:
                        predictions.append(0)
                    else:
                        token = self.backend.advance(row, entry["state"])
                        predictions.append(
                            self._validate_prediction(row, entry["state"], token)
                        )
            plan.predictions, plan.executed = tuple(predictions), True
        except Exception:
            self.poisoned = True
            raise

    def step(self):
        plan = self.prepare()
        self.execute(plan)
        self.complete(plan)
        return plan

    def finish_at_stop(self, handle):
        """Retire a decoded stop string at the committed step boundary."""
        self._ready()
        entry = self._entry(handle)
        if self.pending is not None or entry["cancelled"]:
            raise BridgeError("stop requires an active request and a completed plan")
        self._retire(stopped=handle)
        return self.completed[handle]
