"""Controllable backends and device fences for scheduler, worker and HTTP tests."""

from threading import Event
from types import SimpleNamespace

from kaifra.scheduler import BridgeError, RequestHandle


class ScriptedBatchedBackend:
    gpu_batch = True

    def __init__(self, handler=None):
        self.handler = handler
        self.batch_calls = []
        self.advance_calls = []
        self.released = []
        self.synced = 0

    def create(self, handle):
        return SimpleNamespace(handle=handle, position=0)

    def position(self, state):
        return state.position

    def advance(self, row, state):
        self.advance_calls.append((row, state))
        raise AssertionError("batched bridge must use execute_batch, not advance")

    def execute_batch(self, active_items):
        self.batch_calls.append(list(active_items))
        if self.handler is not None:
            return self.handler(active_items)
        tokens = []
        for row, state in active_items:
            state.position += len(row.token_ids)
            if row.prompt and not row.last_prompt_chunk:
                tokens.append(None)
            else:
                tokens.append(10 + row.handle.slot)
        return tokens

    def release(self, handle, state):
        self.released.append(handle)

    def synchronize(self):
        self.synced += 1


class ScriptedSerialBackend:
    def __init__(self, handler=None):
        self.handler = handler
        self.advance_calls = []
        self.released = []

    def create(self, handle):
        return SimpleNamespace(handle=handle, position=0)

    def position(self, state):
        return state.position

    def advance(self, row, state):
        self.advance_calls.append((row, state))
        if self.handler is not None:
            return self.handler(row, state)
        state.position += len(row.token_ids)
        if row.prompt and not row.last_prompt_chunk:
            return None
        return 10 + row.handle.slot

    def release(self, handle, state):
        self.released.append(handle)

    def synchronize(self):
        pass


class FakeData:
    def __init__(self, ids):
        self.ids = list(ids)

    def get_len(self):
        return len(self.ids)

    def get_last_token_id(self):
        return self.ids[-1]


class ScriptedBridge:
    """Only the bridge boundary is faked, to inject completion/failure timing."""

    def __init__(self):
        self.requests, self.completed = {}, {}
        self.capacity, self.eos_ids = 32, {9, 10}
        self.closed = self.poisoned = False
        self.generation = 0
        self.backend = SimpleNamespace(synchronize=lambda: None, release=self.release)
        self.released = []
        self.fail = False
        self.drained = False

    def _ready(self):
        if self.closed or self.poisoned:
            raise BridgeError("closed or quarantined")

    def add(self, name, ids, limit):
        self._ready()
        if not isinstance(name, str) or not name:
            raise ValueError("request ID")
        if not ids or len(ids) + limit > self.capacity or limit < 1:
            raise ValueError("capacity")
        if name in self.requests:
            raise BridgeError("duplicate")
        self.generation += 1
        h = RequestHandle("test", 0, self.generation, name)
        self.requests[name] = dict(
            handle=h,
            seq=SimpleNamespace(data=FakeData(ids), num_cached_tokens=0),
            state=object(),
            cancelled=False,
            prompt_length=len(ids),
            limit=limit,
        )
        return h

    def progress(self, handle):
        entry = self.requests[handle.request_id]
        seq = entry["seq"]
        return (
            seq.data.get_len() - entry["prompt_length"],
            seq.data.get_last_token_id(),
            seq.num_cached_tokens,
        )

    def cancel(self, handle):
        entry = self.requests.get(handle.request_id)
        if entry is None or entry["handle"] != handle:
            raise BridgeError("stale")
        entry["cancelled"] = True

    def step(self):
        self._ready()
        if self.fail:
            raise RuntimeError("injected backend failure")
        for name, e in list(self.requests.items()):
            seq, n = e["seq"], e["prompt_length"]
            if not e["cancelled"]:
                seq.num_cached_tokens = len(seq.data.ids)
                seq.data.ids.append(
                    9 if name == "eos" else 10 if name == "other_eos" else 3
                )
            tokens = seq.data.ids[n:]
            if (
                e["cancelled"]
                or tokens[-1] in self.eos_ids
                or len(tokens) == e["limit"]
            ):
                self.completed[e["handle"]] = dict(
                    token_ids=list(tokens),
                    processed_position=seq.num_cached_tokens,
                    cancelled=e["cancelled"],
                )
                self.release(e["handle"], e["state"])
                del self.requests[name]

    def release(self, h, state):
        self.released.append(h)

    def drain(self):
        self.drained = True

    def close(self):
        for e in self.requests.values():
            self.release(e["handle"], e["state"])
        self.requests.clear()
        self.closed = True


class DeferredBridge(ScriptedBridge):
    max_requests = 2

    def __init__(self, gate=None):
        super().__init__()
        self.gate = gate or Event()
        self.started = Event()
        self.pending = None
        self.batch_sizes = []

    def prepare(self):
        self._ready()
        if self.pending is not None:
            raise RuntimeError("duplicate pending plan")
        self.pending = SimpleNamespace(executed=False, metrics=())
        return self.pending

    def execute_async(self, plan):
        if plan is not self.pending:
            raise RuntimeError("foreign plan")
        self.batch_sizes.append(len(self.requests))
        self.started.set()

    def poll(self, plan):
        if plan is not self.pending:
            raise RuntimeError("foreign plan")
        plan.executed = self.gate.is_set()
        return plan.executed

    def complete(self, plan):
        if plan is not self.pending or not plan.executed:
            raise RuntimeError("publish before completion")
        super().step()
        self.pending = None
