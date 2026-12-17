"""One owner thread drives native plans and polls GPU completion events.

Clients submit/cancel independently; each generation has a bounded output queue.
No consumer drives the scheduler. Native publication and cancellation have a
serialized boundary, and slot reuse follows the completed device fence.
"""

import time
from collections import deque
from concurrent.futures import CancelledError, Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import nullcontext
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Condition, Thread

from .scheduler import BridgeError, KVCapacityError


class WorkerBusy(BridgeError):
    pass


class WorkerFailed(BridgeError):
    pass


@dataclass(frozen=True)
class StreamFailure:
    error: str


@dataclass
class Submission:
    request_id: str
    payload: object
    max_tokens: int
    options: dict
    kind: str
    stream: bool
    future: Future
    queued_at: float = field(default_factory=time.perf_counter)
    blocked_at: tuple[int, int] | None = None


class Subscription:
    def __init__(self, worker, handle, capacity):
        self.worker, self.handle = worker, handle
        self.events = Queue(capacity)
        self.done = False
        self.closed = False
        self.cancel_requested = False

    def receive(self, timeout=None):
        if self.closed:
            raise WorkerFailed("stream is closed")
        item = self.events.get(timeout=timeout)
        if isinstance(item, StreamFailure):
            self.close()
            raise WorkerFailed(item.error)
        if item.finish_reason is not None:
            self.close()
        return item

    def cancel(self):
        return self.worker.cancel(self.handle)

    def close(self):
        self.worker.release(self)

    def __iter__(self):
        while True:
            event = self.receive()
            yield event
            if event.finish_reason is not None:
                return


class AsyncWorker:
    def __init__(
        self,
        engine_factory,
        *,
        context_factory=nullcontext,
        max_streams=2,
        event_capacity=64,
        poll_seconds=0.001,
    ):
        if (
            type(max_streams) is not int
            or max_streams < 1
            or type(event_capacity) is not int
            or event_capacity < 2
            or not 0 < poll_seconds <= 1
        ):
            raise ValueError("invalid worker bounds")
        self.engine_factory, self.context_factory = engine_factory, context_factory
        self.max_streams, self.event_capacity = max_streams, event_capacity
        self.poll_seconds = poll_seconds
        self.condition = Condition()
        self.pending = deque()
        self.ids = {}
        self.subscriptions = {}
        self.cancellations = set()
        self.ready = Future()
        self.thread = None
        self.engine = None
        self.state = "new"
        self.error = None
        self.active_count = 0
        self.phase = None
        self.capabilities = {}
        self.metrics = {
            name: 0
            for name in (
                "requests_submitted_total",
                "requests_admitted_total",
                "requests_completed_total",
                "requests_cancelled_total",
                "requests_failed_total",
                "admission_rejected_total",
                "admission_cancelled_total",
                "admission_seconds_count",
                "kv_admission_waits_total",
                "admission_timeouts_total",
                "output_tokens_total",
                "worker_failures_total",
                "ttft_seconds_count",
                "request_seconds_count",
            )
        }
        self.metrics.update(
            ttft_seconds_sum=0.0, request_seconds_sum=0.0, admission_seconds_sum=0.0
        )
        self._metric_handles = {}

    def start(self, timeout=30):
        with self.condition:
            if self.thread is not None:
                raise WorkerFailed("worker already started")
            self.state = "starting"
            self.thread = Thread(
                target=self._run, name="kaifra-model-owner", daemon=False
            )
            self.thread.start()
        self.ready.result(timeout=timeout)
        return self

    def _submit(
        self,
        request_id,
        payload,
        kind,
        *,
        max_tokens=128,
        temperature=0,
        top_p=1.0,
        top_k=None,
        seed=None,
        stop=None,
        stream=True,
        timeout=30,
        cancel_if=None,
    ):
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("nonempty request ID required")
        future = Future()
        options = dict(
            temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, stop=stop
        )
        command = Submission(
            request_id, payload, max_tokens, options, kind, stream, future
        )
        with self.condition:
            if self.state != "ready":
                raise WorkerFailed(self.error or "worker is not accepting requests")
            if request_id in self.ids:
                self.metrics["admission_rejected_total"] += 1
                raise WorkerBusy("request ID already has an open stream")
            if len(self.ids) >= self.max_streams:
                self.metrics["admission_rejected_total"] += 1
                raise WorkerBusy("worker request streams are full")
            self.metrics["requests_submitted_total"] += 1
            self.ids[request_id] = command
            self.pending.append(command)
            self.condition.notify_all()
        try:
            if cancel_if is None:
                return future.result(timeout=timeout)
            deadline = (
                time.monotonic() + timeout if timeout is not None else float("inf")
            )
            while True:
                try:
                    return future.result(timeout=min(0.1, deadline - time.monotonic()))
                except FutureTimeout:
                    if time.monotonic() >= deadline:
                        raise
                    try:
                        cancelled = cancel_if()
                    except Exception:
                        self._withdraw(command)
                        raise
                    if cancelled:
                        self._withdraw(command)
                        return None
        except CancelledError:
            raise WorkerBusy("request admission was cancelled") from None
        except FutureTimeout:
            self._withdraw(command, timed_out=True)
            raise WorkerBusy("request admission timed out") from None

    def _withdraw(self, command, *, timed_out=False):
        with self.condition:
            if timed_out:
                self.metrics["admission_timeouts_total"] += 1
            if self.ids.get(command.request_id) is command:
                self.pending.remove(command)
                del self.ids[command.request_id]
                command.future.cancel()
                if not timed_out:
                    self.metrics["admission_cancelled_total"] += 1
                self.condition.notify_all()
                return True
            # Admission and withdrawal are serialized here. If publication
            # won the race, close exactly the subscription it created.
            future = command.future
            if not future.cancelled() and future.exception() is None:
                future.result().close()
            return False

    def submit(self, request_id, messages, **options):
        return self._submit(request_id, messages, "chat", **options)

    def submit_tokens(self, request_id, ids, **options):
        return self._submit(request_id, tuple(ids), "tokens", **options)

    def submit_prompt(self, request_id, prompt, **options):
        return self._submit(request_id, prompt, "text", **options)

    def cancel(self, handle):
        with self.condition:
            sub = self.subscriptions.get(handle)
            if sub is None or sub.done or sub.closed:
                return False
            sub.cancel_requested = True
            self.cancellations.add(handle)
            self.condition.notify_all()
            return True

    def cancel_id(self, request_id):
        with self.condition:
            owner = self.ids.get(request_id)
            if isinstance(owner, Subscription):
                return self.cancel(owner.handle)
            if isinstance(owner, Submission):
                return self._withdraw(owner)
            return False

    def release(self, sub):
        with self.condition:
            if sub.closed:
                return
            sub.closed = True
            if not sub.done:
                self.cancellations.add(sub.handle)
            self.subscriptions.pop(sub.handle, None)
            if self.ids.get(sub.handle.request_id) is sub:
                self.ids.pop(sub.handle.request_id)
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(
                status=self.state,
                error=self.error,
                active_requests=self.active_count,
                open_streams=len(self.ids),
                pending_submissions=len(self.pending),
                phase=self.phase,
                capabilities=dict(self.capabilities),
                metrics=dict(self.metrics),
            )

    def wait_idle(self, timeout=30):
        end = time.monotonic() + timeout
        with self.condition:
            while self.active_count or self.pending or self.phase is not None:
                if self.state == "failed":
                    raise WorkerFailed(self.error)
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError("worker did not become idle")
                self.condition.wait(min(left, 0.1))

    def close(self, timeout=30):
        with self.condition:
            if self.thread is None:
                self.state = "closed"
                return
            if self.state not in ("failed", "closed"):
                self.state = "closing"
                for sub in self.subscriptions.values():
                    if not sub.done:
                        sub.cancel_requested = True
                        self.cancellations.add(sub.handle)
                self.condition.notify_all()
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise TimeoutError(
                "worker still owns in-flight device state; do not release target"
            )
        if self.error:
            raise WorkerFailed(self.error)

    def _cancel(self):
        for handle in tuple(self.cancellations):
            self.cancellations.discard(handle)
            if handle not in self.engine._requests:
                continue
            entry = self.engine.bridge.requests.get(handle.request_id)
            if (
                entry is not None
                and entry["handle"] == handle
                and not entry["cancelled"]
            ):
                self.engine.cancel(handle)

    def _admit(self, count):
        # Bound each pass so new arrivals cannot starve an active decoder.
        for _ in range(count):
            with self.condition:
                self._cancel()
                if self.state != "ready" or not self.pending:
                    return
                command = self.pending[0]
                future = command.future
                state = self.engine.admission_state
                if (
                    state[0] >= self.engine.bridge.max_requests
                    or command.request_id in self.engine.bridge.requests
                    or command.blocked_at == state
                ):
                    return

            # Only the owner touches the engine. Keep the FIFO head visible
            # while tokenizing so cancellation, deadlines and health checks
            # can progress without waiting for a long input.
            try:
                if command.kind != "tokens":
                    encode = (
                        self.engine.encode_prompt
                        if command.kind == "text"
                        else self.engine.encode_chat
                    )
                    command.payload = encode(command.payload)
                    command.kind = "tokens"
                    with self.condition:
                        if self.state != "ready":
                            return
                        if future.cancelled():
                            continue
                handle = self.engine.submit_tokens(
                    command.request_id,
                    command.payload,
                    max_tokens=command.max_tokens,
                    stream=command.stream,
                    **command.options,
                )
            except KVCapacityError:
                # Retry on retirement or after a new prompt page can be shared.
                with self.condition:
                    if future.cancelled():
                        continue
                    if command.blocked_at is None:
                        self.metrics["kv_admission_waits_total"] += 1
                    command.blocked_at = state
                    return
            except (ValueError, BridgeError) as exc:
                if self.engine.bridge.poisoned:
                    raise
                with self.condition:
                    if not future.cancelled():
                        self.pending.popleft()
                        del self.ids[command.request_id]
                        self.metrics["admission_rejected_total"] += 1
                        exc_type = (
                            ValueError if isinstance(exc, ValueError) else BridgeError
                        )
                        future.set_exception(exc_type(str(exc)))
                continue

            with self.condition:
                # A withdrawn head may already have been replaced by a new
                # generation with the same ID. Touch only the old handle.
                if future.cancelled() or self.state != "ready":
                    self.engine.cancel(handle)
                    continue
                self.pending.popleft()
                sub = Subscription(self, handle, self.event_capacity)
                self.subscriptions[handle] = sub
                self.ids[command.request_id] = sub
                self.metrics["requests_admitted_total"] += 1
                self.metrics["admission_seconds_count"] += 1
                self.metrics["admission_seconds_sum"] += (
                    time.perf_counter() - command.queued_at
                )
                self._metric_handles[handle] = False
                self.active_count = self.engine.active_requests
                future.set_result(sub)

    def _offer(self, sub, item):
        try:
            sub.events.put_nowait(item)
        except Full:
            # A failed stream is explicit; it cannot silently drop output and
            # then claim successful completion. Native retirement still fences.
            while True:
                try:
                    sub.events.get_nowait()
                except Empty:
                    break
            sub.events.put_nowait(StreamFailure("slow_consumer"))
            sub.cancel_requested = True
            self.cancellations.add(sub.handle)

    def _route(self, events):
        for event in events:
            if event.handle in self._metric_handles:
                self.metrics["output_tokens_total"] += len(event.token_ids)
                if event.token_ids and not self._metric_handles[event.handle]:
                    self._metric_handles[event.handle] = True
                    if event.ttft_seconds is not None:
                        self.metrics["ttft_seconds_sum"] += event.ttft_seconds
                        self.metrics["ttft_seconds_count"] += 1
                if event.finish_reason is not None:
                    key = (
                        "requests_cancelled_total"
                        if event.finish_reason == "cancelled"
                        else "requests_completed_total"
                    )
                    self.metrics[key] += 1
                    self.metrics["request_seconds_sum"] += event.elapsed_seconds
                    self.metrics["request_seconds_count"] += 1
                    del self._metric_handles[event.handle]
            sub = self.subscriptions.get(event.handle)
            if sub is None:
                if event.finish_reason is None:
                    self.cancellations.add(event.handle)
                continue
            self._offer(sub, event)
            if event.finish_reason is not None:
                sub.done = True

    def _run(self):
        plan = None
        try:
            with self.context_factory():
                self.engine = self.engine_factory()
                backend_metrics = getattr(self.engine.bridge.backend, "metrics", None)
                with self.condition:
                    if backend_metrics is not None:
                        self.metrics.update(backend_metrics())
                    self.capabilities = dict(self.engine.capabilities)
                    self.state = "ready"
                    self.ready.set_result(True)
                    self.condition.notify_all()
                try:
                    while True:
                        with self.condition:
                            admitting = len(self.pending) if plan is None else 0
                            if admitting:
                                self.phase = "admitting"
                        if admitting:
                            self._admit(admitting)
                        with self.condition:
                            self._cancel()
                            if admitting and backend_metrics is not None:
                                self.metrics.update(backend_metrics())
                            self.active_count = self.engine.active_requests
                            if plan is None and not self.active_count:
                                self.phase = None
                                self.condition.notify_all()
                                if self.state == "closing":
                                    break
                                if not self.pending:
                                    self.condition.wait()
                                continue
                        if plan is None:
                            plan = self.engine.bridge.prepare()
                            with self.condition:
                                self.phase = "prepared"
                                self._cancel()
                            dispatch = getattr(
                                self.engine.bridge, "execute_async", None
                            )
                            if dispatch is None:
                                self.engine.bridge.execute(plan)
                            else:
                                dispatch(plan)
                        poll = getattr(self.engine.bridge, "poll", None)
                        # Serial executors fence before execute() returns. The
                        # HTTP owner still admits/cancels between native plans;
                        # do not claim device batching or asynchronous kernels.
                        ready = True if poll is None else poll(plan)
                        with self.condition:
                            self._cancel()
                            if ready:
                                # Cancellation registration cannot race native
                                # publication across this serialized boundary.
                                self._route(self.engine.finish_plan(plan))
                                if backend_metrics is not None:
                                    self.metrics.update(backend_metrics())
                                plan = None
                                self.phase = None
                                self.capabilities = dict(self.engine.capabilities)
                            else:
                                self.phase = getattr(
                                    getattr(plan, "execution", None),
                                    "phase",
                                    "inflight",
                                )
                            self.active_count = self.engine.active_requests
                            self.condition.notify_all()
                        if not ready:
                            # Never hold command/publication ownership while a
                            # CUDA event waits. Other threads can register cancel
                            # or close; the next poll still gates publication.
                            wait = getattr(self.engine.bridge, "wait_for_device", None)
                            waited = wait is not None and wait(plan)
                            if not waited:
                                with self.condition:
                                    self.condition.wait(self.poll_seconds)
                except Exception:
                    self.engine.bridge.poisoned = True
                    raise
                finally:
                    self.engine.close()
                    if backend_metrics is not None:
                        with self.condition:
                            self.metrics.update(backend_metrics())
        except Exception as exc:
            with self.condition:
                self.metrics["worker_failures_total"] += 1
                self.metrics["requests_failed_total"] += len(self._metric_handles)
                self._metric_handles.clear()
                self.error = type(exc).__name__ + ": " + str(exc)
                self.state = "failed"
                if not self.ready.done():
                    self.ready.set_exception(WorkerFailed(self.error))
        finally:
            with self.condition:
                if self.state != "failed":
                    self.state = "closed"
                for command in self.pending:
                    self.ids.pop(command.request_id, None)
                    if command.future.set_running_or_notify_cancel():
                        command.future.set_exception(
                            WorkerFailed(self.error or "worker closed")
                        )
                self.pending.clear()
                for sub in self.subscriptions.values():
                    if not sub.done:
                        self._offer(sub, StreamFailure(self.error or "worker closed"))
                        sub.done = True
                self.active_count = 0
                self.phase = None
                self.condition.notify_all()
