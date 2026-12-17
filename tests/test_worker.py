"""Request admission, cancellation and device-fence lifetime tests."""

import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

from kaifra.native import NativeScheduler
from kaifra.runtime import KaifraEngine
from kaifra.worker import AsyncWorker, WorkerBusy, WorkerFailed
from tests.fakes import DeferredBridge


class WorkerTests(unittest.TestCase):
    def test_serial_fenced_executor_uses_same_owner_cancellation_boundary(self):
        class SerialBridge(DeferredBridge):
            execute_async = None
            poll = None

            def execute(self, plan):
                self.started.set()
                self.gate.wait(3)
                plan.executed = True

        bridge = SerialBridge()
        engine = KaifraEngine(bridge)
        worker = AsyncWorker(lambda: engine, max_streams=4).start()
        self.addCleanup(self.clean, worker, bridge)
        sub = worker.submit_tokens("serial", [1], max_tokens=3)
        self.assertTrue(bridge.started.wait(2))
        self.assertTrue(sub.cancel())
        self.assertEqual(bridge.released, [])
        bridge.gate.set()
        events = list(sub)
        worker.wait_idle()
        self.assertEqual(events[-1].finish_reason, "cancelled")
        self.assertEqual([t for e in events for t in e.token_ids], [])
        follow = worker.submit_tokens("serial", [1], max_tokens=2)
        self.assertEqual([t for e in follow for t in e.token_ids], [3, 3])
        self.assertGreater(follow.handle.generation, sub.handle.generation)

    def worker(self, gate=None, capacity=64):
        bridge = DeferredBridge(gate)
        engine = KaifraEngine(bridge)
        worker = AsyncWorker(lambda: engine, event_capacity=capacity).start()
        self.addCleanup(self.clean, worker, bridge)
        return worker, bridge

    def clean(self, worker, bridge):
        bridge.gate.set()
        try:
            worker.close(3)
        except WorkerFailed:
            pass

    def wait_for(self, predicate, timeout=3):
        end = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > end:
                self.fail("bounded worker condition timed out")
            time.sleep(0.001)

    def test_two_consumers_receive_only_their_native_output(self):
        worker, bridge = self.worker()
        first = worker.submit_tokens("first", [1], max_tokens=4)
        self.assertTrue(bridge.started.wait(2))
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(worker.submit_tokens, "second", [2], max_tokens=3)
            self.wait_for(lambda: worker.snapshot()["pending_submissions"] == 1)
            bridge.gate.set()
            second = future.result(3)
        one, two = list(first), list(second)
        self.assertEqual([t for e in one for t in e.token_ids], [3] * 4)
        self.assertEqual([t for e in two for t in e.token_ids], [3] * 3)
        self.assertTrue(all(e.handle == first.handle for e in one))
        self.assertTrue(all(e.handle == second.handle for e in two))
        worker.wait_idle()
        self.assertIn(2, bridge.batch_sizes)
        self.assertEqual(worker.snapshot()["open_streams"], 0)

    def test_inflight_cancel_holds_state_and_same_id_reuse_has_new_generation(self):
        worker, bridge = self.worker()
        old = worker.submit_tokens("reuse", [1], max_tokens=8)
        self.assertTrue(bridge.started.wait(2))
        self.assertTrue(old.cancel())
        self.assertEqual(bridge.released, [])
        old.close()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(worker.submit_tokens, "reuse", [1], max_tokens=2)
            self.wait_for(lambda: worker.snapshot()["pending_submissions"] == 1)
            self.assertFalse(future.done())
            bridge.gate.set()
            new = future.result(3)
        self.assertGreater(new.handle.generation, old.handle.generation)
        self.assertFalse(worker.cancel(old.handle))
        self.assertEqual([t for e in new for t in e.token_ids], [3, 3])
        worker.wait_idle()
        self.assertEqual(bridge.released.count(old.handle), 1)

    def test_final_only_does_not_fill_the_stream_queue(self):
        gate = Event()
        gate.set()
        worker, _ = self.worker(gate, capacity=2)
        sub = worker.submit_tokens("nonstream", [1], max_tokens=20, stream=False)
        worker.wait_idle()
        (result,) = list(sub)
        self.assertEqual(result.token_ids, (3,) * 20)
        self.assertEqual(result.finish_reason, "length")
        metrics = worker.snapshot()["metrics"]
        self.assertEqual(metrics["output_tokens_total"], 20)
        self.assertEqual(metrics["ttft_seconds_count"], 1)
        self.assertEqual(metrics["requests_completed_total"], 1)

    def test_pending_timeouts_and_cancellation_immediately_free_queue_space(self):
        worker, bridge = self.worker()
        first = worker.submit_tokens("first", [1], max_tokens=1)
        self.assertTrue(bridge.started.wait(2))
        with self.assertRaisesRegex(WorkerBusy, "timed out"):
            worker.submit_tokens("waiter", [2], max_tokens=1, timeout=0.01)
        self.assertEqual(worker.snapshot()["pending_submissions"], 0)
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(worker.submit_tokens, "waiter", [2], max_tokens=1)
            self.wait_for(lambda: worker.snapshot()["pending_submissions"] == 1)
            self.assertTrue(worker.cancel_id("waiter"))
            self.assertFalse(worker.cancel_id("waiter"))
            with self.assertRaisesRegex(WorkerBusy, "cancelled"):
                waiting.result(timeout=1)
            self.assertEqual(worker.snapshot()["open_streams"], 1)
        self.assertFalse(bridge.released)
        bridge.gate.set()
        self.assertEqual(list(first)[0].token_ids, (3,))
        self.assertEqual(
            list(worker.submit_tokens("waiter", [1], max_tokens=1))[0].token_ids, (3,)
        )
        metrics = worker.snapshot()["metrics"]
        self.assertEqual(metrics["admission_timeouts_total"], 1)
        self.assertEqual(metrics["admission_cancelled_total"], 1)
        self.assertEqual(metrics["requests_cancelled_total"], 0)

    def test_cancel_during_tokenization_does_not_admit_or_drop_reused_id(self):
        entered, resume = Event(), Event()

        def encode(_prompt):
            entered.set()
            if not resume.wait(3):
                raise TimeoutError("tokenization did not resume")
            return [2]

        tokenizer = SimpleNamespace(encode_prompt=encode, decode=lambda *a, **k: "x")
        bridge = DeferredBridge()
        worker = AsyncWorker(
            lambda: KaifraEngine(bridge, tokenizer=tokenizer), max_streams=1
        ).start()
        self.addCleanup(self.clean, worker, bridge)
        with ThreadPoolExecutor(2) as pool:
            pending = pool.submit(worker.submit_prompt, "reuse", "text", max_tokens=2)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(pool.submit(worker.cancel_id, "reuse").result(1))
                with self.assertRaisesRegex(WorkerBusy, "cancelled"):
                    pending.result(timeout=1)
                self.assertEqual(worker.snapshot()["open_streams"], 0)
                with self.assertRaisesRegex(TimeoutError, "did not become idle"):
                    worker.wait_idle(timeout=0.01)
                replacement = pool.submit(
                    worker.submit_tokens, "reuse", [1], max_tokens=1
                )
                self.wait_for(lambda: worker.snapshot()["pending_submissions"] == 1)
            finally:
                resume.set()
                bridge.gate.set()
            self.assertEqual(list(replacement.result(2))[0].token_ids, (3,))
        self.assertEqual(bridge.generation, 1)
        self.assertEqual(worker.snapshot()["metrics"]["requests_admitted_total"], 1)

    def test_late_abandonment_closes_only_the_admitted_subscription(self):
        worker, bridge = self.worker()
        first = worker.submit_tokens("active", [1], max_tokens=1)
        self.assertTrue(bridge.started.wait(2))
        checking, resume = Event(), Event()

        def disconnect():
            checking.set()
            self.assertTrue(resume.wait(3))
            return True

        with ThreadPoolExecutor(1) as pool:
            queued = pool.submit(
                worker.submit_tokens, "late", [1], max_tokens=2, cancel_if=disconnect
            )
            try:
                self.assertTrue(checking.wait(2))
                bridge.gate.set()
                worker.wait_idle(2)
                self.assertEqual(worker.snapshot()["open_streams"], 2)
            finally:
                resume.set()
            self.assertIsNone(queued.result(timeout=1))
        self.assertEqual(list(first)[0].token_ids, (3,))
        self.assertEqual(worker.snapshot()["open_streams"], 0)
        self.assertEqual(worker.snapshot()["metrics"]["admission_cancelled_total"], 0)

    def test_slow_consumer_is_failed_and_cancelled_without_blocking_worker(self):
        gate = Event()
        gate.set()
        worker, bridge = self.worker(gate, capacity=2)
        sub = worker.submit_tokens("slow", [1], max_tokens=20)
        worker.wait_idle()
        with self.assertRaisesRegex(WorkerFailed, "slow_consumer"):
            sub.receive(2)
        self.assertEqual(len(bridge.released), 1)
        self.assertEqual(worker.snapshot()["status"], "ready")
        follow = worker.submit_tokens("next", [1], max_tokens=1)
        self.assertEqual(list(follow)[0].token_ids, (3,))

    def test_bounded_close_refuses_to_free_an_unfinished_device_generation(self):
        worker, bridge = self.worker()
        sub = worker.submit_tokens("closing", [1], max_tokens=9)
        self.assertTrue(bridge.started.wait(2))
        with self.assertRaises(TimeoutError):
            worker.close(0.02)
        self.assertEqual(bridge.released, [])
        self.assertTrue(worker.thread.is_alive())
        bridge.gate.set()
        worker.close(3)
        self.assertEqual(list(sub)[-1].finish_reason, "cancelled")
        self.assertEqual(len(bridge.released), 1)

    def test_full_streams_invalid_input_and_worker_failure_are_distinct(self):
        worker, bridge = self.worker()
        first = worker.submit_tokens("first", [1], max_tokens=2)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(worker.submit_tokens, "second", [1], max_tokens=2)
            self.wait_for(lambda: worker.snapshot()["pending_submissions"] == 1)
            with self.assertRaises(WorkerBusy):
                worker.submit_tokens("third", [1], max_tokens=2)
            bridge.gate.set()
            second = future.result(3)
        list(first)
        list(second)
        worker.wait_idle()
        with self.assertRaises(ValueError):
            worker.submit_tokens("invalid", [], max_tokens=1)
        self.assertEqual(worker.snapshot()["status"], "ready")
        bridge.fail = True
        bad = worker.submit_tokens("failure", [1], max_tokens=4)
        with self.assertRaisesRegex(WorkerFailed, "injected"):
            bad.receive(3)
        self.wait_for(lambda: worker.snapshot()["status"] == "failed")
        with self.assertRaises(WorkerFailed):
            worker.submit_tokens("next", [1], max_tokens=1)
        self.assertTrue(worker.engine.closed)

    def test_native_group_cannot_close_beneath_a_live_owner(self):
        native = NativeScheduler("/unused", "/unused")
        native._worker_thread = SimpleNamespace(is_alive=lambda: True)
        with self.assertRaisesRegex(RuntimeError, "live worker"):
            native.close()
        native._worker_thread = SimpleNamespace(is_alive=lambda: False)
        native.close()

    def test_device_wait_releases_command_lock_and_retains_shutdown_fence(self):
        class WaitingBridge(DeferredBridge):
            def __init__(self):
                super().__init__()
                self.waiting = Event()

            def wait_for_device(self, plan):
                if plan is not self.pending:
                    raise RuntimeError("foreign wait")
                self.waiting.set()
                self.gate.wait()
                return True

        bridge = WaitingBridge()
        worker = AsyncWorker(lambda: KaifraEngine(bridge)).start()
        self.addCleanup(self.clean, worker, bridge)
        sub = worker.submit_tokens("device-wait", [1], max_tokens=9)
        self.assertTrue(bridge.waiting.wait(2))
        # Registration must finish while the owner is blocked in the device
        # wait, without exposing output or freeing its native generation.
        with ThreadPoolExecutor(1) as pool:
            self.assertTrue(pool.submit(sub.cancel).result(1))
        self.assertEqual(bridge.released, [])
        with self.assertRaises(TimeoutError):
            worker.close(0.02)
        self.assertTrue(worker.thread.is_alive())
        self.assertEqual(bridge.released, [])
        bridge.gate.set()
        worker.close(3)
        events = list(sub)
        self.assertFalse(any(e.token_ids for e in events))
        self.assertEqual(events[-1].finish_reason, "cancelled")
        self.assertEqual(len(bridge.released), 1)

    def test_device_wait_failure_quarantines_and_fences_before_releasing(self):
        class BrokenWaitBridge(DeferredBridge):
            def wait_for_device(self, plan):
                raise RuntimeError("injected event wait failure")

        bridge = BrokenWaitBridge()
        fences = []
        bridge.backend.synchronize = lambda: fences.append("fenced")
        worker = AsyncWorker(lambda: KaifraEngine(bridge)).start()
        self.addCleanup(self.clean, worker, bridge)
        sub = worker.submit_tokens("wait-failure", [1], max_tokens=4)
        with self.assertRaisesRegex(WorkerFailed, "event wait failure"):
            sub.receive(2)
        self.wait_for(lambda: not worker.thread.is_alive())
        self.assertEqual(worker.snapshot()["status"], "failed")
        self.assertEqual(fences, ["fenced"])
        self.assertEqual(bridge.released, [sub.handle])
        self.assertTrue(worker.engine.closed)


if __name__ == "__main__":
    unittest.main()
