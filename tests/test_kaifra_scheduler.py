"""Continuous batching and publication without DeepInfer."""

import unittest

from kaifra.runtime import KaifraEngine
from kaifra.scheduler import BridgeError, KaifraScheduler
from tests.fakes import ScriptedBatchedBackend, ScriptedSerialBackend


def make_scheduler(backend, *, budget=8):
    return KaifraScheduler(
        backend, vocab_size=128, eos_ids={98, 99}, max_requests=4, token_budget=budget
    )


class KaifraSchedulerTests(unittest.TestCase):
    def test_decode_progress_and_fair_prefill_under_a_shared_budget(self):
        for backend in (ScriptedBatchedBackend(), ScriptedSerialBackend()):
            with self.subTest(backend=type(backend).__name__):
                bridge = make_scheduler(backend)
                with KaifraEngine(bridge) as engine:
                    a = engine.submit_tokens("a", [1, 2], max_tokens=4)
                    self.assertEqual(engine.step()[0].token_ids, (10,))
                    b = engine.submit_tokens("b", range(20), max_tokens=3)
                    c = engine.submit_tokens("c", [3], max_tokens=2)
                    d = engine.submit_tokens("d", range(12), max_tokens=1)
                    with self.assertRaisesRegex(BridgeError, "slots full"):
                        engine.submit_tokens("full", [4], max_tokens=1)
                    plan = bridge.prepare()
                    sizes = {r.handle: len(r.token_ids) for r in plan.rows}
                    self.assertEqual(sizes, {a: 1, b: 3, c: 1, d: 3})
                    bridge.execute(plan)
                    out = engine.finish_plan(plan)
                    self.assertEqual(
                        {e.handle: e.token_ids for e in out}, {a: (10,), c: (12,)}
                    )
                    terminal = {}
                    while engine.active_requests:
                        plan = bridge.prepare()
                        self.assertTrue(plan.rows)
                        self.assertLessEqual(
                            sum(len(r.token_ids) for r in plan.rows), 8
                        )
                        bridge.execute(plan)
                        for event in engine.finish_plan(plan):
                            if event.finish_reason:
                                terminal[event.handle] = event
                    self.assertEqual(
                        [terminal[h].completion_tokens for h in (a, b, c, d)],
                        [4, 3, 2, 1],
                    )
                    self.assertEqual(
                        [terminal[h].processed_position for h in (a, b, c, d)],
                        [5, 22, 2, 12],
                    )
                    self.assertEqual(set(backend.released), {a, b, c, d})
                    self.assertEqual(bridge.slots, [None] * 4)
                    self.assertEqual(bridge.completed, {})

    def test_cancel_keeps_leased_slot_and_suppresses_fenced_prediction(self):
        for cancel_at in ("waiting", "prepared", "executed"):
            with self.subTest(cancel_at=cancel_at):
                backend = ScriptedBatchedBackend()
                bridge = make_scheduler(backend)
                with KaifraEngine(bridge) as engine:
                    old = engine.submit_tokens("same", [1, 2], max_tokens=2)
                    live = engine.submit_tokens("live", [3], max_tokens=2)
                    if cancel_at == "waiting":
                        engine.cancel(old)
                    plan = bridge.prepare()
                    if cancel_at == "prepared":
                        engine.cancel(old)
                    bridge.execute(plan)
                    if cancel_at == "executed":
                        engine.cancel(old)
                    if cancel_at != "waiting":
                        self.assertNotIn(old, backend.released)
                        with self.assertRaisesRegex(BridgeError, "duplicate"):
                            engine.submit_tokens("same", [5], max_tokens=1)
                    results = {e.handle: e for e in engine.finish_plan(plan)}
                    self.assertEqual(results[old].finish_reason, "cancelled")
                    self.assertEqual(results[old].token_ids, ())
                    self.assertEqual(results[live].token_ids, (11,))
                    self.assertEqual(backend.released.count(old), 1)
                    new = engine.submit_tokens("same", [4], max_tokens=1)
                    self.assertGreater(new.generation, old.generation)
                    with self.assertRaisesRegex(BridgeError, "stale"):
                        engine.cancel(old)
                    end = list(engine.drain())
                    self.assertEqual({e.handle for e in end}, {live, new})

    def test_secondary_eos_and_last_prompt_token_are_committed_once(self):
        def respond(items):
            for row, state in items:
                state.position += len(row.token_ids)
            return [99] * len(items)

        backend = ScriptedBatchedBackend(respond)
        with KaifraEngine(make_scheduler(backend, budget=4)) as engine:
            engine.submit_tokens("eos", range(9), max_tokens=5)
            self.assertEqual(engine.step(), [])
            self.assertEqual(engine.step(), [])
            (event,) = engine.step()
            self.assertEqual((event.finish_reason, event.token_ids), ("stop", (99,)))
            self.assertEqual(event.processed_position, 9)
            self.assertEqual(engine.step(), [])

    def test_failed_dispatch_quarantines_and_fences_before_release(self):
        backend = ScriptedBatchedBackend(lambda items: [])
        bridge = make_scheduler(backend)
        with KaifraEngine(bridge) as engine:
            handle = engine.submit_tokens("fail", [3], max_tokens=1)
            with self.assertRaisesRegex(BridgeError, "length"):
                engine.step()
            self.assertTrue(bridge.poisoned)
            self.assertEqual(backend.released, [])
        self.assertEqual(backend.synced, 1)
        self.assertEqual(backend.released, [handle])

    def test_foreign_and_replayed_plans_are_rejected(self):
        left, right = (make_scheduler(ScriptedBatchedBackend()) for _ in range(2))
        with KaifraEngine(left) as engine, KaifraEngine(right):
            handle = engine.submit_tokens("plan", [5], max_tokens=1)
            plan = left.prepare()
            with self.assertRaisesRegex(BridgeError, "foreign"):
                right.cancel(handle)
            with self.assertRaisesRegex(BridgeError, "foreign"):
                right.execute(plan)
            with self.assertRaisesRegex(BridgeError, "not completed"):
                left.complete(plan)
            left.execute(plan)
            with self.assertRaisesRegex(BridgeError, "already executed"):
                left.execute(plan)
            self.assertEqual(engine.finish_plan(plan)[0].finish_reason, "length")
            with self.assertRaisesRegex(BridgeError, "stale"):
                left.execute(plan)
