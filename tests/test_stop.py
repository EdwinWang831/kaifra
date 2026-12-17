"""Text-level termination at a committed step, including across token boundaries."""

import unittest
from types import SimpleNamespace

from kaifra.http import text_delta
from kaifra.runtime import KaifraEngine
from kaifra.scheduler import KaifraScheduler
from tests.fakes import ScriptedBatchedBackend


class StopStringTests(unittest.TestCase):
    def setUp(self):
        self.pieces = ["Hello", " 中", "文", "ENDmore", "!", "?", "+", "-"]

        def predict(items):
            outputs = []
            for row, state in items:
                outputs.append(state.position)
                state.position += len(row.token_ids)
            return outputs

        self.backend = ScriptedBatchedBackend(predict)
        scheduler = KaifraScheduler(self.backend, vocab_size=128, eos_ids={127})
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "".join(self.pieces[t] for t in ids)
        )
        self.engine = self.enterContext(KaifraEngine(scheduler, tokenizer=tokenizer))

    def test_no_partial_stop_is_emitted_and_no_extra_forward_runs(self):
        e = self.engine
        h = e.submit_tokens("test", [1], stop=["bad", "中文END"], max_tokens=8)
        outputs = list(e.drain(max_steps=4))
        self.assertEqual(
            [x.text for x in outputs], ["Hello", "Hello ", "Hello ", "Hello "]
        )
        self.assertEqual(outputs[-1].finish_reason, "stop")
        self.assertEqual(outputs[-1].completion_tokens, 4)
        self.assertEqual(len(self.backend.batch_calls), 4)
        self.assertEqual(self.backend.released, [h])
        self.assertEqual(e.active_requests, 0)
        self.assertFalse(e.bridge.completed)
        later = e.submit_tokens("test", [1], max_tokens=2)
        self.assertNotEqual(later, h)
        self.assertEqual(list(e.drain())[-1].text, "Hello 中")

    def test_earliest_match_within_one_token_and_stop_at_length_boundary(self):
        for limit in (4, 8):
            with self.subTest(limit=limit):
                self.engine.submit_tokens(
                    "test", [1], stop=["more", "文END"], max_tokens=limit, stream=False
                )
                (event,) = self.engine.drain()
                self.assertEqual(
                    (event.text, event.finish_reason), ("Hello 中", "stop")
                )
                self.assertEqual(event.token_ids, (0, 1, 2, 3))
                self.assertEqual(event.completion_tokens, 4)

    def test_independent_streams_and_flush_on_length_and_cancellation(self):
        e = self.engine
        a = e.submit_tokens("a", [1], stop="中文", max_tokens=5)
        b = e.submit_tokens("b", [1], stop="中文X", max_tokens=4)
        published = {a: "", b: ""}
        terms = {}
        for ev in e.drain():
            _, published[ev.handle] = text_delta(
                published[ev.handle], ev.text, final=ev.finish_reason is not None
            )
            if ev.finish_reason:
                terms[ev.handle] = ev.finish_reason
        self.assertEqual(published, {a: "Hello ", b: "Hello 中文ENDmore"})
        self.assertEqual(terms, {a: "stop", b: "length"})
        c = e.submit_tokens("c", [1], stop="中文", max_tokens=5)
        e.step()
        self.assertEqual(e.step()[0].text, "Hello ")
        e.cancel(c)
        (event,) = e.drain()
        self.assertEqual((event.text, event.finish_reason), ("Hello 中", "cancelled"))
        e.submit_tokens("length", [1], stop="中文", max_tokens=2)
        self.assertEqual(list(e.drain())[-1].text, "Hello 中")

    def test_overlapping_prefixes_and_validation_before_admission(self):
        e = self.engine
        for bad in ("", [], [""], ["one", 2], 3, ["a"] * 5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "stop"):
                e.submit_tokens("invalid", [1], stop=bad, max_tokens=1)
        self.assertEqual(e.active_requests, 0)
        self.pieces = ["aa", "a", "ab", "b", "!"]
        e.submit_tokens("test", [1], stop=["aabb", "aaabx"], max_tokens=5)
        self.assertEqual([x.text for x in e.drain()], ["", "", "a", "aa"])
