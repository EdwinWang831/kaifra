"""Request state, token publication and retirement tests."""

import importlib.util
import unittest
from types import SimpleNamespace

from kaifra.http import text_delta
from kaifra.runtime import KaifraEngine
from kaifra.scheduler import BridgeError, KaifraScheduler
from kaifra.text import ChatTokenizer
from tests.fakes import ScriptedBatchedBackend, ScriptedBridge


class RuntimeTests(unittest.TestCase):
    def engine(self, **kwargs):
        return KaifraEngine(ScriptedBridge(), **kwargs)

    def test_stream_prefix_pending_token_position_metrics_and_bounded_history(self):
        times = iter([1.0, 1.5, 2.0, 2.5])
        with self.engine(clock=lambda: next(times)) as e:
            h = e.submit_tokens("length", [1, 2], max_tokens=3)
            out = list(e.drain())
            self.assertEqual([x.token_ids for x in out], [(3,), (3,), (3,)])
            self.assertEqual([x.processed_position for x in out], [2, 3, 4])
            self.assertEqual([x.finish_reason for x in out], [None, None, "length"])
            self.assertEqual(out[-1].completion_tokens, 3)
            self.assertEqual(out[-1].ttft_seconds, 0.5)
            self.assertEqual(out[-1].decode_seconds, 1.0)
            self.assertEqual(e.bridge.released, [h])
            self.assertEqual((e.active_requests, e.bridge.completed), (0, {}))
            self.assertTrue(e.bridge.drained)

    def test_final_only_preserves_first_commit_and_decodes_exactly_once(self):
        decoded = []

        def decode(tokens, **kwargs):
            decoded.append(tokens)
            return "字" * len(tokens)

        times = iter([1.0, 1.5, 2.0, 2.5])
        with self.engine(
            tokenizer=SimpleNamespace(decode=decode), clock=lambda: next(times)
        ) as e:
            e.submit_tokens("final", [1, 2], max_tokens=3, stream=False)
            self.assertEqual(e.step(), [])
            self.assertEqual(e.step(), [])
            (final,) = e.step()
            self.assertEqual(final.token_ids, (3, 3, 3))
            self.assertEqual(final.text, "字字字")
            self.assertEqual(final.ttft_seconds, 0.5)
            self.assertEqual(final.decode_seconds, 1.0)
            self.assertEqual(decoded, [[3, 3, 3]])

    def test_final_only_cancellation_returns_only_the_committed_prefix(self):
        with self.engine() as e:
            handle = e.submit_tokens("cancel", [1], max_tokens=5, stream=False)
            self.assertEqual(e.step(), [])
            e.cancel(handle)
            (event,) = e.step()
            self.assertEqual(event.finish_reason, "cancelled")
            self.assertEqual(event.token_ids, (3,))
            self.assertEqual(event.completion_tokens, 1)

    def test_each_eos_finishes_once(self):
        for name in ("eos", "other_eos"):
            with self.engine() as e:
                e.submit_tokens(name, [1], max_tokens=5)
                out = list(e.drain())
                self.assertEqual(len(out), 1)
                self.assertEqual(out[0].finish_reason, "stop")
                self.assertEqual(e.step(), [])

    def test_target_only_rejects_skipped_tokens_midstream_and_at_retirement(self):
        for limit in (2, 3):
            with self.subTest(limit=limit), self.engine() as e:
                e.submit_tokens("jump", [1], max_tokens=limit)
                e.bridge.requests["jump"]["seq"].data.ids.append(5)
                with self.assertRaises(BridgeError):
                    e.step()
                self.assertTrue(e.bridge.poisoned)

    def test_retirement_checks_previously_streamed_prefix(self):
        with self.engine() as e:
            e.submit_tokens("rewrite", [1], max_tokens=3)
            self.assertEqual(e.step()[0].token_ids, (3,))
            self.assertEqual(e.step()[0].token_ids, (3,))
            e.bridge.requests["rewrite"]["seq"].data.ids[1] = 5
            with self.assertRaisesRegex(BridgeError, "native output prefix"):
                e.step()
            self.assertTrue(e.bridge.poisoned)

    def test_cancel_waiting_and_after_output_and_reuse(self):
        for emitted in (False, True):
            with self.engine() as e:
                old = e.submit_tokens("reuse", [1], max_tokens=5)
                if emitted:
                    self.assertEqual(e.step()[0].token_ids, (3,))
                e.cancel(old)
                end = e.step()
                self.assertEqual(len(end), 1)
                self.assertEqual(end[0].finish_reason, "cancelled")
                self.assertEqual(end[0].token_ids, ())
                new = e.submit_tokens("reuse", [1], max_tokens=1)
                self.assertGreater(new.generation, old.generation)
                with self.assertRaises(BridgeError):
                    e.cancel(old)
                self.assertEqual(list(e.drain())[0].handle, new)

    def test_backend_error_quarantines_and_fenced_close_releases(self):
        e = self.engine()
        h = e.submit_tokens("failure", [1], max_tokens=2)
        e.bridge.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected"):
            e.step()
        with self.assertRaises(BridgeError):
            e.step()
        with self.assertRaises(BridgeError):
            e.submit_tokens("next", [1], max_tokens=2)
        e.close()
        e.close()
        self.assertEqual(e.bridge.released, [h])
        self.assertEqual(e.active_requests, 0)

    def test_unsafe_fence_prevents_cleanup_and_reuse(self):
        e = self.engine()
        e.submit_tokens("failure", [1], max_tokens=2)
        e.bridge.poisoned = True

        def bad_fence():
            raise RuntimeError("device fault")

        e.bridge.backend.synchronize = bad_fence
        with self.assertRaisesRegex(RuntimeError, "device fault"):
            e.close()
        self.assertFalse(e.closed)
        self.assertEqual(e.bridge.released, [])

    def test_message_template_and_unicode_are_snapshots(self):
        seen = []

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                seen.append((messages, kwargs))
                return [1, 2]

            def decode(self, tokens, **kwargs):
                return "\ufffd" if len(tokens) == 1 else "中"

        with self.engine(tokenizer=Tokenizer()) as e:
            messages = [
                dict(role="system", content="简短"),
                dict(role="user", content="你好"),
            ]
            e.submit("zh", messages, max_tokens=2)
            self.assertEqual([x.text for x in e.drain()], ["\ufffd", "中"])
            self.assertEqual(seen[0][0], messages)
            self.assertFalse(seen[0][1]["return_dict"])
            with self.assertRaises(ValueError):
                e.submit("bad", messages, temperature=0.5)
            with self.assertRaises(ValueError):
                e.submit("bad", [dict(role="user", content=[])])

    def test_step_limit_and_close_of_active_requests(self):
        e = self.engine()
        h = e.submit_tokens("a", [1], max_tokens=5)
        with self.assertRaisesRegex(BridgeError, "step limit"):
            list(e.drain(max_steps=1))
        e.close()
        self.assertEqual(e.bridge.released, [h])
        with self.assertRaises(BridgeError):
            e.step()


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "requires tokenizers")
class StreamingTextTests(unittest.TestCase):
    def setUp(self):
        from tokenizers import Tokenizer, decoders, models

        vocab = {f"<0x{i:02X}>": i for i in range(256)}
        vocab.update({"!": 256, "<skip>": 257})
        self.backend = Tokenizer(models.BPE(vocab, [], byte_fallback=True))
        self.backend.decoder = decoders.ByteFallback()
        self.backend.add_special_tokens(["<skip>"])
        self.outputs = {}
        self.full_decodes = []

        def decode(ids, **kwargs):
            self.full_decodes.append(ids)
            return self.backend.decode(ids, **kwargs)

        def predict(items):
            values = []
            for row, state in items:
                values.append(self.outputs[row.handle.request_id][state.position])
                state.position += len(row.token_ids)
            return values

        tokenizer = ChatTokenizer(
            SimpleNamespace(
                backend_tokenizer=self.backend,
                clean_up_tokenization_spaces=False,
                decode=decode,
            )
        )
        scheduler = KaifraScheduler(
            ScriptedBatchedBackend(predict), vocab_size=259, eos_ids={258}
        )
        self.engine = self.enterContext(KaifraEngine(scheduler, tokenizer=tokenizer))

    def submit(self, name, ids):
        self.outputs[name] = ids
        return self.engine.submit_tokens(name, [0], max_tokens=len(ids))

    def test_byte_runs_survive_interleaving_truncation_and_skipped_tokens(self):
        valid = [*"你好".encode(), 256, 256]
        partial = [*"🧠".encode(), 257, 0xE4, 0xBD]
        for suffix in ([], [256, 256]):
            with self.subTest(suffix=suffix):
                a = self.submit("a", valid)
                b = self.submit("b", partial + suffix)
                published = {a: "", b: ""}
                for event in self.engine.drain():
                    _, published[event.handle] = text_delta(
                        published[event.handle],
                        event.text,
                        final=event.finish_reason is not None,
                    )
                    if event.handle == a and event.completion_tokens == 7:
                        self.assertEqual(event.text, "你好!")
                self.assertEqual(published[a], "你好!!")
                self.assertEqual(published[b], self.backend.decode(partial + suffix))
                self.assertCountEqual(self.full_decodes, [valid, partial + suffix])
                self.full_decodes.clear()

    def test_cancel_flushes_partial_bytes_without_leaking_into_reused_slot(self):
        handle = self.submit("a", list("你好".encode()))
        for _ in range(4):
            (event,) = self.engine.step()
            self.assertEqual(event.text, "")
        self.engine.cancel(handle)
        (last,) = self.engine.step()
        self.assertEqual(last.finish_reason, "cancelled")
        self.assertEqual(last.text, self.backend.decode(self.outputs["a"][:4]))
        self.submit("a", [256, 256])
        self.assertEqual([e.text for e in self.engine.drain()], ["!", "!!"])

    def test_cleanup_uses_full_snapshots(self):
        self.engine.tokenizer.tokenizer.clean_up_tokenization_spaces = True
        self.submit("a", [256, 256])
        self.assertEqual([e.text for e in self.engine.drain()], ["!", "!!"])
        self.assertEqual(self.full_decodes, [[256], [256, 256]])

    def test_stop_matches_complete_utf8_in_a_still_buffered_byte_run(self):
        for stream in (True, False):
            self.outputs["a"] = [*"你好".encode(), 256]
            self.engine.submit_tokens("a", [0], stop="好", max_tokens=7, stream=stream)
            events = list(self.engine.drain())
            self.assertEqual(events[-1].text, "你")
            self.assertEqual(events[-1].completion_tokens, 6)
            self.assertEqual(events[-1].finish_reason, "stop")
            self.assertEqual(len(events), 6 if stream else 1)
