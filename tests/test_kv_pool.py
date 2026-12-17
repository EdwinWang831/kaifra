"""Physical KV slots can move independently of the scheduler's public handles."""

import tempfile
import unittest

from kaifra.runtime import KaifraEngine
from kaifra.scheduler import KaifraScheduler, WorkRow
from tests.model_fixtures import HAS_ML_STACK, devices_to_test, make_handle


@unittest.skipUnless(HAS_ML_STACK, "requires torch, safetensors, and transformers")
class KVPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cls.directory = cls.enterClassContext(tempfile.TemporaryDirectory())
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            tie_word_embeddings=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(51)
            cls.reference = Qwen2ForCausalLM(cfg).float().eval()
            cls.reference.save_pretrained(cls.directory)

    def test_sparse_growth_preserves_logits_penalties_and_reused_slots(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        from kaifra.models import load_native_qwen_backend

        for device in devices_to_test():
            with self.subTest(device=device), torch.inference_mode():
                model = self.reference.to(device)
                backend = load_native_qwen_backend(
                    self.directory,
                    device,
                    512,
                    penalty=2.5,
                    cuda_graph=device == "cuda",
                )
                handles = [make_handle(i, str(i)) for i in range(5)]
                states = {h: backend.create(h) for h in handles}
                histories = {h: [] for h in handles}

                def step(rows):
                    items = []
                    for h, ids, prompt in rows:
                        items.append(
                            (
                                WorkRow(h, len(histories[h]), ids, prompt, prompt),
                                states[h],
                            )
                        )
                        histories[h].extend(ids)
                    captured = []
                    head = backend.model.get_output_embeddings()
                    with head.register_forward_hook(
                        lambda m, args, result: captured.append(result.clone())
                    ):
                        tokens = backend.execute_batch(items)
                    for i, (h, _, _) in enumerate(rows):
                        ids = torch.tensor([histories[h]], device=device)
                        scores = model(ids, use_cache=False).logits[:, -1]
                        torch.testing.assert_close(
                            captured[0][i], scores[0], rtol=1e-4, atol=1e-4
                        )
                        scores = RepetitionPenaltyLogitsProcessor(2.5)(ids, scores)
                        self.assertEqual(tokens[i], scores.argmax().item())
                    return tokens

                for _ in range(2):
                    step([(h, (h.slot + 1, 21 + h.slot) * 64, True) for h in handles])
                a, b = handles[1], handles[4]
                for h in (handles[0], handles[2], handles[3]):
                    backend.release(h, states[h])
                before = backend.metrics()["kv_pool_bytes"]
                tb, ta = step([(b, (56,), False), (a, (57,), False)])
                self.assertEqual((states[a].slot, states[b].slot), (0, 1))
                self.assertEqual(backend.metrics()["kv_pool_compactions_total"], 1)
                self.assertLess(backend.metrics()["kv_pool_bytes"], before)
                self.assertEqual(backend.attention.num_slots, 2)
                step([(a, (ta,), False), (b, (tb,), False)])
                fresh = make_handle(0, "fresh", generation=2)
                states[fresh] = backend.create(fresh)
                histories[fresh] = []
                self.assertEqual(states[fresh].slot, 2)
                step([(fresh, (11, 19), True), (b, (58,), False), (a, (59,), False)])
                for h in (a, b, fresh):
                    backend.release(h, states[h])
                backend.close()
                self.assertEqual(backend.metrics()["kv_pool_bytes"], 0)

    def test_missing_live_rows_and_retained_prefixes_are_not_discarded(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        for prefix_cache in (False, True):
            with self.subTest(prefix_cache=prefix_cache), torch.inference_mode():
                backend = load_native_qwen_backend(
                    self.directory, "cpu", 512, prefix_cache=prefix_cache
                )
                a, b, c = [make_handle(i, str(i)) for i in range(3)]
                sa, sb, sc = (backend.create(h) for h in (a, b, c))
                prompt = (12, 17, 92)
                pred = backend.advance(WorkRow(c, 0, prompt, True, True), sc)
                if prefix_cache:
                    backend.remember_prefix(sc, prompt, [pred])
                    backend.release(c, sc)
                backend.release(b, sb)
                backend.advance(WorkRow(a, 0, (4,) * 300, True, True), sa)
                self.assertEqual(backend.metrics()["kv_pool_compactions_total"], 0)
                if prefix_cache:
                    sc = backend.create(c, prompt_ids=(*prompt, pred), max_tokens=1)
                    self.assertEqual(sc.position, len(prompt))
                actual = backend.advance(
                    WorkRow(c, 3, (pred,), prefix_cache, prefix_cache), sc
                )
                expected = self.reference.cpu()(torch.tensor([[*prompt, pred]])).logits[
                    0, -1
                ]
                self.assertEqual(actual, expected.argmax().item())
                backend.release(c, sc)
                backend.release(a, sa)
                backend.close()

    def test_grouped_late_arrivals_preserve_tokens_and_release_independently(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        from kaifra.models import load_native_qwen_backend

        for device in devices_to_test():
            model = self.reference.to(device)
            backend = load_native_qwen_backend(
                self.directory, device, 512, penalty=1.25, kv_layout="grouped"
            )
            scheduler = KaifraScheduler(
                backend,
                vocab_size=128,
                eos_ids={127},
                capacity=512,
                max_requests=4,
                token_budget=128,
            )
            with (
                self.subTest(device=device),
                torch.inference_mode(),
                KaifraEngine(scheduler) as e,
            ):
                contexts = {}

                def submit(name, prompt, limit):
                    h = e.submit_tokens(name, prompt, max_tokens=limit)
                    contexts[h] = list(prompt)
                    return h

                def check(events):
                    for ev in events:
                        if ev.finish_reason == "cancelled":
                            self.assertFalse(ev.token_ids)
                            continue
                        history = contexts[ev.handle]
                        ids = torch.tensor([history], device=device)
                        logits = model(ids, use_cache=False).logits[:, -1]
                        scores = RepetitionPenaltyLogitsProcessor(1.25)(ids, logits)
                        self.assertEqual(ev.token_ids, (scores.argmax().item(),))
                        history.extend(ev.token_ids)

                long = submit("long", [12, 28, 41] * 100, 10)
                while len(contexts[long]) == 300:
                    check(e.step())
                single = backend.metrics()["kv_pool_bytes"]
                self.assertEqual(backend.metrics()["kv_pool_groups"], 1)
                short = submit("short", [15, 11, 6], 3)
                submit("shorter", [52, 37], 2)
                check(e.step())
                self.assertEqual(backend.metrics()["kv_pool_groups"], 2)
                self.assertEqual(backend.metrics()["kv_pool_bytes"], single * 2)
                e.cancel(short)
                check(e.step())
                self.assertEqual(backend.metrics()["kv_pool_groups"], 1)
                self.assertEqual(backend.metrics()["kv_pool_bytes"], single)
                submit("short", [13, 56, 42, 9], 3)
                submit("later", [7, 29, 55, 3] * 66, 2)
                check(e.drain())
                self.assertEqual(backend.metrics()["kv_pool_bytes"], 0)
                self.assertEqual(backend.metrics()["kv_pool_groups"], 0)
                self.assertIsNone(backend._seen_pool)
