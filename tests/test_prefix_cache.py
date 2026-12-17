"""Reusing an idle KV slot must match a fresh forward, including penalty history."""

import tempfile
import unittest
from pathlib import Path

from kaifra.runtime import KaifraEngine
from kaifra.scheduler import KaifraScheduler
from tests.model_fixtures import HAS_ML_STACK, build_qwen_checkpoint, devices_to_test


@unittest.skipUnless(
    HAS_ML_STACK,
    "requires torch, safetensors, and transformers",
)
class PrefixReuseTests(unittest.TestCase):
    def test_matching_never_crosses_a_token_or_committed_kv_boundary(self):
        import torch
        from kaifra.models.prefix import CachedPrefix, SlotPrefixes, prefix_key

        cache = SlotPrefixes(0)
        ids = (41, 2, 3, 4, 5, 6, 7, 8, 9)
        key = prefix_key(ids)
        hidden = torch.ones(1)
        # A suffix with the same low bytes must not match the full token.
        other = prefix_key((*ids[:5], ids[5] + (1 << 32), *ids[6:]))
        cache.entries[2] = CachedPrefix(other, len(ids), None, len(ids), hidden)
        self.assertEqual(cache.match(key), (2, 5, None))
        self.assertEqual(cache.match(key, alignment=4), (2, 4, None))

        # The full key is present from admission. An in-progress forward can
        # supply neither uncommitted positions nor a hidden-state replay.
        live = CachedPrefix(key, 7, None, len(ids), None)
        self.assertEqual(cache.match(key, live=[(3, live)]), (3, 7, None))
        cache.entries[4] = CachedPrefix(key, len(ids), None, len(ids), hidden)
        slot, length, state = cache.match(key, alignment=3)
        self.assertEqual((slot, length), (4, len(ids) - 1))
        self.assertIs(state, hidden)

    def engine(self, backend):
        scheduler = KaifraScheduler(
            backend,
            vocab_size=128,
            eos_ids={127},
            capacity=64,
            max_requests=3,
            token_budget=8,
        )
        return KaifraEngine(scheduler)

    def check_request(
        self, engine, reference, prompt, reused, *, limit=3, penalty=None
    ):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        handle = engine.submit_tokens("test", prompt, max_tokens=limit)
        entry = engine.bridge.requests[handle.request_id]
        self.assertEqual(entry["position"], reused)
        history = list(prompt)
        actual = []
        logits = []

        def capture(_module, _args, output):
            logits.append(output.detach().clone())

        head = engine.bridge.backend.model.get_output_embeddings()
        with torch.inference_mode(), head.register_forward_hook(capture):
            for event in engine.drain():
                self.assertEqual(event.prompt_tokens, len(prompt))
                prefix = torch.tensor([history], device=reference.device)
                scores = reference(prefix, use_cache=False).logits[:, -1].float()
                torch.testing.assert_close(logits.pop(), scores, rtol=1e-4, atol=1e-4)
                if penalty is not None:
                    scores = RepetitionPenaltyLogitsProcessor(penalty)(prefix, scores)
                self.assertEqual(event.token_ids, (scores.argmax().item(),))
                history.extend(event.token_ids)
                actual.extend(event.token_ids)
        self.assertTrue(actual)
        return actual

    def test_partial_hits_reset_penalty_history_and_exclude_cancelled_slots(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            source = build_qwen_checkpoint(
                Path(tmp), model_type="qwen2", tie_word_embeddings=True, seed=87
            )
            for device in devices_to_test():
                reference = source.to(device)
                backend = load_native_qwen_backend(
                    tmp,
                    device,
                    64,
                    penalty=3.5,
                    prefix_cache=True,
                    cuda_graph=device == "cuda",
                )
                with self.subTest(device=device), self.engine(backend) as e:
                    prefix = [5, 11, 17, 22, 5, 15, 24, 11, 13]
                    a = prefix + [61, 62, 63]
                    b = prefix + [78, 79]
                    self.check_request(e, reference, a, 0, penalty=3.5)
                    pointer = backend.attention.k_cache[0].data_ptr()
                    self.check_request(e, reference, b, len(prefix), penalty=3.5)
                    self.check_request(e, reference, b, len(b) - 1, penalty=3.5)
                    self.assertEqual(backend.attention.k_cache[0].data_ptr(), pointer)
                    self.assertEqual(backend.metrics()["prefix_cache_hits_total"], 2)
                    self.assertEqual(
                        backend.metrics()["prefix_cache_tokens_total"],
                        len(prefix) + len(b) - 1,
                    )
                    cancelled = e.submit_tokens("cancel", b, max_tokens=5)
                    plan = e.bridge.prepare()
                    e.bridge.execute(plan)
                    e.cancel(cancelled)
                    self.assertEqual(e.finish_plan(plan)[0].token_ids, ())
                    self.assertEqual(backend.metrics()["prefix_cache_entries"], 0)
                    self.check_request(e, reference, b, 0, penalty=3.5)
                self.assertTrue(all(k is None for k in backend.attention.k_cache))
                self.assertEqual(backend.metrics()["prefix_cache_entries"], 0)

    def test_exact_replay_reruns_sampling_and_interleaves_with_cold_requests(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            build_qwen_checkpoint(
                Path(tmp), model_type="qwen2", tie_word_embeddings=True, seed=73
            )
            cached = load_native_qwen_backend(
                tmp, "cpu", 64, prefix_cache=True, penalty=1.5
            )
            cold = load_native_qwen_backend(tmp, "cpu", 64, penalty=1.5)
            a, b = [5, 8, 13], [3, 2, 4]
            with self.engine(cached) as e, self.engine(cold) as baseline:
                e.submit_tokens("a", a, max_tokens=1, temperature=1.5, seed=1)
                e.submit_tokens("b", b, max_tokens=1, temperature=1.5, seed=1)
                # Leave an empty slot behind two successful prefixes. A cold
                # arrival should take that slot without evicting an earlier hit.
                other = e.submit_tokens("other", [71], max_tokens=5)
                e.step()
                e.cancel(other)
                list(e.drain())
                expected = {}
                prompts = [b, [9, 12], a]
                for i, ids in enumerate(prompts):
                    settings = dict(
                        temperature=1.5, seed=40 + i, max_tokens=4, stream=False
                    )
                    e.submit_tokens(str(i), ids, **settings)
                    baseline.submit_tokens(str(i), ids, **settings)
                    (ref,) = baseline.drain()
                    expected[str(i)] = ref.token_ids

                inputs = []

                def record(_mod, args):
                    inputs.append(args[0].tolist())

                with cached.model.base_model.embed_tokens.register_forward_pre_hook(
                    record
                ):
                    self.assertEqual(e.step(), [])
                self.assertEqual(inputs, [[9, 12]])
                self.assertEqual(cached.metrics()["prefix_cache_hidden_hits_total"], 2)
                self.assertEqual(
                    {ev.handle.request_id: ev.token_ids for ev in e.drain()}, expected
                )
                # A different last token still needs to be run.
                e.submit_tokens("edit", a[:-1] + [14], max_tokens=1)
                with cached.model.base_model.embed_tokens.register_forward_pre_hook(
                    record
                ):
                    list(e.drain())
                self.assertEqual(inputs[-1], [14])
                self.assertEqual(cached.metrics()["prefix_cache_hidden_hits_total"], 2)

    def test_longest_match_excludes_active_slots_and_survives_growth(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            reference = build_qwen_checkpoint(
                Path(tmp),
                model_type="qwen3",
                tie_word_embeddings=False,
                seed=65,
                head_dim=16,
            )
            backend = load_native_qwen_backend(tmp, "cpu", 64, prefix_cache=True)
            with self.engine(backend) as e:
                a = [2, 3, 4, 5, 6]
                b = [2, 3, 4, 8, 9]
                e.submit_tokens("a", a, max_tokens=1)
                e.submit_tokens("b", b, max_tokens=1)
                list(e.drain())
                self.assertEqual(backend.metrics()["prefix_cache_entries"], 2)
                for name, prompt in (
                    ("b", b + [12]),
                    ("a", a + [11]),
                    ("new", b + [19]),
                ):
                    e.submit_tokens(name, prompt, max_tokens=1)
                entries = e.bridge.requests
                self.assertEqual([x["position"] for x in entries.values()], [5, 5, 0])
                self.assertEqual([x["state"].slot for x in entries.values()], [1, 0, 2])
                self.assertEqual(backend.metrics()["prefix_cache_entries"], 0)
                with torch.inference_mode():
                    expected = {}
                    for name, entry in entries.items():
                        scores = reference(
                            torch.tensor([entry["prompt_ids"]]), use_cache=False
                        ).logits[0, -1]
                        expected[name] = (scores.argmax().item(),)
                self.assertEqual(
                    {event.handle.request_id: event.token_ids for event in e.drain()},
                    expected,
                )

    def test_sliding_window_reuses_only_available_keys(self):
        import torch
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        from kaifra.models import load_native_gemma_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            config = Gemma3TextConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                sliding_window=5,
                max_position_embeddings=64,
                layer_types=["sliding_attention", "full_attention"],
                attn_implementation="eager",
            )
            reference = Gemma3ForCausalLM(config).eval()
            reference.save_pretrained(tmp)
            for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
                backend = load_native_gemma_backend(
                    tmp, device, 64, prefix_cache=True, cuda_graph=device == "cuda"
                )
                with self.subTest(device=device), self.engine(backend) as e:
                    reference.to(device)
                    # Even a one-token prompt can require a ring restore when
                    # the preceding generation has wrapped multiple times.
                    self.check_request(e, reference, [92], 0, limit=13)
                    self.check_request(e, reference, [92], 0, limit=4)
                    self.assertEqual(
                        backend.metrics()["prefix_cache_hidden_hits_total"], 1
                    )
                    first = [2, 5, 6, 11, 16, 21, 26, 31, 36, 41, 46]
                    self.check_request(e, reference, first, 0, limit=1)
                    out = self.check_request(e, reference, first, len(first) - 1)
                    followup = first + out + [51, 52, 53, 54, 55]
                    self.check_request(
                        e, reference, followup, len(first) + len(out) - 1
                    )
                    # The old common prefix lies outside the surviving local tail.
                    self.check_request(e, reference, first, 0)
                    # The backup at position 8 can reconstruct both a repeated
                    # prompt and a shorter shared prefix, including wraparound.
                    self.check_request(e, reference, first, 10)
                    changed = first[:9] + [81, 82]
                    self.check_request(e, reference, changed, 9)
                    self.assertGreaterEqual(
                        backend.metrics()["prefix_cache_window_restores_total"], 2
                    )
                    other = [7, 13, 17, 19, 20, 29, 35, 43, 45, 49, 51]
                    result = self.check_request(e, reference, other, 0, limit=8)
                    self.assertGreater(len(result), 3)
                    # More than one wrap lost the middle of the history, so
                    # replay from the saved boundary, not the common length.
                    self.check_request(e, reference, other, 8)
                    cancelled = e.submit_tokens("cancel", other, max_tokens=4)
                    e.step()
                    e.cancel(cancelled)
                    self.assertEqual(list(e.drain())[-1].finish_reason, "cancelled")
                    self.assertEqual(backend.metrics()["prefix_cache_entries"], 0)
                    self.check_request(e, reference, other, 0)
                self.assertEqual(backend.metrics()["prefix_cache_entries"], 0)
                self.assertTrue(all(x is None for x in backend.attention.k_cache))
