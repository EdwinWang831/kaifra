"""Identical prompt chunks may share compute without sharing generation state."""

import tempfile
import unittest
from pathlib import Path

from kaifra.runtime import KaifraEngine
from kaifra.scheduler import KaifraScheduler
from tests.model_fixtures import HAS_ML_STACK, build_qwen_checkpoint, devices_to_test


@unittest.skipUnless(HAS_ML_STACK, "requires torch, safetensors, and transformers")
class SharedPrefillTests(unittest.TestCase):
    def engine(self, backend, budget):
        return KaifraEngine(
            KaifraScheduler(
                backend,
                vocab_size=128,
                eos_ids={127},
                capacity=128,
                max_requests=4,
                token_budget=budget,
            )
        )

    def test_final_chunk_shares_prefill_but_preserves_logits_penalty_and_sampling(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        a = [2, 4, 6, 8, 11, 13, 21, 35, 63]
        b = [9, 5, 5, 5, 12, 13, 21, 35, 63]
        requests = [
            (a, dict(max_tokens=4, temperature=1.0, seed=2)),
            (b, dict(max_tokens=2, temperature=0.7, top_k=8, seed=13)),
            (a, dict(max_tokens=3)),
            (a, dict(max_tokens=5, temperature=1.0, seed=43)),
        ]
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            build_qwen_checkpoint(
                Path(tmp), model_type="qwen2", tie_word_embeddings=True, seed=113
            )
            for device in devices_to_test():
                for layout in ("static", "grouped", "paged"):
                    for budget in (12, 36):
                        with self.subTest(device=device, layout=layout, budget=budget):
                            results = []
                            for share in (False, True):
                                backend = load_native_qwen_backend(
                                    tmp,
                                    device,
                                    128,
                                    share_prefill=share,
                                    kv_layout=layout,
                                    penalty=2.75,
                                )
                                widths, logits = [], []
                                emb = backend.model.base_model.embed_tokens
                                head = backend.model.get_output_embeddings()
                                with (
                                    self.engine(backend, budget) as engine,
                                    emb.register_forward_pre_hook(
                                        lambda m, args: widths.append(args[0].numel())
                                    ),
                                    head.register_forward_hook(
                                        lambda m, args, out: logits.append(out.clone())
                                    ),
                                ):
                                    for i, (ids, options) in enumerate(requests):
                                        engine.submit_tokens(
                                            str(i), ids, stream=False, **options
                                        )
                                    events = {
                                        ev.handle.request_id: (
                                            ev.token_ids,
                                            ev.finish_reason,
                                        )
                                        for ev in engine.drain()
                                    }
                                saved = 2 * len(a) if share else 0
                                self.assertEqual(backend.shared_prompt_tokens, saved)
                                self.assertEqual(
                                    sum(widths[: 36 // budget]), 36 - saved
                                )
                                self.assertNotEqual(
                                    events["0"][0][0], events["3"][0][0]
                                )
                                results.append((events, torch.cat(logits)))
                            self.assertEqual(results[0][0], results[1][0])
                            torch.testing.assert_close(
                                results[0][1], results[1][1], rtol=1e-4, atol=1e-4
                            )

    def test_duplicate_single_token_prompts_join_a_reordered_decoder(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            reference = build_qwen_checkpoint(
                Path(tmp), model_type="qwen2", tie_word_embeddings=True, seed=51
            )
            for device in devices_to_test():
                reference.to(device)
                for layout in ("static", "grouped", "paged"):
                    backend = load_native_qwen_backend(
                        tmp,
                        device,
                        128,
                        share_prefill=True,
                        kv_layout=layout,
                        penalty=2.75,
                    )
                    with (
                        self.subTest(device=device, layout=layout),
                        self.engine(backend, 24) as engine,
                        torch.inference_mode(),
                    ):
                        engine.submit_tokens("early", [10], max_tokens=1)
                        engine.submit_tokens("short", [8], max_tokens=1)
                        ids = [41, 3, 10, 28, 1, 2]
                        old = engine.submit_tokens("live", ids, max_tokens=4)
                        first = next(ev for ev in engine.step() if ev.handle == old)
                        ids.extend(first.token_ids)
                        # The decoder is in slot 2, both new requests reuse lower
                        # slots. All three rows happen to consume the same token.
                        histories = {old: ids}
                        for name in ("a", "b"):
                            h = engine.submit_tokens(
                                name, first.token_ids, max_tokens=3
                            )
                            histories[h] = list(first.token_ids)
                        for ev in engine.drain():
                            seq = histories[ev.handle]
                            inp = torch.tensor([seq], device=device)
                            scores = reference(inp, use_cache=False).logits[:, -1]
                            scores = RepetitionPenaltyLogitsProcessor(2.75)(inp, scores)
                            self.assertEqual(ev.token_ids, (scores.argmax().item(),))
                            seq.extend(ev.token_ids)
                        self.assertEqual(backend.shared_prompt_tokens, 1)

    def test_diverged_histories_cannot_rejoin_even_with_identical_next_chunk(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        from kaifra.models import load_native_qwen_backend

        prompts = [
            [3, 5, 8, i % 2 + 16, 11, 9, 14, 10, 3, 17, 7, 21 + i] for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            reference = build_qwen_checkpoint(
                Path(tmp), model_type="qwen2", tie_word_embeddings=True, seed=113
            )
            for device in devices_to_test():
                reference.to(device)
                for layout in ("static", "grouped", "paged"):
                    backend = load_native_qwen_backend(
                        tmp,
                        device,
                        128,
                        share_prefill=True,
                        kv_layout=layout,
                        penalty=2.75,
                    )
                    with (
                        self.subTest(device=device, layout=layout),
                        self.engine(backend, 12) as e,
                        torch.inference_mode(),
                    ):
                        widths, outputs = [], []
                        emb = backend.model.base_model.embed_tokens
                        head = backend.model.get_output_embeddings()
                        with (
                            emb.register_forward_pre_hook(
                                lambda m, args: widths.append(args[0].numel())
                            ),
                            head.register_forward_hook(
                                lambda m, args, result: outputs.append(result.clone())
                            ),
                        ):
                            for i, prompt in enumerate(prompts):
                                e.submit_tokens(str(i), prompt, max_tokens=1)
                            events = list(e.drain())
                        self.assertEqual(widths, [3, 6, 6, 12])
                        self.assertEqual(
                            backend.metrics()["prefill_shared_tokens_total"], 21
                        )
                        self.assertEqual(backend.metrics()["kv_pool_bytes"], 0)
                        self.assertEqual(len(outputs), 1)
                        for i, (event, prompt) in enumerate(
                            zip(events, prompts, strict=True)
                        ):
                            ids = torch.tensor([prompt], device=device)
                            scores = reference(ids, use_cache=False).logits[:, -1]
                            torch.testing.assert_close(
                                outputs[0][i], scores[0], rtol=1e-4, atol=1e-4
                            )
                            scores = RepetitionPenaltyLogitsProcessor(2.75)(ids, scores)
                            self.assertEqual(event.token_ids, (scores.argmax().item(),))

    def test_sliding_wrap_and_cancellation_of_first_row(self):
        import torch
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        from kaifra.models import load_native_gemma_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(47)
            cfg = Gemma3TextConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=128,
                sliding_window=5,
                layer_types=["sliding_attention", "full_attention"],
                attn_implementation="eager",
            )
            reference = Gemma3ForCausalLM(cfg).eval()
            reference.save_pretrained(tmp)
            for device in devices_to_test():
                reference.to(device)
                for budget in (12, 24):
                    backend = load_native_gemma_backend(
                        tmp, device, 128, share_prefill=True, prefix_cache=True
                    )
                    with (
                        self.subTest(device=device, budget=budget),
                        self.engine(backend, budget) as e,
                        torch.inference_mode(),
                    ):
                        prompts = {
                            str(i): list(range(1, 37)) + [44 + i] for i in range(4)
                        }
                        handles = [
                            e.submit_tokens(name, ids, max_tokens=4)
                            for name, ids in prompts.items()
                        ]
                        self.assertFalse(e.step())
                        e.cancel(handles[0])
                        expected = {name: ids.copy() for name, ids in prompts.items()}
                        cancelled = 0
                        for ev in e.drain():
                            if ev.handle == handles[0]:
                                self.assertEqual(ev.finish_reason, "cancelled")
                                cancelled += 1
                                continue
                            seq = expected[ev.handle.request_id]
                            inp = torch.tensor([seq], device=device)
                            scores = reference(inp, use_cache=False).logits[0, -1]
                            self.assertEqual(ev.token_ids, (scores.argmax().item(),))
                            seq.extend(ev.token_ids)
                        self.assertEqual(cancelled, 1)
                        self.assertGreater(
                            backend.metrics()["prefill_shared_tokens_total"], budget
                        )
                        self.assertEqual(backend.metrics()["prefix_cache_entries"], 3)
                        e.submit_tokens("1", prompts["1"], max_tokens=4, stream=False)
                        (replay,) = e.drain()
                        self.assertEqual(
                            list(replay.token_ids), expected["1"][len(prompts["1"]) :]
                        )
                        self.assertEqual(
                            backend.metrics()["prefix_cache_hits_total"], 1
                        )
