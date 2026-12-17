"""Local, global and mixed dense attention against uncached Transformers."""

import tempfile
import unittest
from collections import deque

from kaifra.runtime import KaifraEngine
from kaifra.scheduler import KaifraScheduler
from tests.model_fixtures import HAS_ML_STACK, devices_to_test


@unittest.skipUnless(HAS_ML_STACK, "requires torch, safetensors, and transformers")
class DenseWindowTests(unittest.TestCase):
    def test_wide_prefill_matches_full_attention_at_every_position(self):
        import torch
        from torch.nn.functional import scaled_dot_product_attention

        from kaifra.models import MistralConfig
        from kaifra.models.attention import TorchAttentionBackend

        rng = torch.Generator().manual_seed(501)
        for window, past, width in (
            (1, 0, 513),
            (32, 19, 523),
            (512, 0, 1025),
            (512, 711, 1081),
        ):
            config = MistralConfig.from_dict(
                dict(
                    model_type="mistral",
                    hidden_size=32,
                    intermediate_size=64,
                    vocab_size=128,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_hidden_layers=2,
                    sliding_window=window,
                )
            )
            q = torch.randn(2, 4, width, 8, generator=rng)
            k, v = torch.randn(2, 2, 2, past + width, 8, generator=rng)
            # Compare every output, including early tiles without a full
            # left context and the short final tile, to an untrimmed history.
            causal = torch.ones((width, past + width), dtype=torch.bool).tril(past)
            causal.triu_(past - window + 1)
            expected = scaled_dot_product_attention(
                q, k, v, attn_mask=causal, enable_gqa=True
            )
            start = max(0, past - window + 1)
            for impl in ("sdpa", "eager"):
                with self.subTest(window=window, past=past, impl=impl):
                    attention = TorchAttentionBackend(
                        config,
                        2048,
                        device=torch.device("cpu"),
                        dtype=q.dtype,
                        attention_impl=impl,
                    )
                    mask = attention._local_mask(past, width)
                    self.assertIsNone(attention._causal_mask(past, width))
                    self.assertLess(max(t.mask.numel() for t in mask), width**2)
                    result = attention._prefill(
                        q, k[:, :, start:], v[:, :, start:], mask
                    )
                    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    def test_explicit_and_legacy_layouts(self):
        from kaifra.models import LlamaConfig, MistralConfig, QwenConfig

        base = dict(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=3,
            vocab_size=128,
        )
        full, local = "full_attention", "sliding_attention"
        for family in ("qwen2", "qwen3"):
            qwen = dict(
                **base, model_type=family, sliding_window=17, max_window_layers=1
            )
            self.assertEqual(QwenConfig.from_dict(qwen).layer_types, (full,) * 3)
            qwen["use_sliding_window"] = True
            self.assertEqual(
                QwenConfig.from_dict(qwen).layer_types, (full, local, local)
            )
            explicit = dict(qwen, layer_types=[local, full, local])
            self.assertEqual(
                QwenConfig.from_dict(explicit).layer_types, (local, full, local)
            )
            for override in (
                {"layer_types": [local]},
                {"layer_types": [local, "linear_attention", full]},
                {"layer_types": [local] * 3, "use_sliding_window": False},
                {"sliding_window": False},
                {"max_window_layers": -1},
            ):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    QwenConfig.from_dict({**qwen, **override})
        mistral = dict(base, model_type="mistral")
        self.assertEqual(MistralConfig.from_dict(mistral).sliding_window, 4096)
        self.assertEqual(
            MistralConfig.from_dict(dict(mistral, sliding_window=None)).layer_types,
            (full,) * 3,
        )
        with self.assertRaisesRegex(ValueError, "one attention type"):
            MistralConfig.from_dict(dict(mistral, layer_types=[local, full, local]))
        with self.assertRaisesRegex(ValueError, "sliding window"):
            LlamaConfig.from_dict(
                dict(base, model_type="llama", use_sliding_window=True)
            )

    def check_batch(self, ref, backend, layout):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        scheduler = KaifraScheduler(
            backend,
            vocab_size=128,
            eos_ids={127},
            capacity=768,
            max_requests=2,
            token_budget=512,
        )
        prefix = [3 + i % 79 for i in range(562)]
        logits = deque()
        head = backend.model.get_output_embeddings()
        with (
            KaifraEngine(scheduler) as engine,
            torch.inference_mode(),
            head.register_forward_hook(lambda m, a, out: logits.extend(out.clone())),
        ):
            histories = {}
            for index in range(2):
                ids = prefix + [103 + index]
                h = engine.submit_tokens(str(index), ids, max_tokens=3 + index)
                histories[h] = ids
            for event in engine.drain():
                history = histories[event.handle]
                ids = torch.tensor([history], device=ref.device)
                scores = ref(ids, use_cache=False).logits[:, -1]
                torch.testing.assert_close(
                    logits.popleft(), scores[0], atol=1e-4, rtol=1e-4
                )
                scores = RepetitionPenaltyLogitsProcessor(2.25)(ids, scores)
                self.assertEqual(event.token_ids, (scores.argmax().item(),))
                history.extend(event.token_ids)
            self.assertFalse(logits)
            stats = backend.metrics()
            self.assertEqual(stats["prefill_shared_tokens_total"], 512)
            if ref.config.model_type == "mistral" and ref.config.sliding_window:
                # Two rows at most, two layers, K and V, two KV heads.
                per_position = 2 * 2 * 2 * 2 * 8 * 4
                if layout == "paged":
                    self.assertEqual(stats["kv_page_size"], 32)
                    self.assertLessEqual(stats["kv_pool_peak_bytes"], 64 * 1024)
                else:
                    self.assertEqual(
                        stats["kv_pool_peak_bytes"],
                        per_position * ref.config.sliding_window,
                    )
        self.assertEqual(backend.metrics()["kv_pool_bytes"], 0)

    def test_wrapped_chunked_windows_and_shared_prefixes(self):
        import torch
        from transformers import (
            MistralConfig,
            MistralForCausalLM,
            Qwen2Config,
            Qwen2ForCausalLM,
            Qwen3Config,
            Qwen3ForCausalLM,
        )
        from kaifra.models import load_native_mistral_backend, load_native_qwen_backend

        common = dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=768,
            attn_implementation="eager",
        )
        qwen = dict(
            common, sliding_window=17, use_sliding_window=True, max_window_layers=1
        )
        cases = (
            (
                MistralForCausalLM,
                MistralConfig(**common, sliding_window=17),
                load_native_mistral_backend,
            ),
            (
                MistralForCausalLM,
                MistralConfig(**common, sliding_window=None),
                load_native_mistral_backend,
            ),
            (Qwen2ForCausalLM, Qwen2Config(**qwen), load_native_qwen_backend),
            (
                Qwen3ForCausalLM,
                Qwen3Config(
                    **qwen,
                    head_dim=8,
                    layer_types=["sliding_attention", "full_attention"],
                ),
                load_native_qwen_backend,
            ),
        )
        for cls, cfg, load in cases:
            with (
                tempfile.TemporaryDirectory() as tmp,
                torch.random.fork_rng(devices=[]),
            ):
                torch.random.default_generator.manual_seed(510)
                ref = cls(cfg).eval()
                ref.save_pretrained(tmp)
                for device in devices_to_test():
                    ref.to(device)
                    for layout in ("static", "grouped", "paged"):
                        with self.subTest(
                            model=cfg.model_type,
                            window=cfg.sliding_window,
                            device=device,
                            layout=layout,
                        ):
                            # Two 563-token prompts can share a small paged
                            # budget when no layer keeps the whole history.
                            local = cls is MistralForCausalLM and cfg.sliding_window
                            backend = load(
                                tmp,
                                device,
                                768,
                                penalty=2.25,
                                kv_layout=layout,
                                kv_cache_bytes=(
                                    64 * 1024 if local and layout == "paged" else None
                                ),
                                share_prefill=True,
                            )
                            self.check_batch(ref, backend, layout)
