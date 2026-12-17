"""Llama checkpoints through the same dense runner used by Qwen."""

import json
import tempfile
import unittest
from pathlib import Path

from kaifra.scheduler import RequestHandle, WorkRow
from tests.model_fixtures import HAS_ML_STACK


@unittest.skipUnless(
    HAS_ML_STACK,
    "requires torch, safetensors, and transformers",
)
class NativeLlamaTests(unittest.TestCase):
    def test_default_and_llama3_rope_past_original_context(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from kaifra.models import load_native_llama_backend

        for scaled in (False, True):
            rope = {"rope_type": "default", "rope_theta": 10000.0}
            if scaled:
                rope.update(
                    rope_type="llama3",
                    factor=8.0,
                    low_freq_factor=1.0,
                    high_freq_factor=4.0,
                    original_max_position_embeddings=32,
                )
            config = LlamaConfig(
                vocab_size=128,
                hidden_size=96,
                intermediate_size=128,
                num_attention_heads=3,
                num_key_value_heads=1,
                num_hidden_layers=2,
                head_dim=32,
                max_position_embeddings=384,
                rope_parameters=rope,
                tie_word_embeddings=not scaled,
                attention_bias=scaled,
                attn_implementation="eager",
            )
            with (
                tempfile.TemporaryDirectory() as tmp,
                torch.random.fork_rng(devices=[]),
                torch.no_grad(),
            ):
                torch.random.default_generator.manual_seed(75)
                ref = LlamaForCausalLM(config).eval()
                ref.save_pretrained(tmp)
                for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
                    with self.subTest(device=device, scaled=scaled):
                        ref.to(device)
                        backend = load_native_llama_backend(tmp, device, 320)
                        self.assertEqual(backend.model.config.model_type, "llama")
                        self.assertEqual(
                            backend.model.base_model.embed_tokens.weight
                            is backend.model.lm_head.weight,
                            not scaled,
                        )
                        prompt = [i % 120 + 1 for i in range(267)]
                        handle = RequestHandle("test", 0, 1, "rope")
                        state = backend.create(handle)
                        first = WorkRow(handle, 0, tuple(prompt[:32]), True, False)
                        self.assertIsNone(backend.advance(first, state))
                        row = WorkRow(handle, 32, tuple(prompt[32:]), True, True)
                        for _ in range(4):
                            scores = []

                            def capture(_module, _inputs, output):
                                scores.append(output.detach().clone())

                            with backend.model.lm_head.register_forward_hook(capture):
                                predicted = backend.advance(row, state)
                            expected = ref(
                                input_ids=torch.tensor([prompt], device=device),
                                use_cache=False,
                            ).logits[:, -1]
                            torch.testing.assert_close(
                                scores[0], expected, rtol=1e-4, atol=1e-4
                            )
                            self.assertEqual(predicted, expected.argmax().item())
                            row = WorkRow(
                                handle, len(prompt), (predicted,), False, False
                            )
                            prompt.append(predicted)
                        backend.release(handle, state)

    def test_legacy_scaling_and_invalid_variants(self):
        from kaifra.models import LlamaConfig, load_native_llama_backend
        from kaifra.models.qwen import QwenConfig

        scaling = {
            "rope_type": "llama3",
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
        }
        data = {
            "model_type": "llama",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 32768,
            "rope_scaling": scaling,
            "rope_theta": 500000.0,
        }
        cfg = LlamaConfig.from_dict(data)
        self.assertEqual(cfg.rope_scaling.original_context, 8192)
        self.assertEqual(cfg.rope_theta, 500000.0)
        with self.assertRaisesRegex(ValueError, "qwen2 and qwen3 only"):
            QwenConfig.from_dict(data)
        for issue, error in (
            ({"rope_scaling": {**scaling, "high_freq_factor": 1.0}}, "scaling"),
            (
                {"rope_scaling": {**scaling, "factor": float("nan")}},
                "frequency factors",
            ),
            ({"rope_scaling": {"rope_type": "dynamic"}}, "RoPE scaling"),
            ({"rope_interleaved": True}, "non-interleaved"),
            ({"mlp_bias": True}, "bias-free"),
            ({"model_type": "qwen2"}, "llama only"),
        ):
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "config.json").write_text(json.dumps({**data, **issue}))
                with self.assertRaisesRegex(ValueError, error):
                    load_native_llama_backend(tmp, "cpu", 128)
