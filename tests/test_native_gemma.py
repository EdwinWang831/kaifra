"""Batched Gemma 3 text parity against independent, uncached eager forwards."""

import tempfile
import unittest
from pathlib import Path

from kaifra.scheduler import RequestHandle, WorkRow
from tests.model_fixtures import HAS_ML_STACK


@unittest.skipUnless(
    HAS_ML_STACK,
    "requires torch, safetensors, and transformers",
)
class NativeGemmaParityTests(unittest.TestCase):
    def test_mixed_attention_across_chunks_decode_and_slot_reuse(self):
        import torch
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        from kaifra.models import load_native_gemma_backend

        config = Gemma3TextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            query_pre_attn_scalar=19,
            max_position_embeddings=64,
            sliding_window=5,
            layer_types=["sliding_attention", "full_attention", "sliding_attention"],
            rope_parameters={
                "sliding_attention": {"rope_type": "default", "rope_theta": 32.0},
                "full_attention": {"rope_type": "default", "rope_theta": 8192.0},
            },
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(37)
            reference = Gemma3ForCausalLM(config).float().eval()
            # Zero-initialized Gemma norm offsets would hide ignored norm weights.
            for name, param in reference.named_parameters():
                if "norm" in name:
                    param.normal_(std=0.1)

        with tempfile.TemporaryDirectory() as tmp:
            reference.save_pretrained(tmp)
            devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
            for device in devices:
                for impl in ("sdpa", "eager"):
                    with self.subTest(device=device, attention=impl):
                        backend = load_native_gemma_backend(
                            Path(tmp),
                            device,
                            capacity=64,
                            dtype=torch.float32,
                            attention_impl=impl,
                        )
                        self.assertEqual(backend.attention_impl, impl)
                        self._check_steps(backend, reference.to(device))
            if torch.cuda.is_available():
                with self.subTest(device="cuda", cuda_graph=True):
                    backend = load_native_gemma_backend(
                        tmp, "cuda", capacity=64, dtype=torch.float32, cuda_graph=True
                    )
                    self._check_steps(backend, reference.to("cuda"), graph=True)

    def _check_steps(self, backend, reference, *, graph=False):
        import torch

        self.assertIs(
            backend.model.lm_head.weight, backend.model.base_model.embed_tokens.weight
        )
        states, history, predictions = {}, {}, {}

        def admit(slot, generation=1):
            handle = RequestHandle("gemma", slot, generation, f"req-{slot}")
            states[handle] = backend.create(handle)
            history[handle] = []
            return handle

        def prompt(handle, ids, *, last=True):
            return WorkRow(handle, len(history[handle]), ids, True, last)

        def decode(handle):
            return WorkRow(
                handle, len(history[handle]), (predictions[handle],), False, False
            )

        def step(*rows):
            logits = []

            def capture(_module, _inputs, output):
                logits.append(output.detach().clone())

            head = backend.model.get_output_embeddings()
            with head.register_forward_hook(capture), torch.inference_mode():
                tokens = backend.execute_batch([(r, states[r.handle]) for r in rows])
                expected = []
                for row, token in zip(rows, tokens, strict=True):
                    h = row.handle
                    history[h].extend(row.token_ids)
                    self.assertEqual(backend.position(states[h]), len(history[h]))
                    if row.prompt and not row.last_prompt_chunk:
                        self.assertIsNone(token)
                        continue
                    ids = torch.tensor([history[h]], device=reference.device)
                    scores = reference(input_ids=ids, use_cache=False).logits[0, -1]
                    expected.append(scores)
                    predictions[h] = int(scores.argmax().item())
                    self.assertEqual(token, predictions[h])

                self.assertEqual(len(logits), 1 if expected else 0)
                if expected:
                    torch.testing.assert_close(
                        logits[0], torch.stack(expected), rtol=1e-4, atol=1e-4
                    )

        a, b, c = admit(0), admit(1), admit(2)
        # Both first chunks exceed the local window. Neither should project logits.
        step(
            prompt(a, (2, 11, 12, 13, 14, 15, 16), last=False),
            prompt(b, (2, 21, 22, 23, 24, 25, 26), last=False),
        )
        for pool in (backend.attention.k_cache, backend.attention.v_cache):
            self.assertEqual([layer.shape[2] for layer in pool], [5, 64, 5])
        step(
            prompt(a, (17, 18, 19, 20, 21, 22)),
            prompt(b, (27, 28), last=False),
            prompt(c, (2, 31, 32)),
        )
        step(decode(a), prompt(b, (29, 30, 31)), decode(c))
        # A non-self-inverse permutation catches row and mask ordering mistakes.
        step(decode(c), decode(a), decode(b))
        step(decode(a), decode(b), decode(c))

        backend.release(b, states.pop(b))
        step(decode(a), decode(c))
        replacement = admit(1, generation=2)
        self.assertEqual(states[replacement].slot, 1)
        step(prompt(replacement, (2, 41)))
        step(decode(replacement), decode(c), decode(a))
        # Once all longer requests retire, the short stream crosses the window alone.
        for handle in (a, c):
            backend.release(handle, states.pop(handle))
        for _ in range(4):
            step(decode(replacement))
        for handle, state in states.items():
            backend.release(handle, state)
        self.assertEqual(backend.attention.active_slot_count, 0)
        if graph:
            stats = backend.metrics()
            self.assertGreater(stats["cuda_graph_entries"], 0)
            self.assertGreater(
                stats["cuda_graph_replays_total"], stats["cuda_graph_captures_total"]
            )
            self.assertIsNotNone(backend.attention.k_cache[0])
            backend.close()
            self.assertEqual(backend.metrics()["cuda_graph_entries"], 0)
        for pool in (backend.attention.k_cache, backend.attention.v_cache):
            self.assertEqual(pool, [None, None, None])

    def test_direct_sharded_weights_with_bias_and_untied_head(self):
        import torch
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        from kaifra.models import load_native_gemma_backend

        config = Gemma3TextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attention_bias=True,
            tie_word_embeddings=False,
            max_position_embeddings=64,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=8,
            attn_implementation="eager",
        )
        with (
            torch.random.fork_rng(devices=[]),
            tempfile.TemporaryDirectory() as tmp,
            torch.no_grad(),
        ):
            torch.random.default_generator.manual_seed(47)
            reference = Gemma3ForCausalLM(config).eval()
            for name, parameter in reference.named_parameters():
                if name.endswith(".bias"):
                    parameter.uniform_(-0.1, 0.1)
            reference.save_pretrained(tmp, max_shard_size="10KB")
            self.assertTrue((Path(tmp) / "model.safetensors.index.json").is_file())
            backend = load_native_gemma_backend(tmp, "cpu", 64)
            self.assertIsNot(
                backend.model.lm_head.weight,
                backend.model.base_model.embed_tokens.weight,
            )
            self._check_head(reference, backend)

    def _check_head(self, reference, backend):
        import torch

        handle = RequestHandle("test", 0, 1, "head")
        state = backend.create(handle)
        ids = (2, 4, 6, 8, 10, 12)
        expected = reference(torch.tensor([ids]), use_cache=False).logits[:, -1]
        outputs = []

        def capture(_module, _inputs, output):
            outputs.append(output.detach().clone())

        with backend.model.lm_head.register_forward_hook(capture):
            predicted = backend.advance(WorkRow(handle, 0, ids, True, True), state)
        self.assertEqual(predicted, expected.argmax().item())
        torch.testing.assert_close(outputs[0], expected, rtol=1e-4, atol=1e-4)
        backend.release(handle, state)

    def test_direct_loader_rejects_incomplete_or_incompatible_tensors(self):
        import torch
        from safetensors.torch import save_file
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        from kaifra.models import load_native_gemma_backend

        config = Gemma3TextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=["full_attention"],
            max_position_embeddings=64,
        )
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as tmp:
            config.save_pretrained(tmp)
            state = Gemma3ForCausalLM(config).state_dict()
            state.pop("lm_head.weight", None)
            key = "model.layers.0.mlp.gate_proj.weight"
            for issue, expected in (
                ("missing", "missing weight"),
                ("shape", "has shape"),
                ("extra", "unexpected weights"),
                ("type", "floating point"),
            ):
                with self.subTest(issue=issue):
                    weights = dict(state)
                    if issue == "missing":
                        del weights[key]
                    elif issue == "shape":
                        weights[key] = weights[key][:-1].contiguous()
                    elif issue == "extra":
                        weights["unknown.weight"] = torch.ones(1)
                    else:
                        weights[key] = weights[key].long()
                    save_file(weights, str(Path(tmp) / "model.safetensors"))
                    with self.assertRaisesRegex(ValueError, expected):
                        load_native_gemma_backend(tmp, "cpu", 64)

    def test_unsupported_gemma_variants_fail_before_loading_weights(self):
        from transformers import Gemma3TextConfig

        from kaifra.models import load_native_gemma_backend

        for options, message in (
            ({"use_bidirectional_attention": True}, "causal"),
            ({"final_logit_softcapping": 30.0}, "softcapping"),
            ({"query_pre_attn_scalar": 0}, "query_pre_attn_scalar"),
            ({"sliding_window": 0}, "sliding_window"),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                Gemma3TextConfig(**options).save_pretrained(tmp)
                with self.assertRaisesRegex(ValueError, message):
                    load_native_gemma_backend(tmp, "cpu", 32)
