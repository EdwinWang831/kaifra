"""Parity, chunked-prefill, ragged-batch, and contract tests for native Qwen2/Qwen3."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

from kaifra.scheduler import BridgeError, WorkRow
from tests.model_fixtures import (
    HAS_ML_STACK,
    build_qwen_checkpoint,
    devices_to_test,
    make_handle,
)

MODELS_DIR = files("kaifra") / "models"


class PurePythonStructureTests(unittest.TestCase):
    """Syntax and public API surface checks that run even without PyTorch installed."""

    def test_model_modules_compile_and_expose_expected_symbols(self):
        expected = {
            "__init__.py": {"BatchedTextBackend", "load_native_qwen_backend"},
            "qwen.py": {"QwenConfig", "NativeQwenModel", "NativeQwenForCausalLM", "load_qwen_model"},
            "runner.py": {
                "AttentionBackend",
                "StaticSDPAAttentionBackend",
                "NativeRequestState",
                "BatchedTextBackend",
                "load_native_qwen_backend",
            },
        }
        for filename, symbols in expected.items():
            path = MODELS_DIR / filename
            self.assertTrue(path.is_file(), f"missing {path}")
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")
            tree = ast.parse(source, filename=str(path))
            defined = set()
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    defined.add(node.name)
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        defined.add(alias.asname or alias.name)
            self.assertTrue(
                symbols.issubset(defined),
                f"{filename} missing symbols: {symbols - defined}",
            )


@unittest.skipUnless(
    HAS_ML_STACK,
    "requires torch, safetensors, and transformers (run in PyTorch/GPU environment)",
)
class NativeQwenParityTests(unittest.TestCase):
    def _capture_step_logits(self, backend, active_items):
        captured = []

        def hook(_module, _inputs, output):
            captured.append(output.detach().clone())

        handle = backend.model.get_output_embeddings().register_forward_hook(hook)
        try:
            tokens = backend.execute_batch(active_items)
        finally:
            handle.remove()
        return tokens, captured

    def _ref_full_logits(self, hf_model, token_ids, device):
        import torch

        with torch.inference_mode():
            inp = torch.tensor([token_ids], dtype=torch.long, device=device)
            return hf_model(input_ids=inp, use_cache=False).logits[0]

    def _assert_single_prompt_and_decode_parity(
        self,
        *,
        model_type: str,
        tie_word_embeddings: bool,
        seed: int,
        head_dim: int | None = None,
        rope_theta: float = 10000.0,
        sharded: bool = False,
    ):
        import torch

        from kaifra.models import BatchedTextBackend, load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            hf_cpu = build_qwen_checkpoint(
                ckpt,
                model_type=model_type,
                tie_word_embeddings=tie_word_embeddings,
                seed=seed,
                head_dim=head_dim,
                rope_theta=rope_theta,
                sharded=sharded,
            )
            prompt = [3, 17, 42, 9, 101, 25, 7]

            for device in devices_to_test():
                hf_model = hf_cpu.to(device).eval()
                backend = load_native_qwen_backend(
                    ckpt, device, capacity=64, dtype=torch.float32
                )
                self.assertIsInstance(backend, BatchedTextBackend)
                self.assertTrue(backend.gpu_batch)
                self.assertEqual(backend.vocab_size, 128)
                self.assertEqual(backend.max_position_embeddings, 128)
                self.assertEqual(backend.dtype, torch.float32)
                if tie_word_embeddings:
                    self.assertEqual(
                        backend.model.lm_head.weight.data_ptr(),
                        backend.model.base_model.embed_tokens.weight.data_ptr(),
                    )
                if head_dim is not None:
                    self.assertEqual(backend.config.head_dim, head_dim)

                h = make_handle(0, "req-single")
                state = backend.create(h)
                row = WorkRow(h, 0, tuple(prompt), True, True)
                tokens, captured = self._capture_step_logits(backend, [(row, state)])
                self.assertEqual(len(captured), 1)
                self.assertEqual(backend.position(state), len(prompt))

                seq = list(prompt)
                ref = self._ref_full_logits(hf_model, seq, device)
                diff = (captured[0][0] - ref[-1]).abs().max().item()
                self.assertLess(
                    diff,
                    1e-4,
                    f"{model_type} tied={tie_word_embeddings} dev={device} prefill diff={diff}",
                )
                self.assertEqual(tokens[0], int(ref[-1].argmax().item()))

                # Confirm static KV allocation stays fixed across decode steps (no torch.cat).
                k0_ptr = backend.attention.k_cache[0].data_ptr()
                next_tok = tokens[0]
                for step in range(6):
                    seq.append(next_tok)
                    pos = backend.position(state)
                    dec_row = WorkRow(h, pos, (next_tok,), False, False)
                    dec_tokens, dec_captured = self._capture_step_logits(
                        backend, [(dec_row, state)]
                    )
                    self.assertEqual(len(dec_captured), 1)
                    self.assertEqual(backend.attention.k_cache[0].data_ptr(), k0_ptr)
                    ref = self._ref_full_logits(hf_model, seq, device)
                    diff = (dec_captured[0][0] - ref[-1]).abs().max().item()
                    self.assertLess(
                        diff,
                        1e-4,
                        f"{model_type} dev={device} decode step {step} diff={diff}",
                    )
                    self.assertEqual(dec_tokens[0], int(ref[-1].argmax().item()))
                    next_tok = dec_tokens[0]

                # Verify single-row advance() helper matches too.
                seq.append(next_tok)
                adv_row = WorkRow(h, backend.position(state), (next_tok,), False, False)
                adv_tok = backend.advance(adv_row, state)
                ref = self._ref_full_logits(hf_model, seq, device)
                self.assertEqual(adv_tok, int(ref[-1].argmax().item()))

                backend.release(h, state)
                self.assertTrue(all(t is None for t in backend.attention.k_cache))
                backend.synchronize()

    def test_qwen2_bf16_norm_rounds_before_scaling(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from kaifra.models.qwen import QwenConfig, RMSNorm

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(43)
            config = Qwen2Config(
                vocab_size=32,
                hidden_size=128,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                rms_norm_eps=1e-6,
            )
            reference = Qwen2ForCausalLM(config).model.norm.bfloat16()
            reference.weight.uniform_(0.3, 1.7)
            native = RMSNorm.hidden(
                QwenConfig.from_dict(config.to_dict()), device="cpu"
            ).bfloat16()
            native.weight.copy_(reference.weight)
            inputs = torch.randn(4, 128).bfloat16()
            for device in devices_to_test():
                x = inputs.to(device)
                torch.testing.assert_close(
                    native.to(device)(x), reference.to(device)(x), rtol=0, atol=0
                )

    def test_cpu_qwen3_bf16_norm_matches_transformers(self):
        import torch
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

        from kaifra.models.qwen import RMSNorm

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(93)
            reference = Qwen3RMSNorm(128, eps=1e-6).bfloat16()
            reference.weight.uniform_(0.3, 1.7)
            native = RMSNorm(128, device="cpu").bfloat16()
            native.weight.copy_(reference.weight)
            inputs = torch.randn(4, 128).bfloat16()
            torch.testing.assert_close(native(inputs), reference(inputs), rtol=0, atol=0)

    def test_qwen2_tied_and_untied_parity(self):
        self._assert_single_prompt_and_decode_parity(
            model_type="qwen2", tie_word_embeddings=True, seed=11
        )
        self._assert_single_prompt_and_decode_parity(
            model_type="qwen2", tie_word_embeddings=False, seed=12
        )

    def test_qwen3_non_divisible_head_dim_tied_untied_and_sharded(self):
        # 4 heads * head_dim=16 = 64 != hidden_size=32 (mirrors Qwen3-0.6B/4B).
        self._assert_single_prompt_and_decode_parity(
            model_type="qwen3",
            tie_word_embeddings=True,
            seed=21,
            head_dim=16,
            rope_theta=1_000_000.0,
        )
        self._assert_single_prompt_and_decode_parity(
            model_type="qwen3",
            tie_word_embeddings=False,
            seed=22,
            head_dim=16,
            rope_theta=1_000_000.0,
            sharded=True,
        )

    def test_chunked_prefill_causal_mask_and_skips_lm_head(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        for model_type, head_dim in (("qwen2", None), ("qwen3", 16)):
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp)
                hf_cpu = build_qwen_checkpoint(
                    ckpt,
                    model_type=model_type,
                    tie_word_embeddings=True,
                    seed=30 if model_type == "qwen2" else 31,
                    head_dim=head_dim,
                )
                prompt = [5, 19, 44, 62, 11, 88, 2, 73, 51, 37, 94, 13, 28, 60, 4]
                chunks = [prompt[:5], prompt[5:10], prompt[10:]]

                for device in devices_to_test():
                    hf_model = hf_cpu.to(device).eval()
                    backend = load_native_qwen_backend(
                        ckpt, device, capacity=64, dtype=torch.float32
                    )
                    h = make_handle(0, "chunked")
                    state = backend.create(h)

                    # Chunk 1: past_len=0, q_len=5, intermediate -> skips lm_head.
                    toks1, cap1 = self._capture_step_logits(
                        backend, [(WorkRow(h, 0, tuple(chunks[0]), True, False), state)]
                    )
                    self.assertEqual(toks1, [None])
                    self.assertEqual(len(cap1), 0)
                    self.assertEqual(backend.position(state), 5)

                    # Chunk 2: past_len=5 > 0, q_len=5 > 1, intermediate -> tests lower-right
                    # causal mask AND skips lm_head (with CUDA stream fence on GPU).
                    toks2, cap2 = self._capture_step_logits(
                        backend, [(WorkRow(h, 5, tuple(chunks[1]), True, False), state)]
                    )
                    self.assertEqual(toks2, [None])
                    self.assertEqual(len(cap2), 0)
                    self.assertEqual(backend.position(state), 10)

                    # Chunk 3: past_len=10 > 0, q_len=5 > 1, last chunk -> runs lm_head once.
                    toks3, cap3 = self._capture_step_logits(
                        backend, [(WorkRow(h, 10, tuple(chunks[2]), True, True), state)]
                    )
                    self.assertEqual(len(cap3), 1)
                    self.assertEqual(backend.position(state), 15)

                    seq = list(prompt)
                    ref = self._ref_full_logits(hf_model, seq, device)
                    diff = (cap3[0][0] - ref[-1]).abs().max().item()
                    self.assertLess(
                        diff,
                        1e-4,
                        f"{model_type} dev={device} chunked prefill diff={diff}",
                    )
                    self.assertEqual(toks3[0], int(ref[-1].argmax().item()))

                    # Decode 3 tokens to confirm KV written during chunk 2 & 3 is exact.
                    next_tok = toks3[0]
                    for step in range(3):
                        seq.append(next_tok)
                        dec_row = WorkRow(h, backend.position(state), (next_tok,), False, False)
                        dtoks, dcap = self._capture_step_logits(backend, [(dec_row, state)])
                        ref = self._ref_full_logits(hf_model, seq, device)
                        diff = (dcap[0][0] - ref[-1]).abs().max().item()
                        self.assertLess(
                            diff,
                            1e-4,
                            f"{model_type} dev={device} post-chunk decode {step} diff={diff}",
                        )
                        self.assertEqual(dtoks[0], int(ref[-1].argmax().item()))
                        next_tok = dtoks[0]

                    backend.release(h, state)

    def test_ragged_mixed_batch_permuted_decode_and_sparse_slot_reuse(self):
        import torch

        from kaifra.models import load_native_qwen_backend

        for model_type, head_dim in (("qwen2", None), ("qwen3", 16)):
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp)
                hf_cpu = build_qwen_checkpoint(
                    ckpt,
                    model_type=model_type,
                    tie_word_embeddings=False,
                    seed=40 if model_type == "qwen2" else 41,
                    head_dim=head_dim,
                )
                p_decode = [4, 12, 23, 35, 48]
                p_chunked = [7, 15, 29, 41, 53, 66, 72, 84, 91, 102]
                p_fresh = [9, 18, 27, 36]

                for device in devices_to_test():
                    hf_model = hf_cpu.to(device).eval()
                    backend = load_native_qwen_backend(
                        ckpt, device, capacity=64, dtype=torch.float32
                    )
                    h_dec = make_handle(0, "dec")
                    h_chk = make_handle(1, "chk")
                    h_new = make_handle(2, "new")
                    s_dec = backend.create(h_dec)
                    s_chk = backend.create(h_chk)
                    s_new = backend.create(h_new)

                    # Step 1: prime h_dec (full prompt) and h_chk (first intermediate chunk)
                    # in one mixed batch.
                    toks1, cap1 = self._capture_step_logits(
                        backend,
                        [
                            (WorkRow(h_dec, 0, tuple(p_decode), True, True), s_dec),
                            (WorkRow(h_chk, 0, tuple(p_chunked[:4]), True, False), s_chk),
                        ],
                    )
                    self.assertIsNotNone(toks1[0])
                    self.assertIsNone(toks1[1])
                    self.assertEqual(cap1[0].shape[0], 1)

                    seq_dec = list(p_decode)
                    ref_dec = self._ref_full_logits(hf_model, seq_dec, device)
                    self.assertLess((cap1[0][0] - ref_dec[-1]).abs().max().item(), 1e-4)
                    seq_dec.append(toks1[0])

                    # Step 2: ONE ragged execute_batch mixing:
                    # - h_chk intermediate chunk (past_len=4, q_len=3, last=False)
                    # - h_dec decode (past_len=5, q_len=1)
                    # - h_new fresh prefill (past_len=0, q_len=4, last=True)
                    toks2, cap2 = self._capture_step_logits(
                        backend,
                        [
                            (WorkRow(h_chk, 4, tuple(p_chunked[4:7]), True, False), s_chk),
                            (WorkRow(h_dec, 5, (seq_dec[-1],), False, False), s_dec),
                            (WorkRow(h_new, 0, tuple(p_fresh), True, True), s_new),
                        ],
                    )
                    self.assertIsNone(toks2[0])
                    self.assertIsNotNone(toks2[1])
                    self.assertIsNotNone(toks2[2])
                    self.assertEqual(cap2[0].shape[0], 2)

                    ref_dec2 = self._ref_full_logits(hf_model, seq_dec, device)
                    ref_new = self._ref_full_logits(hf_model, p_fresh, device)
                    self.assertLess((cap2[0][0] - ref_dec2[-1]).abs().max().item(), 1e-4)
                    self.assertLess((cap2[0][1] - ref_new[-1]).abs().max().item(), 1e-4)
                    seq_dec.append(toks2[1])
                    seq_new = list(p_fresh) + [toks2[2]]

                    # Step 3: finish h_chk final prompt chunk alongside h_dec decode.
                    toks3, cap3 = self._capture_step_logits(
                        backend,
                        [
                            (WorkRow(h_chk, 7, tuple(p_chunked[7:]), True, True), s_chk),
                            (WorkRow(h_dec, 6, (seq_dec[-1],), False, False), s_dec),
                        ],
                    )
                    ref_chk = self._ref_full_logits(hf_model, p_chunked, device)
                    ref_dec3 = self._ref_full_logits(hf_model, seq_dec, device)
                    self.assertLess((cap3[0][0] - ref_chk[-1]).abs().max().item(), 1e-4)
                    self.assertLess((cap3[0][1] - ref_dec3[-1]).abs().max().item(), 1e-4)
                    seq_chk = list(p_chunked) + [toks3[0]]
                    seq_dec.append(toks3[1])

                    # Step 4: pure decode with PERMUTED slot order & UNEQUAL kv_lens
                    # (mirrors DeepInfer descending-seqlen_k decode order: slots [1, 0, 2]).
                    toks4, cap4 = self._capture_step_logits(
                        backend,
                        [
                            (WorkRow(h_chk, len(seq_chk) - 1, (seq_chk[-1],), False, False), s_chk),
                            (WorkRow(h_dec, len(seq_dec) - 1, (seq_dec[-1],), False, False), s_dec),
                            (WorkRow(h_new, len(seq_new) - 1, (seq_new[-1],), False, False), s_new),
                        ],
                    )
                    for idx, seq in enumerate((seq_chk, seq_dec, seq_new)):
                        ref_i = self._ref_full_logits(hf_model, seq, device)
                        diff = (cap4[0][idx] - ref_i[-1]).abs().max().item()
                        self.assertLess(
                            diff,
                            1e-4,
                            f"{model_type} dev={device} permuted decode idx={idx} diff={diff}",
                        )
                        self.assertEqual(toks4[idx], int(ref_i[-1].argmax().item()))
                        seq.append(toks4[idx])

                    # Step 5: release middle slot (s_chk, slot 1) so remaining slots [0, 2]
                    # are sparse/non-contiguous, then decode [s_dec, s_new].
                    backend.release(h_chk, s_chk)
                    toks5, cap5 = self._capture_step_logits(
                        backend,
                        [
                            (WorkRow(h_dec, len(seq_dec) - 1, (seq_dec[-1],), False, False), s_dec),
                            (WorkRow(h_new, len(seq_new) - 1, (seq_new[-1],), False, False), s_new),
                        ],
                    )
                    for idx, seq in enumerate((seq_dec, seq_new)):
                        ref_i = self._ref_full_logits(hf_model, seq, device)
                        diff = (cap5[0][idx] - ref_i[-1]).abs().max().item()
                        self.assertLess(diff, 1e-4)
                        self.assertEqual(toks5[idx], int(ref_i[-1].argmax().item()))

                    # Step 6: new request reuses freed slot 1 cleanly.
                    h_reused = make_handle(1, "reused", generation=2)
                    s_reused = backend.create(h_reused)
                    self.assertEqual(s_reused.slot, 1)
                    p_reused = [31, 42, 53]
                    toks6, cap6 = self._capture_step_logits(
                        backend,
                        [(WorkRow(h_reused, 0, tuple(p_reused), True, True), s_reused)],
                    )
                    ref_reused = self._ref_full_logits(hf_model, p_reused, device)
                    self.assertLess((cap6[0][0] - ref_reused[-1]).abs().max().item(), 1e-4)
                    self.assertEqual(toks6[0], int(ref_reused[-1].argmax().item()))

                    backend.release(h_dec, s_dec)
                    backend.release(h_new, s_new)
                    backend.release(h_reused, s_reused)
                    self.assertEqual(backend.attention.active_slot_count, 0)
                    self.assertTrue(all(t is None for t in backend.attention.k_cache))

    def test_sparse_decode_preserves_idle_kv_and_permuted_penalties(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            reference = build_qwen_checkpoint(
                Path(tmp), model_type="qwen2", tie_word_embeddings=True, seed=53
            )
            penalty = RepetitionPenaltyLogitsProcessor(1.8)
            for device in devices_to_test():
                reference.to(device)
                backend = load_native_qwen_backend(
                    tmp, device, 96, penalty=1.8, cuda_graph=device == "cuda"
                )
                self.addCleanup(backend.close)
                handles = [make_handle(i, str(i)) for i in range(7)]
                states = [backend.create(h) for h in handles]
                history = [[2, 9, 4 + i] for i in range(7)]
                rows = [
                    (WorkRow(h, 0, tuple(history[i]), True, True), states[i])
                    for i, h in enumerate(handles)
                ]
                tokens = backend.execute_batch(rows)
                for i in (1, 5):
                    backend.release(handles[i], states[i])
                pool = backend.attention
                buffers = pool.k_cache + pool.v_cache
                idle = [buf[[1, 5]].clone() for buf in buffers]
                # Exercise an arithmetic progression, a split range, and a
                # three-cycle in scheduler order with unequal KV cursors.
                for order in ((6, 0, 4, 2), (3, 6, 0, 4, 2), (4, 2, 0), (6, 4, 2, 3, 0)):
                    rows = []
                    for i in order:
                        row = WorkRow(
                            handles[i], len(history[i]), (tokens[i],), False, False
                        )
                        rows.append((row, states[i]))
                        history[i].append(tokens[i])
                    actual, (scores,) = self._capture_step_logits(backend, rows)
                    for j, i in enumerate(order):
                        ref = self._ref_full_logits(reference, history[i], device)[-1]
                        torch.testing.assert_close(scores[j], ref, rtol=1e-4, atol=1e-4)
                        prefix = torch.tensor([history[i]], device=device)
                        expected = penalty(prefix, ref[None]).argmax().item()
                        self.assertEqual(actual[j], expected)
                        tokens[i] = actual[j]
                    for buf, before in zip(buffers, idle, strict=True):
                        self.assertTrue(torch.equal(buf[[1, 5]], before))
                for h, state in zip(handles, states, strict=True):
                    backend.release(h, state)
                backend.close()

    def test_repetition_penalty_parity_across_chunks_decode_and_slot_reuse(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            hf_cpu = build_qwen_checkpoint(
                ckpt,
                model_type="qwen3",
                tie_word_embeddings=True,
                seed=55,
                head_dim=16,
            )
            # Find the unpenalized top-1 token after a short prompt and inject it into the
            # first intermediate chunk so strong penalty MUST flip the prediction.
            base_prompt = [6, 14, 22, 30, 38, 46, 54, 62]
            raw_top = int(
                self._ref_full_logits(hf_cpu, base_prompt, "cpu")[-1].argmax().item()
            )
            prompt_a = [raw_top, 14, 22, 14, 38, 46, 54, 62]
            prompt_b = [11, 21, 31, 41]
            penalty = 3.5
            processor = RepetitionPenaltyLogitsProcessor(penalty=penalty)

            for device in devices_to_test():
                hf_model = hf_cpu.to(device).eval()
                backend = load_native_qwen_backend(
                    ckpt, device, capacity=64, penalty=penalty, dtype=torch.float32
                )
                ha = make_handle(0, "pen-a")
                hb = make_handle(1, "pen-b")
                sa = backend.create(ha)
                sb = backend.create(hb)

                # Chunk 1 of req A (intermediate chunk contains raw_top and duplicate 14).
                res1 = backend.execute_batch(
                    [(WorkRow(ha, 0, tuple(prompt_a[:4]), True, False), sa)]
                )
                self.assertEqual(res1, [None])

                # Chunk 2 of req A (final) + prompt of req B together.
                res2 = backend.execute_batch(
                    [
                        (WorkRow(ha, 4, tuple(prompt_a[4:]), True, True), sa),
                        (WorkRow(hb, 0, tuple(prompt_b), True, True), sb),
                    ]
                )

                hist_a = list(prompt_a)
                hist_b = list(prompt_b)
                for got, hist in zip(res2, (hist_a, hist_b), strict=True):
                    ref_logits = self._ref_full_logits(hf_model, hist, device)[-1:].float()
                    prefix = torch.tensor([hist], dtype=torch.long, device=device)
                    expected = int(processor(prefix, ref_logits)[0].argmax().item())
                    self.assertEqual(got, expected)
                    hist.append(got)

                # Multi-step batched decode verifying repeated tokens & GPU seen_pool parity.
                for _ in range(5):
                    step_tokens = backend.execute_batch(
                        [
                            (WorkRow(hb, len(hist_b) - 1, (hist_b[-1],), False, False), sb),
                            (WorkRow(ha, len(hist_a) - 1, (hist_a[-1],), False, False), sa),
                        ]
                    )
                    for got, hist in zip(step_tokens, (hist_b, hist_a), strict=True):
                        ref_logits = self._ref_full_logits(hf_model, hist, device)[-1:].float()
                        prefix = torch.tensor([hist], dtype=torch.long, device=device)
                        expected = int(processor(prefix, ref_logits)[0].argmax().item())
                        self.assertEqual(got, expected)
                        hist.append(got)

                # Release req A and reuse slot 0: seen mask must be reset so req A's
                # history does NOT leak into req C!
                backend.release(ha, sa)
                hc = make_handle(0, "pen-c", generation=2)
                sc = backend.create(hc)
                self.assertEqual(sc.slot, 0)
                prompt_c = [5, 15, 25]
                res_c = backend.execute_batch(
                    [(WorkRow(hc, 0, tuple(prompt_c), True, True), sc)]
                )
                ref_c = self._ref_full_logits(hf_model, prompt_c, device)[-1:].float()
                prefix_c = torch.tensor([prompt_c], dtype=torch.long, device=device)
                self.assertEqual(
                    res_c[0], int(processor(prefix_c, ref_c)[0].argmax().item())
                )

                backend.release(hb, sb)
                backend.release(hc, sc)
                self.assertIsNone(backend._seen_pool)

    def test_kv_pool_growth_num_slots_and_seq_cap_parity(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from kaifra.models import load_native_qwen_backend

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            torch.manual_seed(66)
            cfg = Qwen3Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=384,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                tie_word_embeddings=True,
            )
            hf_cpu = Qwen3ForCausalLM(cfg).eval().to(torch.float32)
            hf_cpu.save_pretrained(ckpt, safe_serialization=True)

            # Remove dtype/torch_dtype from config.json to verify safetensors fallback for dtype="auto".
            cfg_path = ckpt / "config.json"
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw_cfg.pop("dtype", None)
            raw_cfg.pop("torch_dtype", None)
            cfg_path.write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

            prompt_a = [((i * 7 + 3) % 120) + 1 for i in range(270)]
            prompt_b = [10, 20, 30, 40, 50]

            for device in devices_to_test():
                hf_model = hf_cpu.to(device).eval()
                backend = load_native_qwen_backend(
                    ckpt, device, capacity=320, dtype="auto"
                )
                self.assertEqual(backend.dtype, torch.float32)

                ha = make_handle(0, "grow-a")
                sa = backend.create(ha)
                # Chunk 1 (120 tokens): initializes num_slots=1, seq_cap=256.
                res1 = backend.execute_batch(
                    [(WorkRow(ha, 0, tuple(prompt_a[:120]), True, False), sa)]
                )
                self.assertEqual(res1, [None])
                self.assertEqual(backend.attention.num_slots, 1)
                self.assertEqual(backend.attention.seq_cap, 256)

                # Add second request (triggers num_slots 1 -> 2) AND push req A past 256
                # (triggers seq_cap 256 -> 320) while preserving slot 0's cached KV.
                hb = make_handle(1, "grow-b")
                sb = backend.create(hb)
                res2, cap2 = self._capture_step_logits(
                    backend,
                    [
                        (WorkRow(ha, 120, tuple(prompt_a[120:]), True, True), sa),
                        (WorkRow(hb, 0, tuple(prompt_b), True, True), sb),
                    ],
                )
                self.assertEqual(backend.attention.num_slots, 2)
                self.assertEqual(backend.attention.seq_cap, 320)

                ref_a = self._ref_full_logits(hf_model, prompt_a, device)
                ref_b = self._ref_full_logits(hf_model, prompt_b, device)
                self.assertLess((cap2[0][0] - ref_a[-1]).abs().max().item(), 1e-4)
                self.assertLess((cap2[0][1] - ref_b[-1]).abs().max().item(), 1e-4)
                self.assertEqual(res2[0], int(ref_a[-1].argmax().item()))
                self.assertEqual(res2[1], int(ref_b[-1].argmax().item()))

                backend.release(ha, sa)
                backend.release(hb, sb)

                # When multiple requests are admitted before step 1, the KV pool sizes
                # num_slots for all admitted slots up front so sequential prompt chunks
                # do not reallocate and fragment the KV cache on each request.
                handles = [make_handle(i, f"admit-{i}") for i in range(4)]
                states = [backend.create(h) for h in handles]
                backend.execute_batch(
                    [(WorkRow(handles[0], 0, (1, 2, 3, 4), True, True), states[0])]
                )
                self.assertEqual(backend.attention.num_slots, 4)
                k0_ptr = backend.attention.k_cache[0].data_ptr()
                for idx in range(1, 4):
                    backend.execute_batch(
                        [(WorkRow(handles[idx], 0, (1, 2, 3, 4), True, True), states[idx])]
                    )
                    self.assertEqual(backend.attention.k_cache[0].data_ptr(), k0_ptr)
                for h, st in zip(handles, states, strict=True):
                    backend.release(h, st)

            # Verify explicit bfloat16 loading and decode works cleanly on available devices.
            for device in devices_to_test():
                bf16_backend = load_native_qwen_backend(
                    ckpt, device, capacity=64, dtype="bfloat16"
                )
                self.assertEqual(bf16_backend.dtype, torch.bfloat16)
                h = make_handle(0, "bf16")
                st = bf16_backend.create(h)
                tok = bf16_backend.advance(WorkRow(h, 0, (1, 2, 3), True, True), st)
                self.assertIs(type(tok), int)
                self.assertTrue(0 <= tok < 128)
                bf16_backend.release(h, st)

    def test_cuda_graph_replay_during_kv_growth_penalty_and_reuse(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from kaifra.models import load_native_qwen_backend

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA graph support")

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(73)
            cfg = Qwen2Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=384,
            )
            Qwen2ForCausalLM(cfg).eval().save_pretrained(tmp)
            eager, graph = (
                load_native_qwen_backend(tmp, "cuda", 320, penalty=2.5, cuda_graph=flag)
                for flag in (False, True)
            )
            self.addCleanup(graph.close)
            handles = [make_handle(i, f"graph-{i}") for i in range(3)]
            states = {}
            predicted = {}

            def admit(handle):
                states[handle] = (eager.create(handle), graph.create(handle))

            def release(handle):
                a, b = states.pop(handle)
                eager.release(handle, a)
                graph.release(handle, b)

            def step(*rows):
                expected, ref = self._capture_step_logits(
                    eager, [(r, states[r.handle][0]) for r in rows]
                )
                actual, logits = self._capture_step_logits(
                    graph, [(r, states[r.handle][1]) for r in rows]
                )
                self.assertEqual(actual, expected)
                torch.testing.assert_close(logits[0], ref[0], rtol=1e-4, atol=1e-4)
                predicted.update((r.handle, t) for r, t in zip(rows, actual, strict=True))

            def decode(*order):
                step(*(
                    WorkRow(h, states[h][0].position, (predicted[h],), False, False)
                    for h in order
                ))

            a, b, c = handles
            admit(a)
            step(WorkRow(a, 0, tuple(range(120)), True, True))
            decode(a)
            self.assertEqual(graph.metrics()["cuda_graph_entries"], 1)
            admit(b)
            admit(c)
            step(
                WorkRow(b, 0, (1, 2, 3), True, True),
                WorkRow(c, 0, tuple(range(127)) * 2, True, True),
            )
            # Adding slots discarded the previous graph. Replay must follow
            # both the new positions and a different permutation each time.
            self.assertEqual(graph.metrics()["cuda_graph_entries"], 0)
            decode(c, a, b)
            decode(b, c, a)
            self.assertEqual(graph.attention.seq_cap, 256)
            decode(a, b, c)
            self.assertEqual(graph.attention.seq_cap, 320)
            self.assertEqual(graph.metrics()["cuda_graph_captures_total"], 3)
            release(b)
            decode(a, c)
            decode(c, a)
            self.assertEqual(graph.metrics()["cuda_graph_replays_total"], 6)
            self.assertEqual(graph.metrics()["cuda_graph_captures_total"], 4)
            release(c)
            release(a)
            self.assertIsNone(graph._seen_pool)
            # Decode into the same retained graph with fresh, shorter histories.
            for h in handles:
                admit(h)
            step(*(WorkRow(h, 0, (4, 7 + h.slot), True, True) for h in handles))
            decode(b, c, a)
            captures = graph.metrics()["cuda_graph_captures_total"]
            for h in handles:
                release(h)
                admit(h)
            step(*(WorkRow(h, 0, (9 + h.slot, 12, 4), True, True) for h in handles))
            decode(c, b, a)
            self.assertEqual(graph.metrics()["cuda_graph_captures_total"], captures)
            for h in handles:
                release(h)
            graph.close()
            self.assertEqual(graph.metrics()["cuda_graph_entries"], 0)
            self.assertTrue(all(k is None for k in graph.attention.k_cache))

    def test_config_edge_cases_and_fail_closed_validation(self):
        import torch

        from kaifra.models import QwenConfig, load_native_qwen_backend

        # Transformers 5.x rope_parameters + dtype + inactive sliding_window int.
        cfg = QwenConfig.from_dict(
            {
                "model_type": "qwen3",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "max_position_embeddings": 1024,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                "dtype": "bfloat16",
                "use_sliding_window": False,
                "sliding_window": 512,
                "layer_types": ["full_attention", "full_attention"],
            }
        )
        self.assertEqual(cfg.rope_theta, 1_000_000.0)
        self.assertEqual(cfg.head_dim, 16)
        self.assertEqual(cfg.dtype_name, "bfloat16")

        # Reject non-qwen2/3, invalid windows, unsupported RoPE scaling, quantized.
        with self.assertRaisesRegex(ValueError, "qwen2 and qwen3 only"):
            QwenConfig.from_dict({"model_type": "gemma3_text"})
        with self.assertRaisesRegex(ValueError, "sliding window"):
            QwenConfig.from_dict(
                {
                    "model_type": "qwen2",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "use_sliding_window": True,
                    "sliding_window": 0,
                }
            )
        with self.assertRaisesRegex(ValueError, "RoPE scaling"):
            QwenConfig.from_dict(
                {
                    "model_type": "qwen3",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "rope_parameters": {"rope_type": "yarn", "factor": 4.0},
                }
            )
        with self.assertRaisesRegex(ValueError, "quantized"):
            QwenConfig.from_dict(
                {
                    "model_type": "qwen2",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "quantization_config": {"quant_method": "awq"},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            build_qwen_checkpoint(
                ckpt,
                model_type="qwen2",
                tie_word_embeddings=True,
                seed=77,
            )
            with self.assertRaisesRegex(ValueError, "exceeds the model context limit"):
                load_native_qwen_backend(ckpt, "cpu", capacity=256)

            with self.assertRaisesRegex(ValueError, "native CUDA"):
                load_native_qwen_backend(ckpt, "cpu", 16, cuda_graph=True)

            backend = load_native_qwen_backend(
                ckpt, "cpu", capacity=16, dtype=torch.float32
            )
            h = make_handle(0, "val")
            state = backend.create(h)

            # Empty batch is a safe no-op.
            self.assertEqual(backend.execute_batch([]), [])

            # Position mismatch raises BridgeError without mutating state.
            with self.assertRaises(BridgeError):
                backend.execute_batch([(WorkRow(h, 1, (3,), True, True), state)])
            self.assertEqual(backend.position(state), 0)

            # Capacity overflow raises BridgeError without mutating state.
            with self.assertRaises(BridgeError):
                backend.execute_batch(
                    [(WorkRow(h, 0, tuple(range(17)), True, True), state)]
                )
            self.assertEqual(backend.position(state), 0)

            # Invalid output rows must fail before any intermediate group writes KV.
            second = make_handle(1, "bad-output")
            other = backend.create(second)
            with self.assertRaisesRegex(BridgeError, "out of vocabulary"):
                backend.execute_batch(
                    [
                        (WorkRow(h, 0, (1, 2, 3), True, False), state),
                        (WorkRow(second, 0, (backend.vocab_size,), True, True), other),
                    ]
                )
            self.assertEqual((state.position, other.position), (0, 0))
            self.assertEqual(backend.attention.num_slots, 0)
            backend.release(second, other)

            # Duplicate active state raises BridgeError.
            with self.assertRaises(BridgeError):
                backend.execute_batch(
                    [
                        (WorkRow(h, 0, (1,), True, True), state),
                        (WorkRow(h, 0, (1,), True, True), state),
                    ]
                )
            self.assertEqual(backend.position(state), 0)

            backend.release(h, state)
            with self.assertRaises(BridgeError):
                backend.execute_batch([(WorkRow(h, 0, (1,), True, True), state)])


if __name__ == "__main__":
    unittest.main()
