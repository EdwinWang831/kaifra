"""Metal kernels compared to the normal PyTorch path on the same Apple GPU."""

import tempfile
import unittest

from tests.model_fixtures import HAS_ML_STACK


@unittest.skipUnless(HAS_ML_STACK, "requires the native model dependencies")
class MetalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.backends.mps.is_available() or not hasattr(
            torch.mps, "compile_shader"
        ):
            raise unittest.SkipTest("requires MPS with torch.mps.compile_shader")

    def test_packed_projection_offsets_and_gemma_normalization(self):
        import torch
        from kaifra.models.gemma import _GemmaNorm
        from kaifra.models.metal import MetalKernels
        from kaifra.models.rotary import RotaryEmbedding, apply_rotary_pos_emb

        rng = torch.Generator().manual_seed(684)
        with torch.inference_mode():
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                kernels = MetalKernels(dtype)
                for heads, kv_heads, dim in [(9, 3, 64), (4, 1, 256), (4, 2, 12)]:
                    tables = RotaryEmbedding(
                        dim,
                        512,
                        10000,
                        initial_len=512,
                        device=torch.device("cpu"),
                        dtype=dtype,
                    ).to("mps")
                    for size in (1, 4, 137):
                        with self.subTest(dtype=dtype, dim=dim, size=size):
                            packed = torch.randn(
                                size + 2,
                                heads + 2 * kv_heads,
                                dim,
                                generator=rng,
                                dtype=dtype,
                            ).to("mps")
                            q, k, _ = packed[1:-1].split((heads, kv_heads, kv_heads), 1)
                            positions = torch.arange(101, 101 + size, device="mps")
                            cos, sin = tables(positions, 100 + size)
                            expected = apply_rotary_pos_emb(q, k, cos, sin)
                            actual = kernels.rotary(q, k, cos, sin)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

                            hidden = torch.randn(
                                size, 640, generator=rng, dtype=dtype
                            ).to("mps")
                            for x in (q, k, hidden):
                                offset = torch.randn(
                                    x.size(-1), generator=rng, dtype=dtype
                                ).to("mps")
                                norm = _GemmaNorm(offset, 1e-6)
                                ref = norm(x)
                                norm.metal = kernels
                                torch.testing.assert_close(norm(x), ref, rtol=0, atol=0)

    def test_gemma_key_norm_matches_before_and_after_shared_prefill(self):
        import torch
        from kaifra.models.gemma import _GemmaNorm
        from kaifra.models.metal import MetalKernels

        # A few large key channels expose an MPS reduction that depends on
        # whether four identical chunks are packed or only one is projected.
        rng = torch.Generator().manual_seed(1)
        keys = torch.randn(64, 1, 256, generator=rng)
        keys *= torch.randn(1, 1, 256, generator=rng).exp()
        keys = keys.to("mps", torch.bfloat16)
        offset = torch.randn(256, generator=rng).to("mps", torch.bfloat16)
        norm = _GemmaNorm(offset, 1e-6)
        for metal in (None, MetalKernels(torch.bfloat16)):
            with self.subTest(metal=metal is not None):
                norm.metal = metal
                packed = norm(keys.repeat(4, 1, 1))
                shared = norm(keys, unshared_tokens=256).repeat(4, 1, 1)
                torch.testing.assert_close(packed, shared, rtol=0, atol=0)

    def test_batched_matvec_tracks_independent_linear_projections(self):
        import torch
        import torch.nn.functional as F

        from kaifra.models.metal import MetalMatvec

        rng = torch.Generator().manual_seed(1205)
        with torch.inference_mode():
            matvec = MetalMatvec()
            for width, out in ((576, 960), (1536, 576), (1024, 257), (2816, 768)):
                weight = torch.randn(
                    out, width, generator=rng, dtype=torch.bfloat16
                ).to("mps")
                for n in (2, 3, 4):
                    with self.subTest(rows=n, width=width):
                        x = torch.randn(
                            n + 1, width, generator=rng, dtype=torch.bfloat16
                        ).to("mps")[1:]
                        expected = torch.cat(
                            [F.linear(row, weight) for row in x.split(1)]
                        )
                        actual = matvec(x, weight)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_ragged_decode_cancellation_reordering_and_seeded_sampling(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from kaifra.models import load_native_llama_backend
        from kaifra.runtime import KaifraEngine
        from kaifra.scheduler import KaifraScheduler

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(91)
            cfg = LlamaConfig(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                num_hidden_layers=2,
                max_position_embeddings=512,
            )
            LlamaForCausalLM(cfg).eval().save_pretrained(tmp)
            results = []
            for enabled in (False, True):
                backend = load_native_llama_backend(
                    tmp,
                    "mps",
                    512,
                    dtype="bfloat16",
                    penalty=1.85,
                    attention_impl="metal",
                    kv_layout="paged",
                    kv_cache_bytes=4 << 20,
                    prefix_cache=True,
                )
                if enabled:
                    backend.enable_metal()
                bridge = KaifraScheduler(
                    backend,
                    vocab_size=128,
                    eos_ids={127},
                    capacity=512,
                    max_requests=4,
                    token_budget=384,
                )
                with KaifraEngine(bridge) as engine:

                    def add(index, length, limit):
                        return engine.submit_tokens(
                            str(index),
                            [index + 4] * length,
                            max_tokens=limit,
                            temperature=0.8,
                            top_k=12,
                            seed=index,
                            stream=False,
                        )

                    add(0, 3, 1)
                    add(1, 130, 8)
                    add(2, 12, 7)
                    cancelled = add(3, 71, 8)
                    events = engine.step()
                    add(4, 9, 6)
                    events.extend(engine.step())
                    plan = bridge.prepare()
                    bridge.execute(plan)
                    engine.cancel(cancelled)
                    events.extend(engine.finish_plan(plan))
                    events.extend(engine.drain())
                    self.assertEqual(
                        next(e for e in events if e.handle == cancelled).finish_reason,
                        "cancelled",
                    )
                    results.append(
                        [
                            (e.handle.request_id, e.token_ids, e.finish_reason)
                            for e in events
                        ]
                    )
                    if enabled:
                        self.assertGreaterEqual(
                            backend.metrics()["metal_matvec_tokens_total"], 7
                        )
                    # Preserve the last cold prefill width after a small edit,
                    # without giving up exact hidden-state replays.
                    doc = [23] * 483
                    first = engine.generate([doc], max_tokens=1)[0]
                    engine.submit_tokens("edit", [*doc[:-1], 24], max_tokens=1)
                    self.assertEqual(bridge.requests["edit"]["position"], 384)
                    list(engine.drain())
                    before = backend.metrics()["prefix_cache_hidden_hits_total"]
                    again = engine.generate([doc], max_tokens=1)[0]
                    self.assertEqual(first.token_ids, again.token_ids)
                    self.assertEqual(
                        backend.metrics()["prefix_cache_hidden_hits_total"], before + 1
                    )
                self.assertEqual(backend.metrics()["kv_reserved_bytes"], 0)
            self.assertEqual(results[0], results[1])

    def test_direct_decode_ragged_offsets_permuted_units_and_kv_append(self):
        import torch
        import torch.nn.functional as F
        from kaifra.models.metal import MetalPagedDecode

        rng = torch.Generator().manual_seed(82)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for heads, kv_heads, dim, size in (
                (4, 2, 32, 43),
                (9, 3, 64, 128),
                (4, 4, 128, 128),
                (4, 1, 256, 128),
            ):
                with self.subTest(dtype=dtype, dim=dim), torch.inference_mode():
                    # Keep a nonzero storage offset and the original V row stride.
                    packed = torch.randn(
                        5, heads + 2 * kv_heads, dim, generator=rng, dtype=dtype
                    ).to("mps")
                    q, k, v = packed[1:-1].split((heads, kv_heads, kv_heads), dim=1)
                    lengths = [(0, 1), (size - 1, size + 2), (3, 4 * size - 3)]
                    arena = torch.randn(
                        24, 2, kv_heads, size, dim, generator=rng, dtype=dtype
                    )
                    units = torch.randperm(len(arena), generator=rng).reshape(3, 8)
                    table = torch.cat((torch.tensor(lengths), units), dim=1)
                    device_arena = arena.to("mps")
                    scale = 0.075
                    kernel = MetalPagedDecode(dtype, dim, size, scale)
                    actual = kernel(
                        q,
                        k,
                        v,
                        device_arena,
                        table.to("mps", dtype=torch.int32),
                        1,
                        2,
                        max(length for _, length in lengths),
                    ).cpu()
                    for row, (offset, length) in enumerate(lengths):
                        index, pos = divmod(offset + length - 1, size)
                        pages = units[row, 1::2]
                        arena[pages[index], 0, :, pos] = k[row].cpu()
                        arena[pages[index], 1, :, pos] = v[row].cpu()
                        keys, values = torch.cat(list(arena[pages]), dim=2)[
                            :, :, offset : offset + length
                        ].double()
                        expected = F.scaled_dot_product_attention(
                            q[row]
                            .cpu()
                            .double()
                            .view(kv_heads, heads // kv_heads, dim),
                            keys,
                            values,
                            scale=scale,
                        ).reshape(heads, dim)
                        torch.testing.assert_close(
                            actual[row],
                            expected.to(dtype),
                            rtol=2e-5 if dtype == torch.float32 else 1e-2,
                            atol=3e-6 if dtype == torch.float32 else 1e-3,
                        )
                    # Also check padding and layers that were never addressed.
                    torch.testing.assert_close(
                        device_arena.cpu(), arena, rtol=0, atol=0
                    )

    def test_paged_bfloat16_probabilities_match_eager_across_tile_boundaries(self):
        import torch
        from kaifra.models.metal import MetalPagedDecode
        from kaifra.models.ops import eager_attention

        rng = torch.Generator().manual_seed(107)

        def data(*shape):
            # Small dyadic values keep the score and value reductions exact.
            x = torch.randint(-8, 9, shape, generator=rng).float() / 16
            return x.to("mps", dtype=torch.bfloat16)

        with torch.inference_mode():
            kernel = MetalPagedDecode(torch.bfloat16, 64, 128, None, round_probs=True)
            q, k, v = data(2, 15, 64).split((9, 3, 3), dim=1)
            arena = data(6, 2, 3, 128, 64)
            for n in (1, 23, 32, 33, 64, 65, 127, 128, 129, 260):
                with self.subTest(length=n):
                    table = torch.tensor(
                        [[0, n, 3, 1, 2], [0, n, 4, 0, 5]],
                        dtype=torch.int32,
                        device="mps",
                    )
                    actual = kernel(q, k, v, arena, table, 0, 1, n)
                    keys, values = (
                        arena[table[:, 2:].long()]
                        .permute(2, 0, 3, 1, 4, 5)
                        .flatten(3, 4)[:, :, :, :n]
                    )
                    torch.testing.assert_close(keys[:, :, -1], k, rtol=0, atol=0)
                    torch.testing.assert_close(values[:, :, -1], v, rtol=0, atol=0)
                    expected = eager_attention(
                        q.unsqueeze(2), keys, values, enable_gqa=True
                    )
                    torch.testing.assert_close(
                        actual, expected.squeeze(2), rtol=0, atol=0
                    )
