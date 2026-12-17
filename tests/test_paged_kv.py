"""Page sharing, cancellation and bounded local attention against cold HF forwards."""

import tempfile
import unittest

from kaifra import KVCapacityError
from kaifra.runtime import KaifraEngine
from kaifra.scheduler import KaifraScheduler
from tests.model_fixtures import HAS_ML_STACK, devices_to_test


@unittest.skipUnless(HAS_ML_STACK, "requires torch, safetensors, and transformers")
class PagedKVTests(unittest.TestCase):
    def open(
        self,
        device,
        *,
        gemma=False,
        cache=True,
        share=False,
        prefill_budget="scheduled",
        budget=96,
        kv_bytes=None,
        metal=False,
    ):
        import torch
        from transformers import (
            Gemma3ForCausalLM,
            Gemma3TextConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
        )
        from kaifra.models import load_native_gemma_backend, load_native_qwen_backend

        dim = 32 if metal else 8
        common = dict(
            vocab_size=128,
            hidden_size=4 * dim,
            intermediate_size=64,
            num_hidden_layers=3 if metal else 2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=768,
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as tmp:
            torch.random.default_generator.manual_seed(68)
            if gemma:
                layers = ["sliding_attention", "full_attention"]
                if metal:
                    layers.append("sliding_attention")
                ref = Gemma3ForCausalLM(
                    Gemma3TextConfig(
                        **common,
                        head_dim=dim,
                        sliding_window=33,
                        layer_types=layers,
                    )
                ).eval()
                load = load_native_gemma_backend
            else:
                ref = Qwen2ForCausalLM(Qwen2Config(**common)).eval()
                load = load_native_qwen_backend
            ref.save_pretrained(tmp)
            backend = load(
                tmp,
                device,
                768,
                kv_layout="paged",
                attention_impl="metal" if metal else "auto",
                kv_cache_bytes=kv_bytes,
                prefix_cache=cache,
                share_prefill=share,
                **({} if gemma else {"penalty": 2.25}),
            )
        self.ref = ref.to(device)
        self.backend = backend
        self.scheduler = KaifraScheduler(
            backend,
            vocab_size=128,
            eos_ids={127},
            capacity=768,
            max_requests=4,
            token_budget=budget,
            prefill_budget=prefill_budget,
        )
        self.engine = self.enterContext(KaifraEngine(self.scheduler))
        self.histories = {}
        self.evaluated = 0

    def submit(self, name, ids, *, limit=6, reused=0):
        h = self.engine.submit_tokens(name, ids, max_tokens=limit)
        self.histories[h] = list(ids)
        self.assertEqual(self.scheduler.requests[name]["position"], reused)
        return h

    def step(self):
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        plan = self.scheduler.prepare()
        scores = []
        head = self.backend.model.get_output_embeddings()
        with (
            torch.inference_mode(),
            head.register_forward_hook(
                lambda mod, args, result: scores.extend(result.clone())
            ),
        ):
            self.scheduler.execute(plan)
            events = self.engine.finish_plan(plan)
            produced = {e.handle: e.token_ids for e in events if e.token_ids}
            handles = [
                r.handle for r in plan.rows if not r.prompt or r.last_prompt_chunk
            ]
            for h, actual in zip(handles, scores, strict=True):
                ids = torch.tensor([self.histories[h]], device=self.ref.device)
                expected = self.ref(ids, use_cache=False).logits[:, -1]
                torch.testing.assert_close(actual, expected[0], rtol=1e-4, atol=1e-4)
                penalty = self.backend.repetition_penalty
                if penalty:
                    expected = RepetitionPenaltyLogitsProcessor(penalty)(ids, expected)
                self.assertEqual(produced[h], (expected.argmax().item(),))
                self.histories[h].extend(produced[h])
                self.evaluated += 1

        # Count physical storages independently of the allocator's owner counters.
        physical = {}
        logical = 0
        for table in self.backend.attention.tables.values():
            for blocks in table.values():
                for page in blocks.values():
                    for layer in page.data:
                        physical[layer.data_ptr()] = layer.nbytes
                        logical += layer.nbytes
        metrics = self.backend.metrics()
        self.assertEqual(metrics["kv_pool_bytes"], sum(physical.values()))
        self.assertEqual(
            metrics["kv_shared_bytes_saved"], logical - sum(physical.values())
        )
        return events

    def finish(self):
        while self.engine.active_requests:
            self.step()
        self.engine.close()
        self.assertEqual(self.backend.metrics()["kv_pool_bytes"], 0)
        self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 0)
        self.assertEqual(self.backend.metrics()["kv_shared_bytes_saved"], 0)
        self.assertFalse(self.backend.attention.tables)

    def test_direct_metal_decode_after_fork_and_sliding_page_recycling(self):
        import torch

        if not torch.backends.mps.is_available() or not hasattr(
            torch.mps, "compile_shader"
        ):
            self.skipTest("requires MPS with torch.mps.compile_shader")
        for gemma in (False, True):
            for cache in (False, True):
                with self.subTest(gemma=gemma, cache=cache):
                    self.open(
                        "mps",
                        gemma=gemma,
                        metal=True,
                        cache=cache,
                        budget=144,
                        share=True,
                        kv_bytes=(3 << 20) + 1,
                    )
                    common = [4 + i % 80 for i in range(382)]
                    self.submit("a", common + [90], limit=12)
                    self.submit("b", common + [91], limit=12)
                    while not self.step():
                        pass
                    self.submit("c", common + [97], reused=len(common) if cache else 0)
                    self.submit("short", [20], limit=4)
                    self.step()
                    while self.engine.active_requests:
                        self.step()
                    self.submit("d", [8, 9] * 321, limit=3)
                    self.submit("e", [11, 15] * 129, limit=4)
                    metrics = self.backend.metrics()
                    self.assertEqual(metrics["kv_arena_bytes"], 3 << 20)
                    self.assertGreater(metrics["paged_direct_tokens_total"], 0)
                    self.assertGreater(metrics["kv_pages_copied_total"], 0)
                    self.finish()
                    self.assertEqual(self.backend.metrics()["kv_arena_bytes"], 0)

    def test_budget_reserves_through_last_write_and_releases_only_at_retirement(self):
        # Two layers, K and V, two heads, 128 positions, head_dim 8, FP32.
        page = 2 * 2 * 2 * 128 * 8 * 4
        self.open("cpu", cache=False, kv_bytes=2 * page)
        with self.assertRaisesRegex(ValueError, "requires 98304.*65536"):
            self.engine.submit_tokens("wide", [3] * 128, max_tokens=130)
        self.assertEqual(self.engine.active_requests, 0)
        h = self.submit("a", [3], limit=129)
        self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 2 * page)
        self.assertEqual(self.backend.metrics()["kv_pool_bytes"], 0)
        self.engine.cancel(h)
        with self.assertRaises(KVCapacityError):
            self.engine.submit_tokens("b", [4], max_tokens=1)
        self.assertEqual(self.step()[0].finish_reason, "cancelled")
        self.submit("b", [4] * 128, limit=1)
        self.submit("wide", [5], limit=1)
        self.finish()
        self.assertEqual(self.backend.metrics()["kv_pool_peak_bytes"], 2 * page)

    def test_budget_evicts_other_idle_pages_without_losing_the_selected_prefix(self):
        self.open("cpu", kv_bytes=65536)
        self.submit("a", [4] * 48, limit=1)
        self.submit("b", [3] * 48, limit=1)
        self.step()
        self.assertEqual(self.backend.metrics()["prefix_cache_entries"], 2)
        self.submit("long", [3] * 48 + [7] * 96, reused=48)
        metrics = self.backend.metrics()
        self.assertEqual(metrics["kv_cache_evictions_total"], 1)
        self.assertEqual(metrics["prefix_cache_entries"], 0)
        with self.assertRaises(KVCapacityError):
            self.engine.submit_tokens("next", [3] * 48, max_tokens=1)
        self.assertEqual(self.backend.metrics()["prefix_cache_lookups_total"], 3)
        self.finish()
        self.assertLessEqual(self.backend.metrics()["kv_pool_peak_bytes"], 65536)

    def test_sequential_documents_reuse_cached_slots_until_budget_is_needed(self):
        page = 32768
        self.open("cpu", kv_bytes=3 * page)
        prompts = {name: [1, 2] + [value] * 63 for value, name in enumerate("abcd", 3)}

        def run(name, reused):
            handle = self.submit(name, prompts[name], reused=reused, limit=2)
            while self.engine.active_requests:
                self.step()
            return self.histories[handle]

        original = {name: run(name, 2 if i else 0) for i, name in enumerate("abc")}
        self.assertEqual(self.backend.metrics()["prefix_cache_entries"], 3)
        self.assertEqual(run("a", 64), original["a"])
        run("d", 2)
        # Only b, the oldest idle document, should be displaced.
        self.assertEqual(run("c", 64), original["c"])
        self.assertEqual(run("a", 64), original["a"])
        self.assertEqual(run("b", 2), original["b"])
        stats = self.backend.metrics()
        self.assertEqual(stats["prefix_cache_hidden_hits_total"], 3)
        self.assertEqual(stats["kv_pool_peak_bytes"], 3 * page)
        self.assertEqual(stats["kv_cache_evictions_total"], 2)
        self.finish()

    def test_idle_and_active_forks_can_retain_the_same_full_prompt_page(self):
        page = 32768
        self.open("cpu", kv_bytes=3 * page)
        common = [4 + i % 85 for i in range(128)]
        for name, token, reused in (("a", 90, 0), ("b", 91, 128), ("a", 90, 128)):
            self.submit(name, common + [token], reused=reused, limit=1)
            while self.engine.active_requests:
                self.step()
        stats = self.backend.metrics()
        self.assertEqual(stats["prefix_cache_entries"], 2)
        self.assertEqual(stats["prefix_cache_hidden_hits_total"], 1)
        self.assertEqual(stats["kv_shared_bytes_saved"], page)
        self.assertEqual(stats["kv_pool_peak_bytes"], 3 * page)
        self.assertEqual(stats["kv_reserved_bytes"], 0)
        self.finish()

    def test_resident_documents_respect_slot_count_and_unbounded_default(self):
        for budget, retained in ((None, 1), (1 << 20, 4)):
            with self.subTest(budget=budget):
                self.open("cpu", kv_bytes=budget)
                for token in range(3, 10):
                    self.submit("req", [token] * 12, limit=1)
                    self.step()
                self.assertEqual(
                    self.backend.metrics()["prefix_cache_entries"], retained
                )
                self.submit("oldest", [3] * 12, limit=1)
                self.step()
                self.submit("newest", [9] * 12, reused=11 if budget else 0, limit=1)
                self.finish()

    def test_budget_counts_only_the_live_window_and_handles_shared_forks(self):
        # Six full-attention pages, two for the local span, one for rewinds.
        per_row = 9 * 16384
        self.open("cpu", gemma=True, share=True, kv_bytes=2 * per_row)
        shared = [4 + i % 57 for i in range(644)]
        self.submit("a", shared + [8])
        self.submit("b", shared + [9])
        self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 2 * per_row)
        self.finish()
        metrics = self.backend.metrics()
        self.assertLessEqual(metrics["kv_pool_peak_bytes"], 2 * per_row)
        self.assertGreater(metrics["kv_pages_copied_total"], 0)

    def test_budget_charges_shared_full_pages_once_until_the_last_owner_exits(self):
        page = 32768
        self.open("cpu", kv_bytes=4 * page)
        prefix = [5 + i % 75 for i in range(260)]
        a = self.submit("a", prefix + [96])
        while not self.step():
            pass
        self.submit("b", prefix + [97], reused=260)
        metrics = self.backend.metrics()
        self.assertEqual(metrics["kv_reserved_bytes"], 4 * page)
        self.assertEqual(metrics["kv_shared_reserved_bytes_saved"], 2 * page)
        # The unfinished third page still needs room to fork on each branch.
        with self.assertRaises(KVCapacityError):
            self.engine.submit_tokens("c", prefix + [98], max_tokens=6)
        self.assertEqual(metrics, self.backend.metrics())
        self.engine.cancel(a)
        self.step()
        self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 3 * page)
        self.submit("c", prefix + [98], reused=260)
        self.step()
        self.assertEqual(self.backend.metrics()["kv_pool_bytes"], 4 * page)
        self.finish()
        self.assertEqual(self.backend.metrics()["kv_pool_peak_bytes"], 4 * page)

    def test_shared_chunk_gives_back_only_durable_full_pages(self):
        page = 32768
        for cache in (False, True):
            with self.subTest(cache=cache):
                self.open("cpu", cache=cache, share=True, kv_bytes=6 * page, budget=128)
                prompt = [3 + i % 75 for i in range(260)]
                a = self.submit("a", prompt)
                self.submit("b", prompt)
                self.step()
                blocked = self.engine.admission_state
                with self.assertRaises(KVCapacityError):
                    self.submit("c", [101])
                self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 6 * page)
                self.step()
                self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 5 * page)
                self.assertNotEqual(self.engine.admission_state, blocked)
                self.submit("c", [101], limit=3)
                self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 6 * page)
                self.engine.cancel(a)
                self.step()
                self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 4 * page)
                self.finish()
                self.assertLessEqual(
                    self.backend.metrics()["kv_pool_peak_bytes"], 6 * page
                )

    def test_a_future_sliding_eviction_cannot_fund_another_request(self):
        # Each row reserves 6 global and 3 local pages. They share 5 global
        # and 2 retained local pages, but only one of those local pages
        # survives if the second row is allowed to decode 120 tokens.
        page = 16384
        self.open("cpu", gemma=True, kv_bytes=11 * page)
        shared = [5 + i % 75 for i in range(643)]
        self.submit("a", shared + [96])
        while not self.step():
            pass
        with self.assertRaises(KVCapacityError):
            self.engine.submit_tokens("b", shared + [97], max_tokens=120)
        self.submit("b", shared + [97], reused=643)
        self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 11 * page)
        self.finish()
        self.assertLessEqual(self.backend.metrics()["kv_pool_peak_bytes"], 11 * page)

    def test_shared_local_page_savings_exclude_the_owner_that_will_slide(self):
        page = 16384
        self.open(
            "cpu", gemma=True, share=True, cache=False, budget=384, kv_bytes=18 * page
        )
        prompt = [5 + i % 75 for i in range(256)]
        self.submit("long", prompt, limit=80)
        a = self.submit("a", prompt, limit=20)
        self.submit("b", prompt, limit=30)
        self.step()
        self.step()
        # Both global pages survive in all three rows. Only the two short
        # rows retain the latest local page through their last write.
        self.assertEqual(
            self.backend.metrics()["kv_shared_reserved_bytes_saved"], 5 * page
        )
        self.assertEqual(self.backend.metrics()["kv_reserved_bytes"], 13 * page)
        with self.assertRaises(KVCapacityError):
            self.submit("wide", [101] * 257)
        self.submit("short", [101] * 140)
        self.engine.cancel(a)
        self.step()
        self.assertEqual(
            self.backend.metrics()["kv_shared_reserved_bytes_saved"], 2 * page
        )
        self.finish()
        self.assertLessEqual(self.backend.metrics()["kv_pool_peak_bytes"], 18 * page)

    def test_computed_budget_keeps_decode_and_short_prompt_separate(self):
        self.open(
            "cpu",
            gemma=True,
            cache=False,
            share=True,
            prefill_budget="computed",
            budget=16,
        )
        self.submit("decoding", [42])
        self.step()
        short = self.submit("short", list(range(9)))
        long = self.submit("long", list(range(25)))
        other = self.submit("other", [44] * 20)

        # Count all forwards in each step, including the decoder and any
        # final prompt chunks that run separately to produce logits.
        widths = []
        embedding = self.backend.model.base_model.embed_tokens
        with embedding.register_forward_pre_hook(
            lambda mod, args: widths.append(args[0].numel())
        ):
            self.step()
            self.assertEqual(sum(widths), 14)
            self.assertEqual(self.scheduler.progress(short)[2], 8)
            self.assertEqual(self.scheduler.progress(long)[2], 8)
            self.assertEqual(self.scheduler.progress(other)[2], 5)
            while self.engine.active_requests:
                widths.clear()
                self.step()
                self.assertLessEqual(sum(widths), 16)
        self.finish()

    def test_cancel_shared_leader_after_final_prefill_before_commit(self):
        for device in devices_to_test():
            for mode, intermediate_steps in (("scheduled", 4), ("computed", 1)):
                with self.subTest(device=device, mode=mode):
                    self._cancel_shared_leader(device, mode, intermediate_steps)

    def _cancel_shared_leader(self, device, mode, intermediate_steps):
        self.open(device, gemma=True, share=True, budget=192, prefill_budget=mode)
        prompt = [5 + i % 65 for i in range(288)]
        a, b, c = [self.submit(name, prompt) for name in "abc"]
        for _ in range(intermediate_steps):
            self.assertEqual(self.step(), [])
        plan = self.scheduler.prepare()
        self.assertTrue(all(row.last_prompt_chunk for row in plan.rows))
        self.scheduler.execute(plan)
        self.engine.cancel(a)
        first = {ev.handle: ev for ev in self.engine.finish_plan(plan)}
        self.assertEqual(first[a].finish_reason, "cancelled")
        self.assertEqual(first[a].token_ids, ())
        self.assertEqual(first[b].token_ids, first[c].token_ids)
        for h in (b, c):
            self.histories[h].extend(first[h].token_ids)
        metrics = self.backend.metrics()
        self.assertEqual(metrics["prefill_shared_tokens_total"], 2 * len(prompt))
        self.assertEqual(metrics["kv_shared_bytes_saved"], metrics["kv_pool_bytes"])
        self.assertEqual(metrics["prefix_cache_entries"], 0)
        self.step()
        self.assertGreater(self.backend.metrics()["kv_pages_copied_total"], 0)
        while self.engine.active_requests:
            self.step()
        self.assertEqual(self.backend.metrics()["prefix_cache_entries"], 2)
        replay = self.submit("a", prompt, reused=len(prompt) - 1)
        self.finish()
        self.assertEqual(self.histories[replay], self.histories[b])
        self.assertEqual(self.backend.metrics()["prefix_cache_hidden_hits_total"], 1)

    def test_partial_page_fork_and_replay_survive_parent_cancellation(self):
        for device in devices_to_test():
            for gemma in (False, True):
                with self.subTest(device=device, gemma=gemma):
                    self.open(device, gemma=gemma)
                    prefix = [2 + i % 79 for i in range(273)]
                    original = prefix + [86, 87, 88]
                    parent = self.submit("a", original, limit=12)
                    while not self.step():
                        pass
                    child = prefix + [89, 90, 91]
                    self.submit("b", child, reused=len(prefix))
                    self.submit("c", original, reused=len(original) - 1)
                    self.step()
                    self.assertGreater(
                        self.backend.metrics()["kv_pages_copied_total"], 0
                    )
                    self.assertGreater(
                        self.backend.metrics()["kv_shared_bytes_saved"], 0
                    )
                    self.assertEqual(
                        self.backend.metrics()["prefix_cache_live_hits_total"], 2
                    )
                    self.assertEqual(
                        self.backend.metrics()["prefix_cache_hidden_hits_total"], 1
                    )
                    self.engine.cancel(parent)
                    self.step()
                    self.submit("a", prefix + [93, 94], reused=len(prefix))
                    while self.engine.active_requests:
                        self.step()
                    self.submit("again", child, reused=len(child) - 1)
                    self.finish()
                    self.assertGreater(self.evaluated, 8)

    def test_intermediate_prefill_can_be_borrowed_before_first_token(self):
        self.open("cpu", budget=128)
        prefix = [2 + i % 106 for i in range(256)]
        a = self.submit("a", prefix + [50, 51])
        self.assertEqual(self.step(), [])
        self.submit("b", prefix + [52], reused=128)
        self.engine.cancel(a)
        self.step()
        self.assertEqual(self.backend.metrics()["prefix_cache_live_tokens_total"], 128)
        self.finish()

    def test_cancelled_or_uncommitted_rows_never_supply_a_prefix(self):
        self.open("cpu", budget=128)
        ids = [5, 6, 7] * 90
        a = self.submit("a", ids)
        self.step()
        plan = self.scheduler.prepare()
        self.scheduler.execute(plan)
        b = self.submit("b", ids)
        self.engine.cancel(a)
        self.engine.finish_plan(plan)
        self.step()
        self.engine.cancel(b)
        self.submit("c", ids)
        self.assertEqual(self.backend.metrics()["prefix_cache_live_hits_total"], 0)
        self.finish()

    def test_shared_intermediate_chunk_is_only_copied_at_divergence(self):
        self.open("cpu", cache=False, share=True, budget=128)
        prefix = [3 + i % 48 for i in range(200)]
        self.submit("a", prefix + [11])
        self.submit("b", prefix + [12])
        self.step()
        self.step()
        metrics = self.backend.metrics()
        self.assertEqual(metrics["prefill_shared_tokens_total"], 128)
        self.assertEqual(metrics["kv_pages_copied_total"], 0)
        self.assertEqual(metrics["kv_pool_bytes"], metrics["kv_shared_bytes_saved"])
        self.finish()
        self.assertEqual(self.backend.metrics()["kv_pool_bytes"], 0)
        self.assertGreater(self.backend.metrics()["kv_pages_copied_total"], 0)

    def test_old_sliding_pages_do_not_return_a_false_prefix_hit(self):
        self.open("cpu", gemma=True, budget=144)
        source = [4 + i % 50 for i in range(644)]
        self.submit("long", source, limit=12)
        while not self.step():
            pass
        # Rewinding well behind the preserved window must start from scratch.
        self.submit("old", source[:100] + [98])
        self.submit("recent", source[:616] + [108], reused=616)
        self.finish()
