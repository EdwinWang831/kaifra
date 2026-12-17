"""Unit tests for batched SchedulerBridge execution and backend selection."""

import json
import os
import sys
import unittest
from contextlib import contextmanager, nullcontext
from enum import IntEnum
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from kaifra.config import ServiceConfig
from kaifra.runtime import KaifraEngine
from kaifra.scheduler import BridgeError, SchedulerBridge, WorkRow
from kaifra.text import (
    CausalLMBackend,
    _collect_eos_ids,
    _parse_repetition_penalty,
    _resolve_execution_backend,
    open_text_service,
)
from tests.fakes import ScriptedBatchedBackend, ScriptedSerialBackend


class FakeSequenceStatus(IntEnum):
    WAITING = 0
    RUNNING = 1
    SWAPPED = 2
    FINISHED_STOPPED = 3
    FINISHED_LENGTH_CAPPED = 4
    FINISHED_ABORTED = 5


class FakeSequenceData:
    def __init__(self, ids):
        self.ids = [int(x) for x in ids]
        self.history_reads = 0

    def get_len(self):
        return len(self.ids)

    def get_last_token_id(self):
        return self.ids[-1]

    def get_token_ids(self):
        self.history_reads += 1
        return list(self.ids)


class FakeSequence:
    def __init__(
        self,
        seq_id,
        prompt_ids,
        _prompt_ids_dup,
        _extra,
        _block_size,
        request_id,
        _tag,
        params,
        _ts,
        _extra2,
    ):
        self.seq_id = seq_id
        self.data = FakeSequenceData(prompt_ids)
        self.prompt_length = len(self.data.ids)
        self.request_id = request_id
        self.params = params
        self.status = FakeSequenceStatus.WAITING
        self.num_cached_tokens = 0


class FakeBlockManager:
    def __init__(self, block_count):
        self.block_count = block_count
        self.allocated = 1

    def get_num_free_blocks(self):
        return self.block_count - self.allocated


class FakePool:
    def __init__(self):
        self.released = []

    def release(self, metadata):
        self.released.append(metadata)


class FakeArray:
    def __init__(self, size=0):
        self.size = size


class FakeNativeScheduler:
    def __init__(
        self,
        block_size,
        blocks,
        _unused1,
        eos_id,
        _group,
        config,
        *_rest,
    ):
        self.block_size = block_size
        self.blocks = blocks
        self.eos_id = eos_id
        self.config = config
        self.seqs = []

    def add_sequence(self, seq):
        self.seqs.append(seq)

    def abort_sequence(self, request_ids):
        targets = set(request_ids)
        for seq in self.seqs:
            if seq.request_id in targets:
                seq.status = FakeSequenceStatus.FINISHED_ABORTED

    def free_seq(self, seq):
        if seq in self.seqs:
            self.seqs.remove(seq)

    def has_unfinished_seqs(self):
        return any(
            seq.status
            in (
                FakeSequenceStatus.WAITING,
                FakeSequenceStatus.RUNNING,
                FakeSequenceStatus.SWAPPED,
            )
            for seq in self.seqs
        )

    def schedule(self, _pool):
        budget = self.config.max_num_batched_tokens
        metadata = []
        scheduled = []
        for seq in self.seqs:
            if len(scheduled) >= self.config.max_num_seqs or budget <= 0:
                break
            if seq.status not in (
                FakeSequenceStatus.WAITING,
                FakeSequenceStatus.RUNNING,
            ):
                continue
            if seq.num_cached_tokens < seq.prompt_length:
                remaining = seq.prompt_length - seq.num_cached_tokens
                take = min(remaining, budget)
                is_prompt = True
                is_last = seq.num_cached_tokens + take == seq.prompt_length
            else:
                take = 1
                is_prompt = False
                is_last = False
            seq.status = FakeSequenceStatus.RUNNING
            budget -= take
            metadata.append(
                SimpleNamespace(
                    request_id=seq.request_id,
                    seqlen_q=take,
                    seqlen_k=seq.num_cached_tokens + take,
                    is_prompt=is_prompt,
                    is_last_prompt_chunk=is_last,
                )
            )
            scheduled.append(seq)
        output = SimpleNamespace(
            scheduled_seqs=scheduled,
            pairs=list(zip(metadata, scheduled, strict=True)),
            clone_states=FakeArray(0),
            clone_blocks=FakeArray(0),
            zero_states=FakeArray(0),
        )
        return metadata, output

    def process_outputs(self, native_output, _accepted, tokens, _extra):
        pushed = []
        for (meta, seq), token in zip(native_output.pairs, tokens, strict=True):
            if seq.status == FakeSequenceStatus.FINISHED_ABORTED:
                pushed.append(0)
                continue
            seq.num_cached_tokens += meta.seqlen_q
            if meta.is_prompt and not meta.is_last_prompt_chunk:
                pushed.append(0)
                continue
            token_int = int(token)
            seq.data.ids.append(token_int)
            pushed.append(1)
            generated = len(seq.data.ids) - seq.prompt_length
            if token_int == self.eos_id:
                seq.status = FakeSequenceStatus.FINISHED_STOPPED
            elif generated >= seq.params.max_tokens:
                seq.status = FakeSequenceStatus.FINISHED_LENGTH_CAPPED
        return None, pushed


class FakeCore:
    SequenceStatus = FakeSequenceStatus
    Sequence = FakeSequence
    BlockManager = FakeBlockManager
    SequenceMetadataPool = FakePool
    Scheduler = FakeNativeScheduler


class FakeTorch:
    int32 = "int32"

    @staticmethod
    def empty(n, dtype=None, device=None):
        return [0] * n

    @staticmethod
    def tensor(values, dtype=None, device=None):
        return list(values)


class FakeGroup:
    @staticmethod
    def size():
        return 1


def fake_sampling(**kwargs):
    return SimpleNamespace(**kwargs)


class BatchedBridgeTests(unittest.TestCase):
    def setUp(self):
        env_patch = patch.dict(os.environ, {"DEEPINFER_USE_NEXTN_DECODE": "0"})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def make_bridge(
        self,
        backend,
        *,
        vocab_size=100,
        eos_ids=(99,),
        capacity=128,
        max_requests=4,
        token_budget=32,
    ):
        return SchedulerBridge(
            FakeCore,
            FakeTorch,
            FakeGroup(),
            fake_sampling,
            backend,
            vocab_size=vocab_size,
            eos_ids=eos_ids,
            capacity=capacity,
            max_requests=max_requests,
            token_budget=token_budget,
        )

    def test_chunked_and_waiting_requests_read_full_history_only_at_retirement(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend, token_budget=16)
        with KaifraEngine(bridge) as engine:
            prompt = list(range(67))
            first = engine.submit_tokens("first", prompt, max_tokens=4)
            second = engine.submit_tokens("second", [7, 8], max_tokens=2)
            data = [entry["seq"].data for entry in bridge.requests.values()]
            self.assertEqual(engine.step(), [])
            self.assertEqual([d.history_reads for d in data], [0, 0])
            events = list(engine.drain())
            self.assertEqual([d.history_reads for d in data], [1, 1])
            for handle, expected in ((first, [10] * 4), (second, [11] * 2)):
                self.assertEqual(
                    [
                        t
                        for event in events
                        if event.handle == handle
                        for t in event.token_ids
                    ],
                    expected,
                )
            self.assertEqual(
                [
                    t
                    for batch in backend.batch_calls
                    for row, _ in batch
                    if row.handle == first and row.prompt
                    for t in row.token_ids
                ],
                prompt,
            )

    def test_decode_and_secondary_eos_follow_native_commits(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend, eos_ids=(98, 99))
        process = bridge.native.process_outputs
        committed = iter((17, 99))

        def commit(output, accepted, predictions, extra):
            self.assertEqual(predictions, [10])
            return process(output, accepted, [next(committed)], extra)

        with (
            KaifraEngine(bridge) as engine,
            patch.object(bridge.native, "process_outputs", commit),
        ):
            engine.submit_tokens("committed", [1, 2], max_tokens=4)
            events = list(engine.drain())
            self.assertEqual([e.token_ids for e in events], [(17,), (99,)])
            self.assertEqual(backend.batch_calls[1][0][0].token_ids, (17,))
            self.assertEqual(events[-1].finish_reason, "stop")

    def test_native_commit_length_mismatch_poisons_before_publication(self):
        bridge = self.make_bridge(ScriptedBatchedBackend())
        with KaifraEngine(bridge) as engine:
            engine.submit_tokens("mismatch", [1], max_tokens=2)
            with (
                patch.object(
                    bridge.native, "process_outputs", return_value=(None, [1])
                ),
                self.assertRaisesRegex(BridgeError, "native publication count"),
            ):
                engine.step()
            self.assertTrue(bridge.poisoned)

    def test_decode_rejects_more_than_one_unprocessed_native_token(self):
        bridge = self.make_bridge(ScriptedBatchedBackend())
        with KaifraEngine(bridge) as engine:
            engine.submit_tokens("extra", [1], max_tokens=3)
            engine.step()
            bridge.requests["extra"]["seq"].data.ids.append(5)
            with self.assertRaisesRegex(BridgeError, "native token/position"):
                engine.step()
            self.assertTrue(bridge.poisoned)

    def test_retirement_detects_native_prompt_rewrite_after_cancellation(self):
        bridge = self.make_bridge(ScriptedBatchedBackend())
        with KaifraEngine(bridge) as engine:
            handle = engine.submit_tokens("cancel", [1, 2], max_tokens=2)
            engine.step()
            bridge.requests["cancel"]["seq"].data.ids[0] = 3
            engine.cancel(handle)
            with self.assertRaisesRegex(BridgeError, "native prompt prefix"):
                engine.step()
            self.assertTrue(bridge.poisoned)

    def test_multi_row_batch_calls_execute_batch_once_per_step(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend, max_requests=4, token_budget=32)
        h0 = bridge.add("r0", [1, 2], max_tokens=3)
        h1 = bridge.add("r1", [3, 4, 5], max_tokens=2)
        h2 = bridge.add("r2", [6], max_tokens=3)

        plan1 = bridge.step()
        self.assertEqual(len(plan1.rows), 3)
        self.assertEqual(len(backend.batch_calls), 1)
        self.assertEqual(len(backend.batch_calls[0]), 3)
        self.assertEqual(backend.advance_calls, [])

        plan2 = bridge.step()
        self.assertEqual(len(plan2.rows), 3)
        self.assertEqual(len(backend.batch_calls), 2)
        self.assertEqual(len(backend.batch_calls[1]), 3)

        bridge.drain()
        self.assertEqual(len(backend.batch_calls), 3)
        self.assertEqual(bridge.completed[h0]["token_ids"], [10, 10, 10])
        self.assertEqual(bridge.completed[h1]["token_ids"], [11, 11])
        self.assertEqual(bridge.completed[h2]["token_ids"], [12, 12, 12])
        bridge.close()
        self.assertEqual(set(backend.released), {h0, h1, h2})

    def test_mixed_intermediate_last_chunk_and_decode_in_single_batch(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend, max_requests=4, token_budget=8)
        # Step 1: advance r_decode through its short prompt so it is decoding next.
        h_dec = bridge.add("r_decode", [1, 2], max_tokens=3)
        bridge.step()
        self.assertEqual(len(backend.batch_calls), 1)

        # Step 2: add a short prompt (last chunk) and a long prompt (intermediate chunk).
        h_last = bridge.add("r_last", [3, 4, 5], max_tokens=2)
        h_mid = bridge.add("r_mid", [10, 11, 12, 13, 14, 15, 16, 17], max_tokens=2)

        plan = bridge.prepare()
        self.assertEqual(len(plan.rows), 3)
        row_dec, row_last, row_mid = plan.rows
        self.assertFalse(row_dec.prompt)
        self.assertTrue(row_last.prompt and row_last.last_prompt_chunk)
        self.assertTrue(row_mid.prompt and not row_mid.last_prompt_chunk)

        bridge.execute(plan)
        self.assertEqual(len(backend.batch_calls), 2)
        self.assertEqual([r.handle for r, _ in backend.batch_calls[1]], [h_dec, h_last, h_mid])
        # Intermediate prompt chunk returned None -> converted to 0 for DeepInfer.
        self.assertEqual(plan.predictions, (10, 11, 0))
        pushed = bridge.complete(plan)
        self.assertEqual(pushed, [1, 1, 0])

        bridge.drain()
        self.assertEqual(bridge.completed[h_dec]["token_ids"], [10, 10, 10])
        self.assertEqual(bridge.completed[h_last]["token_ids"], [11, 11])
        self.assertEqual(bridge.completed[h_mid]["token_ids"], [12, 12])
        bridge.close()

    def test_cancelled_row_excluded_from_execute_batch_while_active_succeeds(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend, max_requests=4, token_budget=32)
        h_cancel = bridge.add("r_cancel", [1, 2], max_tokens=2)
        h_active = bridge.add("r_active", [3, 4], max_tokens=2)

        plan = bridge.prepare()
        bridge.cancel(h_cancel)
        bridge.execute(plan)

        self.assertEqual(len(backend.batch_calls), 1)
        self.assertEqual([row.handle for row, _ in backend.batch_calls[0]], [h_active])
        self.assertEqual(plan.predictions, (0, 11))
        pushed = bridge.complete(plan)
        self.assertEqual(pushed, [0, 1])
        self.assertTrue(bridge.completed[h_cancel]["cancelled"])
        self.assertEqual(bridge.completed[h_cancel]["token_ids"], [])
        self.assertIn(h_cancel, backend.released)

        bridge.drain()
        self.assertEqual(bridge.completed[h_active]["token_ids"], [11, 11])
        bridge.close()

    def test_all_rows_cancelled_skips_execute_batch(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend, max_requests=4, token_budget=32)
        h0 = bridge.add("r0", [1, 2], max_tokens=2)
        h1 = bridge.add("r1", [3, 4], max_tokens=2)

        plan = bridge.prepare()
        bridge.cancel(h0)
        bridge.cancel(h1)
        bridge.execute(plan)

        self.assertEqual(backend.batch_calls, [])
        self.assertTrue(plan.executed)
        self.assertEqual(plan.predictions, (0, 0))
        pushed = bridge.complete(plan)
        self.assertEqual(pushed, [0, 0])
        self.assertEqual(set(backend.released), {h0, h1})
        bridge.close()

    def test_bad_batch_return_length_poisons_bridge(self):
        for name, bad_result in (
            ("too_short", [10]),
            ("too_long", [10, 11, 12]),
            ("none", None),
            ("dict", {0: 10, 1: 11}),
            ("string", "12"),
        ):
            with self.subTest(case=name):
                def handler(items, result=bad_result):
                    for row, state in items:
                        state.position += len(row.token_ids)
                    return result

                bridge = self.make_bridge(ScriptedBatchedBackend(handler))
                bridge.add("r0", [1], max_tokens=2)
                bridge.add("r1", [2], max_tokens=2)
                plan = bridge.prepare()
                with self.assertRaises(BridgeError):
                    bridge.execute(plan)
                self.assertTrue(bridge.poisoned)
                self.assertFalse(plan.executed)
                with self.assertRaises(BridgeError):
                    bridge.prepare()

    def test_invalid_token_id_poisons_bridge(self):
        for name, bad_token in (
            ("none_on_last_prompt", None),
            ("negative", -1),
            ("oob_vocab", 100),
            ("bool_true", True),
            ("bool_false", False),
            ("float", 5.0),
            ("str", "5"),
        ):
            with self.subTest(case=name):
                def handler(items, token=bad_token):
                    for row, state in items:
                        state.position += len(row.token_ids)
                    return [token for _ in items]

                bridge = self.make_bridge(ScriptedBatchedBackend(handler), vocab_size=100)
                bridge.add("r0", [1, 2], max_tokens=2)
                plan = bridge.prepare()
                with self.assertRaisesRegex(BridgeError, "invalid backend token"):
                    bridge.execute(plan)
                self.assertTrue(bridge.poisoned)
                self.assertFalse(plan.executed)

        # Also verify None on a decode row poisons the bridge.
        step = {"n": 0}

        def decode_none(items):
            step["n"] += 1
            for row, state in items:
                state.position += len(row.token_ids)
            return [10] if step["n"] == 1 else [None]

        bridge = self.make_bridge(ScriptedBatchedBackend(decode_none), vocab_size=100)
        bridge.add("r0", [1], max_tokens=2)
        bridge.step()
        plan = bridge.prepare()
        self.assertFalse(plan.rows[0].prompt)
        with self.assertRaisesRegex(BridgeError, "invalid backend token"):
            bridge.execute(plan)
        self.assertTrue(bridge.poisoned)

    def test_position_mismatch_poisons_bridge(self):
        for delta in (0, -1, 1):
            with self.subTest(delta=delta):
                def handler(items, offset=delta):
                    tokens = []
                    for i, (row, state) in enumerate(items):
                        if i == 0:
                            state.position += len(row.token_ids)
                        else:
                            state.position += (
                                0 if offset == 0 else len(row.token_ids) + offset
                            )
                        tokens.append(10 + i)
                    return tokens

                bridge = self.make_bridge(ScriptedBatchedBackend(handler))
                bridge.add("r0", [1, 2], max_tokens=2)
                bridge.add("r1", [3, 4], max_tokens=2)
                plan = bridge.prepare()
                with self.assertRaisesRegex(
                    BridgeError, "backend failed to advance exactly the planned rows"
                ):
                    bridge.execute(plan)
                self.assertTrue(bridge.poisoned)
                self.assertFalse(plan.executed)

    def test_backend_exception_poisons_bridge(self):
        def boom(_items):
            raise RuntimeError("injected batch fault")

        bridge = self.make_bridge(ScriptedBatchedBackend(boom))
        bridge.add("r0", [1], max_tokens=2)
        plan = bridge.prepare()
        with self.assertRaisesRegex(RuntimeError, "injected batch fault"):
            bridge.execute(plan)
        self.assertTrue(bridge.poisoned)
        self.assertFalse(plan.executed)

    def test_stale_handle_in_plan_poisons_before_calling_execute_batch(self):
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(backend)
        h0 = bridge.add("r0", [1], max_tokens=2)
        plan = bridge.prepare()
        foreign = WorkRow(
            handle=SimpleNamespace(owner="other", slot=0, generation=1, request_id="x"),
            position=0,
            token_ids=(1,),
            prompt=True,
            last_prompt_chunk=True,
        )
        plan.rows = (plan.rows[0], foreign)
        with self.assertRaisesRegex(BridgeError, "foreign handle"):
            bridge.execute(plan)
        self.assertTrue(bridge.poisoned)
        self.assertEqual(backend.batch_calls, [])
        self.assertIn(h0.request_id, bridge.requests)

    def test_legacy_single_row_backend_uses_advance_identically(self):
        class DisabledBatchBackend(ScriptedSerialBackend):
            execute_batch = None

        for cls in (ScriptedSerialBackend, DisabledBatchBackend):
            with self.subTest(backend=cls.__name__):
                backend = cls()
                bridge = self.make_bridge(backend, max_requests=4, token_budget=6)
                h0 = bridge.add("r0", [1, 2], max_tokens=2)
                h1 = bridge.add("r1", [3, 4, 5, 6, 7], max_tokens=2)
                h2 = bridge.add("r2", [8], max_tokens=2)

                plan = bridge.prepare()
                bridge.cancel(h0)
                bridge.execute(plan)
                # r0 was cancelled, r1 took 4-token intermediate chunk (None -> 0).
                self.assertEqual([r.handle for r, _ in backend.advance_calls], [h1])
                self.assertEqual(plan.predictions, (0, 0))
                bridge.complete(plan)

                bridge.drain()
                self.assertEqual(bridge.completed[h1]["token_ids"], [11, 11])
                self.assertEqual(bridge.completed[h2]["token_ids"], [12, 12])
                bridge.close()

    def test_max_requests_64_block_math_and_batched_drain(self):
        with self.assertRaisesRegex(ValueError, "token budget"):
            self.make_bridge(
                ScriptedBatchedBackend(),
                capacity=128,
                max_requests=20,
                token_budget=16,
            )
        backend = ScriptedBatchedBackend()
        bridge = self.make_bridge(
            backend, capacity=2048, max_requests=64, token_budget=128
        )
        accounted = 1 + 64 * ((2048 + 15) // 16 + 2)
        self.assertGreaterEqual(0.9 * bridge.block_count, accounted)
        handles = [bridge.add(f"req-{i}", [1, 2], max_tokens=2) for i in range(64)]
        plan = bridge.step()
        self.assertEqual(len(plan.rows), 64)
        self.assertEqual(len(backend.batch_calls), 1)
        self.assertEqual(len(backend.batch_calls[0]), 64)
        bridge.drain()
        self.assertEqual(len(bridge.completed), 64)
        bridge.close()
        self.assertEqual(set(backend.released), set(handles))


class TextBackendRoutingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.checkpoint = root / "checkpoint"
        self.checkout = root / "upstream"
        self.library = root / "lib"
        self.checkpoint.mkdir()
        (self.checkout / "deepinfer").mkdir(parents=True)
        self.library.mkdir()
        (self.checkout / "deepinfer" / "__init__.py").touch()
        (self.library / ("_C" + EXTENSION_SUFFIXES[0])).touch()
        (self.checkpoint / "tokenizer.json").touch()
        (self.checkpoint / "model.safetensors").touch()

    def _write_checkpoint_configs(self, model_config, generation_config=None):
        (self.checkpoint / "config.json").write_text(json.dumps(model_config))
        gen_path = self.checkpoint / "generation_config.json"
        if generation_config is None:
            gen_path.unlink(missing_ok=True)
        else:
            gen_path.write_text(json.dumps(generation_config))

    def test_helper_parsers_and_resolution(self):
        self.assertEqual(_resolve_execution_backend("auto", "qwen2"), "native")
        self.assertEqual(_resolve_execution_backend("auto", "qwen3"), "native")
        self.assertEqual(_resolve_execution_backend("auto", "gemma3_text"), "transformers")
        self.assertEqual(_resolve_execution_backend("transformers", "qwen3"), "transformers")
        self.assertEqual(_resolve_execution_backend("native", "qwen3"), "native")
        self.assertEqual(_resolve_execution_backend("native", "gemma3_text"), "native")

        self.assertEqual(
            _collect_eos_ids({"eos_token_id": [151645, 151643]}, {"eos_token_id": 151645}, 151645),
            {151645, 151643},
        )
        self.assertEqual(
            _collect_eos_ids({}, {"eos_token_id": 151645}, 151643),
            {151645, 151643},
        )
        self.assertEqual(
            _collect_eos_ids({"eos_token_id": None}, {"eos_token_id": 7}, None),
            {7},
        )
        with self.assertRaises(ValueError):
            _collect_eos_ids({"eos_token_id": [True]}, {}, None)

        self.assertIsNone(_parse_repetition_penalty({}, {}, "qwen"))
        self.assertIsNone(_parse_repetition_penalty({"repetition_penalty": 1.0}, {}, "qwen"))
        self.assertEqual(_parse_repetition_penalty({"repetition_penalty": 1.1}, {}, "qwen"), 1.1)
        self.assertIsNone(_parse_repetition_penalty({"repetition_penalty": 1.1}, {}, "gemma"))
        for bad in (0, -1.0, float("inf"), float("nan"), True, "1.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _parse_repetition_penalty({"repetition_penalty": bad}, {}, "qwen")

    def _run_open_service(self, config, *, native_loader=None, hf_loader=None, tokenizer_eos=151645):
        captured = {}

        fake_torch = ModuleType("torch")
        fake_torch.inference_mode = nullcontext

        class FakeTokenizer:
            eos_token_id = tokenizer_eos

            def get_chat_template(self):
                return "chat"

        class FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(*_args, **_kwargs):
                return FakeTokenizer()

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                if hf_loader is None:
                    raise AssertionError("AutoModelForCausalLM must not be loaded in native mode")
                return hf_loader(*args, **kwargs)

        class FakePenalty:
            def __init__(self, penalty):
                self.penalty = penalty

        fake_transformers = ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeAutoTokenizer
        fake_transformers.AutoModelForCausalLM = FakeAutoModel
        fake_transformers.RepetitionPenaltyLogitsProcessor = FakePenalty

        fake_models = ModuleType("kaifra.models")
        fake_models.NATIVE_BACKENDS = {"qwen": native_loader} if native_loader else {}

        class FakeNativeContext:
            def __init__(self, _src, _ext=None):
                self.core = FakeCore
                self.group = FakeGroup()
                self.sampling_class = fake_sampling
                self.metadata = {"backend": "gloo", "world_size": 1}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        @contextmanager
        def fake_http(worker, _native, _cfg, metadata):
            engine = worker.engine_factory()
            captured["engine"] = engine
            captured["metadata"] = metadata
            captured["worker"] = worker
            yield SimpleNamespace(worker=worker, metadata=metadata, engine=engine)

        with (
            patch.dict(os.environ, {"DEEPINFER_USE_NEXTN_DECODE": "0"}),
            patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "transformers": fake_transformers,
                    "kaifra.models": fake_models,
                },
            ),
            patch("kaifra.text.NativeScheduler", FakeNativeContext),
            patch("kaifra.text.open_http_service", fake_http),
        ):
            with open_text_service(config) as service:
                return captured, service

    def test_open_text_service_auto_qwen_uses_native_without_hf_model(self):
        self._write_checkpoint_configs(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "max_position_embeddings": 4096,
                "vocab_size": 151936,
                "eos_token_id": 151645,
            },
            {
                "eos_token_id": [151645, 151643],
                "repetition_penalty": 1.1,
            },
        )
        calls = []

        def fake_loader(
            checkpoint, device, capacity, *, penalty=None, dtype="auto", cuda_graph=False,
            prefix_cache=False, attention_impl="auto", kv_layout="static", share_prefill=False,
            kv_cache_bytes=None,
        ):
            self.assertIsNone(kv_cache_bytes)
            self.assertEqual(dtype, "auto")
            self.assertEqual(attention_impl, "auto")
            self.assertEqual(kv_layout, "static")
            self.assertFalse(share_prefill)
            calls.append((checkpoint, device, capacity, penalty, cuda_graph, prefix_cache))
            backend = ScriptedBatchedBackend()
            backend.vocab_size = 151936
            backend.attention_impl = "sdpa"
            backend.max_position_embeddings = 4096
            backend.dtype = "torch.bfloat16"
            return backend

        config = ServiceConfig(
            self.checkpoint,
            self.checkout,
            self.library,
            device="cuda",
            capacity=2048,
            max_requests=8,
            backend="auto",
        )
        captured, _ = self._run_open_service(config, native_loader=fake_loader)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], (self.checkpoint.resolve(), "cuda", 2048, 1.1, False, False))
        caps = captured["engine"].capabilities
        meta = captured["metadata"]
        self.assertEqual(caps["backend"], "qwen")
        self.assertEqual(caps["execution_backend"], "native")
        self.assertTrue(caps["gpu_batch"])
        self.assertEqual(caps["dtype"], "torch.bfloat16")
        self.assertEqual(caps["max_running_requests"], 8)
        self.assertEqual(meta["backend"], "qwen")
        self.assertEqual(meta["execution_backend"], "native")
        self.assertTrue(meta["gpu_batch"])
        self.assertEqual(captured["engine"].bridge.eos_ids, frozenset({151645, 151643}))

    def test_open_text_service_transformers_qwen_reports_gpu_batch_false(self):
        self._write_checkpoint_configs(
            {
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
                "max_position_embeddings": 4096,
                "vocab_size": 151936,
            }
        )
        hf_calls = []

        class FakeHFModel:
            dtype = "torch.bfloat16"
            config = SimpleNamespace(max_position_embeddings=4096, vocab_size=151936)
            generation_config = SimpleNamespace(
                eos_token_id=[151645, 151643], repetition_penalty=1.05
            )

            def eval(self):
                return self

            def to(self, _device):
                return self

        def fake_hf(*args, **kwargs):
            hf_calls.append((args, kwargs))
            return FakeHFModel()

        config = ServiceConfig(
            self.checkpoint,
            self.checkout,
            self.library,
            device="cuda",
            capacity=2048,
            backend="transformers",
        )
        captured, _ = self._run_open_service(config, hf_loader=fake_hf)
        self.assertEqual(len(hf_calls), 1)
        self.assertIsInstance(captured["engine"].bridge.backend, CausalLMBackend)
        caps = captured["engine"].capabilities
        meta = captured["metadata"]
        self.assertEqual(caps["backend"], "qwen")
        self.assertEqual(caps["execution_backend"], "transformers")
        self.assertFalse(caps["gpu_batch"])
        self.assertEqual(meta["execution_backend"], "transformers")
        self.assertFalse(meta["gpu_batch"])

    def test_open_text_service_auto_gemma_falls_back_to_transformers(self):
        self._write_checkpoint_configs(
            {
                "model_type": "gemma3_text",
                "max_position_embeddings": 4096,
                "vocab_size": 256000,
            }
        )

        class FakeGemmaModel:
            dtype = "torch.bfloat16"
            config = SimpleNamespace(max_position_embeddings=4096, vocab_size=256000)
            generation_config = SimpleNamespace(eos_token_id=1, repetition_penalty=None)

            def eval(self):
                return self

            def to(self, _device):
                return self

        config = ServiceConfig(
            self.checkpoint,
            self.checkout,
            self.library,
            device="cuda",
            capacity=2048,
            backend="auto",
        )
        captured, _ = self._run_open_service(
            config, hf_loader=lambda *_a, **_k: FakeGemmaModel(), tokenizer_eos=1
        )
        caps = captured["engine"].capabilities
        meta = captured["metadata"]
        self.assertEqual(caps["backend"], "gemma")
        self.assertEqual(caps["execution_backend"], "transformers")
        self.assertFalse(caps["gpu_batch"])
        self.assertEqual(meta["backend"], "gemma")
        self.assertEqual(meta["execution_backend"], "transformers")
        self.assertFalse(meta["gpu_batch"])

    def test_open_text_service_native_checks_capacity_before_loading(self):
        self._write_checkpoint_configs(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "max_position_embeddings": 1024,
                "vocab_size": 151936,
                "eos_token_id": 151645,
            }
        )
        config = ServiceConfig(
            self.checkpoint,
            self.checkout,
            self.library,
            device="cuda",
            capacity=2048,
            backend="native",
        )
        with (
            self.assertRaisesRegex(ValueError, "exceeds the model context limit"),
            open_text_service(config),
        ):
            self.fail("allowed capacity > max_position_embeddings")


if __name__ == "__main__":
    unittest.main()
