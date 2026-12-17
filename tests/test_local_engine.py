"""Open a portable CPU engine and serve chat without a DeepInfer checkout."""

import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from threading import Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from kaifra import ServiceConfig, open_engine
from kaifra.cli import main
from kaifra.scheduler import BridgeError
from kaifra.text import open_text_service
from kaifra.worker import WorkerBusy
from tests.model_fixtures import HAS_ML_STACK


@unittest.skipUnless(
    HAS_ML_STACK,
    "requires torch, safetensors, and transformers",
)
class LocalEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer

        cls.directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        words = ["<unk>", "<bos>", "<eos>", "a", "b", "c"]
        tokenizer = Qwen2Tokenizer(
            vocab={w: i for i, w in enumerate(words)},
            merges=[],
            pad_token=words[2],
            unk_token=words[0],
            bos_token=words[1],
            eos_token=words[2],
            chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
        )
        tokenizer.save_pretrained(cls.directory)
        cfg = Qwen2Config(
            vocab_size=len(words),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            bos_token_id=1,
            eos_token_id=2,
            tie_word_embeddings=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(11)
            cls.model = Qwen2ForCausalLM(cfg).eval()
            cls.model.save_pretrained(cls.directory)
        cls.tokenizer = tokenizer
        cls.messages = [{"role": "user", "content": "ab" * 20}]

    def config(self, backend):
        return ServiceConfig(
            self.directory,
            device="cpu",
            port=0,
            capacity=128,
            prefill_chunk=16,
            backend=backend,
        )

    def test_synchronous_engine_matches_generation_and_reuses_slots(self):
        import torch

        ids = self.tokenizer.apply_chat_template(
            self.messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        with torch.inference_mode():
            source = torch.tensor([ids])
            expected = self.model.generate(
                source,
                attention_mask=torch.ones_like(source),
                do_sample=False,
                max_new_tokens=5,
                pad_token_id=2,
            )[0, len(ids) :].tolist()
        for backend in ("auto", "transformers"):
            with (
                self.subTest(backend=backend),
                open_engine(self.config(backend)) as engine,
            ):
                self.assertFalse(torch.is_inference_mode_enabled())
                self.assertEqual(engine.capabilities["scheduler"], "kaifra")
                h = engine.submit("text", self.messages, max_tokens=5)
                cancelled = engine.submit_tokens("raw", [3], max_tokens=5)
                engine.cancel(cancelled)
                events = list(engine.drain())
                self.assertEqual(
                    [e.finish_reason for e in events if e.handle == cancelled],
                    ["cancelled"],
                )
                self.assertEqual(
                    [i for e in events if e.handle == h for i in e.token_ids], expected
                )
                next_request = engine.submit_tokens("raw", ids, max_tokens=5)
                self.assertNotEqual(next_request, cancelled)
                self.assertEqual(
                    [t for e in engine.drain() for t in e.token_ids], expected
                )
            self.assertTrue(engine.closed)

    def test_raw_prompts_share_the_chat_lifecycle_and_prefix_cache(self):
        config = replace(self.config("native"), prefix_cache=True)
        with open_engine(config) as engine:
            prompt = self.messages[0]["content"]
            engine.submit_prompt("raw", prompt, max_tokens=5, stream=False)
            engine.submit("chat", self.messages, max_tokens=5, stream=False)
            raw, chat = engine.drain()
            self.assertEqual(raw.token_ids, chat.token_ids)
            self.assertEqual(raw.prompt_tokens, 40)
            engine.submit_tokens(
                "ids", self.tokenizer.encode(prompt), max_tokens=5, stream=False
            )
            (replay,) = engine.drain()
            self.assertEqual(replay.token_ids, raw.token_ids)
            self.assertEqual(
                engine.bridge.backend.metrics()["prefix_cache_tokens_total"], 39
            )

    def test_generate_refills_freed_slots_and_returns_complete_results_in_order(self):
        for kind in ("native", "transformers"):
            with self.subTest(kind=kind), open_engine(self.config(kind)) as engine:
                prompts = [
                    "a" * 101,
                    engine.encode_prompt("b"),
                    "c",
                    engine.encode_chat(self.messages),
                ]
                batch = engine.generate(iter(prompts), max_tokens=4)
                self.assertEqual([e.prompt_tokens for e in batch], [101, 1, 1, 40])
                self.assertEqual(
                    [e.handle.request_id for e in batch], ["0", "1", "2", "3"]
                )
                # The two short rows finish in the second slot while the
                # first, longer request is still in prefill.
                self.assertEqual(batch[1].handle.slot, batch[2].handle.slot)
                self.assertGreater(
                    batch[2].handle.generation, batch[1].handle.generation
                )
                self.assertEqual(engine.active_requests, 0)
                for prompt, result in zip(prompts, batch, strict=True):
                    (solo,) = engine.generate([prompt], max_tokens=4)
                    self.assertEqual(
                        (result.token_ids, result.text, result.finish_reason),
                        (solo.token_ids, solo.text, solo.finish_reason),
                    )
                    self.assertEqual(len(result.token_ids), result.completion_tokens)
                self.assertEqual(engine.generate([], max_tokens=4), [])
                (single,) = engine.generate(
                    "abc", max_tokens=4, seed=4, top_k=3, temperature=1.2
                )
                (repeat,) = engine.generate(
                    ["abc"], max_tokens=4, seed=4, top_k=3, temperature=1.2
                )
                self.assertEqual(single.token_ids, repeat.token_ids)

    def test_generate_obeys_paged_budget_and_recovers_from_bad_input(self):
        config = replace(
            self.config("native"),
            capacity=512,
            prefill_chunk=128,
            prefix_cache=True,
            kv_layout="paged",
            kv_cache_bytes=3 * 32768,
        )
        with open_engine(config) as engine:
            a, b, c = engine.generate(
                ["a" * 200, "a" * 199 + "b", "c" * 180], max_tokens=3
            )
            self.assertNotEqual(a.handle.slot, b.handle.slot)
            self.assertGreater(c.handle.generation, a.handle.generation)
            metrics = engine.bridge.backend.metrics()
            self.assertEqual(metrics["prefix_cache_live_tokens_total"], 128)
            self.assertLessEqual(metrics["kv_pool_peak_bytes"], config.kv_cache_bytes)
            for bad in (False, [7], [], "c" * 400, b"abc"):
                with self.subTest(prompt=bad), self.assertRaises(ValueError):
                    engine.generate(["abc", bad], max_tokens=3)
                self.assertEqual(engine.active_requests, 0)
                self.assertEqual(
                    engine.bridge.backend.metrics()["kv_reserved_bytes"], 0
                )

            def interrupted():
                yield "a"
                yield "b"
                yield "c"
                raise RuntimeError("input failed")

            with self.assertRaisesRegex(RuntimeError, "input failed"):
                engine.generate(interrupted(), max_tokens=3)
            self.assertEqual(engine.active_requests, 0)
            h = engine.submit_prompt("live", "abc", max_tokens=4)
            with self.assertRaisesRegex(BridgeError, "idle"):
                engine.generate(["should not consume the live request"])
            self.assertEqual(list(engine.drain())[-1].handle, h)
            (after,) = engine.generate("ab", max_tokens=4)
            self.assertTrue(after.text)
            (stopped,) = engine.generate("ab", max_tokens=4, stop=after.text[:1])
            self.assertEqual((stopped.text, stopped.finish_reason), ("", "stop"))

    def test_generate_cli_serves_an_offline_batch_and_plain_text(self):
        args = [
            "generate",
            "--checkpoint",
            str(self.directory),
            "--device",
            "cpu",
            "--capacity",
            "128",
            "--max-requests",
            "1",
            "--max-tokens",
            "4",
            "--prompt",
            "ab",
            "--temperature",
            "0.8",
            "--top-k",
            "3",
            "--seed",
            "7",
        ]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main([*args, "--prompt", "abc", "--json"]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["capabilities"]["max_running_requests"], 1)
        first, second = report["outputs"]
        self.assertEqual([first["prompt_tokens"], second["prompt_tokens"]], [2, 3])
        self.assertEqual(len(first["token_ids"]), first["completion_tokens"])
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main([*args, "--raw"]), 0)
        self.assertEqual(output.getvalue(), first["text"] + "\n")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main([*args, "--top-p", "1.5"])

    def test_paged_budget_waits_for_retirement_and_drops_abandoned_requests(self):
        config = replace(
            self.config("native"), kv_layout="paged", kv_cache_bytes=32768, capacity=512
        )
        with open_text_service(config) as service, ThreadPoolExecutor(2) as pool:
            worker = service.worker
            url = f"http://127.0.0.1:{service.server.server_port}/v1/completions"

            def request(n):
                return urlopen(
                    Request(
                        url,
                        json.dumps(dict(prompt=[3] * n, max_tokens=3)).encode(),
                        {"Content-Type": "application/json"},
                    ),
                    timeout=10,
                )

            with self.assertRaises(HTTPError) as error:
                request(128)
            with error.exception as response:
                self.assertEqual(response.code, 400)
                self.assertIn("65536", json.load(response)["error"]["message"])

            # Hold three actual prefill forwards at their input embedding.
            started = [Event() for _ in range(3)]
            resume = [Event() for _ in started]
            gates = iter(zip(started, resume))

            def gate(module, inputs):
                pair = next(gates, None)
                if pair is not None:
                    pair[0].set()
                    self.assertTrue(pair[1].wait(5))

            def pending(n):
                with worker.condition:
                    self.assertTrue(
                        worker.condition.wait_for(lambda: len(worker.pending) == n, 3)
                    )

            model = worker.engine.bridge.backend.model
            with model.base_model.embed_tokens.register_forward_pre_hook(gate):
                try:
                    a = worker.submit_tokens("a", [3] * 60, max_tokens=3)
                    self.assertTrue(started[0].wait(3))
                    b = pool.submit(worker.submit_prompt, "b", "abc", max_tokens=3)
                    pending(1)
                    resume[0].set()
                    self.assertTrue(started[1].wait(3))
                    self.assertEqual(
                        worker.snapshot()["metrics"]["kv_admission_waits_total"], 1
                    )
                    with self.assertRaisesRegex(WorkerBusy, "already"):
                        worker.submit_prompt("b", "abc", max_tokens=3)
                    self.assertTrue(worker.cancel_id("b"))
                    with self.assertRaisesRegex(WorkerBusy, "cancelled"):
                        b.result(3)
                    pending(0)
                    c = pool.submit(request, 40)
                    pending(1)
                    resume[1].set()
                    self.assertTrue(started[2].wait(3))
                    self.assertFalse(c.done())
                    with self.assertRaisesRegex(WorkerBusy, "timed out"):
                        worker.submit_prompt(
                            "timeout", "abc", max_tokens=3, timeout=0.02
                        )
                    pending(1)
                    self.assertTrue(a.cancel())
                finally:
                    for event in resume:
                        event.set()
            self.assertEqual(a.receive(3).finish_reason, "cancelled")
            with c.result(5) as response:
                self.assertEqual(json.load(response)["usage"]["prompt_tokens"], 40)
            worker.wait_idle(3)
            state = worker.snapshot()
            self.assertEqual(state["status"], "ready")
            self.assertEqual(state["open_streams"], 0)
            self.assertEqual(state["metrics"]["kv_admission_waits_total"], 2)
            self.assertEqual(state["metrics"]["admission_timeouts_total"], 1)
            self.assertEqual(state["metrics"]["admission_cancelled_total"], 1)
            self.assertEqual(state["metrics"]["requests_admitted_total"], 2)
            self.assertEqual(state["metrics"]["kv_pool_peak_bytes"], 32768)
            self.assertEqual(state["metrics"]["kv_reserved_bytes"], 0)
            self.assertEqual(state["metrics"]["kv_pool_bytes"], 0)
            self.assertTrue(list(worker.submit_prompt("b", "abc", max_tokens=1)))

    def test_checkpoint_without_chat_template_supports_raw_text_and_token_ids(self):
        from shutil import copytree, ignore_patterns

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base"
            copytree(self.directory, path, ignore=ignore_patterns("*.jinja"))
            config = replace(self.config("native"), checkpoint=path)
            with open_text_service(config) as service:
                url = f"http://127.0.0.1:{service.server.server_port}/v1"
                caps = service.worker.snapshot()["capabilities"]
                self.assertFalse(caps["chat_template"])
                self.assertTrue(caps["text_completions"])

                def post(path="/completions", **body):
                    return urlopen(
                        Request(
                            url + path,
                            json.dumps(body).encode(),
                            {"Content-Type": "application/json"},
                        ),
                        timeout=10,
                    )

                with self.assertRaises(HTTPError) as exc:
                    post("/chat/completions", messages=self.messages)
                with exc.exception as response:
                    self.assertEqual(response.code, 400)
                    self.assertIn(
                        "/v1/completions", json.load(response)["error"]["message"]
                    )
                for bad in (42, [], ["ab"], [[3]], [-1], [False], [6], "\ud800"):
                    with self.subTest(bad=bad), self.assertRaises(HTTPError) as exc:
                        post(prompt=bad, max_tokens=5)
                    with exc.exception as response:
                        self.assertEqual(response.code, 400)

                with post(prompt="ab", max_tokens=5) as response:
                    result = json.load(response)
                choice = result["choices"][0]
                self.assertTrue(result["id"].startswith("cmpl-"))
                self.assertEqual(result["object"], "text_completion")
                self.assertEqual(result["usage"]["prompt_tokens"], 2)
                self.assertNotIn("message", choice)
                self.assertTrue(choice["text"])
                self.assertIsNone(choice["logprobs"])
                with post(
                    prompt=[3, 4],
                    max_tokens=5,
                    stream=True,
                    stream_options={"include_usage": True},
                ) as response:
                    lines = [
                        line[6:].strip()
                        for line in response
                        if line.startswith(b"data: ")
                    ]
                self.assertEqual(lines[-1], b"[DONE]")
                chunks = [json.loads(line) for line in lines[:-1]]
                self.assertEqual(chunks[-1]["usage"], result["usage"])
                self.assertTrue(all(c["object"] == "text_completion" for c in chunks))
                self.assertEqual(
                    chunks[-2]["choices"][0]["finish_reason"], choice["finish_reason"]
                )
                self.assertEqual(
                    "".join(c["text"] for item in chunks for c in item["choices"]),
                    choice["text"],
                )
                self.assertEqual(
                    service.worker.snapshot()["metrics"]["worker_failures_total"], 0
                )

            with redirect_stdout(StringIO()) as output:
                main(
                    [
                        "bench",
                        "--checkpoint",
                        str(path),
                        "--device",
                        "cpu",
                        "--capacity",
                        "128",
                        "--prompt",
                        "ab",
                        "--raw",
                        "--runs",
                        "1",
                        "--warmup",
                        "0",
                        "--max-tokens",
                        "2",
                    ]
                )
            report = json.loads(output.getvalue())
            self.assertEqual(report["input_format"], "raw")
            self.assertEqual(report["inputs"][0]["prompt_tokens"], 2)

    def test_worker_retries_while_leading_prompt_is_still_live(self):
        config = replace(
            self.config("native"),
            capacity=512,
            prefill_chunk=128,
            prefix_cache=True,
            kv_layout="paged",
            kv_cache_bytes=4 * 32768,
        )
        with open_text_service(config) as service, ThreadPoolExecutor(1) as pool:
            worker = service.worker
            started, release = Event(), Event()

            def gate(module, inputs):
                started.set()
                self.assertTrue(release.wait(5))

            model = worker.engine.bridge.backend.model
            with model.base_model.embed_tokens.register_forward_pre_hook(gate):
                try:
                    first = worker.submit_prompt("first", "a" * 270, max_tokens=3)
                    self.assertTrue(started.wait(3))
                    waiting = pool.submit(
                        worker.submit_prompt, "next", "a" * 269 + "b", max_tokens=3
                    )
                    with worker.condition:
                        self.assertTrue(
                            worker.condition.wait_for(lambda: bool(worker.pending), 3)
                        )
                finally:
                    release.set()
            second = waiting.result(5)
            self.assertTrue(list(first))
            self.assertTrue(list(second))
            worker.wait_idle(3)
            metrics = worker.snapshot()["metrics"]
            self.assertEqual(metrics["kv_admission_waits_total"], 1)
            self.assertEqual(metrics["prefix_cache_live_tokens_total"], 256)
            self.assertEqual(metrics["kv_pool_peak_bytes"], 4 * 32768)
            self.assertEqual(metrics["kv_reserved_bytes"], 0)

    def test_explicit_precision_applies_to_model_and_cache(self):
        import torch

        for backend in ("native", "transformers"):
            config = replace(self.config(backend), dtype="bfloat16")
            with self.subTest(backend=backend), open_engine(config) as e:
                self.assertEqual(e.capabilities["dtype"], "torch.bfloat16")
                b = e.bridge.backend
                self.assertEqual(
                    b.model.get_output_embeddings().weight.dtype, torch.bfloat16
                )
                e.submit_prompt("raw", "abc", max_tokens=3)
                e.step()
                if backend == "native":
                    self.assertEqual(b.attention.k_cache[0].dtype, torch.bfloat16)
                self.assertGreater(list(e.drain())[-1].completion_tokens, 0)

    def test_seeded_sampling_matches_across_backend_and_slot_reuse(self):
        settings = dict(temperature=1.2, seed=0, top_p=0.9, top_k=5, max_tokens=8)
        histories = []
        for backend in ("native", "transformers"):
            config = replace(self.config(backend), prefix_cache=backend == "native")
            with self.subTest(backend=backend), open_engine(config) as engine:
                self.assertTrue(engine.capabilities["sampling"])
                engine.submit("single", self.messages, stream=False, **settings)
                (solo,) = list(engine.drain())
                self.assertGreater(len(solo.token_ids), 1)
                other = engine.submit_tokens("other", [3] * 40, max_tokens=8)
                handle = engine.submit("batch", self.messages, **settings)
                events = engine.step()
                engine.cancel(other)
                events.extend(engine.drain())
                observed = [
                    t
                    for event in events
                    if event.handle == handle
                    for t in event.token_ids
                ]
                self.assertEqual(tuple(observed), solo.token_ids)
                engine.submit_tokens("batch", [3, 4] * 20, stream=False, **settings)
                (raw,) = list(engine.drain())
                self.assertEqual(raw.token_ids, solo.token_ids)
                histories.append(solo.token_ids)
        self.assertEqual(len(histories), 2)
        self.assertEqual(histories[0], histories[1])

    def test_seeded_http_sampling_and_invalid_arguments(self):
        payload = dict(
            messages=self.messages,
            max_tokens=8,
            temperature=1.2,
            seed=0,
            top_p=0.9,
            top_k=5,
        )
        with open_text_service(self.config("native")) as service:
            url = f"http://127.0.0.1:{service.server.server_port}/v1/chat/completions"

            def post(**kwargs):
                return urlopen(
                    Request(
                        url,
                        json.dumps({**payload, **kwargs}).encode(),
                        {"Content-Type": "application/json"},
                    ),
                    timeout=10,
                )

            for invalid in (
                {"temperature": -1},
                {"seed": 1.5},
                {"top_p": 10},
                {"top_k": False},
                {"stop": ["valid", ""]},
                {"stop": []},
            ):
                with self.subTest(invalid=invalid), self.assertRaises(HTTPError) as exc:
                    post(**invalid)
                with exc.exception as response:
                    self.assertEqual(response.code, 400)
                    self.assertIn(
                        next(iter(invalid)), json.load(response)["error"]["message"]
                    )
            self.assertEqual(
                service.worker.snapshot()["metrics"]["requests_admitted_total"], 0
            )
            with post() as response:
                final = json.load(response)
            with post(stream=True, stream_options={"include_usage": True}) as response:
                lines = [
                    line[6:].strip() for line in response if line.startswith(b"data: ")
                ]
            self.assertEqual(lines[-1], b"[DONE]")
            chunks = [json.loads(line) for line in lines[:-1]]
            received = "".join(
                choice["delta"].get("content", "")
                for chunk in chunks
                for choice in chunk["choices"]
            )
            self.assertTrue(received)
            self.assertEqual(received, final["choices"][0]["message"]["content"])
            self.assertEqual(chunks[-1]["usage"], final["usage"])
            self.assertEqual(
                service.worker.snapshot()["metrics"]["worker_failures_total"], 0
            )

    def test_prefix_metrics_and_text_reuse_through_http(self):
        config = replace(self.config("native"), prefix_cache=True)
        with open_text_service(config) as service:
            url = f"http://127.0.0.1:{service.server.server_port}"
            payload = json.dumps({"messages": self.messages, "max_tokens": 4}).encode()
            results = []
            for _ in range(2):
                request = Request(
                    url + "/v1/chat/completions",
                    payload,
                    {"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=15) as response:
                    results.append(json.load(response))
            self.assertEqual(results[0]["choices"], results[1]["choices"])
            self.assertEqual(results[0]["usage"], results[1]["usage"])
            with urlopen(url + "/metrics", timeout=10) as response:
                metrics = dict(
                    line.split() for line in response.read().decode().splitlines()
                )
            self.assertEqual(metrics["kaifra_prefix_cache_hits_total"], "1")
            self.assertEqual(metrics["kaifra_prefix_cache_tokens_total"], "39")
            self.assertEqual(metrics["kaifra_prefix_cache_entries"], "1")
            backend = service.worker.engine.bridge.backend
            size = sum(
                tensor.nbytes
                for tensor in backend.attention.k_cache + backend.attention.v_cache
            )
            self.assertEqual(int(metrics["kaifra_kv_pool_bytes"]), size)
            self.assertEqual(int(metrics["kaifra_kv_pool_peak_bytes"]), size)
            self.assertEqual(int(metrics["kaifra_kv_pool_growths_total"]), 1)
        self.assertEqual(backend.metrics()["prefix_cache_entries"], 0)
        self.assertEqual(backend.metrics()["kv_pool_bytes"], 0)
        self.assertEqual(backend.metrics()["kv_pool_peak_bytes"], size)

    def test_bench_measures_actual_prompt_chunks_and_mixed_steps(self):
        args = [
            "bench",
            "--checkpoint",
            str(self.directory),
            "--device",
            "cpu",
            "--capacity",
            "128",
            "--prefill-chunk",
            "16",
            "--prefix-cache",
            "--prompt",
            "ab",
            "--prompt",
            "ab" * 20,
            "--max-tokens",
            "6",
            "--warmup",
            "0",
            "--runs",
            "2",
        ]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["capabilities"]["scheduler"], "kaifra")
        self.assertEqual([item["prompt_tokens"] for item in report["inputs"]], [2, 40])
        self.assertTrue(report["identical_outputs"])
        first, replay = report["runs"]
        self.assertEqual(first["prefill_chunks"][0], [[0, 0, 2], [1, 0, 14]])
        self.assertGreater(first["phases"]["mixed"]["steps"], 0)
        self.assertEqual(replay["prefill_chunks"], [[[0, 1, 1], [1, 39, 1]]])
        self.assertEqual(replay["backend_metrics"]["prefix_cache_tokens_total"], 40)
        self.assertEqual(replay["backend_metrics"]["prefix_cache_hidden_hits_total"], 2)
        self.assertEqual(replay["phases"]["prefill"]["computed_prompt_tokens"], 0)
        self.assertEqual(replay["phases"]["prefill"]["computed_tokens_per_second"], 0)
        self.assertEqual(replay["phases"]["mixed"]["steps"], 0)
        for sample in report["runs"]:
            self.assertIsNone(sample["cuda_peak_allocated_bytes"])
            self.assertEqual(
                sum(phase["output_tokens"] for phase in sample["phases"].values()),
                sum(len(r["token_ids"]) for r in sample["requests"]),
            )
            for req in sample["requests"]:
                self.assertLessEqual(req["ttft_ms"], req["latency_ms"])
                self.assertLessEqual(req["latency_ms"], sample["cohort_ms"])

    def test_bench_single_token_is_not_decode_throughput(self):
        args = [
            "bench",
            "--checkpoint",
            str(self.directory),
            "--device",
            "cpu",
            "--capacity",
            "128",
            "--backend",
            "transformers",
            "--prompt",
            "ab",
            "--max-tokens",
            "1",
            "--warmup",
            "1",
            "--runs",
            "1",
        ]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 0)
        report = json.loads(output.getvalue())
        self.assertIsNone(report["identical_outputs"])
        (sample,) = report["runs"]
        self.assertEqual(sample["phases"]["prefill"]["output_tokens"], 1)
        self.assertIsNone(sample["phases"]["decode"]["tokens_per_second"])
        self.assertEqual(sample["backend_metrics"], {})

    def test_bench_staggered_arrivals_share_only_committed_prompt_tokens(self):
        args = [
            "bench",
            "--checkpoint",
            str(self.directory),
            "--device",
            "cpu",
            "--backend",
            "native",
            "--capacity",
            "128",
            "--prefill-chunk",
            "16",
            "--kv-layout",
            "paged",
            "--kv-cache-mib",
            "1",
            "--prefix-cache",
            "--prompt",
            "ab" * 20,
            "--prompt",
            "ab" * 20 + "c",
            "--max-tokens",
            "4",
            "--warmup",
            "0",
            "--runs",
            "1",
        ]
        for invalid in ("0", "1,2", "0,-1", "a,b", "0,1,2"):
            with (
                self.subTest(invalid=invalid),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main([*args, "--arrival-steps", invalid])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main([*args, "--arrival-steps", "0,2"]), 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["arrival_steps"], [0, 2])
        self.assertEqual(report["capabilities"]["kv_cache_bytes"], 1 << 20)
        (sample,) = report["runs"]
        self.assertEqual(sample["prefill_steps"][:2], [0, 1])
        self.assertEqual(sample["prefill_chunks"][2], [[0, 32, 8], [1, 32, 8]])
        self.assertEqual(
            sample["backend_metrics"]["prefix_cache_live_tokens_total"], 32
        )
        self.assertEqual(sample["peak_active_requests"], 2)
        self.assertEqual(sample["peak_queued_requests"], 0)
        r = sample["requests"][1]
        self.assertEqual(r["admitted_step"], 2)
        self.assertGreater(r["arrival_ms"], 0)
        self.assertLessEqual(r["queue_ms"], r["ttft_ms"])
        self.assertAlmostEqual(r["latency_ms"] + r["arrival_ms"], sample["cohort_ms"])

    def test_bench_includes_fifo_slot_and_kv_queue_time_and_skips_idle_steps(self):
        from kaifra.benchmark import benchmark

        base = replace(self.config("native"), kv_layout="paged")
        for kv in (False, True):
            config = (
                replace(base, kv_cache_bytes=32768)
                if kv
                else replace(base, max_requests=1)
            )
            report = benchmark(
                config,
                ["ab" * 20, "abc", "b"],
                max_tokens=3,
                runs=1,
                warmup=0,
                arrival_steps=[0, 0, 100],
            )
            (sample,) = report["runs"]
            self.assertEqual(sample["peak_active_requests"], 1)
            self.assertEqual(sample["peak_queued_requests"], 1)
            self.assertEqual(sample["peak_kv_bytes_at_step_boundary"], 32768)
            first, second, last = sample["requests"]
            self.assertEqual(second["kv_blocked"], kv)
            self.assertEqual(second["arrival_ms"], 0)
            self.assertGreaterEqual(second["queue_ms"], first["latency_ms"])
            self.assertGreater(second["ttft_ms"], second["queue_ms"])
            self.assertEqual(last["admitted_step"], 100)
            self.assertEqual(sample["prefill_steps"][-1], 100)

    def test_waiting_request_enters_after_first_committed_page(self):
        from kaifra.benchmark import benchmark

        config = replace(
            self.config("native"),
            capacity=512,
            prefill_chunk=128,
            prefix_cache=True,
            kv_layout="paged",
            kv_cache_bytes=3 * 32768,
        )
        report = benchmark(
            config, ["a" * 200, "a" * 199 + "b"], max_tokens=3, runs=1, warmup=0
        )
        (sample,) = report["runs"]
        self.assertEqual(sample["peak_active_requests"], 2)
        self.assertTrue(sample["requests"][1]["kv_blocked"])
        self.assertEqual(sample["requests"][1]["admitted_step"], 1)
        metrics = sample["backend_metrics"]
        self.assertEqual(metrics["prefix_cache_lookups_total"], 2)
        self.assertEqual(metrics["prefix_cache_live_tokens_total"], 128)
        self.assertEqual(metrics["kv_pool_peak_bytes"], 3 * 32768)

    def test_shared_prefill_can_admit_an_unrelated_waiter_without_prefix_cache(self):
        from kaifra.benchmark import benchmark

        config = replace(
            self.config("native"),
            capacity=512,
            prefill_chunk=128,
            max_requests=3,
            share_prefill=True,
            kv_layout="paged",
            kv_cache_bytes=6 * 32768,
        )
        report = benchmark(
            config, ["a" * 260, "a" * 260, "bca"], max_tokens=3, runs=1, warmup=0
        )
        (sample,) = report["runs"]
        self.assertEqual(sample["peak_active_requests"], 3)
        self.assertTrue(sample["requests"][2]["kv_blocked"])
        self.assertEqual(sample["requests"][2]["admitted_step"], 2)
        self.assertLess(
            sample["requests"][2]["ttft_ms"], sample["requests"][0]["ttft_ms"]
        )
        self.assertLessEqual(sample["backend_metrics"]["kv_pool_peak_bytes"], 6 * 32768)
        self.assertEqual(sample["backend_metrics"]["prefill_shared_tokens_total"], 260)
        for chunks in sample["prefill_chunks"]:
            self.assertLessEqual(sum(width for _, _, width in chunks), 128)

    def test_spare_budget_goes_to_distinct_rows_without_splitting_a_group(self):
        from kaifra.benchmark import benchmark

        config = replace(
            self.config("native"),
            prefill_chunk=16,
            max_requests=3,
            share_prefill=True,
        )
        for prompts, expected, saved in (
            (["a" * 15, "b" * 15, "b" * 15], [6, 5, 5], 15),
            (["a" * 15, "a" * 15, "a" * 15], [5, 5, 5], 30),
            (["a" * 15, "b" * 15, "c" * 15], [5, 5, 6], 0),
        ):
            with self.subTest(expected=expected):
                report = benchmark(config, prompts, max_tokens=2, runs=1, warmup=0)
                (sample,) = report["runs"]
                lengths = [width for _, _, width in sample["prefill_chunks"][0]]
                self.assertEqual(lengths, expected)
                self.assertEqual(
                    sample["backend_metrics"]["prefill_shared_tokens_total"], saved
                )

    def test_bench_distinguishes_shared_work_from_scheduled_tokens(self):
        args = [
            "bench",
            "--checkpoint",
            str(self.directory),
            "--device",
            "cpu",
            "--capacity",
            "128",
            "--prefill-chunk",
            "16",
            "--share-prefill",
            "--prompt",
            "ab" * 20,
            "--prompt",
            "ab" * 20,
            "--max-tokens",
            "1",
            "--warmup",
            "0",
            "--runs",
            "1",
        ]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 0)
        (sample,) = json.loads(output.getvalue())["runs"]
        phase = sample["phases"]["prefill"]
        self.assertEqual(phase["prompt_tokens"], 80)
        self.assertEqual(phase["computed_prompt_tokens"], 40)
        self.assertEqual(sample["prefill_computed_tokens"], [8, 8, 8, 8, 8])
        self.assertAlmostEqual(
            phase["computed_tokens_per_second"] / phase["tokens_per_second"], 40 / 80
        )
        self.assertEqual(sample["backend_metrics"]["prefill_shared_tokens_total"], 40)

    def test_computed_budget_spends_duplicate_shares_once(self):
        args = [
            "bench",
            "--checkpoint",
            str(self.directory),
            "--device",
            "cpu",
            "--capacity",
            "128",
            "--prefill-chunk",
            "16",
            "--share-prefill",
            "--prefill-budget",
            "computed",
            "--max-tokens",
            "1",
            "--warmup",
            "0",
            "--runs",
            "1",
        ]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args + ["--prompt", "ab" * 20] * 4), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["capabilities"]["prefill_budget"], "computed")
        (sample,) = report["runs"]
        self.assertEqual(sample["phases"]["prefill"]["prompt_tokens"], 160)
        self.assertEqual(sample["prefill_computed_tokens"], [16, 16, 8])

    def test_computed_budget_cannot_merge_across_kv_size_classes(self):
        cfg = replace(
            self.config("native"),
            capacity=512,
            kv_layout="grouped",
            share_prefill=True,
            prefill_budget="computed",
        )
        with open_engine(cfg) as engine:
            for size in (240, 260):
                engine.submit_tokens(str(size), [3] * size, max_tokens=1)
            self.assertFalse(engine.step())
            self.assertEqual(engine.bridge.backend.shared_prompt_tokens, 0)
            self.assertEqual(
                [row["position"] for row in engine.bridge.requests.values()], [8, 8]
            )
            self.assertEqual(len(list(engine.drain())), 2)

    def test_http_server_without_native_extension(self):
        before = sys.modules.get("deepinfer._C")
        with open_text_service(self.config("native")) as service:
            url = f"http://127.0.0.1:{service.server.server_port}"
            with urlopen(url + "/ready", timeout=10) as response:
                caps = json.load(response)["capabilities"]
            self.assertEqual(
                (caps["scheduler"], caps["execution_backend"]), ("kaifra", "native")
            )
            payload = json.dumps({"messages": self.messages, "max_tokens": 4}).encode()
            with urlopen(
                Request(
                    url + "/v1/chat/completions",
                    payload,
                    {"Content-Type": "application/json"},
                ),
                timeout=15,
            ) as response:
                completion = json.load(response)
            self.assertEqual(completion["usage"]["prompt_tokens"], 40)
            self.assertGreater(completion["usage"]["completion_tokens"], 0)
            self.assertEqual(
                service.worker.snapshot()["metrics"]["worker_failures_total"], 0
            )
            self.assertIsNone(service.metadata["native"])
        self.assertIs(sys.modules.get("deepinfer._C"), before)
