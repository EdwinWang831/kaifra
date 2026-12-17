"""Exercise the real scheduler and local checkpoint when their paths are supplied."""

import json
import os
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch
from urllib.request import Request, urlopen

from kaifra.config import DENSE_CAUSAL_LMS, ServiceConfig
from kaifra.text import open_text_service


@unittest.skipUnless(
    os.environ.get("KAIFRA_TEST_CHECKPOINT"),
    "set KAIFRA_TEST_CHECKPOINT for real model tests",
)
class TextIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        source = os.environ.get("KAIFRA_TEST_DEEPINFER_SOURCE")
        extension = os.environ.get("KAIFRA_TEST_DEEPINFER_EXTENSION")
        budget = os.environ.get("KAIFRA_TEST_KV_CACHE_MIB")
        config = ServiceConfig(
            Path(os.environ["KAIFRA_TEST_CHECKPOINT"]),
            Path(source) if source else None,
            Path(extension) if extension else None,
            port=0,
            prefill_chunk=32,
            capacity=512,
            device=os.environ.get("KAIFRA_TEST_DEVICE", "cpu"),
            dtype=os.environ.get("KAIFRA_TEST_DTYPE", "auto"),
            backend=os.environ.get("KAIFRA_TEST_BACKEND") or "auto",
            cuda_graph=os.environ.get("KAIFRA_TEST_CUDA_GRAPH") == "1",
            metal_kernels=os.environ.get("KAIFRA_TEST_METAL_KERNELS") == "1",
            attention_impl=os.environ.get("KAIFRA_TEST_ATTENTION", "auto"),
            kv_layout=os.environ.get("KAIFRA_TEST_KV_LAYOUT", "static"),
            kv_cache_bytes=int(budget) * 1024 * 1024 if budget is not None else None,
            share_prefill=os.environ.get("KAIFRA_TEST_SHARE_PREFILL") == "1",
            scheduler=os.environ.get("KAIFRA_TEST_SCHEDULER", "auto"),
        )
        service = cls.enterClassContext(open_text_service(config))
        cls.worker = service.worker
        cls.cuda_graph = config.cuda_graph
        cls.scheduler = config.scheduler_name
        cls.device = config.device
        cls.attention_impl = config.attention_impl
        cls.url = f"http://127.0.0.1:{service.server.server_port}"
        cls.model_type = json.loads((config.checkpoint / "config.json").read_text())[
            "model_type"
        ]
        cls.expected_execution_backend = (
            "native"
            if config.backend == "native"
            or (config.backend == "auto" and cls.model_type in DENSE_CAUSAL_LMS)
            else "transformers"
        )
        cls.execution_backend = service.metadata["execution_backend"]
        cls.model_id, hf_model_class = {
            "gemma3_text": ("gemma", "Gemma3ForCausalLM"),
            "qwen2": ("qwen", "Qwen2ForCausalLM"),
            "qwen3": ("qwen", "Qwen3ForCausalLM"),
            "llama": ("llama", "LlamaForCausalLM"),
            "mistral": ("mistral", "MistralForCausalLM"),
        }[cls.model_type]
        cls.model_class = (
            {
                "gemma": "NativeGemmaForCausalLM",
                "qwen": "NativeQwenForCausalLM",
                "llama": "NativeLlamaForCausalLM",
                "mistral": "NativeMistralForCausalLM",
            }[cls.model_id]
            if cls.execution_backend == "native"
            else hf_model_class
        )
        cls.expected_gpu_batch = cls.execution_backend == "native"
        if cls.execution_backend == "native":
            from transformers import AutoModelForCausalLM

            cls.reference_model = (
                AutoModelForCausalLM.from_pretrained(
                    config.checkpoint,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=config.dtype,
                    attn_implementation="eager",
                )
                .eval()
                .to(config.device)
            )

            def release_reference():
                cls.reference_model = None
                if config.device == "cuda":
                    import torch

                    torch.cuda.empty_cache()

            cls.addClassCleanup(release_reference)
        else:
            cls.reference_model = cls.worker.engine.bridge.backend.model
        cls.reference_tokenizer = AutoTokenizer.from_pretrained(
            config.checkpoint, local_files_only=True, trust_remote_code=False
        )
        cls.chat = bool(cls.reference_tokenizer.chat_template)
        cls.endpoint = "/v1/chat/completions" if cls.chat else "/v1/completions"
        cls.cases = []
        for prompt in (
            "Give a three-word label for a jar of green buttons.",
            "每一册蓝色笔记本的封面都有一只纸鹤。" * 8 + "封面上有什么？",
        ):
            messages = [{"role": "user", "content": prompt}]
            ids = (
                cls.reference_tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
                if cls.chat
                else cls.reference_tokenizer.encode(prompt, add_special_tokens=True)
            )
            chunk_size = (
                config.prefill_chunk if len(ids) > config.prefill_chunk else None
            )
            cls.cases.append(
                (messages, ids, cls.reference_tokens(ids, chunk_size=chunk_size))
            )

    @classmethod
    def reference_tokens(cls, ids, *, chunk_size=None, prefix_widths=()):
        import torch

        model = cls.reference_model
        inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
        mask = torch.ones_like(inputs)
        with torch.inference_mode():
            cache, start = None, 0
            for width in prefix_widths:
                end = start + width
                cache = model(
                    input_ids=inputs[:, start:end],
                    attention_mask=mask[:, :end],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                ).past_key_values
                start = end
            # generate consumes the uncached suffix and applies the checkpoint's
            # generation settings to the complete input history.
            return model.generate(
                inputs,
                attention_mask=mask,
                past_key_values=cache,
                prefill_chunk_size=chunk_size,
                do_sample=False,
                max_new_tokens=12,
                top_k=None,
                top_p=None,
                temperature=None,
            )[0, len(ids) :].tolist()

    def http(self, path, payload=None):
        request = self.url + path
        if payload is not None:
            request = Request(
                request,
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
        return urlopen(request, timeout=60)

    def format_input(self, messages):
        if self.chat:
            return {"messages": messages}
        return {"prompt": messages[0]["content"]}

    def test_raw_prompt_string_and_token_ids_match_transformers(self):
        prompt = "Once upon a time"
        ids = self.reference_tokenizer.encode(prompt, add_special_tokens=True)
        expected = self.reference_tokens(ids)
        reference_text = self.reference_tokenizer.decode(
            expected, skip_special_tokens=True
        )
        with self.http(
            "/v1/completions", dict(prompt=prompt, max_tokens=12)
        ) as response:
            final = json.load(response)
        self.assertEqual(final["choices"][0]["text"], reference_text)
        self.assertEqual(final["usage"]["prompt_tokens"], len(ids))
        self.assertEqual(final["usage"]["completion_tokens"], len(expected))
        with self.http(
            "/v1/completions",
            dict(
                prompt=ids,
                max_tokens=12,
                stream=True,
                stream_options={"include_usage": True},
            ),
        ) as response:
            data = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        self.assertEqual(data[-1], b"[DONE]")
        chunks = [json.loads(line) for line in data[:-1]]
        self.assertEqual(chunks[-1]["usage"], final["usage"])
        self.assertEqual(
            chunks[-2]["choices"][0]["finish_reason"],
            final["choices"][0]["finish_reason"],
        )
        self.assertEqual(
            "".join(ch["text"] for c in chunks for ch in c["choices"]), reference_text
        )
        events = list(self.worker.submit_prompt("raw", prompt, max_tokens=12))
        self.assertEqual([t for ev in events for t in ev.token_ids], expected)

    def test_tokens_match_transformers_across_prompt_chunks(self):
        self.assertGreater(len(self.cases[1][1]), 32)
        for i, (_, ids, expected) in enumerate(self.cases):
            stream = self.worker.submit_tokens(f"tokens-{i}", ids, max_tokens=12)
            try:
                observed = [token for event in stream for token in event.token_ids]
            finally:
                stream.close()
            self.assertEqual(observed, expected)

    def test_stop_strings_match_streamed_and_final_http_without_extra_tokens(self):
        decode = self.reference_tokenizer.decode
        messages, _, expected = self.cases[0]
        full = decode(expected, skip_special_tokens=True)
        self.assertTrue(full)
        stop = full[1:6] or full
        count = next(
            n
            for n in range(1, len(expected) + 1)
            if stop in decode(expected[:n], skip_special_tokens=True)
        )
        request = dict(
            **self.format_input(messages), stop=[stop, "<unused>"], max_tokens=12
        )
        with self.http(self.endpoint, request) as response:
            final = json.load(response)
        choice = final["choices"][0]
        content = choice["message"]["content"] if self.chat else choice["text"]
        self.assertEqual(content, full.split(stop, 1)[0])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(final["usage"]["completion_tokens"], count)
        request.update(stream=True, stream_options={"include_usage": True})
        with self.http(self.endpoint, request) as response:
            data = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        self.assertEqual(data[-1], b"[DONE]")
        chunks = [json.loads(line) for line in data[:-1]]
        self.assertEqual(chunks[-1]["usage"], final["usage"])
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        visible = "".join(
            (ch["delta"].get("content", "") if self.chat else ch["text"])
            for c in chunks
            for ch in c["choices"]
        )
        self.assertEqual(visible, content)
        self.worker.wait_idle()
        self.assertEqual(self.worker.snapshot()["active_requests"], 0)

    def test_intermediate_prompt_chunks_skip_the_output_head(self):
        _, ids, expected = self.cases[1]
        head = self.worker.engine.bridge.backend.model.get_output_embeddings()
        calls = 0

        def count_head(_module, _inputs, _output):
            nonlocal calls
            calls += 1

        with head.register_forward_hook(count_head):
            stream = self.worker.submit_tokens("chunked-head", ids, max_tokens=12)
            try:
                observed = [token for event in stream for token in event.token_ids]
            finally:
                stream.close()
        self.assertGreater(len(ids), 32)
        self.assertEqual(observed, expected)
        self.assertEqual(calls, len(observed))
        if self.cuda_graph:
            with self.http("/metrics") as response:
                metrics = dict(
                    line.split() for line in response.read().decode().splitlines()
                )
            self.assertGreater(int(metrics["kaifra_cuda_graph_replays_total"]), 0)
            self.assertGreater(int(metrics["kaifra_cuda_graph_captures_total"]), 0)

    def test_cancel_during_intermediate_prefill_and_reuse_request_id(self):
        _, ids, expected = self.cases[1]
        model = self.worker.engine.bridge.backend.model
        entered, resume = Event(), Event()

        def pause_chunk(_module, _inputs, _output):
            entered.set()
            if not resume.wait(20):
                raise TimeoutError("test did not release the prompt chunk")

        with model.base_model.register_forward_hook(pause_chunk):
            stream = self.worker.submit_tokens("cancel-prefill", ids, max_tokens=12)
            try:
                self.assertTrue(entered.wait(20))
                self.assertTrue(stream.cancel())
            finally:
                resume.set()
            events = list(stream)
        self.assertEqual(events[-1].finish_reason, "cancelled")
        self.assertFalse(any(event.token_ids for event in events))
        self.worker.wait_idle(30)
        reused = self.worker.submit_tokens("cancel-prefill", ids, max_tokens=12)
        self.assertEqual(
            [token for event in reused for token in event.token_ids], expected
        )

    def test_model_identity_matches_the_checkpoint_and_http_api(self):
        self.assertEqual(self.execution_backend, self.expected_execution_backend)
        self.assertEqual(
            type(self.worker.engine.bridge.backend.model).__name__, self.model_class
        )
        with self.http("/v1/models") as response:
            self.assertEqual(json.load(response)["data"][0]["id"], self.model_id)
        with self.http("/ready") as response:
            caps = json.load(response)["capabilities"]
        self.assertEqual(caps["chat_template"], self.chat)
        self.assertTrue(caps["text_completions"])
        self.assertEqual(caps["cuda_graph"], self.cuda_graph)
        self.assertEqual(caps["scheduler"], self.scheduler)
        self.assertEqual(caps["device"], self.device)
        self.assertEqual(caps["dtype"], str(self.reference_model.dtype))
        if self.attention_impl == "auto":
            self.assertIn(caps["attention_impl"], ("sdpa", "eager"))
        else:
            self.assertEqual(caps["attention_impl"], self.attention_impl)
        self.assertEqual(
            (
                caps["backend"],
                caps["model_type"],
                caps["execution_backend"],
                caps["gpu_batch"],
            ),
            (
                self.model_id,
                self.model_type,
                self.expected_execution_backend,
                self.expected_gpu_batch,
            ),
        )

    def test_concurrent_streamed_and_nonstreamed_requests_match_transformers(self):
        start = Barrier(2)
        widths = defaultdict(list)
        bridge = self.worker.engine.bridge
        prepare = bridge.prepare

        def capture_chunks():
            plan = prepare()
            for row in plan.rows:
                if row.prompt:
                    widths[row.handle.request_id].append(len(row.token_ids))
            return plan

        def complete(case, streaming):
            request = {
                "model": self.model_id,
                **self.format_input(case[0]),
                "max_tokens": 12,
                "stream": streaming,
            }
            if streaming:
                request["stream_options"] = {"include_usage": True}
            start.wait(timeout=10)
            with self.http(self.endpoint, request) as response:
                if streaming:
                    chunks = []
                    for line in response:
                        if line.startswith(b"data: "):
                            data = line[6:].strip()
                            if data == b"[DONE]":
                                break
                            chunks.append(json.loads(data))
                    else:
                        self.fail("stream ended before [DONE]")
                    received = "".join(
                        (
                            choice["delta"].get("content", "")
                            if self.chat
                            else choice["text"]
                        )
                        for chunk in chunks
                        for choice in chunk["choices"]
                    )
                    result = chunks[-1]
                else:
                    result = json.load(response)
                    choice = result["choices"][0]
                    received = (
                        choice["message"]["content"] if self.chat else choice["text"]
                    )
            return (
                result["id"].removeprefix("chatcmpl-" if self.chat else "cmpl-"),
                received,
                result["usage"],
            )

        with (
            patch.object(bridge, "prepare", capture_chunks),
            ThreadPoolExecutor(2) as pool,
        ):
            jobs = [
                pool.submit(complete, case, i == 1) for i, case in enumerate(self.cases)
            ]
            results = [job.result(timeout=90) for job in jobs]
        # Concurrent requests share the token budget. Match the actual BF16
        # matrix shapes in Transformers even when a prompt gets a partial chunk.
        for (request_id, received, usage), (_, ids, _) in zip(
            results, self.cases, strict=True
        ):
            chunks = widths[request_id]
            self.assertEqual(sum(chunks), len(ids))
            expected = self.reference_tokens(ids, prefix_widths=chunks[:-1])
            text = self.reference_tokenizer.decode(expected, skip_special_tokens=True)
            self.assertEqual(received, text)
            self.assertEqual(
                usage,
                {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(expected),
                    "total_tokens": len(ids) + len(expected),
                },
            )

    def test_cancel_releases_slot_and_keeps_service_healthy(self):
        before = self.worker.snapshot()["metrics"]["requests_cancelled_total"]
        request = {
            **self.format_input(
                [{"role": "user", "content": "Count slowly from one to one hundred."}]
            ),
            "max_tokens": 256,
            "stream": True,
        }
        with self.http(self.endpoint, request) as stream:
            request_id = stream.headers["X-Request-Id"]
            with self.http("/cancel", {"request_id": request_id}) as cancelled:
                self.assertTrue(json.load(cancelled)["cancelled"])
            self.assertIn(b"data: [DONE]", stream.read())
        self.worker.wait_idle(30)
        with self.http("/ready") as response:
            health = json.load(response)
        self.assertEqual(health["status"], "ready")
        self.assertEqual(health["active_requests"], 0)
        self.assertEqual(health["metrics"]["requests_cancelled_total"], before + 1)
        self.assertEqual(health["metrics"]["worker_failures_total"], 0)
