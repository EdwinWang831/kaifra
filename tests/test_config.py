import json
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib.machinery import EXTENSION_SUFFIXES
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kaifra.cli import main
from kaifra.config import ServiceConfig, inspect_files
from kaifra.gemma import open_gemma_service
from kaifra.native import NativeScheduler
from kaifra.text import open_text_service


class InstallationTests(unittest.TestCase):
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
        self.config = ServiceConfig(self.checkpoint, self.checkout, self.library)

    def test_doctor_checks_files_and_python_extension_suffix(self):
        args = [
            "doctor",
            "--checkpoint",
            str(self.checkpoint),
            "--deepinfer-source",
            str(self.checkout),
            "--deepinfer-extension",
            str(self.library),
        ]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 1)
        self.assertFalse(any(json.loads(output.getvalue())["checks"].values()))
        (self.checkout / "deepinfer" / "__init__.py").touch()
        (self.library / "_C.wrong-abi.so").touch()
        self.assertFalse(inspect_files(self.config)["deepinfer_extension"])
        (self.library / ("_C" + EXTENSION_SUFFIXES[0])).touch()
        (self.checkpoint / "config.json").write_text('{"model_type":"gemma3_text"}')
        (self.checkpoint / "tokenizer.json").touch()
        (self.checkpoint / "model.safetensors").touch()
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 0)
        self.assertTrue(json.loads(output.getvalue())["files_ready"])

    def test_standalone_doctor_and_explicit_scheduler_selection(self):
        (self.checkpoint / "config.json").write_text('{"model_type":"qwen3"}')
        (self.checkpoint / "tokenizer.json").touch()
        (self.checkpoint / "model.safetensors").touch()
        args = ["doctor", "--checkpoint", str(self.checkpoint)]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["scheduler"], "kaifra")
        self.assertNotIn("deepinfer_extension", report["checks"])
        self.assertEqual(self.config.scheduler_name, "deepinfer")
        override = ServiceConfig(self.checkpoint, self.checkout, scheduler="kaifra")
        self.assertEqual(override.scheduler_name, "kaifra")
        self.assertTrue(all(inspect_files(override).values()))
        for options in (
            ["--scheduler", "deepinfer"],
            ["--deepinfer-extension", str(self.library)],
        ):
            with (
                self.subTest(options=options),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main([*args, *options])

    def test_sharded_checkpoint_requires_all_shards(self):
        index = self.checkpoint / "model.safetensors.index.json"
        index.write_text(
            json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}})
        )
        (self.checkpoint / "a.safetensors").touch()
        self.assertFalse(inspect_files(self.config)["safetensors_weights"])
        (self.checkpoint / "b.safetensors").touch()
        self.assertTrue(inspect_files(self.config)["safetensors_weights"])

    def test_other_model_family_is_reported_by_doctor(self):
        (self.checkpoint / "config.json").write_text('{"model_type":"gemma3"}')
        self.assertFalse(inspect_files(self.config)["gemma3_text_config"])

    def test_doctor_detects_dense_checkpoints(self):
        (self.checkout / "deepinfer" / "__init__.py").touch()
        (self.library / ("_C" + EXTENSION_SUFFIXES[0])).touch()
        (self.checkpoint / "tokenizer.json").touch()
        (self.checkpoint / "model.safetensors").touch()
        for model_type, architecture in (
            ("qwen2", "Qwen2ForCausalLM"),
            ("qwen3", "Qwen3ForCausalLM"),
            ("llama", "LlamaForCausalLM"),
            ("mistral", "MistralForCausalLM"),
        ):
            with self.subTest(model_type=model_type):
                (self.checkpoint / "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": model_type,
                            "architectures": [architecture],
                        }
                    )
                )
                with redirect_stdout(StringIO()) as output:
                    code = main(
                        [
                            "doctor",
                            "--checkpoint",
                            str(self.checkpoint),
                            "--deepinfer-source",
                            str(self.checkout),
                            "--deepinfer-extension",
                            str(self.library),
                        ]
                    )
                report = json.loads(output.getvalue())
                self.assertEqual(code, 0)
                self.assertEqual(report["model_type"], model_type)
                self.assertTrue(report["files_ready"])

    def test_unsupported_qwen_checkpoints_fail_before_loading(self):
        for values, reason in (
            ({"model_type": "qwen3_moe"}, "unsupported checkpoint model_type"),
            ({"model_type": "mixtral"}, "unsupported checkpoint model_type"),
            ({"model_type": "mistral3"}, "unsupported checkpoint model_type"),
            (
                {
                    "model_type": "mistral",
                    "architectures": ["MistralForSequenceClassification"],
                },
                "mistral_causal_lm_config",
            ),
            ({"model_type": "qwen2_vl"}, "unsupported checkpoint model_type"),
            (
                {
                    "model_type": "qwen2",
                    "architectures": ["Qwen2ForSequenceClassification"],
                },
                "qwen_causal_lm_config",
            ),
            (
                {"model_type": "qwen3", "quantization_config": {"quant_method": "awq"}},
                "unquantized_weights",
            ),
        ):
            with self.subTest(values=values):
                (self.checkpoint / "config.json").write_text(json.dumps(values))
                with (
                    self.assertRaisesRegex(ValueError, reason),
                    open_text_service(self.config),
                ):
                    self.fail("opened an unsupported checkpoint")

    def test_gemma_entry_point_still_requires_gemma(self):
        (self.checkpoint / "config.json").write_text('{"model_type":"qwen3"}')
        with (
            self.assertRaisesRegex(ValueError, "gemma3_text"),
            open_gemma_service(self.config),
        ):
            self.fail("Gemma entry point accepted Qwen")

    def test_failed_native_open_releases_process_ownership(self):
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "extension"):
                with NativeScheduler(self.checkout, self.library):
                    self.fail("opened with no extension")

    def test_service_limits(self):
        self.assertEqual(self.config.backend, "auto")
        self.assertFalse(self.config.cuda_graph)
        for options in (
            dict(max_requests=1),
            dict(device="mps"),
            dict(device="mps", backend="native", metal_kernels=True),
            dict(dtype="float32"),
            dict(attention_impl="eager"),
            dict(attention_impl="sdpa"),
            dict(
                device="mps",
                attention_impl="metal",
                kv_layout="paged",
                kv_cache_bytes=1 << 20,
            ),
            dict(kv_layout="grouped", backend="native"),
            dict(kv_layout="paged", backend="native"),
            dict(kv_layout="paged", kv_cache_bytes=1 << 20),
            dict(
                kv_layout="paged",
                scheduler="kaifra",
                prefix_cache=True,
                share_prefill=True,
            ),
            dict(share_prefill=True, backend="native"),
            dict(scheduler="kaifra", share_prefill=True, prefill_budget="computed"),
            dict(max_requests=64),
            dict(backend="auto"),
            dict(backend="native"),
            dict(backend="transformers"),
        ):
            with self.subTest(valid=options):
                cfg = ServiceConfig(self.checkpoint, self.checkout, **options)
                for key, value in options.items():
                    self.assertEqual(getattr(cfg, key), value)
        for options in (
            dict(max_requests=0),
            dict(max_requests=65),
            dict(max_requests=True),
            dict(queue_size=-1),
            dict(device="unknown"),
            dict(device="mps", metal_kernels=1),
            dict(device="cpu", metal_kernels=True),
            dict(device="mps", metal_kernels=True, backend="transformers"),
            dict(attention_impl="unknown"),
            dict(device="mps", attention_impl="metal"),
            dict(device="mps", attention_impl="metal", kv_layout="paged"),
            dict(
                device="cpu",
                attention_impl="metal",
                kv_layout="paged",
                kv_cache_bytes=1 << 20,
            ),
            dict(kv_layout="invalid"),
            dict(kv_cache_bytes=1),
            dict(kv_layout="paged", kv_cache_bytes=False),
            dict(kv_layout="paged", kv_cache_bytes=0),
            dict(kv_layout="paged", kv_cache_bytes=-1),
            dict(dtype="int8"),
            dict(share_prefill=1),
            dict(share_prefill=True, backend="transformers"),
            dict(prefill_budget="unknown"),
            dict(scheduler="kaifra", prefill_budget="computed"),
            dict(scheduler="deepinfer", share_prefill=True, prefill_budget="computed"),
            dict(kv_layout="grouped", backend="transformers"),
            dict(kv_layout="grouped", cuda_graph=True),
            dict(kv_layout="paged", cuda_graph=True),
            dict(kv_layout="paged", backend="transformers"),
            dict(kv_layout="grouped", scheduler="kaifra", prefix_cache=True),
            dict(cuda_graph=True, device="mps"),
            dict(backend="unknown"),
            dict(scheduler="unknown"),
            dict(backend=None),
            dict(prefix_cache=1),
            dict(prefix_cache=True, backend="transformers", scheduler="kaifra"),
            dict(prefix_cache=True, scheduler="deepinfer"),
            dict(cuda_graph=True, backend="transformers"),
            dict(cuda_graph=True, device="cpu"),
            dict(cuda_graph=1),
            dict(prefill_chunk=17),
            dict(max_requests=32, prefill_chunk=16),
        ):
            with self.subTest(invalid=options), self.assertRaises(ValueError):
                ServiceConfig(self.checkpoint, self.checkout, **options)

    def test_cuda_graph_requires_gemma_native_opt_in(self):
        (self.checkpoint / "config.json").write_text('{"model_type":"gemma3_text"}')
        config = ServiceConfig(self.checkpoint, self.checkout, cuda_graph=True)
        with (
            self.assertRaisesRegex(ValueError, "--backend native"),
            open_text_service(config),
        ):
            self.fail("enabled CUDA graphs with a Transformers backend")

    def test_native_gemma_checks_context_before_loading(self):
        (self.checkout / "deepinfer" / "__init__.py").touch()
        (self.library / ("_C" + EXTENSION_SUFFIXES[0])).touch()
        (self.checkpoint / "tokenizer.json").touch()
        (self.checkpoint / "model.safetensors").touch()
        (self.checkpoint / "config.json").write_text(
            '{"model_type":"gemma3_text","max_position_embeddings":128}'
        )
        config = ServiceConfig(
            self.checkpoint, self.checkout, self.library, backend="native"
        )
        with (
            self.assertRaisesRegex(ValueError, "exceeds the model context limit"),
            open_text_service(config),
        ):
            self.fail("native Gemma accepted an oversized context")

    def test_cli_serve_parses_backend_and_max_requests(self):
        seen = []

        @contextmanager
        def fake_open(config):
            seen.append(config)
            yield object()

        with (
            patch("kaifra.text.open_text_service", fake_open),
            patch("kaifra.server.run_service"),
        ):
            code = main(
                [
                    "serve",
                    "--checkpoint",
                    str(self.checkpoint),
                    "--deepinfer-source",
                    str(self.checkout),
                    "--deepinfer-extension",
                    str(self.library),
                    "--backend",
                    "native",
                    "--cuda-graph",
                    "--max-requests",
                    "64",
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].backend, "native")
        self.assertTrue(seen[0].cuda_graph)
        self.assertEqual(seen[0].max_requests, 64)

        for bad_args in (
            ["--max-requests", "65"],
            ["--backend", "bogus"],
            ["--kv-cache-mib", "1"],
            ["--kv-layout", "paged", "--kv-cache-mib", "0"],
        ):
            with (
                self.subTest(bad_args=bad_args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(
                    [
                        "serve",
                        "--checkpoint",
                        str(self.checkpoint),
                        "--deepinfer-source",
                        str(self.checkout),
                        *bad_args,
                    ]
                )
