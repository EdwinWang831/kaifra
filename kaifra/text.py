"""Load local causal language models for synchronous and HTTP inference."""

import json
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

from .config import DENSE_CAUSAL_LMS, MODEL_FAMILIES, inspect_checkpoint
from .native import NativeScheduler
from .runtime import KaifraEngine
from .sampling import Sampler, sample_tokens
from .scheduler import BridgeError, KaifraScheduler, SchedulerBridge
from .server import open_http_service
from .worker import AsyncWorker


@dataclass
class RequestCache:
    cache: object | None = None
    position: int = 0
    history: list[int] | None = None
    sampler: Sampler | None = None


class CausalLMBackend:
    gpu_batch = False
    supports_sampling = True

    def __init__(self, model, torch, device, *, penalty_processor=None):
        self.model = model
        self.torch = torch
        self.device = device
        self.penalty_processor = penalty_processor

    def create(self, _handle, *, sampler=None):
        return RequestCache(
            history=[] if self.penalty_processor is not None else None, sampler=sampler
        )

    def position(self, state):
        return state.position

    def advance(self, row, state):
        with self.torch.inference_mode():
            return self._advance(row, state)

    def _advance(self, row, state):
        if row.position != state.position:
            raise BridgeError("model cache position differs from scheduled position")
        inputs = self.torch.tensor(
            [row.token_ids], dtype=self.torch.long, device=self.device
        )
        model_inputs = dict(
            input_ids=inputs, past_key_values=state.cache, use_cache=True
        )
        if state.history is not None:
            state.history.extend(row.token_ids)

        if row.prompt and not row.last_prompt_chunk:
            result = self.model.base_model(**model_inputs)
            # A cancellation may release the cache as soon as this row returns.
            # Sampling normally fences the stream through item().
            if self.device == "cuda":
                self.torch.cuda.current_stream(self.device).synchronize()
            elif self.device == "mps":
                self.torch.mps.synchronize()
            token = None
        else:
            result = self.model(**model_inputs, logits_to_keep=1)
            scores = result.logits[:, -1, :]
            if state.history is not None:
                # The penalty includes the full prompt, including earlier chunks.
                prefix = self.torch.tensor(
                    [state.history], dtype=self.torch.long, device=self.device
                )
                scores = self.penalty_processor(prefix, scores.float())
            token = sample_tokens(scores, [state.sampler]).item()
        state.cache = result.past_key_values
        state.position += len(row.token_ids)
        return token

    def release(self, _handle, state):
        state.cache = None
        state.history = None

    def synchronize(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            self.torch.mps.synchronize()


class ChatTokenizer:
    """Encode raw text or chat and expose request-local streaming decoders."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, dict):
            template = template.get("default")
        self.has_chat_template = bool(template)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        self.byte_ids = set()
        if backend is not None and backend.token_to_id("<0x00>") is not None:
            self.byte_ids = {backend.token_to_id(f"<0x{i:02X}>") for i in range(256)}
            self.special_ids = {
                i
                for i, token in backend.get_added_tokens_decoder().items()
                if token.special
            }

    @staticmethod
    def _check_text(text):
        # JSON accepts unpaired surrogates. Fast tokenizers raise TypeError on
        # them, which the owner loop would interpret as a backend failure.
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("input text must be valid UTF-8") from exc

    def apply_chat_template(self, messages, **kwargs):
        from jinja2 import TemplateError

        if not self.has_chat_template:
            raise ValueError(
                "checkpoint has no chat template; use submit_prompt() or /v1/completions"
            )
        for message in messages:
            self._check_text(message["content"])
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TemplateError as exc:
            raise ValueError(str(exc)) from exc

    def encode_prompt(self, prompt):
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a single string")
        self._check_text(prompt)
        return self.tokenizer.encode(prompt, add_special_tokens=True)

    def stream_decoder(self):
        # Tokenizer-level cleanup can revise an already emitted suffix.
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None or self.tokenizer.clean_up_tokenization_spaces:
            return None
        from tokenizers import decoders

        stream_type = getattr(decoders, "DecodeStream", None)
        if stream_type is None:
            return None
        stream = stream_type(skip_special_tokens=True)
        if not self.byte_ids:
            return lambda token: stream.step(backend, token)

        # ByteFallback replaces a whole run on a truncated or invalid UTF-8
        # suffix, even if earlier code points in the run were already valid.
        pending = []

        def step(token):
            if token in self.byte_ids:
                pending.append(token)
                return None
            if not pending:
                return stream.step(backend, token)
            if token in self.special_ids or backend.id_to_token(token) is None:
                return None
            pending.append(token)
            text = stream.step(backend, pending)
            pending.clear()
            return text

        return step

    def decode(self, tokens, **kwargs):
        return self.tokenizer.decode(tokens, **kwargs)


def _read_json_dict(path, *, required=True):
    if not path.is_file():
        if required:
            raise ValueError(f"missing required checkpoint file: {path.name}")
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path.name}")
    return data


def _resolve_execution_backend(backend_option, model_type):
    if backend_option != "auto":
        return backend_option
    return "native" if model_type in DENSE_CAUSAL_LMS else "transformers"


def _collect_eos_ids(generation_config, model_config, tokenizer_eos):
    raw_eos = generation_config.get("eos_token_id")
    if raw_eos is None or raw_eos == []:
        raw_eos = model_config.get("eos_token_id")
    eos_ids = set()
    for item in raw_eos if isinstance(raw_eos, list) else [raw_eos]:
        if item is not None:
            if type(item) is not int:
                raise ValueError("eos_token_id entries must be integers")
            eos_ids.add(item)
    if tokenizer_eos is not None:
        if type(tokenizer_eos) is not int:
            raise ValueError("tokenizer eos_token_id must be an integer")
        eos_ids.add(tokenizer_eos)
    return eos_ids


def _parse_repetition_penalty(generation_config, model_config, family):
    if family == "gemma":
        return None
    raw = (
        generation_config["repetition_penalty"]
        if "repetition_penalty" in generation_config
        else model_config.get("repetition_penalty")
    )
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("repetition_penalty must be a finite positive number")
    value = float(raw)
    if not (value > 0) or math.isinf(value):
        raise ValueError("repetition_penalty must be a finite positive number")
    return None if value == 1.0 else value


@contextmanager
def _open_model(config, *, required_model_type=None):
    model_type, checks = inspect_checkpoint(config)
    if required_model_type and model_type != required_model_type:
        raise ValueError(
            f"this entry point requires model_type {required_model_type!r}"
        )
    family = MODEL_FAMILIES.get(model_type)
    if family is None:
        raise ValueError(
            f"unsupported checkpoint model_type {model_type!r}, expected one of {', '.join(MODEL_FAMILIES)}"
        )
    execution_backend = _resolve_execution_backend(config.backend, model_type)
    if config.cuda_graph and execution_backend != "native":
        raise ValueError("CUDA graphs for Gemma require --backend native")
    if config.metal_kernels and execution_backend != "native":
        raise ValueError("Metal kernels for Gemma require --backend native")
    if config.prefix_cache and execution_backend != "native":
        raise ValueError("prefix reuse for Gemma requires --backend native")
    if config.kv_layout != "static" and execution_backend != "native":
        raise ValueError(f"{config.kv_layout} KV for Gemma requires --backend native")
    if config.share_prefill and execution_backend != "native":
        raise ValueError("shared prefill for Gemma requires --backend native")
    missing = [name for name, ok in checks.items() if not ok]
    if missing:
        raise ValueError("missing or incompatible service files: " + ", ".join(missing))

    checkpoint = config.checkpoint.resolve()
    if execution_backend == "native":
        model_config = _read_json_dict(checkpoint / "config.json", required=True)
        generation_config = _read_json_dict(
            checkpoint / "generation_config.json", required=False
        )
        max_position_embeddings = model_config.get("max_position_embeddings")
        if type(max_position_embeddings) is not int or max_position_embeddings < 1:
            raise ValueError(
                "config.json must specify a positive max_position_embeddings"
            )
        if config.capacity > max_position_embeddings:
            raise ValueError(
                "configured token capacity exceeds the model context limit"
            )
        vocab_size = model_config.get("vocab_size")
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("config.json must specify a positive vocab_size")
        penalty = _parse_repetition_penalty(generation_config, model_config, family)

    import torch
    from transformers import AutoTokenizer

    if config.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError(
            "MPS requires a supported Mac and an MPS-enabled PyTorch build"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    chat = ChatTokenizer(tokenizer)

    scheduler_context = (
        NativeScheduler(config.deepinfer_source, config.deepinfer_extension)
        if config.scheduler_name == "deepinfer"
        else nullcontext()
    )
    with scheduler_context as native:
        if execution_backend == "native":
            from .models import NATIVE_BACKENDS

            eos_ids = _collect_eos_ids(
                generation_config, model_config, tokenizer.eos_token_id
            )
            if not eos_ids or any(not 0 <= t < vocab_size for t in eos_ids):
                raise ValueError("invalid EOS set")
            options = dict(
                dtype=config.dtype,
                cuda_graph=config.cuda_graph,
                prefix_cache=config.prefix_cache,
                attention_impl=config.attention_impl,
                kv_layout=config.kv_layout,
                kv_cache_bytes=config.kv_cache_bytes,
                share_prefill=config.share_prefill,
            )
            if model_type in DENSE_CAUSAL_LMS:
                options["penalty"] = penalty
            backend = NATIVE_BACKENDS[family](
                checkpoint, config.device, config.capacity, **options
            )
            if config.metal_kernels:
                backend.enable_metal()
            vocab_size = int(getattr(backend, "vocab_size", vocab_size))
            max_position_embeddings = int(
                getattr(backend, "max_position_embeddings", max_position_embeddings)
            )
            if config.capacity > max_position_embeddings:
                raise ValueError(
                    "configured token capacity exceeds the model context limit"
                )
            dtype_str = str(backend.dtype)
            attention_impl = backend.attention_impl
        else:
            from transformers import (
                AutoModelForCausalLM,
                RepetitionPenaltyLogitsProcessor,
            )

            attention_impl = (
                "eager" if config.attention_impl == "auto" else config.attention_impl
            )
            model = (
                AutoModelForCausalLM.from_pretrained(
                    checkpoint,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=config.dtype,
                    attn_implementation=attention_impl,
                )
                .eval()
                .to(config.device)
            )
            if config.capacity > model.config.max_position_embeddings:
                raise ValueError(
                    "configured token capacity exceeds the model context limit"
                )
            raw_eos = model.generation_config.eos_token_id
            eos_ids = set(raw_eos if isinstance(raw_eos, list) else [raw_eos])
            eos_ids.add(tokenizer.eos_token_id)
            eos_ids.discard(None)
            penalty = _parse_repetition_penalty(
                vars(model.generation_config), {}, family
            )
            processor = (
                RepetitionPenaltyLogitsProcessor(penalty=penalty)
                if penalty is not None
                else None
            )
            backend = CausalLMBackend(
                model, torch, config.device, penalty_processor=processor
            )
            vocab_size = model.config.vocab_size
            dtype_str = str(model.dtype)

        gpu_batch = bool(getattr(backend, "gpu_batch", False))

        metadata = dict(
            backend=family,
            execution_backend=execution_backend,
            attention_impl=attention_impl,
            scheduler=config.scheduler_name,
            gpu_batch=gpu_batch,
            cuda_graph=config.cuda_graph,
            metal_kernels=config.metal_kernels,
            prefix_cache=config.prefix_cache,
            kv_layout=config.kv_layout if execution_backend == "native" else None,
            kv_cache_bytes=config.kv_cache_bytes,
            share_prefill=config.share_prefill,
            prefill_budget=config.prefill_budget,
            chat_template=chat.has_chat_template,
            text_completions=True,
            model_type=model_type,
            device=config.device,
            dtype=dtype_str,
        )

        def make():
            limits = dict(
                vocab_size=vocab_size,
                eos_ids=eos_ids,
                capacity=config.capacity,
                max_requests=config.max_requests,
                token_budget=config.prefill_chunk,
            )
            if native is None:
                bridge = KaifraScheduler(
                    backend, prefill_budget=config.prefill_budget, **limits
                )
            else:
                bridge = SchedulerBridge(
                    native.core,
                    torch,
                    native.group,
                    native.sampling_class,
                    backend,
                    **limits,
                )
            engine = KaifraEngine(bridge, tokenizer=chat)
            engine.capabilities = dict(
                engine.capabilities,
                **metadata,
                context_capacity=config.capacity,
                max_running_requests=config.max_requests,
            )
            return engine

        yield make, torch, native, metadata


@contextmanager
def open_engine(config):
    """Open a synchronous local engine without a server or a worker thread."""
    with _open_model(config) as (make, *_), make() as engine:
        yield engine


@contextmanager
def open_text_service(config, *, required_model_type=None):
    with _open_model(config, required_model_type=required_model_type) as (
        make,
        torch,
        native,
        metadata,
    ):

        def make_http_engine():
            engine = make()
            engine.capabilities.update(
                max_queued_requests=config.queue_size,
                protocol="openai_chat_subset"
                if metadata["chat_template"]
                else "openai_completions_subset",
                http_async_owner=True,
            )
            return engine

        worker = AsyncWorker(
            make_http_engine,
            context_factory=torch.inference_mode,
            max_streams=config.max_requests + config.queue_size,
        )
        service_metadata = dict(
            metadata,
            capacity=config.capacity,
            max_requests=config.max_requests,
            native=native.metadata if native is not None else None,
        )
        with open_http_service(worker, native, config, service_metadata) as service:
            yield service
