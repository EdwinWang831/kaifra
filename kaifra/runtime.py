"""Request state, committed token events and text decoding."""

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from threading import RLock

from .sampling import make_sampler
from .scheduler import BridgeError, KVCapacityError, RequestHandle


@dataclass(frozen=True)
class OutputEvent:
    handle: RequestHandle
    token_ids: tuple[int, ...]
    text: str | None
    finish_reason: str | None
    processed_position: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_seconds: float
    ttft_seconds: float | None
    decode_seconds: float


class _StopStrings:
    """Delay only a suffix that could still become a stop string."""

    def __init__(self, value):
        if isinstance(value, str):
            value = [value]
        if (
            not isinstance(value, (list, tuple))
            or not 1 <= len(value) <= 4
            or any(not isinstance(s, str) or not s for s in value)
        ):
            raise ValueError("stop must be a string or a list of 1..4 nonempty strings")
        self.patterns = tuple(value)
        self.visible = 0

    def match(self, text):
        # A token may contain both the stop sequence and additional text.
        return min(
            (pos for s in self.patterns if (pos := text.find(s, self.visible)) >= 0),
            default=None,
        )

    def publish(self, text):
        end = len(text)
        for s in self.patterns:
            start = max(self.visible, len(text) - len(s) + 1)
            pos = text.find(s[0], start, end)
            while pos >= 0:
                if s.startswith(text[pos:]):
                    end = pos
                    break
                pos = text.find(s[0], pos + 1, end)
        self.visible = end
        return text[:end]


@dataclass
class _Request:
    prompt_tokens: int
    max_tokens: int
    submitted: float
    stream: bool
    tokens: list[int] = field(default_factory=list)
    first_token: float | None = None
    decoder: Callable[[int], str | None] | None = None
    text: str = ""
    stop: _StopStrings | None = None

    def decode(self, tokenizer, *, final):
        if tokenizer is None:
            return None, False
        buffered = False
        if final or self.decoder is None:
            text = tokenizer.decode(list(self.tokens), skip_special_tokens=True)
        else:
            chunk = self.decoder(self.tokens[-1])
            self.text += chunk or ""
            buffered = not chunk
            text = self.text
        if self.stop is None:
            return text, False
        # A completed stop can be in a byte run that is still unsafe to emit.
        # Look at the full decode only for these steps or at termination.
        if buffered:
            text = tokenizer.decode(list(self.tokens), skip_special_tokens=True)
        if not final:
            text = text.rstrip("\ufffd")
        match = self.stop.match(text)
        if match is not None:
            return text[:match], True
        if final:
            return text, False
        return self.stop.publish(self.text if buffered else text), False


class KaifraEngine:
    """Serialized request API over a single-token scheduler.

    One caller drives step(); submit/cancel are serialized at step boundaries.
    Events contain only committed output, never pending backend predictions.
    Consumers own returned events; terminal outputs are not retained forever.
    """

    capabilities = dict(
        target_only=True,
        greedy=True,
        streaming=True,
        gpu_batch=False,
        asynchronous=False,
        speculative=False,
    )

    def __init__(self, bridge, *, tokenizer=None, clock=time.perf_counter):
        self.bridge, self.tokenizer, self.clock = bridge, tokenizer, clock
        self.capabilities = dict(
            self.capabilities,
            sampling=bool(getattr(bridge.backend, "supports_sampling", False)),
            stop_strings=tokenizer is not None and hasattr(bridge, "finish_at_stop"),
        )
        self._requests = {}
        self._lock = RLock()
        self.closed = False

    def _ready(self):
        if self.closed:
            raise BridgeError("engine is closed")
        self.bridge._ready()

    @property
    def active_requests(self):
        with self._lock:
            return len(self._requests)

    @property
    def admission_state(self):
        """A FIFO waiter can retry after retirement or a new shareable page."""
        with self._lock:
            return len(self._requests), getattr(
                self.bridge.backend, "prefix_revision", 0
            )

    def encode_prompt(self, prompt):
        """Encode a raw prompt once, including checkpoint special tokens."""
        with self._lock:
            self._ready()
            if self.tokenizer is None:
                raise ValueError("text requests require a tokenizer")
            return tuple(self.tokenizer.encode_prompt(prompt))

    def encode_chat(self, messages):
        """Render a validated conversation and include the generation prompt."""
        with self._lock:
            self._ready()
            if self.tokenizer is None:
                raise ValueError("text requests require a tokenizer")
            if (
                not isinstance(messages, list)
                or not messages
                or any(
                    not isinstance(m, dict)
                    or set(m) != {"role", "content"}
                    or m["role"] not in ("system", "user", "assistant")
                    or not isinstance(m["content"], str)
                    for m in messages
                )
            ):
                raise ValueError("messages must contain text role/content entries")
            return tuple(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )

    def submit(
        self,
        request_id,
        messages,
        *,
        max_tokens=128,
        temperature=0,
        top_p=1.0,
        top_k=None,
        seed=None,
        stop=None,
        stream=True,
    ):
        with self._lock:
            return self.submit_tokens(
                request_id,
                self.encode_chat(messages),
                max_tokens=max_tokens,
                stream=stream,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                stop=stop,
            )

    def submit_tokens(
        self,
        request_id,
        prompt_ids,
        *,
        max_tokens=128,
        temperature=0,
        top_p=1.0,
        top_k=None,
        seed=None,
        stop=None,
        stream=True,
    ):
        """Submit a prompt. With stream=False only the complete final event is emitted."""
        with self._lock:
            self._ready()
            if type(stream) is not bool:
                raise ValueError("stream must be boolean")
            sampler = make_sampler(temperature, top_p, top_k, seed)
            if sampler is not None and not self.capabilities["sampling"]:
                raise ValueError("this backend supports only greedy decoding")
            if stop is not None and not self.capabilities["stop_strings"]:
                raise ValueError(
                    "stop strings require a tokenizer and scheduler support"
                )
            matcher = _StopStrings(stop) if stop is not None else None
            ids = tuple(prompt_ids)
            submitted = self.clock()
            make_decoder = getattr(self.tokenizer, "stream_decoder", None)
            decoder = (
                make_decoder()
                if (stream or matcher) and make_decoder is not None
                else None
            )
            try:
                if sampler is None:
                    handle = self.bridge.add(request_id, ids, max_tokens)
                else:
                    handle = self.bridge.add(
                        request_id, ids, max_tokens, sampler=sampler
                    )
            except (ValueError, BridgeError):
                raise
            except Exception:
                self.bridge.poisoned = True
                raise
            self._requests[handle] = _Request(
                len(ids), max_tokens, submitted, stream, decoder=decoder, stop=matcher
            )
            return handle

    def submit_prompt(self, request_id, prompt, **options):
        """Encode a single raw prompt with checkpoint special tokens, without chat formatting."""
        with self._lock:
            return self.submit_tokens(request_id, self.encode_prompt(prompt), **options)

    def generate(
        self,
        prompts: str | Iterable[str | Sequence[int]],
        *,
        max_tokens=128,
        temperature=0,
        top_p=1.0,
        top_k=None,
        seed=None,
        stop=None,
    ) -> list[OutputEvent]:
        """Run an offline batch of raw text or token sequences in input order.

        Use encode_chat() for conversations. Each request gets its own sampler
        with the supplied settings. The engine must be idle on entry.
        """
        with self._lock:
            self._ready()
            if self._requests:
                raise BridgeError("generate requires an idle engine")
            if isinstance(prompts, str):
                prompts = (prompts,)
            handles = []
            results = {}

            def advance():
                for event in self.step():
                    results[event.handle] = event

            try:
                for i, prompt in enumerate(prompts):
                    if isinstance(prompt, str):
                        ids = self.encode_prompt(prompt)
                    elif isinstance(prompt, Sequence) and not isinstance(
                        prompt, (bytes, bytearray)
                    ):
                        ids = tuple(prompt)
                    else:
                        raise ValueError(
                            "each prompt must be text or a sequence of token IDs"
                        )
                    while len(self._requests) >= self.bridge.max_requests:
                        advance()
                    while True:
                        try:
                            handle = self.submit_tokens(
                                str(i),
                                ids,
                                max_tokens=max_tokens,
                                stream=False,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                seed=seed,
                                stop=stop,
                            )
                        except KVCapacityError:
                            blocked = self.admission_state
                            while blocked == self.admission_state:
                                advance()
                        else:
                            handles.append(handle)
                            break
                while self._requests:
                    advance()
                return [results[h] for h in handles]
            finally:
                # Invalid input or a failing prompt iterator can arrive after
                # earlier rows have started. Retire them before returning control.
                if self._requests and not self.bridge.poisoned:
                    for handle in tuple(self._requests):
                        self.cancel(handle)
                    self.step()

    def cancel(self, handle):
        with self._lock:
            self._ready()
            try:
                self.bridge.cancel(handle)
            except BridgeError:
                raise
            except Exception:
                self.bridge.poisoned = True
                raise

    def step(self):
        with self._lock:
            self._ready()
            if not self._requests:
                return []
            try:
                self.bridge.step()
                return self._collect_events()
            except Exception:
                self.bridge.poisoned = True
                raise

    def _collect_events(self):
        now, events = self.clock(), []
        for handle, record in list(self._requests.items()):
            done = self.bridge.completed.get(handle)
            seen = len(record.tokens)
            if done is not None:
                tokens = tuple(done["token_ids"])
                if tokens[:seen] != tuple(record.tokens):
                    raise BridgeError(
                        "native output prefix or length contract violated"
                    )
                new = tokens[seen:]
                position = done["processed_position"]
                reason = (
                    "cancelled"
                    if done["cancelled"]
                    else "stop"
                    if tokens and tokens[-1] in self.bridge.eos_ids
                    else "length"
                )
            else:
                generated, last_token, position = self.bridge.progress(handle)
                if generated == seen:
                    continue
                if generated != seen + 1:
                    raise BridgeError("target-only native publication count differs")
                new = (last_token,)
                reason = None
            if (
                len(new) > 1
                or seen + len(new) > record.max_tokens
                or (reason == "cancelled" and new)
            ):
                raise BridgeError("native output prefix or length contract violated")
            if new and record.first_token is None:
                record.first_token = now
            record.tokens.extend(new)
            # Without stop strings a final-only request needs just one decode.
            if not record.stream and done is None and record.stop is None:
                continue
            text, matched = record.decode(self.tokenizer, final=done is not None)
            if matched and reason != "cancelled":
                if done is None:
                    done = self.bridge.finish_at_stop(handle)
                    if tuple(done["token_ids"]) != tuple(record.tokens):
                        raise BridgeError("committed tokens changed at text stop")
                reason = "stop"
            if not record.stream and done is None:
                continue
            events.append(
                OutputEvent(
                    handle,
                    new if record.stream else tuple(record.tokens),
                    text,
                    reason,
                    position,
                    record.prompt_tokens,
                    len(record.tokens),
                    now - record.submitted,
                    None
                    if record.first_token is None
                    else record.first_token - record.submitted,
                    0.0 if record.first_token is None else now - record.first_token,
                )
            )
            if done is not None:
                del self._requests[handle]
                del self.bridge.completed[handle]
        if not self._requests:
            # Native running queues may still contain terminal entries
            # until one final scheduling pass. Clear that bookkeeping
            # before reporting the runtime idle or reusing its capacity.
            self.bridge.drain()
        return events

    def finish_plan(self, plan):
        with self._lock:
            self._ready()
            try:
                self.bridge.complete(plan)
                return self._collect_events()
            except Exception:
                self.bridge.poisoned = True
                raise

    def drain(self, *, max_steps=100000):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        for _ in range(max_steps):
            if not self.active_requests:
                return
            yield from self.step()
        if self.active_requests:
            raise BridgeError("runtime exceeded bounded step limit")

    def close(self):
        with self._lock:
            if self.closed:
                return
            if self.bridge.poisoned:
                # No retries after a backend/native failure. Only drop state
                # after a successful fence; CUDA context faults remain explicit.
                self.bridge.backend.synchronize()
                for entry in list(self.bridge.requests.values()):
                    self.bridge.backend.release(entry["handle"], entry["state"])
                self.bridge.requests.clear()
                self.bridge.pending = None
                self.bridge.closed = True
            else:
                self.bridge.close()
            close_backend = getattr(self.bridge.backend, "close", None)
            if close_backend is not None:
                close_backend()
            self.bridge.completed.clear()
            self._requests.clear()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
