"""Shared dense decoder, grouped-query attention and SwiGLU weight layout."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Protocol, Self, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from .ops import down_projection
from .rotary import Llama3Scaling, RotaryEmbedding, apply_rotary_pos_emb
from .weights import CheckpointWeights


class AttentionExecutor(Protocol):
    """Minimal attention dispatch contract for DenseAttention."""

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_meta: object,
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class DenseConfig:
    supported_types: ClassVar[tuple[str, ...]]
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    max_position_embeddings: int
    rope_theta: float
    tie_word_embeddings: bool
    attention_bias: bool
    o_proj_bias: bool
    hidden_act: str
    dtype_name: str | None = None
    rope_scaling: Llama3Scaling | None = None
    layer_types: tuple[str, ...] = ()
    sliding_window: int | None = None

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if not isinstance(data, dict):
            raise ValueError("checkpoint config.json must be a JSON object")

        model_type = data.get("model_type")
        if model_type not in cls.supported_types:
            expected = " and ".join(cls.supported_types)
            raise ValueError(
                f"native backend supports {expected} only, got {model_type!r}"
            )
        if data.get("mlp_bias") or data.get("rope_interleaved"):
            raise ValueError(
                "native decoder requires bias-free MLP and non-interleaved RoPE"
            )
        if data.get("quantization_config"):
            raise ValueError(
                "quantized checkpoints are not supported by the native backend"
            )

        hidden_act = data.get("hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(f"unsupported hidden_act {hidden_act!r}; expected 'silu'")

        vocab_size = _require_positive_int(data, "vocab_size")
        hidden_size = _require_positive_int(data, "hidden_size")
        intermediate_size = _require_positive_int(data, "intermediate_size")
        num_hidden_layers = _require_positive_int(data, "num_hidden_layers")
        layer_types, sliding_window = _attention_layout(data, num_hidden_layers)
        num_attention_heads = _require_positive_int(data, "num_attention_heads")
        if "num_key_value_heads" in data and data["num_key_value_heads"] is None:
            num_key_value_heads = num_attention_heads
        else:
            num_key_value_heads = _require_positive_int(
                data,
                "num_key_value_heads",
                default=8 if model_type == "mistral" else num_attention_heads,
            )
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

        raw_head_dim = data.get("head_dim")
        if raw_head_dim is None:
            if hidden_size % num_attention_heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by num_attention_heads when head_dim is omitted"
                )
            head_dim = hidden_size // num_attention_heads
        else:
            head_dim = _require_positive_int(data, "head_dim")
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be an even integer")

        rms_norm_eps = float(data.get("rms_norm_eps", 1e-6))
        if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        max_position_embeddings = _require_positive_int(
            data, "max_position_embeddings", default=32768
        )

        rope_theta, scaling = _parse_rope(data)
        tie_word_embeddings = bool(data.get("tie_word_embeddings", False))

        if model_type == "qwen2":
            attention_bias = bool(data.get("attention_bias", True))
            o_proj_bias = False
        else:
            attention_bias = bool(data.get("attention_bias", False))
            o_proj_bias = attention_bias

        dtype_name = None
        for key in ("dtype", "torch_dtype"):
            raw_dtype = data.get(key)
            if (
                isinstance(raw_dtype, str)
                and raw_dtype.strip()
                and raw_dtype.strip().lower() != "auto"
            ):
                dtype_name = raw_dtype.strip()
                break

        return cls(
            model_type=model_type,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rope_scaling=scaling,
            layer_types=layer_types,
            sliding_window=sliding_window,
            tie_word_embeddings=tie_word_embeddings,
            attention_bias=attention_bias,
            o_proj_bias=o_proj_bias,
            hidden_act=hidden_act,
            dtype_name=dtype_name,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path) -> Self:
        config_path = Path(checkpoint) / "config.json"
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"failed to read {config_path}: {exc}") from exc
        return cls.from_dict(data)


def _require_positive_int(data: dict, key: str, *, default: int | None = None) -> int:
    raw = data.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return raw


def _attention_layout(data: dict, layers: int) -> tuple[tuple[str, ...], int | None]:
    kinds = data.get("layer_types")
    if kinds is not None and (
        not isinstance(kinds, list)
        or len(kinds) != layers
        or any(k not in ("full_attention", "sliding_attention") for k in kinds)
    ):
        raise ValueError(
            "layer_types must specify full or sliding attention for each layer"
        )
    enabled = data.get("use_sliding_window", False)
    if type(enabled) is not bool:
        raise ValueError("use_sliding_window must be a boolean")
    window = None
    if data["model_type"] == "mistral":
        # Classic Mistral applies one window to every layer. An explicit
        # null disables it. Alternating Ministral checkpoints use another model.
        window = data.get("sliding_window", 4096)
        kind = "sliding_attention" if window is not None else "full_attention"
        if kinds is not None and any(k != kind for k in kinds):
            raise ValueError("Mistral requires one attention type for every layer")
        kinds = [kind] * layers
    elif enabled:
        if data["model_type"] not in ("qwen2", "qwen3"):
            raise ValueError("sliding window attention is unsupported for this model")
        window = data.get("sliding_window", 4096)
        if kinds is None:
            # Qwen uses full attention below max_window_layers. Explicit
            # layer types take precedence over this legacy configuration.
            boundary = data.get("max_window_layers", 28)
            if type(boundary) is not int or boundary < 0:
                raise ValueError("max_window_layers must be a nonnegative integer")
            kinds = [
                "sliding_attention"
                if window is not None and i >= boundary
                else "full_attention"
                for i in range(layers)
            ]
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("sliding window size must be a positive integer")
    if kinds is None:
        kinds = ["full_attention"] * layers
    if "sliding_attention" in kinds and window is None:
        raise ValueError("sliding layers require an enabled sliding window")
    return tuple(kinds), window


def _parse_rope(data: dict) -> tuple[float, Llama3Scaling | None]:
    rope_params = data.get("rope_parameters")
    rope_scaling = data.get("rope_scaling")
    if not isinstance(rope_params, (dict, type(None))) or not isinstance(
        rope_scaling, (dict, type(None))
    ):
        raise ValueError("invalid RoPE parameters")
    if isinstance(rope_params, dict):
        if "full_attention" in rope_params and isinstance(
            rope_params["full_attention"], dict
        ):
            if any(k != "full_attention" for k in rope_params):
                raise ValueError(
                    "per-layer-type RoPE parameters beyond full_attention are not supported"
                )
            rope_cfg = rope_params["full_attention"]
        else:
            rope_cfg = rope_params
    elif isinstance(rope_scaling, dict):
        rope_cfg = rope_scaling
    else:
        rope_cfg = {}

    rope_type = rope_cfg.get("rope_type") or rope_cfg.get("type") or "default"
    scaling = None
    if rope_type == "llama3" and data["model_type"] == "llama":
        scaling = Llama3Scaling.from_dict(rope_cfg)
    elif rope_type != "default":
        raise ValueError(
            f"unsupported RoPE scaling type {rope_type!r} in native backend"
        )
    partial_rotary = rope_cfg.get(
        "partial_rotary_factor", data.get("partial_rotary_factor", 1.0)
    )
    if partial_rotary is not None and float(partial_rotary) != 1.0:
        raise ValueError(
            f"unsupported partial_rotary_factor {partial_rotary!r} in native backend"
        )

    raw_theta = rope_cfg.get("rope_theta", data.get("rope_theta", 10000.0))
    if isinstance(raw_theta, bool) or not isinstance(raw_theta, (int, float)):
        raise ValueError("rope_theta must be a positive number")
    rope_theta = float(raw_theta)
    if not math.isfinite(rope_theta) or rope_theta <= 0:
        raise ValueError("rope_theta must be finite and positive")
    return rope_theta, scaling


class RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        device: str | torch.device = "meta",
        separate_scale: bool = False,
    ):
        super().__init__()
        self.separate_scale = separate_scale
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim, device=device), requires_grad=False)

    @classmethod
    def hidden(cls, config: DenseConfig, *, device: str | torch.device = "meta"):
        # Round before scaling for Qwen2, Llama and on CPU. Preserve the established
        # fused Qwen3 CUDA path, whose BF16 generation depends on this choice.
        return cls(
            config.hidden_size,
            config.rms_norm_eps,
            device=device,
            separate_scale=config.model_type != "qwen3",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            if self.separate_scale or not x.is_cuda:
                return self.weight * F.rms_norm(x, (self.dim,), None, self.eps)
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        input_dtype = x.dtype
        x_f = x.float()
        variance = x_f.pow(2).mean(-1, keepdim=True)
        return self.weight * (x_f * torch.rsqrt(variance + self.eps)).to(input_dtype)


class DenseAttention(nn.Module):
    rotate = staticmethod(apply_rotary_pos_emb)

    def __init__(self, config: DenseConfig, *, device: str | torch.device = "meta"):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_weight = nn.Parameter(
            torch.empty(
                self.q_size + 2 * self.kv_size, config.hidden_size, device=device
            ),
            requires_grad=False,
        )
        if config.attention_bias:
            self.qkv_bias = nn.Parameter(
                torch.empty(self.q_size + 2 * self.kv_size, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("qkv_bias", None)

        self.o_weight = nn.Parameter(
            torch.empty(config.hidden_size, self.q_size, device=device),
            requires_grad=False,
        )
        if config.o_proj_bias:
            self.o_bias = nn.Parameter(
                torch.empty(config.hidden_size, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("o_bias", None)

        if config.model_type == "qwen3":
            self.q_norm: RMSNorm | None = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, device=device
            )
            self.k_norm: RMSNorm | None = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, device=device
            )
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_backend: AttentionExecutor,
        attn_meta: object,
        layer_idx: int,
        linear=F.linear,
    ) -> torch.Tensor:
        total_tokens = hidden_states.shape[0]
        qkv = linear(hidden_states, self.qkv_weight, self.qkv_bias)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.reshape(total_tokens, self.num_heads, self.head_dim)
        k = k.reshape(total_tokens, self.num_kv_heads, self.head_dim)
        v = v.reshape(total_tokens, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = self.rotate(q, k, cos, sin)
        attn_out = attention_backend.forward(layer_idx, q, k, v, attn_meta)
        return linear(attn_out, self.o_weight, self.o_bias)


class DenseMLP(nn.Module):
    def __init__(self, config: DenseConfig, *, device: str | torch.device = "meta"):
        super().__init__()
        self.intermediate_size = config.intermediate_size
        self.gate_up_weight = nn.Parameter(
            torch.empty(
                2 * config.intermediate_size, config.hidden_size, device=device
            ),
            requires_grad=False,
        )
        self.down_weight = nn.Parameter(
            torch.empty(config.hidden_size, config.intermediate_size, device=device),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor, linear=F.linear) -> torch.Tensor:
        gate_up = linear(x, self.gate_up_weight)
        gate, up = gate_up.chunk(2, dim=-1)
        project = down_projection if x.is_cuda else linear
        return project(F.silu(gate) * up, self.down_weight)


class DenseDecoderLayer(nn.Module):
    def __init__(self, config: DenseConfig, *, device: str | torch.device = "meta"):
        super().__init__()
        self.input_layernorm = RMSNorm.hidden(config, device=device)
        self.self_attn = DenseAttention(config, device=device)
        self.post_attention_layernorm = RMSNorm.hidden(config, device=device)
        self.mlp = DenseMLP(config, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_backend: AttentionExecutor,
        attn_meta: object,
        layer_idx: int,
        linear=F.linear,
    ) -> torch.Tensor:
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states),
            cos,
            sin,
            attention_backend,
            attn_meta,
            layer_idx,
            linear,
        )
        hidden_states = hidden_states + attn_out
        mlp_out = self.mlp(self.post_attention_layernorm(hidden_states), linear)
        return hidden_states + mlp_out


class DenseModel(nn.Module):
    """Packed dense transformer backbone without a vocabulary projection."""

    def __init__(
        self,
        config: DenseConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rope_len: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device="meta"
        )
        self.layers = nn.ModuleList(
            [
                DenseDecoderLayer(config, device="meta")
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm.hidden(config)
        initial_rope_len = (
            min(config.max_position_embeddings, max_rope_len)
            if max_rope_len is not None
            else min(config.max_position_embeddings, 2048)
        )
        self.rotary_emb = RotaryEmbedding(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            initial_len=initial_rope_len,
            scaling=config.rope_scaling,
            device=device,
            dtype=dtype,
        )

    def enable_metal(self, kernels):
        for layer in self.layers:
            layer.self_attn.rotate = kernels.rotary

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        max_pos: int,
        attention_backend: AttentionExecutor,
        attn_meta: object,
        *,
        gather_indices: torch.Tensor | None = None,
        linear=F.linear,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, max_pos)
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states, cos, sin, attention_backend, attn_meta, layer_idx, linear
            )
        if gather_indices is not None:
            if gather_indices.numel() == 0:
                return hidden_states.new_empty((0, hidden_states.shape[-1]))
            hidden_states = hidden_states.index_select(0, gather_indices)
        return self.norm(hidden_states)


class _OutputProjection(nn.Linear):
    def forward(self, input, *, linear=F.linear):
        return linear(input, self.weight, self.bias)


class DenseForCausalLM(nn.Module):
    """Dense causal LM exposing base_model and lm_head."""

    def __init__(
        self,
        config: DenseConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rope_len: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.model = DenseModel(
            config, device=device, dtype=dtype, max_rope_len=max_rope_len
        )
        self.lm_head = _OutputProjection(
            config.hidden_size, config.vocab_size, bias=False, device="meta"
        )

    @property
    def base_model(self) -> DenseModel:
        return self.model

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    @property
    def device(self) -> torch.device:
        return self.model.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        max_pos: int,
        attention_backend: AttentionExecutor,
        attn_meta: object,
        *,
        gather_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.model(
            input_ids,
            positions,
            max_pos,
            attention_backend,
            attn_meta,
            gather_indices=gather_indices,
        )
        if hidden.shape[0] == 0:
            return hidden.new_empty((0, self.config.vocab_size))
        return self.lm_head(hidden)


Model = TypeVar("Model", bound=DenseForCausalLM)


def load_dense_model(
    cls: type[Model],
    config: DenseConfig,
    checkpoint: str | Path,
    device: str | torch.device,
    *,
    dtype: str | torch.dtype = "auto",
    max_rope_len: int | None = None,
) -> Model:
    """Read each layer directly into the packed decoder."""
    if max_rope_len is not None and max_rope_len > config.max_position_embeddings:
        raise ValueError("configured token capacity exceeds the model context limit")
    with CheckpointWeights(
        checkpoint, device, dtype=dtype, config_dtype=config.dtype_name
    ) as weights:
        config = replace(
            config,
            attention_bias="model.layers.0.self_attn.q_proj.bias" in weights,
            o_proj_bias="model.layers.0.self_attn.o_proj.bias" in weights,
        )
        model = cls(
            config,
            device=weights.device,
            dtype=weights.dtype,
            max_rope_len=max_rope_len,
        )
        hidden = config.hidden_size
        intermediate = config.intermediate_size
        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim
        model.model.embed_tokens.weight = weights.weight(
            "model.embed_tokens.weight", config.vocab_size, hidden
        )

        for idx, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{idx}"
            layer.input_layernorm.weight = weights.weight(
                f"{prefix}.input_layernorm.weight", hidden
            )
            layer.post_attention_layernorm.weight = weights.weight(
                f"{prefix}.post_attention_layernorm.weight", hidden
            )
            attn = layer.self_attn
            attn.qkv_weight = weights.qkv(prefix, q_size, kv_size, hidden)
            if config.attention_bias:
                attn.qkv_bias = weights.qkv(prefix, q_size, kv_size, None)
            attn.o_weight = weights.weight(
                f"{prefix}.self_attn.o_proj.weight", hidden, q_size
            )
            if config.o_proj_bias:
                attn.o_bias = weights.weight(f"{prefix}.self_attn.o_proj.bias", hidden)
            if config.model_type == "qwen3":
                attn.q_norm.weight = weights.weight(
                    f"{prefix}.self_attn.q_norm.weight", config.head_dim
                )
                attn.k_norm.weight = weights.weight(
                    f"{prefix}.self_attn.k_norm.weight", config.head_dim
                )
            layer.mlp.gate_up_weight = weights.gate_up(prefix, intermediate, hidden)
            layer.mlp.down_weight = weights.weight(
                f"{prefix}.mlp.down_proj.weight", hidden, intermediate
            )

        model.model.norm.weight = weights.weight("model.norm.weight", hidden)
        model.lm_head.weight = weights.output_weight(
            model.model.embed_tokens.weight, config.tie_word_embeddings
        )
        weights.check_complete()
    return model.eval()
