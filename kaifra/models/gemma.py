"""Packed Gemma 3 text execution with alternating local and global attention."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .ops import down_projection
from .rotary import RotaryEmbedding, apply_rotary_pos_emb
from .runner import BatchedTextBackend
from .weights import CheckpointWeights

# On PyTorch 2.15 MPS, the reduction kernel for Q/K changes at this
# tensor size, even though the reduction itself is only over head_dim.
_MPS_REDUCTION_THRESHOLD = 1 << 16


class _GemmaNorm(nn.Module):
    def __init__(self, offset, eps):
        super().__init__()
        # Gemma applies the learned offset in FP32 before casting back.
        self.register_buffer("scale", 1.0 + offset.float())
        self.eps = eps
        self.metal = None

    def forward(self, x, unshared_tokens=0):
        values = x.float()
        squares = values.square()
        # Keep the unshared reduction order without repeating projections,
        # attention or KV writes. Added rows never contribute to real heads.
        if unshared_tokens and squares.numel() < _MPS_REDUCTION_THRESHOLD:
            rows = math.ceil(_MPS_REDUCTION_THRESHOLD / (x.size(1) * x.size(2)))
            if unshared_tokens >= rows:
                squares = F.pad(squares, (0, 0, 0, 0, 0, rows - x.size(0)))
        mean_square = squares.mean(-1, keepdim=True)
        if unshared_tokens:
            mean_square = mean_square[: x.size(0)]
        if self.metal is not None:
            return self.metal.normalize(x, self.scale, self.eps, mean_square)
        # Match Gemma's reduction order. A fused rms_norm can change a
        # close BF16 argmax, including the choice between text and EOS.
        inv_rms = torch.rsqrt(mean_square + self.eps)
        return (values * inv_rms * self.scale).to(x.dtype)


class _GemmaLayer(nn.Module):
    rotate = staticmethod(apply_rotary_pos_emb)

    def __init__(self, config, weights: CheckpointWeights, index: int):
        super().__init__()
        from transformers.activations import ACT2FN

        prefix = f"model.layers.{index}"
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        q_size = self.head_dim * config.num_attention_heads
        kv_size = self.head_dim * config.num_key_value_heads
        self.splits = (q_size, kv_size, kv_size)
        self.qkv = weights.qkv(prefix, q_size, kv_size, hidden)
        self.o_weight = weights.weight(
            f"{prefix}.self_attn.o_proj.weight", hidden, q_size
        )
        self.qkv_bias = self.o_bias = None
        if config.attention_bias:
            self.qkv_bias = weights.qkv(prefix, q_size, kv_size, None)
            self.o_bias = weights.weight(f"{prefix}.self_attn.o_proj.bias", hidden)

        def norm(name, width=hidden):
            return _GemmaNorm(
                weights.weight(f"{prefix}.{name}.weight", width), config.rms_norm_eps
            )

        self.q_norm = norm("self_attn.q_norm", self.head_dim)
        self.k_norm = norm("self_attn.k_norm", self.head_dim)
        self.input_norm = norm("input_layernorm")
        self.post_attn = norm("post_attention_layernorm")
        self.pre_ffn = norm("pre_feedforward_layernorm")
        self.post_ffn = norm("post_feedforward_layernorm")
        self.gate_up = weights.gate_up(prefix, config.intermediate_size, hidden)
        self.act = ACT2FN[config.hidden_activation]
        self.down_weight = weights.weight(
            f"{prefix}.mlp.down_proj.weight", hidden, config.intermediate_size
        )

    def forward(self, x, rope, attention, meta, index, unshared_tokens):
        qkv = F.linear(self.input_norm(x), self.qkv, self.qkv_bias)
        q, k, v = (
            t.unflatten(-1, (-1, self.head_dim)) for t in qkv.split(self.splits, -1)
        )
        q, k = self.rotate(
            self.q_norm(q, unshared_tokens), self.k_norm(k, unshared_tokens), *rope
        )
        context = attention.forward(index, q, k, v, meta)
        x = x + self.post_attn(F.linear(context, self.o_weight, self.o_bias))
        gate, up = F.linear(self.pre_ffn(x), self.gate_up).chunk(2, dim=-1)
        features = self.act(gate) * up
        projected = down_projection(features, self.down_weight)
        return x + self.post_ffn(projected)


class _GemmaModel(nn.Module):
    def __init__(self, config, weights: CheckpointWeights, capacity: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device="meta"
        )
        self.embed_tokens.weight = weights.weight(
            "model.embed_tokens.weight", config.vocab_size, config.hidden_size
        )
        # Round the scale to the embedding dtype before multiplication.
        self.register_buffer(
            "embed_scale",
            torch.tensor(
                math.sqrt(config.hidden_size),
                device=weights.device,
                dtype=weights.dtype,
            ),
        )
        self.layers = nn.ModuleList(
            _GemmaLayer(config, weights, i) for i in range(config.num_hidden_layers)
        )
        self.norm = _GemmaNorm(
            weights.weight("model.norm.weight", config.hidden_size), config.rms_norm_eps
        )
        self.layer_types = tuple(config.layer_types)
        self.rotary = nn.ModuleDict(
            {
                kind: RotaryEmbedding(
                    config.head_dim,
                    config.max_position_embeddings,
                    config.rope_parameters[kind]["rope_theta"],
                    initial_len=capacity,
                    device=torch.device("cpu"),
                    dtype=weights.dtype,
                ).to(weights.device)
                for kind in sorted(set(self.layer_types))
            }
        )

    def enable_metal(self, kernels):
        for layer in self.layers:
            layer.rotate = kernels.rotary
        for module in self.modules():
            if isinstance(module, _GemmaNorm):
                module.metal = kernels

    def forward(
        self,
        input_ids,
        positions,
        max_pos,
        attention,
        meta,
        *,
        gather_indices=None,
        unshared_tokens=0,
    ):
        hidden = self.embed_tokens(input_ids) * self.embed_scale
        tables = {kind: rope(positions, max_pos) for kind, rope in self.rotary.items()}
        for i, layer in enumerate(self.layers):
            hidden = layer(
                hidden, tables[self.layer_types[i]], attention, meta, i, unshared_tokens
            )
        if gather_indices is not None:
            if gather_indices.numel() == 0:
                return hidden.new_empty((0, hidden.shape[-1]))
            hidden = hidden.index_select(0, gather_indices)
        return self.norm(hidden)


class NativeGemmaForCausalLM(nn.Module):
    """Gemma 3 text with a scaled embedding and optional tied output head."""

    def __init__(self, config, weights: CheckpointWeights, capacity: int):
        super().__init__()
        self.config = config
        self.base_model = _GemmaModel(config, weights, capacity)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, device="meta"
        )
        self.lm_head.weight = weights.output_weight(
            self.base_model.embed_tokens.weight, config.tie_word_embeddings
        )

    @property
    def device(self):
        return self.lm_head.weight.device

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self, input_ids, positions, max_pos, attention, meta, *, gather_indices=None
    ):
        hidden = self.base_model(
            input_ids,
            positions,
            max_pos,
            attention,
            meta,
            gather_indices=gather_indices,
        )
        if hidden.shape[0] == 0:
            return hidden.new_empty((0, self.config.vocab_size))
        return self.lm_head(hidden)


@torch.no_grad()
def load_native_gemma_backend(
    checkpoint: str | Path,
    device: str | torch.device,
    capacity: int,
    *,
    dtype: str | torch.dtype = "auto",
    cuda_graph: bool = False,
    prefix_cache: bool = False,
    attention_impl: str = "auto",
    kv_layout: str = "static",
    share_prefill: bool = False,
    kv_cache_bytes: int | None = None,
) -> BatchedTextBackend:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    if config.model_type != "gemma3_text":
        raise ValueError("expected a gemma3_text checkpoint")
    if type(capacity) is not int or not 1 <= capacity <= config.max_position_embeddings:
        raise ValueError("invalid capacity for Gemma context limit")
    if (
        getattr(config, "quantization_config", None)
        or config.use_bidirectional_attention
    ):
        raise ValueError("native Gemma requires unquantized causal text weights")
    if (
        config.attn_logit_softcapping is not None
        or config.final_logit_softcapping is not None
    ):
        raise ValueError("native Gemma does not support logit softcapping")
    if config.num_attention_heads % config.num_key_value_heads or config.head_dim % 2:
        raise ValueError("invalid Gemma attention dimensions")
    if (
        not math.isfinite(config.query_pre_attn_scalar)
        or config.query_pre_attn_scalar <= 0
    ):
        raise ValueError("query_pre_attn_scalar must be finite and positive")
    kinds = set(config.layer_types)
    if len(config.layer_types) != config.num_hidden_layers or not kinds <= {
        "full_attention",
        "sliding_attention",
    }:
        raise ValueError("invalid Gemma layer_types")
    for kind in kinds:
        rope = config.rope_parameters[kind]
        if rope["rope_type"] != "default" or rope.get("partial_rotary_factor", 1) != 1:
            raise ValueError("native Gemma requires default, full-width RoPE")
    if "sliding_attention" in kinds and (
        type(config.sliding_window) is not int or config.sliding_window < 1
    ):
        raise ValueError("sliding_window must be a positive integer")

    with CheckpointWeights(
        checkpoint, device, dtype=dtype, config_dtype=config.dtype
    ) as weights:
        model = NativeGemmaForCausalLM(config, weights, capacity).eval()
        weights.check_complete()
    return BatchedTextBackend(
        model,
        capacity,
        cuda_graph=cuda_graph,
        prefix_cache=prefix_cache,
        attention_impl=attention_impl,
        kv_layout=kv_layout,
        share_prefill=share_prefill,
        kv_cache_bytes=kv_cache_bytes,
    )
