"""Tiny local checkpoints and device selection for native model tests."""

import importlib.util
import json
from pathlib import Path

from kaifra.scheduler import RequestHandle

HAS_ML_STACK = all(
    importlib.util.find_spec(name) for name in ("torch", "safetensors", "transformers")
)


def make_handle(slot: int, request_id: str, generation: int = 1) -> RequestHandle:
    return RequestHandle("test-owner", slot, generation, request_id)


def devices_to_test() -> list[str]:
    import torch

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def build_qwen_checkpoint(
    directory: Path,
    *,
    model_type: str,
    tie_word_embeddings: bool,
    seed: int,
    head_dim: int | None = None,
    attention_bias: bool | None = None,
    rope_theta: float = 10000.0,
    sharded: bool = False,
):
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    common = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_word_embeddings,
    )
    if model_type == "qwen2":
        cfg = Qwen2Config(**common)
        model = Qwen2ForCausalLM(cfg).eval().to(torch.float32)
    elif model_type == "qwen3":
        q3_kwargs = dict(common)
        if head_dim is not None:
            q3_kwargs["head_dim"] = head_dim
        if attention_bias is not None:
            q3_kwargs["attention_bias"] = attention_bias
        cfg = Qwen3Config(**q3_kwargs)
        model = Qwen3ForCausalLM(cfg).eval().to(torch.float32)
    else:
        raise ValueError(f"unexpected model_type {model_type}")

    # Ensure nontrivial weights across norms, biases, and projections.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(torch.ones_like(param) + 0.1 * torch.randn_like(param))
            elif name.endswith(".bias"):
                param.copy_(0.05 * torch.randn_like(param))
        if tie_word_embeddings:
            model.tie_weights()

    if not sharded:
        model.save_pretrained(directory, safe_serialization=True)
    else:
        cfg.save_pretrained(directory)
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        if tie_word_embeddings and "lm_head.weight" in state:
            del state["lm_head.weight"]
        keys = sorted(state.keys())
        mid = len(keys) // 2
        shard1 = {k: state[k] for k in keys[:mid]}
        shard2 = {k: state[k] for k in keys[mid:]}
        save_file(shard1, str(directory / "model-00001-of-00002.safetensors"))
        save_file(shard2, str(directory / "model-00002-of-00002.safetensors"))
        weight_map = {
            **{k: "model-00001-of-00002.safetensors" for k in shard1},
            **{k: "model-00002-of-00002.safetensors" for k in shard2},
        }
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )

    return model
