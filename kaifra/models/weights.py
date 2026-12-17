"""Validated loading and packing of local dense safetensors checkpoints."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(
    dtype: str | torch.dtype | None,
    config_dtype_name: str | None,
    fallback_dtype: torch.dtype,
) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"unsupported torch dtype {dtype!r}")
        return dtype
    if dtype is None or (isinstance(dtype, str) and dtype.lower() == "auto"):
        if config_dtype_name is not None:
            normalized = config_dtype_name.removeprefix("torch.").lower()
            if normalized in _DTYPE_MAP:
                return _DTYPE_MAP[normalized]
        if fallback_dtype in (torch.bfloat16, torch.float16, torch.float32):
            return fallback_dtype
        raise ValueError(f"unsupported checkpoint tensor dtype {fallback_dtype!r}")
    if isinstance(dtype, str):
        normalized = dtype.removeprefix("torch.").lower()
        if normalized in _DTYPE_MAP:
            return _DTYPE_MAP[normalized]
    raise ValueError(f"unsupported dtype specification {dtype!r}")


class CheckpointWeights:
    """Read single-file or sharded local safetensors checkpoints on demand."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | torch.device,
        *,
        dtype: str | torch.dtype,
        config_dtype: str | torch.dtype | None,
    ):
        self.checkpoint = Path(checkpoint).resolve()
        self.device = torch.device(device)
        self._consumed: set[str] = set()
        self._stack = ExitStack()
        self._handles: dict[Path, object] = {}
        self._key_to_path: dict[str, Path] = {}

        single = self.checkpoint / "model.safetensors"
        index_path = self.checkpoint / "model.safetensors.index.json"
        if single.is_file():
            with safe_open(str(single), framework="pt", device="cpu") as handle:
                self._key_to_path = dict.fromkeys(handle.keys(), single)
        elif index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index["weight_map"]
            except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"invalid safetensors index {index_path}: {exc}"
                ) from exc
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"empty weight_map in {index_path}")
            for key, shard_name in weight_map.items():
                if not isinstance(shard_name, str) or not shard_name.endswith(
                    ".safetensors"
                ):
                    raise ValueError(f"invalid shard entry {shard_name!r}")
                shard_path = (self.checkpoint / shard_name).resolve()
                try:
                    shard_path.relative_to(self.checkpoint)
                except ValueError as exc:
                    raise ValueError(
                        f"shard path escapes checkpoint directory: {shard_name!r}"
                    ) from exc
                if not shard_path.is_file():
                    raise ValueError(f"missing safetensors shard {shard_path}")
                self._key_to_path[key] = shard_path
        else:
            raise ValueError(
                f"no model.safetensors or model.safetensors.index.json found in {self.checkpoint}"
            )

        norm = self._key_to_path.get("model.norm.weight")
        if norm is None:
            raise ValueError("missing weight 'model.norm.weight'")
        with safe_open(str(norm), framework="pt", device="cpu") as handle:
            if "model.norm.weight" not in handle.keys():
                raise ValueError("missing weight 'model.norm.weight'")
            sample_dtype = handle.get_tensor("model.norm.weight").dtype
        self.dtype = resolve_dtype(
            dtype, str(config_dtype) if config_dtype is not None else None, sample_dtype
        )

    def _open_shard(self, path: Path):
        handle = self._handles.get(path)
        if handle is None:
            handle = self._stack.enter_context(
                safe_open(str(path), framework="pt", device="cpu")
            )
            self._handles[path] = handle
        return handle

    def __enter__(self) -> CheckpointWeights:
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()
        self._handles.clear()

    def __contains__(self, key: str) -> bool:
        return key in self._key_to_path

    def _read(self, key: str, shape: tuple[int, ...]) -> torch.Tensor:
        path = self._key_to_path.get(key)
        if path is None:
            raise ValueError(f"missing weight {key!r}")
        handle = self._open_shard(path)
        tensor = handle.get_tensor(key)
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"weight {key!r} has shape {tuple(tensor.shape)}, expected {shape}"
            )
        if not tensor.is_floating_point():
            raise ValueError(f"weight {key!r} must be floating point")
        self._consumed.add(key)
        return tensor

    def _parameter(self, tensor: torch.Tensor) -> nn.Parameter:
        return nn.Parameter(
            tensor.to(device=self.device, dtype=self.dtype), requires_grad=False
        )

    def weight(self, key: str, *shape: int) -> nn.Parameter:
        return self._parameter(self._read(key, shape))

    def qkv(
        self, prefix: str, q_size: int, kv_size: int, hidden: int | None
    ) -> nn.Parameter:
        # A bias is packed in exactly the same head order as the matrix.
        suffix = "bias" if hidden is None else "weight"
        tensors = [
            self._read(
                f"{prefix}.self_attn.{name}_proj.{suffix}",
                (size,) if hidden is None else (size, hidden),
            )
            for name, size in (("q", q_size), ("k", kv_size), ("v", kv_size))
        ]
        return self._parameter(torch.cat(tensors))

    def gate_up(self, prefix: str, intermediate: int, hidden: int) -> nn.Parameter:
        shape = (intermediate, hidden)
        gate = self._read(f"{prefix}.mlp.gate_proj.weight", shape)
        up = self._read(f"{prefix}.mlp.up_proj.weight", shape)
        return self._parameter(torch.cat((gate, up)))

    def output_weight(self, embedding: nn.Parameter, tied: bool) -> nn.Parameter:
        if not tied:
            return self.weight("lm_head.weight", *embedding.shape)
        if "lm_head.weight" in self:
            self._read("lm_head.weight", tuple(embedding.shape))
        return embedding

    def check_complete(self) -> None:
        leftover = sorted(
            key
            for key in self._key_to_path.keys() - self._consumed
            if not key.endswith(".rotary_emb.inv_freq")
        )
        if leftover:
            preview = ", ".join(leftover[:5])
            raise ValueError(
                f"unexpected weights in checkpoint ({len(leftover)}): {preview}"
            )
