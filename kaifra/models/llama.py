"""Dense Llama text checkpoints with default or Llama 3 rotary positions."""

from functools import partial

from .dense import DenseConfig, DenseForCausalLM
from .runner import load_dense_backend


class LlamaConfig(DenseConfig):
    supported_types = ("llama",)


class NativeLlamaForCausalLM(DenseForCausalLM):
    """Llama decoder with grouped-query attention and SwiGLU."""


load_native_llama_backend = partial(
    load_dense_backend, LlamaConfig, NativeLlamaForCausalLM
)
