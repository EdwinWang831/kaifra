"""Classic Mistral text checkpoints with uniform sliding or full attention."""

from functools import partial

from .dense import DenseConfig, DenseForCausalLM
from .runner import load_dense_backend


class MistralConfig(DenseConfig):
    supported_types = ("mistral",)


class NativeMistralForCausalLM(DenseForCausalLM):
    """Dense Mistral decoder with one attention policy for every layer."""


load_native_mistral_backend = partial(
    load_dense_backend, MistralConfig, NativeMistralForCausalLM
)
