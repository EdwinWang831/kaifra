"""Compatibility entry points for Gemma 3 text serving."""

from .text import CausalLMBackend as GemmaBackend
from .text import ChatTokenizer as GemmaTokenizer
from .text import RequestCache as GemmaState
from .text import open_text_service

__all__ = ["GemmaBackend", "GemmaState", "GemmaTokenizer", "open_gemma_service"]


def open_gemma_service(config):
    return open_text_service(config, required_model_type="gemma3_text")
