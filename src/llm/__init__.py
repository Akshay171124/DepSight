"""LLM module: one interface over the Ollama and Anthropic providers."""
from .base import BaseLLM, LLMError, LLMResponse, describe_error
from .claude import AnthropicLLM
from .ollama import OllamaLLM
from .factory import PROVIDERS, default_model, get_llm, resolve_provider

__all__ = [
    "BaseLLM", "LLMError", "LLMResponse", "describe_error",
    "AnthropicLLM", "OllamaLLM",
    "PROVIDERS", "default_model", "get_llm", "resolve_provider",
]
