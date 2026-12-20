"""LLM factory for environment-based selection."""
import os
from .base import BaseLLM
from .ollama import OllamaLLM

ENVIRONMENTS = ("local", "dev", "gcp", "production")


def get_llm(env: str | None = None, model: str | None = None) -> BaseLLM:
    """Get an LLM instance based on environment.

    Every environment currently uses Ollama, configured by:
      OLLAMA_HOST     (default http://localhost:11434)
      OLLAMA_MODEL    (default codellama:13b; the `model` argument overrides it)
      OLLAMA_TIMEOUT  request timeout in seconds (default 120)

    Args:
        env: Environment name ('local', 'dev', 'gcp' or 'production').
             If None, uses the ENVIRONMENT env var (default 'local').
        model: Ollama model name; overrides OLLAMA_MODEL.

    Returns:
        BaseLLM instance
    """
    if env is None:
        env = os.getenv("ENVIRONMENT", "local")
    if env not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {env}")

    raw_timeout = os.getenv("OLLAMA_TIMEOUT", "120")
    try:
        timeout = float(raw_timeout)
    except ValueError:
        raise ValueError(f"OLLAMA_TIMEOUT must be a number of seconds, got {raw_timeout!r}")

    return OllamaLLM(
        model=model or os.getenv("OLLAMA_MODEL", "codellama:13b"),
        host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        timeout=timeout,
    )
