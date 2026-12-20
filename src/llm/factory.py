"""LLM factory: picks the provider and reads its settings from the environment."""
import os

from .base import BaseLLM
from .claude import DEFAULT_MODEL as ANTHROPIC_DEFAULT_MODEL, AnthropicLLM
from .ollama import OllamaLLM

ENVIRONMENTS = ("local", "dev", "gcp", "production")
PROVIDERS = ("ollama", "anthropic")
OLLAMA_DEFAULT_MODEL = "codellama:13b"


def default_model(provider: str) -> str:
    """The model a provider uses when none is given: its *_MODEL variable or the built-in default."""
    if provider == "anthropic":
        return os.getenv("ANTHROPIC_MODEL", ANTHROPIC_DEFAULT_MODEL)
    return os.getenv("OLLAMA_MODEL", OLLAMA_DEFAULT_MODEL)


def resolve_provider(provider: str | None = None) -> str:
    """The provider name, from the argument or LLM_PROVIDER (default 'ollama')."""
    name = (provider or os.getenv("LLM_PROVIDER") or "ollama").strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider {name!r}; use one of: {', '.join(PROVIDERS)}")
    return name


def _number(var: str, default: str, kind=float, minimum: float = 0):
    raw = os.getenv(var, default)
    try:
        value = kind(raw)
    except ValueError:
        unit = "a number of seconds" if kind is float else "a whole number"
        raise ValueError(f"{var} must be {unit}, got {raw!r}")
    if value < minimum:
        raise ValueError(f"{var} must be at least {minimum}, got {raw!r}")
    return value


def get_llm(env: str | None = None, model: str | None = None, provider: str | None = None) -> BaseLLM:
    """Get an LLM client configured from the environment.

    LLM_PROVIDER     ollama (default) or anthropic; the `provider` argument overrides it
    LLM_MAX_RETRIES  retries after a failed request, with exponential backoff (default 2)

    Ollama:
      OLLAMA_HOST     (default http://localhost:11434)
      OLLAMA_MODEL    (default codellama:13b)
      OLLAMA_TIMEOUT  seconds to wait for one response (default 120)

    Anthropic:
      ANTHROPIC_API_KEY  read by the SDK (an `ant auth login` profile also works)
      ANTHROPIC_MODEL    (default claude-opus-5-5)
      ANTHROPIC_TIMEOUT  seconds to wait for one response (default 120)
      ANTHROPIC_EFFORT   low, medium (default), high, xhigh or max; empty to omit
                         for models that don't accept effort

    `model` overrides the provider's *_MODEL variable. `env` ('local', 'dev',
    'gcp' or 'production', default from ENVIRONMENT) is validated but does not
    change the provider.
    """
    if env is None:
        env = os.getenv("ENVIRONMENT", "local")
    if env not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {env}")

    name = resolve_provider(provider)
    max_retries = _number("LLM_MAX_RETRIES", "2", kind=int)

    if name == "anthropic":
        return AnthropicLLM(
            model=model or default_model(name),
            timeout=_number("ANTHROPIC_TIMEOUT", "120"),
            max_retries=max_retries,
            effort=os.getenv("ANTHROPIC_EFFORT", "medium").strip() or None,
        )

    return OllamaLLM(
        model=model or default_model(name),
        host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        timeout=_number("OLLAMA_TIMEOUT", "120"),
        max_retries=max_retries,
    )
