"""Base LLM interface shared by every provider."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Response from an LLM."""
    content: str
    model: str
    provider: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0  # wall-clock time of generate(), retries included
    stop_reason: str = ""

    @property
    def tokens_used(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMError(RuntimeError):
    """A failed LLM request, naming the provider and the underlying exception type.

    str(err) reads like "Ollama ReadTimeout: no response within 120 s".
    """

    def __init__(self, provider: str, error_type: str, detail: str = "", attempts: int = 1):
        self.provider = provider
        self.error_type = error_type
        self.detail = detail
        self.attempts = attempts
        message = f"{provider} {error_type}"
        if detail:
            message += f": {detail}"
        if attempts > 1:
            message += f" (after {attempts} attempts)"
        super().__init__(message)


def describe_error(err: BaseException) -> str:
    """One-line description of an error for CLI and UI messages."""
    if isinstance(err, LLMError):
        return str(err)
    return f"{type(err).__name__}: {err}"


class BaseLLM(ABC):
    """Abstract base class for LLM integrations."""

    provider_name: str = "LLM"
    model: str = ""

    @abstractmethod
    async def generate(self, prompt: str, system: str = "") -> LLMResponse:
        """Generate a response from the LLM. Raises LLMError on failure."""

    def generate_sync(self, prompt: str, system: str = "") -> LLMResponse:
        """Synchronous wrapper for generate."""
        import asyncio
        return asyncio.run(self.generate(prompt, system))

    def setup_hint(self) -> str:
        """What to check when a request fails, shown under the error."""
        return ""
