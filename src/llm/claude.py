"""Anthropic (Claude) LLM integration."""
import time
from typing import Any, Callable

import anthropic

from .base import BaseLLM, LLMError, LLMResponse

DEFAULT_MODEL = "claude-opus-5-5"

# Models that accept server-side refusal fallbacks. With fallbacks="default",
# a request a safety classifier declines is re-run on a fallback model in the
# same call instead of coming back empty.
FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLM(BaseLLM):
    """Claude via the official Anthropic SDK.

    Credentials come from ANTHROPIC_API_KEY (or an `ant auth login` profile),
    resolved by the SDK. Retries with exponential backoff are the SDK's own:
    408, 409, 429, 5xx, connection errors and timeouts, honouring retry-after.
    """

    provider_name = "Anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        timeout: float = 120.0,
        max_retries: int = 2,
        max_tokens: int = 16000,
        effort: str | None = "medium",
        client_factory: Callable[..., Any] | None = None,  # tests pass a fake
    ):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.effort = effort or None
        self._client_factory = client_factory or anthropic.AsyncAnthropic

    def setup_hint(self) -> str:
        return (
            "Check ANTHROPIC_API_KEY (or run `ant auth login`) and that "
            f"ANTHROPIC_MODEL={self.model} is a model your account can use."
        )

    def _request(self, prompt: str, system: str) -> dict:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            params["system"] = system
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        return params

    async def generate(self, prompt: str, system: str = "") -> LLMResponse:
        params = self._request(prompt, system)
        start = time.perf_counter()
        try:
            # A new client per call: generate_sync() runs each call in its own
            # event loop, and an async HTTP client cannot move between loops.
            async with self._client_factory(timeout=self.timeout, max_retries=self.max_retries) as client:
                if self.model in FALLBACK_MODELS:
                    message = await client.beta.messages.create(
                        betas=[FALLBACK_BETA], fallbacks="default", **params
                    )
                else:
                    message = await client.messages.create(**params)
        except anthropic.APIStatusError as e:
            raise LLMError(self.provider_name, f"{type(e).__name__} {e.status_code}", _short(e.message)) from e
        except anthropic.APITimeoutError as e:
            detail = f"no response within {self.timeout:g} s ({self.max_retries} retries)"
            raise LLMError(self.provider_name, type(e).__name__, detail) from e
        except Exception as e:  # connection errors, and the SDK's TypeError when no credentials are found
            raise LLMError(self.provider_name, type(e).__name__, _short(str(e))) from e
        latency = time.perf_counter() - start

        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise LLMError(self.provider_name, "Refusal", f"request declined (category: {category})")

        usage = message.usage
        input_tokens = (
            (usage.input_tokens or 0)
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
            + (getattr(usage, "cache_read_input_tokens", 0) or 0)
        )
        return LLMResponse(
            content="".join(b.text for b in message.content if b.type == "text"),
            model=message.model,  # the fallback model, if one served the request
            provider=self.provider_name,
            input_tokens=input_tokens,
            output_tokens=usage.output_tokens or 0,
            latency_s=latency,
            stop_reason=message.stop_reason or "",
        )


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"
