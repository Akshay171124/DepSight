"""Ollama LLM integration for local deployment."""
import asyncio
import random
import time

import httpx

from .base import BaseLLM, LLMError, LLMResponse

# Same backoff bounds as the Anthropic SDK: 0.5 s, 1 s, 2 s ... capped at 8 s.
INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0
RETRY_STATUS = {429, 500, 502, 503, 504}


def retry_delay(retry: int) -> float:
    """Seconds to wait before retry number `retry` (0-based), with jitter."""
    return min(INITIAL_RETRY_DELAY * 2 ** retry, MAX_RETRY_DELAY) * random.uniform(0.75, 1.0)


class OllamaLLM(BaseLLM):
    """Local Ollama LLM integration."""

    provider_name = "Ollama"

    def __init__(
        self,
        model: str = "codellama:13b",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,  # tests pass a fake
    ):
        self.model = model
        self.host = host
        self.timeout = timeout
        self.max_retries = max_retries
        self._transport = transport
        self._sleep = asyncio.sleep

    def setup_hint(self) -> str:
        return f"Make sure Ollama is running (`ollama serve`) and `{self.model}` is pulled."

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout, transport=self._transport)

    async def generate(self, prompt: str, system: str = "") -> LLMResponse:
        """Generate a response. Retries connection failures, 429 and 5xx.

        A read timeout is not retried: it usually means the model is too slow
        for OLLAMA_TIMEOUT, and retrying would multiply the wait.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": 0.3, "top_p": 0.9},
        }
        start = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            try:
                async with self._client(self.timeout) as client:
                    response = await client.post(f"{self.host}/api/generate", json=payload)
                if response.status_code in RETRY_STATUS and attempts <= self.max_retries:
                    await self._sleep(retry_delay(attempts - 1))
                    continue
                if response.is_error:
                    raise LLMError(
                        self.provider_name,
                        f"HTTPStatusError {response.status_code}",
                        _error_body(response),
                        attempts,
                    )
                data = response.json()
                break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
                if attempts <= self.max_retries:
                    await self._sleep(retry_delay(attempts - 1))
                    continue
                raise LLMError(self.provider_name, type(e).__name__, str(e), attempts) from e
            except httpx.TimeoutException as e:
                raise LLMError(
                    self.provider_name, type(e).__name__,
                    str(e) or f"no response within {self.timeout:g} s", attempts,
                ) from e
            except httpx.HTTPError as e:
                raise LLMError(self.provider_name, type(e).__name__, str(e), attempts) from e
            except LLMError:
                raise
            except Exception as e:  # e.g. a body that is not JSON
                raise LLMError(self.provider_name, type(e).__name__, str(e), attempts) from e

        return LLMResponse(
            content=data.get("response", ""),
            model=self.model,
            provider=self.provider_name,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_s=time.perf_counter() - start,
            stop_reason=data.get("done_reason", ""),
        )

    async def check_health(self) -> bool:
        """Check if Ollama is running."""
        try:
            async with self._client(5.0) as client:
                response = await client.get(f"{self.host}/api/tags")
                return response.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            # Expected when Ollama is not running
            return False
        except Exception as e:
            print(f"Error checking Ollama status: {e}")
            return False

    async def list_models(self) -> list[str]:
        """List available models."""
        try:
            async with self._client(5.0) as client:
                response = await client.get(f"{self.host}/api/tags")
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
        except (httpx.ConnectError, httpx.TimeoutException):
            return []
        except Exception as e:
            print(f"Error listing Ollama models: {e}")
            return []


def _error_body(response: httpx.Response) -> str:
    """Ollama's {"error": "..."} message, or the start of the body."""
    try:
        return str(response.json().get("error", ""))[:300]
    except ValueError:
        return response.text[:300]
