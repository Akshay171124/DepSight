"""Offline tests for the LLM providers (src/llm/).

Ollama runs against an httpx MockTransport. Anthropic runs against a fake
client and, for retries and error mapping, against the real SDK with an
httpx2 MockTransport. Nothing here touches the network.
"""
import asyncio
import json
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest
from typer.testing import CliRunner

from src.llm import AnthropicLLM, LLMError, LLMResponse, OllamaLLM, describe_error, get_llm
from src.llm.claude import FALLBACK_BETA
from src.llm.factory import web_providers

ENV_VARS = ("ENVIRONMENT", "RAG_BACKEND", "CDD_WEB_PROVIDERS", "LLM_PROVIDER", "LLM_MAX_RETRIES", "OLLAMA_HOST", "OLLAMA_MODEL",
            "OLLAMA_TIMEOUT", "ANTHROPIC_MODEL", "ANTHROPIC_TIMEOUT", "ANTHROPIC_EFFORT")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- factory

class TestFactory:
    def test_ollama_is_the_default(self):
        llm = get_llm()
        assert isinstance(llm, OllamaLLM)
        assert llm.max_retries == 2

    def test_llm_provider_selects_anthropic(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
        llm = get_llm()
        assert isinstance(llm, AnthropicLLM)
        assert llm.model == "claude-opus-5-5"
        assert llm.timeout == 120.0
        assert llm.effort == "medium"

    def test_anthropic_settings(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        monkeypatch.setenv("ANTHROPIC_TIMEOUT", "30")
        monkeypatch.setenv("ANTHROPIC_EFFORT", "")
        monkeypatch.setenv("LLM_MAX_RETRIES", "4")
        llm = get_llm()
        assert (llm.model, llm.timeout, llm.effort, llm.max_retries) == ("claude-sonnet-5-5", 30.0, None, 4)
        assert get_llm(model="claude-haiku-5-5").model == "claude-haiku-5-5"

    def test_provider_argument_overrides_env(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        assert isinstance(get_llm(provider="ollama"), OllamaLLM)

    def test_unknown_provider(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        with pytest.raises(ValueError, match="Unknown LLM provider 'openai'"):
            get_llm()

    @pytest.mark.parametrize("value", ["two", "-1", "1.5"])
    def test_bad_retry_count(self, monkeypatch, value):
        monkeypatch.setenv("LLM_MAX_RETRIES", value)
        with pytest.raises(ValueError, match="LLM_MAX_RETRIES"):
            get_llm()


class TestWebProviders:
    """The web UI offers only what the operator allows."""

    def test_default_is_only_the_configured_provider(self, monkeypatch):
        assert web_providers() == ["ollama"]
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        assert web_providers() == ["anthropic"]

    def test_allowlist_puts_default_first(self, monkeypatch):
        monkeypatch.setenv("CDD_WEB_PROVIDERS", "anthropic, Ollama, anthropic")
        assert web_providers() == ["ollama", "anthropic"]

    def test_unknown_name_is_an_error(self, monkeypatch):
        monkeypatch.setenv("CDD_WEB_PROVIDERS", "ollama,openai")
        with pytest.raises(ValueError, match="openai"):
            web_providers()


def test_describe_error():
    assert describe_error(LLMError("Ollama", "ReadTimeout", "no response within 120 s")) == \
        "Ollama ReadTimeout: no response within 120 s"
    assert describe_error(LLMError("Anthropic", "RateLimitError 429", "slow down", attempts=3)) == \
        "Anthropic RateLimitError 429: slow down (after 3 attempts)"
    assert describe_error(KeyError("x")) == "KeyError: 'x'"


# --------------------------------------------------------------------------- Ollama

def ollama(handler, **kwargs) -> tuple[OllamaLLM, list[float]]:
    """An OllamaLLM whose HTTP calls go to `handler` and whose backoff sleeps are recorded."""
    llm = OllamaLLM(model="codellama:13b", transport=httpx.MockTransport(handler), **kwargs)
    delays: list[float] = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    llm._sleep = fake_sleep
    return llm, delays


OK_BODY = {"response": "the answer", "prompt_eval_count": 120, "eval_count": 30, "done_reason": "stop"}


class TestOllama:
    def test_success(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json=OK_BODY)

        llm, delays = ollama(handler)
        r = run(llm.generate("question", system="be brief"))
        assert (r.content, r.provider, r.model) == ("the answer", "Ollama", "codellama:13b")
        assert (r.input_tokens, r.output_tokens, r.tokens_used, r.stop_reason) == (120, 30, 150, "stop")
        assert r.latency_s >= 0
        assert seen["system"] == "be brief" and seen["stream"] is False
        assert delays == []

    def test_retries_server_errors_with_backoff(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(503, json={"error": "busy"}) if len(calls) < 3 else httpx.Response(200, json=OK_BODY)

        llm, delays = ollama(handler)
        assert run(llm.generate("q")).content == "the answer"
        assert len(calls) == 3
        assert len(delays) == 2 and delays[0] < delays[1] <= 8.0

    def test_connection_error_names_provider_and_type(self):
        calls = []

        def handler(request):
            calls.append(1)
            raise httpx.ConnectError("All connection attempts failed")

        llm, delays = ollama(handler, max_retries=1)
        with pytest.raises(LLMError) as exc:
            run(llm.generate("q"))
        assert str(exc.value) == "Ollama ConnectError: All connection attempts failed (after 2 attempts)"
        assert len(calls) == 2 and len(delays) == 1

    def test_read_timeout_is_not_retried(self):
        """The existing timeout behaviour: one wait of OLLAMA_TIMEOUT, then a ReadTimeout."""
        calls = []

        def handler(request):
            calls.append(1)
            raise httpx.ReadTimeout("")

        llm, delays = ollama(handler, timeout=120.0)
        with pytest.raises(LLMError) as exc:
            run(llm.generate("q"))
        assert str(exc.value) == "Ollama ReadTimeout: no response within 120 s"
        assert len(calls) == 1 and delays == []

    def test_client_error_is_not_retried(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(404, json={"error": "model 'codellama:13b' not found"})

        llm, _ = ollama(handler)
        with pytest.raises(LLMError, match=r"Ollama HTTPStatusError 404: model 'codellama:13b' not found$"):
            run(llm.generate("q"))
        assert len(calls) == 1


# --------------------------------------------------------------------------- Anthropic, fake client

def message(text="the answer", stop_reason="end_turn", model="claude-opus-5-5", **extra):
    return SimpleNamespace(
        model=model,
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=200, output_tokens=40,
                              cache_creation_input_tokens=0, cache_read_input_tokens=None),
        **extra,
    )


class FakeAnthropic:
    """Stands in for anthropic.AsyncAnthropic: records the client options and requests."""

    def __init__(self, reply=None, **options):
        self.options = options
        self.calls = []  # (endpoint, kwargs)
        self.reply = reply or message()
        self.messages = SimpleNamespace(create=self._create("messages"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create("beta.messages")))

    def _create(self, endpoint):
        async def create(**kwargs):
            self.calls.append((endpoint, kwargs))
            return self.reply
        return create

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def fake_claude(reply=None, **kwargs) -> tuple[AnthropicLLM, list[FakeAnthropic]]:
    clients: list[FakeAnthropic] = []

    def factory(**options):
        clients.append(FakeAnthropic(reply, **options))
        return clients[-1]

    return AnthropicLLM(client_factory=factory, **kwargs), clients


class TestAnthropicFake:
    def test_request_and_response(self):
        llm, clients = fake_claude(timeout=45.0, max_retries=3)
        r = run(llm.generate("question", system="be brief"))

        assert clients[0].options == {"timeout": 45.0, "max_retries": 3}
        endpoint, req = clients[0].calls[0]
        assert endpoint == "beta.messages"  # claude-opus-5-5 gets refusal fallbacks
        assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
        assert req["model"] == "claude-opus-5-5" and req["max_tokens"] == 16000
        assert req["system"] == "be brief"
        assert req["messages"] == [{"role": "user", "content": "question"}]
        assert req["output_config"] == {"effort": "medium"}
        assert not {"temperature", "top_p", "top_k"} & req.keys()  # rejected by current models

        assert (r.content, r.provider, r.model, r.stop_reason) == ("the answer", "Anthropic", "claude-opus-5-5", "end_turn")
        assert (r.input_tokens, r.output_tokens) == (200, 40)

    def test_model_without_fallbacks_uses_plain_endpoint(self):
        llm, clients = fake_claude(model="claude-haiku-4-5", effort=None)
        run(llm.generate("q"))
        endpoint, req = clients[0].calls[0]
        assert endpoint == "messages"
        assert "fallbacks" not in req and "output_config" not in req and "system" not in req

    def test_new_client_per_call(self):
        """generate_sync() uses a new event loop each time, so the client must not be reused."""
        llm, clients = fake_claude()
        llm.generate_sync("one")
        llm.generate_sync("two")
        assert len(clients) == 2

    def test_refusal_raises(self):
        reply = message(text="", stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"))
        llm, _ = fake_claude(reply)
        with pytest.raises(LLMError, match=r"^Anthropic Refusal: request declined \(category: cyber\)$"):
            run(llm.generate("q"))

    def test_fallback_model_is_reported(self):
        llm, _ = fake_claude(message(model="claude-opus-4-8"))
        assert run(llm.generate("q")).model == "claude-opus-4-8"


# --------------------------------------------------------------------------- Anthropic, real SDK

def sdk_claude(handler, **kwargs) -> AnthropicLLM:
    """An AnthropicLLM using the real SDK, with HTTP served by `handler`."""
    def factory(**options):
        return anthropic.AsyncAnthropic(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
            **options,
        )
    return AnthropicLLM(client_factory=factory, **kwargs)


API_REPLY = {
    "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
    "content": [{"type": "text", "text": "from the SDK"}],
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 7},
}


class TestAnthropicSDK:
    def test_wire_request(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            seen["beta"] = request.headers.get("anthropic-beta")
            return httpx2.Response(200, json=API_REPLY)

        r = run(sdk_claude(handler).generate("q", system="s"))
        assert r.content == "from the SDK" and (r.input_tokens, r.output_tokens) == (11, 7)
        assert seen["beta"] == FALLBACK_BETA
        assert seen["body"]["fallbacks"] == "default"
        assert seen["body"]["output_config"] == {"effort": "medium"}
        assert "temperature" not in seen["body"]

    def test_sdk_retries_overload(self):
        calls = []

        def handler(request):
            calls.append(1)
            if len(calls) < 3:
                return httpx2.Response(529, headers={"retry-after-ms": "1"},
                                       json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
            return httpx2.Response(200, json=API_REPLY)

        assert run(sdk_claude(handler, max_retries=2).generate("q")).content == "from the SDK"
        assert len(calls) == 3

    def test_auth_error_names_provider_and_type(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})

        with pytest.raises(LLMError) as exc:
            run(sdk_claude(handler).generate("q"))
        assert str(exc.value).startswith("Anthropic AuthenticationError 401:")
        assert "invalid x-api-key" in str(exc.value)
        assert len(calls) == 1  # 4xx other than 408/409/429 is not retried

    def test_timeout(self):
        def handler(request):
            raise httpx2.ReadTimeout("timed out", request=request)

        with pytest.raises(LLMError, match=r"^Anthropic APITimeoutError: no response within 120 s \(0 retries\)$"):
            run(sdk_claude(handler, max_retries=0).generate("q"))


# --------------------------------------------------------------------------- CLI

class StubLLM:
    provider_name = "Anthropic"
    model = "claude-opus-5-5"

    def __init__(self, fail=False):
        self.fail = fail

    async def generate(self, prompt, system=""):
        if self.fail:
            raise LLMError("Anthropic", "AuthenticationError 401", "invalid x-api-key")
        return LLMResponse(content="EXPLANATION TEXT", model=self.model, provider="Anthropic",
                           input_tokens=1234, output_tokens=567, latency_s=2.5, stop_reason="end_turn")

    def setup_hint(self):
        return "Check ANTHROPIC_API_KEY"


@pytest.mark.parametrize("fail", [False, True])
def test_cli_explain_reports_provider_usage(monkeypatch, simple_cycle_project, fail):
    import src.llm.factory as factory
    from src.cli import app
    from src.rag import dual_kb

    monkeypatch.setattr(factory, "get_llm", lambda *a, **k: StubLLM(fail))
    # Keep the test offline and fast: no embedding model.
    monkeypatch.setattr(dual_kb.DualKnowledgeRAG, "index_code_chunks", lambda self, chunks: None)
    monkeypatch.setattr(dual_kb.DualKnowledgeRAG, "index_patterns", lambda self, patterns: None)
    monkeypatch.setattr(dual_kb.DualKnowledgeRAG, "retrieve",
                        lambda self, **kw: dual_kb.RAGContext())

    result = CliRunner().invoke(app, ["explain", str(simple_cycle_project)])
    out = " ".join(result.stdout.split())
    assert result.exit_code == 0, result.stdout
    if fail:
        assert "Could not generate LLM explanation: Anthropic AuthenticationError 401: invalid x-api-key" in out
        assert "Check ANTHROPIC_API_KEY" in out
    else:
        assert "EXPLANATION TEXT" in out
        assert "Anthropic · claude-opus-5-5 · LLM call 2.5 s · 1,234 input / 567 output tokens · stop: end_turn" in out


def test_anthropic_missing_credentials_names_provider(monkeypatch, tmp_path):
    """With no API key or profile the SDK raises a bare TypeError; it must still read as an Anthropic error."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR",
                "ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no `ant auth login` profile on disk
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    def handler(request):
        raise AssertionError("no request should be sent without credentials")

    def factory(**options):
        return anthropic.AsyncAnthropic(http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)), **options)

    with pytest.raises(LLMError, match=r"^Anthropic (TypeError|CredentialsError): "):
        run(AnthropicLLM(client_factory=factory, max_retries=0).generate("q"))


def test_ollama_non_json_body():
    llm, _ = ollama(lambda request: httpx.Response(200, text="<html>proxy page</html>"))
    with pytest.raises(LLMError, match=r"^Ollama JSONDecodeError"):
        run(llm.generate("q"))
