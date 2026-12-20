"""Tests for LLM selection (src/llm/factory.py)."""
import pytest

from src.llm.factory import get_llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("ENVIRONMENT", "OLLAMA_HOST", "OLLAMA_MODEL", "OLLAMA_TIMEOUT",
                "LLM_PROVIDER", "LLM_MAX_RETRIES", "ANTHROPIC_MODEL",
                "ANTHROPIC_TIMEOUT", "ANTHROPIC_EFFORT"):
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    llm = get_llm()
    assert (llm.model, llm.host, llm.timeout) == ("codellama:13b", "http://localhost:11434", 120.0)


def test_timeout_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "600")
    assert get_llm().timeout == 600.0


def test_invalid_timeout_is_reported(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "ten minutes")
    with pytest.raises(ValueError, match="OLLAMA_TIMEOUT"):
        get_llm()


def test_model_argument_overrides_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "codellama:13b")
    assert get_llm(model="codellama:7b").model == "codellama:7b"


def test_dev_environment_honours_ollama_settings(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "dev")
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    assert get_llm().host == "http://ollama:11434"
