"""Real-Ollama verification for the LLM lifecycle. Skipped unless SEALOS_LIVE_OLLAMA=1.

Run on a machine with Ollama running:
    SEALOS_LIVE_OLLAMA=1 python -m pytest -m live_ollama -v -rA        (PowerShell: $env:SEALOS_LIVE_OLLAMA="1")

These tests still use a temporary profile; they only talk to the local Ollama server and never pull models.
"""

import pytest

import conftest
from core.config import load_settings
from llm import ollama_client
from llm.ollama_client import LLMModelMissingError, LLMTimeoutError, LLMUnavailableError, check_health, generate

pytestmark = pytest.mark.live_ollama

MISSING_MODEL = "sealos-missing-model-check:0"
_LLM_SETTINGS = ("SEALOS_MODEL", "SEALOS_OLLAMA_HOST", "SEALOS_LLM_TIMEOUT_SECONDS", "SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS")


def real_llm_environment() -> dict[str, str]:
    """The user's own model/endpoint settings (environment + sealos.toml), captured before tests changed them."""
    settings = conftest.REAL_SETTINGS
    if settings is None:
        return {name: value for name, value in conftest.ORIGINAL_SEALOS_ENV.items() if name in _LLM_SETTINGS}
    environment = {
        "SEALOS_MODEL": settings.model,
        "SEALOS_LLM_TIMEOUT_SECONDS": str(settings.llm_timeout_seconds),
        "SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS": str(settings.ollama_health_timeout_seconds),
    }
    if settings.ollama_host:
        environment["SEALOS_OLLAMA_HOST"] = settings.ollama_host
    return environment


@pytest.fixture
def real_llm_env(monkeypatch):
    for name, value in real_llm_environment().items():
        monkeypatch.setenv(name, value)
    return load_settings()


def test_real_health_check_finds_configured_model(real_llm_env):
    report = check_health(real_llm_env)
    print(f"\nhealth: status={report.status} host={report.host} model={report.model} installed={list(report.available_models)}")
    assert report.status == "ok", report.message


def test_real_health_check_reports_missing_model_without_pulling(real_llm_env):
    settings = load_settings(environ={**real_llm_environment(), "SEALOS_MODEL": MISSING_MODEL})
    report = check_health(settings)
    print(f"\nmissing-model health: {report.status}: {report.message}")
    assert report.status == "model_missing"
    assert MISSING_MODEL not in check_health(real_llm_env).available_models


def test_real_unreachable_endpoint_is_reported_as_unavailable():
    settings = load_settings(environ={**real_llm_environment(), "SEALOS_OLLAMA_HOST": "http://127.0.0.1:9"})
    report = check_health(settings)
    print(f"\nunreachable health: {report.status}: {report.message}")
    assert report.status == "unavailable"


def test_real_generation_succeeds_within_configured_timeout(real_llm_env):
    reply = generate([{"role": "user", "content": "Reply with only the word OK."}])
    print(f"\ngeneration with timeout {real_llm_env.llm_timeout_seconds:g}s: {reply[:80]!r}")
    assert reply.strip()


def test_real_generation_timeout_is_classified(real_llm_env, monkeypatch):
    monkeypatch.setenv("SEALOS_LLM_TIMEOUT_SECONDS", "0.05")
    with pytest.raises(LLMTimeoutError):
        generate([{"role": "user", "content": "Write three sentences about the sea."}])


def test_real_missing_model_generation_is_classified(real_llm_env):
    with pytest.raises(LLMModelMissingError) as info:
        generate([{"role": "user", "content": "hi"}], model=MISSING_MODEL)
    print(f"\nmissing-model generation cause: {info.value.__cause__!r}")


def test_real_unreachable_generation_is_classified(real_llm_env, monkeypatch):
    monkeypatch.setenv("SEALOS_OLLAMA_HOST", "http://127.0.0.1:9")
    with pytest.raises(LLMUnavailableError):
        generate([{"role": "user", "content": "hi"}])
    assert ollama_client.chat is not conftest._blocked_ollama_chat
