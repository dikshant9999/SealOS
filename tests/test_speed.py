"""Response speed: thinking only when needed, safely retried without, and timings are logged."""

import logging
from types import SimpleNamespace

import ollama
import pytest

from core.config import load_settings
from llm import ollama_client
from llm.ollama_client import generate


def capture(monkeypatch, response=None, errors=()):
    calls, pending = [], list(errors)

    def fake_chat(**kwargs):
        calls.append(kwargs)
        if pending:
            raise pending.pop(0)
        return response or {"message": {"content": "ok"}}

    monkeypatch.setattr(ollama_client, "chat", fake_chat)
    return calls


def test_thinking_is_off_unless_requested_in_auto_mode(monkeypatch):
    calls = capture(monkeypatch)
    assert generate([]) == "ok"
    assert generate([], think=True) == "ok"
    assert [call["think"] for call in calls] == [False, True]
    assert load_settings(environ={}).think_mode == "auto"


def test_thinking_can_be_forced_off(monkeypatch):
    monkeypatch.setenv("SEALOS_THINK", "off")
    calls = capture(monkeypatch)
    generate([], think=True)
    assert calls[0]["think"] is False


@pytest.mark.parametrize("value, mode", [("auto", "auto"), ("on", "on"), ("true", "on"), ("off", "off"), ("0", "off")])
def test_think_setting_values(value, mode):
    assert load_settings(environ={"SEALOS_THINK": value}).think_mode == mode


def test_invalid_think_setting():
    from core.config import ConfigurationError
    with pytest.raises(ConfigurationError, match="SEALOS_THINK"):
        load_settings(environ={"SEALOS_THINK": "sometimes"})


def test_thinking_can_be_switched_on(monkeypatch):
    monkeypatch.setenv("SEALOS_THINK", "on")
    calls = capture(monkeypatch)
    generate([])
    assert calls[0]["think"] is True


@pytest.mark.parametrize("error", [
    ollama.ResponseError('"llama3" does not support thinking', 400),
    TypeError("chat() got an unexpected keyword argument 'think'"),
])
def test_models_that_reject_think_are_retried_without_it(monkeypatch, error):
    calls = capture(monkeypatch, errors=[error])
    assert generate([]) == "ok"
    assert "think" in calls[0] and "think" not in calls[1]


def test_other_errors_are_not_retried(monkeypatch):
    calls = capture(monkeypatch, errors=[ollama.ResponseError("model not found", 404)])
    with pytest.raises(ollama_client.LLMModelMissingError):
        generate([])
    assert len(calls) == 1


def test_inline_reasoning_is_removed_from_the_reply(monkeypatch):
    capture(monkeypatch, response={"message": {"content": "<think>\nlet me reason\n</think>\n\nParis."}})
    assert generate([]) == "Paris."


def test_timings_are_logged(monkeypatch, caplog):
    monkeypatch.setenv("SEALOS_LOG_TIMINGS", "true")
    capture(monkeypatch, response={"message": {"content": "ok"}, "eval_count": 40, "eval_duration": 2_000_000_000,
                                   "load_duration": 3_000_000_000, "prompt_eval_count": 500})
    with caplog.at_level(logging.INFO, logger="llm.ollama_client"):
        generate([])
    assert "load_ms=3000" in caplog.text and "output_tokens=40" in caplog.text and "tokens_per_second=20.0" in caplog.text


def test_response_fields_are_read_from_objects_and_dicts():
    obj = SimpleNamespace(eval_count=40, message=SimpleNamespace(thinking="abc"))
    assert ollama_client._field(obj, "eval_count") == 40 and ollama_client._field(obj, "missing") is None
    assert ollama_client._field({"eval_count": 7}, "eval_count") == 7
