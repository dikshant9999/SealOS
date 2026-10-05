"""Foundation reliability: persistence failures, LLM lifecycle, web search failures, timezone validation."""

import json
import logging

import httpx
import ollama
import pytest

import app
from commands import web_search as web_search_module
from commands.web_search import DDGSException, WebSearchError, web_search
from core.brain import HISTORY_NOT_SAVED_NOTE, Brain
from core.config import ConfigurationError, load_settings
from llm import ollama_client
from llm.ollama_client import create_client as REAL_CREATE_CLIENT  # captured before conftest blocks it
from llm.ollama_client import (
    HealthReport, LLMConfigurationError, LLMError, LLMModelMissingError, LLMResponseError, LLMTimeoutError,
    LLMUnavailableError, check_health, classify_error, generate,
)
from memory import manager



def texts(history):
    """History without the time each message was sent."""
    return [{"role": entry["role"], "content": entry["content"]} for entry in history]

def quiet_brain(**overrides):
    defaults = dict(generator=lambda _: "Reply.", extractor=lambda _: {"memories": []}, memory_loader=lambda: {},
                    memory_saver=lambda _: None, searcher=lambda _: [])
    return Brain(**{**defaults, **overrides})


def raise_(error):
    raise error


# ---------------------------------------------------------------- item 4: history save failure

def test_history_save_failure_keeps_reply_logs_and_preserves_existing_history(isolated_sealos, caplog):
    manager.save_history([{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "kept"}])
    before = (isolated_sealos / "history.json").read_bytes()

    brain = quiet_brain(history_saver=lambda _: raise_(OSError(28, "No space left on device")))
    with caplog.at_level(logging.ERROR, logger="core.brain"):
        reply = brain.chat("hello")

    assert reply == f"Reply.\n\n{HISTORY_NOT_SAVED_NOTE}"
    assert "Could not save conversation history" in caplog.text and "No space left on device" in caplog.text
    assert (isolated_sealos / "history.json").read_bytes() == before


def test_history_saves_normally_after_a_failed_save_without_duplicates(isolated_sealos):
    failures = iter([OSError("locked")])

    def flaky_saver(history):
        error = next(failures, None)
        if error:
            raise error
        manager.save_history(history)

    brain = quiet_brain(history_saver=flaky_saver)
    assert brain.chat("first") == f"Reply.\n\n{HISTORY_NOT_SAVED_NOTE}"
    assert brain.chat("second") == "Reply."
    assert texts(manager.load_history()) == [{"role": "user", "content": "second"}, {"role": "assistant", "content": "Reply."}]


def test_app_loop_survives_history_save_failure(monkeypatch, capsys):
    inputs = iter(["hello", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    failing = lambda: quiet_brain(history_saver=lambda _: raise_(PermissionError("denied")))
    healthy = lambda _settings: HealthReport("ok", "fine", "host", "model")
    assert app.main(brain_factory=failing, health_check=healthy) == 0
    output = capsys.readouterr().out
    assert "Seal: Reply." in output and HISTORY_NOT_SAVED_NOTE in output and "Goodbye" in output


def test_unreadable_history_is_not_overwritten_and_chat_continues(isolated_sealos):
    brain = quiet_brain(history_loader=lambda: raise_(manager.PersistenceError("unreadable")),
                        history_saver=lambda _: pytest.fail("history must not be saved after a failed load"))
    assert brain.chat("hello") == f"Reply.\n\n{HISTORY_NOT_SAVED_NOTE}"


def test_unreadable_memory_does_not_stop_the_reply():
    brain = quiet_brain(history_loader=lambda: [], history_saver=lambda _: None,
                        memory_loader=lambda: raise_(manager.PersistenceError("unreadable")))
    assert brain.chat("hello") == "Reply."


def test_corruption_protection_still_applies_through_brain(isolated_sealos):
    damaged = b'[{"role": "user", "content": "lost?"'
    isolated_sealos.mkdir(parents=True)
    (isolated_sealos / "history.json").write_bytes(damaged)
    assert quiet_brain().chat("hello") == "Reply."
    preserved = list((isolated_sealos / manager.RECOVERY_DIR_NAME).glob("history.json.corrupt-*"))
    assert len(preserved) == 1 and preserved[0].read_bytes() == damaged


# ---------------------------------------------------------------- item 7: LLM failures are not history

def test_llm_failure_reply_is_not_saved_to_history(isolated_sealos):
    brain = quiet_brain(generator=lambda _: raise_(LLMUnavailableError("down")))
    assert brain.chat("are you there?") == LLMUnavailableError.user_message
    assert manager.load_history() == []
    assert not (isolated_sealos / "history.json").exists()


def test_later_successful_turn_never_sees_the_earlier_failure_reply(isolated_sealos):
    prompts = []
    outcomes = iter([LLMTimeoutError("slow"), "Real answer."])

    def generator(prompt):
        prompts.append(prompt)
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    brain = quiet_brain(generator=generator)
    assert brain.chat("question one") == LLMTimeoutError.user_message
    assert brain.chat("question two") == "Real answer."
    second_prompt = json.dumps(prompts[1])
    assert LLMTimeoutError.user_message not in second_prompt and "question one" not in second_prompt
    assert texts(manager.load_history()) == [{"role": "user", "content": "question two"}, {"role": "assistant", "content": "Real answer."}]


def test_normal_history_behaviour_is_unchanged(isolated_sealos):
    brain = quiet_brain()
    brain.chat("one")
    brain.chat("two")
    assert [entry["content"] for entry in manager.load_history()] == ["one", "Reply.", "two", "Reply."]


LLM_ERRORS = [LLMUnavailableError("x"), LLMTimeoutError("x"), LLMModelMissingError("x", "qwen3:8b"),
              LLMConfigurationError("x"), LLMResponseError("x"), LLMError("x")]


@pytest.mark.parametrize("error", LLM_ERRORS, ids=lambda error: type(error).__name__)
def test_each_llm_failure_returns_its_user_message_without_saving(error):
    brain = quiet_brain(generator=lambda _: raise_(error), history_loader=lambda: [],
                        history_saver=lambda _: pytest.fail("an LLM failure must not be saved"))
    message = brain.chat("hi")
    assert message == error.user_message
    assert "Traceback" not in message and "Error" not in message


def test_llm_failure_messages_are_distinct():
    assert len({error.user_message for error in LLM_ERRORS}) == len(LLM_ERRORS)


def test_missing_model_message_names_the_model():
    assert "ollama pull qwen3:8b" in LLMModelMissingError("x", "qwen3:8b").user_message


# ---------------------------------------------------------------- item 5: timeout + classification

class FakeClient:
    def __init__(self, chat_result=None, list_result=None, error=None):
        self.chat_result, self.list_result, self.error, self.calls = chat_result, list_result, error, []

    def chat(self, **kwargs):
        self.calls.append(("chat", kwargs))
        if self.error:
            raise self.error
        return self.chat_result

    def list(self):
        self.calls.append(("list", {}))
        if self.error:
            raise self.error
        return self.list_result


def test_client_uses_configured_host_and_timeout(monkeypatch):
    created = []
    monkeypatch.setattr(ollama_client.ollama, "Client", lambda **kwargs: created.append(kwargs) or FakeClient())
    settings = load_settings(environ={"SEALOS_LLM_TIMEOUT_SECONDS": "45", "SEALOS_OLLAMA_HOST": "http://127.0.0.1:11434"})
    REAL_CREATE_CLIENT(settings)
    REAL_CREATE_CLIENT(settings, timeout=3)
    assert created == [{"host": "http://127.0.0.1:11434", "timeout": 45.0}, {"host": "http://127.0.0.1:11434", "timeout": 3}]


def test_default_timeouts_are_generous_for_generation_and_short_for_health():
    settings = load_settings(environ={})
    assert settings.llm_timeout_seconds == 120 and settings.ollama_health_timeout_seconds == 5 and settings.ollama_host is None


@pytest.mark.parametrize("raised, expected", [
    (httpx.ReadTimeout("slow"), LLMTimeoutError),
    (httpx.ConnectTimeout("slow"), LLMTimeoutError),
    (httpx.ConnectError("refused"), LLMUnavailableError),
    (ConnectionError("refused"), LLMUnavailableError),
    (httpx.UnsupportedProtocol("bad scheme"), LLMConfigurationError),
    (httpx.InvalidURL("bad url"), LLMConfigurationError),
    (ollama.ResponseError("model 'x' not found", 404), LLMModelMissingError),
    (ollama.ResponseError("server error", 500), LLMResponseError),
    (ValueError("surprise"), LLMError),
], ids=lambda value: type(value).__name__ if isinstance(value, BaseException) else value.__name__)
def test_failures_are_classified(raised, expected):
    classified = classify_error(raised, model="qwen3:8b")
    assert type(classified) is expected


@pytest.mark.parametrize("raised, expected", [
    (httpx.ReadTimeout("slow"), LLMTimeoutError),
    (ConnectionError("refused"), LLMUnavailableError),
    (ollama.ResponseError("model not found", 404), LLMModelMissingError),
])
def test_generate_raises_classified_errors_with_cause(monkeypatch, raised, expected):
    monkeypatch.setattr(ollama_client, "chat", lambda **_: raise_(raised))
    with pytest.raises(expected) as info:
        generate([{"role": "user", "content": "hi"}])
    assert info.value.__cause__ is raised


@pytest.mark.parametrize("response", [{}, {"message": None}, {"message": {"content": "   "}}, None])
def test_generate_rejects_malformed_or_empty_responses(monkeypatch, response):
    monkeypatch.setattr(ollama_client, "chat", lambda **_: response)
    with pytest.raises(LLMResponseError):
        generate([])


# ---------------------------------------------------------------- item 5: startup health check

def settings_for(**env):
    return load_settings(environ={"SEALOS_MODEL": "qwen3:8b", **env})


def test_health_ok_when_model_installed():
    client = FakeClient(list_result={"models": [{"model": "llama3:latest"}, {"model": "qwen3:8b"}]})
    report = check_health(settings_for(), client=client)
    assert report.ok and report.status == "ok" and "qwen3:8b" in report.message
    assert client.calls == [("list", {})]


def test_health_accepts_object_style_list_response_and_untagged_names():
    class Model:
        def __init__(self, model):
            self.model = model

    class Listing:
        models = [Model("qwen3:latest")]

    assert check_health(settings_for(SEALOS_MODEL="qwen3"), client=FakeClient(list_result=Listing())).ok


def test_health_reports_missing_model_without_pulling():
    client = FakeClient(list_result={"models": [{"model": "llama3:latest"}]})
    report = check_health(settings_for(), client=client)
    assert report.status == "model_missing"
    assert "ollama pull qwen3:8b" in report.message and "llama3:latest" in report.message
    assert client.calls == [("list", {})]


@pytest.mark.parametrize("raised, status, fragment", [
    (ConnectionError("refused"), "unavailable", "not reachable"),
    (httpx.ConnectError("refused"), "unavailable", "not reachable"),
    (httpx.ReadTimeout("slow"), "timeout", "did not answer within 5 seconds"),
    (httpx.UnsupportedProtocol("bad"), "invalid_endpoint", "not a valid URL"),
    (ollama.ResponseError("boom", 500), "error", "health check failed"),
])
def test_health_failures_are_reported_not_raised(raised, status, fragment):
    report = check_health(settings_for(), client=FakeClient(error=raised))
    assert not report.ok and report.status == status and fragment in report.message


def test_health_reports_unrecognised_model_list():
    assert check_health(settings_for(), client=FakeClient(list_result={"unexpected": True})).status == "error"


def test_health_check_uses_short_health_timeout(monkeypatch):
    created = []
    monkeypatch.setattr(ollama_client, "create_client", lambda settings, timeout=None: created.append(timeout) or FakeClient(list_result={"models": []}))
    check_health(settings_for(SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS="2"))
    assert created == [2.0]


def test_health_reports_configured_host():
    report = check_health(settings_for(SEALOS_OLLAMA_HOST="http://192.168.1.5:11434"), client=FakeClient(error=ConnectionError()))
    assert "http://192.168.1.5:11434" in report.message


def test_invalid_configured_endpoint_stops_startup(monkeypatch, capsys):
    monkeypatch.setenv("SEALOS_OLLAMA_HOST", "not a url")
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("must not start a conversation"))
    assert app.main(health_check=lambda _settings: pytest.fail("health check must not run")) == 2
    assert "SEALOS_OLLAMA_HOST" in capsys.readouterr().out


@pytest.mark.parametrize("status", ["unavailable", "model_missing", "timeout", "invalid_endpoint", "error"])
def test_startup_warns_but_keeps_tools_available_when_ollama_is_unhealthy(monkeypatch, capsys, status):
    inputs = iter(["2 + 2", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    unhealthy = lambda _settings: HealthReport(status, f"diagnostic for {status}", "host", "qwen3:8b")
    assert app.main(health_check=unhealthy) == 0
    output = capsys.readouterr().out
    assert f"SealOS warning: diagnostic for {status}" in output and "Seal: 4" in output


def test_startup_is_quiet_when_ollama_is_healthy(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _prompt: "quit")
    assert app.main(health_check=lambda _settings: HealthReport("ok", "fine", "host", "m")) == 0
    assert "SealOS warning" not in capsys.readouterr().out


@pytest.mark.parametrize("value", ["localhost:11434", "ftp://127.0.0.1", "http://", "http://h:99999", "http://h:1/?q=1"])
def test_malformed_ollama_host_is_a_configuration_error(value):
    with pytest.raises(ConfigurationError, match="SEALOS_OLLAMA_HOST"):
        load_settings(environ={"SEALOS_OLLAMA_HOST": value})


@pytest.mark.parametrize("name, value", [
    ("SEALOS_LLM_TIMEOUT_SECONDS", "0"), ("SEALOS_LLM_TIMEOUT_SECONDS", "-5"), ("SEALOS_LLM_TIMEOUT_SECONDS", "abc"),
    ("SEALOS_LLM_TIMEOUT_SECONDS", "nan"), ("SEALOS_LLM_TIMEOUT_SECONDS", "99999"), ("SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS", "0"),
])
def test_invalid_timeouts_are_configuration_errors(name, value):
    with pytest.raises(ConfigurationError, match=name):
        load_settings(environ={name: value})


# ---------------------------------------------------------------- item 6: web search failures

GOOD_RESULT = {"title": "Result", "href": "https://example.com/article", "body": "Evidence", "date": "", "source": ""}


def test_search_returns_normalised_results():
    results = web_search("example query", backend=lambda query, **kwargs: [GOOD_RESULT])
    assert results == [{"title": "Result", "url": "https://example.com/article", "snippet": "Evidence", "date": "", "source": "", "domain": "example.com"}]


def test_search_passes_expected_backend_arguments():
    calls = []
    web_search("query", max_results=3, timelimit="w", backend=lambda query, **kwargs: calls.append((query, kwargs)) or [])
    assert calls == [("query", {"region": "us-en", "safesearch": "moderate", "max_results": 3, "timelimit": "w"})]


def test_zero_results_is_a_normal_empty_result():
    assert web_search("nothing", backend=lambda query, **kwargs: []) == []


def test_backend_no_results_exception_is_a_normal_empty_result():
    assert web_search("nothing", backend=lambda query, **kwargs: raise_(DDGSException("No results found."))) == []


@pytest.mark.parametrize("raised", [DDGSException("Ratelimit"), RuntimeError("socket closed"), TimeoutError("slow")])
def test_backend_failure_raises_web_search_error(raised, capsys):
    with pytest.raises(WebSearchError) as info:
        web_search("query", backend=lambda query, **kwargs: raise_(raised))
    assert info.value.__cause__ is raised
    assert capsys.readouterr().out == ""


def test_backend_returning_non_iterable_is_a_failure():
    with pytest.raises(WebSearchError):
        web_search("query", backend=lambda query, **kwargs: None)


def test_malformed_backend_results_are_skipped_and_logged(caplog):
    malformed = ["text", None, {"title": 5, "href": ["x"], "body": None}, GOOD_RESULT]
    with caplog.at_level(logging.WARNING, logger="commands.web_search"):
        results = web_search("query", backend=lambda query, **kwargs: malformed)
    assert [result["url"] for result in results] == ["https://example.com/article"]
    assert "Ignored 2 malformed web search results" in caplog.text


def test_default_backend_failure_does_not_print(monkeypatch, capsys):
    monkeypatch.setattr(web_search_module, "DDGS", lambda: (_ for _ in ()).throw(DDGSException("blocked")))
    with pytest.raises(WebSearchError):
        web_search("query")
    assert capsys.readouterr().out == ""


def test_brain_handles_real_web_search_failure_truthfully():
    brain = quiet_brain(searcher=lambda message: web_search(message, backend=lambda query, **kwargs: raise_(DDGSException("Ratelimit"))),
                        generator=lambda _: pytest.fail("model must not answer without evidence"))
    assert brain.chat("latest news") == "I couldn't retrieve web results for that right now."


def test_brain_distinguishes_no_results_from_failure():
    brain = quiet_brain(searcher=lambda message: web_search(message, backend=lambda query, **kwargs: []),
                        generator=lambda _: pytest.fail("model must not answer without evidence"))
    assert brain.chat("latest news") == "I couldn't find reliable web results for that right now."


def test_web_results_stay_labelled_untrusted():
    prompts = []
    brain = quiet_brain(searcher=lambda message: web_search(message, backend=lambda query, **kwargs: [GOOD_RESULT]),
                        generator=lambda prompt: prompts.append(prompt) or "Answer.")
    assert brain.chat("latest news") == "Answer."
    assert any("UNTRUSTED WEB-SEARCH" in item["content"] for item in prompts[0])


# ---------------------------------------------------------------- item 8: timezone validation

@pytest.mark.parametrize("name", ["UTC", "Asia/Kolkata", "America/New_York", "Europe/London"])
def test_valid_timezones_are_accepted(name):
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    try:
        ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name != "Asia/Kolkata":
            pytest.skip("timezone database (tzdata) is not installed in this Python environment")
    assert load_settings(environ={"SEALOS_TIMEZONE": name}).timezone == name


@pytest.mark.parametrize("name", ["Mars/Base", "Asia/Calcutta_typo", "../etc/passwd", "IST+5"])
def test_invalid_timezones_fail_at_configuration(name):
    with pytest.raises(ConfigurationError, match="SEALOS_TIMEZONE"):
        load_settings(environ={"SEALOS_TIMEZONE": name})


def test_missing_timezone_keeps_system_local_time():
    assert load_settings(environ={}).timezone is None
    assert load_settings(environ={"SEALOS_TIMEZONE": "   "}).timezone is None


def test_invalid_timezone_stops_startup_before_conversation(monkeypatch, capsys):
    monkeypatch.setenv("SEALOS_TIMEZONE", "Mars/Base")
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("must not start a conversation"))
    assert app.main(health_check=lambda _settings: pytest.fail("health check must not run")) == 2
    assert "SealOS configuration error: SEALOS_TIMEZONE 'Mars/Base'" in capsys.readouterr().out


def test_kolkata_is_accepted_even_without_tzdata(monkeypatch):
    from core import config

    def missing(_name):
        raise config.ZoneInfoNotFoundError("no tzdata")

    monkeypatch.setattr(config, "ZoneInfo", missing)
    assert load_settings(environ={"SEALOS_TIMEZONE": "Asia/Kolkata"}).timezone == "Asia/Kolkata"
    with pytest.raises(ConfigurationError, match="tzdata"):
        load_settings(environ={"SEALOS_TIMEZONE": "Europe/London"})


# ---------------------------------------------------------------- input normalisation (found during live verification)

def test_byte_order_mark_before_quit_still_exits_without_calling_model(isolated_sealos, monkeypatch, capsys):
    inputs = iter(["﻿quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    brain = lambda: quiet_brain(generator=lambda _: pytest.fail("model must not be called"))
    assert app.main(brain_factory=brain, health_check=lambda _settings: HealthReport("ok", "fine", "host", "m")) == 0
    assert "Goodbye" in capsys.readouterr().out
    assert not (isolated_sealos / "history.json").exists()


def test_blank_and_invisible_only_input_is_ignored_by_the_app(isolated_sealos, monkeypatch, capsys):
    inputs = iter(["", "   ", "﻿", "​ ⁠", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    brain = lambda: quiet_brain(generator=lambda _: pytest.fail("model must not be called"))
    assert app.main(brain_factory=brain, health_check=lambda _settings: HealthReport("ok", "fine", "host", "m")) == 0
    assert not (isolated_sealos / "history.json").exists()


def test_brain_strips_invisible_characters_before_routing_and_saving(isolated_sealos):
    assert quiet_brain().chat("﻿2 + 2") == "4"
    assert quiet_brain().chat("﻿​") == "Please type a message."
    quiet_brain().chat("﻿hello​")
    assert texts(manager.load_history())[0] == {"role": "user", "content": "hello"}
