"""Privacy: web search only on explicit request, only the query leaves the machine, and it can be switched off."""

import pytest

from core.brain import WEB_SEARCH_DISABLED_REPLY, Brain
from core.config import ConfigurationError, load_settings
from core.router import detect_intent, extract_search_query
from memory import manager

PERSONAL_MESSAGES = [
    "I feel tired today",
    "who is my friend?",
    "what is my current project",
    "what happened yesterday at school",
    "I hate this weather",
    "do you remember what my favourite food is?",
    "I'll always remember today",
    "this week has been recent chaos",
    "research my project",
    "searching is hard",
    "who is the president of France",
]

EXPLICIT_REQUESTS = [
    ("search for qwen3 benchmarks", "qwen3 benchmarks"),
    ("Search the web for Mars rover news", "Mars rover news"),
    ("look up the Eiffel tower height", "the Eiffel tower height"),
    ("Seal, can you look up rust ownership?", "rust ownership"),
    ("google cheap flights to Goa", "cheap flights to Goa"),
    ("latest news", "latest news"),
    ("tell me the latest news on SpaceX", "tell me the latest news on SpaceX"),
    ("news about nvidia", "news about nvidia"),
    ("what's the weather in Delhi", "what's the weather in Delhi"),
    ("weather forecast", "weather forecast"),
    ("what is the current price of bitcoin", "what is the current price of bitcoin"),
]


def spy_brain(searched, **overrides):
    defaults = dict(
        generator=lambda _: "Local answer.", extractor=lambda _: {"memories": []}, memory_loader=lambda: {},
        memory_saver=lambda _: None, searcher=lambda query: searched.append(query) or [
            {"title": "Result", "url": "https://example.com/a", "snippet": "Evidence"}],
    )
    return Brain(**{**defaults, **overrides})


@pytest.mark.parametrize("message", PERSONAL_MESSAGES)
def test_personal_and_ordinary_messages_stay_local(message):
    assert detect_intent(message) == "llm"


@pytest.mark.parametrize("message", PERSONAL_MESSAGES)
def test_brain_never_sends_personal_messages_to_web_search(message, monkeypatch):
    # With web_search = "ask" and nobody to ask, nothing leaves the machine unless the user said "search ..." themselves.
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")
    searched = []
    assert spy_brain(searched).chat(message).startswith("Local answer.")
    assert searched == []


@pytest.mark.parametrize("message", [m for m in PERSONAL_MESSAGES if m != "who is the president of France"])
def test_personal_messages_are_not_searched_even_when_searching_needs_no_asking(message):
    searched = []
    assert spy_brain(searched).chat(message).startswith("Local answer.")
    assert searched == []


@pytest.mark.parametrize("message, query", EXPLICIT_REQUESTS)
def test_explicit_requests_use_web_search(message, query):
    assert detect_intent(message) == "web"
    assert extract_search_query(message) == query


def test_only_the_extracted_query_is_sent_to_the_search_engine():
    searched = []
    spy_brain(searched).chat("Seal, please search the web for qwen3 release notes")
    assert searched == ["qwen3 release notes"]


def test_web_search_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")
    searched = []
    brain = spy_brain(searched, generator=lambda _: pytest.fail("must not answer a web request without searching"))
    assert brain.chat("search for qwen3 benchmarks") == WEB_SEARCH_DISABLED_REPLY
    assert searched == []
    assert manager.load_history() == []


def test_switched_off_web_search_does_not_affect_local_answers(monkeypatch):
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")
    searched = []
    assert spy_brain(searched).chat("tell me a joke") == "Local answer."
    assert searched == []


@pytest.mark.parametrize("value, expected", [("on", True), ("OFF", False), ("false", False), ("1", True), ("", True)])
def test_web_search_setting_values(value, expected):
    assert load_settings(environ={"SEALOS_WEB_SEARCH": value}).web_search_enabled is expected


def test_web_search_is_on_by_default():
    assert load_settings(environ={}).web_search_enabled is True


def test_invalid_web_search_setting_is_a_configuration_error():
    with pytest.raises(ConfigurationError, match="SEALOS_WEB_SEARCH"):
        load_settings(environ={"SEALOS_WEB_SEARCH": "maybe"})
