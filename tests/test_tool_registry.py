"""Phase 3: one registry every tool goes through."""

import pytest

from commands.time_tools import Stopwatch, SystemClock, TimerManager
from core.brain import INTENT_TOOLS, Brain
from core.model_tools import TOOL_NAMES, ToolBox
from core.router import detect_intent
from core.tool_registry import Tool, ToolInputError, ToolRegistry, UnknownToolError
from llm import ollama_client


def echo(arguments):
    return f"got {arguments}"


def registry():
    return ToolRegistry([
        Tool("echo", "Echo.", echo, {"n": {"type": "number"}, "mode": {"type": "string", "enum": ["a", "b"]}}, ("n",)),
        Tool("secret", "Not for the model.", lambda _: "private", offered_to_model=False),
    ])


def test_adding_a_tool_needs_no_other_changes():
    tools = registry()
    tools.register(Tool("greet", "Say hello.", lambda arguments: f"Hello {arguments['name']}", {"name": {"type": "string"}}, ("name",)))
    assert tools.call("greet", {"name": "Asha"}) == "Hello Asha"
    assert "greet" in {spec["function"]["name"] for spec in tools.model_specs()}


def test_names_must_be_unique():
    with pytest.raises(ValueError):
        registry().register(Tool("echo", "Again.", echo))


@pytest.mark.parametrize("arguments, error", [
    ({}, "n is required."), ({"n": "lots"}, "n must be a number."), ({"n": True}, "n must be a number."),
    ({"n": float("inf")}, "n must be a number."), ({"n": 1, "mode": "c"}, "mode must be one of: a, b."),
])
def test_arguments_are_checked_before_the_tool_runs(arguments, error):
    with pytest.raises(ToolInputError, match=error):
        registry().call("echo", arguments)


def test_numbers_given_as_text_are_accepted():
    assert registry().call("echo", {"n": "2.5"}) == "got {'n': 2.5}"


def test_the_model_only_sees_and_reaches_offered_tools():
    tools = registry()
    assert [spec["function"]["name"] for spec in tools.model_specs()] == ["echo"]
    assert tools.run_for_model("secret", {}).startswith("Error: there is no tool")
    assert tools.call("secret") == "private"
    with pytest.raises(UnknownToolError):
        tools.call("missing")


def test_model_errors_are_text_results():
    tools = registry()
    assert tools.run_for_model("echo", {}) == "Error: n is required."
    assert tools.run_for_model("echo", "{bad") == "Error: arguments were not valid JSON."


def toolbox(searcher=None):
    return ToolBox(SystemClock("Asia/Kolkata"), Stopwatch(), TimerManager(), searcher=searcher)


def test_web_search_is_a_registered_tool_the_model_cannot_use():
    tools = toolbox(searcher=lambda query: [{"title": query}])
    assert "web_search" not in TOOL_NAMES and "web_search" in tools.names()
    assert tools.call("web_search", {"query": "weather in Delhi"}, requested_by_user=True) == [{"title": "weather in Delhi"}]
    assert tools.run_for_model("web_search", {"query": "my address"}).startswith("Error: there is no tool")


@pytest.mark.parametrize("message", [
    "12 + 4", "what time is it", "what date is it", "start the stopwatch", "stop the stopwatch", "reset the stopwatch",
    "how many seconds have passed?", "set a timer for 10 minutes", "how long is left on the timer", "cancel the timer",
])
def test_every_routed_tool_request_goes_through_the_registry(message):
    intent = detect_intent(message)
    assert intent in INTENT_TOOLS and INTENT_TOOLS[intent][0] in toolbox().names()


def test_routed_requests_use_the_registry(isolated_sealos, monkeypatch):
    brain = Brain(generator=lambda _: pytest.fail("no model needed"), extractor=lambda _: {"memories": []})
    calls = []
    original = brain.toolbox.call
    monkeypatch.setattr(brain.toolbox, "call", lambda name, arguments=None, **options: calls.append(name) or original(name, arguments, **options))
    assert brain.chat("12 + 4") == "16"
    assert brain.chat("set a timer for 30 hours") == "Timers can be between 1 second and 24 hours."
    assert brain.chat("12 / 0") == "I couldn't calculate that."
    assert calls == ["calculate", "start_timer", "calculate"]


def test_look_up_goes_through_the_registry(isolated_sealos, monkeypatch):
    searched = []
    monkeypatch.setattr(ollama_client, "chat", lambda **_: iter([{"message": {"content": "Sunny."}, "done": True}]))
    brain = Brain(extractor=lambda _: {"memories": []},
                  searcher=lambda query: searched.append(query) or [{"title": "Weather", "url": "https://example.com", "snippet": "Sunny"}])
    assert brain.respond("look up the weather in Delhi", on_text=lambda _: None).used_web
    assert searched == ["the weather in Delhi"]
