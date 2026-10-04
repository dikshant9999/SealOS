"""Phase 3: argument checks (3.2), time limits (3.3) and showing / logging tool use (3.4)."""

import logging
import threading

import pytest

from commands.time_tools import Stopwatch, SystemClock, TimerManager
from core.brain import ChatResult
from core.model_tools import ToolBox
from core.tool_registry import Tool, ToolInputError, ToolNotAllowedError, ToolRegistry, ToolTimeoutError


def toolbox():
    return ToolBox(SystemClock("Asia/Kolkata"), Stopwatch(), TimerManager())


# 3.2: input checks

@pytest.mark.parametrize("seconds", [0, -5, 86401, 10 ** 9])
def test_timer_range_comes_from_the_schema(seconds):
    with pytest.raises(ToolInputError) as caught:
        toolbox().call("start_timer", {"seconds": seconds}, requested_by_user=True)
    assert caught.value.user_message == "Timers can be between 1 second and 24 hours."
    assert toolbox().run_for_model("start_timer", {"seconds": seconds}) == "Error: seconds must be between 1 and 86400."


def test_too_long_text_is_refused():
    assert toolbox().run_for_model("calculate", {"expression": "1+" * 300 + "1"}) == \
        "Error: expression is too long (at most 500 characters)."


def test_undeclared_arguments_never_reach_the_tool():
    seen = []
    registry = ToolRegistry([Tool("echo", "Echo.", lambda arguments: seen.append(arguments) or "ok",
                                  {"text": {"type": "string"}}, ("text",))])
    registry.call("echo", {"text": "hi", "path": "C:/Windows", "__class__": "x"})
    assert seen == [{"text": "hi"}]


@pytest.mark.parametrize("value, error", [
    ("3", None), (3.0, None), (2.5, "count must be a whole number."), (True, "count must be a number."),
    (0, "count must be between 1 and 10."), ("ten", "count must be a number."),
])
def test_integer_parameters(value, error):
    registry = ToolRegistry([Tool("repeat", "Repeat.", lambda arguments: arguments["count"],
                                  {"count": {"type": "integer", "minimum": 1, "maximum": 10}}, ("count",))])
    if error is None:
        assert registry.call("repeat", {"count": value}) == 3
    else:
        assert registry.run_for_model("repeat", {"count": value}) == f"Error: {error}"


def test_boolean_parameters_must_be_true_or_false():
    registry = ToolRegistry([Tool("flag", "Flag.", lambda arguments: str(arguments["on"]), {"on": {"type": "boolean"}})])
    assert registry.call("flag", {"on": True}) == "True"
    assert registry.run_for_model("flag", {"on": "yes"}) == "Error: on must be true or false."


# 3.3: time limits

def test_a_slow_tool_is_stopped_waiting_for():
    release = threading.Event()
    registry = ToolRegistry([Tool("slow", "Slow.", lambda _: release.wait(5) and "late", timeout_seconds=0.05)])
    try:
        with pytest.raises(ToolTimeoutError):
            registry.call("slow")
        assert registry.run_for_model("slow", {}) == "Error: the tool took too long and was stopped."
    finally:
        release.set()


def test_tool_errors_still_reach_the_caller():
    def broken(_arguments):
        raise ToolInputError("bad", user_message="Bad input.")

    with pytest.raises(ToolInputError, match="bad"):
        ToolRegistry([Tool("broken", "Broken.", broken)]).call("broken")


def test_web_search_gets_a_longer_limit():
    tools = toolbox()
    assert tools._tools["web_search"].timeout_seconds == 30 and tools._tools["calculate"].timeout_seconds == 5


# 3.4: showing and logging tool use

def test_every_model_tool_has_a_friendly_label():
    tools = toolbox()
    assert {tools.label(name) for name in tools.names()} == {"calculator", "clock", "calendar", "timer", "stopwatch", "web search"}


def test_notes_name_the_tools_once():
    result = ChatResult("Done.", tools_used=("start_timer", "timer_status", "calculate"), tool_labels=("timer", "calculator"))
    assert result.notes()[0] == "(Used: timer, calculator.)"
    assert ChatResult("Hi.").notes() == []


def test_every_run_is_logged_without_argument_values(caplog):
    tools = toolbox()
    with caplog.at_level(logging.INFO, logger="core.tool_registry"):
        tools.run_for_model("calculate", {"expression": "secret 2+2"})
        tools.call("calculate", {"expression": "2+2"}, requested_by_user=True)
        with pytest.raises(ToolNotAllowedError):
            tools.call("web_search", {"query": "my home address"})
    audit = [record.getMessage() for record in caplog.records if record.getMessage().startswith("tool_audit")]
    assert "tool=calculate caller=model outcome=bad_input" in audit[0]
    assert "tool=calculate caller=user outcome=ok" in audit[1] and "arguments=expression" in audit[1]
    assert "tool=web_search caller=model outcome=declined" in audit[2]
    assert not any("secret" in line or "address" in line for line in audit)
