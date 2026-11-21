"""Phase 2: the model calling local tools itself."""

import pytest

from commands.time_tools import Stopwatch, SystemClock, TimerManager
from core.brain import Brain
from core.config import ConfigurationError, load_settings, read_config_file
from core.model_tools import MAX_TOOL_ROUNDS, TOOL_NAMES, ToolBox, might_need_tools
from llm import ollama_client
from llm.ollama_client import generate_stream
from memory import manager


@pytest.fixture(autouse=True)
def _no_search_decision(monkeypatch):
    """These tests count the model calls of one answer; the extra "does this need a web search?" call is tested in test_spoken_and_search.py."""
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def toolbox():
    tick = FakeClock()
    return ToolBox(SystemClock("Asia/Kolkata"), Stopwatch(tick), TimerManager(tick)), tick


# ---------------------------------------------------------------- the tools themselves

def test_only_local_tools_are_offered():
    assert TOOL_NAMES == {"calculate", "current_time", "current_date", "start_timer", "timer_status", "cancel_timer", "stopwatch"}


@pytest.mark.parametrize("arguments, expected", [
    ({"expression": "1240 / 3 * 1.1"}, str(1240 / 3 * 1.1)), ({"expression": "1,000 + 250"}, "1250"),
    ('{"expression": "6 × 7"}', "42"), ({"expression": "__import__('os')"}, "Error: that expression could not be calculated."),
    ({"expression": ""}, "Error: expression is required."), ({}, "Error: expression is required."),
    ("not json", "Error: arguments were not valid JSON."), (["2+2"], "Error: arguments must be an object."),
])
def test_calculate(arguments, expected):
    tools, _ = toolbox()
    assert tools.run("calculate", arguments) == expected


def test_unknown_tools_are_refused():
    tools, _ = toolbox()
    assert tools.run("web_search", {"query": "my address"}).startswith("Error: there is no tool")
    assert tools.run("remember", {}).startswith("Error: there is no tool")


def test_timer_tools():
    tools, tick = toolbox()
    assert tools.run("timer_status", {}) == "There isn't an active timer."
    assert tools.run("start_timer", {"seconds": 300}).startswith("Timer started for 5 minutes.")
    tick.now = 60
    assert tools.run("timer_status", {}) == "4 minutes remain on the timer."
    assert tools.run("cancel_timer", {}) == "Timer cancelled."
    assert tools.run("cancel_timer", {}) == "There isn't an active timer to cancel."
    assert tools.run("start_timer", {"seconds": "90"}).startswith("Timer started for 1 minute, 30 seconds.")


@pytest.mark.parametrize("seconds", [0, -5, 10 ** 9, True, "soon", None, float("nan")])
def test_bad_timer_lengths_are_refused(seconds):
    tools, _ = toolbox()
    assert tools.run("start_timer", {"seconds": seconds}).startswith("Error:")


def test_stopwatch_tool():
    tools, tick = toolbox()
    assert tools.run("stopwatch", {"action": "stop"}) == "There isn't a running stopwatch to stop."
    assert tools.run("stopwatch", {"action": "start"}) == "Stopwatch started."
    tick.now = 75
    assert tools.run("stopwatch", {"action": "elapsed"}) == "1 minute, 15 seconds have passed."
    assert tools.run("stopwatch", {"action": "stop"}) == "Stopwatch stopped at 1 minute, 15 seconds."
    assert tools.run("stopwatch", {"action": "explode"}).startswith("Error:")


def test_clock_tools():
    tools, _ = toolbox()
    assert tools.run("current_time", {}).startswith("It's ")
    assert tools.run("current_date", {}).startswith("Today is ")


def test_a_crashing_tool_becomes_an_error_result(monkeypatch):
    tools, _ = toolbox()
    monkeypatch.setattr(tools.clock, "time_response", lambda: 1 / 0)
    assert tools.run("current_time", {}) == "Error: the tool failed."


@pytest.mark.parametrize("message, expected", [
    ("split 1,240 three ways and add a 10% tip", True), ("if I pay 450 for 3 tickets how much is each", True),
    ("set a timer for the length of a football half", True), ("what time will it be 90 minutes from now", True),
    ("explain why the sky is blue", False), ("plan a 3 day trip to Goa", False), ("tell me a joke", False),
    ("who is the president of France?", False),
])
def test_tools_are_offered_only_when_useful(message, expected):
    assert might_need_tools(message) is expected


# ---------------------------------------------------------------- the Ollama client

def tool_call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def test_stream_collects_tool_calls_without_retrying(monkeypatch):
    requests = []

    def chat(**kwargs):
        requests.append(kwargs)
        return iter([{"message": {"content": "", "tool_calls": [tool_call("calculate", {"expression": "2+2"})]}},
                     {"message": {"content": ""}, "done": True}])

    monkeypatch.setattr(ollama_client, "chat", chat)
    calls = []
    assert list(generate_stream([], tools=[{"type": "function"}], tool_calls=calls)) == []
    assert calls == [("calculate", {"expression": "2+2"})]
    assert len(requests) == 1 and requests[0]["tools"] == [{"type": "function"}]


@pytest.mark.parametrize("arguments, expected", [('{"expression": "1+1"}', {"expression": "1+1"}), ("oops", {}), (None, {}), ("", {})])
def test_tool_arguments_are_always_an_object(monkeypatch, arguments, expected):
    monkeypatch.setattr(ollama_client, "chat", lambda **_: iter([
        {"message": {"content": "", "tool_calls": [tool_call("calculate", arguments)]}, "done": True}]))
    calls = []
    list(generate_stream([], tools=[{"type": "function"}], tool_calls=calls))
    assert calls == [("calculate", expected)]


def test_stream_reads_object_style_tool_calls(monkeypatch):
    from ollama import ChatResponse, Message

    call = Message.ToolCall(function=Message.ToolCall.Function(name="current_time", arguments={}))
    chunk = ChatResponse(model="m", message=Message(role="assistant", content="", tool_calls=[call]), done=True)
    monkeypatch.setattr(ollama_client, "chat", lambda **_: iter([chunk]))
    calls = []
    list(generate_stream([], tools=[{"type": "function"}], tool_calls=calls))
    assert calls == [("current_time", {})]


def test_models_without_tool_support_answer_without_tools(monkeypatch):
    import ollama

    requests = []

    def chat(**kwargs):
        requests.append(dict(kwargs))
        if "tools" in kwargs:
            raise ollama.ResponseError("registry.ollama.ai/library/gemma:2b does not support tools", 400)
        return iter([{"message": {"content": "Plain answer."}, "done": True}])

    monkeypatch.setattr(ollama_client, "chat", chat)
    assert "".join(generate_stream([], tools=[{"type": "function"}], tool_calls=[])) == "Plain answer."
    assert "tools" in requests[0] and "tools" not in requests[1]


# ---------------------------------------------------------------- the brain

def scripted_ollama(monkeypatch, *replies):
    """Each streamed request gets the next scripted reply: a string answer or a list of tool calls."""
    requests, script = [], list(replies)

    def chat(**kwargs):
        requests.append(kwargs)
        reply = script.pop(0)
        if isinstance(reply, list):
            return iter([{"message": {"content": "", "tool_calls": reply}}, {"message": {"content": ""}, "done": True}])
        if kwargs.get("stream"):
            return iter([{"message": {"content": reply}}, {"message": {"content": ""}, "done": True}])
        return {"message": {"content": reply}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    return requests


def brain():
    return Brain(extractor=lambda _: {"memories": []})


def test_model_uses_the_calculator_and_answers_from_its_result(isolated_sealos, monkeypatch):
    requests = scripted_ollama(monkeypatch, [tool_call("calculate", {"expression": "1240 / 3 * 1.1"})],
                               "Each person pays about 454.67.")
    shown = []
    result = brain().respond("split 1,240 three ways and add a 10% tip", on_text=shown.append)
    assert result.text == "Each person pays about 454.67."
    assert result.tools_used == ("calculate",) and result.streamed and "".join(shown) == result.text
    second = requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "calculate"
    assert second[-1] == {"role": "tool", "content": str(1240 / 3 * 1.1), "tool_name": "calculate"}
    saved = manager.load_history()
    assert [m["content"] for m in saved[-2:]] == ["split 1,240 three ways and add a 10% tip", result.text]


def test_model_can_start_the_shared_timer(isolated_sealos, monkeypatch):
    scripted_ollama(monkeypatch, [tool_call("start_timer", {"seconds": 2700})], "Timer set for 45 minutes.")
    seal = brain()
    seal.respond("set a timer for the length of a football half")
    assert seal.chat("how long is left") == "45 minutes remain on the timer."


def test_timer_without_a_duration_still_asks_when_tools_are_off(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOLS", "off")
    assert brain().chat("set a timer for the length of a football half") == "I need a timer duration, like 10 minutes."


def test_tools_are_not_offered_for_ordinary_questions(isolated_sealos, monkeypatch):
    requests = scripted_ollama(monkeypatch, "Rayleigh scattering.")
    result = brain().respond("explain why the sky is blue", on_text=lambda _: None)
    assert "tools" not in requests[0] and result.tools_used == ()


@pytest.mark.parametrize("mode, offered", [("on", True), ("off", False)])
def test_tools_setting(isolated_sealos, monkeypatch, mode, offered):
    monkeypatch.setenv("SEALOS_TOOLS", mode)
    requests = scripted_ollama(monkeypatch, "Fine.")
    brain().respond("tell me a joke", on_text=lambda _: None)
    assert ("tools" in requests[0]) is offered


def test_tools_are_not_offered_for_web_answers(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "on")
    monkeypatch.setenv("SEALOS_TOOLS", "on")
    requests = scripted_ollama(monkeypatch, "Sunny.")
    Brain(extractor=lambda _: {"memories": []}, searcher=lambda _: [{"title": "t", "body": "b", "href": "h"}]).respond(
        "what's the weather in Delhi")
    assert "tools" not in requests[0]


def test_endless_tool_calls_are_cut_off(isolated_sealos, monkeypatch):
    loop = [tool_call("current_time", {})]
    monkeypatch.setenv("SEALOS_TOOLS", "on")
    requests = scripted_ollama(monkeypatch, *([loop] * MAX_TOOL_ROUNDS), "It is noon.")
    result = brain().respond("is it lunchtime yet", on_text=lambda _: None)
    assert result.text == "It is noon." and result.tools_used == ("current_time",) * MAX_TOOL_ROUNDS
    assert "tools" not in requests[-1]


def test_works_without_streaming_too(isolated_sealos, monkeypatch):
    scripted_ollama(monkeypatch, [tool_call("calculate", {"expression": "450 / 3"})], "150 each.")
    assert brain().chat("if I pay 450 for 3 tickets how much is each") == "150 each.\n\n(Used: calculator.)"


# ---------------------------------------------------------------- settings

def test_tools_setting_values(tmp_path):
    assert load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path)}).tools_mode == "auto"
    assert load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_TOOLS": "no"}).tools_mode == "off"
    with pytest.raises(ConfigurationError):
        load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_TOOLS": "maybe"})
    config = tmp_path / "sealos.toml"
    config.write_text("tools = false\n", encoding="utf-8")
    assert read_config_file(config) == {"SEALOS_TOOLS": "off"}


def test_text_from_separate_rounds_is_kept_apart(isolated_sealos, monkeypatch):
    requests = []
    replies = [[{"message": {"content": "Let me check."}}, {"message": {"content": "", "tool_calls": [tool_call("current_time", {})]}, "done": True}],
               [{"message": {"content": "It's noon."}, "done": True}]]

    def chat(**kwargs):
        requests.append(kwargs)
        return iter(replies.pop(0))

    monkeypatch.setattr(ollama_client, "chat", chat)
    shown = []
    result = brain().respond("how long until lunch from now", on_text=shown.append)
    assert "".join(shown) == result.text == "Let me check. It's noon."
