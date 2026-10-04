"""Phase 3: allow, ask or block each tool."""

import pytest

import app
from commands.time_tools import Stopwatch, SystemClock, TimerManager
from core.brain import Brain
from core.config import ConfigurationError, load_settings, read_config_file
from core.model_tools import ToolBox
from core.tool_registry import ASK, ToolNotAllowedError


def toolbox(confirm=None, searched=None):
    tools = ToolBox(SystemClock("Asia/Kolkata"), Stopwatch(), TimerManager(),
                    searcher=lambda query: (searched if searched is not None else []).append(query) or [], confirm=confirm)
    return tools


def brain(**kwargs):
    return Brain(generator=lambda _: "model reply", extractor=lambda _: {"memories": []}, **kwargs)


def test_defaults_follow_how_risky_a_tool_is():
    tools = toolbox()
    assert {name: tools.policy(name) for name in sorted(tools.names())} == {
        "calculate": "allow", "cancel_timer": "allow", "current_date": "allow", "current_time": "allow",
        "start_timer": "allow", "stopwatch": "allow", "timer_status": "allow", "web_search": "ask"}


def test_a_direct_command_counts_as_consent():
    searched = []
    tools = toolbox(searched=searched)
    tools.call("web_search", {"query": "news"}, requested_by_user=True)
    with pytest.raises(ToolNotAllowedError):
        tools.call("web_search", {"query": "my address"})
    assert searched == ["news"]


@pytest.mark.parametrize("answer, allowed", [(True, True), (False, False)])
def test_ask_tools_run_only_when_the_user_agrees(answer, allowed):
    asked = []
    tools = toolbox(confirm=lambda tool, arguments: asked.append(tool.describe(arguments)) or answer)
    tools.set_policies({"start_timer": ASK})
    result = tools.run_for_model("start_timer", {"seconds": 300})
    assert asked == ["start a timer for 5 minutes"]
    assert (tools.timers.status() is not None) is allowed
    assert result.startswith("Timer started") if allowed else result == "Error: the user did not allow this."


def test_blocked_tools_are_not_offered_to_the_model_or_run():
    tools = toolbox(confirm=lambda *_: pytest.fail("blocked tools are never asked about"))
    tools.set_policies({"start_timer": "block"})
    assert "start_timer" not in {spec["function"]["name"] for spec in tools.model_specs()}
    assert tools.run_for_model("start_timer", {"seconds": 60}) == "Error: the user has turned this tool off."
    assert tools.timers.status() is None


def test_blocked_tools_from_settings(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=block, start_timer=block")
    searched = []
    seal = brain(searcher=lambda query: searched.append(query) or [])
    assert seal.chat("look up the weather in Delhi") == \
        'The web_search tool is turned off in your settings, so I can\'t search the web for "the weather in Delhi".'
    assert seal.chat("set a timer for 2 minutes") == "The start_timer tool is turned off in your settings, so I can't start a timer for 2 minutes."
    assert searched == [] and seal.timers.status() is None
    assert seal.chat("12 + 4") == "16"


def test_asked_tools_still_run_when_you_ask_directly(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "start_timer=ask")
    seal = brain(confirm=lambda *_: pytest.fail("a direct command needs no question"))
    assert seal.chat("set a timer for 2 minutes").startswith("Timer started for 2 minutes")


def test_unknown_tool_names_are_reported(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_serch=block")
    with pytest.raises(ConfigurationError, match="web_serch"):
        brain()


@pytest.mark.parametrize("value", ["web_search", "web_search=maybe", "web search=block", "=ask"])
def test_bad_permission_settings_are_refused(tmp_path, value):
    with pytest.raises(ConfigurationError):
        load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_TOOL_PERMISSIONS": value})


def test_permissions_in_the_settings_file(tmp_path):
    config = tmp_path / "sealos.toml"
    config.write_text('tool_permissions = { web_search = "block", stopwatch = "ask" }\n', encoding="utf-8")
    values = read_config_file(config)
    assert values == {"SEALOS_TOOL_PERMISSIONS": "web_search=block, stopwatch=ask"}
    settings = load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), **values})
    assert settings.tool_permissions == {"web_search": "block", "stopwatch": "ask"}


@pytest.mark.parametrize("typed, allowed", [("y", True), ("YES", True), ("haan", True), ("n", False), ("", False)])
def test_terminal_asks_before_running(monkeypatch, capsys, typed, allowed):
    tool = toolbox()._tools["web_search"]
    monkeypatch.setattr("builtins.input", lambda prompt: print(prompt, end="") or typed)
    assert app.ask_permission(tool, {"query": "news"}) is allowed
    assert 'Seal wants to search the web for "news". Allow? y/n' in capsys.readouterr().out


def test_no_answer_means_no(monkeypatch):
    def closed(_prompt):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)
    assert app.ask_permission(toolbox()._tools["web_search"], {"query": "news"}) is False


def test_a_settings_mistake_stops_startup_cleanly(isolated_sealos, monkeypatch, capsys):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "nope=block")
    from llm.ollama_client import HealthReport
    assert app.main(health_check=lambda _s: HealthReport("ok", "ok", "h", "m")) == 2
    assert "nope" in capsys.readouterr().out
