"""Phase 3.7: risky tools run sandboxed, and the first file tools use the sandbox."""

import os
import sys
from functools import partial

import pytest

from commands.time_tools import Stopwatch, SystemClock, TimerManager
from core import file_tools, sandbox
from core.config import load_settings
from core.model_tools import ToolBox, might_need_tools
from core.sandbox import SandboxInputError, confine
from core.tool_registry import ToolTimeoutError


def toolbox(workspace, confirm=lambda tool, arguments: True):
    return ToolBox(SystemClock("Asia/Kolkata"), Stopwatch(), TimerManager(), confirm=confirm, workspace_dir=workspace)


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "todo.txt").write_text("buy milk\ncall Riya\n", encoding="utf-8")
    (root / "photo.jpg").write_bytes(b"\xff\xd8\0\0binary")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    return root


@pytest.mark.parametrize("path", ["../secret.txt", "notes/../../secret.txt", "/etc/passwd", "C:\\Windows\\win.ini",
                                  "C:secret.txt", "\\\\server\\share\\x", "~/secret.txt", "notes\\..\\..\\secret.txt"])
def test_paths_cannot_leave_the_workspace(workspace, path):
    with pytest.raises(SandboxInputError):
        confine(workspace, path)


@pytest.mark.skipif(not hasattr(os, "symlink") or sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_links_pointing_outside_are_refused(workspace):
    (workspace / "escape").symlink_to(workspace.parent)
    with pytest.raises(SandboxInputError):
        confine(workspace, "escape/secret.txt")


def test_paths_inside_are_allowed(workspace):
    assert confine(workspace, "notes/todo.txt") == (workspace / "notes" / "todo.txt").resolve()
    assert confine(workspace, "") == workspace.resolve()


def test_file_tools_read_and_list(workspace):
    assert file_tools.read_file(str(workspace), {"path": "notes/todo.txt"}) == "buy milk\ncall Riya\n"
    assert file_tools.list_files(str(workspace), {}) == "notes/\nphoto.jpg (10 bytes)"
    with pytest.raises(SandboxInputError, match="not a text file"):
        file_tools.read_file(str(workspace), {"path": "photo.jpg"})


def test_long_files_are_cut(workspace):
    (workspace / "big.txt").write_text("a" * (file_tools.MAX_READ_CHARS + 50), encoding="utf-8")
    text = file_tools.read_file(str(workspace), {"path": "big.txt"})
    assert text.startswith("a" * 100) and text.endswith(f"[Only the first {file_tools.MAX_READ_CHARS} characters of big.txt were read.]")


def test_the_model_reads_files_through_the_sandbox(workspace):
    tools = toolbox(workspace)
    assert {"list_files", "read_file"} <= tools.names(model_only=True)
    assert tools.run_for_model("read_file", {"path": "notes/todo.txt"}) == "buy milk\ncall Riya\n"
    assert tools.run_for_model("read_file", {"path": "../secret.txt"}) == \
        "Error: paths may not go up a folder with '..'."
    assert tools.run_for_model("read_file", {"path": "missing.txt"}) == "Error: that file does not exist."
    assert tools.label("read_file") == "files"


def test_file_tools_ask_first(workspace):
    asked = []
    tools = toolbox(workspace, confirm=lambda tool, arguments: asked.append(tool.describe(arguments)) or False)
    assert tools.policy("read_file") == "ask"
    assert tools.run_for_model("read_file", {"path": "notes/todo.txt"}) == "Error: the user did not allow this."
    assert asked == ["read the file notes/todo.txt in your workspace"]


def _sleep_forever(_arguments):
    import time
    time.sleep(60)


def _crash(_arguments):
    raise ValueError("boom")


def test_an_overrunning_isolated_tool_is_killed(monkeypatch):
    monkeypatch.setattr(sandbox, "STARTUP_ALLOWANCE_SECONDS", 3)
    with pytest.raises(sandbox.SandboxTimeout):
        sandbox.run_isolated(_sleep_forever, {}, 0.1)


def test_a_crashing_isolated_tool_does_not_take_seal_down():
    with pytest.raises(sandbox.SandboxError, match="ValueError: boom"):
        sandbox.run_isolated(_crash, {}, 5)


def test_isolated_timeouts_become_tool_timeouts(workspace, monkeypatch):
    monkeypatch.setattr(sandbox, "STARTUP_ALLOWANCE_SECONDS", 3)
    tools = toolbox(workspace)
    tools.register(type(tools._tools["read_file"])("sleepy", "Sleeps.", _sleep_forever, timeout_seconds=0.1, isolated=True))
    with pytest.raises(ToolTimeoutError):
        tools.call("sleepy")


def test_workspace_setting(tmp_path):
    settings = load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_USER_ID": "kaiser"})
    assert settings.workspace_dir == (tmp_path / "users" / "kaiser" / "workspace").resolve()
    custom = load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_WORKSPACE_DIR": str(tmp_path / "w")})
    assert custom.workspace_dir == (tmp_path / "w").resolve()


@pytest.mark.parametrize("message", ["what's in my todo.txt", "list the files in my workspace", "मेरी फ़ाइल पढ़ो"])
def test_file_questions_offer_tools(message):
    assert might_need_tools(message)
