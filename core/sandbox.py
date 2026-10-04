"""Sandbox for risky tools: confined file paths and a separate, killable process.

Two protections, used together by tools marked ``isolated``:

* ``confine`` turns a path the model gave into a path inside one folder (the workspace) and refuses anything
  that would leave it: absolute paths, drive letters, "..", or links pointing outside.
* ``run_isolated`` runs the tool in a fresh Python process. A crash cannot take Seal down, and a tool that
  overruns its time limit is killed rather than left running in the background.
"""

import multiprocessing
import queue
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

# Spawned processes take a moment to start (longest on Windows), so a short wait is added to every time limit.
STARTUP_ALLOWANCE_SECONDS = 5.0


class SandboxInputError(Exception):
    """The tool refused its input (for example a path outside the workspace)."""

    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        self.user_message = user_message or f"I couldn't do that: {message}"


class SandboxTimeout(Exception):
    """The isolated tool was killed because it ran past its time limit."""


class SandboxError(RuntimeError):
    """The isolated tool failed or its process died."""


def confine(root: Path, relative: str) -> Path:
    """Return ``relative`` resolved inside ``root``, or raise SandboxInputError if it points anywhere else."""
    text = (relative or ".").strip()
    windows, posix = PureWindowsPath(text), PurePosixPath(text.replace("\\", "/"))
    if windows.drive or windows.root or posix.is_absolute() or text.startswith("~"):
        raise SandboxInputError("only paths inside the workspace folder are allowed.",
                                "I can only use files inside your Seal workspace folder.")
    if ".." in posix.parts:
        raise SandboxInputError("paths may not go up a folder with '..'.",
                                "I can only use files inside your Seal workspace folder.")
    base = root.resolve()
    target = (base / posix).resolve()  # follows links, so a link pointing outside is caught below
    if target != base and base not in target.parents:
        raise SandboxInputError("that path leads outside the workspace folder.",
                                "I can only use files inside your Seal workspace folder.")
    return target


def _child(results, func: Callable[[dict], Any], arguments: dict) -> None:
    try:
        results.put(("ok", func(arguments)))
    except SandboxInputError as error:
        results.put(("input", str(error), error.user_message))
    except Exception as error:  # reported to the parent, which logs it
        results.put(("error", f"{type(error).__name__}: {error}"))


def run_isolated(func: Callable[[dict], Any], arguments: dict, timeout_seconds: float) -> Any:
    """Run ``func(arguments)`` in a separate process; kill it after ``timeout_seconds``.

    ``func`` and its result must be picklable (a module-level function or a functools.partial of one).
    """
    context = multiprocessing.get_context("spawn")  # a clean interpreter on every platform, as on Windows
    results = context.Queue()
    process = context.Process(target=_child, args=(results, func, arguments), name="seal-sandbox", daemon=True)
    process.start()
    try:
        outcome = results.get(timeout=timeout_seconds + STARTUP_ALLOWANCE_SECONDS)
    except queue.Empty:
        raise SandboxTimeout() from None
    finally:
        process.join(1)
        if process.is_alive():
            process.kill()
            process.join(1)
        results.close()
    if outcome[0] == "ok":
        return outcome[1]
    if outcome[0] == "input":
        raise SandboxInputError(outcome[1], outcome[2])
    raise SandboxError(outcome[1])
