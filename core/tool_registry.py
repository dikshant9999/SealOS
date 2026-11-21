"""One registry for every tool Seal can use.

A tool is declared once, with a description and the arguments it takes. The brain and the router then
reach it by name, so adding a tool does not mean changing them. Each tool also says whether the model may
call it on its own: only local, low-risk tools are offered to the model, while tools that send data out or
change what Seal knows (web search, memory) run only on an explicit user command.

Every run is checked against the tool's declared arguments, limited in time, and written to the log.
Tools marked ``isolated`` run in a separate process (see core/sandbox.py) that is killed if it overruns.

Permissions: every tool has a policy. "allow" runs it, "block" never does, and "ask" runs it only after the
user agrees, unless the user asked for it directly (a "look up ..." command is its own consent). The default
policy follows how risky the tool is; the user can override it per tool in the settings.
"""

import json
import logging
import math
import threading
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

from core import sandbox

logger = logging.getLogger(__name__)


class ToolInputError(ValueError):
    """The tool was given arguments it cannot use.

    The message is written for the model ("seconds must be a number."); ``user_message``, when given,
    is what a person sees instead.
    """

    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        self.user_message = user_message or message[:1].upper() + message[1:]


class UnknownToolError(KeyError):
    """No tool with that name is registered (or it is not available to the caller)."""


class ToolTimeoutError(Exception):
    """The tool did not finish within its time limit."""


class ToolNotAllowedError(Exception):
    """The tool is blocked in the settings, or the user did not agree to run it."""

    def __init__(self, message: str, user_message: str):
        super().__init__(message)
        self.user_message = user_message


ALLOW, ASK, BLOCK = "allow", "ask", "block"
POLICIES = (ALLOW, ASK, BLOCK)
# How risky a tool is: "read" only looks something up on this computer, "change" changes something local and
# easy to undo (a timer), "external" sends data off this computer, "sensitive" touches files, apps or accounts.
DEFAULT_POLICY = {"read": ALLOW, "change": ALLOW, "external": ASK, "sensitive": ASK}
DEFAULT_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[dict], Any]
    parameters: dict | None = None  # JSON-schema properties: {"seconds": {"type": "number", ...}}
    required: tuple[str, ...] = ()
    offered_to_model: bool = True
    risk: str = "read"
    action: Callable[[dict], str] | None = None  # what running it would do, in words, for permission questions
    label: str = ""  # short name shown to the user ("calculator"); defaults to the tool name
    # None runs the tool in the caller's thread with no limit: only for Seal's own steps that may stop to ask the user
    # a yes/no question (memory), never for tools the model can call.
    timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS
    isolated: bool = False  # run in a separate, killable process; ``run`` must then be a module-level function

    def describe(self, arguments: dict) -> str:
        return self.action(arguments) if self.action else f"use the {self.name} tool"

    def spec(self) -> dict:
        """The tool as Ollama's tool-calling API describes it."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.parameters or {}, "required": list(self.required)},
        }}


def _range_error(name: str, schema: dict) -> ToolInputError:
    low, high = schema.get("minimum"), schema.get("maximum")
    bounds = f"between {low:g} and {high:g}" if low is not None and high is not None else \
        f"at least {low:g}" if low is not None else f"at most {high:g}"
    return ToolInputError(f"{name} must be {bounds}.", user_message=schema.get("range_message"))


def _check_arguments(tool: Tool, arguments: dict) -> dict:
    """Check arguments against the tool's declared parameters and return only the declared ones.

    Supported checks: required, type (string, number, integer, boolean), enum, minimum / maximum for numbers,
    and maxLength for text. ``range_message`` in a parameter gives the user-facing wording for range errors.
    """
    parameters = tool.parameters or {}
    for name in tool.required:
        if arguments.get(name) in (None, ""):
            raise ToolInputError(f"{name} is required.")
    checked = {}
    for name, schema in parameters.items():
        if arguments.get(name) is None:
            continue
        value, kind = arguments[name], schema.get("type")
        if kind in ("number", "integer"):
            if isinstance(value, str):
                try:
                    value = float(value)
                except ValueError:
                    raise ToolInputError(f"{name} must be a number.") from None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ToolInputError(f"{name} must be a number.")
            if kind == "integer":
                if value != int(value):
                    raise ToolInputError(f"{name} must be a whole number.")
                value = int(value)
            if ("minimum" in schema and value < schema["minimum"]) or ("maximum" in schema and value > schema["maximum"]):
                raise _range_error(name, schema)
        elif kind == "string":
            if not isinstance(value, str):
                raise ToolInputError(f"{name} must be text.")
            if len(value) > schema.get("maxLength", 1000):
                raise ToolInputError(f"{name} is too long (at most {schema.get('maxLength', 1000)} characters).")
        elif kind == "boolean" and not isinstance(value, bool):
            raise ToolInputError(f"{name} must be true or false.")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolInputError(f"{name} must be one of: {', '.join(map(str, schema['enum']))}.")
        checked[name] = value
    return checked  # arguments the tool did not declare are dropped, so a tool only ever sees what it asked for


def _run_with_time_limit(tool: Tool, arguments: dict) -> Any:
    """Run the tool, giving up after its time limit. Isolated tools run in a separate process that is killed;
    others run in a background thread that is abandoned (it cannot be stopped, so only quick, local tools run this way)."""
    if tool.timeout_seconds is None:
        return tool.run(arguments)
    if tool.isolated:
        try:
            return sandbox.run_isolated(tool.run, arguments, tool.timeout_seconds)
        except sandbox.SandboxTimeout:
            raise ToolTimeoutError(tool.name) from None
        except sandbox.SandboxInputError as error:
            raise ToolInputError(str(error), user_message=error.user_message) from None
    outcome = {}

    def work():
        try:
            outcome["result"] = tool.run(arguments)
        except BaseException as error:  # handed to the caller below
            outcome["error"] = error

    worker = threading.Thread(target=work, name=f"seal-tool-{tool.name}", daemon=True)
    worker.start()
    worker.join(tool.timeout_seconds)
    if worker.is_alive():
        raise ToolTimeoutError(tool.name)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


class ToolRegistry:
    def __init__(self, tools: list[Tool] = (), *, confirm: Callable[[Tool, dict], bool] | None = None):
        self._tools: dict[str, Tool] = {}
        self._overrides: dict[str, str] = {}
        # Asks the user whether a tool may run; without it, "ask" tools are refused unless the user requested them.
        self.confirm = confirm
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"A tool called {tool.name!r} is already registered.")
        if tool.risk not in DEFAULT_POLICY:
            raise ValueError(f"Unknown risk level {tool.risk!r} for tool {tool.name!r}.")
        if tool.timeout_seconds is None and tool.offered_to_model:
            raise ValueError(f"Tool {tool.name!r} has no time limit, so it cannot be offered to the model.")
        self._tools[tool.name] = tool

    def set_policies(self, policies: dict[str, str]) -> None:
        """Override the default policy of some tools, e.g. {"web_search": "block"}."""
        unknown = sorted(set(policies) - set(self._tools))
        if unknown:
            raise UnknownToolError(", ".join(unknown))
        bad = sorted(name for name, policy in policies.items() if policy not in POLICIES)
        if bad:
            raise ValueError(f"Tool permissions must be allow, ask or block (check: {', '.join(bad)}).")
        self._overrides.update(policies)

    def explicitly(self, name: str) -> str | None:
        """The policy the user set for this tool in the settings ("allow", "ask" or "block"), or None when they did not."""
        return self._overrides.get(name)

    def policy(self, name: str) -> str:
        return self._overrides.get(name) or DEFAULT_POLICY[self._tools[name].risk]

    def names(self, *, model_only: bool = False) -> frozenset[str]:
        return frozenset(name for name, tool in self._tools.items() if tool.offered_to_model or not model_only)

    def model_specs(self) -> list[dict]:
        """Tools the model may call; blocked tools are not even offered."""
        return [tool.spec() for tool in self._tools.values() if tool.offered_to_model and self.policy(tool.name) != BLOCK]

    def call(self, name: str, arguments: dict | None = None, *, requested_by_user: bool = False) -> Any:
        """Run a tool for Seal itself. Bad arguments raise ToolInputError, a refused permission raises
        ToolNotAllowedError, and tool failures propagate."""
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(name)
        checked = _check_arguments(tool, arguments or {})
        policy = self.policy(name)
        caller = "user" if requested_by_user else "model"
        if policy == BLOCK:
            logger.info("tool_audit tool=%s caller=%s outcome=blocked", name, caller)
            raise ToolNotAllowedError("the user has turned this tool off.",
                                      f"The {name} tool is turned off in your settings, so I can't {tool.describe(checked)}.")
        if policy == ASK and not requested_by_user:
            if self.confirm is None or not self.confirm(tool, checked):
                logger.info("tool_audit tool=%s caller=%s outcome=declined", name, caller)
                raise ToolNotAllowedError("the user did not allow this.", f"Okay, I won't {tool.describe(checked)}.")
        started, outcome = perf_counter(), "error"
        try:
            result = _run_with_time_limit(tool, checked)
            outcome = "ok"
            return result
        except ToolTimeoutError:
            outcome = "timeout"
            raise
        except ToolInputError:
            outcome = "bad_input"
            raise
        finally:
            # Argument names only: values can be personal (a search query, a file name).
            logger.info("tool_audit tool=%s caller=%s outcome=%s elapsed_ms=%.0f arguments=%s", name, caller, outcome,
                        (perf_counter() - started) * 1000, ",".join(sorted(checked)) or "-")

    def label(self, name: str) -> str:
        tool = self._tools.get(name)
        return (tool.label or tool.name) if tool else name

    def run_for_model(self, name: str, arguments: object) -> str:
        """Run a tool the model asked for. Every outcome, including failure, is a short text result."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                return "Error: arguments were not valid JSON."
        if not isinstance(arguments, dict):
            return "Error: arguments must be an object."
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None or not tool.offered_to_model:
            return f"Error: there is no tool called {str(name)[:40]!r}."
        try:
            return str(self.call(name, arguments))
        except (ToolInputError, ToolNotAllowedError) as error:
            return f"Error: {error}"
        except ToolTimeoutError:
            return "Error: the tool took too long and was stopped."
        except Exception:  # A tool failure becomes a result the model can explain, never a crash.
            logger.warning("Model tool %s failed.", name, exc_info=True)
            return "Error: the tool failed."
