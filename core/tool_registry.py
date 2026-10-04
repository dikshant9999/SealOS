"""One registry for every tool Seal can use.

A tool is declared once, with a description and the arguments it takes. The brain and the router then
reach it by name, so adding a tool does not mean changing them. Each tool also says whether the model may
call it on its own: only local, low-risk tools are offered to the model, while tools that send data out or
change what Seal knows (web search, memory) run only on an explicit user command.
"""

import json
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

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


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[dict], Any]
    parameters: dict | None = None  # JSON-schema properties: {"seconds": {"type": "number", ...}}
    required: tuple[str, ...] = ()
    offered_to_model: bool = True

    def spec(self) -> dict:
        """The tool as Ollama's tool-calling API describes it."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.parameters or {}, "required": list(self.required)},
        }}


def _check_arguments(tool: Tool, arguments: dict) -> dict:
    """Check required arguments and simple types (string, number, enum); return the arguments to use."""
    checked = dict(arguments)
    for name in tool.required:
        if checked.get(name) in (None, ""):
            raise ToolInputError(f"{name} is required.")
    for name, schema in (tool.parameters or {}).items():
        if name not in checked or checked[name] is None:
            continue
        value, kind = checked[name], schema.get("type")
        if kind == "number":
            if isinstance(value, str):
                try:
                    value = float(value)
                except ValueError:
                    raise ToolInputError(f"{name} must be a number.") from None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ToolInputError(f"{name} must be a number.")
        elif kind == "string" and not isinstance(value, str):
            raise ToolInputError(f"{name} must be text.")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolInputError(f"{name} must be one of: {', '.join(map(str, schema['enum']))}.")
        checked[name] = value
    return checked


class ToolRegistry:
    def __init__(self, tools: list[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"A tool called {tool.name!r} is already registered.")
        self._tools[tool.name] = tool

    def names(self, *, model_only: bool = False) -> frozenset[str]:
        return frozenset(name for name, tool in self._tools.items() if tool.offered_to_model or not model_only)

    def model_specs(self) -> list[dict]:
        return [tool.spec() for tool in self._tools.values() if tool.offered_to_model]

    def call(self, name: str, arguments: dict | None = None) -> Any:
        """Run a tool for Seal itself. Bad arguments raise ToolInputError; tool failures propagate."""
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(name)
        return tool.run(_check_arguments(tool, arguments or {}))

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
        except ToolInputError as error:
            return f"Error: {error}"
        except Exception:  # A tool failure becomes a result the model can explain, never a crash.
            logger.warning("Model tool %s failed.", name, exc_info=True)
            return "Error: the tool failed."
