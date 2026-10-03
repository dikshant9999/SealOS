"""Configurable Ollama boundary: timeouts, classified failures, startup health, and telemetry."""

import json
import logging
import os
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Iterator, Mapping

import httpx  # Installed with (and used by) the ollama package; needed to classify transport failures.
import ollama

from core.config import Settings, load_settings


logger = logging.getLogger(__name__)
OLLAMA_DEFAULT_HOST = "http://127.0.0.1:11434"


class LLMError(RuntimeError):
    """Raised when the configured local model cannot produce a response."""

    user_message = (
        "I can't reach my local language model right now. Please make sure Ollama is running "
        "and the configured model is available."
    )


class LLMUnavailableError(LLMError):
    """Ollama could not be reached (not running, refused connection, network failure)."""

    user_message = "I can't reach Ollama right now. Please make sure it's running."


class LLMTimeoutError(LLMError):
    """Ollama did not answer within the configured timeout."""

    user_message = "My local model took too long to respond, so I stopped waiting. Please try again."


class LLMModelMissingError(LLMError):
    """The configured model is not installed in Ollama."""

    def __init__(self, message: str, model: str):
        super().__init__(message)
        self.model = model

    @property
    def user_message(self) -> str:
        return f"The model {self.model} isn't installed in Ollama. You can install it with: ollama pull {self.model}"


class LLMConfigurationError(LLMError):
    """The Ollama endpoint configuration is invalid."""

    user_message = "My Ollama endpoint setting looks invalid. Please check SEALOS_OLLAMA_HOST or OLLAMA_HOST."


class LLMResponseError(LLMError):
    """Ollama answered, but not with a usable response."""

    user_message = "My local model gave an unusable response. Please try again."


def describe_host(settings: Settings) -> str:
    """The endpoint the Ollama client will use, for diagnostics."""
    return settings.ollama_host or os.environ.get("OLLAMA_HOST", "").strip() or f"{OLLAMA_DEFAULT_HOST} (Ollama default)"


def create_client(settings: Settings, *, timeout: float | None = None) -> ollama.Client:
    """Build a client for the configured endpoint; the timeout comes from shared settings."""
    return ollama.Client(host=settings.ollama_host, timeout=timeout if timeout is not None else settings.llm_timeout_seconds)


def classify_error(error: BaseException, *, model: str) -> LLMError:
    """Map an exception raised by the Ollama library or its HTTP layer to a SealOS LLM error."""
    if isinstance(error, LLMError):
        return error
    if isinstance(error, httpx.TimeoutException):
        return LLMTimeoutError("Ollama did not respond within the configured timeout.")
    if isinstance(error, (httpx.InvalidURL, httpx.UnsupportedProtocol)):
        return LLMConfigurationError("The Ollama endpoint URL is invalid.")
    if isinstance(error, (ConnectionError, httpx.TransportError)):
        return LLMUnavailableError("Could not connect to Ollama.")
    if isinstance(error, ollama.ResponseError):
        if getattr(error, "status_code", None) == 404:
            return LLMModelMissingError(f"Ollama reports that model '{model}' is not installed.", model)
        return LLMResponseError(f"Ollama returned an error (status {getattr(error, 'status_code', 'unknown')}).")
    return LLMError(f"Unexpected Ollama client failure: {type(error).__name__}.")


def chat(**kwargs: Any) -> Any:
    """Single model call through a client that honours the configured timeout.

    Kept as a module-level seam so tests can substitute it without a live Ollama server.
    """
    return create_client(load_settings()).chat(**kwargs)


def configured_model() -> str:
    return load_settings().model


_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def _field(response: Any, name: str) -> Any:
    """Read a field from a dict-style or object-style (ollama>=0.4) response."""
    if isinstance(response, dict):
        return response.get(name)
    return getattr(response, name, None)


def _thinking_unsupported(error: BaseException) -> bool:
    message = str(error).lower()
    return ("think" in message and "support" in message) or (isinstance(error, TypeError) and "think" in message)


def _tools_unsupported(error: BaseException) -> bool:
    message = str(error).lower()
    return "tools" in message and "support" in message


def _call_model(settings: Settings, selected_model: str, messages: list[dict], *, think: bool, stream: bool = False,
                tools: list[dict] | None = None) -> Any:
    request = dict(
        model=selected_model,
        messages=messages,
        options={"temperature": settings.temperature},
        keep_alive=settings.ollama_keep_alive,
        think=think,
    )
    if stream:
        request["stream"] = True
    if tools:
        request["tools"] = tools
    for _attempt in range(3):
        try:
            return chat(**request)
        except Exception as error:
            # Older Ollama versions or some models reject the think or tools options; retry without them.
            if "think" in request and _thinking_unsupported(error):
                logger.info("Model %s does not accept the think option; retrying without it.", selected_model)
                request.pop("think")
            elif "tools" in request and _tools_unsupported(error):
                logger.info("Model %s does not support tool calling; answering without tools.", selected_model)
                request.pop("tools")
            else:
                raise
    return chat(**request)


def _resolve_think(settings: Settings, think: bool | None) -> bool:
    """Explicit settings win; in "auto" mode the caller's hint decides (default: no thinking)."""
    if settings.think_mode == "on":
        return True
    if settings.think_mode == "off":
        return False
    return bool(think)


def _log_timings(settings: Settings, model: str, think: bool, started: float, final: Any,
                 first_token_ms: float | None = None, thinking_chars: int | None = None) -> None:
    if not settings.log_timings:
        return
    eval_count, eval_duration = _field(final, "eval_count"), _field(final, "eval_duration")
    load_duration, prompt_tokens = _field(final, "load_duration"), _field(final, "prompt_eval_count")
    if thinking_chars is None:
        message = _field(final, "message")
        thinking = _field(message, "thinking") if message is not None else None
        thinking_chars = len(thinking) if isinstance(thinking, str) else 0
    logger.info(
        "ollama_generation model=%s think=%s elapsed_ms=%.0f first_token_ms=%s load_ms=%s prompt_tokens=%s "
        "output_tokens=%s tokens_per_second=%s thinking_chars=%s",
        model, think, (perf_counter() - started) * 1000,
        round(first_token_ms) if first_token_ms is not None else None,
        round(load_duration / 1_000_000) if isinstance(load_duration, int) else None,
        prompt_tokens, eval_count,
        round(eval_count / (eval_duration / 1e9), 1) if isinstance(eval_count, int) and eval_duration else None,
        thinking_chars,
    )


def generate(messages: list[dict], *, model: str | None = None, think: bool | None = None) -> str:
    """Generate one complete response and validate the shape returned by Ollama."""
    settings = load_settings()
    selected_model = model or settings.model
    use_think = _resolve_think(settings, think)
    started = perf_counter()
    try:
        response = _call_model(settings, selected_model, messages, think=use_think)
    except Exception as error:  # External-library boundary: every failure is classified and re-raised.
        classified = classify_error(error, model=selected_model)
        logger.warning("Ollama generation failed: %s (%s: %s)", classified, type(error).__name__, error)
        raise classified from error
    try:
        content = response["message"]["content"]
    except (KeyError, TypeError) as error:
        raise LLMResponseError("Ollama returned an invalid response.") from error

    if isinstance(content, str):
        content = _THINK_BLOCK.sub("", content, count=1)  # some model versions inline their reasoning
    if not isinstance(content, str) or not content.strip():
        raise LLMResponseError("Ollama returned an empty response.")
    _log_timings(settings, selected_model, use_think, started, response)
    return content.strip()


class _InlineThinkFilter:
    """Hide a leading <think>...</think> block from streamed text."""

    def __init__(self):
        self._buffer, self._state = "", "start"  # start -> (thinking ->) passing

    def feed(self, text: str) -> str:
        if self._state == "passing":
            return text
        self._buffer += text
        if self._state == "start":
            stripped = self._buffer.lstrip()
            if not stripped:
                return ""
            if "<think>".startswith(stripped[:7]) and len(stripped) < 7:
                return ""  # could still become "<think>"
            if not stripped.startswith("<think>"):
                self._state, out, self._buffer = "passing", stripped, ""
                return out
            self._state = "thinking"
        end = self._buffer.find("</think>")
        if end < 0:
            return ""
        out = self._buffer[end + len("</think>"):].lstrip()
        self._state, self._buffer = "passing", ""
        return out

    def flush(self) -> str:
        out = self._buffer.lstrip() if self._state == "start" else ""
        self._buffer = ""
        return out


def _tool_call(call: Any) -> tuple[str, Any] | None:
    function = _field(call, "function")
    name = _field(function, "name") if function is not None else None
    if not isinstance(name, str) or not name:
        return None
    arguments = _field(function, "arguments")
    if isinstance(arguments, str):  # some model templates return the arguments as JSON text
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            arguments = None
    # Arguments are sent back to Ollama with the conversation, which requires an object.
    return name, dict(arguments) if isinstance(arguments, Mapping) else {}


def generate_stream(messages: list[dict], *, model: str | None = None, think: bool | None = None,
                    tools: list[dict] | None = None, tool_calls: list | None = None) -> Iterator[str]:
    """Yield the response text in pieces as Ollama produces it.

    With ``tools``, any tool calls the model makes are appended to ``tool_calls`` as (name, arguments) pairs;
    a reply that is only tool calls is valid and yields no text.
    Raises the same classified LLM errors as generate(), either before the first piece or mid-stream.
    """
    settings = load_settings()
    selected_model = model or settings.model
    use_think = _resolve_think(settings, think)
    started = perf_counter()
    first_token_ms, produced, thinking_chars, final = None, False, 0, None
    chunk_count, raw_chars = 0, 0
    hide_inline = _InlineThinkFilter()
    requested_tools = False
    try:
        for chunk in _call_model(settings, selected_model, messages, think=use_think, stream=True, tools=tools):
            final = chunk
            chunk_count += 1
            message = _field(chunk, "message")
            thinking = _field(message, "thinking") if message is not None else None
            if isinstance(thinking, str):
                thinking_chars += len(thinking)
            calls = _field(message, "tool_calls") if message is not None else None
            if tools and calls:
                for call in calls:
                    parsed = _tool_call(call)
                    if parsed is not None and tool_calls is not None:
                        tool_calls.append(parsed)
                        requested_tools = True
            piece = _field(message, "content") if message is not None else None
            if not isinstance(piece, str) or not piece:
                continue
            raw_chars += len(piece)
            visible = hide_inline.feed(piece)
            if visible:
                if first_token_ms is None:
                    first_token_ms = (perf_counter() - started) * 1000
                produced = produced or bool(visible.strip())
                yield visible
        rest = hide_inline.flush()
        if rest:
            produced = produced or bool(rest.strip())
            yield rest
    except LLMError:
        raise
    except Exception as error:  # External-library boundary: every failure is classified and re-raised.
        classified = classify_error(error, model=selected_model)
        logger.warning("Ollama streaming failed: %s (%s: %s)", classified, type(error).__name__, error)
        raise classified from error
    if not produced and not requested_tools:
        # Nothing has been shown yet, so one complete (non-streamed) retry is safe and invisible to the user.
        logger.warning(
            "Ollama stream produced no visible answer (model=%s think=%s chunks=%d content_chars=%d thinking_chars=%d "
            "done_reason=%s); retrying once without streaming.",
            selected_model, use_think, chunk_count, raw_chars, thinking_chars, _field(final, "done_reason"),
        )
        yield generate(messages, model=selected_model, think=use_think)
        return
    _log_timings(settings, selected_model, use_think, started, final, first_token_ms, thinking_chars)


@dataclass(frozen=True)
class HealthReport:
    status: str  # "ok", "unavailable", "timeout", "model_missing", "invalid_endpoint" or "error"
    message: str
    host: str
    model: str
    available_models: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _normalise_model_name(name: str) -> str:
    """Ollama treats an untagged name as ':latest'."""
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def _installed_models(response: Any) -> tuple[str, ...]:
    models = getattr(response, "models", None)
    if models is None and isinstance(response, dict):
        models = response.get("models")
    if not isinstance(models, (list, tuple)):
        raise LLMResponseError("Ollama returned an unrecognised model list.")
    names = []
    for item in models:
        name = getattr(item, "model", None)
        if name is None and isinstance(item, dict):
            name = item.get("model") or item.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return tuple(names)


_HEALTH_STATUS = {
    LLMTimeoutError: "timeout",
    LLMUnavailableError: "unavailable",
    LLMConfigurationError: "invalid_endpoint",
    LLMModelMissingError: "model_missing",
}


def check_health(settings: Settings | None = None, *, client: Any = None) -> HealthReport:
    """Check that Ollama answers and the configured model is installed. Never pulls a model."""
    settings = settings or load_settings()
    host, model = describe_host(settings), settings.model
    try:
        client = client or create_client(settings, timeout=settings.ollama_health_timeout_seconds)
        installed = _installed_models(client.list())
    except Exception as error:  # External-library boundary: classified into a report instead of crashing startup.
        classified = classify_error(error, model=model)
        status = _HEALTH_STATUS.get(type(classified), "error")
        details = {
            "timeout": f"Ollama at {host} did not answer within {settings.ollama_health_timeout_seconds:g} seconds.",
            "unavailable": f"Ollama is not reachable at {host}. Start it with 'ollama serve' or open the Ollama app.",
            "invalid_endpoint": f"The Ollama endpoint '{host}' is not a valid URL. Check SEALOS_OLLAMA_HOST or OLLAMA_HOST.",
        }
        message = details.get(status, f"Ollama health check failed at {host}: {classified}")
        logger.warning("Ollama health check failed: status=%s host=%s cause=%s: %s", status, host, type(error).__name__, error)
        return HealthReport(status, message, host, model)
    if _normalise_model_name(model) not in {_normalise_model_name(name) for name in installed}:
        shown = ", ".join(installed[:10]) or "none"
        return HealthReport(
            "model_missing",
            f"Model '{model}' is not installed in Ollama at {host}. Install it with 'ollama pull {model}' "
            f"or set SEALOS_MODEL to an installed model (installed: {shown}).",
            host, model, installed,
        )
    return HealthReport("ok", f"Ollama is reachable at {host} and model '{model}' is installed.", host, model, installed)
