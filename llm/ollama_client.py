"""Configurable Ollama boundary: timeouts, classified failures, startup health, and telemetry."""

import logging
import os
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any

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


def _call_model(settings: Settings, selected_model: str, messages: list[dict]) -> Any:
    request = dict(
        model=selected_model,
        messages=messages,
        options={"temperature": settings.temperature},
        keep_alive=settings.ollama_keep_alive,
        think=settings.think,
    )
    try:
        return chat(**request)
    except Exception as error:
        # Older Ollama versions or non-thinking models may reject the think option; retry once without it.
        if not _thinking_unsupported(error):
            raise
        logger.info("Model %s does not accept the think option; retrying without it.", selected_model)
        request.pop("think")
        return chat(**request)


def generate(messages: list[dict], *, model: str | None = None) -> str:
    """Generate one response and validate the shape returned by Ollama."""
    settings = load_settings()
    selected_model = model or settings.model
    started = perf_counter()
    try:
        response = _call_model(settings, selected_model, messages)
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
    if settings.log_timings:
        eval_count, eval_duration = _field(response, "eval_count"), _field(response, "eval_duration")
        load_duration, prompt_tokens = _field(response, "load_duration"), _field(response, "prompt_eval_count")
        message = _field(response, "message")
        thinking = _field(message, "thinking") if message is not None else None
        logger.info(
            "ollama_generation model=%s think=%s elapsed_ms=%.0f load_ms=%s prompt_tokens=%s output_tokens=%s "
            "tokens_per_second=%s thinking_chars=%s",
            selected_model, settings.think, (perf_counter() - started) * 1000,
            round(load_duration / 1_000_000) if isinstance(load_duration, int) else None,
            prompt_tokens, eval_count,
            round(eval_count / (eval_duration / 1e9), 1) if isinstance(eval_count, int) and eval_duration else None,
            len(thinking) if isinstance(thinking, str) else 0,
        )
    return content.strip()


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
