"""Configurable Ollama boundary with lightweight generation telemetry."""

import logging
from time import perf_counter

from ollama import chat

from core.config import load_settings


logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the configured local model cannot produce a response."""


def configured_model() -> str:
    return load_settings().model


def generate(messages: list[dict], *, model: str | None = None) -> str:
    """Generate one response and validate the shape returned by Ollama."""
    settings = load_settings()
    selected_model = model or settings.model
    started = perf_counter()
    try:
        response = chat(
            model=selected_model,
            messages=messages,
            options={"temperature": settings.temperature},
            keep_alive=settings.ollama_keep_alive,
        )
        content = response["message"]["content"]
    except (KeyError, TypeError) as error:
        raise LLMError("Ollama returned an invalid response.") from error
    except Exception as error:
        raise LLMError("Could not reach the local Ollama model.") from error

    if not isinstance(content, str) or not content.strip():
        raise LLMError("Ollama returned an empty response.")
    elapsed_ms = (perf_counter() - started) * 1000
    eval_count = response.get("eval_count") if isinstance(response, dict) else None
    eval_duration = response.get("eval_duration") if isinstance(response, dict) else None
    tokens_per_second = (eval_count / (eval_duration / 1_000_000_000)) if isinstance(eval_count, int) and eval_duration else None
    if settings.log_timings:
        logger.info(
            "ollama_generation model=%s elapsed_ms=%.1f load_ms=%s eval_tokens=%s tokens_per_second=%s",
            selected_model, elapsed_ms,
            round(response.get("load_duration", 0) / 1_000_000, 1) if isinstance(response, dict) else None,
            eval_count, round(tokens_per_second, 2) if tokens_per_second else None,
        )
    return content.strip()
