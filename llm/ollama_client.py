"""Thin, configurable boundary around the local Ollama client."""

from ollama import chat

from core.config import load_settings


class LLMError(RuntimeError):
    """Raised when the configured local model cannot produce a response."""


def configured_model() -> str:
    return load_settings().model


def generate(messages: list[dict], *, model: str | None = None) -> str:
    """Generate one response and validate the shape returned by Ollama."""
    try:
        response = chat(model=model or configured_model(), messages=messages)
        content = response["message"]["content"]
    except (KeyError, TypeError) as error:
        raise LLMError("Ollama returned an invalid response.") from error
    except Exception as error:
        raise LLMError("Could not reach the local Ollama model.") from error

    if not isinstance(content, str) or not content.strip():
        raise LLMError("Ollama returned an empty response.")
    return content.strip()
