"""Versioned, atomic persistence for the active SealOS profile."""

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from core.config import load_settings


logger = logging.getLogger(__name__)
HISTORY_SCHEMA_VERSION = 1
MEMORY_SCHEMA_VERSION = 1


def profile_paths() -> tuple[Path, Path]:
    """Return isolated history and memory paths for the validated active profile."""
    user_dir = load_settings().user_dir
    return user_dir / "history.json", user_dir / "memory.json"


def initialize_profile() -> None:
    """Create the profile directory only; never overwrite user state at startup."""
    history_path, _ = profile_paths()
    history_path.parent.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not load persistent state from %s: %s", path.name, error)
        return default


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            json.dump(value, file, indent=2, ensure_ascii=False)
            temporary_path = Path(file.name)
        temporary_path.replace(path)
    except OSError:
        logger.exception("Could not persist state to %s", path.name)
        raise


def _valid_history(entries: Any) -> list[dict[str, str]]:
    if not isinstance(entries, list):
        return []
    return [item for item in entries if isinstance(item, dict) and item.get("role") in {"user", "assistant", "system"} and isinstance(item.get("content"), str)]


def load_history() -> list[dict[str, str]]:
    history_path, _ = profile_paths()
    raw = _load_json(history_path, [])
    # Legacy files were plain lists; schema envelopes are written going forward.
    entries = raw.get("entries", []) if isinstance(raw, dict) else raw
    return _valid_history(entries)


def save_history(history: list[dict[str, str]]) -> None:
    history_path, _ = profile_paths()
    entries = _valid_history(history)[-load_settings().history_limit:]
    _save_json(history_path, {"schema_version": HISTORY_SCHEMA_VERSION, "entries": entries})


def _valid_memory(memory: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(memory, dict):
        return {}
    return {category: values for category, values in memory.items() if isinstance(category, str) and isinstance(values, dict)}


def load_memory() -> dict[str, dict[str, Any]]:
    _, memory_path = profile_paths()
    raw = _load_json(memory_path, {})
    # Legacy files were plain category dictionaries.
    values = raw.get("memory", {}) if isinstance(raw, dict) and "schema_version" in raw else raw
    return _valid_memory(values)


def save_memory(memory: dict[str, dict[str, Any]]) -> None:
    _, memory_path = profile_paths()
    _save_json(memory_path, {"schema_version": MEMORY_SCHEMA_VERSION, "memory": _valid_memory(memory)})


def remember(category: str, key: str, value: Any) -> None:
    memory = load_memory()
    category_values = memory.setdefault(category, {})
    multi_value_keys = {"hobby", "favorite_game", "favorite_food", "favorite_movie", "favorite_anime", "interest", "skill"}
    if key in multi_value_keys:
        existing = category_values.get(key, [])
        existing = existing if isinstance(existing, list) else [existing]
        if value not in existing:
            existing.append(value)
        category_values[key] = existing
    else:
        category_values[key] = value
    save_memory(memory)


def save_extracted_memories(extracted: dict[str, Any]) -> None:
    for item in extracted.get("memories", []):
        if not isinstance(item, dict):
            continue
        category, key, value = item.get("category"), item.get("key"), item.get("value")
        if isinstance(category, str) and isinstance(key, str) and key and value is not None:
            remember(category, key, value)


def recall(category: str, key: str) -> Any | None:
    return load_memory().get(category, {}).get(key)
