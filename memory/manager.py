"""Local JSON persistence using the validated active SealOS profile."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from core.config import load_settings


def profile_paths() -> tuple[Path, Path]:
    """Return history and memory paths for the configured compatible profile."""
    user_dir = load_settings().user_dir
    return user_dir / "history.json", user_dir / "memory.json"


def _load_json(path: Path, expected_type: type, default):
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
        return value if isinstance(value, expected_type) else default
    except (OSError, json.JSONDecodeError):
        return default


def _save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
        temporary_path = Path(file.name)
    temporary_path.replace(path)


def load_history() -> list[dict]:
    history_path, _ = profile_paths()
    return [item for item in _load_json(history_path, list, []) if isinstance(item, dict)]


def save_history(history: list[dict]) -> None:
    history_path, _ = profile_paths()
    _save_json(history_path, history)


def load_memory() -> dict:
    _, memory_path = profile_paths()
    memory = _load_json(memory_path, dict, {})
    return {category: values for category, values in memory.items() if isinstance(values, dict)}


def save_memory(memory: dict) -> None:
    _, memory_path = profile_paths()
    _save_json(memory_path, memory)


def remember(category: str, key: str, value) -> None:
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


def save_extracted_memories(extracted: dict) -> None:
    for item in extracted.get("memories", []):
        if not isinstance(item, dict):
            continue
        category, key, value = item.get("category"), item.get("key"), item.get("value")
        if isinstance(category, str) and isinstance(key, str) and key and value is not None:
            remember(category, key, value)


def recall(category: str, key: str):
    return load_memory().get(category, {}).get(key)
