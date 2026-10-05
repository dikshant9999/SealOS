"""Versioned, atomic persistence for the active SealOS profile."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from core.config import load_settings


logger = logging.getLogger(__name__)
HISTORY_SCHEMA_VERSION = 1
MEMORY_SCHEMA_VERSION = 2
RECOVERY_DIR_NAME = "recovery"
HISTORY_ARCHIVE_DIR_NAME = "history-archive"
_MISSING = object()
_recovery_notices: list[str] = []


class PersistenceError(OSError):
    """Stored state could not be read or preserved, so it must not be replaced."""


def profile_paths() -> tuple[Path, Path]:
    """Return isolated history and memory paths for the validated active profile."""
    user_dir = load_settings().user_dir
    return user_dir / "history.json", user_dir / "memory.json"


def initialize_profile() -> list[str]:
    """Create the profile directory and check stored state; never overwrite user state at startup.

    Returns user-facing notices for any damaged files that were preserved during the check.
    """
    history_path, _ = profile_paths()
    history_path.parent.mkdir(parents=True, exist_ok=True)
    load_history()
    load_memory()
    return drain_recovery_notices()


def drain_recovery_notices() -> list[str]:
    """Return and clear notices about preserved damaged state."""
    notices = list(_recovery_notices)
    _recovery_notices.clear()
    return notices


def _recovery_target(path: Path, label: str) -> Path:
    recovery_dir = path.parent / RECOVERY_DIR_NAME
    recovery_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for attempt in range(1000):
        target = recovery_dir / f"{path.name}.{label}-{stamp}{f'-{attempt}' if attempt else ''}"
        if not target.exists():
            return target
    raise PersistenceError(f"No free recovery file name for {path.name}.")


def _notify(message: str) -> None:
    logger.warning(message)
    _recovery_notices.append(message)


def _quarantine(path: Path, problem: str) -> None:
    """Move an unusable state file aside unchanged so it can be recovered and is never overwritten."""
    try:
        target = _recovery_target(path, "corrupt")
        path.rename(target)
    except OSError as error:
        raise PersistenceError(
            f"{path.name} is damaged ({problem}) and could not be moved to safety; it was left untouched."
        ) from error
    _notify(
        f"{path.name} could not be read ({problem}). The original file was preserved unchanged at "
        f"{target} and SealOS started this part of its state empty."
    )


def _copy_to_recovery(path: Path, label: str) -> Path | None:
    """Keep a byte-for-byte copy in recovery/; returns None if an identical copy already exists."""
    original = path.read_bytes()
    recovery_dir = path.parent / RECOVERY_DIR_NAME
    if recovery_dir.is_dir() and any(
        existing.name.startswith(f"{path.name}.") and existing.stat().st_size == len(original)
        and existing.read_bytes() == original for existing in recovery_dir.iterdir() if existing.is_file()
    ):
        return None
    target = _recovery_target(path, label)
    with target.open("xb") as file:
        file.write(original)
        file.flush()
        os.fsync(file.fileno())
    return target


def _preserve_copy(path: Path, problem: str) -> None:
    """Keep a byte-for-byte copy of a file whose invalid parts will be dropped on the next save."""
    try:
        target = _copy_to_recovery(path, "partial")
    except OSError as error:
        raise PersistenceError(
            f"{path.name} contains invalid entries ({problem}) and a safety copy could not be made."
        ) from error
    if target is not None:
        _notify(f"{path.name} contained invalid entries ({problem}); they were ignored. A full copy was preserved at {target}.")


def _load_json(path: Path) -> Any:
    """Return parsed JSON, _MISSING for an absent file, or quarantine an unparseable file.

    An unreadable file (for example, permission denied) raises PersistenceError instead of being
    treated as empty, because a later save would overwrite data that was never read.
    """
    if not path.exists():
        return _MISSING
    try:
        data = path.read_bytes()
    except OSError as error:
        raise PersistenceError(f"Could not read {path.name}; it was left untouched.") from error
    try:
        return json.loads(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        _quarantine(path, "not valid UTF-8 text")
    except json.JSONDecodeError as error:
        _quarantine(path, "empty file" if not data.strip() else f"invalid JSON: {error.msg} at line {error.lineno}")
    return _MISSING


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
            temporary_path = Path(file.name)
        temporary_path.replace(path)
    except OSError:
        logger.exception("Could not persist state to %s", path.name)
        raise


def _valid_history(entries: Any) -> list[dict[str, str]]:
    if not isinstance(entries, list):
        return []
    return [item for item in entries if isinstance(item, dict) and item.get("role") in {"user", "assistant", "system"} and isinstance(item.get("content"), str)]


def _envelope_version(path: Path, raw: dict, supported: int) -> int | None:
    """Validate an envelope's schema_version: refuse newer formats, quarantine nonsense (returns None)."""
    version = raw["schema_version"]
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        _quarantine(path, "unrecognised schema version")
        return None
    if version > supported:
        raise PersistenceError(f"{path.name} was written by a newer SealOS (format {version}); it was left untouched.")
    return version


def _read_history_entries(path: Path) -> list | None:
    """Raw entry list from a legacy or versioned history file; None if missing or quarantined."""
    raw = _load_json(path)
    if raw is _MISSING:
        return None
    # Legacy files were plain lists; schema envelopes are written going forward.
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "schema_version" in raw:
        if _envelope_version(path, raw, HISTORY_SCHEMA_VERSION) is None:
            return None
        if isinstance(raw.get("entries"), list):
            return raw["entries"]
    _quarantine(path, "unrecognised history structure")
    return None


def load_history() -> list[dict[str, str]]:
    history_path, _ = profile_paths()
    entries = _read_history_entries(history_path)
    if entries is None:
        return []
    valid = _valid_history(entries)
    if len(valid) != len(entries):
        _preserve_copy(history_path, f"{len(entries) - len(valid)} unrecognised history entries")
    return valid


def history_archive_dir() -> Path:
    history_path, _ = profile_paths()
    return history_path.parent / HISTORY_ARCHIVE_DIR_NAME


def _archive_history(entries: list[dict[str, str]], month: str) -> None:
    """Append entries to the monthly archive. Written before history is trimmed, so a crash can
    at worst duplicate archived entries, never lose them."""
    path = history_archive_dir() / f"{month}.json"
    existing = _read_history_entries(path) or []
    _save_json(path, {"schema_version": HISTORY_SCHEMA_VERSION, "entries": [*existing, *entries]})


def save_history(history: list[dict[str, str]], *, now: datetime | None = None) -> None:
    """Save the most recent messages; older ones are moved to history-archive/<YYYY-MM>.json, never dropped."""
    history_path, _ = profile_paths()
    entries = _valid_history(history)
    limit = load_settings().history_limit
    if len(entries) > limit:
        month = (now or datetime.now(timezone.utc)).strftime("%Y-%m")
        _archive_history(entries[:-limit], month)
        entries = entries[-limit:]
    _save_json(history_path, {"schema_version": HISTORY_SCHEMA_VERSION, "entries": entries})


def load_history_archive() -> list[dict[str, str]]:
    """All archived messages, oldest month first."""
    folder = history_archive_dir()
    archived: list[dict[str, str]] = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        archived.extend(_valid_history(_read_history_entries(path) or []))
    return archived


def _valid_memory(memory: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(memory, dict):
        return {}
    return {category: values for category, values in memory.items() if isinstance(category, str) and isinstance(values, dict)}


def _read_memory_document() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list]], int]:
    """Return (values, provenance, schema_version) from legacy, v1 or v2 memory files."""
    _, memory_path = profile_paths()
    raw = _load_json(memory_path)
    if raw is _MISSING:
        return {}, {}, MEMORY_SCHEMA_VERSION
    # Legacy files were plain category dictionaries; v1 added an envelope; v2 adds provenance.
    if isinstance(raw, dict) and "schema_version" in raw:
        version = _envelope_version(memory_path, raw, MEMORY_SCHEMA_VERSION)
        if version is None:
            return {}, {}, MEMORY_SCHEMA_VERSION
        values, provenance = raw.get("memory"), raw.get("provenance", {})
    else:
        version, values, provenance = 0, raw, {}
    if not isinstance(values, dict):
        _quarantine(memory_path, "unrecognised memory structure")
        return {}, {}, MEMORY_SCHEMA_VERSION
    valid = _valid_memory(values)
    if len(valid) != len(values):
        _preserve_copy(memory_path, f"{len(values) - len(valid)} unrecognised memory categories")
    if not isinstance(provenance, dict) or not all(isinstance(keys, dict) for keys in provenance.values()):
        _preserve_copy(memory_path, "unrecognised provenance records")
        provenance = {}
    return valid, provenance, version


def load_memory() -> dict[str, dict[str, Any]]:
    return _read_memory_document()[0]


UNKNOWN_SOURCE = {"source": "unknown", "note": "saved before SealOS recorded where memories came from"}


def load_memory_provenance() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Where each memory came from; memories saved before provenance tracking are marked unknown."""
    values, provenance, _ = _read_memory_document()
    return {
        category: {key: list(provenance.get(category, {}).get(key) or [dict(UNKNOWN_SOURCE)]) for key in keys}
        for category, keys in values.items()
    }


def _backup_before_upgrade(path: Path) -> None:
    """Copy an older-format memory file to recovery/ before it is first rewritten in the current format."""
    try:
        target = _copy_to_recovery(path, f"pre-v{MEMORY_SCHEMA_VERSION}")
    except OSError as error:
        raise PersistenceError(f"{path.name} could not be backed up before upgrading its format; it was left untouched.") from error
    if target is not None:
        _notify(f"{path.name} was upgraded to format {MEMORY_SCHEMA_VERSION}. The previous version was kept at {target}.")


def save_memory(memory: dict[str, dict[str, Any]], provenance: dict[str, dict[str, list]] | None = None) -> None:
    _, memory_path = profile_paths()
    if memory_path.exists() and _read_memory_document()[2] < MEMORY_SCHEMA_VERSION:
        _backup_before_upgrade(memory_path)
    if provenance is None:
        provenance = _read_memory_document()[1] if memory_path.exists() else {}
    values = _valid_memory(memory)
    records = {
        category: {key: list(provenance.get(category, {}).get(key) or [dict(UNKNOWN_SOURCE)]) for key in keys}
        for category, keys in values.items()
    }
    _save_json(memory_path, {"schema_version": MEMORY_SCHEMA_VERSION, "memory": values, "provenance": records})


MULTI_VALUE_KEYS = {"hobby", "favorite_game", "favorite_food", "favorite_movie", "favorite_anime", "interest", "skill"}


def remember(category: str, key: str, value: Any, *, source_message: str | None = None, saved_at: str | None = None) -> None:
    memory, provenance, _ = _read_memory_document()
    category_values = memory.setdefault(category, {})
    if key in MULTI_VALUE_KEYS:
        existing = category_values.get(key, [])
        existing = existing if isinstance(existing, list) else [existing]
        if value not in existing:
            existing.append(value)
        category_values[key] = existing
    else:
        category_values[key] = value
    record = {"value": value, "saved_at": saved_at or datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "user_request"}
    if source_message is not None:
        record["message"] = source_message
    key_records = provenance.setdefault(category, {}).setdefault(key, [])
    if key not in MULTI_VALUE_KEYS:
        key_records.clear()
    key_records.append(record)
    save_memory(memory, provenance)


def save_extracted_memories(extracted: dict[str, Any], *, source_message: str | None = None) -> list[tuple[str, str, Any]]:
    """Save validated extracted memories with provenance; returns what was saved."""
    saved = []
    for item in extracted.get("memories", []):
        if not isinstance(item, dict):
            continue
        category, key, value = item.get("category"), item.get("key"), item.get("value")
        if isinstance(category, str) and isinstance(key, str) and key and value is not None:
            remember(category, key, value, source_message=source_message)
            saved.append((category, key, value))
    return saved


def recall(category: str, key: str) -> Any | None:
    return load_memory().get(category, {}).get(key)


def forget_memories(entries: list[tuple[str, str, Any]]) -> list[tuple[str, str, Any]]:
    """Delete (category, key, value) memories; value None removes the whole key. Returns what was removed.

    For a key holding several values (hobbies, favourite games), naming one value removes only that value.
    """
    memory, provenance, _ = _read_memory_document()
    removed = []
    for category, key, value in entries:
        values = memory.get(category, {})
        if key not in values:
            continue
        current = values[key]
        records = provenance.get(category, {})
        if value is not None and isinstance(current, list) and value in current and len(current) > 1:
            current.remove(value)
            records[key] = [record for record in records.get(key, []) if record.get("value") != value]
            removed.append((category, key, value))
            continue
        removed.append((category, key, current))
        del values[key]
        records.pop(key, None)
        if not values:
            del memory[category]
            provenance.pop(category, None)
    if removed:
        save_memory(memory, provenance)
    return removed


def forget_all_memories() -> int:
    """Delete every memory, including memory safety copies in recovery/. Returns how many memories there were."""
    _, memory_path = profile_paths()
    count = sum(len(values) for values in load_memory().values())
    save_memory({}, {})
    recovery_dir = memory_path.parent / RECOVERY_DIR_NAME
    for copy in recovery_dir.glob(f"{memory_path.name}.*") if recovery_dir.is_dir() else []:
        try:
            copy.unlink()
        except OSError:
            logger.warning("Could not delete the memory safety copy %s.", copy, exc_info=True)
    return count
