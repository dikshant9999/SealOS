"""Small, validated configuration boundary for SealOS."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


DEFAULT_MODEL = "qwen3:8b"
LEGACY_USER_ID = "daksh"
DEFAULT_USER_ID = "default"


class ConfigurationError(ValueError):
    """Raised when environment configuration would escape its intended scope."""


@dataclass(frozen=True)
class Settings:
    model: str
    data_dir: Path
    user_id: str
    user_dir: Path
    timezone: str | None
    ollama_keep_alive: str
    temperature: float
    log_timings: bool
    history_limit: int


def _validate_user_id(user_id: str, users_dir: Path) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", user_id):
        raise ConfigurationError("SEALOS_USER_ID must be one safe profile identifier.")
    candidate = (users_dir / user_id).resolve()
    try:
        candidate.relative_to(users_dir.resolve())
    except ValueError as error:
        raise ConfigurationError("SEALOS_USER_ID resolves outside the users directory.") from error
    return user_id


def load_settings(*, base_dir: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Load settings, retaining the legacy Daksh profile when no ID is configured."""
    environment = os.environ if environ is None else environ
    project_dir = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    data_dir = Path(environment.get("SEALOS_DATA_DIR", project_dir / "data")).resolve()
    users_dir = (data_dir / "users").resolve()
    configured_id = environment.get("SEALOS_USER_ID")
    user_id = _validate_user_id(configured_id, users_dir) if configured_id is not None else (
        LEGACY_USER_ID if (users_dir / LEGACY_USER_ID).is_dir() else DEFAULT_USER_ID
    )
    try:
        temperature = float(environment.get("SEALOS_TEMPERATURE", "0.2"))
    except ValueError as error:
        raise ConfigurationError("SEALOS_TEMPERATURE must be a number.") from error
    if not 0 <= temperature <= 2:
        raise ConfigurationError("SEALOS_TEMPERATURE must be between 0 and 2.")
    timezone = environment.get("SEALOS_TIMEZONE", "").strip() or None
    try:
        history_limit = int(environment.get("SEALOS_HISTORY_LIMIT", "200"))
    except ValueError as error:
        raise ConfigurationError("SEALOS_HISTORY_LIMIT must be a positive integer.") from error
    if history_limit < 2:
        raise ConfigurationError("SEALOS_HISTORY_LIMIT must be at least 2.")
    return Settings(
        model=environment.get("SEALOS_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        data_dir=data_dir,
        user_id=user_id,
        user_dir=(users_dir / user_id).resolve(),
        timezone=timezone,
        ollama_keep_alive=environment.get("SEALOS_OLLAMA_KEEP_ALIVE", "5m").strip() or "5m",
        temperature=temperature,
        log_timings=environment.get("SEALOS_LOG_TIMINGS", "").lower() in {"1", "true", "yes"},
        history_limit=history_limit,
    )
