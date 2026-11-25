"""Small, validated configuration boundary for SealOS."""

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


DEFAULT_MODEL = "qwen3:8b"
LEGACY_USER_ID = "daksh"
DEFAULT_USER_ID = "default"
# Local generation can be slow (first model load, CPU-only inference), so the default is generous.
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0
DEFAULT_OLLAMA_HEALTH_TIMEOUT_SECONDS = 5.0
# commands.time_tools falls back to a fixed IST offset for this zone when tzdata is unavailable.
FIXED_OFFSET_TIMEZONES = frozenset({"Asia/Kolkata"})
CONFIG_FILE_NAME = "sealos.toml"
# Settings-file keys and the environment variables they correspond to. Environment variables win.
CONFIG_FILE_KEYS = {
    "model": "SEALOS_MODEL",
    "ollama_host": "SEALOS_OLLAMA_HOST",
    "llm_timeout_seconds": "SEALOS_LLM_TIMEOUT_SECONDS",
    "ollama_health_timeout_seconds": "SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS",
    "ollama_keep_alive": "SEALOS_OLLAMA_KEEP_ALIVE",
    "temperature": "SEALOS_TEMPERATURE",
    "chat_temperature": "SEALOS_CHAT_TEMPERATURE",
    "web_search": "SEALOS_WEB_SEARCH",
    "timezone": "SEALOS_TIMEZONE",
    "user_id": "SEALOS_USER_ID",
    "data_dir": "SEALOS_DATA_DIR",
    "history_limit": "SEALOS_HISTORY_LIMIT",
    "log_timings": "SEALOS_LOG_TIMINGS",
    "think": "SEALOS_THINK",
    "tools": "SEALOS_TOOLS",
    "planning": "SEALOS_PLANNING",
    "language": "SEALOS_LANGUAGE",
    "language_model": "SEALOS_LANGUAGE_MODEL",
    "tool_permissions": "SEALOS_TOOL_PERMISSIONS",
    "workspace_dir": "SEALOS_WORKSPACE_DIR",
    "notice": "SEALOS_NOTICE",
    "seal_gender": "SEALOS_SEAL_GENDER",
    "voice_engine": "SEALOS_VOICE_ENGINE",
    "voice_english": "SEALOS_VOICE_ENGLISH",
    "voice_hindi": "SEALOS_VOICE_HINDI",
    "voice_speed": "SEALOS_VOICE_SPEED",
    "voice_dir": "SEALOS_VOICE_DIR",
    "speech_model": "SEALOS_SPEECH_MODEL",
    "speech_device": "SEALOS_SPEECH_DEVICE",
    "speech_language": "SEALOS_SPEECH_LANGUAGE",
    "voice_languages": "SEALOS_VOICE_LANGUAGES",
    "microphone": "SEALOS_MICROPHONE",
    "speech_fallback_model": "SEALOS_SPEECH_FALLBACK_MODEL",
    "wake_phrases": "SEALOS_WAKE_PHRASES",
    "wake_model": "SEALOS_WAKE_MODEL",
    "vision": "SEALOS_VISION",
    "camera_index": "SEALOS_CAMERA_INDEX",
    "vision_model": "SEALOS_VISION_MODEL",
    "quiet_hours": "SEALOS_QUIET_HOURS",
    "morning_checkin": "SEALOS_MORNING_CHECKIN",
    "reminder_confirm": "SEALOS_REMINDER_CONFIRM",
    "watch_max_minutes": "SEALOS_WATCH_MAX_MINUTES",
}
DEFAULT_QUIET_HOURS = (23 * 60, 7 * 60)  # minutes after midnight: 23:00 to 07:00
DEFAULT_WAKE_PHRASES = ("hey seal", "wake up seal", "seal wake up", "i'm home seal", "daddy's home seal")
DEFAULT_VISION_MODEL = "qwen2.5vl:7b"
VOICE_ENGINES = ("auto", "kokoro", "piper", "windows", "off")
SEAL_GENDERS = ("male", "female")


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
    temperature: float  # for tool calls, memory extraction and other exact work
    log_timings: bool
    history_limit: int
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    chat_temperature: float = 0.7  # for streamed conversational replies, so the same question isn't answered word for word
    ollama_health_timeout_seconds: float = DEFAULT_OLLAMA_HEALTH_TIMEOUT_SECONDS
    ollama_host: str | None = None
    web_search_enabled: bool = True
    think_mode: str = "auto"
    tools_mode: str = "auto"
    planning_mode: str = "auto"
    reply_language: str | None = None  # None: reply in the user's language
    language_model: str | None = None  # None: the main model also answers Hindi and Hinglish
    tool_permissions: dict[str, str] = field(default_factory=dict)  # per-tool "allow" / "ask" / "block" overrides
    workspace_dir: Path | None = None  # the only folder the file tools can see; None turns them off
    notice_enabled: bool = True  # notice facts worth remembering and ask about them later
    seal_gender: str = "male"  # how Seal speaks of itself in Hindi and Hinglish, and which default voices it uses
    # Voice mode (python app.py --voice). See voice/ and sealos.example.toml.
    voice_engine: str = "auto"  # which text-to-speech engine speaks the replies
    voice_english: str | None = None  # voice name for English replies; None: the engine's default
    voice_hindi: str | None = None  # voice name for Hindi replies; None: the engine's default
    voice_speed: float = 1.0
    voice_dir: Path | None = None  # where voice model files are kept; None: <data_dir>/voices
    speech_model: str = "small"  # Whisper model that turns speech into text
    speech_device: str = "cpu"  # "cpu" keeps the graphics card free for the language models
    speech_language: str | None = None  # None: detect; "en" or "hi" fixes it
    voice_languages: tuple[str, ...] = ("en", "hi")  # detection chooses only between these (never Urdu or anything else)
    microphone: str | None = None  # input device number or part of its name (python -m voice.listen --list); None: the Windows default
    speech_fallback_model: str | None = "small"  # used when speech_model cannot be loaded (graphics memory full)
    wake_phrases: tuple[str, ...] = DEFAULT_WAKE_PHRASES  # what wakes Seal up in hands-free mode
    wake_model: str = "tiny"  # small, fast Whisper model that listens for the wake phrases
    # Vision (Phase 6). See vision/ and sealos.example.toml.
    vision_enabled: bool = True  # the camera may be used when asked; "camera off" also turns it off until "camera on"
    camera_index: int = 0  # which camera OpenCV opens (python -m vision.camera --list)
    vision_model: str = DEFAULT_VISION_MODEL  # Ollama model that looks at the camera picture
    vision_dir: Path | None = None  # face model files; None: <data_dir>/vision
    # Reminders and proactive help (Phase 7 and 8). See sealos.example.toml.
    quiet_hours: tuple[int, int] | None = DEFAULT_QUIET_HOURS  # (start, end) in minutes after midnight; no proactive speech then
    morning_checkin: int | None = None  # minutes after midnight; None: no morning check-in
    reminder_confirm: bool = True  # say the exact date and time and ask yes/no before saving a reminder
    watch_max_minutes: int = 10  # the longest the camera stays open to watch for people ("watch the door")


def _validate_user_id(user_id: str, users_dir: Path) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", user_id):
        raise ConfigurationError("SEALOS_USER_ID must be one safe profile identifier.")
    candidate = (users_dir / user_id).resolve()
    try:
        candidate.relative_to(users_dir.resolve())
    except ValueError as error:
        raise ConfigurationError("SEALOS_USER_ID resolves outside the users directory.") from error
    return user_id


def _validate_timezone(name: str) -> str:
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        if name in FIXED_OFFSET_TIMEZONES:
            return name
        raise ConfigurationError(
            f"SEALOS_TIMEZONE '{name}' is not a known IANA timezone (for example 'Asia/Kolkata'). "
            "On Windows, the 'tzdata' package may be needed for timezone names."
        ) from error
    return name


def _seconds(environment: Mapping[str, str], name: str, default: float, maximum: float) -> float:
    try:
        value = float(environment.get(name, str(default)))
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number of seconds.") from error
    if not 0 < value <= maximum:
        raise ConfigurationError(f"{name} must be greater than 0 and at most {maximum:g} seconds.")
    return value


def _validate_ollama_host(value: str) -> str:
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError as error:
        raise ConfigurationError("SEALOS_OLLAMA_HOST must be a URL like http://127.0.0.1:11434.") from error
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.query or parts.fragment or port == 0:
        raise ConfigurationError("SEALOS_OLLAMA_HOST must be a URL like http://127.0.0.1:11434.")
    return value.rstrip("/")


def _switch(environment: Mapping[str, str], name: str, default: bool) -> bool:
    value = environment.get(name, "").strip().lower()
    if not value:
        return default
    if value in {"on", "true", "1", "yes"}:
        return True
    if value in {"off", "false", "0", "no"}:
        return False
    raise ConfigurationError(f"{name} must be 'on' or 'off'.")


def read_config_file(path: Path) -> dict[str, str]:
    """Read a sealos.toml file and return its values as SEALOS_* environment-style strings."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigurationError(f"Could not read the settings file {path}: {error.strerror or error}.") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigurationError(f"The settings file {path.name} is not valid TOML: {error}.") from error
    unknown = sorted(set(data) - set(CONFIG_FILE_KEYS))
    if unknown:
        raise ConfigurationError(f"Unknown setting(s) in {path.name}: {', '.join(unknown)}. Allowed: {', '.join(CONFIG_FILE_KEYS)}.")
    values = {}
    for key, value in data.items():
        if key == "tool_permissions" and isinstance(value, dict):
            if not all(isinstance(policy, str) for policy in value.values()):
                raise ConfigurationError(f"Each entry under [tool_permissions] in {path.name} must be \"allow\", \"ask\" or \"block\".")
            values[CONFIG_FILE_KEYS[key]] = ", ".join(f"{name}={policy}" for name, policy in value.items())
            continue
        if key == "voice_languages" and isinstance(value, list):
            values[CONFIG_FILE_KEYS[key]] = ", ".join(str(item) for item in value)
            continue
        if key == "wake_phrases" and isinstance(value, list):
            if not all(isinstance(phrase, str) for phrase in value):
                raise ConfigurationError(f"wake_phrases in {path.name} must be a list of phrases in quotes.")
            values[CONFIG_FILE_KEYS[key]] = ", ".join(value)
            continue
        if isinstance(value, bool):
            text = ("on" if value else "off") if key in {"web_search", "think", "tools", "planning", "notice", "vision"} else ("true" if value else "false")
        elif isinstance(value, (int, float, str)):
            text = str(value)
        else:
            raise ConfigurationError(f"Setting '{key}' in {path.name} must be text, a number or true/false.")
        if key in ("data_dir", "workspace_dir", "voice_dir") and text.strip():
            text = str((path.parent / text).resolve())
        values[CONFIG_FILE_KEYS[key]] = text
    return values


def _auto_on_off(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name, "").strip().lower()
    if value in {"", "auto"}:
        return "auto"
    if value in {"on", "true", "1", "yes"}:
        return "on"
    if value in {"off", "false", "0", "no"}:
        return "off"
    raise ConfigurationError(f"{name} must be 'auto', 'on' or 'off'.")


def _tool_permissions(environment: Mapping[str, str]) -> dict[str, str]:
    permissions = {}
    for entry in environment.get("SEALOS_TOOL_PERMISSIONS", "").split(","):
        if not entry.strip():
            continue
        name, separator, policy = (part.strip().lower() for part in entry.partition("="))
        if not separator or not re.fullmatch(r"[a-z_]{1,40}", name) or policy not in {"allow", "ask", "block"}:
            raise ConfigurationError("SEALOS_TOOL_PERMISSIONS must look like 'web_search=block, stopwatch=ask' "
                                     "(each tool set to allow, ask or block).")
        permissions[name] = policy
    return permissions


def _reply_language(environment: Mapping[str, str]) -> str | None:
    value = " ".join(environment.get("SEALOS_LANGUAGE", "").split())
    if value.lower() in {"", "auto"}:
        return None
    # The name is placed in the model's instructions, so only a plain language name is accepted.
    if len(value) > 30 or not all(char == " " or unicodedata.category(char)[0] in "LM" for char in value):
        raise ConfigurationError("SEALOS_LANGUAGE must be 'auto' or a language name such as 'Hindi' or 'English'.")
    return value


def _choice(environment: Mapping[str, str], name: str, choices: tuple[str, ...], default: str) -> str:
    value = environment.get(name, "").strip().lower() or default
    if value not in choices:
        raise ConfigurationError(f"{name} must be one of: {', '.join(choices)}.")
    return value


def _name(environment: Mapping[str, str], name: str) -> str | None:
    """A model or voice name: letters, digits and - _ . : only, since it becomes part of a file name."""
    value = environment.get(name, "").strip()
    if not value:
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}", value):
        raise ConfigurationError(f"{name} must be a plain name such as 'bm_george' or 'en_GB-alan-medium'.")
    return value


def _voice_speed(environment: Mapping[str, str]) -> float:
    try:
        speed = float(environment.get("SEALOS_VOICE_SPEED", "1.0"))
    except ValueError as error:
        raise ConfigurationError("SEALOS_VOICE_SPEED must be a number.") from error
    if not 0.5 <= speed <= 2:
        raise ConfigurationError("SEALOS_VOICE_SPEED must be between 0.5 and 2.")
    return speed


def _speech_language(environment: Mapping[str, str]) -> str | None:
    value = environment.get("SEALOS_SPEECH_LANGUAGE", "").strip().lower()
    if value in {"", "auto"}:
        return None
    if not re.fullmatch(r"[a-z]{2,3}", value):
        raise ConfigurationError("SEALOS_SPEECH_LANGUAGE must be 'auto' or a language code such as 'en' or 'hi'.")
    return value


def _voice_languages(environment: Mapping[str, str]) -> tuple[str, ...]:
    from voice.langid import parse_languages
    try:
        return parse_languages(environment.get("SEALOS_VOICE_LANGUAGES", ""))
    except ValueError as error:
        raise ConfigurationError(f"SEALOS_VOICE_LANGUAGES must be language codes such as 'en,hi'. {error}") from error


def _wake_phrases(environment: Mapping[str, str]) -> tuple[str, ...]:
    raw = environment.get("SEALOS_WAKE_PHRASES", "")
    if not raw.strip():
        return DEFAULT_WAKE_PHRASES
    phrases = tuple(dict.fromkeys(" ".join(phrase.lower().split()) for phrase in raw.split(",") if phrase.strip()))
    if not phrases or any(len(phrase) > 60 or len(phrase.split()) < 2 for phrase in phrases):
        raise ConfigurationError("SEALOS_WAKE_PHRASES must be a comma-separated list of phrases of at least two words, "
                                 "such as 'hey seal, wake up seal'.")
    return phrases


def _camera_index(environment: Mapping[str, str]) -> int:
    raw = environment.get("SEALOS_CAMERA_INDEX", "0").strip() or "0"
    if not re.fullmatch(r"\d{1,2}", raw):
        raise ConfigurationError("SEALOS_CAMERA_INDEX must be a camera number such as 0 or 1 "
                                 "(see: python -m vision.camera --list).")
    return int(raw)


def _watch_max_minutes(environment: Mapping[str, str]) -> int:
    raw = environment.get("SEALOS_WATCH_MAX_MINUTES", "").strip() or "10"
    if not re.fullmatch(r"\d{1,3}", raw) or not 1 <= int(raw) <= 240:
        raise ConfigurationError("SEALOS_WATCH_MAX_MINUTES must be a number of minutes from 1 to 240.")
    return int(raw)


def _quiet_hours(environment: Mapping[str, str]) -> tuple[int, int] | None:
    from core.when import parse_clock_setting
    raw = environment.get("SEALOS_QUIET_HOURS", "").strip()
    if not raw:
        return DEFAULT_QUIET_HOURS
    if raw.lower() in {"off", "none", "false", "no", "never"}:
        return None
    parts = [part for part in re.split(r"\s*(?:-|to|–)\s*", raw.lower()) if part]
    times = [parse_clock_setting(part) for part in parts]
    if len(times) != 2 or None in times or times[0] == times[1]:
        raise ConfigurationError("SEALOS_QUIET_HOURS must look like 23:00-07:00 (or off).")
    return times[0], times[1]


def _morning_checkin(environment: Mapping[str, str]) -> int | None:
    from core.when import parse_clock_setting
    raw = environment.get("SEALOS_MORNING_CHECKIN", "").strip()
    if not raw or raw.lower() in {"off", "none", "false", "no", "never"}:
        return None
    minutes = parse_clock_setting(raw)
    if minutes is None:
        raise ConfigurationError("SEALOS_MORNING_CHECKIN must be a time such as 8:00 (or off).")
    return minutes


def _think_mode(environment: Mapping[str, str]) -> str:
    return _auto_on_off(environment, "SEALOS_THINK")


def load_settings(*, base_dir: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Load settings from environment variables and, for the real process environment, sealos.toml.

    Precedence: environment variables, then the settings file (SEALOS_CONFIG_FILE or <project>/sealos.toml),
    then defaults. An explicit ``environ`` mapping is used as-is. Without a user ID, the legacy Daksh
    profile is kept when it exists.
    """
    project_dir = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    if environ is None:
        config_path = Path(os.environ.get("SEALOS_CONFIG_FILE") or project_dir / CONFIG_FILE_NAME)
        file_values = read_config_file(config_path) if config_path.is_file() else {}
        environment: Mapping[str, str] = {**file_values, **os.environ}
    else:
        environment = environ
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
    try:
        chat_temperature = float(environment.get("SEALOS_CHAT_TEMPERATURE", "0.7"))
    except ValueError as error:
        raise ConfigurationError("SEALOS_CHAT_TEMPERATURE must be a number.") from error
    if not 0 <= chat_temperature <= 2:
        raise ConfigurationError("SEALOS_CHAT_TEMPERATURE must be between 0 and 2.")
    timezone = environment.get("SEALOS_TIMEZONE", "").strip() or None
    if timezone is not None:
        _validate_timezone(timezone)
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
        chat_temperature=chat_temperature,
        log_timings=environment.get("SEALOS_LOG_TIMINGS", "").lower() in {"1", "true", "yes"},
        history_limit=history_limit,
        llm_timeout_seconds=_seconds(environment, "SEALOS_LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS, 3600),
        ollama_health_timeout_seconds=_seconds(
            environment, "SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS", DEFAULT_OLLAMA_HEALTH_TIMEOUT_SECONDS, 60
        ),
        ollama_host=_validate_ollama_host(host) if (host := environment.get("SEALOS_OLLAMA_HOST", "").strip()) else None,
        web_search_enabled=_switch(environment, "SEALOS_WEB_SEARCH", True),
        # Thinking models (e.g. qwen3) reason silently before answering, which is several times slower.
        # "auto" thinks only for questions that look multi-step; "on"/"off" force it.
        think_mode=_think_mode(environment),
        # Let the model call local tools (calculator, clock, timer, stopwatch) itself.
        # "auto" offers them only when a message looks like it needs one; "on"/"off" force it.
        tools_mode=_auto_on_off(environment, "SEALOS_TOOLS"),
        # Plan, answer and self-check hard questions before replying. Smarter but several times slower.
        # "auto" does it only for questions that look multi-step; "on"/"off" force it.
        planning_mode=_auto_on_off(environment, "SEALOS_PLANNING"),
        # Reply language: "auto" follows the user's language; a name such as "Hindi" fixes it.
        reply_language=_reply_language(environment),
        # Optional second model for messages in Hindi or Hinglish; empty means the main model answers them too.
        language_model=environment.get("SEALOS_LANGUAGE_MODEL", "").strip() or None,
        # Per-tool permissions, e.g. "web_search=block, stopwatch=ask". Tool names are checked when Seal starts.
        tool_permissions=_tool_permissions(environment),
        # The folder Seal's file tools may read (nothing outside it). Defaults to a "workspace" folder in the user's profile.
        workspace_dir=Path(workspace).expanduser().resolve() if (workspace := environment.get("SEALOS_WORKSPACE_DIR", "").strip())
        else (users_dir / user_id / "workspace").resolve(),
        # Notice facts worth remembering in ordinary messages; they wait for the user's yes before being saved.
        notice_enabled=_switch(environment, "SEALOS_NOTICE", True),
        seal_gender=_choice(environment, "SEALOS_SEAL_GENDER", SEAL_GENDERS, "male"),
        voice_engine=_choice(environment, "SEALOS_VOICE_ENGINE", VOICE_ENGINES, "auto"),
        voice_english=_name(environment, "SEALOS_VOICE_ENGLISH"),
        voice_hindi=_name(environment, "SEALOS_VOICE_HINDI"),
        voice_speed=_voice_speed(environment),
        voice_dir=Path(folder).expanduser().resolve() if (folder := environment.get("SEALOS_VOICE_DIR", "").strip())
        else data_dir / "voices",
        speech_model=_name(environment, "SEALOS_SPEECH_MODEL") or "small",
        speech_device=_choice(environment, "SEALOS_SPEECH_DEVICE", ("cpu", "cuda", "auto"), "cpu"),
        speech_language=_speech_language(environment),
        voice_languages=_voice_languages(environment),
        microphone=(environment.get("SEALOS_MICROPHONE", "").strip()[:80] or None),
        speech_fallback_model=_name(environment, "SEALOS_SPEECH_FALLBACK_MODEL") or "small",
        wake_phrases=_wake_phrases(environment),
        wake_model=_name(environment, "SEALOS_WAKE_MODEL") or "tiny",
        vision_enabled=_switch(environment, "SEALOS_VISION", True),
        camera_index=_camera_index(environment),
        vision_model=_name(environment, "SEALOS_VISION_MODEL") or DEFAULT_VISION_MODEL,
        vision_dir=data_dir / "vision",
        quiet_hours=_quiet_hours(environment),
        morning_checkin=_morning_checkin(environment),
        reminder_confirm=_switch(environment, "SEALOS_REMINDER_CONFIRM", True),
        watch_max_minutes=_watch_max_minutes(environment),
    )
