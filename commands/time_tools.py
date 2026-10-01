"""Deterministic local clock, stopwatch, and timer tools for SealOS."""

import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class ClockError(ValueError):
    """Raised when a configured timezone cannot be resolved."""


class SystemClock:
    """Read wall-clock time; a provider can be injected for deterministic tests."""

    def __init__(self, timezone_name: str | None = None, now_provider: Callable[[], datetime] | None = None):
        self.timezone_name = timezone_name
        self.now_provider = now_provider or (lambda: datetime.now().astimezone())

    def now(self) -> datetime:
        current = self.now_provider()
        if current.tzinfo is None:
            current = current.astimezone()
        if self.timezone_name:
            try:
                current = current.astimezone(ZoneInfo(self.timezone_name))
            except ZoneInfoNotFoundError as error:
                if self.timezone_name == "Asia/Kolkata":
                    current = current.astimezone(timezone(timedelta(hours=5, minutes=30), "IST"))
                else:
                    raise ClockError(f"Unknown timezone: {self.timezone_name}") from error
        return current

    def date_response(self) -> str:
        current = self.now()
        return f"Today is {current.strftime('%A, %B')} {current.day}, {current.year}."

    def time_response(self) -> str:
        current = self.now()
        zone = current.tzname() or "local time"
        hour = current.strftime("%I").lstrip("0") or "0"
        return f"It's {hour}:{current.strftime('%M %p')}, {current.strftime('%A, %B')} {current.day}, {current.year} {zone}."

    def snapshot(self) -> dict[str, str]:
        current = self.now()
        return {
            "date": current.date().isoformat(), "time": current.time().isoformat(timespec="seconds"),
            "timezone": str(current.tzinfo), "weekday": current.strftime("%A"), "timestamp": current.isoformat(),
        }


class Stopwatch:
    """Measure elapsed time with a monotonic clock, independent of wall-clock changes."""

    def __init__(self, monotonic: Callable[[], float] = time.monotonic):
        self._monotonic = monotonic
        self._started_at: float | None = None
        self._accumulated = 0.0

    @property
    def running(self) -> bool:
        return self._started_at is not None

    def start(self) -> bool:
        if self.running:
            return False
        self._started_at = self._monotonic()
        return True

    def elapsed_seconds(self) -> float:
        if self._started_at is None:
            return self._accumulated
        return self._accumulated + self._monotonic() - self._started_at

    def stop(self) -> float:
        elapsed = self.elapsed_seconds()
        self._accumulated = elapsed
        self._started_at = None
        return elapsed

    def reset(self) -> None:
        self._started_at = None
        self._accumulated = 0.0


@dataclass(frozen=True)
class TimerStatus:
    duration_seconds: float
    remaining_seconds: float
    expired: bool


class TimerManager:
    """Maintain one local countdown timer; it never claims external notification support."""

    def __init__(self, monotonic: Callable[[], float] = time.monotonic):
        self._monotonic = monotonic
        self._started_at: float | None = None
        self._duration_seconds = 0.0

    def set(self, duration_seconds: float) -> None:
        if duration_seconds <= 0:
            raise ValueError("Timer duration must be positive.")
        self._duration_seconds = duration_seconds
        self._started_at = self._monotonic()

    def cancel(self) -> bool:
        existed = self._started_at is not None
        self._started_at = None
        self._duration_seconds = 0.0
        return existed

    def status(self) -> TimerStatus | None:
        if self._started_at is None:
            return None
        remaining = max(0.0, self._duration_seconds - (self._monotonic() - self._started_at))
        return TimerStatus(self._duration_seconds, remaining, remaining == 0.0)


_DURATION_PART = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>hours?|hrs?|minutes?|mins?|seconds?|secs?)", re.IGNORECASE)
_UNIT_SECONDS = {"hour": 3600, "hr": 3600, "minute": 60, "min": 60, "second": 1, "sec": 1}


def parse_duration_seconds(message: str) -> float | None:
    """Parse natural timer durations such as '1 hour 30 minutes'."""
    total = 0.0
    for match in _DURATION_PART.finditer(message):
        unit = match.group("unit").lower().rstrip("s")
        total += float(match.group("value")) * _UNIT_SECONDS[unit]
    return total if total > 0 else None


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if seconds or not parts:
        parts.append(f"{seconds} second{'s' if seconds != 1 else ''}")
    return ", ".join(parts)
