"""Seal speaking first, and fitting its replies to the moment. Cheap by design: everything here is a few comparisons and one
battery read per message; no model is called and nothing runs in the background.

* ``situation_text``: the "right now" block added to the prompt (time of day, battery, camera, next reminder, time since you spoke).
* ``Proactive.lines``: things Seal says before answering: the morning check-in, a low-battery warning, an offer to remind you of a
  date it knows. None of these is said during quiet hours; reminders you set yourself are not affected (they ring regardless).
"""

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from core import spoken
from core.phrases import say
from core.when import clock_text, describe, describe_day, parse_when

logger = logging.getLogger(__name__)

LOW_BATTERY_PERCENT = 15
BATTERY_RESET_PERCENT = 25  # the warning can come again once the battery has been charged past this
LONG_GAP_HOURS = 6  # after this long without a word, a reply may start with a welcome back
OFFER_DAYS_AHEAD = 400
REMIND_AT = time(9, 0)
_EVENT_KEY = re.compile(r"exam|test|quiz|interview|birthday|bday|anniversary|trip|flight|train|deadline|due|appointment|meeting|wedding|"
                        r"holiday|vacation|travel|visit|concert|match|event|submission|result|presentation|surgery|checkup|date", re.IGNORECASE)


# ---------------------------------------------------------------- the laptop
def read_battery() -> tuple[int, bool] | None:
    """(percent, charging) or None when there is no battery (a desktop) or it cannot be read."""
    try:
        import psutil
        battery = psutil.sensors_battery()
        if battery is not None:
            return int(battery.percent), bool(battery.power_plugged)
    except Exception:
        pass
    try:
        import ctypes
        import sys

        if sys.platform != "win32":
            return None

        class Status(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                        ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]

        status = Status()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status.percent <= 100 and not status.flag & 128:
            return int(status.percent), status.ac == 1
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- quiet hours
def in_quiet_hours(now: datetime, quiet: tuple[int, int] | None) -> bool:
    """Whether now is inside the quiet hours (start and end in minutes after midnight; the range may cross midnight)."""
    if quiet is None:
        return False
    start, end = quiet
    minutes = now.hour * 60 + now.minute
    return start <= minutes < end if start < end else (minutes >= start or minutes < end)


# ---------------------------------------------------------------- dates Seal knows about
_RECURRING_KEY = re.compile(r"birthday|bday|anniversary", re.IGNORECASE)  # the only dates that come round every year


@dataclass(frozen=True)
class Event:
    key: str  # what to remember it by: "exam_date:2026-12-12"
    what: str  # "exam", "birthday"
    day: date


def _label(key: str) -> str:
    label = re.sub(r"(?:^|_)(?:date|day|time|on)$", "", key.lower().strip()).replace("_", " ").strip()
    return label or key.replace("_", " ")


def _said_at(text, now: datetime) -> datetime:
    """When a fact was said (ISO text from the memory or noticed records), in the clock's zone; now when unknown."""
    try:
        moment = datetime.fromisoformat(str(text))
        return moment.astimezone(now.tzinfo) if moment.tzinfo else moment.replace(tzinfo=now.tzinfo)
    except (TypeError, ValueError):
        return now


def upcoming_events(memory: dict, noticed: list[dict], now: datetime, provenance: dict | None = None) -> list[Event]:
    """Saved memories and noticed facts that hold a future date (an exam, a birthday, a trip), nearest first.

    A date without a year means the next one after it was *said*: "12 october" noted on 5 October is this year's, and has
    passed by November, so it is not offered again for next year. Only birthdays and anniversaries come round every year."""
    pairs = []
    for category, values in memory.items():
        if isinstance(values, dict):
            for key, value in values.items():
                records = ((provenance or {}).get(category) or {}).get(key) or []
                saved = next((record.get("saved_at") for record in reversed(records) if isinstance(record, dict) and record.get("saved_at")), None)
                pairs.append((str(key), value, saved))
    pairs += [(str(item.get("key", "")), item.get("value"), item.get("noticed_at")) for item in noticed if item.get("category") != "lesson"]
    events, seen = [], set()
    for key, value, said in pairs:
        values = value if isinstance(value, list) else [value]
        for single in values:
            if not isinstance(single, (str, int)) or not _EVENT_KEY.search(key):
                continue
            reference = now if _RECURRING_KEY.search(key) else _said_at(said, now)
            found = parse_when(str(single), reference).day
            if found is None or found <= now.date() or (found - now.date()).days > OFFER_DAYS_AHEAD:
                continue
            identity = f"{key}:{found.isoformat()}"
            if identity not in seen:
                seen.add(identity)
                events.append(Event(identity, _label(key), found))
    return sorted(events, key=lambda event: event.day)


def remind_before(event: Event, now: datetime) -> datetime | None:
    """The moment to remind: 9 am the day before. None when that has already passed."""
    moment = datetime.combine(event.day - timedelta(days=1), REMIND_AT, now.tzinfo)
    return moment if moment > now else None


# ---------------------------------------------------------------- the prompt block
def situation_text(brain, now: datetime, last_spoke: datetime | None) -> str:
    """A few facts about the moment, for the prompt. Small on purpose: the model uses them only when they fit what was said."""
    settings = brain.settings
    quiet = in_quiet_hours(now, settings.quiet_hours)
    lines = []
    if quiet:
        lines.append("It is quiet hours (late night or very early morning): keep replies calm, quiet and short, one sentence "
                     "unless they ask for more.")
    else:
        lines.append(f"It is {_period(now)} on {now.strftime('%A')}.")
    battery = brain.battery_reader()
    if battery is not None:
        percent, charging = battery
        lines.append(f"The laptop battery is {percent}% and {'charging' if charging else 'not charging'}. Seal warns about a low "
                     "battery by itself, so mention it only if they ask.")
    try:
        lines.append("The camera is " + ("on (Seal looks only when asked)." if brain.vision.enabled else "off."))
    except Exception:
        pass
    upcoming = brain.reminders.next_due()
    if upcoming is not None:
        what = upcoming.text or ("alarm" if upcoming.kind == "alarm" else "reminder")
        lines.append(f"The user's next reminder is \"{what}\", set to ring on {describe(upcoming.due_at, now)}. That is when it rings, "
                     "not when the thing in it happens.")
    if last_spoke is not None and now - last_spoke >= timedelta(hours=LONG_GAP_HOURS):
        hours = (now - last_spoke).total_seconds() / 3600
        gap = f"{round(hours)} hours" if hours < 48 else f"{round(hours / 24)} days"
        lines.append(f"The user last spoke to you {gap} ago: start your reply with a short, natural welcome back.")
    return "Right now (use this quietly, only when it fits what they said):\n- " + "\n- ".join(lines)


def _period(now: datetime) -> str:
    hour = now.hour
    return "morning" if 5 <= hour < 12 else "afternoon" if 12 <= hour < 17 else "evening" if 17 <= hour < 21 else "night"


# ---------------------------------------------------------------- Seal speaks first
class Proactive:
    def __init__(self, brain):
        self.brain = brain
        self.pending_offer: Event | None = None
        self._offer_style = None
        self._low_battery_warned = False

    # -------------------------------------------------------- what to say before answering
    def lines(self, now: datetime) -> list[str]:
        brain = self.brain
        if in_quiet_hours(now, brain.settings.quiet_hours):
            return []  # nothing unasked at night; reminders the user set are delivered by the scheduler regardless
        style = brain._style
        out = []
        if checkin := self._checkin(now, style):
            out.append(checkin)
        if warning := self._battery(style):
            out.append(warning)
        if not out and (offer := self._offer(now, style)):
            out.append(offer)
        return out

    def _checkin(self, now: datetime, style) -> str | None:
        minutes = self.brain.settings.morning_checkin
        store = self.brain.reminders
        if minutes is None or now.hour * 60 + now.minute < minutes or store.state("checkin_date") == now.date().isoformat():
            return None
        store.set_state("checkin_date", now.date().isoformat())
        today, soon = [], []
        for item in store.all():
            day = item.due_at.date()
            label = item.text or ("alarm" if item.kind == "alarm" else "reminder")
            if day == now.date():
                today.append(f"{label} at {clock_text(item.due_at)}")
            elif day <= now.date() + timedelta(days=2):
                soon.append(f"{label} on {describe_day(day, style)}")
        parts = []
        if today:
            parts.append(say("checkin_today", style, items="; ".join(today)))
        if soon:
            parts.append(say("checkin_soon", style, items="; ".join(soon)))
        return say("checkin", style, items=" ".join(parts) if parts else say("checkin_empty", style))

    def _battery(self, style) -> str | None:
        battery = self.brain.battery_reader()
        if battery is None:
            return None
        percent, charging = battery
        if charging or percent >= BATTERY_RESET_PERCENT:
            self._low_battery_warned = False
            return None
        if percent < LOW_BATTERY_PERCENT and not self._low_battery_warned:
            self._low_battery_warned = True  # once per time the battery runs low
            return say("low_battery", style, percent=percent)
        return None

    def _offer(self, now: datetime, style) -> str | None:
        brain = self.brain
        try:
            events = upcoming_events(brain.memory_loader(), brain.suggestions_loader(), now, brain.provenance_loader())
        except Exception:
            return None
        offered = set(brain.reminders.state("offered", []))
        for event in events:
            if event.key in offered or remind_before(event, now) is None:
                continue
            offered.add(event.key)  # asked once: never again, whatever the answer
            brain.reminders.set_state("offered", sorted(offered))
            self.pending_offer, self._offer_style = event, style  # the language it was asked in is the one it is answered in
            return say("offer_reminder", style, what=event.what, when=describe_day(event.day, style))
        return None

    # -------------------------------------------------------- the answer to an offer
    def answer_offer(self, message: str, now: datetime) -> str | None:
        """The reply to "Should I remind you the day before?": a yes saves it. None when the message is not an answer."""
        event, self.pending_offer = self.pending_offer, None
        if event is None:
            return None
        style = self._offer_style
        answer = spoken.yes_no(message)
        if answer is None:
            return None  # asked once; something else was said, so the offer lapses
        if not answer:
            return say("offer_declined", style)
        moment = remind_before(event, now)
        if moment is None:
            return say("offer_declined", style)
        text = f"{event.what} on {describe_day(event.day, style)}"  # true whenever it is read, unlike "exam is tomorrow"
        self.brain.reminder_flow.add_offered(text, moment, style, event=event.day, what=event.what)
        return say("offer_saved", style)
