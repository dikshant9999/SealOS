"""Reminders and alarms: what is stored, how a request is recognised, and what a reminder says.

Everything here is plain Python: no model is called to set, list, move, delete or fire a reminder. Reminders live in
``reminders.json`` in the user's folder and survive restarts.
"""

import json
import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from core.when import advance, clock_text, describe, latinise, parse_when

logger = logging.getLogger(__name__)

FILE_NAME = "reminders.json"
RECENT_LIMIT = 10


@dataclass
class Reminder:
    id: str
    text: str  # what to remind about ("submit the form"); "" for a bare alarm
    due: str  # ISO moment with its UTC offset
    repeat: str | None = None  # "daily", "weekdays" or "weekly"
    kind: str = "reminder"  # or "alarm"
    style: str | None = None  # the language it was asked in: None, "hinglish" or "devanagari"
    created: str = ""
    source: str | None = None  # "offer" for one that Seal suggested and the user accepted
    event: str | None = None  # the date of the thing it is about (ISO), so "tomorrow" can be worked out when it rings
    event_what: str | None = None  # what that thing is: "exam", "birthday"

    @property
    def due_at(self) -> datetime:
        return datetime.fromisoformat(self.due)


class ReminderStore:
    """The reminders, kept in a JSON file. Safe to use from the scheduler thread and the conversation at once."""

    def __init__(self, path: Path | None, clock=None):
        self.path, self.clock = path, clock
        self.changed = threading.Event()  # set whenever a reminder is added, moved or deleted, so the scheduler re-plans
        self._lock = threading.RLock()
        self._reminders: list[Reminder] = []
        self._recent: list[dict] = []  # the last ones that fired, for "remind me again"
        self._state: dict = {}  # small facts such as which dates were already offered
        self._load()

    # ------------------------------------------------------------ file
    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._reminders = [Reminder(**{key: item.get(key) for key in Reminder.__dataclass_fields__ if key in item})
                               for item in data.get("reminders", []) if isinstance(item, dict) and item.get("id") and item.get("due")]
            self._recent = [item for item in data.get("recent", []) if isinstance(item, dict)][-RECENT_LIMIT:]
            self._state = data.get("state", {}) if isinstance(data.get("state"), dict) else {}
        except (OSError, ValueError, TypeError):
            logger.error("Could not read the reminders file %s; starting without reminders.", self.path, exc_info=True)
            try:
                self.path.replace(self.path.with_suffix(".json.broken"))  # keep it for the user instead of overwriting it
            except OSError:
                pass

    def _save(self) -> None:
        self.changed.set()
        if self.path is None:
            return
        document = {"version": 1, "reminders": [asdict(item) for item in self._reminders], "recent": self._recent[-RECENT_LIMIT:],
                    "state": self._state}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".json.part")
            partial.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
            partial.replace(self.path)
        except OSError:
            logger.error("Could not save reminders to %s.", self.path, exc_info=True)

    # ------------------------------------------------------------ reading
    def all(self) -> list[Reminder]:
        with self._lock:
            return sorted(self._reminders, key=lambda item: item.due)

    def get(self, reminder_id: str) -> Reminder | None:
        with self._lock:
            return next((item for item in self._reminders if item.id == reminder_id), None)

    def next_due(self) -> Reminder | None:
        items = self.all()
        return items[0] if items else None

    def recent(self) -> list[dict]:
        with self._lock:
            return list(self._recent)

    def state(self, key: str, default=None):
        with self._lock:
            return self._state.get(key, default)

    def set_state(self, key: str, value) -> None:
        with self._lock:
            self._state[key] = value
            self._save()

    # ------------------------------------------------------------ changing
    def add(self, text: str, due: datetime, *, repeat: str | None = None, kind: str = "reminder", style: str | None = None,
            source: str | None = None, event: str | None = None, event_what: str | None = None) -> Reminder:
        with self._lock:
            now = self.clock.now() if self.clock is not None else datetime.now().astimezone()
            reminder = Reminder(uuid.uuid4().hex[:8], text.strip(), due.isoformat(timespec="seconds"), repeat, kind, style,
                                now.isoformat(timespec="seconds"), source, event, event_what)
            self._reminders.append(reminder)
            self._save()
            return reminder

    def update(self, reminder_id: str, **fields) -> Reminder | None:
        with self._lock:
            reminder = self.get(reminder_id)
            if reminder is None:
                return None
            for key, value in fields.items():
                if isinstance(value, datetime):
                    value = value.isoformat(timespec="seconds")
                setattr(reminder, key, value)
            self._save()
            return reminder

    def delete(self, reminder_id: str) -> Reminder | None:
        with self._lock:
            reminder = self.get(reminder_id)
            if reminder is not None:
                self._reminders.remove(reminder)
                self._save()
            return reminder

    def clear(self) -> int:
        with self._lock:
            count = len(self._reminders)
            self._reminders.clear()
            self._save()
            return count

    def fire_due(self, now: datetime) -> list[Reminder]:
        """The reminders whose time has come. A one-off reminder is finished; a repeating one moves to its next time. The returned
        copies keep the time they were due."""
        with self._lock:
            fired = []
            for item in sorted(self._reminders, key=lambda reminder: reminder.due):
                if item.due_at > now:
                    continue
                fired.append(Reminder(**asdict(item)))
                following = advance(item.due_at, item.repeat, now)
                if following is None:
                    self._reminders.remove(item)
                else:
                    item.due = following.isoformat(timespec="seconds")
            for item in fired:
                self._recent.append({"text": item.text, "kind": item.kind, "style": item.style, "id": item.id, "due": item.due,
                                     "repeat": item.repeat})
            if fired:
                self._save()
            return fired


# ---------------------------------------------------------------- recognising requests
_PREFIX = r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:(?:please|can you|could you|will you|would you|now|just|ok|okay|and)[, ]+)*"
_LIST = re.compile(
    r"\b(?:what|which|show|list|tell me|check|read|read out)\b[^.?]*\b(?:my|the|all|any|these|those|upcoming|set|pending)\s+(?:\w+\s+)?(?:reminders?|alarms?)\b|\bwhat (?:reminders?|alarms?)\b|\bmy (?:reminders|alarms)\b"
    r"|\b(?:do i have|have i got|is there)\b.*\b(?:reminders?|alarms?)\b|\b(?:reminders?|alarms?) (?:list|dikhao|batao|kya kya)\b"
    r"|\bkya (?:kya )?(?:reminders?|alarms?)\b|\bmere (?:reminders?|alarms?)\b|मेरे (?:रिमाइंडर|अलार्म)|(?:रिमाइंडर|अलार्म) (?:दिखाओ|बताओ)|क्या (?:क्या )?(?:रिमाइंडर|अलार्म)",
    re.IGNORECASE)
_DELETE = re.compile(
    r"\b(?:delete|remove|cancel|clear|stop|hata\w*|cancel karo)\b.*\b(?:reminders?|alarms?)\b|\b(?:reminders?|alarms?)\b.*\b(?:delete|remove|cancel|hata\w*|band karo)\b"
    r"|(?:रिमाइंडर|अलार्म).*(?:हटा|डिलीट|कैंसल)|(?:हटा|डिलीट|कैंसल).*(?:रिमाइंडर|अलार्म)", re.IGNORECASE)
_CHANGE = re.compile(
    r"\b(?:move|shift|reschedule|change|postpone|push|update|edit|delay)\b.*\b(?:reminders?|alarms?)\b"
    r"|\b(?:reminders?|alarms?)\b.*\b(?:move|shift|reschedule|postpone|push|delay|badal\w*|change)\b|(?:रिमाइंडर|अलार्म).*(?:बदल|शिफ्ट)", re.IGNORECASE)
_SNOOZE = re.compile(r"^(?:\W*(?:please|ok|okay|hey seal|seal)\W+)*snooze\b|\bremind me again\b|\bremind me later\b|\bphir se yaad\w*\b|\bsnooze karo\b"
                     r"|फिर से याद दिला", re.IGNORECASE)
_SET = re.compile(
    r"\bremind(?:er)?s?\s+me\b|\bset\s+(?:a\s+|an\s+|another\s+|one\s+)?(?:new\s+)?(?:reminder|alarm)\b|\bwake\s+me(?:\s+up)?\b|\balarm\s+(?:for|at)\b"
    r"|\byaad\s+dil\w*\b|\bremind\s+karo\b|\breminder\s+(?:laga|set|daal)\w*\b|\balarm\s+(?:laga|set|daal)\w*\b|याद\s+दिला|रिमाइंडर\s+(?:लगा|सेट)|अलार्म\s+(?:लगा|सेट)",
    re.IGNORECASE)
_FOLLOW_DELETE = re.compile(r"^\W*(?:(?:please|ok|okay|yes|and)\W+)*(?:delete|remove|cancel|hata(?:o| do| dena)?)\s+(?:it|that|this|(?:number|no\.?|#)\s*\d{1,2}|(?:the )?\d{1,2}(?:st|nd|rd|th)(?: one)?|the [\w' ]+?(?: one| reminder| alarm)?)\W*$", re.IGNORECASE)
_FOLLOW_CHANGE = re.compile(r"^\W*(?:(?:please|ok|okay|and)\W+)*(?:move|shift|change|reschedule|postpone|push|delay)\s+(?:it|that|this|the [\w' ]+?(?: one)?)\s+(?:to|for|by|till|until)\b", re.IGNORECASE)


# Speech recognition hears "remind me" as "refine me", "remain me", "reminded me", "remind may"...: close to "remind" followed by
# "me" (or what "me" sounds like). Only believed when the rest of the sentence clearly has a time in it.
_MISHEARD = re.compile(r"\b(?P<word>[a-z]{5,9})\s+(?P<me>me|may|mi|mee)\b", re.IGNORECASE)


def _close_to_remind(word: str, me: str = "me") -> bool:
    from difflib import SequenceMatcher
    word = word.lower()
    if word == "remind":
        return me.lower() != "me"  # "remind may": the word is right, the "me" was misheard
    return word != "reminder" and SequenceMatcher(None, word, "remind").ratio() >= 0.6 and word not in {"remove", "retire", "rewind"}


def _has_time(text: str) -> bool:
    found = parse_when(text, datetime.now().astimezone())
    return found.delta is not None or found.day is not None or found.clock is not None or bool(found.repeat)


def misheard_remind(text: str) -> bool:
    """"Refine me to stand up after 2 minutes": a mishearing of "remind me", with a time in the sentence."""
    return any(_close_to_remind(match.group("word"), match.group("me")) for match in _MISHEARD.finditer(text)) and _has_time(text)


def _without_misheard(text: str) -> str:
    return _MISHEARD.sub(lambda match: " " if _close_to_remind(match.group("word"), match.group("me")) else match.group(0), text)


# "Can we do stand-up after one minute?", "let's start the report in 10 minutes": not a command, but Seal can offer a reminder.
_INDIRECT = re.compile(
    r"^\W*(?:(?:hey seal|seal|ok|okay|so|and|please)\W+)*(?:(?:can|could|shall) we|let'?s|lets|how about|what about)\s+"
    r"(?P<verb>do|have|start|begin|call|meet|join|check|finish|submit|study|stand|practi[sc]e|stretch|revise|review)\b(?P<rest>.*)$", re.IGNORECASE)


def indirect_reminder(message: str, now: datetime | None = None) -> str | None:
    """The task in a suggestion that has a time in it ("Can we do stand-up after one minute?" -> "stand up"), else None."""
    found = _INDIRECT.match(message.strip())
    if not found:
        return None
    when = parse_when(found.group("rest"), now or datetime.now().astimezone())
    if when.delta is None and when.day is None and when.clock is None:
        return None
    task = reminder_task(when.text).replace("-", " ").strip(" ?!.")
    task = re.sub(r"\s+", " ", task)
    verb = found.group("verb").lower()
    task = task if verb == "do" else f"{verb} {task}".strip()
    return task or None


def reminder_command(message: str) -> str | None:
    """"reminder_snooze", "reminder_list", "reminder_delete", "reminder_change" or "reminder_set" for a reminder or alarm request,
    "reminder_offer" for a suggestion Seal can turn into one."""
    text = message.strip()
    if misheard_remind(text) and not _SET.search(text):
        return "reminder_set"
    if _SNOOZE.search(text):
        return "reminder_snooze"
    if _DELETE.search(text):
        return "reminder_delete"
    if _CHANGE.search(text):
        return "reminder_change"
    if _LIST.search(text):
        return "reminder_list"
    if _SET.search(text):
        return "reminder_set"
    if indirect_reminder(text):
        return "reminder_offer"
    return None


def reminder_followup(message: str) -> str | None:
    """"delete it", "move it to Friday": about the reminder just talked about, so only used while one is in focus."""
    text = message.strip()
    if _FOLLOW_DELETE.match(text):
        return "reminder_delete"
    if _FOLLOW_CHANGE.match(text):
        return "reminder_change"
    return None


_COMMAND_WORDS = re.compile(
    r"\bremind(?:er)?s?\s+me\b|\bremind\b|\bset\s+(?:a\s+|an\s+|another\s+|one\s+)?(?:new\s+)?(?:reminder|alarm)\b|\breminder\b|\bwake\s+me(?:\s+up)?\b"
    r"|\balarm\b|\bsnooze\b|\bagain\b|\byaad\s+dil\w*(?:\s+(?:de(?:na)?|do|dena|dijiye|dijiyega|karna))?\b|\bmujhe\b|\bplease\b|\bpls\b|\bcan you\b|\bcould you\b"
    r"|\bhey seal\b|\bseal\b|\bremind\s+karo\b|याद\s+दिला\w*(?:\s+देना)?|रिमाइंडर|अलार्म|\bkaro\b|\blaga\w*\b|\bset\s+kar\w*\b",
    re.IGNORECASE)
_LEADING = re.compile(r"^(?:to|that|about|for|on|at|in|by|ki|ke liye|ko|kyunki|ke|and|then|par|pe|tak|se|कि|को|के लिए|का|की|के|पर)(?![\w\u0900-\u097f])[\s,.:;-]*", re.IGNORECASE)
_TRAILING = re.compile(r"[\s,.:;-]*\b(?:on|at|in|by|to|for|ko|ki|ke|को|कि)$", re.IGNORECASE)


def reminder_task(rest: str) -> str:
    """What the reminder is about, from the message with its time words already removed ("submit the form")."""
    text = _COMMAND_WORDS.sub(" ", _without_misheard(rest))
    text = re.sub(r"\s+", " ", text).strip(" ,.:;!?-")
    for _ in range(4):
        shorter = _LEADING.sub("", text).strip()
        if shorter == text:
            break
        text = shorter
    text = _TRAILING.sub("", text).strip(" ,.:;!?-")
    return text


def second_person(text: str) -> str:
    """"call my mom" -> "call your mom": the reminder is said back to the person it is for (English only)."""
    for pattern, replacement in ((r"\bmyself\b", "yourself"), (r"\bmy\b", "your"), (r"\bmine\b", "yours"), (r"\bme\b", "you"),
                                 (r"\bI'm\b", "you're"), (r"\bI am\b", "you are"), (r"\bI've\b", "you've"), (r"\bI\b", "you")):
        text = re.sub(pattern, replacement, text)
    return text


def is_alarm_request(message: str) -> bool:
    return bool(re.search(r"\balarm\b|\bwake\s+me\b|अलार्म|जगा", message, re.IGNORECASE))
