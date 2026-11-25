"""Setting, listing, moving, deleting and snoozing reminders in conversation, and what Seal says when one fires.

The Brain owns one ReminderFlow. It never calls a model: requests are understood by core/when.py and core/reminders.py, and the
answers come from core/phrases.py, so a reminder works the same (and quickly) with the language model busy or off.
"""

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta

from core import spoken
from core.number_words import words_to_digits
from core.phrases import say
from commands.time_tools import format_duration
from core.reminders import Reminder, indirect_reminder, is_alarm_request, reminder_task, second_person
from core.text_match import stem
from core.tool_registry import ToolNotAllowedError
from core.when import (When, clock_text, describe, describe_day, parse_when, repeat_label, resolve, spoken_clock)

DEFAULT_SUGGESTED_TIME = time(9, 0)
FOCUS_TURNS = 3  # "delete it" refers to the reminder talked about in the last few turns
LIST_LIMIT = 5
SNOOZE_MINUTES = 10
_STOP = frozenset("""delete remove cancel clear move shift change reschedule postpone push update edit delay snooze reminder reminders alarm alarms
the my a an to it that this one please for on at in by and hata do kar karo ko ka ki ke wala wali yeh woh wo ise isko bhi
mera meri mere sab saare all everything number no""".split())
_ALL = re.compile(r"\b(?:all|everything|every one|sab|saare|sabhi)\b|सब|सारे", re.IGNORECASE)
_IT = re.compile(r"\b(?:it|that|this|that one|this one|wo|woh|wahi|ise|isko|use)\b", re.IGNORECASE)
_NUMBERED = re.compile(r"\b(?:number|no\.?|#|reminder|alarm|wala|item)\s*(\d{1,2})\b|\b(\d{1,2})(?:st|nd|rd|th)\s+(?:one|reminder|alarm)\b", re.IGNORECASE)


@dataclass
class Pending:
    """A request that is missing its time: the next message may answer "what time?"."""
    text: str
    when: When
    kind: str
    target_id: str | None = None  # set when this is a "move it" waiting for its new time


class ReminderFlow:
    def __init__(self, brain):
        self.brain = brain
        self.pending: Pending | None = None
        self.pending_offer: tuple | None = None  # (task, when, due) of a reminder Seal offered after an indirect request
        self.focus = 0
        self.last_id: str | None = None

    # ------------------------------------------------------------ small helpers
    @property
    def store(self):
        return self.brain.reminders

    def now(self) -> datetime:
        return self.brain.clock.now()

    def _say(self, key: str, **values) -> str:
        return self.brain._say(key, **values)

    def new_turn(self) -> None:
        self.focus = max(0, self.focus - 1)

    def _focus(self, reminder_id: str | None) -> None:
        self.last_id = reminder_id
        self.focus = FOCUS_TURNS + 1  # new_turn() is called at the start of the next message

    def _record(self, message: str, reply: str, history, available, intent: str):
        return self.brain._record_exchange(message, reply, history, available, intent=intent)

    def _task_part(self, text: str) -> str:
        return f": {text}" if text else ""

    def _label(self, reminder: Reminder, now: datetime, style=None) -> str:
        what = reminder.text or ("alarm" if reminder.kind == "alarm" else "reminder")
        when = describe(reminder.due_at, now, style)
        if reminder.repeat:
            when = f"{repeat_label(reminder.repeat, reminder.due_at, style)} at {clock_text(reminder.due_at)}"
        return f"{what} on {when}" if not reminder.repeat else f"{what}, {when}"

    # ------------------------------------------------------------ entry points
    def command(self, intent: str, message: str, history, available):
        try:
            self.brain.toolbox.call("reminders", {"action": intent, "message": message}, requested_by_user=True)
        except ToolNotAllowedError as error:
            return self.brain._record_exchange(message, error.user_message, history, available, intent=intent)
        handler = {"reminder_set": self.set, "reminder_list": self.show_list, "reminder_delete": self.delete,
                   "reminder_change": self.change, "reminder_snooze": self.snooze, "reminder_offer": self.offer}[intent]
        reply = handler(message)
        return self._record(message, reply, history, available, intent)

    def is_time_answer(self, message: str) -> bool:
        """The message names a time (in any of the ways Whisper writes one), so it answers "what time?"."""
        found = parse_when(words_to_digits(spoken_clock(message.strip())), self.now())
        return found.clock is not None or found.delta is not None

    def answer_pending(self, message: str, history, available):
        """The reply to "what time?": a time (or a yes to the suggested 9 am). None when the message is something else."""
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        now = self.now()
        text = words_to_digits(spoken_clock(message.strip()))  # "nine thirty eight pm" is 9:38 pm, not 47
        found = parse_when(text, now)
        clock, ambiguous = found.clock, found.ambiguous_hour
        if clock is None and found.delta is None:
            bare = re.fullmatch(r"\W*(\d{1,2})(?::(\d{2}))?\W*", text)
            if bare and int(bare.group(1)) <= 23:
                clock, ambiguous = time(int(bare.group(1)), int(bare.group(2) or 0)), int(bare.group(1)) <= 12
            elif spoken.is_yes(message) or re.match(r"^\W*(?:ok|okay|fine|that works|theek hai|chalega)\b", message, re.IGNORECASE):
                clock, ambiguous = DEFAULT_SUGGESTED_TIME, False
        if clock is None and found.delta is None and found.day is None:
            return None  # not an answer: drop the question and treat the message normally
        merged = replace(pending.when, day=found.day or pending.when.day, clock=clock or pending.when.clock,
                         ambiguous_hour=ambiguous if clock else pending.when.ambiguous_hour, period=found.period or pending.when.period,
                         repeat=found.repeat or pending.when.repeat, weekday=found.weekday if found.weekday is not None else pending.when.weekday,
                         delta=found.delta or pending.when.delta)
        if pending.target_id:
            target = self.store.get(pending.target_id)
            reply = self._move(target, merged) if target else self._say("reminder_not_found")
        else:
            reply = self._schedule(pending.text, merged, pending.kind)
        return self._record(message, reply, history, available, "reminder_set")

    # ------------------------------------------------------------ offering ("Can we do stand-up after one minute?")
    def offer(self, message: str) -> str:
        """An indirect request with a time in it becomes an offer: "Want me to remind you to stand up in 1 minute?"."""
        now = self.now()
        task = indirect_reminder(message, now) or ""
        when = parse_when(message, now)
        due, missing = resolve(when, now)
        style = self.brain._style
        if due is None:
            self.pending = Pending(task, when, "reminder")
            return self._say("reminder_ask_time", when=describe_day(when.day, style)) if when.day else self._say("reminder_ask_when")
        self.pending_offer = (task, when, due)
        if when.delta is not None:
            how = self._say("when_in", duration=format_duration(when.delta.total_seconds()))
        else:
            how = self._say("when_at", time=describe(due, now, style))
        return self._say("offer_reminder_now", task=task, when=how)

    def answer_offer(self, message: str, history, available):
        """The reply to that offer: a yes saves the reminder (the time counted from the yes), a no drops it."""
        offer, self.pending_offer = self.pending_offer, None
        if offer is None:
            return None
        answer = spoken.yes_no(message)
        if answer is None:
            return None  # something else was said: the offer lapses
        if not answer:
            return self._record(message, self._say("reminder_declined"), history, available, "reminder_offer")
        task, when, due = offer
        now = self.now()
        if when.delta is not None or due <= now:
            due = now + (when.delta or timedelta(minutes=SNOOZE_MINUTES))
        reminder = self.store.add(task, due, style=self.brain._style)
        self._focus(reminder.id)
        return self._record(message, self._say("reminder_saved"), history, available, "reminder_offer")

    # ------------------------------------------------------------ setting
    def set(self, message: str) -> str:
        now = self.now()
        kind = "alarm" if is_alarm_request(message) else "reminder"
        when = parse_when(message, now)
        text = "" if kind == "alarm" and not re.search(r"\bto\b|\bki\b|\bke liye\b", message, re.IGNORECASE) else reminder_task(when.text)
        return self._schedule(text, when, kind)

    def _schedule(self, text: str, when: When, kind: str) -> str:
        now = self.now()
        due, missing = resolve(when, now, kind)
        style = self.brain._style
        if missing:
            self.pending = Pending(text, when, kind)
            if missing == "time" and when.day is not None:
                return self._say("reminder_ask_time", when=describe_day(when.day, style))
            if missing == "time":
                return self._say("reminder_ask_time", when=repeat_label(when.repeat or "daily", now, style))
            return self._say("reminder_ask_when")
        if due <= now and not when.repeat:
            self.pending = Pending(text, replace(when, day=None, delta=None), kind)
            return self._say("reminder_in_past")
        exact = describe(due, now, style)
        task = self._task_part(text)
        if kind == "alarm":
            question = self._say("ask_alarm", when=exact)
        elif when.repeat:
            question = self._say("ask_reminder_repeat", repeat=repeat_label(when.repeat, due, style), when=exact, task=task)
        else:
            question = self._say("ask_reminder", when=exact, task=task)
        asked = None
        if self.brain.settings.reminder_confirm and self.brain.confirm is not None:
            asked = self.brain._ask_question(f"set a reminder for {exact}", question)
            if not asked:
                return self._say("reminder_declined")
        reminder = self.store.add(text, due, repeat=when.repeat, kind=kind, style=style)
        self._focus(reminder.id)
        if asked:
            return self._say("reminder_saved")
        if kind == "alarm":
            return self._say("alarm_saved_plain", when=exact)
        return self._say("reminder_saved_plain", when=exact, task=task)

    def add_offered(self, text: str, due: datetime, style=None, event=None, what=None) -> Reminder:
        """A reminder the user accepted when Seal offered it. Its text stays true whenever it is read ("exam on Saturday, 12 December");
        the date of the event is kept so that "your exam is tomorrow" is worked out when it rings."""
        reminder = self.store.add(text, due, style=style, source="offer", event=event.isoformat() if event else None, event_what=what)
        self._focus(reminder.id)
        return reminder

    # ------------------------------------------------------------ listing
    def show_list(self, _message: str) -> str:
        items = self.store.all()
        style = self.brain._style
        if not items:
            return self._say("reminders_none")
        now = self.now()
        shown = [f"{index}. {self._label(item, now, style)}" for index, item in enumerate(items[:LIST_LIMIT], 1)]
        if len(items) > LIST_LIMIT:
            shown.append(f"+{len(items) - LIST_LIMIT}")
        self._focus(items[0].id if len(items) == 1 else None)
        noun = "reminder" if len(items) == 1 and style is None else ("reminders" if style is None else "reminder")
        return self._say("reminders_list", count=len(items), noun=noun, items="; ".join(shown))

    # ------------------------------------------------------------ finding the one that is meant
    def _targets(self, message: str) -> tuple[list[Reminder], str]:
        """(the reminders meant, how they were found: "all", "it", "number", "words" or "none")."""
        items = self.store.all()
        if not items:
            return [], "none"
        if _ALL.search(message) and not re.search(r"\b(?:all|every)\s+(?:day|week)\b", message, re.IGNORECASE):
            return items, "all"
        if found := _NUMBERED.search(message):
            index = int(found.group(1) or found.group(2))
            return ([items[index - 1]], "number") if 1 <= index <= len(items) else ([], "none")
        words = {stem(word.lower()) for word in re.findall(r"[^\W\d_]+", words_to_digits(message)) if len(word) > 2} - {stem(w) for w in _STOP}
        best, matched = 0, []
        for item in items:
            have = {stem(word.lower()) for word in re.findall(r"[^\W\d_]+", item.text)}
            score = len(words & have)
            if score > best:
                best, matched = score, [item]
            elif score == best and score > 0:
                matched.append(item)
        if matched:
            return matched, "words"
        if self.last_id and (_IT.search(message) or self.focus):
            item = self.store.get(self.last_id)
            if item is not None:
                return [item], "it"
        if len(items) == 1:
            return items, "it"
        return [], "none"

    def _which(self, items: list[Reminder]) -> str:
        self.focus = FOCUS_TURNS + 1  # the answer ("delete number 2") may come as a bare follow-up
        now = self.now()
        everything = self.store.all()
        return self._say("reminder_which", items="; ".join(f"{everything.index(item) + 1}. {self._label(item, now, self.brain._style)}"
                                                           for item in items[:LIST_LIMIT]))

    # ------------------------------------------------------------ deleting
    def delete(self, message: str) -> str:
        items, how = self._targets(message)
        if not items:
            return self._say("reminder_not_found") if self.store.all() else self._say("reminders_none")
        if how == "all":
            count = len(items)
            if count > 1 and self.brain.confirm is not None:
                if not self.brain._ask_question(f"delete all {count} reminders", self._say("ask_delete_all_reminders", count=count)):
                    return self._say("reminder_kept")
            self.store.clear()
            self.last_id = None
            return self._say("reminder_deleted_all", count=count)
        if len(items) > 1:
            return self._which(items)
        item = items[0]
        self.store.delete(item.id)
        self.last_id = None
        return self._say("reminder_deleted", text=item.text or ("alarm" if item.kind == "alarm" else "reminder"))

    # ------------------------------------------------------------ moving
    def change(self, message: str) -> str:
        items, how = self._targets(message)
        if not items:
            return self._say("reminder_not_found") if self.store.all() else self._say("reminders_none")
        if len(items) > 1:
            return self._which(items)
        target = items[0]
        found = parse_when(message, self.now())
        if found.delta is None and found.day is None and found.clock is None and not found.repeat:
            self.pending = Pending(target.text, found, target.kind, target_id=target.id)
            return self._say("reminder_ask_when")
        return self._move(target, found)

    def _move(self, target: Reminder, found: When) -> str:
        now = self.now()
        old = target.due_at
        if found.delta is not None:
            due = now + found.delta
        else:
            when = replace(found, day=found.day or (None if found.repeat else old.date()),
                           clock=found.clock or old.timetz().replace(tzinfo=None), ambiguous_hour=found.ambiguous_hour and found.clock is not None)
            due, missing = resolve(when, now, target.kind)
            if due is None:
                return self._say("reminder_ask_when")
            if found.clock is not None and found.day is None and due <= now:
                due += timedelta(days=1)
        updated = self.store.update(target.id, due=due, repeat=found.repeat or target.repeat)
        self._focus(target.id)
        return self._say("reminder_moved", text=updated.text or ("alarm" if updated.kind == "alarm" else "reminder"),
                         when=describe(due, now, self.brain._style))

    # ------------------------------------------------------------ snoozing
    def snooze(self, message: str) -> str:
        now = self.now()
        found = parse_when(message, now)
        delta = found.delta or timedelta(minutes=SNOOZE_MINUTES)
        base = None
        if self.focus and self.last_id and (item := self.store.get(self.last_id)):
            base = {"text": item.text, "kind": item.kind, "style": item.style}
        elif recent := self.store.recent():
            base = recent[-1]
        text = reminder_task(found.text) if found.text and reminder_task(found.text) else (base or {}).get("text", "")
        if base is None and not text:
            return self._say("reminder_no_snooze")
        due = now + delta
        reminder = self.store.add(text, due, kind=(base or {}).get("kind", "reminder"), style=self.brain._style)
        self._focus(reminder.id)
        return self._say("reminder_snoozed", when=clock_text(due))

    # ------------------------------------------------------------ firing
    def fire_text(self, reminder: Reminder) -> str:
        """What is said or printed when a reminder fires, in the language it was set in."""
        style = reminder.style
        text = reminder.text if style else second_person(reminder.text)
        self.last_id = None
        if reminder.event and reminder.event_what:
            return say("event_fire", style, what=reminder.event_what, when=self._event_when(reminder, style))
        if reminder.kind == "alarm":
            time_text = clock_text(reminder.due_at)
            return say("alarm_fire_text", style, text=text, time=time_text) if text else say("alarm_fire", style, time=time_text)
        return say("reminder_fire", style, text=text) if text else say("reminder_fire_bare", style)

    def _event_when(self, reminder: Reminder, style) -> str:
        """"tomorrow", "today" or "on Saturday, 12 December": the event's date as seen from now, not from when it was saved."""
        day = date.fromisoformat(reminder.event)
        days = (day - self.now().date()).days
        if days == 0:
            return say("event_today", style)
        if days == 1:
            return say("event_tomorrow", style)
        return say("event_on", style, date=describe_day(day, style))

    def after_fire(self, reminders: list[Reminder]) -> None:
        """Make "delete it" and "remind me again" mean what just rang."""
        if reminders:
            self.focus = FOCUS_TURNS + 1
            self.last_id = reminders[-1].id if self.store.get(reminders[-1].id) else None

    def away_lines(self) -> list[str]:
        """"While you were away: ..." for reminders that came due while Seal was closed (and moves repeating ones on)."""
        now = self.now()
        missed = self.store.fire_due(now)
        if not missed:
            return []
        style = missed[-1].style
        items = []
        for reminder in missed:
            when = describe(reminder.due_at, now, reminder.style)
            if reminder.kind == "alarm" and not reminder.text:
                items.append(say("away_alarm", reminder.style, when=when))
            else:
                items.append(say("away_item", reminder.style, text=reminder.text or "reminder", when=when))
        self.after_fire(missed)
        return [say("while_away", style, items="; ".join(items))]
