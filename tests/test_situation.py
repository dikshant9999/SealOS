"""Phase 8.2 and Phase 7: offers from known dates, the morning check-in, the "right now" block, battery warnings, quiet hours."""

from datetime import datetime, timedelta, timezone

import pytest

from commands.time_tools import SystemClock
from core.brain import Brain
from core.proactive import (Proactive, in_quiet_hours, read_battery, remind_before, situation_text, upcoming_events)
from core.reminders import ReminderStore

IST = timezone(timedelta(hours=5, minutes=30), "IST")
DAY = datetime(2026, 11, 21, 14, 0, tzinfo=IST)  # Saturday afternoon
NIGHT = datetime(2026, 11, 21, 23, 30, tzinfo=IST)


class Moment:
    def __init__(self, now=DAY):
        self.now = now

    def __call__(self):
        return self.now


def make(tmp_path=None, *, memory=None, battery=None, moment=None, noticed=None, reply="Fine.", prompts=None, answers=None, **options):
    moment = moment or Moment()
    clock = SystemClock(None, now_provider=moment)
    state = {"battery": battery}
    asked = []

    def generator(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return reply

    brain = Brain(generator=generator, extractor=lambda m: {"memories": []}, history_loader=lambda: [], history_saver=lambda h: None,
                  memory_loader=lambda: memory or {}, memory_saver=lambda *a, **k: [], suggestions_loader=lambda: noticed or [],
                  clock=clock, confirm=lambda tool, arguments: asked.append(arguments.get("question")) or (answers.pop(0) if answers else True),
                  reminders=ReminderStore(tmp_path / "r.json" if tmp_path else None, clock), battery_reader=lambda: state["battery"],
                  **options)
    brain.moment, brain.state, brain.asked = moment, state, asked
    return brain


EXAM = {"profile": {"exam_date": "12 December"}}


# ------------------------------------------------------------------------------ quiet hours

@pytest.mark.parametrize("hour, minute, quiet", [(23, 0, True), (23, 59, True), (0, 0, True), (6, 59, True), (7, 0, False), (12, 0, False),
                                                 (22, 59, False)])
def test_default_quiet_hours_cross_midnight(hour, minute, quiet):
    assert in_quiet_hours(DAY.replace(hour=hour, minute=minute), (23 * 60, 7 * 60)) is quiet


def test_quiet_hours_inside_one_day_and_off():
    assert in_quiet_hours(DAY.replace(hour=14), (13 * 60, 15 * 60)) and not in_quiet_hours(DAY.replace(hour=16), (13 * 60, 15 * 60))
    assert not in_quiet_hours(NIGHT, None)


# ------------------------------------------------------------------------------ the laptop battery

def test_battery_reader_returns_a_pair_or_none():
    reading = read_battery()
    assert reading is None or (isinstance(reading[0], int) and 0 <= reading[0] <= 100 and isinstance(reading[1], bool))


def test_a_low_battery_is_mentioned_once_in_the_day():
    brain = make(battery=(12, False))
    assert brain.proactive_lines() == ["Heads up, the battery is at 12% and not charging."]
    assert brain.proactive_lines() == []  # once
    brain.state["battery"] = (30, False)
    assert brain.proactive_lines() == []
    brain.state["battery"] = (10, False)  # it ran low again after being recharged past 25%
    assert brain.proactive_lines() == ["Heads up, the battery is at 10% and not charging."]


@pytest.mark.parametrize("battery", [(12, True), (15, False), (40, False), None])
def test_no_battery_warning_when_charging_or_not_low_or_no_battery(battery):
    assert make(battery=battery).proactive_lines() == []


def test_no_proactive_battery_warning_in_quiet_hours():
    brain = make(battery=(8, False), moment=Moment(NIGHT))
    assert brain.proactive_lines() == []
    brain.moment.now = NIGHT.replace(day=22, hour=9, minute=0)  # the morning after: it is still low, so now it is said
    assert brain.proactive_lines() == ["Heads up, the battery is at 8% and not charging."]


def test_the_battery_warning_is_in_hindi_when_asked_in_hindi():
    brain = make(battery=(9, False))
    brain.respond("नमस्ते")
    assert "बैटरी" in brain.proactive_lines()[0]


# ------------------------------------------------------------------------------ dates Seal knows

def test_dates_in_memory_and_noticed_facts_are_found():
    memory = {"profile": {"exam_date": "12 December", "age": 17, "birthday": "3 February", "name": "Asha"}}
    events = upcoming_events(memory, [{"category": "profile", "key": "trip_date", "value": "2026-12-20"}], DAY)
    assert [(event.what, event.day.isoformat()) for event in events] == [("exam", "2026-12-12"), ("trip", "2026-12-20"), ("birthday", "2027-02-03")]


@pytest.mark.parametrize("memory", [{"profile": {"exam_date": "last year"}}, {"profile": {"exam_date": "1 November"}},
                                    {"profile": {"favorite_game": "12 December"}}, {"profile": {"age": "17"}}, {}])
def test_things_that_are_not_future_dates_are_not_events(memory):
    # "1 November" is next year's; it is more than... checked below by the day count, so only past or non-date values are listed here
    events = upcoming_events(memory, [], DAY)
    assert all(event.day > DAY.date() for event in events)
    if memory in ({"profile": {"favorite_game": "12 December"}}, {"profile": {"age": "17"}}, {}, {"profile": {"exam_date": "last year"}}):
        assert events == []


def test_the_reminder_is_for_9_am_the_day_before_and_not_offered_when_that_has_passed():
    event = upcoming_events(EXAM, [], DAY)[0]
    assert remind_before(event, DAY) == datetime(2026, 12, 11, 9, 0, tzinfo=IST)
    soon = upcoming_events({"profile": {"exam_date": "22 November"}}, [], DAY)[0]
    assert remind_before(soon, DAY) is None


def test_seal_offers_a_reminder_once_and_saves_it_only_on_a_yes(tmp_path):
    brain = make(tmp_path, memory=EXAM)
    assert brain.proactive_lines() == ["Your exam is on Saturday, 12 December. Should I remind you the day before?"]
    assert brain.reminders.all() == []
    assert brain.respond("yes").text == "Okay, I'll remind you the day before."
    reminder = brain.reminders.all()[0]
    assert reminder.due == "2026-12-11T09:00:00+05:30" and reminder.source == "offer" and "exam" in reminder.text
    assert brain.proactive_lines() == []  # never asked about the same date twice


def test_a_no_saves_nothing_and_the_date_is_never_offered_again(tmp_path):
    brain = make(tmp_path, memory=EXAM)
    brain.proactive_lines()
    assert brain.respond("no").text == "Okay, I won't ask again." and brain.reminders.all() == []
    assert brain.proactive_lines() == []
    assert make(tmp_path, memory=EXAM).proactive_lines() == []  # remembered across restarts


def test_ignoring_the_offer_also_counts_as_asked(tmp_path):
    brain = make(tmp_path, memory=EXAM)
    brain.proactive_lines()
    assert brain.respond("what is two plus two").text == "4" and brain.reminders.all() == []
    assert brain.proactive_lines() == []


def test_a_changed_date_is_offered_again(tmp_path):
    brain = make(tmp_path, memory=EXAM)
    brain.proactive_lines()
    brain.respond("no")
    changed = make(tmp_path, memory={"profile": {"exam_date": "15 December"}})
    assert "15 December" in changed.proactive_lines()[0]


def test_no_offer_in_quiet_hours_and_one_offer_at_a_time(tmp_path):
    night = make(tmp_path, memory=EXAM, moment=Moment(NIGHT))
    assert night.proactive_lines() == []
    both = make(memory={"profile": {"exam_date": "12 December", "trip_date": "20 December"}})
    assert len(both.proactive_lines()) == 1
    assert both.respond("yes").text.startswith("Okay") and "20 December" in both.proactive_lines()[0]


def test_an_offer_is_made_in_hinglish_after_a_hinglish_message(tmp_path):
    brain = make(tmp_path, memory=EXAM)
    brain.respond("kal subah 7 baje yaad dilana ki gym jaana hai")
    assert "yaad dilaun" in brain.proactive_lines()[0]


def test_noticed_facts_with_dates_are_offered_too():
    brain = make(noticed=[{"category": "profile", "key": "interview_date", "value": "5 January", "message": "my interview is on 5 January"}])
    assert "interview is on Tuesday, 5 January" in brain.proactive_lines()[0]


# ------------------------------------------------------------------------------ the morning check-in

def test_the_check_in_is_off_by_default():
    brain = make(moment=Moment(DAY.replace(hour=9)))
    assert brain.proactive_lines() == []


def test_the_check_in_comes_at_the_first_message_after_the_time_once_a_day(monkeypatch, tmp_path):
    monkeypatch.setenv("SEALOS_MORNING_CHECKIN", "8:00")
    brain = make(tmp_path, moment=Moment(DAY.replace(hour=7, minute=30)))
    brain.reminders.add("submit the form", DAY.replace(hour=17), source=None)
    brain.reminders.add("call the bank", DAY + timedelta(days=1, hours=2))
    brain.reminders.add("far away", DAY + timedelta(days=20))
    assert brain.proactive_lines() == []  # before 8:00 (and quiet hours are over, but it is too early for it)
    brain.moment.now = DAY.replace(hour=9)
    lines = brain.proactive_lines()
    assert len(lines) == 1 and lines[0].startswith("Good morning.") and "submit the form at 5:00 PM" in lines[0]
    assert "call the bank" in lines[0] and "far away" not in lines[0]
    assert brain.proactive_lines() == []
    brain.moment.now = DAY.replace(day=22, hour=9)  # the next day it comes again
    assert make(tmp_path, moment=brain.moment).proactive_lines()[0].startswith("Good morning.")


def test_an_empty_day_is_still_a_short_greeting(monkeypatch):
    monkeypatch.setenv("SEALOS_MORNING_CHECKIN", "8:00")
    assert make(moment=Moment(DAY.replace(hour=9))).proactive_lines() == ["Good morning. Nothing is scheduled for today."]


def test_the_check_in_is_not_said_during_quiet_hours(monkeypatch):
    monkeypatch.setenv("SEALOS_MORNING_CHECKIN", "6:00")  # inside the default quiet hours
    brain = make(moment=Moment(DAY.replace(hour=6, minute=30)))
    assert brain.proactive_lines() == []
    brain.moment.now = DAY.replace(hour=7, minute=5)
    assert brain.proactive_lines()[0].startswith("Good morning.")


def test_reminders_still_ring_in_quiet_hours(tmp_path):
    brain = make(tmp_path, moment=Moment(NIGHT))
    brain.respond("remind me in 1 minute to stand up")
    brain.moment.now = NIGHT + timedelta(minutes=2)
    assert [r.text for r in brain.reminders.fire_due(brain.moment.now)] == ["stand up"]


# ------------------------------------------------------------------------------ the right-now block in the prompt

def block(brain, last_spoke=None):
    return situation_text(brain, brain.moment.now, last_spoke)


def test_the_prompt_has_a_right_now_block():
    prompts = []
    brain = make(prompts=prompts, battery=(62, True))
    brain.respond("tell me a joke about cats")
    system = prompts[-1][0]["content"]
    assert "Right now" in system and "It is afternoon on Saturday." in system and "62% and charging" in system
    assert "camera is on" in system and "last spoke" not in system


def test_the_block_names_the_next_reminder_and_the_camera_state(tmp_path):
    brain = make(tmp_path)
    brain.reminders.add("submit the form", datetime(2026, 12, 12, 9, 0, tzinfo=IST))
    brain.vision.set_camera(False)
    text = block(brain)
    assert 'next reminder is "submit the form", set to ring on Saturday, 12 December 2026 at 9:00 AM' in text and "camera is off" in text


def test_late_at_night_replies_are_asked_to_be_quiet_and_short():
    text = block(make(moment=Moment(NIGHT)))
    assert "quiet hours" in text and "short" in text and "afternoon" not in text


def test_quiet_hours_off_means_no_quiet_instruction(monkeypatch):
    monkeypatch.setenv("SEALOS_QUIET_HOURS", "off")
    assert "quiet hours" not in block(make(moment=Moment(NIGHT)))


@pytest.mark.parametrize("hours, expected", [(2, None), (7, "7 hours"), (30, "30 hours"), (24 * 5, "5 days")])
def test_welcome_back_after_a_long_gap(hours, expected):
    brain = make()
    text = block(brain, last_spoke=DAY - timedelta(hours=hours))
    if expected is None:
        assert "welcome back" not in text
    else:
        assert f"last spoke to you {expected} ago" in text and "welcome back" in text


def test_the_gap_comes_from_the_saved_history():
    prompts, saved = [], []
    brain = make(prompts=prompts)
    brain.history_loader = lambda: [{"role": "user", "content": "hi", "at": (DAY - timedelta(days=3)).isoformat()},
                                    {"role": "assistant", "content": "hello", "at": (DAY - timedelta(days=3)).isoformat()}]
    brain.respond("good afternoon")
    assert "last spoke to you 3 days ago" in prompts[-1][0]["content"]


def test_a_failing_situation_block_never_stops_an_answer():
    brain = make()
    brain.battery_reader = lambda: 1 / 0
    assert brain.respond("tell me a joke about cats").text == "Fine."


def test_building_the_block_calls_no_model_and_no_thread(monkeypatch):
    import threading
    before = threading.active_count()
    brain = make(battery=(50, False))
    calls = []
    brain.generator = lambda prompt: calls.append(1) or "x"
    for _ in range(3):
        block(brain)
        brain.proactive_lines()
    assert calls == [] and threading.active_count() == before


# ------------------------------------------------------------------------------ the loops use it

def test_text_mode_prints_proactive_lines_before_the_answer(monkeypatch, capsys, isolated_sealos):
    import app
    from llm.ollama_client import HealthReport
    brain = make(battery=(9, False))
    inputs = iter(["tell me a joke about cats", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    app.main(brain_factory=lambda: brain, health_check=lambda _s: HealthReport("ok", "ok", "h", "m"))
    out = capsys.readouterr().out
    assert out.index("Heads up, the battery is at 9%") < out.index("Seal: Fine.")


def test_voice_mode_speaks_proactive_lines_before_the_answer():
    from voice.session import VoiceSession
    from voice.speak import SpeechQueue

    class Speaker:
        name = "fake"

        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    brain, speaker = make(battery=(9, False)), Speaker()
    session = VoiceSession(brain, lambda: None, None, SpeechQueue(speaker), show=lambda text: None)
    session.answer("tell me a joke about cats")
    session.speech.wait()
    assert speaker.said[0].startswith("Heads up, the battery") and "Fine." in " ".join(speaker.said)
