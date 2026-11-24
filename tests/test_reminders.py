"""Phase 8.1: reminders and alarms in English, Hinglish and Hindi: understanding, storing, firing, listing, moving, deleting."""

from datetime import datetime, time, timedelta, timezone

import pytest

from commands.time_tools import SystemClock
from core.brain import Brain
from core.reminders import ReminderStore, reminder_command, reminder_followup, reminder_task
from core.router import detect_intent
from core.scheduler import ReminderScheduler
from core.when import advance, clock_text, describe, parse_clock_setting, parse_when, resolve

IST = timezone(timedelta(hours=5, minutes=30), "IST")
NOW = datetime(2026, 11, 21, 17, 50, tzinfo=IST)  # a Saturday evening


def when(text, now=NOW, kind="reminder"):
    found = parse_when(text, now)
    return resolve(found, now, kind), found


class Moment:
    """A clock that is moved by hand."""

    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


def make(tmp_path=None, *, answers=None, confirm=True, moment=None, store=None, generator=None, **options):
    moment = moment or Moment()
    clock = SystemClock(None, now_provider=moment)
    asked = []

    def ask(tool, arguments):
        asked.append(arguments.get("question"))
        return answers.pop(0) if answers else True

    brain = Brain(generator=generator or (lambda prompt: "Fine."), extractor=lambda m: {"memories": []}, history_loader=lambda: [],
                  history_saver=lambda h: None, memory_loader=lambda: {}, memory_saver=lambda *a, **k: [], clock=clock,
                  confirm=ask if confirm else None, reminders=store or ReminderStore(tmp_path / "r.json" if tmp_path else None, clock),
                  battery_reader=lambda: None, **options)
    brain.asked = asked
    brain.moment = moment
    return brain


# ------------------------------------------------------------------------------ understanding when

@pytest.mark.parametrize("text, due", [
    ("remind me tomorrow at 7 am to call mom", datetime(2026, 11, 22, 7, 0, tzinfo=IST)),
    ("remind me in 2 hours to drink water", datetime(2026, 11, 21, 19, 50, tzinfo=IST)),
    ("remind me in 1 minute to stand up", datetime(2026, 11, 21, 17, 51, tzinfo=IST)),
    ("remind me in an hour to stretch", datetime(2026, 11, 21, 18, 50, tzinfo=IST)),
    ("remind me in half an hour to check the oven", datetime(2026, 11, 21, 18, 20, tzinfo=IST)),
    ("remind me at 6pm to call mom", datetime(2026, 11, 21, 18, 0, tzinfo=IST)),
    ("remind me on Friday at 5 pm to pay rent", datetime(2026, 11, 27, 17, 0, tzinfo=IST)),
    ("remind me on 12/12 at 8 pm to pay", datetime(2026, 12, 12, 20, 0, tzinfo=IST)),
    ("remind me on 12 December at 9:30 am to submit the form", datetime(2026, 12, 12, 9, 30, tzinfo=IST)),
    ("remind me on 5th January 2027 at 10 am", datetime(2027, 1, 5, 10, 0, tzinfo=IST)),
    ("remind me tonight at 10 to sleep", datetime(2026, 11, 21, 22, 0, tzinfo=IST)),
    ("remind me at 7 to eat", datetime(2026, 11, 21, 19, 0, tzinfo=IST)),  # the next 7 is 7 pm, not tomorrow's 7 am
    ("remind me at 5 in the morning to run", datetime(2026, 11, 22, 5, 0, tzinfo=IST)),
    ("wake me up at 6:30 am tomorrow", datetime(2026, 11, 22, 6, 30, tzinfo=IST)),
    ("remind me day after tomorrow at 3 pm", datetime(2026, 11, 23, 15, 0, tzinfo=IST)),
    ("remind me at 19:15 to go", datetime(2026, 11, 21, 19, 15, tzinfo=IST)),
])
def test_english_times(text, due):
    assert when(text)[0] == (due, None)


@pytest.mark.parametrize("text, due", [
    ("kal subah 7 baje yaad dilana ki gym jaana hai", datetime(2026, 11, 22, 7, 0, tzinfo=IST)),
    ("aaj raat 9 baje yaad dilana", datetime(2026, 11, 21, 21, 0, tzinfo=IST)),
    ("10 minute mein yaad dilana ki chai pina hai", datetime(2026, 11, 21, 18, 0, tzinfo=IST)),
    ("2 ghante mein yaad dilana", datetime(2026, 11, 21, 19, 50, tzinfo=IST)),
    ("kal shaam 5 baje yaad dilana", datetime(2026, 11, 22, 17, 0, tzinfo=IST)),
    ("parso subah 8 baje yaad dilana", datetime(2026, 11, 23, 8, 0, tzinfo=IST)),
    ("कल सुबह 7 बजे याद दिलाना कि जिम जाना है", datetime(2026, 11, 22, 7, 0, tzinfo=IST)),
    ("आज रात 9 बजे याद दिलाना", datetime(2026, 11, 21, 21, 0, tzinfo=IST)),
    ("12 दिसंबर को सुबह 9 बजे याद दिलाना", datetime(2026, 12, 12, 9, 0, tzinfo=IST)),
    ("आधे घंटे में याद दिलाना", datetime(2026, 11, 21, 18, 20, tzinfo=IST)),
    ("kal saade chhe baje yaad dilana", datetime(2026, 11, 22, 18, 30, tzinfo=IST)),
])
def test_hinglish_and_hindi_times(text, due):
    assert when(text)[0] == (due, None)


@pytest.mark.parametrize("text, missing", [("remind me on 12 December to submit the form", "time"), ("remind me next monday", "time"),
                                           ("remind me tomorrow morning to call mom", "time"), ("remind me to call mom", "when"),
                                           ("12 दिसंबर को याद दिलाना", "time")])
def test_an_unclear_time_is_asked_about(text, missing):
    (due, what), _ = when(text)
    assert due is None and what == missing


@pytest.mark.parametrize("text, repeat, first", [
    ("every day at 9 pm remind me to study", "daily", datetime(2026, 11, 21, 21, 0, tzinfo=IST)),
    ("every weekday at 8:30 am remind me to take the bus", "weekdays", datetime(2026, 11, 23, 8, 30, tzinfo=IST)),
    ("every monday at 10 remind me to write the report", "weekly", datetime(2026, 11, 23, 10, 0, tzinfo=IST)),
    ("roz subah 6 baje yaad dilana", "daily", datetime(2026, 11, 22, 6, 0, tzinfo=IST)),
    ("har somvar 9 baje yaad dilana", "weekly", datetime(2026, 11, 23, 9, 0, tzinfo=IST)),
    ("daily at 7:30 pm remind me to walk", "daily", datetime(2026, 11, 21, 19, 30, tzinfo=IST)),
])
def test_repeating_reminders(text, repeat, first):
    (due, _), found = when(text)
    assert found.repeat == repeat and due == first


def test_repeats_move_on_and_skip_weekends():
    friday = datetime(2026, 11, 27, 8, 30, tzinfo=IST)
    assert advance(friday, "weekdays", friday + timedelta(minutes=1)) == datetime(2026, 11, 30, 8, 30, tzinfo=IST)
    assert advance(friday, "daily", friday + timedelta(minutes=1)) == datetime(2026, 11, 28, 8, 30, tzinfo=IST)
    assert advance(friday, "weekly", friday + timedelta(days=9)) == datetime(2026, 12, 11, 8, 30, tzinfo=IST)
    assert advance(friday, None, friday) is None


def test_alarms_take_the_morning_reading_of_an_hour():
    assert when("wake me up at 6", kind="alarm")[0][0] == datetime(2026, 11, 22, 6, 0, tzinfo=IST)
    assert when("wake me up at 6 pm", kind="alarm")[0][0] == datetime(2026, 11, 21, 18, 0, tzinfo=IST)


@pytest.mark.parametrize("text, task", [
    ("remind me on 12 December to submit the form", "submit the form"),
    ("remind me tomorrow at 7 am to call mom", "call mom"),
    ("remind me in 2 hours to drink water", "drink water"),
    ("every day at 9 pm remind me to study", "study"),
    ("kal subah 7 baje yaad dilana ki gym jaana hai", "gym jaana hai"),
    ("remind me that the rent is due on Friday at 5 pm", "the rent is due"),
])
def test_what_to_remind_about(text, task):
    assert reminder_task(parse_when(text, NOW).text) == task


def test_describe_and_clock_helpers():
    due = datetime(2026, 12, 12, 9, 0, tzinfo=IST)
    assert describe(due, NOW) == "Saturday, 12 December 2026 at 9:00 AM"
    assert "दिसंबर" in describe(due, NOW, "devanagari")
    assert clock_text(datetime(2026, 11, 21, 0, 5, tzinfo=IST)) == "12:05 AM" and clock_text(time(13, 30)) == "1:30 PM"
    assert parse_clock_setting("8:00") == 480 and parse_clock_setting("11 pm") == 1380 and parse_clock_setting("25:00") is None


# ------------------------------------------------------------------------------ recognising requests

@pytest.mark.parametrize("message, intent", [
    ("remind me on 12 December to submit the form", "reminder_set"), ("remind me tomorrow at 7 am to call mom", "reminder_set"),
    ("remind me in 2 hours to drink water", "reminder_set"), ("every day at 9 pm remind me to study", "reminder_set"),
    ("kal subah 7 baje yaad dilana", "reminder_set"), ("कल सुबह 7 बजे याद दिलाना", "reminder_set"), ("wake me up at 6", "reminder_set"),
    ("set an alarm for 7am", "reminder_set"), ("what are my reminders", "reminder_list"), ("what are my reminders?", "reminder_list"),
    ("show my alarms", "reminder_list"), ("do I have any reminders", "reminder_list"), ("mere reminders batao", "reminder_list"),
    ("move the form reminder to Friday", "reminder_change"), ("reschedule my alarm to 7", "reminder_change"),
    ("delete the gym reminder", "reminder_delete"), ("cancel my alarm", "reminder_delete"), ("remind me again in 10 minutes", "reminder_snooze"),
    ("snooze", "reminder_snooze"), ("snooze 5 minutes", "reminder_snooze"),
])
def test_reminder_requests_are_recognised(message, intent):
    assert detect_intent(message) == intent


@pytest.mark.parametrize("message", ["set a timer for 10 minutes", "what time is it", "how long is left", "cancel my timer", "tell me about alarm clocks history",
                                     "I need a reminder of how to cook rice", "what is the time in Tokyo"])
def test_timers_and_other_requests_are_not_reminders(message):
    assert reminder_command(message) is None
    assert detect_intent(message) not in {"reminder_set", "reminder_list", "reminder_delete", "reminder_change", "reminder_snooze"}


def test_followups_only_when_asked_about_the_reminder_in_focus():
    assert reminder_followup("delete it") == "reminder_delete" and reminder_followup("delete the gym one") == "reminder_delete"
    assert reminder_followup("move it to Friday") == "reminder_change"
    assert reminder_followup("tell me a joke") is None
    assert detect_intent("delete it") != "reminder_delete"  # without a reminder in focus it is not a reminder request


# ------------------------------------------------------------------------------ the store

def test_reminders_survive_a_restart(tmp_path):
    first = make(tmp_path)
    first.respond("remind me tomorrow at 7 am to call mom")
    second = make(tmp_path)
    assert [(item.text, item.due) for item in second.reminders.all()] == [("call mom", "2026-11-22T07:00:00+05:30")]


def test_a_broken_reminders_file_is_kept_aside_not_overwritten(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{not json", encoding="utf-8")
    store = ReminderStore(path)
    assert store.all() == [] and (tmp_path / "r.json.broken").exists()


def test_fire_due_finishes_one_off_reminders_and_moves_repeating_ones_on(tmp_path):
    clock = SystemClock(None, now_provider=Moment())
    store = ReminderStore(tmp_path / "r.json", clock)
    store.add("once", NOW + timedelta(minutes=1))
    store.add("daily", NOW + timedelta(minutes=1), repeat="daily")
    store.add("later", NOW + timedelta(hours=3))
    assert store.fire_due(NOW) == []
    fired = store.fire_due(NOW + timedelta(minutes=2))
    assert sorted(item.text for item in fired) == ["daily", "once"]
    assert sorted(item.text for item in store.all()) == ["daily", "later"]
    assert store.get(next(item.id for item in store.all() if item.text == "daily")).due_at == NOW + timedelta(days=1, minutes=1)
    assert [item["text"] for item in store.recent()] == ["once", "daily"] or sorted(item["text"] for item in store.recent()) == ["daily", "once"]


# ------------------------------------------------------------------------------ the conversation

def test_a_reminder_is_confirmed_with_the_exact_date_and_time_before_it_is_saved():
    brain = make()
    reply = brain.respond("remind me tomorrow at 7 am to call mom")
    assert brain.asked == ["Remind you on Sunday, 22 November 2026 at 7:00 AM: call mom?"]
    assert reply.text == "Done." and [item.text for item in brain.reminders.all()] == ["call mom"]


def test_saying_no_saves_nothing():
    brain = make(answers=[False])
    assert "didn't set" in brain.respond("remind me tomorrow at 7 am to call mom").text and brain.reminders.all() == []


def test_without_a_way_to_ask_it_saves_and_says_what_it_set():
    brain = make(confirm=False)
    reply = brain.respond("remind me tomorrow at 7 am to call mom").text
    assert "Sunday, 22 November 2026 at 7:00 AM" in reply and "call mom" in reply and len(brain.reminders.all()) == 1


def test_reminder_confirm_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SEALOS_REMINDER_CONFIRM", "false")
    brain = make()
    brain.respond("remind me tomorrow at 7 am to call mom")
    assert brain.asked == [] and len(brain.reminders.all()) == 1


def test_an_unclear_time_asks_what_time_and_suggests_9_am_and_a_time_answers_it():
    brain = make()
    assert brain.respond("remind me on 12 December to submit the form").text == "What time on Saturday, 12 December? I'd suggest 9 am."
    assert brain.reminders.all() == []
    brain.respond("5 pm")
    assert brain.asked == ["Remind you on Saturday, 12 December 2026 at 5:00 PM: submit the form?"]
    assert brain.reminders.all()[0].due == "2026-12-12T17:00:00+05:30"


@pytest.mark.parametrize("answer, due", [("yes", "09:00"), ("haan", "09:00"), ("9", "09:00"), ("nine am", "09:00"), ("at 8 pm", "20:00"), ("ok", "09:00")])
def test_answers_to_what_time(answer, due):
    brain = make()
    brain.respond("remind me on 12 December to submit the form")
    brain.respond(answer)
    assert brain.reminders.all()[0].due.split("T")[1][:5] == due


def test_an_unrelated_message_drops_the_question_and_is_answered_normally():
    brain = make()
    brain.respond("remind me on 12 December to submit the form")
    assert brain.respond("tell me a joke please").text == "Fine."
    assert brain.reminders.all() == [] and brain.reminder_flow.pending is None


def test_a_reminder_without_any_time_asks_when():
    brain = make()
    assert brain.respond("remind me to call mom").text.startswith("When should I remind you?")


def test_hinglish_reminder_is_confirmed_and_fires_in_hinglish():
    brain = make()
    brain.respond("kal subah 7 baje yaad dilana ki gym jaana hai")
    reminder = brain.reminders.all()[0]
    assert reminder.text == "gym jaana hai" and reminder.style == "hinglish"
    assert brain.reminder_text(reminder) == "Reminder: gym jaana hai."


def test_a_reminder_is_said_back_in_the_second_person():
    brain = make()
    brain.respond("remind me tomorrow at 7 am to call my mom")
    assert brain.reminder_text(brain.reminders.all()[0]) == "Reminder: call your mom."


def test_listing_moving_and_deleting_by_voice():
    brain = make()
    brain.respond("remind me on 12 December at 9 am to submit the form")
    brain.respond("kal subah 7 baje yaad dilana ki gym jaana hai")
    listing = brain.respond("what are my reminders?").text
    assert listing.startswith("You have 2 reminders:") and "gym jaana hai" in listing and "submit the form" in listing
    assert brain.respond("move the form reminder to Friday").text == "Moved submit the form to Friday, 27 November 2026 at 9:00 AM."
    assert brain.respond("delete the gym one").text == "Deleted: gym jaana hai."
    assert brain.respond("delete it").text == "Deleted: submit the form."  # the only one left
    assert brain.reminders.all() == []


def test_delete_it_means_the_reminder_just_talked_about():
    brain = make()
    brain.respond("remind me tomorrow at 7 am to call mom")
    assert brain.respond("delete it").text == "Deleted: call mom." and brain.reminders.all() == []


def test_delete_it_without_one_in_focus_is_just_a_message():
    brain = make()
    assert brain.respond("delete it").text == "Fine."


def test_which_one_when_several_match():
    brain = make()
    brain.respond("remind me tomorrow at 7 am to go to the gym")
    brain.respond("remind me tomorrow at 9 am to book the gym class")
    reply = brain.respond("delete the gym reminder").text
    assert reply.startswith("Which one?") and len(brain.reminders.all()) == 2
    assert brain.respond("delete number 2").text.startswith("Deleted:") and len(brain.reminders.all()) == 1


def test_deleting_everything_asks_first():
    brain = make(answers=[True, True, False])
    brain.respond("remind me tomorrow at 7 am to call mom")
    brain.respond("remind me tomorrow at 9 am to study")
    assert "kept" in brain.respond("delete all my reminders").text and len(brain.reminders.all()) == 2


def test_nothing_to_list_or_delete():
    brain = make()
    assert brain.respond("what are my reminders").text == "You don't have any reminders."
    assert brain.respond("delete my reminder").text == "You don't have any reminders."


def test_moving_a_reminder_keeps_its_time_when_only_the_day_changes_and_the_day_when_only_the_time_does():
    brain = make()
    brain.respond("remind me on 12 December at 9 am to submit the form")
    brain.respond("move the form reminder to 8 pm")
    assert brain.reminders.all()[0].due == "2026-12-12T20:00:00+05:30"
    brain.respond("move the form reminder to Friday")
    assert brain.reminders.all()[0].due == "2026-11-27T20:00:00+05:30"


def test_moving_without_saying_to_when_asks():
    brain = make()
    brain.respond("remind me tomorrow at 7 am to call mom")
    assert brain.respond("move the mom reminder").text.startswith("When should I")
    brain.respond("tomorrow at 8 am")
    assert brain.reminders.all()[0].due == "2026-11-22T08:00:00+05:30"


def test_snooze_repeats_the_reminder_that_just_rang(tmp_path):
    brain = make(tmp_path)
    brain.respond("remind me in 1 minute to stand up")
    brain.moment.now = NOW + timedelta(minutes=2)
    fired = brain.reminders.fire_due(brain.moment.now)
    brain.reminder_flow.after_fire(fired)
    reply = brain.respond("remind me again in 10 minutes").text
    assert reply == "Okay, I'll remind you again at 6:02 PM."
    assert [item.text for item in brain.reminders.all()] == ["stand up"]
    assert brain.reminders.all()[0].due == "2026-11-21T18:02:00+05:30"


def test_snooze_works_after_a_restart_from_the_saved_history(tmp_path):
    first = make(tmp_path)
    first.respond("remind me in 1 minute to stand up")
    first.moment.now = NOW + timedelta(minutes=2)
    first.reminders.fire_due(first.moment.now)
    second = make(tmp_path, moment=first.moment)
    assert "again" in second.respond("snooze").text and second.reminders.all()[0].text == "stand up"


def test_snooze_with_nothing_to_repeat():
    assert "don't have a reminder to repeat" in make().respond("snooze").text


def test_alarms_use_the_same_system():
    brain = make()
    brain.respond("wake me up at 6")
    alarm = brain.reminders.all()[0]
    assert alarm.kind == "alarm" and alarm.due == "2026-11-22T06:00:00+05:30" and brain.asked == ["Set an alarm for Sunday, 22 November 2026 at 6:00 AM?"]
    assert brain.reminder_text(alarm) == "It's 6:00 AM. Time to wake up!"


def test_the_reminders_tool_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "reminders=block")
    brain = make()
    assert "turned off" in brain.respond("remind me tomorrow at 7 am to call mom").text and brain.reminders.all() == []


def test_the_old_cant_set_reminders_reply_is_gone():
    assert "can't set alarms" not in make().respond("set an alarm for 7am").text


# ------------------------------------------------------------------------------ firing and the scheduler

def test_the_scheduler_fires_a_reminder_when_it_is_due_and_not_before():
    brain = make()
    brain.respond("remind me in 1 minute to stand up")
    said = []
    scheduler = ReminderScheduler(brain.reminders, brain.clock, lambda reminder: said.append(brain.reminder_text(reminder)))
    assert scheduler.tick() == 0 and said == []
    brain.moment.now = NOW + timedelta(seconds=61)
    assert scheduler.tick() == 1 and said == ["Reminder: stand up."]
    assert scheduler.tick() == 0 and brain.reminders.all() == []  # fired once


def test_a_failing_delivery_does_not_stop_the_scheduler():
    brain = make()
    brain.respond("remind me in 1 minute to stand up")
    brain.moment.now = NOW + timedelta(minutes=2)

    def broken(reminder):
        raise RuntimeError("speaker gone")

    assert ReminderScheduler(brain.reminders, brain.clock, broken).tick() == 1


def test_the_scheduler_thread_sleeps_until_the_next_reminder_and_wakes_for_a_new_one():
    import threading
    clock = SystemClock(None)  # the real clock
    store = ReminderStore(None, clock)
    fired = threading.Event()
    scheduler = ReminderScheduler(store, clock, lambda reminder: fired.set(), max_sleep=30)
    assert scheduler.seconds_until_next() == 30  # nothing planned: waits as long as allowed (no polling every few seconds)
    scheduler.start()
    try:
        store.add("soon", datetime.now().astimezone() + timedelta(seconds=0.5))  # wakes the sleeping thread
        assert fired.wait(5)
    finally:
        scheduler.stop()
    assert not scheduler._thread.is_alive()


def test_the_scheduler_never_calls_a_model():
    import inspect
    from core import scheduler as module
    assert "generate" not in inspect.getsource(module) and "ollama" not in inspect.getsource(module).lower()


def test_missed_reminders_are_read_out_at_the_next_start(tmp_path):
    first = make(tmp_path)
    first.respond("remind me tomorrow at 7 am to call mom")
    first.respond("remind me on Sunday at 9 am to study")
    later = Moment(datetime(2026, 11, 22, 10, 0, tzinfo=IST))
    second = make(tmp_path, moment=later)
    lines = second.startup_notes()
    assert len(lines) == 1 and lines[0].startswith("While you were away:") and "call mom" in lines[0] and "study" in lines[0]
    assert second.reminders.all() == [] and second.startup_notes() == []  # said once


def test_a_missed_repeating_reminder_is_reported_and_moves_on(tmp_path):
    first = make(tmp_path)
    first.respond("every day at 9 pm remind me to study")
    second = make(tmp_path, moment=Moment(datetime(2026, 11, 23, 8, 0, tzinfo=IST)))
    assert "study" in second.startup_notes()[0]
    assert second.reminders.all()[0].due == "2026-11-23T21:00:00+05:30"


def test_nothing_is_said_at_start_when_nothing_was_missed(tmp_path):
    first = make(tmp_path)
    first.respond("remind me tomorrow at 7 am to call mom")
    assert make(tmp_path).startup_notes() == []


def test_a_missed_alarm_is_reported_as_an_alarm(tmp_path):
    first = make(tmp_path)
    first.respond("wake me up at 6")
    second = make(tmp_path, moment=Moment(datetime(2026, 11, 22, 9, 0, tzinfo=IST)))
    assert "alarm" in second.startup_notes()[0]


def test_app_prints_a_reminder_and_stops_its_scheduler(capsys, monkeypatch, isolated_sealos):
    import app
    from llm.ollama_client import HealthReport
    brain = make()
    brain.respond("remind me in 1 minute to stand up")
    brain.moment.now = NOW + timedelta(minutes=2)
    inputs = iter(["quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    seen = []
    real = app.start_reminders
    monkeypatch.setattr(app, "start_reminders", lambda b, deliver: seen.append(real(b, deliver)) or seen[-1])
    app.main(brain_factory=lambda: brain, health_check=lambda _s: HealthReport("ok", "ok", "h", "m"))
    assert seen and seen[0] is not None and not seen[0]._thread.is_alive()
    from core.reminders import Reminder
    app.print_reminder(brain)(Reminder("x", "stand up", NOW.isoformat()))
    assert "Reminder: stand up." in capsys.readouterr().out


def test_voice_session_speaks_a_reminder():
    from voice.session import VoiceSession
    from voice.speak import SpeechQueue

    class Speaker:
        name = "fake"

        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    brain, speaker, shown = make(), Speaker(), []
    brain.respond("remind me in 1 minute to stand up")
    session = VoiceSession(brain, lambda: None, None, SpeechQueue(speaker), show=shown.append)
    session.deliver_reminder(brain.reminders.all()[0])
    session.speech.wait()
    assert speaker.said == ["Reminder: stand up."]


# ------------------------------------------------------------------------------ settings

def test_the_new_settings_have_defaults_and_validate(monkeypatch):
    from core.config import ConfigurationError, load_settings
    settings = load_settings()
    assert settings.quiet_hours == (23 * 60, 7 * 60) and settings.morning_checkin is None and settings.reminder_confirm is True
    monkeypatch.setenv("SEALOS_QUIET_HOURS", "22:30-06:15")
    monkeypatch.setenv("SEALOS_MORNING_CHECKIN", "8:00")
    configured = load_settings()
    assert configured.quiet_hours == (22 * 60 + 30, 6 * 60 + 15) and configured.morning_checkin == 480
    monkeypatch.setenv("SEALOS_QUIET_HOURS", "off")
    assert load_settings().quiet_hours is None
    for name, bad in (("SEALOS_QUIET_HOURS", "late"), ("SEALOS_QUIET_HOURS", "08:00-08:00"), ("SEALOS_MORNING_CHECKIN", "soon")):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ConfigurationError):
            load_settings()
        monkeypatch.delenv(name)
