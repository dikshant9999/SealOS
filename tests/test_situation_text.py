"""The reminder text saved from an offer stays true whenever it is read, and dates without a year are read from when they were said."""

from datetime import datetime, timedelta, timezone

import pytest

from core.proactive import situation_text, upcoming_events
from test_situation import DAY, EXAM, IST, Moment, make


def accepted_offer(tmp_path, memory=EXAM, **options):
    brain = make(tmp_path, memory=memory, **options)
    brain.proactive_lines()
    brain.respond("yes")
    return brain


def test_the_offered_reminder_text_does_not_say_tomorrow(tmp_path):
    reminder = accepted_offer(tmp_path).reminders.all()[0]
    assert reminder.text == "exam on Saturday, 12 December"
    assert reminder.due == "2026-12-11T09:00:00+05:30" and reminder.event == "2026-12-12" and reminder.event_what == "exam"


def test_the_event_is_kept_across_a_restart(tmp_path):
    accepted_offer(tmp_path)
    reminder = make(tmp_path).reminders.all()[0]
    assert (reminder.event, reminder.event_what, reminder.source) == ("2026-12-12", "exam", "offer")


def test_the_next_reminder_line_gives_both_dates_and_cannot_be_mixed_up(tmp_path):
    brain = accepted_offer(tmp_path)
    text = situation_text(brain, brain.moment.now, None)
    assert ('next reminder is "exam on Saturday, 12 December", set to ring on Friday, 11 December 2026 at 9:00 AM. '
            "That is when it rings, not when the thing in it happens.") in text
    assert "tomorrow" not in text


def test_the_model_is_given_the_true_text_weeks_early(tmp_path):
    prompts = []
    brain = accepted_offer(tmp_path, prompts=prompts)
    brain.respond("hello again")
    assert "exam is tomorrow" not in prompts[-1][0]["content"] and "exam on Saturday, 12 December" in prompts[-1][0]["content"]


@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 12, 11, 9, 0, tzinfo=IST), "Reminder: your exam is tomorrow."),
    (datetime(2026, 12, 12, 8, 0, tzinfo=IST), "Reminder: your exam is today."),
    (datetime(2026, 12, 11, 19, 0, tzinfo=IST), "Reminder: your exam is tomorrow."),
    (datetime(2026, 12, 9, 9, 0, tzinfo=IST), "Reminder: your exam is on Saturday, 12 December."),
])
def test_it_says_tomorrow_only_when_tomorrow_is_true_at_fire_time(tmp_path, now, expected):
    brain = accepted_offer(tmp_path)
    reminder = brain.reminders.all()[0]
    brain.moment.now = now
    assert brain.reminder_text(reminder) == expected


def test_the_fire_text_follows_the_language_it_was_offered_in(tmp_path):
    brain = make(tmp_path, memory=EXAM)
    brain.respond("kal subah 7 baje yaad dilana ki gym jaana hai")
    brain.proactive_lines()
    brain.respond("haan")
    offered = [item for item in brain.reminders.all() if item.source == "offer"][0]
    brain.moment.now = datetime(2026, 12, 11, 9, 0, tzinfo=IST)
    assert brain.reminder_text(offered) == "Reminder: aapka exam kal hai."


def test_a_yearless_date_that_has_passed_is_not_offered_again_for_next_year():
    noticed = [{"category": "facts", "key": "exam_date", "value": "12 october", "noticed_at": "2026-10-05T12:31:42+00:00"}]
    assert upcoming_events({}, noticed, DAY) == []


def test_a_yearless_date_is_the_next_one_after_it_was_said():
    noticed = [{"category": "facts", "key": "interview_date", "value": "5 January", "noticed_at": "2026-11-01T10:00:00+00:00"}]
    assert [event.day.isoformat() for event in upcoming_events({}, noticed, DAY)] == ["2027-01-05"]


def test_saved_memories_use_the_time_they_were_saved():
    memory = {"facts": {"exam_date": "12 october"}}
    provenance = {"facts": {"exam_date": [{"saved_at": "2026-10-05T12:30:00+00:00", "source": "user_request"}]}}
    assert upcoming_events(memory, [], DAY, provenance) == []
    assert [event.day.isoformat() for event in upcoming_events({"facts": {"exam_date": "12 December"}}, [], DAY, {})] == ["2026-12-12"]


def test_birthdays_and_anniversaries_come_round_every_year():
    memory = {"personal": {"birthday": "3 February", "anniversary": "1 March"}}
    provenance = {"personal": {"birthday": [{"saved_at": "2025-01-10T00:00:00+00:00"}]}}
    events = upcoming_events(memory, [], DAY, provenance)
    assert [(event.what, event.day.isoformat()) for event in events] == [("birthday", "2027-02-03"), ("anniversary", "2027-03-01")]


def test_a_date_with_its_year_is_used_as_written():
    noticed = [{"category": "facts", "key": "trip_date", "value": "12 October 2026", "noticed_at": "2026-10-05T00:00:00+00:00"}]
    assert upcoming_events({}, noticed, DAY) == []
    noticed[0]["value"] = "12 October 2027"
    assert [event.day.isoformat() for event in upcoming_events({}, noticed, DAY)] == ["2027-10-12"]


def test_the_old_exam_fact_in_the_real_profile_makes_no_offer():
    brain = make(noticed=[{"category": "facts", "key": "exam_date", "value": "12 october", "noticed_at": "2026-10-05T12:31:42+00:00",
                           "message": "my exam is on 12 october"}])
    assert brain.proactive_lines() == []
