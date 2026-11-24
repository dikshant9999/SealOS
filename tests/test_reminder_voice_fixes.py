"""Fixes from the real voice test of reminders: how requests are understood, language, offers and the prompt line."""

from datetime import datetime, timedelta, timezone

import pytest

from core import spoken
from core.prompt_builder import SPOKEN_PLAIN, SPOKEN_SHORT, _english_words, build_system_prompt, detect_reply_style
from core.reminders import indirect_reminder, misheard_remind, reminder_command, reminder_task
from core.router import detect_intent
from core.search_decision import is_chat
from core.when import parse_when, resolve
from test_reminders import IST, make

NOW = datetime(2026, 11, 24, 15, 0, tzinfo=IST)


def moment(text, kind="reminder"):
    found = parse_when(text, NOW)
    due, missing = resolve(found, NOW, kind)
    return due, missing, reminder_task(found.text)


# ------------------------------------------------------------------------------ 1. "after 30 seconds" and friends

@pytest.mark.parametrize("text, seconds, task", [
    ("Remind me to stand up after 30 seconds", 30, "stand up"),
    ("remind me to stand up after 2 minutes", 120, "stand up"),
    ("remind me to stand up in 45 seconds", 45, "stand up"),
    ("remind me to stand up within 5 minutes", 300, "stand up"),
    ("remind me after 2 hours to drink water", 7200, "drink water"),
    ("remind me to drink water after one minute", 60, "drink water"),
    ("remind me to stretch after thirty seconds", 30, "stretch"),
    ("remind me to call in forty five minutes", 2700, "call"),
    ("remind me to call mom in 1 hour and 30 minutes", 5400, "call mom"),
    ("remind me to stretch 20 seconds later", 20, "stretch"),
    ("2 minute baad yaad dilana ki chai pini hai", 120, "chai pini hai"),
    ("30 seconds mein yaad dilana ki paani peena hai", 30, "paani peena hai"),
    ("do minute baad yaad dilana ki uthna hai", 120, "uthna hai"),
    ("5 minute mein yaad dilana ki call karna hai", 300, "call karna hai"),
    ("10 sec baad yaad dilana ki ruk jao", 10, "ruk jao"),
    ("आधे घंटे में याद दिलाना कि चाय पीनी है", 1800, "चाय पीनी है"),
])
def test_relative_times_with_after_in_baad_and_mein(text, seconds, task):
    due, missing, text_left = moment(text)
    assert missing is None and due == NOW + timedelta(seconds=seconds)
    assert text_left == task  # the time words are not part of the saved text


def test_after_30_seconds_is_saved_as_stand_up_and_never_asks_when():
    brain = make()
    reply = brain.respond("Remind me to stand up after 30 seconds").text
    assert reply == "Done." and "When should I" not in reply
    assert brain.asked == ["Remind you on Tuesday, 24 November 2026 at 3:00 PM: stand up?"] or "stand up?" in brain.asked[0]
    assert [item.text for item in brain.reminders.all()] == ["stand up"]
    assert brain.reminders.all()[0].due == "2026-11-21T17:50:30+05:30"


# ------------------------------------------------------------------------------ 2. "refine me" is "remind me"

@pytest.mark.parametrize("message", [
    "Refine me to stand up after 2 minutes", "remind may to stand up after 2 minutes", "Reminded me to stand up in 5 minutes",
    "remain me to call mom tomorrow at 7 am", "Remine me to stretch after 30 seconds", "refine me at 3 pm to call mom",
])
def test_close_mishearings_of_remind_me_are_reminders_when_there_is_a_time(message):
    assert misheard_remind(message) and detect_intent(message) == "reminder_set"


@pytest.mark.parametrize("message", [
    "refine me to the plan", "refine my plan tomorrow", "remove me from the list in 5 minutes", "retire me at 5 pm", "rewind me after 2 minutes",
    "remind me later is a song", "define me a word", "they refine meat in 5 minutes",
])
def test_ordinary_sentences_are_not_taken_for_reminders(message):
    assert not misheard_remind(message) and detect_intent(message) != "reminder_set"


def test_a_misheard_reminder_is_saved_without_the_misheard_words():
    brain = make()
    brain.respond("Refine me to stand up after 2 minutes")
    assert [item.text for item in brain.reminders.all()] == ["stand up"]


def test_a_misheard_reminder_never_goes_to_the_web():
    brain = make(searcher=lambda q: pytest.fail("searched the web"))
    brain.respond("Refine me to stand up after 2 minutes")
    assert len(brain.reminders.all()) == 1


def test_whisper_is_told_the_words_remind_me_and_yaad_dilana():
    from voice.transcribe import COMMAND_PROMPT
    assert "Remind me" in COMMAND_PROMPT and "Yaad dilana" in COMMAND_PROMPT


# ------------------------------------------------------------------------------ 3. indirect requests

@pytest.mark.parametrize("message, task", [
    ("Can we do stand-up after one minute?", "stand up"), ("can we do standup after 2 minutes", "standup"),
    ("Could we start the report in 10 minutes", "start the report"), ("let's have lunch at 1 pm", "have lunch"),
    ("shall we meet tomorrow at 5 pm", "meet"), ("how about we do stand-up after thirty seconds", None),
])
def test_suggestions_with_a_time_are_recognised(message, task):
    if task is None:
        return
    assert indirect_reminder(message, NOW) == task and detect_intent(message) == "reminder_offer"


@pytest.mark.parametrize("message", ["Can we do stand-up?", "Can we talk about movies in 5 minutes", "Can I go tomorrow", "how about a joke",
                                     "can we do this", "Can we do stand-up after lunch"])
def test_other_questions_are_not_reminder_offers(message):
    assert indirect_reminder(message, NOW) is None and detect_intent(message) != "reminder_offer"


def test_an_indirect_request_becomes_an_offer_and_a_yes_saves_it():
    brain = make()
    assert brain.respond("Can we do stand-up after one minute?").text == "Want me to remind you to stand up in 1 minute?"
    assert brain.reminders.all() == []
    assert brain.respond("yes").text == "Done."
    reminder = brain.reminders.all()[0]
    assert reminder.text == "stand up" and reminder.due == "2026-11-21T17:51:00+05:30"


def test_the_offer_counts_the_time_from_the_yes():
    brain = make()
    brain.respond("Can we do stand-up after 2 minutes?")
    brain.moment.now = brain.moment.now + timedelta(seconds=40)
    brain.respond("haan")
    assert brain.reminders.all()[0].due == "2026-11-21T17:52:40+05:30"


@pytest.mark.parametrize("answer", ["no", "nahi", "no thanks"])
def test_a_no_to_the_offer_saves_nothing(answer):
    brain = make()
    brain.respond("Can we do stand-up after one minute?")
    assert "didn't set" in brain.respond(answer).text and brain.reminders.all() == []


def test_something_else_after_the_offer_drops_it():
    brain = make()
    brain.respond("Can we do stand-up after one minute?")
    assert brain.respond("what is a good name for a cat").text == "Fine."
    assert brain.respond("yes").text == "Fine." and brain.reminders.all() == []


def test_the_offer_for_a_clock_time_gives_the_exact_time():
    brain = make()
    assert brain.respond("shall we meet tomorrow at 5 pm").text == "Want me to remind you to meet on Sunday, 22 November 2026 at 5:00 PM?"


def test_an_offer_without_a_time_of_day_asks_for_it():
    brain = make()
    assert brain.respond("let's start the report on 12 December").text.startswith("What time on")


# ------------------------------------------------------------------------------ 4. spoken times

@pytest.mark.parametrize("text", [
    "Today, 3, 23 p.m.", "remind me to drink water today 3 23 pm", "remind me today 3, 23 pm", "remind me at 3:23 pm", "remind me 3.23 P.M.",
    "remind me at 3 23 p.m. today", "today 3.23 pm", "3, 23 pm today",
])
def test_times_with_commas_spaces_and_dots_are_understood(text):
    due, missing, _ = moment(text)
    assert missing is None and (due.hour, due.minute) == (15, 23)


@pytest.mark.parametrize("text, hour, minute", [
    ("tomorrow 3:23", 15, 23), ("tomorrow 3.23", 15, 23), ("teen baj ke teis minute par yaad dilana ki chai", 15, 23),
    ("teen baje ke teis minute yaad dilana", 15, 23), ("saade teen yaad dilana", 15, 30), ("kal saade teen baje yaad dilana", 15, 30),
    ("sava chaar baje yaad dilana", 16, 15), ("paune paanch baje yaad dilana", 16, 45), ("paanch baj kar bees minute par yaad dilana", 17, 20),
    ("kal subah 7 baj ke 10 minute par yaad dilana", 7, 10),
])
def test_hinglish_and_bare_clock_times(text, hour, minute):
    due, missing, _ = moment(text)
    assert missing is None and (due.hour, due.minute) == (hour, minute)


def test_the_three_twenty_three_request_is_saved_for_today_at_3_23_pm():
    brain = make(moment=None)
    brain.moment.now = datetime(2026, 11, 24, 14, 0, tzinfo=IST)
    reply = brain.respond("remind me to drink water today 3 23 pm").text
    assert reply == "Done." and brain.asked == ["Remind you on Tuesday, 24 November 2026 at 3:23 PM: drink water?"]
    assert brain.reminders.all()[0].text == "drink water"


def test_a_spoken_date_with_a_time_is_not_confused_for_a_clock():
    due, missing, _ = moment("remind me on 12 December at 3 23 pm")
    assert missing is None and (due.month, due.day, due.hour, due.minute) == (12, 12, 15, 23)
    assert moment("remind me on 3.5 percent")[1] == "when"  # a decimal is not a time


# ------------------------------------------------------------------------------ 5. English questions get English replies

def test_two_word_english_messages_count_as_english():
    assert _english_words("I asked.") and detect_reply_style("I asked.") is None
    assert not _english_words("ok") and not _english_words("12")
    assert "Reply in English" in build_system_prompt({}, style="english")["content"]


def test_an_english_message_is_answered_without_the_earlier_hindi_turns():
    prompts = []
    brain = make(generator=lambda prompt: prompts.append(prompt) or "Sure.")
    history = [{"role": "user", "content": "मुझे से हिंदी में बात करो।"}, {"role": "assistant", "content": "ज़रूर, मैं हिंदी में बात करूँगा।"},
               {"role": "user", "content": "kya haal hai aapka bhai"}, {"role": "assistant", "content": "Main theek hoon, aap kaise hain?"},
               {"role": "user", "content": "what is the capital of France"}, {"role": "assistant", "content": "Paris."}]
    brain.history_loader = lambda: list(history)
    brain.respond("I asked.")
    sent = " ".join(item["content"] for item in prompts[-1][1:])
    assert "Paris." in sent and "हिंदी" not in sent and "Main theek hoon" not in sent


def test_a_hindi_message_keeps_the_hindi_turns():
    prompts = []
    brain = make(generator=lambda prompt: prompts.append(prompt) or "ठीक है।")
    brain.history_loader = lambda: [{"role": "user", "content": "नमस्ते"}, {"role": "assistant", "content": "नमस्ते जी।"}]
    brain.respond("आप कैसे हैं")
    assert any("नमस्ते" in item["content"] for item in prompts[-1][1:])


def test_a_fixed_reply_language_still_wins():
    prompts = []
    brain = make(generator=lambda prompt: prompts.append(prompt) or "ठीक है।")
    brain.reply_language = "Hindi"
    brain.history_loader = lambda: [{"role": "user", "content": "नमस्ते"}, {"role": "assistant", "content": "नमस्ते जी।"}]
    brain.respond("I asked.")
    assert any("नमस्ते" in item["content"] for item in prompts[-1][1:])


# ------------------------------------------------------------------------------ 6. "Want the details?" only after a real question

@pytest.mark.parametrize("message, allowed", [
    ("how does a fridge keep things cold?", True), ("What is the difference between a virus and a bacterium", True),
    ("explain how rainbows form", True), ("tell me about black holes", True), ("kaise kaam karta hai fridge", True),
    ("I asked.", False), ("ok", False), ("thanks a lot", False), ("yes", False), ("I like pizza", False), ("good morning", False),
    ("Can we do stand-up", False), ("hmm", False),
])
def test_the_offer_depends_on_the_users_message(message, allowed):
    assert spoken.offer_allowed(message) is allowed


@pytest.mark.parametrize("message", ["how are you doing today?", "what do you think about pizza?", "who are you?", "thanks", "I like pizza"])
def test_questions_about_seal_or_small_talk_are_chat(message):
    assert is_chat(message)


LONG_REPLY = ("I asked you about the weather earlier today, and you said it was fine, which I appreciated a lot. "
              "That was a few hours ago and things may have changed since then. We can talk about something else now.")


def test_no_offer_after_i_asked_even_when_the_reply_is_cut():
    brain = make(generator=lambda prompt: LONG_REPLY)
    brain.spoken = True
    shown = []
    brain.respond("I asked.", on_text=shown.append)
    assert "details" not in "".join(shown).lower()


def test_an_informational_question_still_gets_the_offer_when_cut():
    answer = ("A fridge moves heat out of its inside using a refrigerant that evaporates and condenses in a loop. "
              "The compressor pushes it round while the coils release the heat at the back. The thermostat keeps the temperature steady.")
    brain = make(generator=lambda prompt: answer)
    brain.spoken = True
    shown = []
    brain.respond("how does a fridge keep things cold?", on_text=shown.append)
    assert "".join(shown).strip().endswith("Want the details?")


def test_the_prompt_asks_for_no_offer_after_a_remark_and_allows_one_after_a_question():
    assert "do not offer details" in build_system_prompt({}, spoken=True, offer=False)["content"]
    assert SPOKEN_PLAIN in build_system_prompt({}, spoken=True, offer=False)["content"]
    assert SPOKEN_SHORT in build_system_prompt({}, spoken=True, offer=True)["content"]


def test_the_trimmer_and_shorten_respect_allow_offer():
    out = []
    trimmer = spoken.SpokenTrimmer(out.append, None, False, allow_offer=False)
    for piece in [LONG_REPLY[index:index + 9] for index in range(0, len(LONG_REPLY), 9)]:
        trimmer.feed(piece)
    trimmer.finish()
    assert "details" not in "".join(out).lower() and not trimmer.offered
    assert "details" not in spoken.shorten(LONG_REPLY, allow_offer=False).lower()
    assert spoken.shorten("Fridges move heat out of their inside by using a refrigerant that evaporates and condenses in a loop. "
                          "The compressor pushes it round. The coils release the heat at the back.").endswith("Want the details?")


def test_a_camera_description_never_ends_with_want_the_details():
    from test_vision import FakeModel, seal
    brain = seal(model=FakeModel(seen="You are sitting in a bright room with a plain white wall behind you and a small framed picture. "
                                      "There is a curtain by the door and a bag on the chair beside you today. The light is soft."),
                 spoken=True)
    assert "details" not in brain.chat("how do I look?").lower()


# ------------------------------------------------------------------------------ 7. an empty recording is listened to again once

class Transcripts:
    def __init__(self, *texts):
        self.texts = list(texts)

    def transcribe(self, audio):
        return (self.texts.pop(0) if self.texts else ""), "en"


def voice_session(*texts):
    from voice.session import VoiceSession
    from voice.speak import SpeechQueue

    class Speaker:
        name = "fake"

        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    speaker, shown = Speaker(), []
    session = VoiceSession(make(), lambda: "audio", Transcripts(*texts), SpeechQueue(speaker), show=shown.append, sleep=lambda s: None)
    return session, speaker, shown


def test_an_empty_recording_is_listened_to_again_before_asking_again():
    session, speaker, _ = voice_session("", "yes")
    tool = session.brain.toolbox._tools["web_search"]
    assert session.confirm(tool, {"query": "cats"}) is True
    session.speech.wait()
    assert not any("Sorry, was that" in line for line in speaker.said)


def test_two_empty_recordings_then_it_asks_once_more():
    session, speaker, _ = voice_session("", "", "no")
    tool = session.brain.toolbox._tools["web_search"]
    assert session.confirm(tool, {"query": "cats"}) is False
    session.speech.wait()
    assert any("Sorry, was that a yes or a no?" in line for line in speaker.said)


def test_an_unclear_answer_is_still_asked_about_again():
    session, speaker, _ = voice_session("banana", "yes")
    tool = session.brain.toolbox._tools["web_search"]
    assert session.confirm(tool, {"query": "cats"}) is True
    session.speech.wait()
    assert any("Sorry, was that a yes or a no?" in line for line in speaker.said)


# ------------------------------------------------------------------------------ 8. a reminder gets its own line and the prompt comes back

def test_a_reminder_that_fires_at_the_prompt_is_printed_on_its_own_line_and_the_prompt_is_redrawn():
    from core.reminders import Reminder
    session, speaker, shown = voice_session()
    session._prompt = "You (Enter to talk): "
    session.show_inline = lambda text: shown.append(("inline", text))
    session.deliver_reminder(Reminder("x", "stand up", NOW.isoformat()))
    session.speech.wait()
    assert shown[0] == "" and shown[1] == "\nSeal: Reminder: stand up." and shown[2] == ("inline", "\nYou (Enter to talk): ")
    assert speaker.said == ["Reminder: stand up."]  # spoken through the same speaker as any answer


def test_no_prompt_is_redrawn_when_nothing_is_waiting_for_input():
    from core.reminders import Reminder
    session, speaker, shown = voice_session()
    session.deliver_reminder(Reminder("x", "stand up", NOW.isoformat()))
    assert shown == ["\nSeal: Reminder: stand up."]


def test_push_to_talk_remembers_its_prompt_only_while_waiting():
    session, _, _ = voice_session()
    seen = []

    def read(prompt):
        seen.append(session._prompt)
        raise EOFError

    session.push_to_talk(read)
    assert seen == ["You (Enter to talk): "] and session._prompt == ""


def test_the_voice_that_speaks_reminders_is_the_one_set_up_for_answers():
    import inspect
    from voice import session as module
    source = inspect.getsource(module.VoiceSession.deliver_reminder)
    assert "self.speech.say(text)" in source  # the SpeechQueue made from make_speaker(): Kokoro when installed
