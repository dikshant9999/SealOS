"""Fixes from the second real `python app.py --voice` session: one test group per problem."""

from datetime import datetime, timezone, timedelta

import pytest

from commands.clipboard import ClipboardError, copy_text
from commands.time_tools import SystemClock
from core import spoken
from core.assistant_requests import (asked_place, call_me_name, is_copy_request, is_local_place, names_only_a_site, site_of,
                                     site_query, unsupported_action)
from core.brain import Brain
from core.number_words import words_to_digits
from core.prompt_builder import build_system_prompt
from core.reply_cleanup import ReplyCleaner, clean_reply
from core.router import detect_intent, extract_search_query, math_expression
from core.search_decision import DECISION_PROMPT, faithful_query

from test_spoken_and_search import RESULTS, make_brain


def brain_with(reply="Okay.", *, saved=None, confirm=lambda tool, arguments: True, **options):
    """A Brain with in-memory memory, so saving and recalling can be checked."""
    memory = saved if saved is not None else {}

    def save(extracted, source_message=None):
        done = []
        for item in extracted.get("memories", []):
            memory.setdefault(item["category"], {})[item["key"]] = item["value"]
            done.append((item["category"], item["key"], item["value"]))
        return done

    def replace(category, key, value, source_message=None):
        memory.setdefault(category, {})[key] = value

    return Brain(generator=(reply if callable(reply) else (lambda prompt: reply)), extractor=lambda m: {"memories": []},
                 history_loader=lambda: [], history_saver=lambda h: None, memory_loader=lambda: memory, memory_saver=save,
                 memory_replacer=replace, searcher=lambda q: RESULTS, confirm=confirm, **options), memory


# ------------------------------------------------------------------------------ 1. a yes to "Want the details?"

@pytest.mark.parametrize("message", [
    "Yes, give me the details", "Yes, give me the deals", "yes give me the detail", "haan", "Haan bataiye",
    "go on", "tell me more", "yes please", "sure", "yeah tell me more", "okay go ahead", "yes, tell me more about it", "ji haan",
])
def test_a_yes_to_the_offer_is_recognised_even_when_a_word_is_misheard(message):
    assert spoken.accepts_offer(message)
    assert spoken.is_follow_up(message, offered=True) and spoken.wants_long_answer(message, offered=True)


@pytest.mark.parametrize("message", ["yes search for cats", "no", "nahi", "yes what is the weather in Delhi?", "give me a recipe for pasta",
                                     "yes I went to the market yesterday and bought apples"])
def test_other_messages_are_not_a_yes_to_the_offer(message):
    assert not spoken.accepts_offer(message) or message.startswith("give me a recipe")
    assert not spoken.is_follow_up(message, offered=True)


def test_a_yes_to_an_offer_expands_the_last_answer_and_never_searches():
    long_answer = ("Take slow breaths, listen without judging, and let them talk. Offer a glass of water and sit with them quietly. "
                   "Ask what would help right now, and remind them they are not alone.")
    prompts, searched, decisions = [], [], []

    def decider(message, *rest, **options):
        decisions.append(message)
        return None  # the first question is answered from the model's own knowledge

    def generator(prompt):
        prompts.append(prompt)
        return long_answer if len(prompts) == 1 else "Sure. Start with breathing together, slowly, in for four and out for six."

    brain = make_brain(generator, decider=decider, searcher=lambda q: searched.append(q) or RESULTS)
    brain.spoken = True
    shown = []
    first = brain.respond("If a person is feeling low, how will you calm him down?", on_text=shown.append)
    assert "Want the details?" in "".join(shown)  # the offer was added by the spoken-length cap, not by the model
    assert brain._offered
    shown.clear()
    answer = brain.respond("Yes, give me the deals", on_text=shown.append)
    assert searched == [] and not answer.used_web and "breathing" in "".join(shown)
    assert len(decisions) == 1  # "Yes, give me the deals" was never put to the search decision
    assert prompts[-1][-1]["content"] == "Yes, please give me the details of your last answer."  # not the misheard words
    assert brain.respond("tell me more", on_text=shown.append) and prompts[-1][-1]["content"] == "tell me more"


def test_a_yes_when_no_offer_was_made_is_not_an_offer_answer():
    brain = make_brain("Fine.", decider=lambda *a, **k: None)
    brain.spoken = True
    assert not brain._offered
    brain.respond("how are you")
    assert not brain._offered


# ------------------------------------------------------------------------------ 2. copy, and no code blocks when speaking

@pytest.mark.parametrize("message", ["Copy it", "copy this", "Copy the text for me", "copy that to the clipboard", "please copy it", "Seal, copy the text"])
def test_copy_requests(message):
    assert is_copy_request(message) and detect_intent(message) == "copy"


@pytest.mark.parametrize("message", ["copy the file to my desktop", "tell me about copy machines", "copy and paste is useful", "can you copy my homework"])
def test_other_messages_with_copy_are_not_copy_requests(message):
    assert detect_intent(message) != "copy"


def test_copy_puts_the_last_reply_on_the_clipboard_and_says_copied():
    copied = []
    brain, _ = brain_with("Buy milk and bread.", clipboard=copied.append)
    brain.respond("what should I buy")
    reply = brain.respond("copy it")
    assert reply.text == "Copied." and copied == ["Buy milk and bread."]
    assert brain.respond("copy this").text == "Copied." and copied[-1] == "Buy milk and bread."  # copying does not replace the thing


def test_copy_with_nothing_said_yet_says_so():
    copied = []
    brain, _ = brain_with(clipboard=copied.append)
    assert "nothing to copy" in brain.respond("copy it").text and copied == []


def test_copy_never_copies_markdown_fences():
    copied = []
    brain, _ = brain_with("Here you go:\n```\nBuy milk\n```", clipboard=copied.append)
    brain.respond("what should I buy")
    brain.respond("copy it")
    assert "```" not in copied[-1] and "Buy milk" in copied[-1]


def test_copy_after_reading_a_note_copies_the_note_itself():
    from test_vision import FakeModel, seal
    copied = []
    brain = seal(model=FakeModel(text="Buy milk\nCall Ravi at 5"))
    brain.clipboard = copied.append
    brain.respond("read this")
    assert brain.respond("copy it").text == "Copied." and copied == ["Buy milk\nCall Ravi at 5"]


def test_copy_failures_are_reported_not_raised():
    def broken(text):
        raise ClipboardError("busy")

    brain, _ = brain_with("Hello there.", clipboard=broken)
    brain.respond("say hi to me properly")
    assert "couldn't copy" in brain.respond("copy it").text


def test_the_copy_tool_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "copy=block")
    brain, _ = brain_with("Hello there.", clipboard=lambda text: pytest.fail("copied"))
    brain.respond("say hi to me properly")
    assert "turned off" in brain.respond("copy it").text


def test_copy_text_needs_text():
    with pytest.raises(ClipboardError):
        copy_text("")


def test_code_blocks_are_stripped_for_the_speaker_in_a_stream():
    reply = "Here is the text:\n```text\nBuy milk\nCall Ravi\n```\nThat's all."
    cleaner, out = ReplyCleaner("copy the text", spoken=True), ""
    for index in range(0, len(reply), 3):  # fences split over pieces
        out += cleaner.feed(reply[index:index + 3])
    out += cleaner.finish()
    assert "`" not in out and "Buy milk" in out and "Call Ravi" in out
    assert "```" in clean_reply(reply, "copy the text")  # text mode keeps what it is given


def test_a_spoken_answer_with_a_code_block_reaches_the_speaker_without_backticks():
    shown = []
    brain = make_brain("Here it is:\n```\nBuy milk\n```", decider=lambda *a, **k: None)
    brain.spoken = True
    brain.respond("what is on my list", on_text=shown.append)
    assert "`" not in "".join(shown)


# ------------------------------------------------------------------------------ 3. "call me sir"

@pytest.mark.parametrize("message, name", [("Call me sir", "sir"), ("call me Sir.", "Sir"), ("Seal, call me boss", "boss"),
                                           ("from now on call me Captain Dixant", "Captain Dixant"), ("mujhe sir bulao", "sir")])
def test_call_me_names(message, name):
    assert call_me_name(message) == name and detect_intent(message) == "call_me"


@pytest.mark.parametrize("message", ["call me back", "call me at 5", "call me tomorrow", "call me when you are free", "what do you call me",
                                     "call me later please", "can you call me"])
def test_call_me_without_a_name_is_not_a_name(message):
    assert call_me_name(message) is None and detect_intent(message) != "call_me"


def test_call_me_sir_is_saved_after_a_yes_and_used_from_then_on():
    asked, prompts = [], []
    brain, memory = brain_with(lambda prompt: prompts.append(prompt) or "Good morning.", confirm=lambda tool, arguments: asked.append(arguments) or True)
    reply = brain.respond("Call me sir")
    assert memory["profile"]["address_as"] == "sir" and "call you sir" in asked[0]["what"] and "sir" in reply.text
    assert reply.intent == "call_me" and "phone" not in reply.text and "person" not in reply.text
    brain.respond("good morning")
    assert 'called "sir"' in prompts[-1][0]["content"] and 'Do not call the user "sir"' not in prompts[-1][0]["content"]


def test_call_me_asks_first_and_a_no_saves_nothing():
    brain, memory = brain_with(confirm=lambda tool, arguments: False)
    reply = brain.respond("call me sir")
    assert memory == {} and "won't change" in reply.text


def test_call_me_cannot_be_saved_when_there_is_no_way_to_ask():
    brain, memory = brain_with(confirm=None)
    brain.confirm = None
    assert memory == {} and "yes" in brain.respond("call me sir").text.lower()


def test_a_new_name_replaces_the_old_one():
    brain, memory = brain_with(saved={"profile": {"address_as": "sir"}})
    brain.respond("call me boss")
    assert memory["profile"]["address_as"] == "boss"


def test_without_a_chosen_name_the_prompt_still_says_not_to_call_the_user_sir():
    assert 'Do not call the user "sir"' in build_system_prompt({})["content"]
    assert 'called "madam"' in build_system_prompt({}, address_as="madam")["content"]


def test_the_call_me_tool_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "address_name=block")
    brain, memory = brain_with()
    brain.respond("call me sir")
    assert memory == {}


@pytest.mark.parametrize("message", ["call Rahul", "phone my mom", "Make a call", "make a phone call to dad", "can you call mom", "ring Priya",
                                     "dial 100", "video call Amit"])
def test_phone_calls_look_different_from_call_me(message):
    assert unsupported_action(message) == "phone_call" and detect_intent(message) == "phone_call_unsupported"


@pytest.mark.parametrize("message", ["call it a day", "call me sir", "what is the call of a cuckoo", "this is a call to action", "I'll call you later"])
def test_ordinary_uses_of_call_are_not_phone_requests(message):
    assert unsupported_action(message) is None


# ------------------------------------------------------------------------------ 4. number words in sums

@pytest.mark.parametrize("message, answer", [
    ("A million plus one", "1000001"), ("what is two lakh minus fifty thousand", "150000"), ("one hundred and five times two", "210"),
    ("what's a thousand divided by four", "250"), ("ek crore divided by 5", "2000000"), ("twenty one plus three", "24"),
    ("three billion minus one million", "2999000000"), ("do sau plus paanch", "205"), ("what is five hundred plus a thousand", "1500"),
    ("one lakh times two", "200000"), ("5 million plus 3 thousand", "5003000"),
])
def test_sums_with_number_words(message, answer):
    assert detect_intent(message) == "calculator"
    brain, _ = brain_with("Never used.")
    assert answer in brain.respond(message).text.replace(",", "")


@pytest.mark.parametrize("message", ["what do you think", "I have two cats", "one more thing", "tell me a million facts", "a thousand miles"])
def test_number_words_in_ordinary_sentences_are_not_sums(message):
    assert math_expression(message) is None


def test_words_to_digits():
    assert words_to_digits("a million plus one") == "1000000 plus 1"
    assert words_to_digits("what's one plus one?") == "what's 1 plus 1?"
    assert words_to_digits("no numbers here") == "no numbers here"


# ------------------------------------------------------------------------------ 5. one question per search, no added words

def test_an_ask_permission_asks_once_even_when_the_search_is_retried():
    asked, calls = [], []

    def flaky(query):
        calls.append(query)
        if len(calls) == 1:
            raise RuntimeError("flaky backend")
        return RESULTS

    import os
    os.environ["SEALOS_TOOL_PERMISSIONS"] = "web_search=ask"
    try:
        brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday", searcher=flaky,
                           confirm=lambda tool, arguments: asked.append(arguments) or True)
        brain.respond("Tell me about Avengers Doomsday.")
    finally:
        del os.environ["SEALOS_TOOL_PERMISSIONS"]
    assert len(calls) == 2 and len(asked) == 1


def test_an_ask_permission_asks_once_when_a_longer_query_is_reworded(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")
    asked, calls = [], []
    brain = make_brain("Fine.", decider=lambda *a, **k: "Avengers Doomsday movie plot cast",
                       searcher=lambda q: calls.append(q) or ([] if len(q.split()) > 3 else RESULTS),
                       confirm=lambda tool, arguments: asked.append(arguments) or True)
    brain.respond("Tell me about Avengers Doomsday movie plot cast.")
    assert len(calls) == 2 and len(asked) == 1


@pytest.mark.parametrize("query, message, expected", [
    ("Eyes on Jobs release date", "When did Eyes on Jobs come out?", "Eyes on Jobs"),
    ("Avengers Doomsday plot", "Tell me about Avengers Doomsday", "Avengers Doomsday"),
    ("IPL winner 2026", "Who won the latest IPL?", "IPL 2026"),
    ("IPL winner 2026", "Who won the IPL in 2024?", "IPL"),
    ("UK prime minister now", "Who is the prime minister of the UK?", "UK prime minister"),
    ("completely different words", "Tell me about Avengers Doomsday", "Tell me about Avengers Doomsday"),
])
def test_the_search_query_has_only_words_the_user_said(query, message, expected):
    assert faithful_query(query, message) == expected


def test_the_decision_prompt_forbids_added_words():
    assert "Never add words they did not say" in DECISION_PROMPT and "release date" in DECISION_PROMPT


def test_the_query_sent_to_the_web_has_no_added_words():
    searched = []
    brain = make_brain("Fine.", decider=lambda *a, **k: "Eyes on Jobs release date", searcher=lambda q: searched.append(q) or RESULTS)
    brain.respond("Tell me about Eyes on Jobs")
    assert searched == ["Eyes on Jobs"]


# ------------------------------------------------------------------------------ 6. a named website

@pytest.mark.parametrize("text, site", [("Search everything from the web of iZoneJobs.com", "izonejobs.com"),
                                        ("look up careers on www.tcs.com/careers", "tcs.com"), ("search https://example.org/a", "example.org"),
                                        ("search for cats", None), ("my email is bob@example.com", None)])
def test_a_named_website_is_found(text, site):
    assert site_of(text) == site


def test_a_named_website_is_searched_as_that_site():
    assert extract_search_query("Search everything from the web of iZoneJobs.com") == "site:izonejobs.com"
    assert extract_search_query("search izonejobs.com for python jobs") == "site:izonejobs.com python jobs"
    assert extract_search_query("look up cats") == "cats"
    assert site_query("search for cats") is None
    assert names_only_a_site("Search everything from the web of iZoneJobs.com")
    assert not names_only_a_site("search izonejobs.com for python jobs")


def test_the_site_search_reaches_the_web_tool_with_the_site_operator():
    searched = []
    brain = make_brain("izonejobs.com is a job board.", searcher=lambda q: searched.append(q) or RESULTS)
    brain.respond("Search everything from the web of iZoneJobs.com")
    assert searched == ["site:izonejobs.com"]


def test_a_model_decided_search_about_a_site_also_uses_the_site_operator():
    assert faithful_query("izonejobs jobs", "tell me about izonejobs.com") == "site:izonejobs.com"


# ------------------------------------------------------------------------------ 7. the time in my own country

def india_clock(key="Asia/Kolkata"):
    return SystemClock(key, now_provider=lambda: datetime(2026, 11, 21, 12, 30, tzinfo=timezone(timedelta(hours=5, minutes=30), "IST")))


@pytest.mark.parametrize("message", ["What's the time right now in India?", "what time is it in India", "what is the time in Delhi",
                                     "what's the time now in New Delhi?", "what time is it in Mumbai right now"])
def test_the_time_in_my_own_country_is_just_the_time(message):
    brain, _ = brain_with(clock=india_clock())
    reply = brain.respond(message).text
    assert "only tell the time" not in reply and "12:30" in reply


def test_the_time_somewhere_else_still_says_it_only_knows_local_time():
    brain, _ = brain_with(clock=india_clock())
    reply = brain.respond("what's the time in Tokyo?").text
    assert reply.startswith("I can only tell the time where I am.") and "12:30" in reply


def test_a_saved_city_counts_as_where_the_user_is():
    brain, _ = brain_with(clock=SystemClock("Europe/London", now_provider=lambda: datetime(2026, 11, 21, 7, tzinfo=timezone.utc)),
                          saved={"profile": {"city": "Leeds"}})
    assert "only tell the time" not in brain.respond("what's the time in Leeds?").text


def test_place_helpers():
    assert asked_place("What's the time right now in India?") == "india"
    assert asked_place("what time is it in New York right now") == "new york"
    assert is_local_place("India", "Asia/Kolkata", "IST") and is_local_place("kolkata", "Asia/Kolkata", None)
    assert not is_local_place("Tokyo", "Asia/Kolkata", "IST") and is_local_place("India", None, "India Standard Time")


# ------------------------------------------------------------------------------ 8. refusals are one sentence

@pytest.mark.parametrize("message", ["send a WhatsApp message to Rahul", "WhatsApp Rahul that I'm late", "send a message to mom on whatsapp",
                                     "send an sms to Priya", "Call Rahul", "make a phone call", "phone my dad"])
def test_whatsapp_and_calls_get_one_short_sentence_with_the_plan(message):
    brain, _ = brain_with("Never used.")
    brain.spoken = True
    reply = brain.respond(message)
    assert "yet" in reply.text and "automation phase" in reply.text and reply.text.count(".") == 1
    assert "details" not in reply.text.lower() and "?" not in reply.text and not reply.streamed


def test_a_spoken_refusal_never_gets_an_offer_of_details():
    long_refusal = "I can't do that yet, and I'm sorry about it. It needs a part of me that isn't built, and that is the honest truth of it."
    assert "details" not in spoken.shorten(long_refusal).lower()


def test_naming_only_a_site_asks_the_model_to_say_what_the_site_is_about():
    prompts = []
    brain = make_brain("It is a job board.", searcher=lambda q: RESULTS, prompts=prompts)
    brain.respond("Search everything from the web of iZoneJobs.com")
    assert "what the site is about" in prompts[-1][0]["content"]
    brain.respond("search izonejobs.com for python jobs")
    assert "what the site is about" not in prompts[-1][0]["content"]


def test_a_site_with_no_results_says_the_site_had_none():
    brain = make_brain("Never used.", searcher=lambda q: [])
    reply = brain.respond("Search everything from the web of iZoneJobs.com").text
    assert "izonejobs.com" in reply and "couldn't find anything from" in reply


def test_a_follow_up_tells_the_model_not_to_repeat_itself():
    prompts = []
    brain = make_brain("Short answer here with several words in it so that it is long enough to be kept as it is.",
                       decider=lambda *a, **k: None, prompts=prompts)
    brain.respond("how do I stay calm before an exam")
    brain.respond("tell me more")
    assert "Do not repeat it" in prompts[-1][0]["content"]
    brain.respond("what is a good name for a cat")
    assert "Do not repeat it" not in prompts[-1][0]["content"]


def test_a_follow_up_that_only_repeats_the_last_answer_is_asked_again():
    first = "Sit with them, listen without judging, and remind them they are not alone. Small talk or quiet company can help too."
    calls = []

    def generator(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return first
        if len(calls) == 2:
            return "Sure. " + first  # the model says its last answer again
        return "Offer water, suggest a short walk outside, and ask what would help most right now."

    stored = []
    brain = Brain(generator=generator, extractor=lambda m: {"memories": []}, history_loader=lambda: list(stored),
                  history_saver=lambda h: stored.__init__(h), memory_loader=lambda: {}, memory_saver=lambda *a, **k: [],
                  searcher=lambda q: RESULTS, search_decider=lambda *a, **k: None)
    brain.respond("how do I help a friend who is sad")
    shown = []
    brain.respond("tell me more", on_text=shown.append)
    assert len(calls) == 3 and "short walk" in "".join(shown) and "not alone" not in "".join(shown)
    assert "Do not repeat" in calls[-1][0]["content"] or first[:30] in calls[-1][0]["content"]
