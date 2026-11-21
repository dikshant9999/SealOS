"""Voice mode answers in one or two short sentences, and Seal searches the web whenever it cannot be sure it knows."""

import pytest

from core import planner, search_decision, spoken
from core.brain import NO_ONLINE_REPLY, NOT_FOUND_ONLINE_REPLY, NOT_SEARCHED_REPLY, Brain, ChatResult
from core.reply_cleanup import ReplyCleaner, clean_reply
from core.prompt_builder import SPOKEN_LONG, SPOKEN_SHORT, build_prompt, build_system_prompt
from llm import ollama_client
from commands import web_search as web_search_module
from commands.web_search import DDGSException, WebSearchError
from voice.session import VoiceSession

FOUR_PARAGRAPHS = (
    "Avengers: Doomsday is a 2026 film directed by the Russo brothers. It stars Robert Downey Jr. as Doctor Doom.\n\n"
    "The story follows the heroes as they face a threat across the multiverse. Many characters return from earlier films.\n\n"
    "It is the fifth film of the Multiverse Saga, and production began in 2025.\n\n"
    "Marvel plans a release in December 2026, after several delays.")
RESULTS = [{"title": "Avengers: Doomsday", "url": "https://example.com/a", "snippet": "Doctor Doom returns in December 2026."}]


# ---------------------------------------------------------------- the safety net: first two sentences
def test_a_long_reply_is_cut_to_two_sentences_with_an_offer():
    text = spoken.shorten(FOUR_PARAGRAPHS)
    assert text == ("Avengers: Doomsday is a 2026 film directed by the Russo brothers. "
                    "It stars Robert Downey Jr. as Doctor Doom. Want the details?")


def test_three_sentences_when_the_first_two_are_very_short():
    assert spoken.shorten("Yes. Sure. It is on Tuesday. And then there is a lot more to say about it.") \
        == "Yes. Sure. It is on Tuesday."


def test_a_short_reply_is_left_alone():
    with_offer = "The film brings heroes from three universes together against Doctor Doom, played by Robert Downey Jr. Want the details?"
    assert spoken.shorten(with_offer) == with_offer
    assert spoken.shorten("Only one sentence here") == "Only one sentence here"
    assert spoken.shorten("I am fine, thanks. And how are you today?") == "I am fine, thanks. And how are you today?"


NEEDLESS_OFFERS = [
    ("The capital of Australia is Canberra. Want the details?", "The capital of Australia is Canberra."),
    ("The average distance between Earth and the Moon is about 384,400 kilometers. Want the details?",
     "The average distance between Earth and the Moon is about 384,400 kilometers."),
    ("It is 3.5 km away. Would you like more details?", "It is 3.5 km away."),
    ("Canberra. Want the details? It became the capital in 1913 and has grown ever since then.", "Canberra."),
    ("चाँद लगभग 3,84,400 किलोमीटर दूर है। क्या विस्तार से बताऊँ?", "चाँद लगभग 3,84,400 किलोमीटर दूर है।"),
]


@pytest.mark.parametrize("text, kept", NEEDLESS_OFFERS)
def test_an_offer_after_one_short_complete_answer_is_dropped(text, kept):
    assert spoken.shorten(text) == kept


def test_a_long_answer_keeps_its_closing_question():
    text = "It is Canberra. Want more detail on how it was chosen?"
    assert spoken.shorten(text, long_answer=True) == text


@pytest.mark.parametrize("text, kept", [
    ("The price is 3.5 million dollars in total. It rose 2.5 percent. A third one follows. And a fourth.",
     "The price is 3.5 million dollars in total. It rose 2.5 percent."),
    ("Dr. Rao met Mr. Singh in the U.S. last year in a long meeting. They agreed on everything. A third one follows here.",
     "Dr. Rao met Mr. Singh in the U.S. last year in a long meeting. They agreed on everything."),
    ("Ask J. K. Rowling about it, she knows the whole story very well. It sold in 2007. A third one follows. And more.",
     "Ask J. K. Rowling about it, she knows the whole story very well. It sold in 2007."),
    ("The Moon is roughly 384,400 km away, i.e. about thirty Earths across. It orbits every 27.3 days. A third. A fourth.",
     "The Moon is roughly 384,400 km away, i.e. about thirty Earths across. It orbits every 27.3 days."),
])
def test_it_never_cuts_inside_a_number_or_an_abbreviation(text, kept):
    cut = spoken.shorten(text)
    assert cut.startswith(kept) and "A third" not in cut and cut in {kept, kept + " Want the details?"}


def test_hindi_sentences_end_at_the_danda():
    text = ("पृथ्वी हमारा घर है और यह सूर्य के चारों ओर घूमती है। इसका एक ही प्राकृतिक उपग्रह है जिसे हम चाँद कहते हैं। "
            "चाँद पृथ्वी से लगभग साढ़े तीन लाख किलोमीटर दूर है। और भी बहुत कुछ है।")
    cut = spoken.shorten(text, "devanagari")
    assert cut.endswith("चाँद कहते हैं। " + spoken.OFFER_HINDI) and "साढ़े तीन" not in cut


def test_small_talk_gets_no_offer_tacked_on():
    assert spoken.shorten("मैं बिल्कुल ठीक हूँ, आपका शुक्रिया। आपसे बात करना मुझे अच्छा लगता है। और क्या हाल है। कुछ और भी।",
                          "devanagari") == "मैं बिल्कुल ठीक हूँ, आपका शुक्रिया। आपसे बात करना मुझे अच्छा लगता है।"


def test_a_reply_that_already_offers_more_gets_no_second_offer():
    text = ("It is a film from 2026 with a very big cast of heroes from three different universes. Want the details? "
            "And then some more text follows.")
    assert spoken.shorten(text) == "It is a film from 2026 with a very big cast of heroes from three different universes. Want the details?"


def test_a_long_answer_is_only_kept_within_about_120_words():
    sentence = "This is one more sentence of about ten words long. "
    cut = spoken.shorten(sentence * 20, long_answer=True)
    assert 100 <= len(cut.split()) <= spoken.LONG_WORDS and cut.endswith("long.")
    assert spoken.shorten(sentence * 5, long_answer=True) == (sentence * 5)


# ---------------------------------------------------------------- the same net on a stream
def stream_through(text: str, size: int, style=None, long_answer=False):
    out = []
    trimmer = spoken.SpokenTrimmer(out.append, style, long_answer)
    consumed = 0
    for start in range(0, len(text), size):
        trimmer.feed(text[start:start + size])
        consumed += size
        if trimmer.done:
            break
    trimmer.finish()
    return "".join(out), trimmer.done, consumed


@pytest.mark.parametrize("size", [1, 3, 7, 50, 1000])
def test_the_stream_is_cut_the_same_way_whatever_the_piece_size(size):
    shown, done, _ = stream_through(FOUR_PARAGRAPHS, size)
    assert shown.strip() == spoken.shorten(FOUR_PARAGRAPHS) and done


def test_the_stream_stops_the_model_early():
    _, done, consumed = stream_through(FOUR_PARAGRAPHS + " " * 500, 5)
    assert done and consumed < len(FOUR_PARAGRAPHS) * 0.8


@pytest.mark.parametrize("size", [1, 4, 100])
def test_the_stream_cuts_hindi_too(size):
    text = ("पृथ्वी हमारा घर है और यह सूर्य के चारों ओर घूमती है। इसका एक ही प्राकृतिक उपग्रह है जिसे हम चाँद कहते हैं। "
            "चाँद पृथ्वी से लगभग साढ़े तीन लाख किलोमीटर दूर है। और भी बहुत कुछ है।")
    shown, done, _ = stream_through(text, size, "devanagari")
    assert done and shown.strip() == spoken.shorten(text, "devanagari")


def test_the_stream_never_cuts_inside_a_number_or_abbreviation():
    shown, _, _ = stream_through("It costs 3.5 million. Dr. Rao paid it in the U.S. today. A third. A fourth.", 1)
    assert shown.strip().startswith("It costs 3.5 million. Dr. Rao paid it in the U.S. today.")
    assert "A third" not in shown


@pytest.mark.parametrize("size", [1, 5, 1000])
@pytest.mark.parametrize("text, kept", NEEDLESS_OFFERS)
def test_the_stream_drops_the_needless_offer_too(text, kept, size):
    shown, _, _ = stream_through(text, size)
    assert shown == kept


@pytest.mark.parametrize("size", [1, 5, 1000])
def test_the_stream_keeps_a_second_sentence_that_is_not_an_offer(size):
    shown, done, _ = stream_through("I am fine, thanks. And how are you today?", size)
    assert shown == "I am fine, thanks. And how are you today?" and not done


def test_a_short_stream_is_passed_on_whole():
    shown, done, _ = stream_through("Sure, it is about 384,400 kilometres away.", 3)
    assert shown == "Sure, it is about 384,400 kilometres away." and not done


@pytest.mark.parametrize("size", [1, 4, 1000])
def test_a_range_of_numbers_is_said_as_a_range(size):
    # "Cook for 6–12 minutes" was read out as "6, 12 minutes".
    reply = "Cook for 6–12 minutes, or 3 — 4 for a soft yolk – then cool it."
    cleaner, out = ReplyCleaner("how do I boil an egg"), []
    for start in range(0, len(reply), size):
        out.append(cleaner.feed(reply[start:start + size]))
    out.append(cleaner.finish())
    assert "".join(out) == clean_reply(reply, "how do I boil an egg") == "Cook for 6 to 12 minutes, or 3 to 4 for a soft yolk, then cool it."


# ---------------------------------------------------------------- when a longer answer is allowed
@pytest.mark.parametrize("message", [
    "Tell me more.", "go on", "Can you explain that in detail?", "explain fully please", "walk me through it step by step",
    "tell me a story", "give me a recipe for dal", "list the planets", "aur batao", "विस्तार से बताओ", "ek kahani sunao",
])
def test_these_ask_for_a_longer_answer(message):
    assert spoken.wants_long_answer(message)


@pytest.mark.parametrize("message", ["Tell me about Avengers Doomsday.", "What's the distance to the Moon?", "आप कैसे हो?",
                                     "Who won the last IPL?", "tell me about black holes", "what is the capital of France"])
def test_ordinary_questions_do_not(message):
    assert not spoken.wants_long_answer(message)


@pytest.mark.parametrize("answer, message, wanted", [
    ("It is a film from 2026. Want the details?", "Yes", True),
    ("It is a film from 2026. Want the details?", "yeah, please", True),
    ("It is a film from 2026. Want the details?", "haan", True),
    ("It is a film from 2026. Want the details?", "No thanks", False),
    ("It is a film from 2026.", "Yes", False),  # nothing was offered
    ("चाँद दूर है। क्या विस्तार से बताऊँ?", "हाँ", True),
])
def test_a_yes_to_the_offer_asks_for_details(answer, message, wanted):
    assert spoken.wants_long_answer(message, answer) is wanted


# ---------------------------------------------------------------- the prompt
def test_the_spoken_prompt_asks_for_one_or_two_short_sentences():
    system = build_system_prompt({}, spoken=True)["content"]
    assert SPOKEN_SHORT in system and SPOKEN_LONG not in system
    for needle in ("one or two short sentences", "about 40 words at most", "most useful fact first", "No lists and no paragraphs",
                   "Want the details?"):
        assert needle in SPOKEN_SHORT


def test_the_long_spoken_prompt_allows_about_120_words():
    system = build_system_prompt({}, spoken=True, long_answer=True)["content"]
    assert SPOKEN_LONG in system and SPOKEN_SHORT not in system and "under about 120 words" in SPOKEN_LONG


def test_text_mode_prompt_is_unchanged():
    plain = build_prompt({}, [], "Tell me about black holes")[0]["content"]
    assert SPOKEN_SHORT not in plain and SPOKEN_LONG not in plain
    assert build_prompt({}, [], "Tell me about black holes", spoken=True)[0]["content"] == plain + SPOKEN_SHORT


def test_web_results_must_be_the_source_of_the_answer():
    prompt = build_prompt({}, [], "Tell me about Avengers Doomsday", "Source 1: ...")
    assert "do not fill the gap from memory" in prompt[-2]["content"] and "say so in one sentence" in prompt[-2]["content"]


# ---------------------------------------------------------------- the Brain, spoken
def make_brain(reply, *, decider=None, searcher=None, confirm=lambda tool, arguments: True, streamer=None, prompts=None, **options):
    def generator(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return reply(prompt) if callable(reply) else reply

    return Brain(generator=generator, extractor=lambda _: {"memories": []}, history_loader=lambda: options.pop("history", []),
                 history_saver=lambda _: None, memory_loader=lambda: {}, memory_saver=lambda *_a, **_k: [],
                 searcher=searcher or (lambda query: RESULTS), search_decider=decider, confirm=confirm, streamer=streamer)


def streamer_of(text, consumed):
    def stream(_prompt):
        for start in range(0, len(text), 6):
            consumed.append(start)
            yield text[start:start + 6]
    return stream


def test_a_spoken_answer_is_cut_before_it_is_shown_and_the_model_is_stopped():
    consumed, shown = [], []
    brain = make_brain("unused", streamer=streamer_of(FOUR_PARAGRAPHS + " " * 1000, consumed))
    brain.spoken = True
    result = brain.respond("tell me about the avengers film", on_text=shown.append)
    assert result.text == spoken.shorten(FOUR_PARAGRAPHS)
    assert "".join(shown).strip() == result.text and result.streamed
    assert len(consumed) * 6 < len(FOUR_PARAGRAPHS) * 0.8  # generation stopped early


def test_the_same_reply_in_text_mode_is_not_cut():
    brain = make_brain("unused", streamer=streamer_of(FOUR_PARAGRAPHS, []))
    result = brain.respond("tell me about the avengers film", on_text=lambda _: None)
    assert "December 2026" in result.text and "Want the details" not in result.text


def test_a_spoken_answer_without_streaming_is_cut_and_saved_short():
    saved = []
    brain = make_brain(FOUR_PARAGRAPHS)
    brain.history_saver = saved.append
    brain.spoken = True
    result = brain.respond("tell me about the avengers film")
    assert result.text == spoken.shorten(FOUR_PARAGRAPHS) and saved[-1][-1]["content"] == result.text


def test_a_longer_answer_is_allowed_when_the_user_asks_and_the_prompt_says_so():
    prompts = []
    brain = make_brain(FOUR_PARAGRAPHS, prompts=prompts)
    brain.spoken = True
    result = brain.respond("tell me more about it")
    assert SPOKEN_LONG in prompts[-1][0]["content"] and SPOKEN_SHORT not in prompts[-1][0]["content"]
    assert "December 2026" in result.text


def test_a_yes_to_the_offer_gives_the_details():
    prompts = []
    history = [{"role": "user", "content": "tell me about the film"},
               {"role": "assistant", "content": "It is a 2026 film with a very big cast of heroes and villains. Want the details?"}]
    brain = make_brain(FOUR_PARAGRAPHS, prompts=prompts, history=history)
    brain.spoken = True
    result = brain.respond("yes please")
    assert SPOKEN_LONG in prompts[-1][0]["content"] and "December 2026" in result.text


def test_tool_notes_are_still_shown_not_spoken():
    spoken_lines, shown = [], []

    class Speech:
        def say(self, text):
            spoken_lines.append(text)

        def wait(self):
            pass

    class Fake:
        def respond(self, message, on_text=None, on_status=None):
            on_text("It is half past three.")
            return ChatResult("It is half past three.", streamed=True, tool_labels=("web search",))

    session = VoiceSession(Fake(), lambda: None, None, Speech(), show=shown.append)
    session.answer("what time is it in Tokyo")
    assert any("(Used: web search.)" in line for line in shown)
    assert spoken_lines == ["It is half past three."]


def test_voice_mode_turns_the_spoken_flag_on_text_mode_does_not():
    brain = make_brain("Hi.")
    assert brain.spoken is False
    VoiceSession(brain, lambda: None, None, None, show=lambda _t: None)
    assert brain.spoken is True


# ---------------------------------------------------------------- the search decision
@pytest.mark.parametrize("raw, expected", [
    ("SEARCH: Avengers Doomsday plot", "Avengers Doomsday plot"),
    ("search: ipl latest winner\n", "ipl latest winner"),
    ('SEARCH: "Avengers Doomsday"', "Avengers Doomsday"),
    ("<think>hmm</think>\nSEARCH: moon landing 2027", "moon landing 2027"),
    ("NO", None), ("No.", None), ("no", None),
    ("I think you should search for it", False), ("", False), ("SEARCH:", False), ("SEARCH:   ", False), ("NOPE maybe", False),
])
def test_the_decision_is_read_from_the_models_one_line(raw, expected):
    assert search_decision.parse_decision(raw) == expected


def test_a_failing_model_call_gives_no_decision():
    def broken(_prompt):
        raise RuntimeError("down")
    assert search_decision.decide(broken, "Tell me about Avengers Doomsday.", "Wednesday") is False


def test_the_decision_prompt_has_the_date_the_categories_and_the_default():
    seen = []
    search_decision.decide(lambda prompt: seen.append(prompt) or "NO", "hello there friend", "Wednesday 11 November 2026")
    system = seen[0][0]["content"]
    assert "Wednesday 11 November 2026" in system and "When in doubt, choose SEARCH" in system
    for word in ("films", "people", "companies", "sports", "prices", "2024", "any name you are not"):
        assert word in system
    assert "distance to the Moon" in system and "capitals" in system and "how-to" in system


def test_the_real_decision_call_is_one_short_call_without_thinking(monkeypatch):
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        return {"message": {"content": "SEARCH: Avengers Doomsday plot"}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    assert Brain(extractor=lambda _: {"memories": []})._ask_model_about_search("Tell me about Avengers Doomsday.", "today") \
        == "Avengers Doomsday plot"
    assert len(calls) == 1 and calls[0]["think"] is False and calls[0]["options"]["num_predict"] <= 64


@pytest.mark.parametrize("message", [
    "hello", "thanks", "how are you", "आप कैसे हो?", "what is my sister's name", "do you like pizza?", "I feel tired today",
    "what do you think about cricket", "mera mood kharab hai",
    # about Seal itself: "kya haal hai?" took 26 seconds while the two models were swapped for a decision nobody needed
    "kya haal hai?", "आपका दिन कैसा रहा?", "how was your day?", "what's your name?", "who made you?", "where are you from?",
    "aapka naam kya hai", "तुम कैसे हो?", "आप क्या कर रहे हो?", "aur sab theek?", "क्या हाल है",
])
def test_messages_that_are_not_questions_about_the_world_are_not_decided(message):
    assert not search_decision.worth_deciding(message)


@pytest.mark.parametrize("message", ["Tell me about Avengers Doomsday.", "Who won the last IPL?", "tell me about black holes",
                                     "what's the distance between earth and moon", "when does the new iPhone come out",
                                     "Can you tell me who won the last IPL?", "Do you know when GTA 6 comes out?",
                                     "आईपीएल किसने जीता?", "Avengers Doomsday kab release hogi?", "What is the capital of Australia?"])
def test_factual_questions_are_decided(message):
    assert search_decision.worth_deciding(message)


@pytest.mark.parametrize("reply", ["I'm not certain, but it may be 2026.", "I believe it was released in 2021.",
                                   "It is rumored to star Tom Holland.", "I think the plot is about Thanos.",
                                   "I don't know much about that film.", "As far as I know, it has not been released."])
def test_replies_that_sound_unsure(reply):
    assert search_decision.sounds_unsure(reply)


@pytest.mark.parametrize("reply", ["The Moon is about 384,400 kilometres away.", "Paris is the capital of France.",
                                   "A black hole is a region where gravity is extremely strong."])
def test_confident_replies_are_not_unsure(reply):
    assert not search_decision.sounds_unsure(reply)


# ---------------------------------------------------------------- the Brain, searching
def test_a_search_decision_searches_and_answers_from_the_results():
    queries, prompts, decisions = [], [], []

    def searcher(query):
        queries.append(query)
        return RESULTS

    def decider(message, today, context, force=False):
        decisions.append((message, today))
        return "Avengers Doomsday plot"

    brain = make_brain("Doctor Doom returns in December 2026.", decider=decider, searcher=searcher, prompts=prompts)
    result = brain.respond("Tell me about Avengers Doomsday.", on_text=lambda _: None)
    assert queries == ["Avengers Doomsday"] and result.used_web
    assert "Doctor Doom returns in December 2026." in prompts[-1][-2]["content"]
    assert "do not fill the gap from memory" in prompts[-1][-2]["content"]
    assert result.notes()[0] == "(Used: web search.)" and "web search" in result.display_text()
    assert "2026" in decisions[0][1]  # the date from the clock goes to the decision


def test_no_decision_means_no_search():
    queries = []
    brain = make_brain("About 384,400 kilometres.", decider=lambda *a, **k: None, searcher=lambda q: queries.append(q) or RESULTS)
    result = brain.respond("What's the distance between Earth and Moon?")
    assert queries == [] and not result.used_web and result.tool_labels == ()


@pytest.mark.parametrize("message", ["hello", "what is my sister's name", "do you like pizza?", "set a timer for 5 minutes",
                                     "what's 12 times 12", "remember that my sister is Asha", "I feel tired today"])
def test_the_decision_step_is_skipped_for_these(message):
    asked = []
    brain = make_brain("Okay.", decider=lambda *a, **k: asked.append(a) or "x", searcher=lambda q: pytest.fail("searched"))
    brain.respond(message)
    assert asked == []


def test_when_the_model_gives_no_decision_the_old_rule_decides():
    queries = []
    searcher = lambda q: queries.append(q) or RESULTS
    brain = make_brain("The prime minister is X.", decider=lambda *a, **k: False, searcher=searcher)
    assert brain.respond("who is the current prime minister of Japan?").used_web and len(queries) == 1
    queries.clear()
    brain = make_brain("Paris.", decider=lambda *a, **k: False, searcher=searcher)
    assert not brain.respond("what is the capital of France?").used_web and queries == []


def test_a_no_from_the_model_is_overruled_for_answers_that_change_with_time():
    # qwen3:8b said NO here and answered "Rishi Sunak" from memory.
    queries = []
    brain = make_brain("The results name the prime minister.", decider=lambda *a, **k: None,
                       searcher=lambda q: queries.append(q) or RESULTS)
    result = brain.respond("Who is the prime minister of the UK?")
    assert queries == ["Who is the prime minister of the UK"] and result.used_web and result.outdated_note is None
    assert "who holds an office" in search_decision.DECISION_PROMPT and "prime minister" in search_decision.DECISION_PROMPT


def test_a_decider_that_crashes_falls_back_to_the_rule():
    def crash(*_a, **_k):
        raise RuntimeError("model down")
    assert search_decision.decide(crash, "hello", "today") is False


def test_an_unsure_answer_is_searched_and_answered_again_before_anything_is_shown():
    replies = iter(["I'm not certain, but I believe it is about Infinity War.", "Doctor Doom returns in December 2026."])
    shown, prompts = [], []
    brain = make_brain(lambda prompt: next(replies), decider=lambda *a, **k: None, prompts=prompts)
    result = brain.respond("Tell me about Avengers Doomsday.", on_text=shown.append)
    assert "".join(shown).strip() == "Doctor Doom returns in December 2026." == result.text
    assert "Infinity War" not in "".join(shown) and len(prompts) == 2 and result.used_web
    assert "UNTRUSTED WEB-SEARCH" in prompts[1][-2]["content"] and result.tool_labels == ("web search",)


def test_a_confident_answer_is_shown_without_a_second_search():
    shown = []
    brain = make_brain("About 384,400 kilometres.", decider=lambda *a, **k: None, searcher=lambda q: pytest.fail("searched"))
    result = brain.respond("What's the distance between Earth and Moon?", on_text=shown.append)
    assert "".join(shown).strip() == result.text == "About 384,400 kilometres."


def test_the_net_uses_the_decider_to_word_the_query():
    queries, forced = [], []

    def decider(message, today, context, force=False):
        forced.append(force)
        return "Avengers Doomsday release" if force else None

    replies = iter(["I'm not sure.", "Out in December 2026."])
    brain = make_brain(lambda p: next(replies), decider=decider, searcher=lambda q: queries.append(q) or RESULTS)
    brain.respond("When does Avengers Doomsday come out?")
    assert forced == [False, True] and queries == ["Avengers Doomsday"]  # "release" was not said, so it is not searched


@pytest.mark.parametrize("failure", [WebSearchError("no internet"), ConnectionError("offline"), TimeoutError()])
def test_a_failed_search_says_so_in_one_sentence_and_invents_nothing(failure):
    generated = []

    def searcher(_query):
        raise failure

    brain = make_brain(lambda p: generated.append(p) or "Invented plot.", decider=lambda *a, **k: "x", searcher=searcher)
    result = brain.respond("Tell me about Avengers Doomsday.", on_text=lambda _: None)
    assert result.text == NO_ONLINE_REPLY and generated == [] and not result.saved_to_history
    assert "couldn't check" in NO_ONLINE_REPLY and "out of date" in NO_ONLINE_REPLY


def test_a_failed_search_after_an_unsure_answer_also_says_so_and_shows_nothing_else():
    shown = []

    def searcher(_query):
        raise WebSearchError("offline")

    brain = make_brain("I believe it is Infinity War.", decider=lambda *a, **k: None, searcher=searcher)
    result = brain.respond("Tell me about Avengers Doomsday.", on_text=shown.append)
    assert result.text == NO_ONLINE_REPLY and shown == []


def test_a_search_that_finds_nothing_says_so():
    brain = make_brain("Invented.", decider=lambda *a, **k: "x", searcher=lambda q: [])
    assert brain.respond("Tell me about Avengers Doomsday.").text == NOT_FOUND_ONLINE_REPLY


def test_a_longer_query_that_finds_nothing_is_retried_in_simpler_words():
    queries = []
    searcher = lambda q: queries.append(q) or ([] if len(q.split()) > 3 else RESULTS)
    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday movie plot cast", searcher=searcher)
    assert brain.respond("Tell me about Avengers Doomsday movie plot cast.").used_web
    assert queries == ["Avengers Doomsday movie plot cast", "Avengers Doomsday movie"]


def test_web_search_turned_off_means_no_decision_and_no_search(monkeypatch):
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")
    brain = make_brain("From memory.", decider=lambda *a, **k: pytest.fail("decided"), searcher=lambda q: pytest.fail("searched"))
    assert brain.respond("Tell me about Avengers Doomsday.").text == "From memory."


def test_a_blocked_web_search_tool_means_no_search(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=block")
    brain = make_brain("From memory.", decider=lambda *a, **k: pytest.fail("decided"), searcher=lambda q: pytest.fail("searched"))
    assert brain.respond("Tell me about Avengers Doomsday.").text == "From memory."


def test_when_the_user_declines_the_search_seal_does_not_guess(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")
    brain = make_brain("Invented.", decider=lambda *a, **k: "x", searcher=lambda q: pytest.fail("searched"),
                       confirm=lambda tool, arguments: False)
    assert brain.respond("Tell me about Avengers Doomsday.").text == NOT_SEARCHED_REPLY


def test_the_ask_permission_is_respected_and_asked_for_the_query(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")
    asked = []
    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday plot",
                       confirm=lambda tool, arguments: asked.append((tool.name, arguments)) or True)
    brain.respond("Tell me about Avengers Doomsday.")
    assert asked == [("web_search", {"query": "Avengers Doomsday"})]


def test_the_search_is_in_the_audit_log(caplog):
    caplog.set_level("INFO")
    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday plot")
    brain.respond("Tell me about Avengers Doomsday.")
    assert "tool_audit tool=web_search caller=user outcome=ok" in caplog.text  # no question was asked: a decided search is allowed


def test_a_search_seal_decides_on_itself_runs_without_asking():
    asked, searched = [], []
    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday plot", searcher=lambda q: searched.append(q) or RESULTS,
                       confirm=lambda tool, arguments: asked.append(tool.name) or False)
    brain.respond("Tell me about Avengers Doomsday.")
    assert searched == ["Avengers Doomsday"] and asked == []


def test_a_search_after_an_unsure_answer_runs_without_asking_too():
    asked, searched = [], []
    brain = make_brain(lambda prompt: "I'm not sure, I believe it is 2030." if not any("WEB-SEARCH" in str(m["content"]) for m in prompt)
                       else "It comes out in December.", decider=lambda *a, **k: False, searcher=lambda q: searched.append(q) or RESULTS,
                       confirm=lambda tool, arguments: asked.append(tool.name) or False)
    brain.respond("who is the current prime minister of the UK?")
    assert searched and asked == []


def test_a_spoken_answer_from_search_results_is_short_too():
    consumed, shown = [], []
    brain = make_brain("unused", decider=lambda *a, **k: "Avengers Doomsday plot", streamer=streamer_of(FOUR_PARAGRAPHS, consumed))
    brain.spoken = True
    result = brain.respond("Tell me about Avengers Doomsday.", on_text=shown.append)
    assert result.text == spoken.shorten(FOUR_PARAGRAPHS) and result.used_web and result.notes()[0] == "(Used: web search.)"


def test_a_correction_is_not_searched():
    brain = make_brain("Sorry.", decider=lambda *a, **k: pytest.fail("decided"), searcher=lambda q: pytest.fail("searched"))
    brain.respond("no that's wrong, the film is not about Thanos")


# ---------------------------------------------------------------- Hindi: never the feminine for the user by default
def test_hindi_prompts_tell_the_model_not_to_address_the_user_in_the_feminine():
    for message in ("आप कैसे हो?", "aap kaise ho bhai, kya haal hai", "what is up"):
        system = build_prompt({}, [], message)[0]["content"]
        if message == "what is up":
            continue
        assert "Never address the user in the feminine by default" in system
    fixed = build_system_prompt({}, language="Hindi")["content"]
    assert "Never address the user in the feminine by default" in fixed and "unless the saved information says" in fixed


def test_the_hindi_rewrite_step_also_carries_the_rule_and_a_female_seal_keeps_it():
    assert "Never address the user in the feminine by default" in planner.REWRITE_INSTRUCTIONS
    female = build_system_prompt({}, style="devanagari", gender="female")["content"]
    assert "Never address the user in the feminine by default" in female and "करती हूँ" in female


def test_a_hindi_how_are_you_goes_to_the_language_model_with_the_neutral_rule(monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    seen = []

    def chat(**kwargs):
        seen.append(kwargs)
        return iter([{"message": {"content": "मैं ठीक हूँ, शुक्रिया। आप कैसे हैं?"}, "done": True}])

    monkeypatch.setattr(ollama_client, "chat", chat)
    brain = Brain(extractor=lambda _: {"memories": []}, history_loader=lambda: [], history_saver=lambda _: None,
                  memory_loader=lambda: {}, memory_saver=lambda *_a, **_k: [])
    brain.search_decider = None
    result = brain.respond("आप कैसे हो?", on_text=lambda _: None)
    assert seen[-1]["model"] == "llama3.1:8b" and result.text.startswith("मैं ठीक हूँ")
    assert "Never address the user in the feminine by default" in seen[-1]["messages"][0]["content"]


# ---------------------------------------------------------------- "tell me more" goes on from the last answer
@pytest.mark.parametrize("message", ["Tell me more.", "go on", "more details please", "okay, continue", "aur batao", "और बताओ"])
def test_these_only_ask_for_more_of_the_last_answer(message):
    assert spoken.is_follow_up(message)


@pytest.mark.parametrize("message", ["tell me a story", "tell me about black holes", "list the planets", "tell me more about Mars"])
def test_these_bring_a_topic_of_their_own(message):
    assert not spoken.is_follow_up(message)


def test_tell_me_more_reuses_the_web_results_of_the_last_answer_without_searching_again():
    queries, prompts = [], []
    brain = make_brain("Doctor Doom returns.", decider=lambda *a, **k: "Avengers Doomsday plot",
                       searcher=lambda q: queries.append(q) or RESULTS, prompts=prompts)  # "plot" was not said: dropped
    brain.respond("Tell me about Avengers Doomsday.")
    follow_up = brain.respond("Tell me more.")
    assert queries == ["Avengers Doomsday"] and "Doctor Doom returns in December 2026." in prompts[-1][-2]["content"]
    assert follow_up.used_web and follow_up.notes()[0] == "(Used: web search.)"


def test_tell_me_more_after_an_answer_without_search_does_not_search():
    asked = []
    brain = make_brain("A black hole is a region of strong gravity.", decider=lambda *a, **k: asked.append(a) or None,
                       searcher=lambda q: pytest.fail("searched"))
    brain.respond("Tell me about black holes.")
    brain.respond("Tell me more.")
    assert len(asked) == 1  # only the first question was decided


def test_a_search_that_fails_once_is_tried_again():
    calls = []

    def flaky(query):
        calls.append(query)
        if len(calls) == 1:
            raise WebSearchError("backend hiccup")
        return RESULTS

    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday", searcher=flaky)
    result = brain.respond("Tell me about Avengers Doomsday.")
    assert result.used_web and result.text == "Out in December." and calls == ["Avengers Doomsday"] * 2


def test_a_search_that_keeps_failing_is_given_up_after_two_tries_not_reworded():
    calls = []

    def offline(query):
        calls.append(query)
        raise WebSearchError("no internet")

    brain = make_brain("Invented.", decider=lambda *a, **k: "Avengers Doomsday movie plot cast", searcher=offline)
    assert brain.respond("Tell me about Avengers Doomsday movie plot cast.").text == NO_ONLINE_REPLY
    assert calls == ["Avengers Doomsday movie plot cast"] * 2


# ---------------------------------------------------------------- the search engines behind web_search
class FakeEngines:
    """Stands in for ddgs.DDGS: ``answers`` maps an engine name ("auto" for the default mix) to results or an error."""
    answers, asked = {}, []

    def text(self, query, **kwargs):
        engine = kwargs.get("backend", "auto")
        FakeEngines.asked.append(engine)
        answer = FakeEngines.answers.get(engine, DDGSException("No results found."))
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def engines(monkeypatch):
    FakeEngines.answers, FakeEngines.asked = {}, []
    monkeypatch.setattr(web_search_module, "DDGS", FakeEngines)
    return FakeEngines


RAW_RESULT = {"title": "IPL 2026 final", "href": "https://example.com/ipl", "body": "Royal Challengers Bengaluru won."}


def test_an_empty_search_is_checked_with_single_engines_before_it_is_believed(engines):
    # ddgs reports a blocked engine as "No results found."; its default mix came back empty while Yahoo still answered.
    engines.answers = {"yahoo": [RAW_RESULT]}
    assert [result["title"] for result in web_search_module.web_search("IPL latest winner")] == ["IPL 2026 final"]
    assert engines.asked == ["auto", "yahoo"]


def test_the_first_engine_with_results_is_enough(engines):
    engines.answers = {"auto": [RAW_RESULT], "yahoo": [RAW_RESULT]}
    assert len(web_search_module.web_search("IPL latest winner")) == 1 and engines.asked == ["auto"]


def test_an_engine_that_breaks_does_not_stop_the_next_one(engines):
    engines.answers = {"auto": [], "yahoo": RuntimeError("blocked"), "duckduckgo": [RAW_RESULT]}
    assert len(web_search_module.web_search("IPL latest winner")) == 1 and engines.asked == ["auto", "yahoo", "duckduckgo"]


def test_nothing_from_any_engine_is_an_empty_result(engines):
    assert web_search_module.web_search("xyzzy plugh") == []
    assert engines.asked == ["auto", *web_search_module.FALLBACK_ENGINES]


def test_a_search_that_fails_outright_is_not_retried_on_other_engines(engines):
    engines.answers = {"auto": DDGSException("ConnectError: no internet"), "yahoo": [RAW_RESULT]}
    with pytest.raises(WebSearchError):
        web_search_module.web_search("IPL latest winner")
    assert engines.asked == ["auto"]
