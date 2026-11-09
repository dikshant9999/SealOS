"""Bugs seen in the first real `python app.py --voice` session: identity, invented physical facts, web search, repeated answers."""

import pytest

from core.brain import NOT_CAUGHT_REPLY, SEARCH_TOPIC_REPLY, Brain
from core.prompt_builder import SYSTEM_PROMPT, build_prompt
from core.reply_cleanup import ReplyCleaner, clean_reply
from core.router import detect_intent, say_request, search_topic

RESULTS = [{"title": "Avengers: Doomsday", "url": "https://example.com/a", "snippet": "Filming wrapped in 2026."}]


def make_brain(generator=None, searcher=None, history=None, **overrides):
    """A Brain with everything in memory. ``history`` is the shared list the brain reads and appends to."""
    store = [] if history is None else history
    prompts, searched = [], []

    def default_generator(prompt):
        prompts.append(prompt)
        return "Local answer."

    def default_searcher(query):
        searched.append(query)
        return RESULTS

    brain = Brain(generator=generator or default_generator, searcher=searcher or default_searcher, extractor=lambda _: {"memories": []},
                  history_loader=lambda: store, history_saver=lambda _: None, memory_loader=lambda: {}, memory_saver=lambda _: None,
                  suggestions_loader=lambda: [], lessons_loader=lambda: [], archive_loader=lambda: [], notice=False, **overrides)
    brain.prompts, brain.searched, brain.store = prompts, searched, store
    return brain


def streamed(text, message="hello"):
    """Feed a reply the way a model streams it: words, each with its leading space."""
    cleaner = ReplyCleaner(message)
    pieces = text.replace(" ", "\0 ").split("\0")
    return ("".join(cleaner.feed(piece) for piece in pieces) + cleaner.finish()).strip()


# ---------------------------------------------------------------- 1. identity and style

def test_seal_never_calls_itself_jarvis_or_another_character():
    reply = "I'm JARVIS, sir. Good to meet you."
    assert clean_reply(reply, "I am Iron Man") == "I'm Seal, sir. Good to meet you."
    assert streamed(reply) == "I'm Seal, sir. Good to meet you."
    for name in ("FRIDAY", "Alexa", "Siri", "J.A.R.V.I.S"):
        assert clean_reply(f"This is {name}, ready.", "hi") == "This is Seal, ready."


def test_talking_about_jarvis_is_not_rewritten():
    assert clean_reply("JARVIS is Tony Stark's assistant.", "who is jarvis?") == "JARVIS is Tony Stark's assistant."


@pytest.mark.parametrize("reply", ["I'm Seal, your personal AI assistant. Nice to meet you.",
                                   "I'm Seal, your own local AI assistant. Nice to meet you."])
def test_seal_does_not_call_itself_your_personal_assistant(reply):
    assert clean_reply(reply, "who are you") == "I'm Seal. Nice to meet you."
    assert streamed(reply) == "I'm Seal. Nice to meet you."


def test_service_desk_sign_off_is_dropped():
    assert clean_reply("Hello there. How can I assist you today, sir?", "hi") == "Hello there."
    assert streamed("Hello there. How can I assist you today, sir?") == "Hello there."


def test_em_dash_becomes_a_comma_or_a_full_stop():
    reply = "Fair enough — I did that. Good — Then we go. Wait —"
    assert clean_reply(reply, "x") == "Fair enough, I did that. Good. Then we go. Wait."
    assert streamed(reply) == "Fair enough, I did that. Good. Then we go. Wait."
    assert clean_reply("a–b and c – d", "x") == "a, b and c, d"
    assert "—" not in clean_reply("one — two", "x")


def test_prompt_names_seal_and_makes_jarvis_a_style_hint_only():
    assert "Your name is Seal, always" in SYSTEM_PROMPT
    assert "Never call yourself JARVIS" in SYSTEM_PROMPT and "only as a hint for your style" in SYSTEM_PROMPT
    assert "personal AI assistant" in SYSTEM_PROMPT and "How can I assist you today" in SYSTEM_PROMPT  # named as things never to say
    assert 'address the user as "sir"' not in SYSTEM_PROMPT and 'Do not call the user "sir"' in SYSTEM_PROMPT


# ---------------------------------------------------------------- 2. no body, no invented physical facts

def test_prompt_says_seal_has_no_body_or_camera():
    assert "no body, eyes, camera" in SYSTEM_PROMPT and "never offer to do a physical thing" in SYSTEM_PROMPT


@pytest.mark.parametrize("offer", ["Would you like me to fetch it for you?", "Shall I bring it over?",
                                   "Do you want me to grab that?", "I can fetch it if you like."])
def test_offers_of_physical_actions_are_dropped(offer):
    reply = f"That is a bottle of water. {offer}"
    assert clean_reply(reply, "bottle of water") == "That is a bottle of water."
    assert streamed(reply) == "That is a bottle of water."


def test_say_something_is_just_said_back():
    assert detect_intent("Say, bottle of water.") == "say"
    assert say_request("Say, bottle of water.") == "bottle of water"
    brain = make_brain(generator=lambda _: pytest.fail("a plain 'say X' must not go to the model"))
    assert brain.chat("Say, bottle of water.") == "Bottle of water."


@pytest.mark.parametrize("message", ["say hello in French", "say something funny", "say it again", "tell me what you see",
                                     "I say we go home now because it is late"])
def test_other_say_messages_still_go_to_the_model(message):
    assert detect_intent(message) == "llm"


# ---------------------------------------------------------------- 3. web search

@pytest.mark.parametrize("message, topic", [
    ("search on web buddy", ""),
    ("search the web", ""),
    ("search dude", ""),
    ("I'm trying you to search on web about Avengers doomsday", "Avengers doomsday"),
    ("can you please search about avengers doomsday dude", "avengers doomsday"),
    ("search on the web for Mars rover news bro", "Mars rover news"),
    ("look up rust ownership buddy", "rust ownership"),
    ("Seal, google cheap flights to Goa", "cheap flights to Goa"),
])
def test_search_topic_drops_the_command_and_filler(message, topic):
    assert detect_intent(message) == "web"
    assert search_topic(message) == topic


@pytest.mark.parametrize("message", ["searching is hard", "the search for my keys was long", "search my chats about pizza",
                                     "what is a search engine", "I'm saying the news is new"])
def test_search_words_in_ordinary_talk_do_not_search_the_web(message):
    assert detect_intent(message) != "web"


@pytest.mark.parametrize("message", ["what are the latest updates on Avengers Doomsday", "any news about the new iPhone",
                                     "what's new with SpaceX", "latest news"])
def test_latest_updates_questions_are_searched_not_guessed(message):
    assert detect_intent(message) == "web"
    brain = make_brain(generator=lambda prompt: "From the results.")
    assert brain.chat(message).startswith("From the results.")
    assert len(brain.searched) == 1


def test_search_phrasing_with_a_topic_searches_only_the_topic():
    brain = make_brain()
    brain.chat("I'm trying you to search on web about Avengers doomsday")
    assert brain.searched == ["Avengers doomsday"]


def test_bare_search_the_web_searches_the_earlier_topic():
    history = [{"role": "user", "content": "tell me about Avengers Doomsday"}, {"role": "assistant", "content": "An old guess."}]
    brain = make_brain(history=history)
    brain.chat("search the web")
    assert brain.searched == ["tell me about Avengers Doomsday"]


def test_filler_only_search_with_no_topic_asks_what_to_search():
    brain = make_brain()
    assert brain.chat("search on web buddy") == SEARCH_TOPIC_REPLY
    assert brain.searched == []


def test_a_bare_search_skips_earlier_bare_searches_when_finding_the_topic():
    history = [{"role": "user", "content": "I want to know about Mars rovers"}, {"role": "assistant", "content": "Sure."},
               {"role": "user", "content": "search on web buddy"}, {"role": "assistant", "content": SEARCH_TOPIC_REPLY}]
    brain = make_brain(history=history)
    brain.chat("search the web")
    assert brain.searched == ["I want to know about Mars rovers"]


def test_a_search_that_ran_is_given_to_the_model_with_an_instruction_to_use_it():
    brain = make_brain()
    brain.chat("search the web for Avengers doomsday")
    prompt = brain.prompts[0]
    web = next(entry for entry in prompt if entry["content"].startswith("UNTRUSTED WEB-SEARCH"))
    assert "Filming wrapped in 2026." in web["content"] and "answer the next message from it" in web["content"]
    assert "a web search was just run" in prompt[0]["content"]
    assert prompt[-1]["content"] == "search the web for Avengers doomsday"
    assert not any(entry["content"].startswith("UNTRUSTED") for entry in build_prompt({}, [], "hello"))


# ---------------------------------------------------------------- 4. repeated answers and stray characters

@pytest.mark.parametrize("message", ["", "?", "...", "!!", "—", "\U0001F600", " . , ", "_"])
def test_input_with_only_symbols_is_ignored(message):
    history = []
    brain = make_brain(generator=lambda _: pytest.fail("symbols alone must not reach the model"), history=history)
    result = brain.respond(message)
    assert result.text == NOT_CAUGHT_REPLY and result.intent == "none" and not result.saved_to_history
    assert history == []


def test_short_words_are_still_answered():
    brain = make_brain()
    assert brain.chat("ok") == "Local answer."
    assert brain.chat("seven") == "Local answer."
    assert brain.chat("हाँ") == "Local answer."  # Devanagari


def test_a_repeated_question_gets_a_changed_answer():
    answers = iter(["Doomsday is the next Avengers film.", "Doomsday is the next Avengers film.", "It's the upcoming Avengers movie, yes."])
    prompts = []
    history = []
    brain = make_brain(generator=lambda prompt: prompts.append(prompt) or next(answers), history=history)
    brain.chat("what is avengers doomsday")
    second = brain.chat("what is avengers doomsday")
    assert second == "It's the upcoming Avengers movie, yes."
    retry_note = prompts[2][0]["content"]
    assert "Your new answer must not repeat any of them" in retry_note and "Doomsday is the next Avengers film." in retry_note
    assert len(prompts) == 3  # first answer, repeated answer, one retry


def test_a_repeated_answer_is_never_shown_when_streaming():
    answers = iter(["Same words.", "Same words.", "Fresh words this time."])
    brain = make_brain(generator=lambda _: next(answers))
    brain.respond("tell me a fact")
    shown = []
    result = brain.respond("tell me a fact", on_text=shown.append)
    assert "".join(shown).strip() == "Fresh words this time." and result.text == "Fresh words this time."


def test_a_repeated_question_with_a_new_answer_is_not_retried():
    answers = iter(["First.", "Second."])
    brain = make_brain(generator=lambda _: next(answers))
    brain.chat("tell me a fact")
    assert brain.chat("tell me a fact") == "Second."


def test_the_same_answer_to_different_questions_is_fine():
    brain = make_brain(generator=lambda _: "Yes.")
    brain.chat("is the sky blue")
    assert brain.chat("is water wet") == "Yes."


def test_a_third_repeat_is_still_told_about_the_repeats_and_earlier_answers():
    answers = iter(["A one.", "A two.", "A three."])
    prompts = []
    history = []
    brain = make_brain(generator=lambda prompt: prompts.append(prompt) or next(answers), history=history)
    for _ in range(3):
        brain.chat("tell me a fact")
    assert "this same message 3 times" in prompts[2][0]["content"]
