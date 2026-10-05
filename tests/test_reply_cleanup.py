"""Remove "$" signs the user never used and sign-offs at the end of a reply, also while streaming."""

import pytest

from core.brain import Brain
from core.reply_cleanup import ReplyCleaner, clean_reply
from llm import ollama_client
from memory import manager

BILL = "split 1240 between 3 people with a 10% tip"
BILL_REPLY = ("Each person would pay approximately $454.67. This includes a $124 tip (10% of $1240) split evenly among "
              "the three. Let me know if you need exact rounding adjustments!")
CLEAN_BILL = "Each person would pay approximately 454.67. This includes a 124 tip (10% of 1240) split evenly among the three."


def streamed(text, message, size):
    cleaner = ReplyCleaner(message)
    return "".join(cleaner.feed(text[i:i + size]) for i in range(0, len(text), size)) + cleaner.finish()


def test_the_bill_reply_is_cleaned():
    assert clean_reply(BILL_REPLY, BILL) == CLEAN_BILL


@pytest.mark.parametrize("size", range(1, 12))
def test_streaming_gives_the_same_result_however_it_is_split(size):
    assert streamed(BILL_REPLY, BILL, size).strip() == CLEAN_BILL


@pytest.mark.parametrize("reply", [
    "Paris is the capital. Hope this helps!", "Paris is the capital.\n\nFeel free to ask more.",
    "Paris is the capital. If you have any other questions, just ask. Happy to help!",
])
def test_trailing_sign_offs_are_dropped(reply):
    assert clean_reply(reply, "capital of France?") == "Paris is the capital."


@pytest.mark.parametrize("reply", [
    "Let me know your city and I'll check the weather.",  # the whole answer
    "Sure. Let me know when you are ready. Then we start the timer.",  # followed by real content
    "I hope this helps you understand: it is 42.",
])
def test_sign_offs_that_are_part_of_the_answer_stay(reply):
    for size in (1, 4, 1000):
        assert streamed(reply, "x", size) == reply


@pytest.mark.parametrize("message", ["how much is 5 dollars in rupees", "it costs $5, how much for 3", "convert 10 USD"])
def test_dollars_stay_when_the_user_used_them(message):
    assert clean_reply("That is $15.", message) == "That is $15."


def test_dollar_signs_without_numbers_and_decimals_are_untouched():
    assert clean_reply("Use $HOME and pay 3.50 now.", "path?") == "Use $HOME and pay 3.50 now."


def test_brain_shows_and_saves_the_cleaned_reply(isolated_sealos, monkeypatch):
    pieces = ["Each pays $4", "54.67. Let", " me know if you need more!"]
    monkeypatch.setattr(ollama_client, "chat", lambda **_: iter(
        [*({"message": {"content": piece}} for piece in pieces), {"message": {"content": ""}, "done": True}]))
    shown = []
    result = Brain(extractor=lambda _: {"memories": []}).respond("tell me a joke", on_text=shown.append)
    assert "".join(shown).strip() == "Each pays 454.67." == result.text
    assert manager.load_history()[-1]["content"] == "Each pays 454.67."


BOLD_REPLY = "Each person would pay **$454.67** (rounded). The exact split is **454.666...**, with a tip of **124**."


@pytest.mark.parametrize("size", [1, 2, 3, 1000])
def test_bold_markers_are_removed_but_multiplication_stays(size):
    assert streamed(BOLD_REPLY, BILL, size) == "Each person would pay 454.67 (rounded). The exact split is 454.666..., with a tip of 124."
    assert streamed("It is 6 * 7 = 42.", "6 times 7", size) == "It is 6 * 7 = 42."
    assert streamed("Call __init__ first.", "x", size) == "Call __init__ first."
    assert streamed("2 ** 10 is 1024.", "2 to the power 10", size) == "2 ** 10 is 1024."


@pytest.mark.parametrize("size", [1, 3, 100])
def test_italic_markers_and_emojis_are_removed_but_multiplication_stays(size):
    text = "He was in *The Goonies* too, haha \U0001F604. And 2 * 3 is 6, so is 2*3."
    assert streamed(text, "tell me something funny", size).strip() == "He was in The Goonies too, haha . And 2 * 3 is 6, so is 2*3."


def test_chat_replies_vary_but_exact_work_stays_steady(monkeypatch):
    captured = []
    monkeypatch.setattr(ollama_client, "chat", lambda **kwargs: captured.append(kwargs["options"]["temperature"]) or iter(()))
    settings = ollama_client.load_settings()
    ollama_client._call_model(settings, "m", [], think=False, stream=True)
    ollama_client._call_model(settings, "m", [], think=False)
    assert captured == [0.7, 0.2]
