"""Phase 2: everyday phrasing, smarter context, auto-thinking, streaming and honesty about outdated knowledge."""

import json

import httpx
import ollama
import pytest

import app
from core import memory_selector
from core.brain import OUTDATED_NOTE_NO_WEB, OUTDATED_NOTE_WEB, Brain
from core.context_selector import select_context
from core.router import detect_intent, math_expression, may_need_current_information, needs_deep_thinking
from llm import ollama_client
from llm.ollama_client import LLMResponseError, LLMTimeoutError, LLMUnavailableError, generate_stream
from llm.ollama_client import HealthReport
from memory import manager


@pytest.fixture
def _no_search_decision(monkeypatch):
    """These tests count the model calls of one answer; the extra "does this need a web search?" call is tested in test_spoken_and_search.py."""
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")


def quiet(**overrides):
    defaults = dict(generator=lambda _: "Answer.", extractor=lambda _: {"memories": []}, searcher=lambda _: [])
    return Brain(**{**defaults, **overrides})


def raise_(error):
    raise error


# ---------------------------------------------------------------- everyday phrasing

@pytest.mark.parametrize("message, answer", [
    ("what is 5 plus 3", "8"), ("whats 12 times 4?", "48"), ("calculate 100 divided by 8", "12.5"),
    ("15% of 80", "12.0"), ("add 12 and 30", "42"), ("subtract 5 from 20", "15"), ("multiply 6 by 7", "42"),
    ("divide 9 by 3", "3.0"), ("7 squared", "49"), ("what is 2 to the power of 10", "1024"), ("1,000 + 250", "1250"),
    ("5 x 3", "15"), ("what's 3.5 minus -2", "5.5"), ("Seal, what is 9 minus 4?", "5"),
])
def test_everyday_maths_uses_the_calculator(message, answer):
    assert detect_intent(message) == "calculator"
    assert quiet(generator=lambda _: pytest.fail("no model for maths")).chat(message) == answer


@pytest.mark.parametrize("message", ["what is 2fa", "what is love", "I have 2 cats and 3 dogs", "what is 5", "plus size fashion"])
def test_non_maths_is_not_sent_to_the_calculator(message):
    assert math_expression(message) is None and detect_intent(message) != "calculator"


@pytest.mark.parametrize("message, intent", [
    ("start a 5 minute timer", "timer_set"), ("remind me in 10 minutes to check the oven", "reminder_set"),
    ("set a timer for 1 hour 30 minutes", "timer_set"), ("how long is left", "timer_status"),
    ("is the timer done", "timer_status"), ("how much time is left on the timer", "timer_status"),
    ("cancel my timer", "timer_cancel"), ("set an alarm for 7am", "reminder_set"),
    ("remind me at 6pm to call mom", "reminder_set"), ("what day is today", "clock_date"),
    ("what's the date today", "clock_date"), ("what's the time in Tokyo", "world_time_unsupported"),
    ("what time is it", "clock_time"), ("what is the time now", "clock_time"),
    ("time to go", "llm"), ("what is a timer", "llm"), ("how much time has passed", "stopwatch_elapsed"),
])
def test_timer_alarm_and_clock_phrasing(message, intent):
    assert detect_intent(message) == intent


def test_a_reminder_in_minutes_is_a_real_stored_reminder_not_a_timer():
    brain = quiet(generator=lambda _: pytest.fail("no model"))
    reply = brain.chat("remind me in 10 minutes to check the oven")
    assert "check the oven" in reply and brain.timers.status() is None  # reminders replaced the old "can't set reminders" path
    assert [item.text for item in brain.reminders.all()] == ["check the oven"]


def test_alarms_are_real_reminders_now_not_declined():
    brain = quiet(generator=lambda _: pytest.fail("the model must not claim to set an alarm"))
    reply = brain.chat("set an alarm for 7am")
    assert "can't set alarms" not in reply and brain.reminders.all()[0].kind == "alarm"


def test_world_time_is_declined_honestly():
    reply = quiet(generator=lambda _: pytest.fail("the model must not guess other time zones")).chat("what time is it in Tokyo?")
    assert reply.startswith("I can only tell the time where I am.")


# ---------------------------------------------------------------- smarter context

def test_small_memory_is_always_available_to_the_model():
    memory = {"personal": {"name": "Daksh"}, "preferences": {"favorite_game": ["chess"]}}
    assert memory_selector.select_memory(memory, "suggest something fun to do this evening") == memory


def test_large_memory_falls_back_to_relevant_facts(monkeypatch):
    monkeypatch.setattr(memory_selector, "SMALL_MEMORY_MAX_FACTS", 2)
    memory = {"personal": {"name": "Daksh", "location": "Pune"}, "facts": {"villain": "Thanos"}}
    assert memory_selector.select_memory(memory, "what is my name") == {"personal": {"name": "Daksh"}}


def test_brain_prompt_includes_remembered_facts_without_keywords(isolated_sealos):
    manager.remember("preferences", "favorite_game", "chess")
    prompts = []
    quiet(generator=lambda prompt: prompts.append(prompt) or "Try chess.").chat("suggest something fun for tonight")
    assert "chess" in prompts[0][0]["content"]


def test_long_context_is_trimmed_but_keeps_the_latest_exchange():
    history = [{"role": "user", "content": "x" * 3000}, {"role": "assistant", "content": "y" * 3000},
               {"role": "user", "content": "short"}, {"role": "assistant", "content": "reply"}]
    assert select_context(history, "next", max_chars=1000) == history[-2:]
    assert select_context(history, "next") == history[-3:]


# ---------------------------------------------------------------- automatic thinking

@pytest.mark.parametrize("message, expected", [
    ("explain step by step how to solve x^2-4=0", True), ("plan a 3 day trip to Goa", True), ("compare python and rust", True),
    ("A train leaves at 3 pm going 60 km/h and another at 4 pm going 80 km/h, how long until it catches up?", True),
    ("why is the sky blue", False), ("tell me a joke", False), ("how many legs does a spider have", False),
])
def test_hard_questions_are_detected(message, expected):
    assert needs_deep_thinking(message) is expected


def fake_ollama(monkeypatch, *, content="Fine.", chunks=None):
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(chunks if chunks is not None else [{"message": {"content": content}, "done": True}])
        return {"message": {"content": content}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    return calls


@pytest.mark.usefixtures("_no_search_decision")
def test_brain_thinks_only_for_hard_questions(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_PLANNING", "off")  # planning (tests/test_planning.py) makes several calls
    calls = fake_ollama(monkeypatch)
    brain = Brain(extractor=lambda _: {"memories": []})
    assert brain.respond("plan a 3 day trip to Goa").used_thinking
    assert not brain.respond("tell me a joke").used_thinking
    assert [call["think"] for call in calls] == [True, False]


def test_think_off_setting_overrides_auto(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_THINK", "off")
    calls = fake_ollama(monkeypatch)
    Brain(extractor=lambda _: {"memories": []}).respond("plan a 3 day trip to Goa")
    assert calls[0]["think"] is False


# ---------------------------------------------------------------- streaming

def chunks(*pieces, thinking=()):
    out = [{"message": {"content": "", "thinking": t}} for t in thinking]
    out += [{"message": {"content": piece}} for piece in pieces]
    out.append({"message": {"content": ""}, "done": True, "eval_count": len(pieces), "eval_duration": 1_000_000_000})
    return out


def test_stream_yields_pieces_and_ignores_hidden_thinking(monkeypatch):
    calls = fake_ollama(monkeypatch, chunks=chunks("The sky ", "is blue.", thinking=["hmm", "ok"]))
    assert list(generate_stream([])) == ["The sky ", "is blue."]
    assert calls[0]["stream"] is True


def test_stream_hides_inline_think_blocks(monkeypatch):
    fake_ollama(monkeypatch, chunks=chunks("<thi", "nk>secret plan", "</think>\n\n", "Paris", "."))
    assert "".join(generate_stream([])) == "Paris."


def test_stream_passes_text_that_only_starts_like_a_tag(monkeypatch):
    fake_ollama(monkeypatch, chunks=chunks("<", "b>bold</b>"))
    assert "".join(generate_stream([])) == "<b>bold</b>"


def test_empty_stream_is_retried_once_without_streaming(monkeypatch, caplog):
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(chunks("  ", thinking=["only thinking"]))
        return {"message": {"content": "Recovered answer."}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    assert list(generate_stream([])) == ["Recovered answer."]
    assert [call.get("stream", False) for call in calls] == [True, False]
    assert "chunks=" in caplog.text and "thinking_chars=13" in caplog.text


def test_empty_stream_and_empty_retry_is_an_error(monkeypatch):
    fake_ollama(monkeypatch, content="  ", chunks=chunks("  "))
    with pytest.raises(LLMResponseError):
        list(generate_stream([]))


def test_unclosed_inline_thinking_falls_back_to_a_complete_answer(monkeypatch):
    def chat(**kwargs):
        if kwargs.get("stream"):
            return iter(chunks("<think>", "never closed"))
        return {"message": {"content": "Plain answer."}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    assert "".join(generate_stream([])) == "Plain answer."


def test_stream_failures_are_classified(monkeypatch):
    def broken(**_kwargs):
        yield {"message": {"content": "Half an "}}
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(ollama_client, "chat", broken)
    stream = generate_stream([])
    assert next(stream) == "Half an "
    with pytest.raises(LLMTimeoutError):
        next(stream)
    monkeypatch.setattr(ollama_client, "chat", lambda **_: raise_(ConnectionError("refused")))
    with pytest.raises(LLMUnavailableError):
        list(generate_stream([]))


def test_stream_retries_without_think_for_models_that_reject_it(monkeypatch):
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        if "think" in kwargs:
            raise ollama.ResponseError('"llama3" does not support thinking', 400)
        return iter(chunks("ok"))

    monkeypatch.setattr(ollama_client, "chat", chat)
    assert "".join(generate_stream([])) == "ok"
    assert len(calls) == 2 and "think" not in calls[1]


def test_brain_streams_and_saves_the_full_answer(isolated_sealos, monkeypatch):
    fake_ollama(monkeypatch, chunks=chunks("Hello ", "there."))
    shown = []
    result = Brain(extractor=lambda _: {"memories": []}).respond("hi", on_text=shown.append)
    assert shown[0] == "Hello " and "".join(shown) == "Hello there." and result.streamed and result.text == "Hello there."
    saved = manager.load_history()[-1]
    assert {"role": saved["role"], "content": saved["content"]} == {"role": "assistant", "content": "Hello there."} and saved["at"]


def test_brain_stream_failure_is_reported_and_not_saved(isolated_sealos, monkeypatch):
    def broken(**_kwargs):
        yield {"message": {"content": "Half an "}}
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(ollama_client, "chat", broken)
    shown = []
    result = Brain(extractor=lambda _: {"memories": []}).respond("hi", on_text=shown.append)
    assert shown == ["Half an "] and result.error == "LLMTimeoutError" and not result.streamed
    assert manager.load_history() == []


def test_terminal_streams_the_answer(isolated_sealos, monkeypatch, capsys):
    fake_ollama(monkeypatch, chunks=chunks("Hello ", "there."))
    inputs = iter(["hi", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    brain = lambda: Brain(extractor=lambda _: {"memories": []})
    assert app.main(brain_factory=brain, health_check=lambda _s: HealthReport("ok", "ok", "h", "m")) == 0
    assert "Seal: Hello there.\n" in capsys.readouterr().out


def test_terminal_explains_an_answer_that_broke_off(isolated_sealos, monkeypatch, capsys):
    def broken(**_kwargs):
        yield {"message": {"content": "Half an "}}
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(ollama_client, "chat", broken)
    inputs = iter(["hi", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    app.main(brain_factory=lambda: Brain(extractor=lambda _: {"memories": []}),
             health_check=lambda _s: HealthReport("ok", "ok", "h", "m"))
    output = capsys.readouterr().out
    assert "Seal: Half an" in output and LLMTimeoutError.user_message in output


# ---------------------------------------------------------------- honest about outdated knowledge

@pytest.mark.parametrize("message, expected", [
    ("who is the president of France?", True), ("who won the last world cup", True), ("what is the latest iphone?", True),
    ("what's the price of gold?", True), ("what happened in 2025?", True), ("why is the sky blue?", False),
    ("who is my friend?", False), ("what is my current project", False), ("this week has been recent chaos", False),
    ("who is Albert Einstein?", False), ("who won the 1983 cricket world cup", False), ("who was the president of France in 1990?", False),
    ("who won the 2022 world cup?", False), ("who is the current captain since 2019?", True),
])
def test_time_sensitive_questions_are_detected(message, expected):
    assert may_need_current_information(message) is expected


def test_time_sensitive_answer_gets_a_note_but_history_stays_clean(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")  # nobody to ask: the answer stays unchecked, with the note
    result = quiet(generator=lambda _: "It is Mr X.").respond("who is the president of France?")
    assert result.outdated_note == OUTDATED_NOTE_WEB
    assert result.display_text() == f"It is Mr X.\n\n{OUTDATED_NOTE_WEB}"
    assert manager.load_history()[-1]["content"] == "It is Mr X."


def test_outdated_note_mentions_when_web_search_is_off(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")
    assert quiet().respond("who is the president of France?").outdated_note == OUTDATED_NOTE_NO_WEB


def test_web_backed_answers_get_no_outdated_note(isolated_sealos):
    brain = quiet(searcher=lambda _: [{"title": "T", "url": "https://example.com/a", "snippet": "S"}])
    assert brain.respond("look up who is the president of France").outdated_note is None


def test_streamed_answer_prints_notes_after_the_text(isolated_sealos, monkeypatch, capsys):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")
    fake_ollama(monkeypatch, chunks=chunks("It is ", "Mr X."))
    inputs = iter(["who is the president of France?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    app.main(brain_factory=lambda: Brain(extractor=lambda _: {"memories": []}),
             health_check=lambda _s: HealthReport("ok", "ok", "h", "m"))
    assert f"Seal: It is Mr X.\n\n{OUTDATED_NOTE_WEB}" in capsys.readouterr().out
