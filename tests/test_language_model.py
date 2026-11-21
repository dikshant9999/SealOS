"""Phase 2: an optional second model for Hindi and Hinglish."""

import pytest

from core.brain import Brain
from core.config import read_config_file, load_settings
from llm import ollama_client


@pytest.fixture(autouse=True)
def _no_search_decision(monkeypatch):
    """These tests count the model calls of one answer; the extra "does this need a web search?" call is tested in test_spoken_and_search.py."""
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")

HARD_HINGLISH = "1240 ko 3 logon mein baanto aur 10% tip jodo, step by step batao har ek ko kitna dena hoga"


def record_models(monkeypatch, reply="OK"):
    models = []

    def chat(**kwargs):
        models.append(kwargs["model"])
        system = kwargs["messages"][0]["content"]
        text = reply if "Checking step" in system else "Har ek 454.67 dega."
        if kwargs.get("stream"):
            return iter([{"message": {"content": text}}, {"message": {"content": ""}, "done": True}])
        return {"message": {"content": text}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    return models


def brain():
    return Brain(extractor=lambda _: {"memories": []})


def test_setting_is_off_by_default(tmp_path):
    assert load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path)}).language_model is None
    assert load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_LANGUAGE_MODEL": " llama3.1:8b "}).language_model == "llama3.1:8b"


def test_setting_in_the_settings_file(tmp_path):
    config = tmp_path / "sealos.toml"
    config.write_text('language_model = "llama3.1:8b"\n', encoding="utf-8")
    assert read_config_file(config) == {"SEALOS_LANGUAGE_MODEL": "llama3.1:8b"}


@pytest.mark.parametrize("message, model", [
    ("mujhe ek chhota sa joke sunao", "llama3.1:8b"), ("आसमान नीला क्यों है?", "llama3.1:8b"), ("tell me a joke", "qwen3:8b"),
])
def test_hindi_and_hinglish_go_to_the_language_model(isolated_sealos, monkeypatch, message, model):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    models = record_models(monkeypatch)
    brain().respond(message, on_text=lambda _: None)
    assert models == [model]


def test_without_the_setting_everything_uses_the_main_model(isolated_sealos, monkeypatch):
    models = record_models(monkeypatch)
    brain().respond("mujhe ek chhota sa joke sunao", on_text=lambda _: None)
    assert models == ["qwen3:8b"]


def test_a_fixed_language_sends_every_message_to_the_language_model(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    monkeypatch.setenv("SEALOS_LANGUAGE", "Hindi")
    models = record_models(monkeypatch)
    brain().respond("tell me a joke", on_text=lambda _: None)
    assert models == ["llama3.1:8b"]


def test_hard_hinglish_questions_are_reasoned_by_the_main_model_and_worded_by_the_language_model(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    monkeypatch.setenv("SEALOS_PLANNING", "on")
    models = record_models(monkeypatch, reply="Har ek dost 454.67 rupaye dega.")
    result = brain().respond(HARD_HINGLISH, on_text=lambda _: None)
    assert models == ["qwen3:8b", "qwen3:8b", "llama3.1:8b"]  # plan, draft, check
    assert result.text == "Har ek dost 454.67 rupaye dega." and result.revised


def test_the_next_english_message_goes_back_to_the_main_model(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    models = record_models(monkeypatch)
    seal = brain()
    seal.respond("mujhe ek chhota sa joke sunao", on_text=lambda _: None)
    seal.respond("tell me a joke", on_text=lambda _: None)
    assert models == ["llama3.1:8b", "qwen3:8b"]


def record_tool_calls(monkeypatch, draft, rewrite):
    calls = []

    def chat(**kwargs):
        calls.append((kwargs["model"], kwargs.get("think")))
        text = rewrite if "Rewriting step" in kwargs["messages"][0]["content"] else draft
        return iter([{"message": {"content": text}}, {"message": {"content": ""}, "done": True}]) if kwargs.get("stream") else {"message": {"content": text}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    return calls


def test_hinglish_maths_is_drafted_by_the_main_model_with_thinking_then_reworded(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    calls = record_tool_calls(monkeypatch, "Each gets 454.67.", "Har ek ko 454.67 milega.")
    seen = []
    result = brain().respond("1240 ko 3 logon mein baanto aur 10% tip jodo", on_text=seen.append)
    assert [model for model, _ in calls] == ["qwen3:8b", "llama3.1:8b"]
    assert calls[0][1] is True
    assert result.text == "Har ek ko 454.67 milega." and "".join(seen) == "Har ek ko 454.67 milega."


def test_a_rewrite_that_changes_a_number_is_dropped(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    record_tool_calls(monkeypatch, "Each gets 454.67.", "Har ek ko 500.14 milega.")
    assert brain().respond("1240 ko 3 logon mein baanto aur 10% tip jodo", on_text=lambda _: None).text == "Each gets 454.67."


def test_english_tool_questions_think_and_skip_the_rewrite(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    calls = record_tool_calls(monkeypatch, "It is 360.", "unused")
    assert brain().respond("split 1240 between 3 people and add a 10% tip", on_text=lambda _: None).text == "It is 360."
    assert calls == [("qwen3:8b", True)]


def test_rewritten_answer_keeps_every_draft_number():
    from core.planner import rewritten_answer
    assert rewritten_answer("It is 1,240.50 total", "Kul 1240.50 hai") == "Kul 1240.50 hai"
    assert rewritten_answer("It is 360", "Kul 36 hai") == "It is 360"
    assert rewritten_answer("It is 360", "  ") == "It is 360"
