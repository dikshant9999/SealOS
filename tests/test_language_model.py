"""Phase 2: an optional second model for Hindi and Hinglish."""

import pytest

from core.brain import Brain
from core.config import read_config_file, load_settings
from llm import ollama_client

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


def test_hinglish_maths_stays_with_the_main_model_and_its_calculator(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_LANGUAGE_MODEL", "llama3.1:8b")
    models = record_models(monkeypatch)
    brain().respond("1240 ko 3 logon mein baanto aur 10% tip jodo", on_text=lambda _: None)
    assert models == ["qwen3:8b"]
