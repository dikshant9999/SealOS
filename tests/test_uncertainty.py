"""Phase 2: honest when unsure, and never guessing the user's own details."""

import pytest

from core import planner
from core.brain import Brain
from core.prompt_builder import ABOUT_USER, SYSTEM_PROMPT, build_prompt
from core.router import asks_about_user
from llm import ollama_client


@pytest.mark.parametrize("message", [
    "what is my sister's name", "what's my favourite game?", "who is my best friend", "when is my birthday", "who am i",
    "how old am i", "where do I live", "do you know my name", "do you remember what i like",
    "meri behen ka naam kya hai", "mera birthday kab hai", "main kaun hoon", "मेरा नाम क्या है", "मैं कौन हूँ",
])
def test_questions_about_the_user(message):
    assert asks_about_user(message)


@pytest.mark.parametrize("message", [
    "what is the capital of France", "tell me a joke", "what is my share if the bill is 1240 for 3 people",
    "mera mood kharab hai", "kya tum meri madad karoge", "mera mood kharab hai, kya karun", "remember that my sister is Asha", "who is the president of India", "my name is Daksh",
])
def test_other_messages_are_not_about_the_user(message):
    assert not asks_about_user(message)


def test_questions_about_the_user_must_not_be_guessed():
    system = build_prompt({}, [], "what is my sister's name")[0]["content"]
    assert ABOUT_USER in system and "Never guess personal details" in system


def test_saved_facts_are_still_offered_for_such_questions():
    system = build_prompt({"personal": {"sister_name": "Asha"}}, [], "what is my sister's name")[0]["content"]
    assert ABOUT_USER in system and '"Asha"' in system


def test_general_questions_get_no_such_rule():
    assert ABOUT_USER not in build_prompt({}, [], "what is the capital of France")[0]["content"]


def test_seal_says_when_it_is_not_sure_and_does_not_invent_units():
    assert "I'm not certain, but" in SYSTEM_PROMPT and "Do not hedge things you know well" in SYSTEM_PROMPT
    assert "Do not add currency symbols, units" in SYSTEM_PROMPT


def test_the_self_check_flags_unsure_claims():
    assert "not sure" in planner.REVIEW_INSTRUCTIONS


def test_brain_sends_the_rule_to_the_model(isolated_sealos, monkeypatch):
    prompts = []

    def chat(**kwargs):
        prompts.append(kwargs["messages"][0]["content"])
        return iter([{"message": {"content": "I don't know your sister's name yet."}, "done": True}])

    monkeypatch.setattr(ollama_client, "chat", chat)
    result = Brain(extractor=lambda _: {"memories": []}).respond("what is my sister's name", on_text=lambda _: None)
    assert ABOUT_USER in prompts[0] and result.text == "I don't know your sister's name yet."


def test_seal_talks_like_a_friend_but_stays_honest_about_being_an_ai():
    assert "warm, helpful friend" in SYSTEM_PROMPT and "laugh along" in SYSTEM_PROMPT and "encourage them" in SYSTEM_PROMPT
    assert 'Never say "As an AI"' in SYSTEM_PROMPT and "like JARVIS" in SYSTEM_PROMPT
    assert "sincerely asks whether you are human or an AI, say honestly" in SYSTEM_PROMPT
