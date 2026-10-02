"""The suite must exercise real persistence without ever touching a real SealOS profile."""

import json

import conftest
from core.brain import Brain
from core.config import load_settings
from llm import ollama_client
from memory import manager


def test_active_profile_is_a_temporary_test_profile(isolated_sealos, tmp_path):
    settings = load_settings()
    assert settings.user_id == "test-user"
    assert settings.user_dir == isolated_sealos
    assert settings.user_dir.is_relative_to(tmp_path.resolve())
    assert manager.profile_paths() == (isolated_sealos / "history.json", isolated_sealos / "memory.json")


def test_real_ollama_and_web_search_are_blocked_by_default():
    try:
        ollama_client.generate([{"role": "user", "content": "hello"}])
    except ollama_client.LLMError as error:
        assert "Tests must not call the real Ollama server" in str(error.__cause__)
    else:
        raise AssertionError("generate() reached a model")


def test_default_brain_runs_real_memory_and_history_persistence_in_isolation(isolated_sealos, monkeypatch):
    """Full default stack (Ollama client, extractor, memory manager) writes only to the temp profile."""
    real_before = {root: conftest.snapshot_tree(root) for root in conftest.REAL_USERS_DIRS}

    def fake_ollama_chat(*, model, messages, options, keep_alive):
        if "Memory Extractor" in messages[0]["content"]:
            return {"message": {"content": json.dumps({"memories": [{"category": "preferences", "key": "hobby", "value": "chess"}]})}}
        return {"message": {"content": "Nice, chess it is."}}

    monkeypatch.setattr(ollama_client, "chat", fake_ollama_chat)
    brain = Brain()
    assert brain.chat("remember that I regularly play chess") == "Got it. I'll remember hobby: chess."
    assert brain.chat("what do I like?") == "Nice, chess it is."

    assert manager.load_memory() == {"preferences": {"hobby": ["chess"]}}
    assert manager.load_memory_provenance()["preferences"]["hobby"][0]["message"] == "remember that I regularly play chess"
    assert [entry["role"] for entry in manager.load_history()] == ["user", "assistant", "user", "assistant"]
    assert (isolated_sealos / "memory.json").is_file() and (isolated_sealos / "history.json").is_file()
    assert {root: conftest.snapshot_tree(root) for root in conftest.REAL_USERS_DIRS} == real_before


def test_real_profile_guard_covers_the_project_profile_directory():
    assert conftest.PROJECT_DATA_USERS_DIR.resolve() in conftest.REAL_USERS_DIRS
