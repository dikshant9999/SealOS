"""App-ready core: structured results for any interface, and logs written to a file."""

import logging

import pytest

import app
from core.brain import HISTORY_NOT_SAVED_NOTE, Brain, ChatResult
from core.config import load_settings
from core.logging_setup import configure_logging
from llm.ollama_client import HealthReport, LLMTimeoutError


def brain(**overrides):
    defaults = dict(generator=lambda _: "Answer.", extractor=lambda _: {"memories": []}, searcher=lambda _: [
        {"title": "T", "url": "https://example.com/a", "snippet": "S"}])
    return Brain(**{**defaults, **overrides})


def raise_(error):
    raise error


def test_normal_reply_result(isolated_sealos):
    result = brain().respond("explain rainbows")
    assert result == ChatResult("Answer.", "llm", saved_to_history=True)


def test_tool_result_is_not_saved_and_needs_no_model():
    result = brain(generator=lambda _: pytest.fail("no model")).respond("2 + 3")
    assert result.text == "5" and result.intent == "calculator" and not result.saved_to_history


def test_web_result_reports_web_use(isolated_sealos):
    result = brain().respond("search for rainbows")
    assert result.used_web and result.saved_to_history and result.intent == "web"


def test_llm_failure_result_names_the_error():
    result = brain(generator=lambda _: raise_(LLMTimeoutError("slow"))).respond("hello")
    assert result.error == "LLMTimeoutError" and result.text == LLMTimeoutError.user_message
    assert not result.saved_to_history and not result.history_save_failed


def test_history_failure_is_a_flag_not_part_of_the_text():
    result = brain(history_saver=lambda _: raise_(OSError("disk full"))).respond("hello")
    assert result.text == "Answer." and result.history_save_failed
    assert result.display_text() == f"Answer.\n\n{HISTORY_NOT_SAVED_NOTE}"


def test_remember_result_lists_what_was_remembered(isolated_sealos):
    result = brain(extractor=lambda _: {"memories": [{"category": "personal", "key": "name", "value": "Daksh"}]}).respond(
        "remember that my name is Daksh")
    assert result.remembered == (("personal", "name", "Daksh"),) and result.saved_to_history


def test_chat_returns_the_display_text():
    b = brain(history_saver=lambda _: raise_(OSError("disk full")))
    assert b.chat("hello") == b.respond("hello").display_text()


def test_logs_go_to_a_file_and_only_errors_to_the_console(isolated_sealos, capsys):
    settings = load_settings()
    log_path = configure_logging(settings)
    assert log_path == settings.data_dir / "logs" / "sealos.log"
    logging.getLogger("sealos.test").warning("a warning for the file")
    logging.getLogger("sealos.test").error("an error for both")
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = log_path.read_text(encoding="utf-8")
    assert "a warning for the file" in text and "an error for both" in text
    console = capsys.readouterr().err
    assert "an error for both" in console and "a warning for the file" not in console


def test_configuring_logging_twice_does_not_duplicate_handlers():
    settings = load_settings()
    configure_logging(settings)
    configure_logging(settings)
    sealos_handlers = [h for h in logging.getLogger().handlers if getattr(h, "_sealos_handler", False)]
    assert len(sealos_handlers) == 2


def test_unwritable_log_folder_falls_back_to_console(isolated_sealos, monkeypatch):
    settings = load_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "logs").write_text("a file where the folder should be")
    assert configure_logging(settings) is None


def test_app_writes_startup_warnings_to_the_log_file(isolated_sealos, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: "quit")
    assert app.main(health_check=lambda _settings: HealthReport("ok", "fine", "h", "m")) == 0
    assert (load_settings().data_dir / "logs" / "sealos.log").exists()
