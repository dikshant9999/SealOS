"""Optional sealos.toml settings file: applied under environment variables, validated like them."""

from pathlib import Path

import pytest

from core.config import CONFIG_FILE_KEYS, ConfigurationError, load_settings, read_config_file

EXAMPLE = Path(__file__).resolve().parent.parent / "sealos.example.toml"


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "sealos.toml"
    path.parent.mkdir()
    monkeypatch.setenv("SEALOS_CONFIG_FILE", str(path))
    return path


def test_file_values_are_applied(config_file):
    config_file.write_text('model = "qwen3:1.7b"\nweb_search = false\nllm_timeout_seconds = 60\ntimezone = "Asia/Kolkata"\n')
    settings = load_settings()
    assert settings.model == "qwen3:1.7b" and settings.web_search_enabled is False
    assert settings.llm_timeout_seconds == 60 and settings.timezone == "Asia/Kolkata"


def test_environment_variables_override_the_file(config_file, monkeypatch):
    config_file.write_text('model = "qwen3:1.7b"\nweb_search = false\n')
    monkeypatch.setenv("SEALOS_MODEL", "qwen3:8b")
    settings = load_settings()
    assert settings.model == "qwen3:8b" and settings.web_search_enabled is False


def test_relative_data_dir_is_relative_to_the_file(config_file, monkeypatch):
    monkeypatch.delenv("SEALOS_DATA_DIR")
    config_file.write_text('data_dir = "my-data"\n')
    assert load_settings().data_dir == (config_file.parent / "my-data").resolve()


def test_missing_file_is_fine(config_file):
    assert load_settings().model == "qwen3:8b"


@pytest.mark.parametrize("content, message", [
    ("model = ", "not valid TOML"),
    ('modle = "x"', "Unknown setting"),
    ("web_search = [1, 2]", "must be text, a number or true/false"),
    ('timezone = "Mars/Base"', "SEALOS_TIMEZONE"),
    ("llm_timeout_seconds = 0", "SEALOS_LLM_TIMEOUT_SECONDS"),
])
def test_invalid_files_stop_with_a_clear_message(config_file, content, message):
    config_file.write_text(content)
    with pytest.raises(ConfigurationError, match=message):
        load_settings()


def test_explicit_environment_mapping_ignores_the_file(config_file):
    config_file.write_text('model = "from-file"\n')
    assert load_settings(environ={}).model == "qwen3:8b"


def test_example_file_is_valid_and_documents_every_setting():
    assert read_config_file(EXAMPLE) == {}
    text = EXAMPLE.read_text(encoding="utf-8")
    for key in CONFIG_FILE_KEYS:
        assert f"# {key} =" in text


def test_example_file_works_when_uncommented(tmp_path, monkeypatch):
    uncommented = "\n".join(line[2:] if any(line.startswith(f"# {key} =") for key in CONFIG_FILE_KEYS) else line
                            for line in EXAMPLE.read_text(encoding="utf-8").splitlines())
    path = tmp_path / "sealos.toml"
    path.write_text(uncommented, encoding="utf-8")
    monkeypatch.setenv("SEALOS_CONFIG_FILE", str(path))
    monkeypatch.delenv("SEALOS_USER_ID")
    monkeypatch.delenv("SEALOS_DATA_DIR")
    settings = load_settings()
    assert settings.model == "qwen3:8b" and settings.web_search_enabled and settings.history_limit == 200
    assert settings.data_dir == (tmp_path / "data").resolve()


def test_requirements_declare_direct_dependencies():
    text = (Path(__file__).resolve().parent.parent / "requirements.txt").read_text(encoding="utf-8")
    for package in ("ollama", "httpx", "ddgs", "tzdata", "tomli", "pytest"):
        assert package in text
