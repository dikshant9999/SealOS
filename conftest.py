"""Test isolation for SealOS.

Every test runs against a fresh temporary profile, with the real Ollama client and web search
replaced by stubs that refuse to run. A session-level guard fails the run if any file under the
real profile data directory changed while the tests ran.

Tests marked ``live_ollama`` still get a temporary profile but may reach a real local Ollama
server. They are skipped unless SEALOS_LIVE_OLLAMA=1 is set.
"""

import hashlib
import logging
import os
from pathlib import Path

import pytest

from commands import web_search as web_search_module
from core.config import ConfigurationError, load_settings
from llm import ollama_client
from memory import manager

PROJECT_DATA_USERS_DIR = Path(__file__).resolve().parent / "data" / "users"
# SEALOS_* settings as they were before any test cleared them (used only by live_ollama tests).
ORIGINAL_SEALOS_ENV = {name: value for name, value in os.environ.items() if name.startswith("SEALOS_")}


def real_settings():
    """The user's real settings (environment + sealos.toml), read before any test changes them."""
    try:
        return load_settings()
    except ConfigurationError:
        return None


REAL_SETTINGS = real_settings()


def real_users_dirs() -> set[Path]:
    """Directories that may hold real profiles: the project default and any configured data dir."""
    directories = {PROJECT_DATA_USERS_DIR.resolve()}
    if REAL_SETTINGS is not None:
        directories.add((REAL_SETTINGS.data_dir / "users").resolve())
    return directories


def snapshot_tree(root: Path) -> dict[str, tuple]:
    """Record every directory and file (size, mtime, SHA-256) under root without modifying anything."""
    if not root.exists():
        return {}
    snapshot = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_dir():
            snapshot[relative] = ("dir",)
        elif path.is_file():
            stat = path.stat()
            snapshot[relative] = ("file", stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
    return snapshot


REAL_USERS_DIRS = real_users_dirs()


def pytest_configure(config):
    config.addinivalue_line("markers", "live_ollama: needs a real local Ollama server; runs only with SEALOS_LIVE_OLLAMA=1")


def pytest_collection_modifyitems(config, items):
    if ORIGINAL_SEALOS_ENV.get("SEALOS_LIVE_OLLAMA") == "1":
        return
    skip = pytest.mark.skip(reason="set SEALOS_LIVE_OLLAMA=1 to run tests against a real local Ollama server")
    for item in items:
        if "live_ollama" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def real_profile_guard():
    """Fail the session if the suite changed anything in a real profile directory."""
    before = {root: snapshot_tree(root) for root in REAL_USERS_DIRS}
    yield before
    after = {root: snapshot_tree(root) for root in REAL_USERS_DIRS}
    assert after == before, "The test suite modified real SealOS user data."


def _blocked_ollama_chat(**_kwargs):
    raise RuntimeError("Tests must not call the real Ollama server; monkeypatch ollama_client.chat instead.")


def _blocked_ollama_client(*_args, **_kwargs):
    raise RuntimeError("Tests must not create a real Ollama client; inject a fake client instead.")


class _BlockedDDGS:
    def __init__(self, *_args, **_kwargs):
        raise RuntimeError("Tests must not perform real web searches.")


@pytest.fixture(autouse=True)
def isolated_sealos(request, tmp_path, monkeypatch):
    """Point SealOS at a temporary profile and block external services for every test."""
    for name in list(os.environ):
        if name.startswith("SEALOS_"):
            monkeypatch.delenv(name)
    data_dir = tmp_path / "sealos-data"
    monkeypatch.setenv("SEALOS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SEALOS_USER_ID", "test-user")
    monkeypatch.setenv("SEALOS_CONFIG_FILE", str(tmp_path / "no-sealos.toml"))  # ignore the real settings file
    monkeypatch.setenv("SEALOS_NOTICE", "off")  # noticing makes an extra model call; tests that need it turn it on
    if request.node.get_closest_marker("live_ollama") is None:
        monkeypatch.setattr(ollama_client, "chat", _blocked_ollama_chat)
        monkeypatch.setattr(ollama_client, "create_client", _blocked_ollama_client)
    monkeypatch.setattr(web_search_module, "DDGS", _BlockedDDGS)
    monkeypatch.setattr(manager, "_recovery_notices", [])

    user_dir = load_settings().user_dir
    assert user_dir.is_relative_to(tmp_path.resolve())
    assert not any(user_dir.is_relative_to(root) for root in REAL_USERS_DIRS)
    yield user_dir
    # Close log handlers that app.main() attached for this test's temporary data folder.
    root_logger = logging.getLogger()
    for handler in [h for h in root_logger.handlers if getattr(h, "_sealos_handler", False)]:
        root_logger.removeHandler(handler)
        handler.close()
