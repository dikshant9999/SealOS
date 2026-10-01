"""Test isolation for SealOS.

Every test runs against a fresh temporary profile, with the real Ollama client and web search
replaced by stubs that refuse to run. A session-level guard fails the run if any file under the
real profile data directory changed while the tests ran.
"""

import hashlib
import os
from pathlib import Path

import pytest

from commands import web_search as web_search_module
from core.config import ConfigurationError, load_settings
from llm import ollama_client
from memory import manager

PROJECT_DATA_USERS_DIR = Path(__file__).resolve().parent / "data" / "users"


def real_users_dirs() -> set[Path]:
    """Directories that may hold real profiles: the project default and any configured data dir."""
    directories = {PROJECT_DATA_USERS_DIR.resolve()}
    try:
        directories.add((load_settings(environ=dict(os.environ)).data_dir / "users").resolve())
    except ConfigurationError:
        pass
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


@pytest.fixture(scope="session", autouse=True)
def real_profile_guard():
    """Fail the session if the suite changed anything in a real profile directory."""
    before = {root: snapshot_tree(root) for root in REAL_USERS_DIRS}
    yield before
    after = {root: snapshot_tree(root) for root in REAL_USERS_DIRS}
    assert after == before, "The test suite modified real SealOS user data."


def _blocked_ollama_chat(**_kwargs):
    raise RuntimeError("Tests must not call the real Ollama server; monkeypatch ollama_client.chat instead.")


class _BlockedDDGS:
    def __init__(self, *_args, **_kwargs):
        raise RuntimeError("Tests must not perform real web searches.")


@pytest.fixture(autouse=True)
def isolated_sealos(tmp_path, monkeypatch):
    """Point SealOS at a temporary profile and block external services for every test."""
    for name in list(os.environ):
        if name.startswith("SEALOS_"):
            monkeypatch.delenv(name)
    data_dir = tmp_path / "sealos-data"
    monkeypatch.setenv("SEALOS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SEALOS_USER_ID", "test-user")
    monkeypatch.setattr(ollama_client, "chat", _blocked_ollama_chat)
    monkeypatch.setattr(web_search_module, "DDGS", _BlockedDDGS)
    monkeypatch.setattr(manager, "_recovery_notices", [])

    user_dir = load_settings().user_dir
    assert user_dir.is_relative_to(tmp_path.resolve())
    assert not any(user_dir.is_relative_to(root) for root in REAL_USERS_DIRS)
    return user_dir
