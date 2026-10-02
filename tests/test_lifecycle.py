"""Data lifecycle: old history is archived instead of deleted; newer file formats are never overwritten."""

import json
from datetime import datetime, timezone

import pytest

from core.brain import Brain
from memory import manager

OCT = datetime(2026, 10, 2, tzinfo=timezone.utc)
NOV = datetime(2026, 11, 1, tzinfo=timezone.utc)


def messages(start, count):
    return [{"role": "user", "content": f"m{index}"} for index in range(start, start + count)]


def archive_entries(user_dir, month):
    return json.loads((user_dir / "history-archive" / f"{month}.json").read_text(encoding="utf-8"))["entries"]


def test_history_over_the_limit_is_archived_not_deleted(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_HISTORY_LIMIT", "4")
    manager.save_history(messages(0, 6), now=OCT)
    assert manager.load_history() == messages(2, 4)
    assert archive_entries(isolated_sealos, "2026-10") == messages(0, 2)


def test_archive_appends_in_order_and_splits_by_month(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_HISTORY_LIMIT", "2")
    history = messages(0, 3)
    manager.save_history(history, now=OCT)
    history = [*manager.load_history(), *messages(3, 2)]
    manager.save_history(history, now=OCT)
    history = [*manager.load_history(), *messages(5, 1)]
    manager.save_history(history, now=NOV)
    assert archive_entries(isolated_sealos, "2026-10") == messages(0, 3)
    assert archive_entries(isolated_sealos, "2026-11") == messages(3, 1)
    assert manager.load_history() == messages(4, 2)
    assert manager.load_history_archive() + manager.load_history() == messages(0, 6)


def test_nothing_is_archived_under_the_limit(isolated_sealos):
    manager.save_history(messages(0, 3), now=OCT)
    assert not (isolated_sealos / "history-archive").exists()
    assert manager.load_history_archive() == []


def test_brain_conversation_beyond_limit_keeps_every_message(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_HISTORY_LIMIT", "4")
    brain = Brain(generator=lambda _: "ok", extractor=lambda _: {"memories": []}, searcher=lambda _: [])
    for index in range(5):
        brain.chat(f"question {index}")
    everything = manager.load_history_archive() + manager.load_history()
    assert [entry["content"] for entry in everything if entry["role"] == "user"] == [f"question {i}" for i in range(5)]
    assert len(manager.load_history()) == 4


def test_failed_archive_write_leaves_history_untouched(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_HISTORY_LIMIT", "2")
    manager.save_history(messages(0, 2), now=OCT)
    before = (isolated_sealos / "history.json").read_bytes()
    monkeypatch.setattr(manager, "_archive_history", lambda entries, month: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        manager.save_history(messages(0, 4), now=OCT)
    assert (isolated_sealos / "history.json").read_bytes() == before


def test_damaged_archive_is_preserved_and_archiving_continues(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_HISTORY_LIMIT", "2")
    archive = isolated_sealos / "history-archive" / "2026-10.json"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b'{"schema_version": 1, "entries": [')
    manager.save_history(messages(0, 3), now=OCT)
    assert archive_entries(isolated_sealos, "2026-10") == messages(0, 1)
    preserved = list((archive.parent / manager.RECOVERY_DIR_NAME).glob("2026-10.json.corrupt-*"))
    assert len(preserved) == 1 and preserved[0].read_bytes() == b'{"schema_version": 1, "entries": ['


def test_newer_history_format_is_refused_and_left_untouched(isolated_sealos):
    isolated_sealos.mkdir(parents=True)
    original = b'{"schema_version": 9, "entries": [], "future": true}'
    (isolated_sealos / "history.json").write_bytes(original)
    with pytest.raises(manager.PersistenceError, match="newer SealOS"):
        manager.load_history()
    reply = Brain(generator=lambda _: "ok", extractor=lambda _: {"memories": []}).chat("hello")
    assert reply.startswith("ok") and "couldn't save" in reply
    assert (isolated_sealos / "history.json").read_bytes() == original


@pytest.mark.parametrize("version", [b'"1"', b"0", b"false", b"null"])
def test_unrecognised_history_version_is_quarantined(isolated_sealos, version):
    isolated_sealos.mkdir(parents=True)
    original = b'{"schema_version": ' + version + b', "entries": []}'
    (isolated_sealos / "history.json").write_bytes(original)
    assert manager.load_history() == []
    preserved = list((isolated_sealos / manager.RECOVERY_DIR_NAME).glob("history.json.corrupt-*"))
    assert len(preserved) == 1 and preserved[0].read_bytes() == original
