"""Damaged, legacy and versioned profile state must load safely and never be silently destroyed."""

import json
from pathlib import Path

import pytest

import app
from core.brain import Brain
from memory import manager

HISTORY = [{"role": "user", "content": f"message {index}"} for index in range(82)]


def recovery_files(user_dir: Path, name: str) -> list[Path]:
    recovery_dir = user_dir / manager.RECOVERY_DIR_NAME
    return sorted(recovery_dir.glob(f"{name}.*")) if recovery_dir.is_dir() else []


def write_bytes(path: Path, data: bytes) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def assert_quarantined(user_dir: Path, name: str, original: bytes) -> Path:
    preserved = recovery_files(user_dir, name)
    assert len(preserved) == 1
    assert preserved[0].read_bytes() == original
    assert ".corrupt-" in preserved[0].name
    assert not (user_dir / name).exists()
    return preserved[0]


DAMAGED_CASES = {
    "truncated": json.dumps(HISTORY).encode()[:-7],
    "malformed": b'{"schema_version": 1, "entries": [ {"role": "user", content: oops} ]}',
    "empty": b"",
    "whitespace": b"  \r\n",
    "invalid_utf8": b'[{"role": "user", "content": "\xff\xfe"}]',
}


@pytest.mark.parametrize("case", DAMAGED_CASES)
def test_damaged_history_is_quarantined_not_treated_as_valid(isolated_sealos, case):
    original = write_bytes(isolated_sealos / "history.json", DAMAGED_CASES[case])
    assert manager.load_history() == []
    assert_quarantined(isolated_sealos, "history.json", original)
    notices = manager.drain_recovery_notices()
    assert len(notices) == 1 and "history.json" in notices[0] and "preserved" in notices[0]


@pytest.mark.parametrize("case", DAMAGED_CASES)
def test_damaged_memory_is_quarantined_not_treated_as_valid(isolated_sealos, case):
    original = write_bytes(isolated_sealos / "memory.json", DAMAGED_CASES[case])
    assert manager.load_memory() == {}
    assert_quarantined(isolated_sealos, "memory.json", original)


@pytest.mark.parametrize("name, content", [
    ("history.json", b'{"version": 1, "messages": []}'),
    ("history.json", b"null"),
    ("history.json", b"42"),
    ("memory.json", b"[]"),
    ("memory.json", b'{"schema_version": 1, "memory": ["not", "a", "dict"]}'),
    ("memory.json", b"null"),
])
def test_valid_json_with_unrecognised_structure_is_quarantined(isolated_sealos, name, content):
    original = write_bytes(isolated_sealos / name, content)
    loader = manager.load_history if name == "history.json" else manager.load_memory
    assert not loader()
    assert_quarantined(isolated_sealos, name, original)


def test_recovery_followed_by_save_keeps_original_damaged_history(isolated_sealos):
    original = write_bytes(isolated_sealos / "history.json", json.dumps(HISTORY).encode()[:-1])
    history = manager.load_history()
    history.append({"role": "user", "content": "new message"})
    manager.save_history(history)

    preserved = recovery_files(isolated_sealos, "history.json")
    assert len(preserved) == 1 and preserved[0].read_bytes() == original
    saved = json.loads((isolated_sealos / "history.json").read_text(encoding="utf-8"))
    assert saved == {"schema_version": 1, "entries": [{"role": "user", "content": "new message"}]}
    # The original 82 messages remain recoverable from the preserved bytes.
    recovered_prefix = preserved[0].read_text(encoding="utf-8")
    assert recovered_prefix.count('"role": "user"') == 82


def test_recovery_followed_by_memory_save_keeps_original_damaged_memory(isolated_sealos):
    original = write_bytes(isolated_sealos / "memory.json", b'{"personal": {"name": "Daksh"}')
    manager.remember("facts", "colour", "blue")
    preserved = recovery_files(isolated_sealos, "memory.json")
    assert len(preserved) == 1 and preserved[0].read_bytes() == original
    assert manager.load_memory() == {"facts": {"colour": "blue"}}


def test_brain_chat_after_corruption_preserves_original_and_saves_new_state(isolated_sealos):
    original = write_bytes(isolated_sealos / "history.json", json.dumps(HISTORY).encode()[:-1])
    brain = Brain(generator=lambda _: "ok", extractor=lambda _: {"memories": []})
    assert brain.chat("hello") == "ok"
    preserved = recovery_files(isolated_sealos, "history.json")
    assert len(preserved) == 1 and preserved[0].read_bytes() == original
    assert len(manager.load_history()) == 2


def test_repeated_corruption_never_overwrites_an_earlier_recovery_file(isolated_sealos):
    first = write_bytes(isolated_sealos / "history.json", b"[1, 2")
    manager.load_history()
    second = write_bytes(isolated_sealos / "history.json", b"[3, 4")
    manager.load_history()
    assert sorted(path.read_bytes() for path in recovery_files(isolated_sealos, "history.json")) == sorted([first, second])


def test_valid_legacy_files_load_and_are_left_untouched(isolated_sealos):
    history = write_bytes(isolated_sealos / "history.json", json.dumps(HISTORY).encode())
    memory = write_bytes(isolated_sealos / "memory.json", b'{"personal": {"name": "Daksh"}, "preferences": {"hobby": ["chess"]}}')
    assert manager.load_history() == HISTORY
    assert manager.load_memory() == {"personal": {"name": "Daksh"}, "preferences": {"hobby": ["chess"]}}
    assert (isolated_sealos / "history.json").read_bytes() == history
    assert (isolated_sealos / "memory.json").read_bytes() == memory
    assert not (isolated_sealos / manager.RECOVERY_DIR_NAME).exists()
    assert manager.drain_recovery_notices() == []


def test_valid_versioned_files_load_and_round_trip(isolated_sealos):
    manager.save_history(HISTORY[:4])
    manager.save_memory({"personal": {"name": "Daksh"}})
    assert manager.load_history() == HISTORY[:4]
    assert manager.load_memory() == {"personal": {"name": "Daksh"}}
    assert json.loads((isolated_sealos / "history.json").read_text(encoding="utf-8"))["schema_version"] == 1
    assert json.loads((isolated_sealos / "memory.json").read_text(encoding="utf-8"))["schema_version"] == manager.MEMORY_SCHEMA_VERSION
    assert not (isolated_sealos / manager.RECOVERY_DIR_NAME).exists()


def test_utf8_bom_file_is_valid_not_corrupt(isolated_sealos):
    write_bytes(isolated_sealos / "history.json", b"\xef\xbb\xbf" + json.dumps(HISTORY[:2]).encode())
    assert manager.load_history() == HISTORY[:2]
    assert not (isolated_sealos / manager.RECOVERY_DIR_NAME).exists()


def test_invalid_entries_are_preserved_once_before_being_dropped(isolated_sealos):
    entries = [*HISTORY[:2], {"role": "tool", "content": "kept in the copy"}, "junk"]
    original = write_bytes(isolated_sealos / "history.json", json.dumps(entries).encode())
    assert manager.load_history() == HISTORY[:2]
    assert manager.load_history() == HISTORY[:2]
    preserved = recovery_files(isolated_sealos, "history.json")
    assert len(preserved) == 1 and ".partial-" in preserved[0].name and preserved[0].read_bytes() == original
    assert len(manager.drain_recovery_notices()) == 1
    manager.save_history(manager.load_history())
    assert preserved[0].read_bytes() == original


def test_invalid_memory_categories_are_preserved_before_being_dropped(isolated_sealos):
    original = write_bytes(isolated_sealos / "memory.json", b'{"personal": {"name": "Daksh"}, "broken": "text"}')
    assert manager.load_memory() == {"personal": {"name": "Daksh"}}
    preserved = recovery_files(isolated_sealos, "memory.json")
    assert len(preserved) == 1 and preserved[0].read_bytes() == original


def test_unreadable_file_raises_instead_of_loading_empty(isolated_sealos, monkeypatch):
    path = isolated_sealos / "history.json"
    original = write_bytes(path, json.dumps(HISTORY).encode())
    real_read_bytes = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError("denied")) if self == path else real_read_bytes(self))
    with pytest.raises(manager.PersistenceError):
        manager.load_history()
    monkeypatch.undo()
    assert path.read_bytes() == original


def test_failed_quarantine_raises_and_leaves_damaged_file_in_place(isolated_sealos, monkeypatch):
    path = isolated_sealos / "memory.json"
    original = write_bytes(path, b'{"personal": ')
    monkeypatch.setattr(Path, "rename", lambda self, target: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(manager.PersistenceError):
        manager.load_memory()
    with pytest.raises(manager.PersistenceError):
        manager.remember("facts", "colour", "blue")
    assert path.read_bytes() == original


def test_startup_reports_recovery_to_user(isolated_sealos, monkeypatch, capsys):
    write_bytes(isolated_sealos / "history.json", b'[{"role": "user"')
    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(EOFError()))
    assert app.main() == 0
    output = capsys.readouterr().out
    assert "SealOS recovery notice: history.json could not be read" in output
    assert str(isolated_sealos / manager.RECOVERY_DIR_NAME) in output


def test_startup_stops_when_damaged_state_cannot_be_preserved(isolated_sealos, monkeypatch, capsys):
    path = isolated_sealos / "history.json"
    original = write_bytes(path, b"[")
    monkeypatch.setattr(Path, "rename", lambda self, target: (_ for _ in ()).throw(PermissionError("locked")))
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("SealOS must not start a conversation"))
    assert app.main() == 1
    assert "stopped to protect your data" in capsys.readouterr().out
    assert path.read_bytes() == original
