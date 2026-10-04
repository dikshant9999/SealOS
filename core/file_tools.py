"""File tools for the model: list and read text files in the user's Seal workspace folder.

They run isolated (see core/sandbox.py), only see the workspace folder, and ask the user before each use
unless tool_permissions says otherwise. They never write, move or delete anything.
"""

from pathlib import Path

from core.sandbox import SandboxInputError, confine

MAX_LISTED = 200
MAX_READ_CHARS = 20_000
_BINARY_SAMPLE_BYTES = 4096


def list_files(root: str, arguments: dict) -> str:
    folder_name = arguments.get("folder") or "."
    folder = confine(Path(root), folder_name)
    if not folder.exists():
        if folder == Path(root).resolve():
            return "The workspace folder is empty."
        raise SandboxInputError("that folder does not exist.", f"There isn't a folder called {folder_name} in your workspace.")
    if not folder.is_dir():
        raise SandboxInputError("that is a file, not a folder.", f"{folder_name} is a file, not a folder.")
    entries = sorted(folder.iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.lower()))
    if not entries:
        return "That folder is empty."
    lines = [f"{entry.name}/" if entry.is_dir() else f"{entry.name} ({entry.stat().st_size} bytes)" for entry in entries[:MAX_LISTED]]
    if len(entries) > MAX_LISTED:
        lines.append(f"... and {len(entries) - MAX_LISTED} more.")
    return "\n".join(lines)


def read_file(root: str, arguments: dict) -> str:
    name = arguments["path"]
    path = confine(Path(root), name)
    if not path.is_file():
        raise SandboxInputError("that file does not exist.", f"There isn't a file called {name} in your workspace.")
    with path.open("rb") as handle:
        data = handle.read(MAX_READ_CHARS * 4 + 1)
    if b"\0" in data[:_BINARY_SAMPLE_BYTES]:
        raise SandboxInputError("that is not a text file.", f"{name} isn't a text file, so I can't read it.")
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")  # Windows line endings read the same as any others
    if len(text) > MAX_READ_CHARS or path.stat().st_size > len(data):
        return text[:MAX_READ_CHARS] + f"\n[Only the first {MAX_READ_CHARS} characters of {name} were read.]"
    return text
