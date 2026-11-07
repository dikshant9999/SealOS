"""SealOS command-line entry point."""

import sys

if sys.version_info < (3, 10):
    raise SystemExit("SealOS needs Python 3.10 or newer.")

import logging
from typing import Callable

from core.brain import Brain, normalise_message
from core.config import ConfigurationError, Settings, load_settings
from core.tool_registry import Tool
from core.logging_setup import configure_logging
from llm.ollama_client import HealthReport, check_health
from memory.manager import PersistenceError, initialize_profile


def print_reply(brain: Brain, message: str) -> None:
    """Show the answer as it is generated, then any notes."""
    shown, held = [], []  # held: line breaks and spaces at the end so far, printed only if more text follows

    def show(piece: str) -> None:
        if not shown:
            piece = piece.lstrip()
            if not piece:
                return
            print("\nSeal: ", end="", flush=True)
        body = piece.rstrip()
        if body:
            print("".join(held) + body, end="", flush=True)
            held.clear()
        held.append(piece[len(body):])
        shown.append(piece)

    def status(note: str) -> None:
        print(f"\n({note})", flush=True)

    result = brain.respond(message, on_text=show, on_status=status)
    if result.streamed:
        print()
        for note in result.notes():
            print(f"\n{note}")
    elif shown:  # the answer broke off part-way; finish the line and explain
        print(f"\n\nSeal: {result.display_text()}")
    else:
        print(f"\nSeal: {result.display_text()}")


YES_ANSWERS = {"y", "yes", "yeah", "yep", "sure", "ok", "okay", "haan", "han", "ha", "haa", "ji", "ji haan", "theek hai",
               "हाँ", "हां", "हा", "जी", "जी हाँ", "ठीक है"}


def ask_permission(tool: Tool, arguments: dict) -> bool:
    """Ask in the terminal before a tool whose permission is "ask" runs. No answer means no.
    Seal's own memory questions can come already worded in Hindi or Hinglish ("question")."""
    question = arguments.get("question") or f"Seal wants to {tool.describe(arguments)}. Allow?"
    try:
        answer = input(f"\n({question} y/n) ")
    except EOFError:
        return False
    return answer.strip().lower().rstrip(".!") in YES_ANSWERS


def terminal_brain() -> Brain:
    return Brain(confirm=ask_permission)


USAGE = """Usage: python app.py [--voice [--hands-free]]
  --voice        talk to Seal with the microphone: press Enter and speak (typing still works)
  --hands-free   with --voice: wait for a wake phrase such as "hey seal" instead of Enter"""


def main(argv: list[str] | tuple[str, ...] = (), *, brain_factory: Callable[[], Brain] = terminal_brain,
         health_check: Callable[[Settings], HealthReport] = check_health) -> int:
    options = set(argv)
    if options - {"--voice", "--hands-free"} or ("--hands-free" in options and "--voice" not in options):
        print(USAGE)
        return 2
    # Replies can be in any language; if the output can't show a character (e.g. redirected to a file with a
    # legacy Windows code page), print a replacement instead of crashing.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        settings = load_settings()
        configure_logging(settings)
        recovery_notices = initialize_profile()
    except ConfigurationError as error:
        print(f"SealOS configuration error: {error}")
        return 2
    except PersistenceError as error:
        logging.getLogger(__name__).exception("SealOS stored state could not be loaded safely")
        print(f"SealOS stopped to protect your data: {error}")
        return 1
    except OSError:
        logging.getLogger(__name__).exception("SealOS startup failed")
        print("SealOS could not initialize its local storage.")
        return 1

    for notice in recovery_notices:
        print(f"SealOS recovery notice: {notice}")
    # Ollama problems are reported but do not stop startup: deterministic tools work without it.
    health = health_check(settings)
    if not health.ok:
        print(f"SealOS warning: {health.message}")
        print("Seal can still use its built-in tools (calculator, clock, timers), but can't answer other requests until this is fixed.")
    try:
        brain = brain_factory()
    except ConfigurationError as error:
        print(f"SealOS configuration error: {error}")
        return 2
    print("=" * 40)
    print("SealOS v0.3")
    print("=" * 40)
    if note := getattr(brain, "pending_note", lambda: None)():
        print(f"\nSeal: {note}")
    if "--voice" in options:
        from voice.session import run_voice
        return run_voice(brain, settings, hands_free="--hands-free" in options)
    try:
        while True:
            try:
                message = input("\nYou: ")
            except EOFError:
                print("\nSeal: Goodbye.")
                return 0
            message = normalise_message(message)
            if not message:
                continue
            if message.lower() in {"exit", "quit"}:
                print("\nSeal: Goodbye.")
                return 0
            print_reply(brain, message)
    except KeyboardInterrupt:
        print("\nSeal: Goodbye.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
