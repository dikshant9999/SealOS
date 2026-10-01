"""SealOS command-line entry point."""

import logging

from core.brain import Brain
from core.config import ConfigurationError, load_settings
from memory.manager import PersistenceError, initialize_profile


def main() -> int:
    try:
        settings = load_settings()
        logging.basicConfig(level=logging.INFO if settings.log_timings else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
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
    brain = Brain()
    print("=" * 40)
    print("SealOS v0.3")
    print("=" * 40)
    try:
        while True:
            try:
                message = input("\nYou: ")
            except EOFError:
                print("\nSeal: Goodbye.")
                return 0
            if message.lower().strip() in {"exit", "quit"}:
                print("\nSeal: Goodbye.")
                return 0
            print(f"\nSeal: {brain.chat(message)}")
    except KeyboardInterrupt:
        print("\nSeal: Goodbye.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
