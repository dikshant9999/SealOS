"""Logging for SealOS: details go to a rotating log file, the console only shows errors."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.config import Settings

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_SEALOS_HANDLER = "_sealos_handler"


def configure_logging(settings: Settings) -> Path | None:
    """Send logs to <data_dir>/logs/sealos.log (1 MB x 3 files) and only errors to the console.

    Returns the log file path, or None if the log folder cannot be created (console logging still works).
    Safe to call more than once: handlers added by an earlier call are replaced.
    """
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, _SEALOS_HANDLER, False)]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.INFO)

    console = logging.StreamHandler()
    console.setLevel(logging.ERROR)
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    setattr(console, _SEALOS_HANDLER, True)
    root.addHandler(console)

    log_path = settings.data_dir / "logs" / "sealos.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        logging.getLogger(__name__).error("Could not open the SealOS log file at %s; logging to the console only.", log_path)
        return None
    file_handler.setLevel(logging.INFO if settings.log_timings else logging.WARNING)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    setattr(file_handler, _SEALOS_HANDLER, True)
    root.addHandler(file_handler)
    return log_path
