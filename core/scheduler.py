"""A cheap clock-watcher for reminders. One daemon thread sleeps until the next reminder is due (never longer than
``max_sleep`` seconds, so a laptop that slept or a changed clock is noticed) and then hands what is due to ``deliver``.

No model is called here: nothing happens between reminders except a thread waiting on a timer.
"""

import logging
import threading

logger = logging.getLogger(__name__)

MAX_SLEEP_SECONDS = 30.0
MIN_SLEEP_SECONDS = 0.2


class ReminderScheduler:
    def __init__(self, store, clock, deliver, *, max_sleep: float = MAX_SLEEP_SECONDS):
        self.store, self.clock, self.deliver, self.max_sleep = store, clock, deliver, max_sleep
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self) -> int:
        """Deliver whatever is due now. Returns how many reminders fired."""
        fired = self.store.fire_due(self.clock.now())
        for reminder in fired:
            try:
                self.deliver(reminder)
            except Exception:  # one bad delivery must not stop the scheduler
                logger.error("Could not deliver reminder %s.", reminder.id, exc_info=True)
        return len(fired)

    def seconds_until_next(self) -> float:
        item = self.store.next_due()
        if item is None:
            return self.max_sleep
        wait = (item.due_at - self.clock.now()).total_seconds()
        return min(self.max_sleep, max(MIN_SLEEP_SECONDS, wait))

    def _run(self) -> None:
        while not self._stop.is_set():
            self.store.changed.clear()
            self.tick()
            self.store.changed.wait(self.seconds_until_next())  # a new or moved reminder wakes it early

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="seal-reminders", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.store.changed.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
