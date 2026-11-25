"""Watching for people: the camera stays open for a short, limited time and only the cheap YuNet face detector runs, a few times a
second. The vision language model is never called here, and nothing is saved: frames live in memory and are dropped.

The camera opens when a watch starts and closes when it ends (time limit, "stop watching", "camera off" or leaving Seal).
Whoever comes into view is reported at once; a known face is named, an unknown one is "someone". At the end there is a one-line
summary, and ``report()`` answers "did you see anyone?" from what really happened.
"""

import logging
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DETECTIONS_PER_SECOND = 3.0
PRESENT_AFTER = 2  # detections in a row with a face before someone counts as having come in (one flicker is not a person)
ABSENT_AFTER = 4  # detections in a row without a face before they count as gone (about a second and a half)


@dataclass
class Arrival:
    at: float  # seconds since the watch began
    names: list  # who it was: an enrolled name ("me" for the owner) or None for someone not known, one entry per face


@dataclass
class WatchReport:
    started: float = 0.0
    seconds: float = 0.0  # how long it watched in the end
    asked_seconds: float = 0.0
    arrivals: list = field(default_factory=list)
    ended_by: str = "time"  # "time", "stopped", "camera off", "error"


class Watcher:
    def __init__(self, vision, *, monotonic=time.monotonic, sleep=time.sleep, per_second: float = DETECTIONS_PER_SECOND):
        self.vision, self.monotonic, self.sleep, self.per_second = vision, monotonic, sleep, per_second
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._frame = None
        self.last: WatchReport | None = None
        self.current: WatchReport | None = None

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self):
        """The newest frame while watching (so "what do you see" works without opening the camera twice), else None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def start(self, seconds: float, on_arrival, on_end) -> None:
        """Begin watching. ``on_arrival(arrival)`` is called from the watching thread when someone comes into view and
        ``on_end(report)`` when the watch is over. Raises CameraUnavailable if the camera cannot be opened."""
        if self.active:
            raise RuntimeError("Already watching.")
        opener = getattr(self.vision.camera, "open_stream", None)
        if opener is None:
            from vision.camera import CameraUnavailable
            raise CameraUnavailable("This camera cannot stream.", "This camera can't be watched live yet. Only a webcam can.")
        stream = opener()  # fails here, in the caller's thread, so the user can be told why
        self._stop.clear()
        self.current = WatchReport(started=self.monotonic(), asked_seconds=seconds)
        self._thread = threading.Thread(target=self._run, args=(stream, seconds, on_arrival, on_end), name="seal-watch", daemon=True)
        self._thread.start()

    def stop(self, reason: str = "stopped") -> None:
        """Stop at once and close the camera."""
        if self.current is not None and self.active:
            self.current.ended_by = reason
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    # ------------------------------------------------------------ the loop
    def _run(self, stream, seconds: float, on_arrival, on_end) -> None:
        report = self.current
        present, seen_in_row, missing_in_row = False, 0, 0
        interval = 1.0 / self.per_second
        try:
            while not self._stop.is_set() and self.monotonic() - report.started < seconds:
                began = self.monotonic()
                frame = stream.read()
                if frame is None:
                    self.sleep(0.05)
                    continue
                with self._lock:
                    self._frame = frame
                count = self.vision.faces.count(frame)  # YuNet only: no embeddings, no model call
                if count:
                    seen_in_row, missing_in_row = seen_in_row + 1, 0
                else:
                    seen_in_row, missing_in_row = 0, missing_in_row + 1
                if not present and seen_in_row >= PRESENT_AFTER:
                    present = True
                    arrival = Arrival(began - report.started, self._who(frame))
                    report.arrivals.append(arrival)
                    on_arrival(arrival)
                elif present and missing_in_row >= ABSENT_AFTER:
                    present = False
                wait = interval - (self.monotonic() - began)
                if wait > 0:
                    self._stop.wait(wait)
        except Exception:
            logger.error("Watching stopped because of an error.", exc_info=True)
            report.ended_by = "error"
        finally:
            stream.close()  # the camera is closed again whatever happened
            with self._lock:
                self._frame = None
            report.seconds = self.monotonic() - report.started
            self.last, self.current = report, None
            try:
                on_end(report)
            except Exception:
                logger.error("Could not report the end of the watch.", exc_info=True)

    def _who(self, frame) -> list:
        """Who has just come into view: the one time a face embedding is worked out (a few milliseconds), only to find a name."""
        try:
            store = self.vision.store
            return [store.identify(face.embedding) for face in self.vision.find_faces(frame)] or [None]
        except Exception:
            logger.warning("Could not tell who came in.", exc_info=True)
            return [None]
