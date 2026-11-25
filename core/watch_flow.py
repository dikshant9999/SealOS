"""Watching for people, in conversation: starting and stopping a watch, saying who arrived, summing up, and answering "did you see anyone?"
from what really happened. The seeing is done by vision/watch.py (cheap face detection, no model); this file only decides what to say.
"""

import re
from datetime import datetime

from commands.time_tools import format_duration
from core.phrases import say
from core.proactive import in_quiet_hours
from core.vision_words import watch_seconds
from vision.camera import CameraUnavailable
from vision.faces import OWNER
from vision.service import VisionUnavailable
from vision.watch import Arrival, WatchReport, Watcher


class WatchFlow:
    def __init__(self, brain):
        self.brain = brain
        self.watcher = Watcher(brain.vision)

    # ------------------------------------------------------------ helpers
    @property
    def active(self) -> bool:
        return self.watcher.active

    def _say(self, key: str, **values) -> str:
        return self.brain._say(key, **values)

    def _quiet(self) -> bool:
        return in_quiet_hours(self.brain.clock.now(), self.brain.settings.quiet_hours)

    def _name(self, name) -> str | None:
        """How a face is spoken of: its enrolled name, the owner's saved name, or None for someone not known."""
        if name is None:
            return None
        if name == OWNER:
            return self.brain._owner_name()  # None when Seal does not know the owner's name
        return self.brain._face_name(name)

    def _only_you(self, names: list) -> bool:
        """The only face is the owner's and Seal has no name for them: "You're here.", not "you is here"."""
        return bool(names) and all(name == OWNER for name in names) and not self.brain._owner_name()

    def _who(self, names: list) -> str:
        known = [label for label in (self._name(name) for name in names if name is not None) if label]
        return ", ".join(dict.fromkeys(known))

    # ------------------------------------------------------------ starting and stopping
    def start(self, message: str, on_status) -> str:
        if self.watcher.active:
            return self._say("watch_already")
        limit = max(1, int(self.brain.settings.watch_max_minutes)) * 60
        asked = watch_seconds(message)
        seconds = min(asked, limit) if asked else limit
        try:
            self.watcher.start(seconds, self._arrived, self._ended)
        except CameraUnavailable as error:  # the camera could not be opened: say why, in words
            raise VisionUnavailable(str(error), error.user_message) from None
        if on_status is not None:
            on_status(self._say("watch_status"))
        duration = format_duration(seconds)
        reply = self._say("watch_started" if asked else "watch_started_open", duration=duration)
        if self._quiet():
            reply += " " + self._say("watch_quiet")
        return reply

    def stop(self, reason: str = "stopped") -> str:
        """Stop at once. The reply says how it went (the summary is part of it, so the end-of-watch line is not said again)."""
        if not self.watcher.active:
            return self._say("watch_not_active")
        self.watcher.stop(reason)
        report = self.watcher.last
        return self._say("watch_stopped", summary=self.summary(report) if report else "")

    def camera_off(self) -> str | None:
        """"camera off" while watching: stop at once. The text to say, or None when nothing was being watched."""
        if not self.watcher.active:
            return None
        self.watcher.stop("camera off")
        report = self.watcher.last
        return self._say("watch_off_too", summary=self.summary(report) if report else "")

    def close(self) -> None:
        if self.watcher.active:
            self.watcher.stop("closed")

    # ------------------------------------------------------------ what the watching thread says
    def _arrived(self, arrival: Arrival) -> None:
        if self._quiet():
            return  # quiet hours: nothing unasked is said; it is kept for "did you see anyone?"
        known = self._who(arrival.names)
        if self._only_you(arrival.names):
            text = self._say("watch_arrival_you")
        elif not known:
            text = self._say("watch_arrival_unknown")
        elif len(arrival.names) > 1 and None in arrival.names:
            text = self._say("watch_arrival_named_and_other", who=known)
        else:
            text = self._say("watch_arrival_named", who=known)
        self._aside(text)

    def _ended(self, report: WatchReport) -> None:
        if report.ended_by in {"stopped", "camera off", "closed"}:
            self._aside(self._say("watch_off_status"), speak=False)
            return  # the reply to "stop watching" / "camera off" already said how it went
        if self._quiet():
            return
        self._aside(self.summary(report) if report.ended_by == "time" else self._say("watch_error"))
        self._aside(self._say("watch_off_status"), speak=False)

    def _aside(self, text: str, speak: bool = True) -> None:
        deliver = getattr(self.brain, "aside", None)
        if deliver is not None:
            deliver(text, speak)

    # ------------------------------------------------------------ the summary and "did you see anyone?"
    def summary(self, report: WatchReport) -> str:
        seconds = max(1, round(report.seconds))
        duration = format_duration(seconds)
        if not report.arrivals:
            return self._say("watch_summary_none", duration=duration)
        if len(report.arrivals) == 1:
            if self._only_you(report.arrivals[0].names):
                return self._say("watch_summary_you")
            who = self._who(report.arrivals[0].names)
            return self._say("watch_summary_named", who=who) if who else self._say("watch_summary_one")
        names = self._who([name for arrival in report.arrivals for name in arrival.names])
        return self._say("watch_summary_many", count=len(report.arrivals)) + (" " + self._say("watch_summary_including", who=names) if names else "")

    def report(self) -> str:
        """The honest answer to "did you see anyone?": from the watch that really happened, or that nothing was watching."""
        if self.watcher.active:
            current = self.watcher.current
            if current is not None and current.arrivals:
                return self._say("watch_report_active_yes", summary=self.summary(WatchReport(seconds=1, arrivals=current.arrivals)))
            return self._say("watch_report_active_none")
        last = self.watcher.last
        if last is None:
            return self._say("watch_report_never")
        return self._say("watch_report_yes" if last.arrivals else "watch_report_no", summary=self.summary(last))

    # ------------------------------------------------------------ "do you remember my face?"
    def face_known(self) -> str:
        """Answered from the faces store, never from the chat model."""
        try:
            names = self.brain.vision.store.names()
        except OSError:
            names = []
        if OWNER in names:
            return self._say("face_known_yes")
        return self._say("face_known_no")
