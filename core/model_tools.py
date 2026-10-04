"""Seal's built-in tools, and which of them the model may call itself.

Only local tools are offered. Web search and memory stay behind explicit user commands
("look up ...", "remember that ...") so the model can never send personal data out or save facts on its own.
The file tools only read the user's Seal workspace folder, run isolated, and ask before each use by default.
"""

import logging
import re
from functools import partial
from pathlib import Path
from typing import Callable

from commands.calculator import calculate
from commands.time_tools import SystemClock, Stopwatch, TimerManager, format_duration
from core import file_tools
from core.tool_registry import Tool, ToolInputError, ToolRegistry

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
MAX_CALLS_PER_ROUND = 5
MAX_TIMER_SECONDS = 24 * 3600


class ToolBox(ToolRegistry):
    """Seal's built-in tools: calculator, clock, countdown timer, stopwatch, workspace files (when a workspace folder
    is given) and (user command only) web search.

    The replies are written for the user; the model reads the same text as the tool result.
    """

    def __init__(self, clock: SystemClock, stopwatch: Stopwatch, timers: TimerManager, searcher: Callable[[str], list] | None = None,
                 confirm: Callable[[Tool, dict], bool] | None = None, workspace_dir: Path | None = None):
        super().__init__(confirm=confirm)
        self.clock, self.stopwatch, self.timers, self.searcher = clock, stopwatch, timers, searcher
        self.register(Tool("calculate", "Exactly evaluate an arithmetic expression. Use it for every calculation instead of doing "
                           "maths yourself. Supports + - * / % ** and parentheses, e.g. '1240 / 3 * 1.1'.", self._calculate,
                           {"expression": {"type": "string", "maxLength": 500, "description": "Arithmetic expression using numbers only."}},
                           ("expression",), label="calculator"))
        self.register(Tool("current_time", "The current local time and date.", lambda _: self.clock.time_response(), label="clock"))
        self.register(Tool("current_date", "Today's local date and weekday.", lambda _: self.clock.date_response(), label="calendar"))
        self.register(Tool("start_timer", "Start (or replace) the single countdown timer.", self._start_timer,
                           {"seconds": {"type": "number", "minimum": 1, "maximum": MAX_TIMER_SECONDS,
                                        "range_message": "Timers can be between 1 second and 24 hours.",
                                        "description": "Timer length in seconds (1 to 86400), e.g. 300 for 5 minutes."}},
                           ("seconds",), risk="change", action=lambda a: f"start a timer for {format_duration(a['seconds'])}", label="timer"))
        self.register(Tool("timer_status", "How much time is left on the countdown timer.", self._timer_status, label="timer"))
        self.register(Tool("cancel_timer", "Cancel the countdown timer.",
                           lambda _: "Timer cancelled." if self.timers.cancel() else "There isn't an active timer to cancel.",
                           risk="change", action=lambda _: "cancel the timer", label="timer"))
        self.register(Tool("stopwatch", "Control the stopwatch.", self._stopwatch,
                           {"action": {"type": "string", "enum": ["start", "stop", "elapsed", "reset"]}}, ("action",),
                           risk="change", action=lambda a: f"{a['action']} the stopwatch" if a["action"] != "elapsed" else "check the stopwatch",
                           label="stopwatch"))
        # Sends the query to the internet, so it runs only when the user says "look up ..." and is never offered to the model.
        self.register(Tool("web_search", "Search the web.", self._web_search,
                           {"query": {"type": "string", "maxLength": 300}}, ("query",), offered_to_model=False,
                           risk="external", action=lambda a: f"search the web for \"{a['query']}\"", label="web search",
                           timeout_seconds=30))
        if workspace_dir is not None:
            self._register_file_tools(Path(workspace_dir))

    def _register_file_tools(self, workspace: Path) -> None:
        try:
            workspace.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning("Could not create the workspace folder %s.", workspace, exc_info=True)
        root = str(workspace)
        # Reading files can expose personal data to the model, so these ask first ("sensitive") and run isolated.
        self.register(Tool("list_files", "List the files and folders in the user's Seal workspace folder (or a folder inside it).",
                           partial(file_tools.list_files, root),
                           {"folder": {"type": "string", "maxLength": 260,
                                       "description": "Folder inside the workspace, e.g. 'notes'. Leave out for the workspace itself."}},
                           risk="sensitive", action=lambda a: f"list the files in {a.get('folder') or 'your workspace'}",
                           label="files", timeout_seconds=10, isolated=True))
        self.register(Tool("read_file", "Read a text file from the user's Seal workspace folder.",
                           partial(file_tools.read_file, root),
                           {"path": {"type": "string", "maxLength": 260,
                                     "description": "File path inside the workspace, e.g. 'notes/todo.txt'."}},
                           ("path",), risk="sensitive", action=lambda a: f"read the file {a['path']} in your workspace",
                           label="files", timeout_seconds=10, isolated=True))

    # The model-facing name for running a tool it asked for.
    def run(self, name: str, arguments: object) -> str:
        return self.run_for_model(name, arguments)

    def _calculate(self, arguments: dict) -> str:
        result = calculate(arguments["expression"].replace(",", "").replace("×", "*").replace("÷", "/"))
        if result == "I couldn't calculate that.":
            raise ToolInputError("that expression could not be calculated.", user_message=result)
        return result

    def _start_timer(self, arguments: dict) -> str:
        seconds = arguments["seconds"]  # the 1 second to 24 hour range is checked by the registry
        self.timers.set(float(seconds))
        return f"Timer started for {format_duration(seconds)}. I can report its status when you ask."

    def _timer_status(self, _arguments: dict) -> str:
        status = self.timers.status()
        if status is None:
            return "There isn't an active timer."
        return "The timer has finished." if status.expired else f"{format_duration(status.remaining_seconds)} remain on the timer."

    def _stopwatch(self, arguments: dict) -> str:
        action = arguments["action"]
        if action == "start":
            return "Stopwatch started." if self.stopwatch.start() else "The stopwatch is already running."
        if action == "stop":
            if not self.stopwatch.running:
                return "There isn't a running stopwatch to stop."
            return f"Stopwatch stopped at {format_duration(self.stopwatch.stop())}."
        if action == "elapsed":
            if not self.stopwatch.running and self.stopwatch.elapsed_seconds() == 0:
                return "There isn't a running stopwatch yet."
            return f"{format_duration(self.stopwatch.elapsed_seconds())} have passed."
        self.stopwatch.reset()
        return "Stopwatch reset."

    def _web_search(self, arguments: dict) -> list:
        if self.searcher is None:
            raise ToolInputError("web search is not available.")
        return self.searcher(arguments["query"])


_SPEC_SOURCE = ToolBox(SystemClock(), Stopwatch(), TimerManager())
TOOL_SPECS = _SPEC_SOURCE.model_specs()
TOOL_NAMES = _SPEC_SOURCE.names(model_only=True)


# Offering tools makes the model's first reply slower to start, so in "auto" mode they are offered only
# when a message looks like it involves numbers to work out or a timer/clock the rules did not catch.
_NUMBER = re.compile(r"\d")
_MATHS_WORDS = re.compile(
    r"%|\b(?:percent|tip|split|share|each|per|total|sum|average|divide|multiply|times|plus|minus|add|subtract"
    r"|convert|cost|costs|price|pay|discount|tax|interest|how much|how many|altogether|left over|remain\w*|half|double|twice)\b"
)
_TIME_WORDS = re.compile(r"\b(?:timer|stopwatch|countdown|what time|the time|what day|today'?s date|how long until|from now|o'?clock)\b")
# Hindi in Latin letters (Hinglish) and in Devanagari. Devanagari vowel signs are not word characters,
# so those words are matched without word boundaries.
_MATHS_WORDS_HINDI = re.compile(
    r"\b(?:kitna|kitne|kitni|jodo|jod|ghatao|guna|bhag|baanto|baant|pratishat|kul|har ek|prati)\b"
    r"|कितना|कितने|कितनी|जोड़|घटा|गुणा|भाग|बांट|बाँट|प्रतिशत|कुल|प्रति"
)
_TIME_WORDS_HINDI = re.compile(r"\b(?:kitne baje|kya samay|kya time|ghante baad|minute baad|minat)\b|टाइमर|स्टॉपवॉच|बजे|समय|मिनट|घंटे")
_FILE_WORDS = re.compile(r"\b(?:files?|folders?|workspace|documents?)\b|\.(?:txt|md|csv|json|py)\b|फ़ाइल|फाइल")


def might_need_tools(message: str) -> bool:
    text = message.lower()
    if _TIME_WORDS.search(text) or _TIME_WORDS_HINDI.search(text) or _FILE_WORDS.search(text):
        return True
    return bool(_NUMBER.search(text) and (_MATHS_WORDS.search(text) or _MATHS_WORDS_HINDI.search(text)))
