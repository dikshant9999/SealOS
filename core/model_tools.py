"""Local tools the model may call itself, for requests the deterministic router does not recognise.

Only local, low-risk tools are offered. Web search and memory stay behind explicit user commands
("look up ...", "remember that ...") so the model can never send personal data out or save facts on its own.
"""

import json
import logging
import math
import re

from commands.calculator import calculate
from commands.time_tools import SystemClock, Stopwatch, TimerManager, format_duration

logger = logging.getLogger(__name__)
MAX_TOOL_ROUNDS = 3
MAX_CALLS_PER_ROUND = 5
MAX_TIMER_SECONDS = 24 * 3600


def _function(name: str, description: str, properties: dict | None = None, required: tuple[str, ...] = ()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required)},
    }}


TOOL_SPECS = [
    _function("calculate", "Exactly evaluate an arithmetic expression. Use it for every calculation instead of doing maths yourself. "
              "Supports + - * / % ** and parentheses, e.g. '1240 / 3 * 1.1'.",
              {"expression": {"type": "string", "description": "Arithmetic expression using numbers only."}}, ("expression",)),
    _function("current_time", "The current local time and date."),
    _function("current_date", "Today's local date and weekday."),
    _function("start_timer", "Start (or replace) the single countdown timer.",
              {"seconds": {"type": "number", "description": "Timer length in seconds, e.g. 300 for 5 minutes."}}, ("seconds",)),
    _function("timer_status", "How much time is left on the countdown timer."),
    _function("cancel_timer", "Cancel the countdown timer."),
    _function("stopwatch", "Control the stopwatch.",
              {"action": {"type": "string", "enum": ["start", "stop", "elapsed", "reset"]}}, ("action",)),
]
TOOL_NAMES = frozenset(spec["function"]["name"] for spec in TOOL_SPECS)


class ToolBox:
    """Run model-requested tools with validated arguments; every outcome is a short text result."""

    def __init__(self, clock: SystemClock, stopwatch: Stopwatch, timers: TimerManager):
        self.clock, self.stopwatch, self.timers = clock, stopwatch, timers

    def run(self, name: str, arguments: object) -> str:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                return "Error: arguments were not valid JSON."
        if not isinstance(arguments, dict):
            return "Error: arguments must be an object."
        if name not in TOOL_NAMES:
            return f"Error: there is no tool called {str(name)[:40]!r}."
        try:
            return getattr(self, f"_{name}")(arguments)
        except Exception:  # A tool failure becomes a result the model can explain, never a crash.
            logger.warning("Model tool %s failed.", name, exc_info=True)
            return "Error: the tool failed."

    def _calculate(self, arguments: dict) -> str:
        expression = arguments.get("expression")
        if not isinstance(expression, str) or not expression.strip():
            return "Error: an expression is required."
        result = calculate(expression.replace(",", "").replace("×", "*").replace("÷", "/"))
        return result if result != "I couldn't calculate that." else "Error: that expression could not be calculated."

    def _current_time(self, _arguments: dict) -> str:
        return self.clock.time_response()

    def _current_date(self, _arguments: dict) -> str:
        return self.clock.date_response()

    def _start_timer(self, arguments: dict) -> str:
        seconds = arguments.get("seconds")
        if isinstance(seconds, str):
            try:
                seconds = float(seconds)
            except ValueError:
                seconds = None
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
            return "Error: seconds must be a number."
        if not 1 <= seconds <= MAX_TIMER_SECONDS:
            return "Error: timers must be between 1 second and 24 hours."
        self.timers.set(float(seconds))
        return f"Timer started for {format_duration(seconds)}."

    def _timer_status(self, _arguments: dict) -> str:
        status = self.timers.status()
        if status is None:
            return "There is no active timer."
        return "The timer has finished." if status.expired else f"{format_duration(status.remaining_seconds)} remain on the timer."

    def _cancel_timer(self, _arguments: dict) -> str:
        return "Timer cancelled." if self.timers.cancel() else "There was no active timer."

    def _stopwatch(self, arguments: dict) -> str:
        action = arguments.get("action")
        if action == "start":
            return "Stopwatch started." if self.stopwatch.start() else "The stopwatch is already running."
        if action == "stop":
            return f"Stopwatch stopped at {format_duration(self.stopwatch.stop())}." if self.stopwatch.running else "The stopwatch is not running."
        if action == "elapsed":
            return f"{format_duration(self.stopwatch.elapsed_seconds())} have passed."
        if action == "reset":
            self.stopwatch.reset()
            return "Stopwatch reset."
        return "Error: action must be start, stop, elapsed or reset."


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


def might_need_tools(message: str) -> bool:
    text = message.lower()
    if _TIME_WORDS.search(text) or _TIME_WORDS_HINDI.search(text):
        return True
    return bool(_NUMBER.search(text) and (_MATHS_WORDS.search(text) or _MATHS_WORDS_HINDI.search(text)))
