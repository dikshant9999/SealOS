"""Conversation orchestration with deterministic tools ahead of LLM generation."""

import logging
from time import perf_counter
from typing import Callable

from commands.calculator import calculate
from commands.time_tools import SystemClock, TimerManager, Stopwatch, format_duration, parse_duration_seconds
from commands.web_search import WebSearchError, web_search
from core.config import load_settings
from core.context_selector import select_context
from core.memory_extractor import extract_memory
from core.memory_selector import select_memory
from core.prompt_builder import build_prompt
from core.router import detect_intent, extract_search_query
from core.web_context import build_web_context
from llm.ollama_client import LLMError, generate
from memory.manager import load_history, load_memory, save_extracted_memories, save_history


logger = logging.getLogger(__name__)
HISTORY_NOT_SAVED_NOTE = "Note: I couldn't save this conversation, so I may not remember it later."
WEB_SEARCH_FAILED_REPLY = "I couldn't retrieve web results for that right now."
NOTHING_TO_REMEMBER_REPLY = "I couldn't find a clear fact to remember in that. Try something like: remember that my favourite game is chess."
WEB_SEARCH_DISABLED_REPLY = "Web search is turned off (SEALOS_WEB_SEARCH=off), so I can't look that up."
# Invisible characters that terminals and pipes can prepend (e.g. a UTF-8 BOM from PowerShell).
_INVISIBLE_INPUT_CHARACTERS = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u200d\u2060"))


def normalise_message(text: str) -> str:
    """Strip whitespace and invisible formatting characters from user input."""
    return text.translate(_INVISIBLE_INPUT_CHARACTERS).strip()


class Brain:
    """Coordinate tools, memory, and the LLM without allowing fake tool execution."""

    def __init__(self, *, generator=generate, extractor=extract_memory, history_loader=load_history,
                 history_saver=save_history, memory_loader=load_memory, memory_saver=save_extracted_memories,
                 searcher=web_search, clock: SystemClock | None = None, stopwatch: Stopwatch | None = None,
                 timers: TimerManager | None = None):
        self.generator = generator
        self.extractor = extractor
        self.history_loader = history_loader
        self.history_saver = history_saver
        self.memory_loader = memory_loader
        self.memory_saver = memory_saver
        self.searcher = searcher
        settings = load_settings()
        self.clock = clock or SystemClock(settings.timezone)
        self.stopwatch = stopwatch or Stopwatch()
        self.timers = timers or TimerManager()
        self.log_timings = settings.log_timings
        self.web_search_enabled = settings.web_search_enabled

    def _timed(self, stage: str, operation: Callable[[], object]):
        started = perf_counter()
        try:
            return operation()
        finally:
            if self.log_timings:
                logger.info("seal_timing stage=%s elapsed_ms=%.1f", stage, (perf_counter() - started) * 1000)

    def _run_tool(self, intent: str, message: str) -> str | None:
        if intent == "calculator":
            return calculate(message)
        if intent == "clock_date":
            return self.clock.date_response()
        if intent == "clock_time":
            return self.clock.time_response()
        if intent == "stopwatch_start":
            return "The stopwatch is already running." if not self.stopwatch.start() else "Stopwatch started."
        if intent == "stopwatch_elapsed":
            if not self.stopwatch.running and self.stopwatch.elapsed_seconds() == 0:
                return "There isn't a running stopwatch yet."
            return f"{format_duration(self.stopwatch.elapsed_seconds())} have passed."
        if intent == "stopwatch_stop":
            if not self.stopwatch.running:
                return "There isn't a running stopwatch to stop."
            return f"Stopwatch stopped at {format_duration(self.stopwatch.stop())}."
        if intent == "stopwatch_reset":
            self.stopwatch.reset()
            return "Stopwatch reset."
        if intent == "timer_set":
            duration = parse_duration_seconds(message)
            if duration is None:
                return "I need a timer duration, like 10 minutes."
            self.timers.set(duration)
            return f"Timer started for {format_duration(duration)}. I can report its status when you ask."
        if intent == "timer_status":
            status = self.timers.status()
            if status is None:
                return "There isn't an active timer."
            return "The timer has finished." if status.expired else f"{format_duration(status.remaining_seconds)} remain on the timer."
        if intent == "timer_cancel":
            return "Timer cancelled." if self.timers.cancel() else "There isn't an active timer to cancel."
        return None

    def _remember(self, message: str, history: list[dict], history_available: bool) -> str:
        """Save facts only on an explicit request, recording the request as their source."""
        try:
            extracted = self._timed("memory_extract", lambda: self.extractor(message))
            saved = self._timed("memory_save", lambda: self.memory_saver(extracted, source_message=message))
        except LLMError as error:
            logger.warning("Memory extraction failed (%s): %s; nothing saved.", type(error).__name__, error)
            return error.user_message
        except OSError:
            logger.error("Could not save memory; nothing was remembered.", exc_info=True)
            return "I couldn't save that to memory right now, so I won't remember it."
        if not saved:
            return NOTHING_TO_REMEMBER_REPLY
        facts = "; ".join(f"{key.replace('_', ' ')}: {value}" for _category, key, value in saved)
        return self._record_exchange(message, f"Got it. I'll remember {facts}.", history, history_available)

    def _record_exchange(self, message: str, reply: str, history: list[dict], history_available: bool) -> str:
        if not history_available:
            return f"{reply}\n\n{HISTORY_NOT_SAVED_NOTE}"
        history.extend(({"role": "user", "content": message}, {"role": "assistant", "content": reply}))
        try:
            self._timed("history_save", lambda: self.history_saver(history))
        except OSError:
            logger.error("Could not save conversation history; this exchange was not persisted.", exc_info=True)
            return f"{reply}\n\n{HISTORY_NOT_SAVED_NOTE}"
        return reply

    def chat(self, message: str) -> str:
        message = normalise_message(message)
        if not message:
            return "Please type a message."
        intent = detect_intent(message)
        if intent == "exit":
            return "Goodbye."
        try:
            tool_reply = self._timed("tool", lambda: self._run_tool(intent, message))
        except Exception:
            logger.warning("Deterministic tool failed.", exc_info=True)
            return "I couldn't complete that tool action."
        if tool_reply is not None:
            return tool_reply
        if intent == "web" and not self.web_search_enabled:
            return WEB_SEARCH_DISABLED_REPLY

        try:
            history = self._timed("history_load", self.history_loader)
            history_available = True
        except OSError:
            # Includes PersistenceError: stored history is unreadable, so it must not be overwritten.
            logger.error("Could not load conversation history; answering without it and not saving this exchange.", exc_info=True)
            history, history_available = [], False
        if intent == "remember":
            return self._remember(message, history, history_available)
        try:
            memory = self._timed("memory_load", self.memory_loader)
        except OSError:
            logger.error("Could not load long-term memory; answering without it.", exc_info=True)
            memory = {}
        relevant_memory = self._timed("memory_select", lambda: select_memory(memory, message))
        if intent == "web":
            try:
                results = self._timed("web_search", lambda: self.searcher(extract_search_query(message)))
            except WebSearchError:
                logger.warning("Web search failed.", exc_info=True)
                return WEB_SEARCH_FAILED_REPLY
            if not results:
                return "I couldn't find reliable web results for that right now."
            web_context = build_web_context(results)
        else:
            web_context = None
        prompt = self._timed("prompt_build", lambda: build_prompt(relevant_memory, select_context(history, message), message, web_context))
        try:
            reply = self._timed("llm_generate", lambda: self.generator(prompt))
        except LLMError as error:
            # The failure reply is not a real assistant turn, so this exchange is not added to history.
            logger.warning("LLM generation failed (%s): %s; exchange not saved to history.", type(error).__name__, error)
            return error.user_message
        return self._record_exchange(message, reply, history, history_available)
