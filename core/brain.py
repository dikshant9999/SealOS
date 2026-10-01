"""Conversation orchestration with deterministic tools ahead of LLM generation."""

import logging
from time import perf_counter
from typing import Callable

from commands.calculator import calculate
from commands.time_tools import SystemClock, TimerManager, Stopwatch, format_duration, parse_duration_seconds
from commands.web_search import web_search
from core.config import load_settings
from core.context_selector import select_context
from core.memory_extractor import extract_memory
from core.memory_selector import select_memory
from core.prompt_builder import build_prompt
from core.router import detect_intent
from core.web_context import build_web_context
from llm.ollama_client import LLMError, generate
from memory.manager import load_history, load_memory, save_extracted_memories, save_history


logger = logging.getLogger(__name__)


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

    def chat(self, message: str) -> str:
        message = message.strip()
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

        history = self._timed("history_load", self.history_loader)
        try:
            self._timed("memory_extract_save", lambda: self.memory_saver(self.extractor(message)))
        except Exception:
            logger.warning("Non-critical memory extraction or persistence failed.", exc_info=True)
        relevant_memory = self._timed("memory_load_select", lambda: select_memory(self.memory_loader(), message))
        if intent == "web":
            try:
                results = self._timed("web_search", lambda: self.searcher(message))
            except Exception:
                logger.warning("Web search failed.", exc_info=True)
                return "I couldn't retrieve web results for that right now."
            if not results:
                return "I couldn't find reliable web results for that right now."
            web_context = build_web_context(results)
        else:
            web_context = None
        prompt = self._timed("prompt_build", lambda: build_prompt(relevant_memory, select_context(history, message), message, web_context))
        try:
            reply = self._timed("llm_generate", lambda: self.generator(prompt))
        except LLMError:
            reply = "I can't reach my local language model right now. Please make sure Ollama is running and the configured model is available."

        history.extend(({"role": "user", "content": message}, {"role": "assistant", "content": reply}))
        self._timed("history_save", lambda: self.history_saver(history))
        return reply
