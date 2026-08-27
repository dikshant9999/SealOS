"""Conversation orchestration for the current text-based SealOS prototype."""

import logging

from commands.calculator import calculate
from commands.web_search import web_search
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
    """Coordinate existing components; callable dependencies keep it testable."""

    def __init__(
        self,
        *,
        generator=generate,
        extractor=extract_memory,
        history_loader=load_history,
        history_saver=save_history,
        memory_loader=load_memory,
        memory_saver=save_extracted_memories,
        searcher=web_search,
    ):
        self.generator = generator
        self.extractor = extractor
        self.history_loader = history_loader
        self.history_saver = history_saver
        self.memory_loader = memory_loader
        self.memory_saver = memory_saver
        self.searcher = searcher

    def chat(self, message: str) -> str:
        message = message.strip()
        if not message:
            return "Please type a message."
        intent = detect_intent(message)
        if intent == "exit":
            return "Goodbye."
        if intent == "calculator":
            return calculate(message)

        history = self.history_loader()
        try:
            self.memory_saver(self.extractor(message))
        except Exception:
            logger.warning("Non-critical memory extraction or persistence failed.", exc_info=True)
        relevant_memory = select_memory(self.memory_loader(), message)

        web_context = build_web_context(self.searcher(message)) if intent == "web" else None
        prompt = build_prompt(relevant_memory, select_context(history, message), message, web_context)
        try:
            reply = self.generator(prompt)
        except LLMError:
            reply = "I can't reach my local language model right now. Please make sure Ollama is running and the configured model is available."

        history.extend(({"role": "user", "content": message}, {"role": "assistant", "content": reply}))
        self.history_saver(history)
        return reply
