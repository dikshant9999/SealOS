from pyexpat.errors import messages

from memory.manager import (
    load_history,
    save_history,
    load_memory,
    save_extracted_memories
)

from core.prompt_builder import build_prompt
from llm.ollama_client import generate
from core.context_selector import select_context
from core.router import detect_intent
from commands.calculator import calculate
from core.memory_extractor import extract_memory
from core.memory_selector import select_memory
from commands.web_search import web_search
from core.web_context import build_web_context


class Brain:

    def chat(self, message):

        # Load conversation history
        history = load_history()

        # Extract permanent memories from the new message
        extracted = extract_memory(message)

        # Save extracted memories
        save_extracted_memories(extracted)

        # Reload memory so the current response can use it
        memory = load_memory()

        relevant_memory = select_memory(memory, message)
        print("DEBUG MEMORY:", memory)
        print("DEBUG RELEVANT MEMORY:", relevant_memory)

        # Detect intent
        intent = detect_intent(message)
        print("DEBUG INTENT:", intent)

        web_context = None

        # Calculator
        if intent == "calculator":
            return calculate(message)

        if intent == "web":
            print("DEBUG: WEB SEARCH TRIGGERED")
            results = web_search(message)
            print("DEBUG RESULTS:", results)
            web_context = build_web_context(results)
            print("DEBUG WEB CONTEXT:", web_context)

        # Select relevant conversation context
        context = select_context(history, message)

        # Build prompt
        messages = build_prompt(
            relevant_memory,
            context,
            message,
            web_context
        )

        print("\nDEBUG FINAL MESSAGES:")
        for msg in messages:
             print(msg)
        print("\n")

        # Ask the AI
        reply = generate(messages)

        # Save conversation
        history.append(
            {
                "role": "user",
                "content": message
            }
        )

        history.append(
            {
                "role": "assistant",
                "content": reply
            }
        )

        save_history(history)

        return reply