"""Conversation orchestration with deterministic tools ahead of LLM generation."""

import logging
import re
import threading
from dataclasses import dataclass, replace
from time import monotonic, perf_counter
from typing import Callable

from commands.time_tools import SystemClock, TimerManager, Stopwatch, parse_duration_seconds
from commands.web_search import WebSearchError, web_search
from core.config import ConfigurationError, load_settings
from core.context_selector import select_context
from core import memory_commands
from core.memory_extractor import extract_memory, suggest_memories
from core.memory_selector import select_memory
from core import planner
from core.model_tools import MAX_CALLS_PER_ROUND, MAX_TOOL_ROUNDS, ToolBox, might_need_tools
from core.prompt_builder import build_prompt, detect_reply_style
from core.reply_cleanup import ReplyCleaner, clean_reply
from core.router import detect_intent, extract_search_query, math_expression, may_need_current_information, needs_deep_thinking
from core.tool_registry import Tool, ToolInputError, ToolNotAllowedError, UnknownToolError
from core.web_context import build_web_context
from llm.ollama_client import LLMError, generate, generate_stream
from memory.manager import (MULTI_VALUE_KEYS, add_suggestions, forget_all_memories, forget_memories, load_history, load_memory,
                            load_memory_provenance, load_suggestions, normalise_key, replace_memory, save_extracted_memories, save_history,
                            save_suggestions, saved_values)


logger = logging.getLogger(__name__)
HISTORY_NOT_SAVED_NOTE = "Note: I couldn't save this conversation, so I may not remember it later."
OUTDATED_NOTE_WEB = "This may have changed since my training. Say \"look up\" followed by your question if you want me to check the web."
OUTDATED_NOTE_NO_WEB = "This may have changed since my training, and web search is turned off."
WEB_SEARCH_FAILED_REPLY = "I couldn't retrieve web results for that right now."
NOTHING_TO_REMEMBER_REPLY = "I couldn't find a clear fact to remember in that. Try something like: remember that my favourite game is chess."
WEB_SEARCH_DISABLED_REPLY = "Web search is turned off (SEALOS_WEB_SEARCH=off), so I can't look that up."
# Invisible characters that terminals and pipes can prepend (e.g. a UTF-8 BOM from PowerShell).
_INVISIBLE_INPUT_CHARACTERS = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u200d\u2060"))


MEMORY_INTENTS = {"memory_list", "memory_explain", "memory_forget", "memory_forget_all", "memory_review",
                  "memory_saved_check"}
# Used only to word yes/no questions about memory ("Seal wants to forget ... Allow? y/n").
_MEMORY_QUESTION = Tool("memory_change", "Change saved memories.", lambda _: None, {"what": {"type": "string"}},
                        action=lambda arguments: arguments["what"])
# After this long without a message, the user counts as "back" and hears about things Seal noticed.
RETURN_AFTER_SECONDS = 30 * 60
# Ordinary messages that state something about the user, which might be worth remembering.
_ABOUT_SELF = re.compile(r"\b(?:my|i am|i'm|im|i have|i've|i live|i work|i study|i like|i love|i hate|i play|i was born"
                         r"|mera|meri|mere|main|mujhe|mai)\b|मेरा|मेरी|मेरे|मैं|मुझे")


REPEATED_QUESTION_NOTE = ("\n\nThe user has just sent this same message {times} times in a row. Do not give the same answer "
                          "again: reply in completely new words, and you may notice lightly that they asked again.")


def _without_repeats(context: list[dict], message: str) -> tuple[list[dict], int]:
    """Drop earlier exchanges where the user sent this same message, and count them."""
    kept, repeats, skip_reply = [], 0, False
    for entry in context:
        if entry.get("role") == "user" and _same(entry.get("content", ""), message):
            repeats, skip_reply = repeats + 1, True
            continue
        if skip_reply and entry.get("role") == "assistant":
            skip_reply = False
            continue
        skip_reply = False
        kept.append(entry)
    return kept, repeats


def _same(a, b) -> bool:
    return str(a).strip().casefold() == str(b).strip().casefold()


def _flat(values) -> list:
    return [item for value in values for item in (value if isinstance(value, list) else [value])]


_REFERS_BACK = re.compile(r"\b(?:that|this|it|ye|yeh|isko|usko|wo|woh)\b|ये|यह|इसे|उसे")


# Router intents answered by one tool: intent -> (tool name, arguments, or a function building them from the message).
# A builder returning None means the message lacks what the tool needs.
INTENT_TOOLS = {
    "calculator": ("calculate", lambda message: {"expression": math_expression(message) or message}),
    "clock_date": ("current_date", {}),
    "clock_time": ("current_time", {}),
    "stopwatch_start": ("stopwatch", {"action": "start"}),
    "stopwatch_elapsed": ("stopwatch", {"action": "elapsed"}),
    "stopwatch_stop": ("stopwatch", {"action": "stop"}),
    "stopwatch_reset": ("stopwatch", {"action": "reset"}),
    "timer_set": ("start_timer", lambda message: None if (seconds := parse_duration_seconds(message)) is None else {"seconds": seconds}),
    "timer_status": ("timer_status", {}),
    "timer_cancel": ("cancel_timer", {}),
}


def normalise_message(text: str) -> str:
    """Strip whitespace and invisible formatting characters from user input."""
    return text.translate(_INVISIBLE_INPUT_CHARACTERS).strip()


@dataclass(frozen=True)
class ChatResult:
    """Structured outcome of one turn, so any interface (terminal, app, speaker) can present it its own way."""

    text: str
    intent: str = "none"
    saved_to_history: bool = False
    history_save_failed: bool = False
    used_web: bool = False
    remembered: tuple[tuple[str, str, object], ...] = ()
    error: str | None = None  # e.g. "LLMTimeoutError", "WebSearchError", "MemorySaveError", "ToolError"
    streamed: bool = False  # the text was already delivered piece by piece through on_text
    used_thinking: bool = False
    outdated_note: str | None = None  # set when the answer may depend on information newer than the model
    tools_used: tuple[str, ...] = ()  # local tools the model called while answering
    tool_labels: tuple[str, ...] = ()  # the same tools as the user knows them ("calculator"), without repeats
    used_planning: bool = False  # the answer was planned, drafted and self-checked
    revised: bool = False  # the self-check corrected the draft
    pending_note: str | None = None  # set when the user is back after a while and Seal noticed things to ask about

    def notes(self) -> list[str]:
        """Short notes a plain-text interface should show after the answer."""
        used = f"(Used: {', '.join(self.tool_labels)}.)" if self.tool_labels else None
        return [note for note in (used, self.outdated_note, HISTORY_NOT_SAVED_NOTE if self.history_save_failed else None,
                                  self.pending_note) if note]

    def display_text(self) -> str:
        """Text for plain-text interfaces: the answer plus any notes."""
        return "\n\n".join([self.text, *self.notes()])


class Brain:
    """Coordinate tools, memory, and the LLM without allowing fake tool execution."""

    def __init__(self, *, generator=generate, extractor=extract_memory, history_loader=load_history,
                 history_saver=save_history, memory_loader=load_memory, memory_saver=save_extracted_memories,
                 searcher=web_search, clock: SystemClock | None = None, stopwatch: Stopwatch | None = None,
                 timers: TimerManager | None = None, streamer=None, tool_streamer=None, confirm=None,
                 provenance_loader=load_memory_provenance, memory_forgetter=forget_memories, memory_wiper=forget_all_memories,
                 memory_replacer=replace_memory, suggester=suggest_memories, suggestion_adder=add_suggestions,
                 suggestions_loader=load_suggestions, suggestions_saver=save_suggestions, notice: bool | None = None):
        self.generator = generator
        # Streaming uses the real Ollama stream only with the real generator; injected generators are
        # replayed as a single piece so tests and alternative backends behave the same way.
        self.streamer = streamer if streamer is not None else (generate_stream if generator is generate else None)
        # Tool calling needs a backend that reports tool calls, so it is likewise only on by default for real Ollama.
        self.tool_streamer = tool_streamer if tool_streamer is not None else (generate_stream if generator is generate else None)
        self.extractor = extractor
        self.history_loader = history_loader
        self.history_saver = history_saver
        self.memory_loader = memory_loader
        self.memory_saver = memory_saver
        self.searcher = searcher
        self.provenance_loader = provenance_loader
        self.memory_forgetter = memory_forgetter
        self.memory_wiper = memory_wiper
        self.confirm = confirm
        self.memory_replacer = memory_replacer
        self.suggester = suggester
        self.suggestion_adder = suggestion_adder
        self.suggestions_loader = suggestions_loader
        self.suggestions_saver = suggestions_saver
        self.notice_in_background = True  # tests run the noticing step inline
        self._last_message_at = None
        settings = load_settings()
        self.notice_enabled = settings.notice_enabled if notice is None else notice
        self.clock = clock or SystemClock(settings.timezone)
        self.stopwatch = stopwatch or Stopwatch()
        self.timers = timers or TimerManager()
        # confirm(tool, arguments) asks the user before a tool whose permission is "ask" runs.
        self.toolbox = ToolBox(self.clock, self.stopwatch, self.timers, searcher=lambda query: self.searcher(query), confirm=confirm,
                               workspace_dir=settings.workspace_dir)
        try:
            self.toolbox.set_policies(settings.tool_permissions)
        except UnknownToolError as error:
            raise ConfigurationError(f"tool_permissions names unknown tool(s): {error.args[0]}. "
                                     f"Known tools: {', '.join(sorted(self.toolbox.names()))}.") from None
        self.tools_mode = settings.tools_mode
        self.planning_mode = settings.planning_mode
        self.reply_language = settings.reply_language
        self.language_model = settings.language_model
        self._model = None  # model for the current message; None means the main model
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
        """Answer a request the router recognised without the model, through the tool registry."""
        if intent == "alarm_unsupported":
            return "I can't set alarms or reminders for a specific time yet. I can run a countdown timer, like: set a timer for 10 minutes."
        if intent == "world_time_unsupported":
            return f"I can only tell the time where I am. {self.toolbox.call('current_time', requested_by_user=True)}"
        if intent not in INTENT_TOOLS:
            return None
        name, arguments = INTENT_TOOLS[intent]
        arguments = arguments(message) if callable(arguments) else arguments
        if arguments is None:
            return "I need a timer duration, like 10 minutes."
        try:
            return self.toolbox.call(name, arguments, requested_by_user=True)
        except (ToolInputError, ToolNotAllowedError) as error:
            return error.user_message

    def _remember(self, message: str, history: list[dict], history_available: bool, *, correcting: bool = False) -> ChatResult:
        """Save facts only on an explicit request, recording the request as their source.

        A fact that clashes with a saved one is never silently added: a correction ("actually my age is 18")
        replaces the old value; otherwise Seal asks whether to replace it (no keeps the old one, or both for favourites).
        """
        intent = "memory_correct" if correcting else "remember"
        try:
            extracted = self._timed("memory_extract", lambda: self.extractor(message))
            memory = self.memory_loader()
            new, lines, remembered, queued = [], [], [], []
            for item in extracted.get("memories", []):
                category, key, value = item["category"], normalise_key(item["key"]), item["value"]
                item = {**item, "key": key}
                existing = saved_values(memory, key)
                old = _flat(value for _category, value in existing)
                name = memory_commands.display_key(key)
                if any(_same(item_value, value) for item_value in old):
                    lines.append(f"I already knew your {name} is {value}.")
                elif not existing or (key in MULTI_VALUE_KEYS and not key.startswith("favorite_")):
                    new.append(item)  # nothing to clash with, or a list that simply grows (hobbies, skills)
                elif correcting or self._ask(f"replace your {name} ({', '.join(map(str, old))}) with {value}"
                                             + (" instead of keeping both" if key in MULTI_VALUE_KEYS else "")):
                    self.memory_replacer(category, key, value, source_message=message)
                    lines.append(f"Updated your {name}: {value} (was {', '.join(map(str, old))}).")
                    remembered.append((category, key, value))
                elif self.confirm is None:
                    queued.append(item)  # no way to ask now; it goes on the "to ask" list
                    lines.append(f"You told me before that your {name} is {', '.join(map(str, old))}. "
                                 f"I'll ask you later whether {value} should replace it.")
                elif key in MULTI_VALUE_KEYS:
                    new.append({**item, "category": existing[0][0]})  # keep both, under the existing entry
                else:
                    lines.append(f"Okay, I kept your {name} as {', '.join(map(str, old))}.")
            saved = self._timed("memory_save", lambda: self.memory_saver({"memories": new}, source_message=message)) if new else []
            if queued:
                self.suggestion_adder(queued, source_message=message)
        except LLMError as error:
            logger.warning("Memory extraction failed (%s): %s; nothing saved.", type(error).__name__, error)
            return ChatResult(error.user_message, intent, error=type(error).__name__)
        except OSError:
            logger.error("Could not save memory; nothing was remembered.", exc_info=True)
            return ChatResult("I couldn't save that to memory right now, so I won't remember it.", intent, error="MemorySaveError")
        if not saved and not lines:
            return ChatResult(NOTHING_TO_REMEMBER_REPLY, intent)
        if saved:
            facts = "; ".join(f"{memory_commands.display_key(key)}: {value}" for _category, key, value in saved)
            lines.insert(0, f"Got it. I'll remember {facts}.")
        return self._record_exchange(message, " ".join(lines), history, history_available,
                                     intent=intent, remembered=tuple(saved) + tuple(remembered))

    def _memory_command(self, intent: str, message: str, history: list[dict], history_available: bool) -> ChatResult:
        """List, explain or forget saved memories. Answered from the memory file only, never by the model."""
        try:
            memory = self.memory_loader()
            if intent == "memory_list":
                reply = memory_commands.list_reply(memory)
            elif intent == "memory_forget_all":
                reply = self._forget_everything(memory)
            elif intent == "memory_review":
                reply = self._review_suggestions()
            elif intent == "memory_saved_check":
                reply = self._saved_check(history)
            else:
                matches = memory_commands.find_memories(memory, message)
                if not matches and _REFERS_BACK.search(message.lower()):
                    # "forget that" / "how do you know that": the memory mentioned in Seal's last answer.
                    last = next((entry["content"] for entry in reversed(history) if entry.get("role") == "assistant"), "")
                    matches = memory_commands.find_memories(memory, last)
                if intent == "memory_explain":
                    reply = memory_commands.explain_reply(memory, self.provenance_loader(), matches)
                else:
                    reply = self._forget(memory, matches)
        except OSError:
            logger.error("Memory command failed.", exc_info=True)
            return ChatResult("I couldn't open my memory right now, so nothing was changed.", intent, error="MemoryError")
        return self._record_exchange(message, reply, history, history_available, intent=intent)

    def _saved_check(self, history: list[dict]) -> str:
        """Say truthfully whether the user's previous message was saved, noted to ask about, or neither."""
        last = next((entry["content"] for entry in reversed(history) if entry.get("role") == "user"), None)
        if last is None:
            return "I only save things when you ask, like: remember that my favourite game is chess."
        saved = [f"{memory_commands.display_key(key)}: {memory_commands.show_value(record.get('value'))}"
                 for keys in self.provenance_loader().values() if isinstance(keys, dict)
                 for key, records in keys.items() for record in (records if isinstance(records, list) else [])
                 if isinstance(record, dict) and record.get("message") == last]
        if saved:
            return f"Yes, I saved {'; '.join(saved)}."
        noted = [f"{memory_commands.display_key(item['key'])}: {item['value']}"
                 for item in self.suggestions_loader() if item.get("message") == last]
        if noted:
            return (f"Not yet. I noted {'; '.join(noted)} to ask you about. "
                    "Say \"what did you notice\" and I'll save it if you say yes.")
        waiting = [f"{memory_commands.display_key(item['key'])}: {item['value']}" for item in self.suggestions_loader()]
        if waiting:
            return (f"Nothing from your last message. I have noted {'; '.join(waiting)}, but that's not saved yet. "
                    "Say \"what did you notice\" and I'll save it if you say yes.")
        return "No, I didn't save anything from that. Say \"remember that ...\" and I will."

    def _ask(self, what: str) -> bool:
        return self.confirm is not None and bool(self.confirm(_MEMORY_QUESTION, {"what": what}))

    def _review_suggestions(self) -> str:
        """Ask about each noticed fact: yes saves it, no deletes it for good."""
        suggestions = self.suggestions_loader()
        if not suggestions:
            return "I haven't noticed anything new to ask you about."
        if self.confirm is None:
            return f"I noticed {len(suggestions)} thing{'s' if len(suggestions) != 1 else ''}, but I can only save them after asking you."
        saved, skipped = [], 0
        for item in suggestions:
            category, key, value, source = item["category"], normalise_key(item["key"]), item["value"], item.get("message")
            name = memory_commands.display_key(key)
            old = _flat(value for _category, value in saved_values(self.memory_loader(), key))
            if any(_same(item_value, value) for item_value in old):
                continue
            noticed = f" (from when you said \"{source}\")" if source else ""
            if old and not (key in MULTI_VALUE_KEYS and not key.startswith("favorite_")):
                if self._ask(f"replace your {name} ({', '.join(map(str, old))}) with {value}{noticed}"):
                    self.memory_replacer(category, key, value, source_message=source)
                    saved.append(f"{name}: {value}")
                else:
                    skipped += 1
            elif self._ask(f"remember that your {name} is {value}{noticed}"):
                self.memory_saver({"memories": [{"category": category, "key": key, "value": value}]}, source_message=source)
                saved.append(f"{name}: {value}")
            else:
                skipped += 1
        self.suggestions_saver([])
        parts = [f"Saved {'; '.join(saved)}." if saved else "I didn't save anything."]
        if skipped:
            parts.append(f"I deleted the {skipped} you said no to.")
        return " ".join(parts)

    def _notice(self, message: str) -> None:
        """Look for facts worth remembering in an ordinary message and queue them for the user's approval."""
        def work():
            try:
                found = self.suggester(message).get("memories", [])
                added = self.suggestion_adder(found, source_message=message) if found else []
                if added:
                    logger.info("Noticed %d possible memory item(s) to ask about.", len(added))
            except Exception:  # noticing is optional; it must never disturb the conversation
                logger.warning("Noticing step failed.", exc_info=True)

        if self.notice_in_background:
            threading.Thread(target=work, name="seal-notice", daemon=True).start()
        else:
            work()

    def pending_note(self) -> str | None:
        """A line about things Seal noticed and wants to ask about, or None."""
        try:
            count = len(self.suggestions_loader())
        except OSError:
            return None
        if not count:
            return None
        return (f"I noticed {count} thing{'s' if count != 1 else ''} you might want me to remember. "
                "Say \"what did you notice\" to go through them.")

    def _forget(self, memory: dict, matches: list) -> str:
        if not matches:
            return "I don't have anything saved about that. Say \"what do you remember about me\" to see the list."
        if len(matches) > 5:
            return "That matches a lot of my memories. Tell me which one, like: forget my favourite game."
        if not self._ask(memory_commands.forget_description(memory, matches)):
            return "Okay, I'll keep it." if self.confirm is not None else "I need to ask you before forgetting anything, so I kept it."
        removed = self.memory_forgetter(matches)
        logger.info("Forgot %d memory item(s) at the user's request.", len(removed))
        return "Done. I've forgotten " + ", ".join(
            f"your {memory_commands.display_key(key)} ({memory_commands.show_value(value)})" for _category, key, value in removed) + "."

    def _forget_everything(self, memory: dict) -> str:
        count = len(memory_commands.all_entries(memory))
        if not count:
            return "I don't have anything saved about you, so there's nothing to forget."
        if not self._ask(f"forget everything it remembers about you ({count} thing{'s' if count != 1 else ''})"):
            return "Okay, I'll keep everything." if self.confirm is not None else "I need to ask you before forgetting anything, so I kept it."
        self.memory_wiper()
        logger.info("Forgot all %d memories at the user's request.", count)
        return f"Done. I've forgotten all {count} thing{'s' if count != 1 else ''} I remembered about you."

    def _record_exchange(self, message: str, reply: str, history: list[dict], history_available: bool, **details) -> ChatResult:
        if not history_available:
            return ChatResult(reply, history_save_failed=True, **details)
        history.extend(({"role": "user", "content": message}, {"role": "assistant", "content": reply}))
        try:
            self._timed("history_save", lambda: self.history_saver(history))
        except OSError:
            logger.error("Could not save conversation history; this exchange was not persisted.", exc_info=True)
            return ChatResult(reply, history_save_failed=True, **details)
        return ChatResult(reply, saved_to_history=True, **details)

    def chat(self, message: str) -> str:
        """Plain-text reply for simple interfaces such as the terminal."""
        return self.respond(message).display_text()

    def _model_option(self) -> dict:
        return {"model": self._model} if self._model else {}

    def _generate(self, prompt: list[dict], think: bool, on_text) -> str:
        if on_text is None:
            return self.generator(prompt, think=think, **self._model_option()) if self.generator is generate else self.generator(prompt)
        if self.streamer is None:
            reply = self.generator(prompt)
            on_text(reply)
            return reply
        pieces = []
        stream = self.streamer(prompt, think=think, **self._model_option()) if self.streamer is generate_stream else self.streamer(prompt)
        for piece in stream:
            pieces.append(piece)
            on_text(piece)
        return "".join(pieces).strip()

    def _tools_available(self) -> bool:
        return self.tool_streamer is not None and self.tools_mode != "off"

    def _offer_tools(self, intent: str, message: str) -> bool:
        if intent != "llm" or not self._tools_available():
            return False
        return self.tools_mode == "on" or might_need_tools(message)

    def _tool_labels(self, names: list[str]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.toolbox.label(name) for name in names))

    def _generate_with_tools(self, prompt: list[dict], think: bool, on_text, tools_used: list[str]) -> str:
        """Let the model call local tools, feed it the results, and return everything it said."""
        messages, said = list(prompt), []
        for _round in range(MAX_TOOL_ROUNDS):
            calls, pieces = [], []
            for piece in self.tool_streamer(messages, think=think, tools=self.toolbox.model_specs(), tool_calls=calls, **self._model_option()):
                if on_text is not None:
                    if said and not pieces:
                        on_text(" ")  # keep text from separate rounds apart
                    on_text(piece)
                pieces.append(piece)
            text = "".join(pieces).strip()
            if text:
                said.append(text)
            if not calls:
                return " ".join(said)
            calls = calls[:MAX_CALLS_PER_ROUND]
            messages.append({"role": "assistant", "content": text,
                             "tool_calls": [{"function": {"name": name, "arguments": arguments}} for name, arguments in calls]})
            for name, arguments in calls:
                result = self._timed(f"model_tool:{name}", lambda: self.toolbox.run_for_model(name, arguments))
                tools_used.append(name)
                logger.info("Model called tool %s.", name)
                messages.append({"role": "tool", "content": result, "tool_name": name})
        # The model kept asking for tools; make it answer with what it already has.
        if on_text is not None and said:
            on_text(" ")
        said.append(self._generate(messages, think, on_text))
        return " ".join(said)

    def _draft_and_rewrite(self, prompt: list[dict], message: str, language_model: str, on_text, tools_used: list[str]) -> str:
        """The main model answers with tools; the language model rewrites that draft in the reply style."""
        draft = self._generate_with_tools(prompt, True, None, tools_used)
        self._model = language_model
        try:
            answer = planner.rewritten_answer(draft, self._timed("rewrite", lambda: self._generate(planner.rewrite_prompt(prompt, message, draft, detect_reply_style(message)), False, None)))
        except LLMError as error:
            logger.warning("Rewrite failed (%s); keeping the draft.", type(error).__name__)
            answer = draft
        finally:
            self._model = None
        if on_text is not None:
            on_text(answer)
        return answer

    def _plan_first(self, intent: str, message: str) -> bool:
        if intent != "llm" or self.planning_mode == "off":
            return False
        return self.planning_mode == "on" or needs_deep_thinking(message)

    def _deliberate(self, prompt: list[dict], message: str, on_text, tools_used: list[str]) -> tuple[str, bool]:
        """Plan, draft (with tools) and self-check an answer; only the checked answer reaches on_text.

        With a language model set, the main model plans and drafts, and the language model does the check,
        so the reasoning comes from the stronger model and the final wording from the better speaker.
        """
        language_model, self._model = self._model, None
        try:
            plan = self._timed("plan", lambda: self._generate(planner.plan_prompt(prompt), False, None))
        except LLMError as error:
            logger.warning("Planning step failed (%s); answering without a plan.", type(error).__name__)
            plan = None
        draft_messages = planner.draft_prompt(prompt, plan)
        if self._tools_available():
            draft = self._timed("draft", lambda: self._generate_with_tools(draft_messages, True, None, tools_used))
        else:
            draft = self._timed("draft", lambda: self._generate(draft_messages, True, None))
        self._model = language_model
        try:
            review = self._timed("review", lambda: self._generate(planner.review_prompt(prompt, message, draft), True, None))
        except LLMError as error:
            logger.warning("Self-check failed (%s); keeping the draft.", type(error).__name__)
            review = ""
        answer, revised = planner.reviewed_answer(draft, review)
        logger.info("Planned answer: plan_chars=%d tools=%d revised=%s", len(plan or ""), len(tools_used), revised)
        if on_text is not None:
            on_text(answer)
        return answer, revised

    def respond(self, message: str, on_text=None, on_status=None) -> ChatResult:
        """Handle one user message; see _respond. After a long break, also mention things Seal noticed to ask about."""
        now = monotonic()
        returning = self._last_message_at is not None and now - self._last_message_at >= RETURN_AFTER_SECONDS
        self._last_message_at = now
        result = self._respond(message, on_text, on_status)
        if returning and result.intent != "memory_review" and (note := self.pending_note()):
            result = replace(result, pending_note=note)
        return result

    def _respond(self, message: str, on_text=None, on_status=None) -> ChatResult:
        """Handle one user message and describe what happened.

        If ``on_text`` is given, model answers are delivered to it piece by piece as they are generated
        (result.streamed is then True); tool answers and error messages are only returned in the result.
        ``on_status`` receives a short note before slow work starts (e.g. planning a hard question).
        """
        message = normalise_message(message)
        if not message:
            return ChatResult("Please type a message.")
        intent = detect_intent(message)
        # Hindi and Hinglish messages (or every message, when a non-English reply language is fixed)
        # go to the language model when one is set.
        wants_language_model = (self.reply_language.lower() != "english" if self.reply_language else detect_reply_style(message))
        self._model = self.language_model if self.language_model and wants_language_model else None
        rewrite_with = self._model
        if intent == "exit":
            return ChatResult("Goodbye.", intent)
        if intent == "timer_set" and parse_duration_seconds(message) is None and self._tools_available():
            intent = "llm"  # e.g. "a timer for a football half": the model can work out the length and set it
        try:
            tool_reply = self._timed("tool", lambda: self._run_tool(intent, message))
        except Exception:
            logger.warning("Deterministic tool failed.", exc_info=True)
            return ChatResult("I couldn't complete that tool action.", intent, error="ToolError")
        if tool_reply is not None:
            return ChatResult(tool_reply, intent)
        if intent == "web" and not self.web_search_enabled:
            return ChatResult(WEB_SEARCH_DISABLED_REPLY, intent)

        try:
            history = self._timed("history_load", self.history_loader)
            history_available = True
        except OSError:
            # Includes PersistenceError: stored history is unreadable, so it must not be overwritten.
            logger.error("Could not load conversation history; answering without it and not saving this exchange.", exc_info=True)
            history, history_available = [], False
        if intent == "remember":
            return self._remember(message, history, history_available)
        if intent == "memory_correct":
            return self._remember(message, history, history_available, correcting=True)
        if intent in MEMORY_INTENTS:
            return self._memory_command(intent, message, history, history_available)
        try:
            memory = self._timed("memory_load", self.memory_loader)
        except OSError:
            logger.error("Could not load long-term memory; answering without it.", exc_info=True)
            memory = {}
        relevant_memory = self._timed("memory_select", lambda: select_memory(memory, message))
        if intent == "web":
            try:
                results = self._timed("web_search", lambda: self.toolbox.call("web_search", {"query": extract_search_query(message)},
                                                                                    requested_by_user=True))
            except WebSearchError:
                logger.warning("Web search failed.", exc_info=True)
                return ChatResult(WEB_SEARCH_FAILED_REPLY, intent, error="WebSearchError")
            except ToolNotAllowedError as error:
                return ChatResult(error.user_message, intent)
            if not results:
                return ChatResult("I couldn't find reliable web results for that right now.", intent, used_web=True)
            web_context = build_web_context(results)
        else:
            web_context = None
        try:
            noted = self.suggestions_loader()
        except OSError:
            noted = []
        context, asked_before = _without_repeats(select_context(history, message), message)
        prompt = self._timed("prompt_build", lambda: build_prompt(relevant_memory, context, message, web_context,
                                                                     self.reply_language, noted))
        if asked_before:
            # A small model copies its earlier answer word for word when it can see it; this keeps replies fresh.
            prompt[0] = {**prompt[0], "content": prompt[0]["content"] + REPEATED_QUESTION_NOTE.format(times=asked_before + 1)}
        think = needs_deep_thinking(message)
        delivered, tools_used, revised = [], [], []
        cleaner = ReplyCleaner(message)

        def show(text: str) -> None:
            if text:
                delivered.append(text)
                on_text(text)

        stream_to = None if on_text is None else (lambda piece: show(cleaner.feed(piece)))
        planned = self._plan_first(intent, message)
        if planned:
            if on_status is not None:
                on_status("Working this out step by step and checking it. This takes longer.")
            think = True

            def generate_reply():
                answer, was_revised = self._deliberate(prompt, message, stream_to, tools_used)
                revised.append(was_revised)
                return answer
        elif self._offer_tools(intent, message):
            # The language model is weaker with tools and numbers, so the main model answers these itself.
            self._model = None
            think = True  # read tool results carefully
            if rewrite_with:
                generate_reply = lambda: self._draft_and_rewrite(prompt, message, rewrite_with, stream_to, tools_used)
            else:
                generate_reply = lambda: self._generate_with_tools(prompt, think, stream_to, tools_used)
        else:
            generate_reply = lambda: self._generate(prompt, think, stream_to)
        try:
            reply = self._timed("llm_generate", generate_reply)
        except LLMError as error:
            # The failure reply is not a real assistant turn, so this exchange is not added to history.
            logger.warning("LLM generation failed (%s): %s; exchange not saved to history.", type(error).__name__, error)
            return ChatResult(error.user_message, intent, used_web=web_context is not None, error=type(error).__name__,
                              streamed=False, used_thinking=think, tools_used=tuple(tools_used),
                              tool_labels=self._tool_labels(tools_used), used_planning=planned)
        if on_text is not None:
            show(cleaner.finish())
        reply = clean_reply(reply, message)
        outdated = None
        if intent == "llm" and may_need_current_information(message):
            outdated = OUTDATED_NOTE_WEB if self.web_search_enabled else OUTDATED_NOTE_NO_WEB
        if intent == "llm" and self.notice_enabled and _ABOUT_SELF.search(message.lower()) and not message.rstrip().endswith("?"):
            self._notice(message)
        return self._record_exchange(message, reply, history, history_available, intent=intent, used_web=web_context is not None,
                                     streamed=bool(delivered), used_thinking=think, outdated_note=outdated,
                                     tools_used=tuple(tools_used), tool_labels=self._tool_labels(tools_used),
                                     used_planning=planned, revised=any(revised))
