"""Conversation orchestration with deterministic tools ahead of LLM generation."""

import logging
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from time import monotonic, perf_counter
from typing import Callable

from commands.time_tools import SystemClock, TimerManager, Stopwatch, parse_duration_seconds
from commands.web_search import WebSearchError, web_search
from core import chat_search
from core import answer_check
from core.assistant_requests import asked_place, call_me_name, is_local_place, names_only_a_site
from core.config import ConfigurationError, load_settings
from core.context_selector import select_context
from core import memory_commands, search_decision, spoken
from core.lessons import extract_lesson, find_lessons, is_answer_correction, select_lessons
from core.memory_extractor import extract_memory, suggest_memories
from core.memory_selector import select_memory
from core import planner
from core.model_tools import MAX_CALLS_PER_ROUND, MAX_TOOL_ROUNDS, ToolBox, might_need_tools
from core.phrases import lessons_word, say, set_gender, things
from core.prompt_builder import _english_words, build_prompt, describe_now, detect_reply_style
from core import honesty
from core.garble import looks_garbled
from core.proactive import Proactive, read_battery, situation_text
from core.watch_flow import WatchFlow
from core.reminder_flow import ReminderFlow
from core.reminders import FILE_NAME as REMINDERS_FILE, ReminderStore, reminder_followup
from core.reply_cleanup import ReplyCleaner, clean_reply
from core.router import (detect_intent, extract_search_query, face_person, is_search_request, math_expression,
                         may_need_current_information, needs_deep_thinking, say_request, search_topic)
from core.text_match import stem, keywords
from core.tool_registry import ALLOW, ASK, BLOCK, Tool, ToolInputError, ToolNotAllowedError, UnknownToolError
from core.web_context import build_web_context
from llm.ollama_client import LLMError, generate, generate_stream
from vision.faces import OWNER
from vision.service import Vision, VisionUnavailable
from memory.manager import (MULTI_VALUE_KEYS, add_lesson, add_suggestions, forget_all_memories, forget_lessons, forget_memories,
                            load_history, load_history_archive, load_lessons, load_memory, load_memory_provenance, load_suggestions,
                            normalise_key, replace_memory, save_extracted_memories, save_history, save_suggestions, saved_values)


logger = logging.getLogger(__name__)
HISTORY_NOT_SAVED_NOTE = "Note: I couldn't save this conversation, so I may not remember it later."
OUTDATED_NOTE_WEB = "This may have changed since my training. Say \"look up\" followed by your question if you want me to check the web."
OUTDATED_NOTE_NO_WEB = "This may have changed since my training, and web search is turned off."
WEB_SEARCH_FAILED_REPLY = "I couldn't retrieve web results for that right now."
NOTHING_TO_REMEMBER_REPLY = say("nothing_to_remember")
NO_ONLINE_REPLY = "I couldn't check that online just now, so what I know may be out of date."
MORE_DETAIL_NOTE = ("\n\nThe user wants more detail than your last answer. Do not repeat it: add new, concrete points (steps, "
                    "examples, reasons) in about 80 words, and do not offer details again at the end.")
ACCEPTED_OFFER_MESSAGE = "Yes, please give me the details of your last answer."
SITE_ONLY_NOTE = ("\n\nThe user named a website and nothing else to look for. Say in one or two sentences what the site is about, "
                  "from the search results only (they were searched with the site: operator).")
NOT_SEARCHED_REPLY = "I haven't checked that online, so I can't be sure about it."
NOT_FOUND_ONLINE_REPLY = "I couldn't find reliable web results for that right now."
WEB_SEARCH_DISABLED_REPLY = "Web search is turned off (SEALOS_WEB_SEARCH=off), so I can't look that up."
# Invisible characters that terminals and pipes can prepend (e.g. a UTF-8 BOM from PowerShell).
_INVISIBLE_INPUT_CHARACTERS = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u200d\u2060"))


# Memory commands run as tools on the registry: only on the user's command (never offered to the model), each can be
# turned off in tool_permissions, and every use goes in the audit log. Router intent -> tool name.
MEMORY_TOOLS = {
    "remember": "remember", "memory_correct": "correct_memory", "memory_list": "list_memories", "memory_explain": "explain_memory",
    "memory_forget": "forget_memory", "memory_forget_all": "forget_all_memories", "memory_review": "review_noticed",
    "memory_saved_check": "check_saved", "lessons_list": "list_lessons", "lesson_forget": "forget_lesson",
    "call_me": "address_name",
}
# Camera requests run as one tool, "camera", on the registry: only on the user's command (never offered to the model), it
# can be turned off in tool_permissions, and every use goes in the audit log. Router intent -> the tool's action.
CAMERA_ACTIONS = {"vision_look": "look", "vision_read": "read", "vision_photo": "photo", "face_enroll": "remember_face",
                  "face_who": "who", "face_forget": "forget_face", "watch_start": "watch", "watch_stop": "stop_watch",
                  "watch_report": "watch_report", "face_known": "face_known"}
NO_CAMERA_NEEDED = frozenset({"face_forget", "watch_stop", "watch_report", "face_known"})  # these use no camera frame
REMINDER_INTENTS = frozenset({"reminder_set", "reminder_list", "reminder_delete", "reminder_change", "reminder_snooze", "reminder_offer"})
VISION_INTENTS = frozenset(CAMERA_ACTIONS) | {"vision_on", "vision_off"}
READ_ALOUD_WORDS = 120  # a longer note is read aloud in parts, asking before going on
_READ_ON = re.compile(r"^\W*(?:(?:ok(?:ay)?|yes|haan|ha|ji)\W+)?(?:read on|keep reading|continue reading|read the rest|read more|aage padh(?:o|iye)"
                      r"|aage|baaki padh(?:o|iye)|आगे पढ़(?:ो|िए)|आगे)(?:\W+please)?\W*$", re.IGNORECASE)
_WHO_AM_I = re.compile(r"\bwho am i\b|\bmain kaun (?:hoon|hun|hu)\b|मैं कौन")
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


NOT_CAUGHT_REPLY = "Sorry, I didn't catch that."
SEARCH_TOPIC_REPLY = "What should I search for?"
REPEAT_RETRY_NOTE = ("\n\nYour earlier answers to this question were:\n{answers}\nYour new answer must not repeat any of them: "
                     "start differently, use other words and a different order, and add or reframe something.")


def _without_repeats(context: list[dict], message: str) -> tuple[list[dict], int, list[str]]:
    """Drop earlier exchanges where the user sent this same message (or nearly); count them and keep Seal's earlier answers."""
    kept, repeats, skip_reply, earlier = [], 0, False, []
    for entry in context:
        if entry.get("role") == "user" and _same_question(entry.get("content", ""), message):
            repeats, skip_reply = repeats + 1, True
            continue
        if skip_reply and entry.get("role") == "assistant":
            earlier.append(entry.get("content", ""))
            skip_reply = False
            continue
        skip_reply = False
        kept.append(entry)
    return kept, repeats, earlier


def _nothing_found(query: str) -> str:
    """The reply when a search finds nothing. For "site:example.com ..." it says the site itself had no results."""
    found = re.match(r"site:(\S+)", query)
    if found:
        return f"I couldn't find anything from {found.group(1)} in my search. It may not be listed by the search engine."
    return "I couldn't find reliable web results for that right now."


def _english_message(message: str) -> bool:
    """An English message: two or more words in Latin letters that are not Hinglish."""
    return detect_reply_style(message) is None and _english_words(message)


def _last_spoke_at(history: list[dict]):
    """When the user last wrote to Seal (from the saved history), or None."""
    for entry in reversed(history):
        if entry.get("role") == "user" and entry.get("at"):
            try:
                return datetime.fromisoformat(entry["at"])
            except ValueError:
                return None
    return None


def _reading_parts(text: str, limit: int) -> tuple[str, str]:
    """(the part to read now, the rest): whole lines up to about ``limit`` words; a longer first line is cut after a
    sentence, or at the limit if it has no sentence end."""
    lines, kept, count = text.split("\n"), [], 0
    for index, line in enumerate(lines):
        words = len(line.split())
        if kept and count + words > limit:
            return "\n".join(kept).strip(), "\n".join(lines[index:]).strip()
        if not kept and words > limit:
            tokens = line.split()
            cut = next((i + 1 for i in range(limit - 1, limit // 3, -1) if re.search(r"[.!?।]$", tokens[i])), limit)
            rest = " ".join(tokens[cut:])
            return " ".join(tokens[:cut]), "\n".join([rest, *lines[index + 1:]]).strip()
        kept.append(line)
        count += words
    return "\n".join(kept).strip(), ""


def _has_words(message: str) -> bool:
    """False for input that is only punctuation, symbols or stray characters (a mis-heard click, a lone "?")."""
    return any(char.isalnum() for char in message)


def _repeats_answer(reply: str, earlier: list[str]) -> bool:
    """Seal's new reply is, apart from case and punctuation, one it already gave to this question."""
    words = _plain_words(reply)
    return bool(words) and any(_plain_words(old) == words for old in earlier)


def _restates(reply: str, earlier: str) -> bool:
    """The reply says the earlier answer again (a follow-up that adds nothing): most of its words are the earlier answer's."""
    from difflib import SequenceMatcher
    old = [word for word in _plain_words(earlier) if word not in {"want", "the", "details"}]
    new = _plain_words(reply)
    return len(old) >= 8 and bool(new) and SequenceMatcher(None, old, new, autojunk=False).ratio() >= 0.6


def _earlier_topic(history: list[dict]) -> str:
    """What the conversation was about, for a bare "search the web": the user's latest message that names a real topic."""
    for entry in reversed(history):
        if entry.get("role") != "user":
            continue
        content = str(entry.get("content", ""))
        if not _has_words(content) or is_search_request(content) and not search_topic(content):
            continue
        topic = search_topic(content)
        if topic and len(topic.split()) >= 1 and detect_intent(content) in {"llm", "web"}:
            return topic
    return ""


def _same(a, b) -> bool:
    return str(a).strip().casefold() == str(b).strip().casefold()


_ARTICLES = frozenset({"the", "a", "an"})


def _plain_words(text) -> list[str]:
    """Lower-cased words without articles, roughly stemmed: "So when did I asked about the pizza?" -> so when did i ask about pizza."""
    return [stem(word) for word in re.findall(r"[^\W_]+", str(text).lower().replace("'", "")) if word not in _ARTICLES]


def _same_question(a, b) -> bool:
    """The same message, or the same words apart from articles, endings and punctuation."""
    if _same(a, b):
        return True
    words = _plain_words(a)
    return len(words) >= 3 and words == _plain_words(b)


def _without_searches(context: list[dict]) -> list[dict]:
    """The conversation without earlier chat-search requests and Seal's answers to them."""
    kept, skip_reply = [], False
    for entry in context:
        if entry.get("role") == "user" and chat_search.is_chat_search(entry.get("content", "")):
            skip_reply = True
            continue
        if skip_reply and entry.get("role") == "assistant":
            skip_reply = False
            continue
        skip_reply = False
        kept.append(entry)
    return kept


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


class _Output:
    """One generation's pieces on their way out: cleaned of habits the model keeps, and in spoken mode cut to a short answer.

    It is the ``on_text`` of the model call; once a short answer is complete ``should_stop`` is true and generation stops.
    """

    def __init__(self, message: str, sink, trim: bool, style: str | None, long_answer: bool = False, allow_offer: bool = True):
        self.cleaner = ReplyCleaner(message, trim)
        self.sink = sink
        self.trimmer = spoken.SpokenTrimmer(sink, style, long_answer, allow_offer) if trim else None

    def _pass(self, text: str) -> None:
        if text:
            (self.trimmer.feed if self.trimmer else self.sink)(text)

    def __call__(self, piece: str) -> None:
        self._pass(self.cleaner.feed(piece))

    def should_stop(self) -> bool:
        return self.trimmer is not None and self.trimmer.done

    def finish(self) -> None:
        self._pass(self.cleaner.finish())
        if self.trimmer:
            self.trimmer.finish()


def _stop_requested(on_text) -> bool:
    check = getattr(on_text, "should_stop", None)
    return bool(check()) if callable(check) else False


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
    lesson_note: str | None = None  # what happened to the lesson from the user's correction of the last answer
    when_note: str | None = None  # when the old messages a chat search found were said, if the answer left it out

    def notes(self) -> list[str]:
        """Short notes a plain-text interface should show after the answer."""
        used = f"(Used: {', '.join(self.tool_labels)}.)" if self.tool_labels else None
        return [note for note in (used, self.outdated_note, HISTORY_NOT_SAVED_NOTE if self.history_save_failed else None,
                                  self.when_note, self.lesson_note, self.pending_note) if note]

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
                 suggestions_loader=load_suggestions, suggestions_saver=save_suggestions, notice: bool | None = None,
                 lesson_extractor=extract_lesson, lessons_loader=load_lessons, lesson_adder=add_lesson, lesson_forgetter=forget_lessons,
                 archive_loader=load_history_archive, search_decider=None, vision=None, sleep=time.sleep, clipboard=None, reminders=None, battery_reader=None):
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
        self.lesson_extractor = lesson_extractor
        self.lessons_loader = lessons_loader
        self.lesson_adder = lesson_adder
        self.lesson_forgetter = lesson_forgetter
        self.archive_loader = archive_loader
        # Voice mode sets this: answers become one or two short sentences, unless the user asks for more.
        self.spoken = False
        # decider(message, today, context) -> a search query, None (no search needed) or False (no decision: use the rules).
        # Only the real model can decide; an injected generator has no such model behind it, so the rules decide.
        self.search_decider = search_decider if search_decider is not None else (
            self._ask_model_about_search if generator is generate else None)
        self.notice_in_background = True  # tests run the noticing step inline
        self._last_message_at = None
        self._last_web = None  # the web results the last answer was built from, kept for "tell me more"
        self._style = None  # reply style of the current message: None (English), "hinglish" or "devanagari"
        self._turn = ([], False)  # the conversation history while a memory tool runs
        self._lesson_turn = ("", "")  # the question and answer the user is correcting while save_lesson runs
        settings = load_settings()
        self.notice_enabled = settings.notice_enabled if notice is None else notice
        self.clock = clock or SystemClock(settings.timezone)
        self.settings = settings
        # Reminders and alarms: kept in the user's folder, fired by the scheduler in app.py, set and changed by conversation.
        self.reminders = reminders if reminders is not None else ReminderStore(settings.user_dir / REMINDERS_FILE, self.clock)
        self.reminder_flow = ReminderFlow(self)
        self.battery_reader = battery_reader or read_battery  # (percent, charging) or None; a fake in tests
        self.proactive = Proactive(self)
        self.stopwatch = stopwatch or Stopwatch()
        self.timers = timers or TimerManager()
        # confirm(tool, arguments) asks the user before a tool whose permission is "ask" runs.
        self.toolbox = ToolBox(self.clock, self.stopwatch, self.timers, searcher=lambda query: self.searcher(query), confirm=confirm,
                               workspace_dir=settings.workspace_dir)
        self._register_memory_tools()
        # Vision (Phase 6): the camera, the vision model and saved faces. Nothing is opened until a request needs it.
        self.vision = vision if vision is not None else Vision(settings)
        from commands.clipboard import copy_text
        self.clipboard = clipboard if clipboard is not None else copy_text
        self.announce = None  # voice mode speaks the short line said before the camera opens; otherwise it is a status note
        self.look_delay = 2.0  # seconds between that line and the capture, to hold the thing up
        self.read_delay = 4.0  # a note takes longer to pick up and hold steady than a face or an object
        self.sleep = sleep
        self._last_seen = None  # the last note Seal read, for "save this" / "summarise it"
        self._offered = False  # the last spoken answer ended with an offer of details ("Want the details?")
        self._reading_rest = ""  # the rest of a long note, read on after "go on"
        self._camera_turn = ([], False, None)  # history, whether it can be saved, and on_status while the camera tool runs
        self.aside = None  # aside(text, speak): how the UI shows or says something Seal says on its own (a watch's "someone came in")
        self.watch_flow = WatchFlow(self)
        self._face_offer = False  # Seal asked "want me to remember it?" after "do you remember my face?"
        self._register_camera_tool()
        self._read_text = ""
        self.toolbox.register(Tool(
            "reminders", "Set, list, move, delete and snooze reminders and alarms.", lambda arguments: arguments["action"],
            {"action": {"type": "string"}, "message": {"type": "string", "maxLength": 4000}}, ("action", "message"),
            offered_to_model=False, risk="change", action=lambda arguments: "change your reminders", label="reminder"))
        self._copyable = ""  # the last thing Seal read or said, for "copy it"
        self.toolbox.register(Tool("copy", "Copy the last thing Seal read or said to the clipboard.", self._copy_to_clipboard,
                                   offered_to_model=False, risk="change", action=lambda _arguments: "copy that to the clipboard",
                                   label="clipboard"))
        try:
            self.toolbox.set_policies(settings.tool_permissions)
        except UnknownToolError as error:
            raise ConfigurationError(f"tool_permissions names unknown tool(s): {error.args[0]}. "
                                     f"Known tools: {', '.join(sorted(self.toolbox.names()))}.") from None
        self.tools_mode = settings.tools_mode
        self.planning_mode = settings.planning_mode
        self.reply_language = settings.reply_language
        self.seal_gender = settings.seal_gender
        set_gender(self.seal_gender)  # Seal's fixed Hindi and Hinglish replies use the matching self-forms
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

    def _register_memory_tools(self) -> None:
        """Put memory on the tool registry. These run only when the user asks (or, for noticing and lessons, as Seal's own
        step after a reply), are never offered to the model, and may stop to ask the user, so they have no time limit."""
        def command(intent: str):
            return lambda arguments: self._memory_command(intent, arguments["message"], *self._turn)

        message = {"message": {"type": "string", "maxLength": 4000}}
        tools = [
            ("remember", "Save facts the user asked Seal to remember.",
             lambda arguments: self._remember(arguments["message"], *self._turn), "change", "save things to my memory"),
            ("correct_memory", "Replace a saved fact the user corrected.",
             lambda arguments: self._remember(arguments["message"], *self._turn, correcting=True), "change", "correct my memory"),
            ("list_memories", "List everything Seal remembers about the user.", command("memory_list"), "read", "show my memories"),
            ("explain_memory", "Say when and why a memory was saved.", command("memory_explain"), "read", "explain my memories"),
            ("forget_memory", "Forget saved memories (asks first).", command("memory_forget"), "change", "forget memories"),
            ("forget_all_memories", "Forget everything Seal remembers (asks first).", command("memory_forget_all"), "change",
             "forget everything"),
            ("review_noticed", "Go through the things Seal noticed: yes saves, no deletes.", command("memory_review"), "change",
             "go through the things I noticed"),
            ("check_saved", "Say whether something was saved.", command("memory_saved_check"), "read", "check my memory"),
            ("list_lessons", "List the lessons Seal learned from the user's corrections.", command("lessons_list"), "read",
             "show my lessons"),
            ("forget_lesson", "Forget lessons (asks first).", command("lesson_forget"), "change", "forget lessons"),
            ("save_lesson", "Learn a lesson from the user's correction of Seal's answer (asks before keeping it).",
             lambda arguments: self._save_lesson(arguments["message"]), "change", "learn from your correction"),
            ("notice_memories", "Notice facts worth remembering in a message and add them to the list to ask about.",
             lambda arguments: self._notice_now(arguments["message"]), "change", "notice things worth remembering"),
            ("address_name", "Save what the user wants to be called (asks first).",
             lambda arguments: self._call_me(arguments["message"], *self._turn), "change", "change what I call you"),
            ("search_chats", "Search old conversations for a topic.", lambda arguments: self._search_chats(arguments["message"]),
             "read", "search our old chats"),
        ]
        for name, description, run, risk, action in tools:
            self.toolbox.register(Tool(name, description, run, message, ("message",), offered_to_model=False, risk=risk,
                                       action=lambda _arguments, action=action: action, label="memory", timeout_seconds=None))

    # ------------------------------------------------------------------------------------------------ vision
    def _register_camera_tool(self) -> None:
        """The camera is "sensitive": a direct request ("what do you see") is its own consent, anything else would ask."""
        actions = sorted(set(CAMERA_ACTIONS.values()))
        self.toolbox.register(Tool(
            "camera", "Use the camera: look, read a note, take a photo, or recognise, remember or forget faces.",
            lambda arguments: self._camera_action(arguments["action"], arguments["message"]),
            {"action": {"type": "string", "enum": actions}, "message": {"type": "string", "maxLength": 4000}},
            ("action", "message"), offered_to_model=False, risk="sensitive",
            action=lambda arguments: "forget a saved face" if arguments.get("action") == "forget_face" else "use the camera",
            label="camera", timeout_seconds=None))

    def _vision_turn(self, intent: str, message: str, history: list[dict], history_available: bool, on_status) -> ChatResult:
        def record(reply: str, **details) -> ChatResult:
            return self._record_exchange(message, reply, history, history_available, intent=intent, **details)

        if intent == "vision_off":
            already = not self.vision.enabled
            watching = self.watch_flow.camera_off()  # "camera off" stops a watch at once
            try:
                self.vision.set_camera(False)
            except OSError:
                logger.error("Could not save the camera setting.", exc_info=True)
            return record(watching or self._say("camera_already_off" if already else "camera_off_done"))
        if intent == "vision_on":
            if not self.vision.allowed:
                return record(self._say("camera_disabled"))
            try:
                self.vision.set_camera(True)
            except OSError:
                logger.error("Could not save the camera setting.", exc_info=True)
            return record(self._say("camera_on_done"))
        if intent not in NO_CAMERA_NEEDED:  # these use no camera frame, so they work (and answer honestly) with the camera off
            if not self.vision.allowed:
                return record(self._say("camera_disabled"))
            if not self.vision.camera_on:
                return record(self._say("camera_is_off"))
        self._camera_turn = (history, history_available, on_status)
        try:
            return self.toolbox.call("camera", {"action": CAMERA_ACTIONS[intent], "message": message}, requested_by_user=True)
        except (ToolInputError, ToolNotAllowedError) as error:
            return ChatResult(error.user_message, intent)
        finally:
            self._camera_turn = ([], False, None)

    def _capture(self, line_key: str, delay: float | None = None):
        """Say the short line ("Hold it up, I'm looking."), give the user a moment, then take one frame."""
        if self.watch_flow.active and (frame := self.watch_flow.watcher.snapshot()) is not None:
            return frame  # the camera is already open for watching: use its newest picture
        line = self._say(line_key)
        on_status = self._camera_turn[2]
        if self.announce is not None:
            self.announce(line)
        elif on_status is not None:
            on_status(line)
        wait = self.look_delay if delay is None else delay
        if wait:
            self.sleep(wait)
        logger.info("Capturing now, %.1f s after the announcement.", wait)
        return self.vision.capture()

    def _camera_action(self, action: str, message: str) -> ChatResult:
        intent = next(name for name, value in CAMERA_ACTIONS.items() if value == action)
        history, history_available, on_status = self._camera_turn

        def record(reply: str, used_camera: bool = True, **details) -> ChatResult:
            labels = ("camera",) if used_camera else ()
            return self._record_exchange(message, reply, history, history_available, intent=intent,
                                         tools_used=labels, tool_labels=labels, **details)

        try:
            if action == "watch":
                return record(self.watch_flow.start(message, on_status))
            if action == "stop_watch":
                return record(self.watch_flow.stop(), used_camera=False)
            if action == "watch_report":
                return record(self.watch_flow.report(), used_camera=False)
            if action == "face_known":
                reply = self.watch_flow.face_known()
                self._face_offer = reply == self._say("face_known_no")
                return record(reply, used_camera=False)
            if action == "look":
                frame = self._capture("look_announce")
                answer = clean_reply(self.vision.describe(frame, message, self._style), message)
                return record(spoken.shorten(answer, self._style, allow_offer=False) if self.spoken else answer)
            if action == "read":
                result = record(self._read(self._capture("read_announce", self.read_delay)))
                if self._read_text:
                    self._copyable = self._read_text  # "copy it" copies the note itself, not "It says:"
                return result
            if action == "photo":
                from vision.camera import save_photo
                path = save_photo(self._capture("photo_announce"), self.vision.settings.user_dir / "photos")
                return record(self._say("photo_saved", name=str(path)))
            if action == "who":
                return record(self._who(message))
            if action == "remember_face":
                return self._remember_face(message, record)
            return self._forget_face(message, record)
        except VisionUnavailable as error:
            logger.warning("Vision failed: %s", error)
            return ChatResult(self._say("camera_failed", reason=error.user_message), intent, error="VisionError")
        except OSError:
            logger.error("Vision could not save or read a file.", exc_info=True)
            return ChatResult(self._say("camera_failed", reason=""), intent, error="VisionError")

    def _read(self, frame) -> str:
        """Read the note aloud in full; in voice mode a long note is read in parts. The text is kept for "save this"."""
        from vision.camera import brightness, frame_problem, sharpness
        problem = frame_problem(frame)
        logger.log(logging.WARNING if problem else logging.INFO, "Read request: frame brightness %.0f, sharpness %.0f%s.",
                   brightness(frame), sharpness(frame),
                    f" (looks {problem})" if problem else "")
        text = self.vision.transcribe(frame)
        self._reading_rest = ""
        self._read_text = text
        if not text:
            logger.warning("The vision model found no writing in the frame (%s).", problem or "frame looks fine")
            return self._say({"dark": "read_dark", "blurry": "read_blurry"}.get(problem, "read_nothing"))
        self._last_seen = text
        part, self._reading_rest = _reading_parts(text, READ_ALOUD_WORDS) if self.spoken else (text, "")
        return f"{self._say('read_intro')}\n{part}" + (f"\n\n{self._say('read_more')}" if self._reading_rest else "")

    def _read_on(self, message: str, history: list[dict], history_available: bool) -> ChatResult:
        part, self._reading_rest = _reading_parts(self._reading_rest, READ_ALOUD_WORDS)
        reply = part + (f"\n\n{self._say('read_more')}" if self._reading_rest else "")
        return self._record_exchange(message, reply, history, history_available, intent="vision_read")

    def _owner_name(self) -> str | None:
        try:
            values = _flat(value for _category, value in saved_values(self.memory_loader(), "name"))
        except OSError:
            return None
        return str(values[0]) if values else None

    def _face_name(self, who: str, possessive: bool = False) -> str:
        """How Seal speaks of an enrolled person: "your mom", "Rahul"; in Hindi and Hinglish the plain label ("mom")."""
        if self._style is None and who.islower():
            return f"your {who}'s" if possessive else f"your {who}"
        return f"{who}'s" if possessive and self._style is None else who

    def _who(self, message: str) -> str:
        frame = self._capture("look_announce" if not _WHO_AM_I.search(message.lower()) else "face_announce")
        faces = self.vision.find_faces(frame)
        store = self.vision.store
        names = [store.identify(face.embedding) for face in faces]
        if _WHO_AM_I.search(message.lower()):
            if OWNER not in names:
                return self._say("face_none") if not faces else self._say("who_am_i_unknown")
            name = self._owner_name()
            return self._say("who_am_i_named", name=name) if name else self._say("who_am_i_face")
        if not faces:
            return self._say("who_nobody")
        if names == [None]:
            return self._say("who_unknown")
        owner = self._owner_name()
        people = []
        for name in names:
            if name == OWNER:
                people.append(self._say("who_you_named", name=owner) if owner else self._say("who_you"))
            elif name is None:
                people.append(self._say("who_someone_unknown"))
            else:
                people.append(self._face_name(name))
        joined = people[0] if len(people) == 1 else ", ".join(people[:-1]) + self._say("who_and") + people[-1]
        return self._say("who_people", people=joined)

    def _remember_face(self, message: str, record) -> ChatResult:
        """Save a face embedding (never a photo), always after the user's yes."""
        who = face_person(message)
        store = self.vision.store
        known_names = {name.casefold(): name for name in store.names()}
        who = known_names.get(who.casefold(), who)
        faces = self.vision.find_faces(self._capture("face_announce"))
        if not faces:
            return record(self._say("face_none"))
        matched = [(face, store.identify(face.embedding)) for face in faces]
        same = [face for face, name in matched if name == who]
        unknown = [face for face, name in matched if name is None]
        if same:
            face = same[0]  # another sample of someone already saved makes recognition steadier
        elif len(unknown) == 1:
            face = unknown[0]
        elif not unknown:
            return record(self._say("face_is_known", who=self._face_name(matched[0][1]) if matched[0][1] != OWNER else self._say("who_you")))
        else:
            return record(self._say("face_too_many", who=self._say("who_you") if who == OWNER else self._face_name(who)))
        if self.confirm is None:
            return record(self._say("face_cant_ask"))
        if who == OWNER:
            agreed = self._ask("remember your face (only a face embedding is saved, never a photo)", "ask_face_me")
        else:
            agreed = self._ask(f"remember this face as {self._face_name(who)} (only a face embedding is saved, never a photo)",
                               "ask_face_other", who=self._face_name(who))
        if not agreed:
            return record(self._say("face_declined"))
        store.enroll(who, face.embedding)
        return record(self._say("face_saved_me") if who == OWNER else self._say("face_saved_other", who=self._face_name(who)))

    def _forget_face(self, message: str, record) -> ChatResult:
        """Delete a saved face embedding, after the user's yes."""
        who = face_person(message)
        store = self.vision.store
        saved = {name.casefold(): name for name in store.names()}.get(who.casefold())
        whose = "your" if who == OWNER else self._face_name(who, possessive=True)
        shown = self._say("who_you") if who == OWNER else self._face_name(who)
        if saved is None:
            return record(self._say("forget_face_none", whose=whose, who=shown), used_camera=False)
        if not self._ask(f"forget {whose} face", "ask_forget_face", who=shown):
            return record(self._say("forget_face_kept"), used_camera=False)
        store.forget(saved)
        return record(self._say("forget_face_done", whose=whose, who=shown), used_camera=False)

    def _address_name(self) -> str | None:
        """What the user asked to be called ("sir"), from memory."""
        try:
            values = _flat(value for _category, value in saved_values(self.memory_loader(), "address_as"))
        except OSError:
            return None
        return str(values[0]) if values else None

    def _call_me(self, message: str, history: list[dict], history_available: bool) -> ChatResult:
        """"Call me sir": saved as a memory after the user's yes, and used in replies from then on."""
        name = call_me_name(message) or ""
        intent = "call_me"
        if self.confirm is None:
            return self._record_exchange(message, self._say("call_me_cant_ask"), history, history_available, intent=intent)
        if not self._ask(f"call you {name} from now on", "ask_call_me", name=name):
            return self._record_exchange(message, self._say("call_me_kept"), history, history_available, intent=intent)
        try:
            if self._address_name() is not None:
                self.memory_replacer("profile", "address_as", name, source_message=message)
            else:
                self.memory_saver({"memories": [{"category": "profile", "key": "address_as", "value": name}]}, source_message=message)
        except OSError:
            logger.error("Could not save what to call the user.", exc_info=True)
            return ChatResult(self._say("save_failed"), intent, error="MemorySaveError")
        return self._record_exchange(message, self._say("call_me_done", name=name), history, history_available, intent=intent,
                                     remembered=(("profile", "address_as", name),))

    def _call_memory_tool(self, name: str, message: str, intent: str):
        try:
            return self.toolbox.call(name, {"message": message}, requested_by_user=True)
        except (ToolInputError, ToolNotAllowedError) as error:
            return ChatResult(error.user_message, intent)

    def _copy_to_clipboard(self, _arguments: dict) -> str:
        from commands.clipboard import ClipboardError
        text = re.sub(r"```[\w+-]*[ \t]*\n?|`", "", self._copyable).strip()
        if not text:
            return self._say("nothing_to_copy")
        try:
            self.clipboard(text)
        except ClipboardError:
            logger.warning("Could not copy to the clipboard.", exc_info=True)
            return self._say("copy_failed")
        return self._say("copied")

    def _local_places(self) -> tuple[str, ...]:
        try:
            memory = self.memory_loader()
            return tuple(str(value) for key in ("city", "location", "country", "hometown", "place", "home_city")
                         for _category, value in saved_values(memory, key))
        except Exception:
            return ()

    def _world_time(self, message: str) -> str:
        """"What's the time in India" when India is where the user is: just the time, with no excuse."""
        place = asked_place(message)
        now = self.toolbox.call("current_time", requested_by_user=True)
        try:
            zone_name = self.clock.now().tzname()
        except Exception:
            zone_name = None
        if place and is_local_place(place, getattr(self.clock, "timezone_name", None), zone_name, self._local_places()):
            return now
        return f"I can only tell the time where I am. {now}"

    def _run_tool(self, intent: str, message: str) -> str | None:
        """Answer a request the router recognised without the model, through the tool registry."""
        if intent in {"phone_call_unsupported", "messaging_unsupported"}:  # planned for the automation phase: one sentence, no offers
            return self._say("phone_unsupported" if intent == "phone_call_unsupported" else "messaging_unsupported")
        if intent == "copy":
            try:
                return self.toolbox.call("copy", requested_by_user=True)
            except ToolNotAllowedError as error:
                return error.user_message
        if intent == "world_time_unsupported":
            return self._world_time(message)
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
                shown_old = ", ".join(map(str, old))
                if any(_same(item_value, value) for item_value in old):
                    lines.append(self._say("already_knew", name=name, value=value))
                elif not existing or (key in MULTI_VALUE_KEYS and not key.startswith("favorite_")):
                    new.append(item)  # nothing to clash with, or a list that simply grows (hobbies, skills)
                elif correcting or self._ask(
                        f"replace your {name} ({shown_old}) with {value}" + (" instead of keeping both" if key in MULTI_VALUE_KEYS else ""),
                        "ask_replace_both" if key in MULTI_VALUE_KEYS else "ask_replace", name=name, old=shown_old, value=value):
                    self.memory_replacer(category, key, value, source_message=message)
                    lines.append(self._say("updated", name=name, value=value, old=shown_old))
                    remembered.append((category, key, value))
                elif self.confirm is None:
                    queued.append(item)  # no way to ask now; it goes on the "to ask" list
                    lines.append(self._say("clash_queued", name=name, old=shown_old, value=value))
                elif key in MULTI_VALUE_KEYS:
                    new.append({**item, "category": existing[0][0]})  # keep both, under the existing entry
                else:
                    lines.append(self._say("kept", name=name, old=shown_old))
            saved = self._timed("memory_save", lambda: self.memory_saver({"memories": new}, source_message=message)) if new else []
            if queued:
                self.suggestion_adder(queued, source_message=message)
        except LLMError as error:
            logger.warning("Memory extraction failed (%s): %s; nothing saved.", type(error).__name__, error)
            return ChatResult(error.user_message, intent, error=type(error).__name__)
        except OSError:
            logger.error("Could not save memory; nothing was remembered.", exc_info=True)
            return ChatResult(self._say("save_failed"), intent, error="MemorySaveError")
        if not saved and not lines:
            return ChatResult(self._say("nothing_to_remember"), intent)
        if saved:
            facts = "; ".join(f"{memory_commands.display_key(key)}: {value}" for _category, key, value in saved)
            lines.insert(0, self._say("got_it", facts=facts))
        return self._record_exchange(message, " ".join(lines), history, history_available,
                                     intent=intent, remembered=tuple(saved) + tuple(remembered))

    def _memory_command(self, intent: str, message: str, history: list[dict], history_available: bool) -> ChatResult:
        """List, explain or forget saved memories. Answered from the memory file only, never by the model."""
        try:
            memory = self.memory_loader()
            if intent == "memory_list":
                reply = memory_commands.list_reply(memory, self._style)
            elif intent == "memory_forget_all":
                reply = self._forget_everything(memory)
            elif intent == "memory_review":
                reply = self._review_suggestions()
            elif intent == "memory_saved_check":
                reply = self._saved_check(history)
            elif intent == "lessons_list":
                reply = self._list_lessons()
            elif intent == "lesson_forget":
                reply = self._forget_lessons(message)
            else:
                matches = memory_commands.find_memories(memory, message)
                if not matches and _REFERS_BACK.search(message.lower()):
                    # "forget that" / "how do you know that": the memory mentioned in Seal's last answer.
                    last = next((entry["content"] for entry in reversed(history) if entry.get("role") == "assistant"), "")
                    matches = memory_commands.find_memories(memory, last)
                if intent == "memory_explain":
                    reply = memory_commands.explain_reply(memory, self.provenance_loader(), matches, self._style)
                else:
                    reply = self._forget(memory, matches)
        except OSError:
            logger.error("Memory command failed.", exc_info=True)
            return ChatResult(self._say("memory_error"), intent, error="MemoryError")
        return self._record_exchange(message, reply, history, history_available, intent=intent)

    def _saved_check(self, history: list[dict]) -> str:
        """Say truthfully whether the user's previous message was saved, noted to ask about, or neither."""
        last = next((entry["content"] for entry in reversed(history) if entry.get("role") == "user"), None)
        if last is None:
            return self._say("check_first")
        saved = [f"{memory_commands.display_key(key)}: {memory_commands.show_value(record.get('value'))}"
                 for keys in self.provenance_loader().values() if isinstance(keys, dict)
                 for key, records in keys.items() for record in (records if isinstance(records, list) else [])
                 if isinstance(record, dict) and record.get("message") == last]
        if saved:
            return self._say("check_saved", items="; ".join(saved))
        facts = [item for item in self.suggestions_loader() if item.get("category") != "lesson"]
        noted = [f"{memory_commands.display_key(item['key'])}: {item['value']}" for item in facts if item.get("message") == last]
        if noted:
            return self._say("check_noted", items="; ".join(noted))
        waiting = [f"{memory_commands.display_key(item['key'])}: {item['value']}" for item in facts]
        if waiting:
            return self._say("check_waiting", items="; ".join(waiting))
        return self._say("check_nothing")

    def _say(self, key: str, **values) -> str:
        return say(key, self._style, **values)

    def _ask_question(self, what: str, question: str) -> bool | None:
        """Ask a yes/no question that is already worded ("Remind you on ...?"). None when there is no way to ask."""
        if self.confirm is None:
            return None
        # "says_declined": the caller says what happens when the answer is not a yes ("Okay, I didn't set it."), so the voice
        # session adds nothing of its own: one line, not two.
        return bool(self.confirm(_MEMORY_QUESTION, {"what": what, "question": question, "says_declined": True}))

    def _ask(self, what: str, question_key: str | None = None, **values) -> bool:
        """Ask a yes/no question about memory. ``what`` words it in English ("Seal wants to <what>. Allow?");
        for Hindi and Hinglish messages the question in that style goes along as "question"."""
        if self.confirm is None:
            return False
        arguments = {"what": what}
        if question_key and self._style and (question := say(question_key, self._style, **values)):
            arguments["question"] = question
        return bool(self.confirm(_MEMORY_QUESTION, arguments))

    def _review_suggestions(self) -> str:
        """Ask about each noticed fact: yes saves it, no deletes it for good."""
        suggestions = self.suggestions_loader()
        if not suggestions:
            return self._say("review_empty")
        if self.confirm is None:
            return self._say("review_need_ask", count=len(suggestions), things=things(len(suggestions)))
        saved, skipped = [], 0
        for item in suggestions:
            category, key, value, source = item["category"], normalise_key(item["key"]), item["value"], item.get("message")
            if category == "lesson":  # a lesson from a correction, kept while there was no way to ask
                if self._ask(f"keep this lesson for next time: \"{value}\"", "ask_keep_lesson", lesson=value):
                    self.lesson_adder(str(value), question=item.get("question"), correction=source)
                    saved.append("lesson: " + str(value).rstrip("."))
                else:
                    skipped += 1
                continue
            name = memory_commands.display_key(key)
            old = _flat(value for _category, value in saved_values(self.memory_loader(), key))
            if any(_same(item_value, value) for item_value in old):
                continue
            noticed = f" (from when you said \"{source}\")" if source else ""
            noticed_question = say("ask_noticed_from", self._style, message=source) if source and self._style else ""
            if old and not (key in MULTI_VALUE_KEYS and not key.startswith("favorite_")):
                shown_old = ", ".join(map(str, old))
                if self._ask(f"replace your {name} ({shown_old}) with {value}{noticed}", "ask_replace", name=name, old=shown_old,
                             value=value):
                    self.memory_replacer(category, key, value, source_message=source)
                    saved.append(f"{name}: {value}")
                else:
                    skipped += 1
            elif self._ask(f"remember that your {name} is {value}{noticed}", "ask_remember", name=name, value=value,
                           noticed=noticed_question):
                self.memory_saver({"memories": [{"category": category, "key": key, "value": value}]}, source_message=source)
                saved.append(f"{name}: {value}")
            else:
                skipped += 1
        self.suggestions_saver([])
        parts = [self._say("review_saved", items="; ".join(saved)) if saved else self._say("review_nothing_saved")]
        if skipped:
            parts.append(self._say("review_deleted", count=skipped))
        return " ".join(parts)

    def _notice_now(self, message: str) -> int:
        found = self.suggester(message).get("memories", [])
        added = self.suggestion_adder(found, source_message=message) if found else []
        if added:
            logger.info("Noticed %d possible memory item(s) to ask about.", len(added))
        return len(added)

    def _notice(self, message: str) -> None:
        """Look for facts worth remembering in an ordinary message and queue them for the user's approval."""
        if self.toolbox.policy("notice_memories") != ALLOW:
            return  # turned off, or set to "ask": noticing runs in the background, where Seal cannot ask

        def work():
            try:
                self.toolbox.call("notice_memories", {"message": message})
            except Exception:  # noticing is optional; it must never disturb the conversation
                logger.warning("Noticing step failed.", exc_info=True)

        if self.notice_in_background:
            threading.Thread(target=work, name="seal-notice", daemon=True).start()
        else:
            work()

    def proactive_lines(self) -> list[str]:
        """What Seal says before answering the next message: the morning check-in, a low-battery warning, an offer to remind you
        of a date. Nothing during quiet hours. Cheap: no model is called."""
        try:
            return self.proactive.lines(self.clock.now())
        except Exception:
            logger.error("Could not work out proactive lines.", exc_info=True)
            return []

    def startup_notes(self) -> list[str]:
        """Lines to say when Seal starts: reminders that came due while it was closed ("While you were away: ...")."""
        try:
            return self.reminder_flow.away_lines()
        except Exception:
            logger.error("Could not check for missed reminders.", exc_info=True)
            return []

    def reminder_text(self, reminder) -> str:
        """What to say or print when a reminder fires."""
        return self.reminder_flow.fire_text(reminder)

    def pending_note(self) -> str | None:
        """A line about things Seal noticed and wants to ask about, or None."""
        try:
            count = len(self.suggestions_loader())
        except OSError:
            return None
        if not count:
            return None
        return self._say("pending_note", count=count, things=things(count))

    def _forget(self, memory: dict, matches: list) -> str:
        if not matches:
            return self._say("forget_none")
        if len(matches) > 5:
            return self._say("forget_too_many")
        if not self._ask(memory_commands.forget_description(memory, matches), "ask_forget",
                         items=memory_commands.describe_items(memory, matches, self._style)):
            return self._say("forget_kept") if self.confirm is not None else self._say("need_to_ask")
        removed = self.memory_forgetter(matches)
        logger.info("Forgot %d memory item(s) at the user's request.", len(removed))
        return self._say("forget_done", items=memory_commands.describe_items(memory, [(category, key, value) for category, key, value in removed],
                                                                            self._style))

    def _forget_everything(self, memory: dict) -> str:
        count = len(memory_commands.all_entries(memory))
        if not count:
            return self._say("forget_all_empty")
        if not self._ask(f"forget everything it remembers about you ({count} {things(count)})", "ask_forget_all", count=count):
            return self._say("forget_all_kept") if self.confirm is not None else self._say("need_to_ask")
        self.memory_wiper()
        logger.info("Forgot all %d memories at the user's request.", count)
        return self._say("forget_all_done", count=count, things=things(count))

    def _list_lessons(self) -> str:
        lessons = self.lessons_loader()
        if not lessons:
            return self._say("lessons_empty")
        lines = [f"- {item['lesson']}" for item in lessons]
        return (self._say("lessons_header") + "\n" + "\n".join(lines) + "\n\n"
                + self._say("lessons_footer", count=len(lessons), lessons=lessons_word(len(lessons))))

    def _forget_lessons(self, message: str) -> str:
        lessons = self.lessons_loader()
        everything = re.search(r"\ball (?:the |my |your |of )*lessons\b|\bevery lesson\b|\bsaare sabak\b|सारे सबक", message.lower())
        chosen = lessons if everything else find_lessons(lessons, message)
        if not chosen:
            return self._say("lesson_forget_none")
        shown = "; ".join(f"\"{item['lesson']}\"" for item in chosen)
        if not self._ask(f"forget {'these lessons' if len(chosen) != 1 else 'this lesson'}: {shown}", "ask_forget_lessons", lessons=shown):
            return self._say("forget_kept") if self.confirm is not None else self._say("need_to_ask")
        count = self.lesson_forgetter(chosen)
        logger.info("Forgot %d lesson(s) at the user's request.", count)
        return self._say("lesson_forget_done", count=count, lessons=lessons_word(count))

    def _learn_from_correction(self, correction: str, question: str, answer: str) -> str | None:
        """After the user corrects Seal's answer: work out the lesson and ask whether to keep it."""
        self._lesson_turn = (question, answer)
        try:
            return self.toolbox.call("save_lesson", {"message": correction})
        except ToolNotAllowedError:
            return None
        except Exception:  # learning is optional; it must never break the conversation
            logger.warning("Lesson step failed.", exc_info=True)
            return None
        finally:
            self._lesson_turn = ("", "")

    def _save_lesson(self, correction: str) -> str | None:
        question, answer = self._lesson_turn
        try:
            lesson = self._timed("lesson_extract", lambda: self.lesson_extractor(question, answer, correction))
        except LLMError as error:
            logger.warning("Lesson extraction failed (%s); no lesson.", type(error).__name__)
            return None
        if not lesson or any(_same(lesson, item["lesson"]) for item in self.lessons_loader()):
            return None
        if self.confirm is None:
            self.suggestion_adder([{"category": "lesson", "key": "lesson", "value": lesson, "question": question}],
                                  source_message=correction)
            return self._say("lesson_queued")
        if not self._ask(f"keep this lesson for next time: \"{lesson}\"", "ask_keep_lesson", lesson=lesson):
            return self._say("lesson_declined")
        self.lesson_adder(lesson, question=question, correction=correction)
        logger.info("Saved a lesson from the user's correction.")
        return self._say("lesson_kept")

    def _search_chats(self, message: str) -> list:
        """Messages from the saved history and its archive that match the topic of a search request."""
        topic, period = chat_search.parse_request(message)
        now = self.clock.now()
        start, end = chat_search.period_range(period, now)
        entries = [*self.archive_loader(), *self._turn[0]]
        return chat_search.search(entries, topic, start, end, now.tzinfo)

    def _record_exchange(self, message: str, reply: str, history: list[dict], history_available: bool, **details) -> ChatResult:
        self._copyable = reply
        if not history_available:
            return ChatResult(reply, history_save_failed=True, **details)
        try:
            at = self.clock.now().astimezone(timezone.utc).isoformat(timespec="seconds")
        except Exception:  # an unusable time zone must not stop the conversation being saved
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        # The time each message was sent, so old chats can be searched by date ("last week").
        history.extend(({"role": "user", "content": message, "at": at}, {"role": "assistant", "content": reply, "at": at}))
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
            if _stop_requested(on_text):
                break  # the short spoken answer is complete; closing the stream stops the model
        return "".join(pieces).strip()

    def _web_search_allowed(self) -> bool:
        return self.web_search_enabled and self.toolbox.policy("web_search") != BLOCK

    def _ask_model_about_search(self, message: str, today: str, context: str = "", force: bool = False):
        """One short call to the main model, without thinking: "SEARCH: <query>", "NO", or no usable answer (False)."""
        return search_decision.decide(lambda prompt: generate(prompt, think=False, max_tokens=search_decision.MAX_DECISION_TOKENS),
                                      message, today, context, force)

    def _search_query_after_doubt(self, message: str, asked: str, answered: str, now) -> str:
        """The query for a search after an unsure answer; the model words it, else it is the message itself."""
        today = describe_now(now) if now is not None else datetime.now().strftime("%A %d %B %Y")
        context = f"Previous question: {asked[:200]}\nPrevious answer: {answered[:300]}" if asked and answered else ""
        found = self.search_decider(message, today, context, True) if self.search_decider is not None else False
        return search_decision.faithful_query(found, message) if found else (search_topic(message) or message)

    def _search_plan(self, message: str, history: list[dict], today: str) -> tuple[str | None, bool, bool]:
        """(query to search for or None, whether the answer should still be checked for doubt, whether the model itself
        said a search is needed) for a message the model answers.

        Factual questions about the outside world are put to the model ("can you be sure you know this?"). When it gives no
        usable answer, the rules in core/router.py decide. Messages that are not such questions are never searched."""
        if not self._web_search_allowed() or not search_decision.worth_deciding(message):
            return None, False, False
        asked = next((entry["content"] for entry in reversed(history) if entry.get("role") == "user"), "")
        answered = next((entry["content"] for entry in reversed(history) if entry.get("role") == "assistant"), "")
        context = f"Previous question: {asked[:200]}\nPrevious answer: {answered[:300]}" if asked and answered else ""
        decided = self.search_decider(message, today, context) if self.search_decider is not None else False
        if decided:
            decided = search_decision.faithful_query(decided, message)
        if not decided and may_need_current_information(message):
            # No usable answer from the model, or it was sure of something the rules know changes with time (who holds an
            # office, "latest", a price): search. The model's NO is trusted only for knowledge that stays the same.
            return search_topic(message) or message, True, False
        return decided or None, True, bool(decided)

    def _auto_search(self, query: str, message: str = "") -> tuple[str, list | None]:
        """Search on Seal's own initiative, under the web_search permission: ("ok", results), ("blocked", None) when the
        user turned it off or declined, or ("failed", None). A query that finds nothing is retried in simpler words,
        because search engines return nothing for a long, over-specific query."""
        # A search Seal decides on itself runs without asking, like "search for ...", unless the user chose web_search = "ask".
        approved = self.toolbox.explicitly("web_search") != ASK
        if not approved:
            # web_search = "ask": one question for the whole search, not one per rewording or retry.
            if self.confirm is None or not self.confirm(self.toolbox._tools["web_search"], {"query": query}):
                return "blocked", None
            approved = True
        words = query.split()
        variants = list(dict.fromkeys(q for q in (query, " ".join(words[:3]), search_topic(message) if message else "") if q))
        results = []
        for variant in variants[:3]:
            for attempt in range(2):  # the search backend sometimes fails once and works on the next call
                try:
                    results = self._timed("web_search", lambda: self.toolbox.call("web_search", {"query": variant}, requested_by_user=approved))
                    break
                except ToolNotAllowedError:
                    return "blocked", None
                except Exception:  # no internet, a slow search, a flaky backend
                    logger.warning("Web search failed.", exc_info=True)
                    if attempt:
                        # Failed twice: the search itself is down (no internet), and other wordings would only make the
                        # user wait longer for the same failure. Nothing could be checked: the answer says so.
                        return "failed", None
            if results:
                break
        return "ok", results

    def _honest(self, text: str) -> str:
        """A chat reply cannot truthfully say it sees, watches or has done something: a tool does those. Such sentences go."""
        cleaned = honesty.clean(text, self._say("no_sight_claim"), self._say("no_action_claim"))
        if cleaned != text:
            logger.info("Removed a claim to see or have done something from a chat reply.")
        return cleaned

    def _check_numbers(self, answer: str, web_context: str, message: str, now) -> str:
        """The answer without figures that are not in the search results: Seal says it couldn't find them, never estimates."""
        clock = describe_now(now) if now is not None else ""
        checked, outcome = answer_check.check_numbers(answer, web_context, message, clock)
        if outcome == "ok":
            return answer
        logger.info("Dropped numbers that are not in the search results (%s).", outcome)
        if outcome == "nothing":
            return self._say("numbers_missing")
        return f"{checked} {self._say('numbers_left_out')}"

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
                if _stop_requested(on_text):
                    break
            text = "".join(pieces).strip()
            if text:
                said.append(text)
            if not calls or _stop_requested(on_text):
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
        if not _has_words(message):
            return ChatResult(NOT_CAUGHT_REPLY)  # only punctuation or symbols: nothing to answer, nothing to save
        offered_before, self._offered = self._offered, False  # was Seal's last answer an offer of details?
        self.reminder_flow.new_turn()
        intent = detect_intent(message)
        if self.reminder_flow.pending is not None and re.fullmatch(r"\W*\d{1,2}(?::\d{2})?\W*", message):
            intent = "llm"  # "9" answering "what time?" is not a sum
        answering_time = self.reminder_flow.pending is not None and self.reminder_flow.is_time_answer(message)
        if answering_time:
            intent = "llm"  # "9.38 p.m.", "nine thirty eight pm", "नौ बजकर अड़तीस मिनट": the answer to "what time?", not noise or a sum
        if intent == "llm" and self.reminder_flow.focus and (followup := reminder_followup(message)):
            intent = followup  # "delete it" right after a reminder was set, listed or rang
        if intent == "face_who" and _WHO_AM_I.search(message.lower()) and not (self.vision.enabled and self.vision.store.names()):
            intent = "llm"  # no face to recognise: "who am I" is answered from what Seal knows about the user
        self._style = detect_reply_style(message) if not self.reply_language else (
            "devanagari" if self.reply_language.strip().lower() in {"hindi", "हिंदी", "हिन्दी"} else None)
        # Hindi and Hinglish messages (or every message, when a non-English reply language is fixed)
        # go to the language model when one is set.
        wants_language_model = (self.reply_language.lower() != "english" if self.reply_language else detect_reply_style(message))
        self._model = self.language_model if self.language_model and wants_language_model else None
        rewrite_with = self._model
        if intent == "exit":
            return ChatResult("Goodbye.", intent)
        if intent == "say" and (words := say_request(message)):
            return ChatResult(words[:1].upper() + words[1:] + ("" if words[-1] in ".!?" else "."), intent)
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
        if intent == "llm" and not answering_time and looks_garbled(message):
            return ChatResult(self._say("not_caught_ask"), intent)  # noise from speech recognition: ask again, never search or guess
        if intent == "llm" and not answering_time and search_decision.is_game_move(message):
            return ChatResult(self._say("chess_move"), intent)  # "pawn e5" (heard as "Bon E5"): nothing to look up or chat about
        if intent == "llm" and not answering_time and self.spoken and search_decision.is_unclear_fragment(message):
            return ChatResult(self._say("unclear_input"), intent)  # one stray word, most likely mis-heard: ask, don't guess

        try:
            history = self._timed("history_load", self.history_loader)
            history_available = True
        except OSError:
            # Includes PersistenceError: stored history is unreadable, so it must not be overwritten.
            logger.error("Could not load conversation history; answering without it and not saving this exchange.", exc_info=True)
            history, history_available = [], False
        reading_rest, self._reading_rest = self._reading_rest, ""
        if reading_rest and (_READ_ON.match(message) or spoken.is_follow_up(message) or spoken.is_yes(message)):
            self._reading_rest = reading_rest
            return self._read_on(message, history, history_available)
        if self.proactive.pending_offer is not None and (offer_reply := self.proactive.answer_offer(message, self.clock.now())):
            return self._record_exchange(message, offer_reply, history, history_available, intent="offer")
        if self.reminder_flow.pending_offer is not None and (offered := self.reminder_flow.answer_offer(message, history, history_available)):
            return offered
        if self.reminder_flow.pending is not None and (answered := self.reminder_flow.answer_pending(message, history, history_available)):
            return answered
        if intent in REMINDER_INTENTS:
            return self.reminder_flow.command(intent, message, history, history_available)
        offered_face, self._face_offer = self._face_offer, False
        if offered_face and spoken.is_yes(message):
            return self._vision_turn("face_enroll", "remember my face", history, history_available, on_status)
        if intent in VISION_INTENTS:
            return self._vision_turn(intent, message, history, history_available, on_status)
        if intent in MEMORY_TOOLS:
            memory_message = message
            if intent == "remember" and self._last_seen and _REFERS_BACK.search(message.lower()) and len(message.split()) <= 6:
                # "save this" / "remember this" right after Seal read a note: the note is what to remember.
                memory_message = f"{message}: {self._last_seen}"
            self._turn = (history, history_available)
            try:
                return self._call_memory_tool(MEMORY_TOOLS[intent], memory_message, intent)
            finally:
                self._turn = ([], False)
        past_chats, found = None, []
        if intent == "chat_search":
            topic, period = chat_search.parse_request(message)
            if not keywords(topic):
                return self._record_exchange(message, self._say("search_no_topic"), history, history_available, intent=intent)
            self._turn = (history, history_available)
            try:
                matches = self._call_memory_tool("search_chats", message, intent)
            except OSError:
                logger.error("Could not read old conversations.", exc_info=True)
                return ChatResult(self._say("search_failed"), intent, error="HistoryError")
            finally:
                self._turn = ([], False)
            if isinstance(matches, ChatResult):  # turned off in the settings
                return matches
            if not matches:
                period_words = chat_search.describe_period(period)
                reply = self._say("search_none", topic=topic, period=self._say("search_period", period=period_words) if period_words else "")
                return self._record_exchange(message, reply, history, history_available, intent=intent)
            found = matches
            past_chats = chat_search.format_excerpts(matches, self.clock.now())
        try:
            memory = self._timed("memory_load", self.memory_loader)
        except OSError:
            logger.error("Could not load long-term memory; answering without it.", exc_info=True)
            memory = {}
        relevant_memory = self._timed("memory_select", lambda: select_memory(memory, message))
        try:
            now = self.clock.now()
        except Exception:  # an unusable time zone must not stop the answer
            now = None
        previous_question = next((entry["content"] for entry in reversed(history) if entry.get("role") == "user"), "")
        previous_answer = next((entry["content"] for entry in reversed(history) if entry.get("role") == "assistant"), "")
        # Seal searches whenever it cannot be sure it knows (see _search_plan), and checks an answer it gave without searching.
        auto_query, check_for_doubt, searched_by_seal, model_asked_to_search = None, False, False, False
        # "Tell me more" has no topic of its own: it goes on from the last answer, with the same web results if it had any.
        follow_up = intent == "llm" and spoken.is_follow_up(message, previous_answer, offered_before)
        if follow_up:
            check_for_doubt = self._web_search_allowed() and self._last_web is None
        elif intent == "llm" and not is_answer_correction(message):
            today = describe_now(now) if now is not None else datetime.now().strftime("%A %d %B %Y")
            auto_query, check_for_doubt, model_asked_to_search = self._search_plan(message, history, today)
        if intent == "web":
            # "search the web" alone means: search what we were just talking about.
            query = extract_search_query(message) or _earlier_topic(history)
            if not query:
                return ChatResult(SEARCH_TOPIC_REPLY, intent)
            try:
                results = self._timed("web_search", lambda: self.toolbox.call("web_search", {"query": query}, requested_by_user=True))
            except WebSearchError:
                logger.warning("Web search failed.", exc_info=True)
                return ChatResult(WEB_SEARCH_FAILED_REPLY, intent, error="WebSearchError")
            except ToolNotAllowedError as error:
                return ChatResult(error.user_message, intent)
            if not results:
                return ChatResult(_nothing_found(query), intent, used_web=True)
            web_context = build_web_context(results)
        elif auto_query:
            status, results = self._auto_search(auto_query, message)
            if status == "failed":
                return ChatResult(NO_ONLINE_REPLY, intent, error="WebSearchError")
            if status == "ok" and not results:
                return ChatResult(_nothing_found(auto_query) if auto_query.startswith("site:") else NOT_FOUND_ONLINE_REPLY, intent,
                                  used_web=True)
            if status == "blocked" and model_asked_to_search:
                # Seal cannot be sure it knows this and may not search: it says so instead of guessing.
                return ChatResult(NOT_SEARCHED_REPLY, intent)
            web_context = build_web_context(results) if status == "ok" else None
            searched_by_seal = web_context is not None  # shown as "(Used: web search.)": the user did not ask for it
            check_for_doubt = False  # it was searched (or the user said no): nothing left to check
        elif follow_up and self._last_web:
            web_context, searched_by_seal = self._last_web, True
        else:
            web_context = None
        if intent in {"llm", "web"}:
            self._last_web = web_context
        try:
            noted = self.suggestions_loader()
        except OSError:
            noted = []
        try:
            lessons = select_lessons(self.lessons_loader(), message)
        except OSError:
            lessons = []
        # The user says Seal's last answer was wrong: after replying, Seal offers to keep the lesson.
        correcting_answer = intent == "llm" and is_answer_correction(message)
        selected_context = select_context(history, message)
        if not self.reply_language and _english_message(message):
            # Earlier Hindi turns pull a small model into Hindi ("keep the language of the conversation"): an English message
            # is answered from the English part of the conversation only.
            selected_context = [entry for entry in selected_context if detect_reply_style(entry.get("content", "")) is None]
        context, asked_before, earlier_answers = _without_repeats(selected_context, message)
        if past_chats is not None:
            # Earlier answers to searches can be wrong (a made-up date); the excerpts are the truth, so hide them.
            context = _without_searches(context)
        # Voice mode: short answers, unless the user asks for more ("tell me more", "in detail", a yes to "Want the details?").
        long_answer = self.spoken and spoken.wants_long_answer(message, previous_answer, offered_before)
        trim = self.spoken  # short answers are cut to two sentences, long ones to about 120 words
        # "Want the details?" only after a real question: not after "I asked.", small talk or a remark (the message decides).
        offer_ok = spoken.offer_allowed(message) and not search_decision.is_chat(message)

        # A yes to "Want the details?" may be misheard ("give me the deals"): the model is told what it meant.
        prompt_message = (ACCEPTED_OFFER_MESSAGE if follow_up and offered_before and not spoken.is_plain_follow_up(message) else message)

        try:
            situation = situation_text(self, self.clock.now(), _last_spoke_at(history))  # cheap: no model, one battery read
        except Exception:
            logger.warning("Could not build the situation block.", exc_info=True)
            situation = None

        def build(web: str | None) -> list[dict]:
            built = build_prompt(relevant_memory, context, prompt_message, web, self.reply_language, noted, lessons, past_chats, now,
                                 self.seal_gender, self.spoken, long_answer, self.vision.enabled, self._address_name(), situation, offer_ok)
            if follow_up:
                built[0] = {**built[0], "content": built[0]["content"] + MORE_DETAIL_NOTE}
            if web and names_only_a_site(message):
                built[0] = {**built[0], "content": built[0]["content"] + SITE_ONLY_NOTE}
            if asked_before:
                # A small model copies its earlier answer word for word when it can see it; this keeps replies fresh.
                built[0] = {**built[0], "content": built[0]["content"] + REPEATED_QUESTION_NOTE.format(times=asked_before + 1)}
            return built

        prompt = self._timed("prompt_build", lambda: build(web_context))
        think = needs_deep_thinking(message)
        delivered, tools_used, revised = [], [], []
        if searched_by_seal:
            tools_used.append("web_search")
        held = []  # an answer held back until it has been checked

        def show(text: str) -> None:
            if text:
                delivered.append(text)
                on_text(text)

        def final_text(raw: str) -> str:
            text = clean_reply(raw, message, trim)
            return spoken.shorten(text, self._style, long_answer, offer_ok) if trim else text

        # A repeated question is answered first and shown after checking it is not the old answer again; an answer given
        # without searching is shown after checking it does not sound unsure (then it is searched and answered again).
        # A repeated question, or "tell me more" (a small model likes to say its last answer again), is checked before it is shown.
        check_repeat = bool(asked_before) or (follow_up and bool(previous_answer))
        claim_risk = intent in {"llm", "web"} and honesty.claim_risk(message)  # "what do you see": a chat reply must not claim a look
        holding = check_for_doubt or check_repeat or web_context is not None or claim_risk  # a searched answer is checked first

        def new_output(hold: bool) -> _Output:
            held.clear()
            return _Output(message, held.append if hold else show, trim, self._style, long_answer, offer_ok)

        output = None if on_text is None else new_output(holding)
        stream_to = output
        if check_repeat and output is not None:
            stream_to = lambda _piece: None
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
            repeated = ((asked_before and _repeats_answer(final_text(reply), earlier_answers))
                        or (follow_up and _restates(final_text(reply), previous_answer)))
            if repeated:
                # Same words as before: show the model its earlier answers and make it say something else.
                logger.info("Model repeated an earlier answer; asking again.")
                shown = "\n".join(f"- {answer[:400]}" for answer in (earlier_answers[-3:] if asked_before else [previous_answer]))
                prompt[0] = {**prompt[0], "content": prompt[0]["content"] + REPEAT_RETRY_NOTE.format(answers=shown)}
                reply = self._timed("llm_generate", generate_reply)
            if check_for_doubt and search_decision.sounds_unsure(final_text(reply)):
                # Seal answered from memory and is not sure: search, and answer again from the results (nothing was shown yet).
                logger.info("The answer sounded unsure; searching and answering again.")
                query = self._timed("search_query", lambda: self._search_query_after_doubt(message, previous_question,
                                                                                         previous_answer, now))
                status, results = self._auto_search(query, message)
                if status == "failed":
                    return ChatResult(NO_ONLINE_REPLY, intent, error="WebSearchError", used_thinking=think)
                if status == "ok":
                    if not results:
                        return ChatResult(NOT_FOUND_ONLINE_REPLY, intent, used_web=True, used_thinking=think)
                    web_context = self._last_web = build_web_context(results)
                    tools_used.append("web_search")
                    prompt = build(web_context)
                    holding = True
                    output = None if on_text is None else new_output(True)
                    stream_to = (lambda _piece: None) if check_repeat and output is not None else output
                    reply = self._timed("llm_generate", generate_reply)
        except LLMError as error:
            # The failure reply is not a real assistant turn, so this exchange is not added to history.
            logger.warning("LLM generation failed (%s): %s; exchange not saved to history.", type(error).__name__, error)
            return ChatResult(error.user_message, intent, used_web=web_context is not None, error=type(error).__name__,
                              streamed=False, used_thinking=think, tools_used=tuple(tools_used),
                              tool_labels=self._tool_labels(tools_used), used_planning=planned)
        if output is not None:
            if check_repeat:
                output(reply)
            output.finish()
            self._offered = bool(output.trimmer is not None and output.trimmer.offered)
            if holding:
                shown = "".join(held)
                if web_context is not None and intent in {"llm", "web"}:
                    checked = self._check_numbers(shown, web_context, message, now)
                    if checked != shown:
                        shown = reply = checked
                if intent in {"llm", "web"} and (honest := self._honest(shown)) != shown:
                    shown = reply = honest
                show(shown)
        elif web_context is not None and intent in {"llm", "web"}:
            reply = self._check_numbers(final_text(reply), web_context, message, now)
        reply = final_text(reply)
        if output is None and intent in {"llm", "web"}:
            reply = self._honest(reply)
        outdated = None
        if intent == "llm" and web_context is None and may_need_current_information(message):
            outdated = OUTDATED_NOTE_WEB if self.web_search_enabled else OUTDATED_NOTE_NO_WEB
        if intent == "llm" and self.notice_enabled and not correcting_answer and _ABOUT_SELF.search(message.lower()) \
                and not message.rstrip().endswith("?"):
            self._notice(message)
        result = self._record_exchange(message, reply, history, history_available, intent=intent, used_web=web_context is not None,
                                       streamed=bool(delivered), used_thinking=think, outdated_note=outdated,
                                       tools_used=tuple(tools_used), tool_labels=self._tool_labels(tools_used),
                                       used_planning=planned, revised=any(revised))
        if found and not chat_search.says_when(reply, found, now := self.clock.now()):
            # The model often leaves out the date; the user asked "when", so Seal adds it from the saved history.
            if when := chat_search.when_summary(found, now, self._style):
                result = replace(result, when_note=self._say("search_when", when=when))
        if correcting_answer and previous_answer:
            result = replace(result, lesson_note=self._learn_from_correction(message, previous_question, previous_answer))
        return result
