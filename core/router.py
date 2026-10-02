"""Route deterministic operations that must not be fabricated by an LLM."""

import re

# Web search is used only when the user explicitly asks for it, so personal messages stay local.
_SEARCH_COMMAND = re.compile(
    r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:please |can you |could you |would you |will you )?"
    r"(?:search(?: the web| online| the internet)?(?: for)?|look up|google|find online|browse for)\b[\s,:]*",
)
_EXPLICIT_WEB_REQUEST = re.compile(
    r"\b(?:search the web|search online|search the internet|on the internet|online search|look (?:it|this|that) up online)\b"
    r"|\b(?:latest|recent|today'?s|breaking) (?:news|headlines)\b|\bnews (?:about|on|for|from)\b|\bwhat'?s in the news\b"
    r"|\b(?:what'?s|what is|how'?s|how is) the weather\b|\bweather (?:in|for|at|today|tomorrow|forecast|this week)\b|\bweather forecast\b"
    r"|\b(?:current|latest|today'?s) (?:price|stock price|share price|exchange rate) of\b|\bstock price of\b"
)


# Memories are saved only when the user explicitly asks, e.g. "remember that my favourite game is chess".
_REMEMBER_COMMAND = re.compile(
    r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:please |can you |could you )?(?:remember|note|save)(?: that| this)?\b(?! when\b| me\b)"
)


def is_remember_request(text: str) -> bool:
    return bool(_REMEMBER_COMMAND.match(text.lower().strip()))


def is_explicit_web_request(text: str) -> bool:
    text = text.lower().strip()
    return bool(_SEARCH_COMMAND.match(text) or _EXPLICIT_WEB_REQUEST.search(text))


def extract_search_query(message: str) -> str:
    """Drop the leading search command so only the actual query is sent to the search engine."""
    query = _SEARCH_COMMAND.sub("", message.strip().lower(), count=1).strip(" ?.!")
    if not query:
        return message.strip()
    start = message.lower().find(query)
    return message[start:start + len(query)] if start >= 0 else query


def detect_intent(message: str) -> str:
    text = message.lower().strip()
    if text in {"exit", "quit"}:
        return "exit"
    if re.fullmatch(r"[0-9.\+\-\*\/\(\)\%\s]+", text):
        return "calculator"
    if re.search(r"\b(set|start) (a )?timer\b", text):
        return "timer_set"
    if re.search(r"\b(cancel|stop|clear|reset) (the )?timer\b", text):
        return "timer_cancel"
    if re.search(r"\b(timer status|time left|time remaining|how much time.*timer)\b", text):
        return "timer_status"
    if re.search(r"\b(start|begin) (the )?(stopwatch|counting)\b", text):
        return "stopwatch_start"
    if re.search(r"\b(stop|pause) (the )?stopwatch\b", text):
        return "stopwatch_stop"
    if re.search(r"\b(reset|clear) (the )?stopwatch\b", text):
        return "stopwatch_reset"
    if re.search(r"\b(stopwatch|elapsed time|seconds have passed|how long has.*passed)\b", text):
        return "stopwatch_elapsed"
    if re.search(r"\bwhat date is it\b|\b(what('?s| is)|tell me) (the )?(current )?date\b|\bwhat day is it\b|\btoday'?s date\b", text):
        return "clock_date"
    if re.search(r"\b(what('?s| is)|tell me) (the )?(current )?time\b|\bwhat time is it\b", text):
        return "clock_time"
    if is_remember_request(text):
        return "remember"
    return "web" if is_explicit_web_request(text) else "llm"
