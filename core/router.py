"""Route deterministic operations that must not be fabricated by an LLM."""

import re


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
    web_keywords = ["latest", "news", "today", "current", "recent", "recently", "this week", "this month", "who is", "what is happening", "what happened", "price of", "weather", "search for", "look up", "find online", "on the internet"]
    return "web" if any(keyword in text for keyword in web_keywords) else "llm"
