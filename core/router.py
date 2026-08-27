import re


def detect_intent(message: str):

    message = message.lower().strip()

    # Exit
    if message in ["exit", "quit"]:
        return "exit"

    # Calculator
    if re.fullmatch(r"[0-9.\+\-\*\/\(\)\%\s]+", message):
        return "calculator"

    # Web search
    web_keywords = [
        "latest",
        "news",
        "today",
        "current",
        "recent",
        "recently",
        "this week",
        "this month",
        "who is",
        "what is happening",
        "what happened",
        "price of",
        "weather",
        "search for",
        "look up",
        "find online",
        "on the internet"
    ]

    if any(keyword in message for keyword in web_keywords):
        return "web"

    # Default
    return "llm"