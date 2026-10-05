"""Choose which recent conversation turns are sent to the model."""

# Long pasted messages would make every later prompt slow; keep recent context within a budget.
MAX_CONTEXT_CHARS = 6000


def select_context(history: list[dict], message: str, max_messages: int = 6, max_chars: int = MAX_CONTEXT_CHARS) -> list[dict]:
    """Return the most recent messages (at most ``max_messages`` and roughly ``max_chars`` characters).

    The newest exchange is always kept. ``message`` is accepted for future relevance-based selection.
    """
    if not history:
        return []
    # Only role and text go to the model; other fields (such as when a message was sent) stay in the saved history.
    selected = [{"role": item.get("role"), "content": item.get("content", "")} for item in history[-max_messages:]]
    while len(selected) > 2 and sum(len(item.get("content", "")) for item in selected) > max_chars:
        selected.pop(0)
    return selected
