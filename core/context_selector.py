"""Choose which recent conversation turns are sent to the model."""


def select_context(history: list[dict], message: str, max_messages: int = 6) -> list[dict]:
    """Return the most recent messages (at most ``max_messages``).

    ``message`` is accepted for future relevance-based selection; it is not used yet.
    """
    if not history:
        return []
    return list(history[-max_messages:])
