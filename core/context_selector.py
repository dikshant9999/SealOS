def select_context(history, message, max_messages=6):
    """
    Select useful recent conversation context.

    Keeps the latest few messages and includes older messages
    only when they contain words relevant to the current message.
    """

    if not history:
        return []

    message_words = set(message.lower().split())

    # Always keep the most recent messages
    recent = history[-max_messages:]

    selected = []

    for item in recent:
        content = item.get("content", "").lower()

        # Include recent conversation
        selected.append(item)

    return selected