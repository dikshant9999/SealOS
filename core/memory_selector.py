def select_memory(memory: dict, message: str) -> dict:
    """
    Select long-term memories that are relevant to the current message.
    """

    if not memory:
        return {}

    message_lower = message.lower().strip()

    selected = {}

    # ---------------------------------------------------------
    # Personal information
    # ---------------------------------------------------------

    personal = memory.get("personal", {})

    for key, value in personal.items():

        key_words = key.replace("_", " ").lower()

        # Direct key match
        if key_words in message_lower:
            selected.setdefault("personal", {})[key] = value
            continue

        # Direct value match
        if str(value).lower() in message_lower:
            selected.setdefault("personal", {})[key] = value
            continue

        # Common ways users ask about personal information
        if key == "name":
            name_triggers = [
                "who am i",
                "what is my name",
                "whats my name",
                "what's my name",
                "do you know my name",
                "do you remember my name",
                "remember my name",
                "remember i am",
                "remember i'm",
                "am i daksh"
            ]

            if any(trigger in message_lower for trigger in name_triggers):
                selected.setdefault("personal", {})[key] = value

        elif key == "age":
            age_triggers = [
                "how old am i",
                "what is my age",
                "whats my age",
                "what's my age",
                "do you know my age",
                "how old i am",
                "my age"
            ]

            if any(trigger in message_lower for trigger in age_triggers):
                selected.setdefault("personal", {})[key] = value

    # ---------------------------------------------------------
    # Preferences
    # ---------------------------------------------------------

    preferences = memory.get("preferences", {})

    for key, value in preferences.items():

        key_words = key.replace("_", " ").lower()

        # Direct key match
        if key_words in message_lower:
            selected.setdefault("preferences", {})[key] = value
            continue

        # Check stored values
        values = value if isinstance(value, list) else [value]

        for item in values:
            if str(item).lower() in message_lower:
                selected.setdefault("preferences", {})[key] = value
                break

        # Common preference questions
        if key == "favorite_game":
            triggers = [
                "favorite game",
                "favourite game",
                "what game do i like",
                "what games do i like",
                "what game do i enjoy"
            ]

            if any(trigger in message_lower for trigger in triggers):
                selected.setdefault("preferences", {})[key] = value

        elif key == "hobby":
            triggers = [
                "my hobby",
                "my hobbies",
                "what are my hobbies",
                "what do i like doing",
                "what do i enjoy doing",
                "what are my interests"
            ]

            if any(trigger in message_lower for trigger in triggers):
                selected.setdefault("preferences", {})[key] = value

        elif key == "favorite_food":
            triggers = [
                "favorite food",
                "favourite food",
                "what food do i like",
                "what do i like to eat"
            ]

            if any(trigger in message_lower for trigger in triggers):
                selected.setdefault("preferences", {})[key] = value

    # ---------------------------------------------------------
    # Projects
    # ---------------------------------------------------------

    projects = memory.get("projects", {})

    for key, value in projects.items():

        key_words = key.replace("_", " ").lower()

        if key_words in message_lower:
            selected.setdefault("projects", {})[key] = value

    # ---------------------------------------------------------
    # People
    # ---------------------------------------------------------

    people = memory.get("people", {})

    for key, value in people.items():

        key_words = key.replace("_", " ").lower()

        if key_words in message_lower:
            selected.setdefault("people", {})[key] = value

    # ---------------------------------------------------------
    # Facts
    # ---------------------------------------------------------

    facts = memory.get("facts", {})

    for key, value in facts.items():

        key_words = key.replace("_", " ").lower()

        if key_words in message_lower:
            selected.setdefault("facts", {})[key] = value

    return selected