"""Extract the facts a user explicitly asked SealOS to remember."""

import json

from llm.ollama_client import generate


SYSTEM_PROMPT = """You are the SealOS Memory Extractor. Return JSON only; never explain or use markdown.

Extract only durable information that can genuinely improve future conversations:
name, age, birthday, stable preferences, hobbies, profession, long-term projects,
skills, location, and important people/relationships. Do not guess or infer facts.
The user has explicitly asked SealOS to remember something; extract only what they asked.
Never save passwords, access tokens, card or bank account numbers, or government ID numbers.

Do NOT remember greetings, questions, casual chat, temporary activities, one-time
events, random statements, or information about the AI. "I am eating pizza" is not
a preference; "pizza is my favorite food" is. "I played chess yesterday" is not a
hobby; "I regularly play chess" is. Do not convert "I am doing X" into "I like X".
Only include one object per distinct fact; do not duplicate equivalent values.

The message may be in any language or a mix (for example Hinglish). Write keys in English snake_case,
and keep each value in the words and script the user used.

Return exactly:
{"memories": [{"category": "personal", "key": "name", "value": "Daksh"}]}
Allowed categories: personal, preferences, projects, people, facts.
Return {"memories": []} when nothing qualifies."""

_ALLOWED_CATEGORIES = {"personal", "preferences", "projects", "people", "facts"}


# Used on ordinary messages (the user did not ask to remember anything). Results only become suggestions
# that the user approves or rejects later, so this errs towards fewer, clearly lasting facts.
SUGGEST_PROMPT = SYSTEM_PROMPT.replace(
    "The user has explicitly asked SealOS to remember something; extract only what they asked.",
    "The user did NOT ask SealOS to remember anything. Extract only facts about the user that they stated plainly "
    "and that will clearly still matter in a month (for example their name, birthday, school, an exam date, family "
    "members, lasting likes). When in doubt, leave it out.",
)


def extract_memory(message: str, *, generator=generate) -> dict:
    """Return validated memories. Unusable model output means nothing to save; LLMError propagates."""
    return _validated(generator([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]))


def suggest_memories(message: str, *, generator=generate) -> dict:
    """Facts worth offering to remember from a message that did not ask for it. Same output shape as extract_memory."""
    return _validated(generator([
        {"role": "system", "content": SUGGEST_PROMPT},
        {"role": "user", "content": message},
    ]))


def _validated(text) -> dict:
    try:
        result = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"memories": []}

    memories = result.get("memories") if isinstance(result, dict) else None
    if not isinstance(memories, list):
        return {"memories": []}

    validated, seen = [], set()
    for item in memories:
        if not isinstance(item, dict):
            continue
        category, key, value = item.get("category"), item.get("key"), item.get("value")
        if not (category in _ALLOWED_CATEGORIES and isinstance(key, str) and key.strip() and isinstance(value, (str, int, float))):
            continue
        identity = (category, key.strip().lower(), str(value).strip().lower())
        if identity not in seen:
            validated.append({"category": category, "key": key.strip(), "value": value})
            seen.add(identity)
    return {"memories": validated}
