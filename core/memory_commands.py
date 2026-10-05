"""Answer "what do you remember about me", "how do you know that" and "forget ..." from saved memory, without the model."""

import re
from datetime import datetime
from typing import Any

from core.phrases import say, things

MemoryEntry = tuple[str, str, Any]

_SPELLINGS = {"favourite": "favorite", "colour": "color", "favourites": "favorite", "fav": "favorite"}
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text: str) -> set[str]:
    words = set()
    for word in _WORD.findall(text.lower().replace("'s", "")):
        word = _SPELLINGS.get(word, word)
        words.add(word)
        if len(word) > 3 and word.endswith("s"):
            words.add(word[:-1])
    return words


def display_key(key: str) -> str:
    return key.replace("_", " ").replace("favorite", "favourite")


def _values(value: Any) -> list:
    return value if isinstance(value, list) else [value]


def show_value(value: Any) -> str:
    return ", ".join(map(str, _values(value)))


def all_entries(memory: dict) -> list[MemoryEntry]:
    return [(category, key, value) for category, values in memory.items() if isinstance(values, dict)
            for key, value in values.items()]


def find_memories(memory: dict, text: str) -> list[MemoryEntry]:
    """Memories the text refers to, by their name ("my favourite game") or a saved value ("chess").

    A match on one value of a several-value memory returns just that value.
    """
    words, lowered, found = _words(text), text.lower(), []
    named_keys = [_words(key.replace("_", " ")) for _category, key, _value in all_entries(memory)]
    named_keys = [key_words for key_words in named_keys if key_words and key_words <= words]
    for category, key, value in all_entries(memory):
        key_words = _words(key.replace("_", " "))
        # "my sister's name" names sister_name, not name as well: only the most specific names count.
        named = key_words in named_keys and not any(key_words < other for other in named_keys)
        matched_values = [item for item in _values(value)
                          if len(str(item)) >= 3 and re.search(rf"(?<!\w){re.escape(str(item).lower())}(?!\w)", lowered)]
        if matched_values and not named and isinstance(value, list) and len(value) > 1:
            found.extend((category, key, item) for item in matched_values)
        elif named or matched_values:
            found.append((category, key, None if named else value))
    return found


def list_reply(memory: dict, style: str | None = None) -> str:
    entries = all_entries(memory)
    if not entries:
        return say("list_empty", style)
    lines = [f"- {display_key(key)}: {show_value(value)}" for _category, key, value in entries]
    return (say("list_header", style) + "\n" + "\n".join(lines) + "\n\n"
            + say("list_footer", style, count=len(entries), things=things(len(entries))))


def _when(saved_at: str | None) -> str | None:
    try:
        moment = datetime.fromisoformat(saved_at).astimezone()
    except (TypeError, ValueError):
        return None
    return f"{moment.day} {moment.strftime('%B %Y')}"


def explain_reply(memory: dict, provenance: dict, matches: list[MemoryEntry], style: str | None = None) -> str:
    if not matches:
        return say("explain_not_saved", style)
    parts = []
    for category, key, value in matches:
        shown = show_value(memory[category][key] if value is None else value)
        records = [record for record in provenance.get(category, {}).get(key, [])
                   if value is None or record.get("value") in (None, value)] or [{"source": "unknown"}]
        record = records[-1]
        if record.get("source") == "unknown":
            parts.append(say("explain_unknown", style, name=display_key(key), value=shown))
            continue
        when = _when(record.get("saved_at"))
        when = say("explain_when", style, date=when) if when else ""
        if record.get("message"):
            parts.append(say("explain_said", style, name=display_key(key), value=shown, when=when, message=record["message"]))
        else:
            parts.append(say("explain_asked", style, name=display_key(key), value=shown, when=when))
    return "\n".join(parts)


def describe_items(memory: dict, matches: list[MemoryEntry], style: str | None = None) -> str:
    """'your favourite game (chess) and your age (17)', in the reply style."""
    items = [say("forget_item", style, name=display_key(key), value=show_value(memory[category][key] if value is None else value))
             for category, key, value in matches]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + say("and", style) + items[-1]


def forget_description(memory: dict, matches: list[MemoryEntry]) -> str:
    """Words for the yes/no question, e.g. 'forget your favourite game (chess)'."""
    return "forget " + describe_items(memory, matches)
