import json
from pathlib import Path

# Project root (SealOS/)
BASE_DIR = Path(__file__).resolve().parent.parent

HISTORY_PATH = BASE_DIR / "data" / "users" / "daksh" / "history.json"

MEMORY_PATH = BASE_DIR / "data" / "users" / "daksh" / "memory.json"


def load_history():
    if not HISTORY_PATH.exists():
        return []


    with open(HISTORY_PATH, "r", encoding="utf-8") as file:
        try:
            return json.load(file)
        except json.JSONDecodeError:
            return []


def save_history(history):
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)

def load_memory():
    if not MEMORY_PATH.exists():
        return {}

    with open(MEMORY_PATH, "r", encoding="utf-8") as file:
        try:
            return json.load(file)
        except json.JSONDecodeError:
            return {}

def save_memory(memory):
    with open(MEMORY_PATH, "w", encoding="utf-8") as file:
        json.dump(memory, file, indent=4, ensure_ascii=False)

def remember(category, key, value):
    memory = load_memory()

    if category not in memory:
        memory[category] = {}

    # These keys can contain multiple values
    multi_value_keys = {
        "hobby",
        "favorite_game",
        "favorite_food",
        "favorite_movie",
        "favorite_anime",
        "interest",
        "skill"
    }

    if key in multi_value_keys:

        if key not in memory[category]:
            memory[category][key] = [value]

        else:
            existing = memory[category][key]

            # Convert old single value into a list
            if not isinstance(existing, list):
                existing = [existing]

            # Don't store duplicates
            if value not in existing:
                existing.append(value)

            memory[category][key] = existing

    else:
        # Normal memories are single values
        memory[category][key] = value

    save_memory(memory)

def save_extracted_memories(extracted):
    memories = extracted.get("memories", [])

    for memory in memories:
        category = memory.get("category")
        key = memory.get("key")
        value = memory.get("value")

        if not category or not key or value is None:
            continue

        remember(category, key, value)

def recall(category, key):
    memory = load_memory()

    if category not in memory:
        return None

    return memory[category].get(key)