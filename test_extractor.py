from core.memory_extractor import extract_memory

if __name__ == "__main__":
    tests = [
        "My name is Daksh", "I am 17 years old", "I love chess and drawing",
        "My favorite superhero is Iron Man", "I'm eating pizza right now", "What's the weather today?",
    ]
    for message in tests:
        print("\nUSER:", message)
        print("MEMORY:", extract_memory(message))
