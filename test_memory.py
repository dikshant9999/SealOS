from memory.manager import load_memory, save_extracted_memories


test_data = {
    "memories": [
        {
            "category": "preferences",
            "key": "hobby",
            "value": "chess"
        },
        {
            "category": "preferences",
            "key": "hobby",
            "value": "drawing"
        }
    ]
}


if __name__ == "__main__":
    save_extracted_memories(test_data)
    print(load_memory())
