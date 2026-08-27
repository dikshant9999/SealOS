from ollama import chat

MODEL = "qwen3:1.7b"


def generate(messages):

    response = chat(
        model=MODEL,
        messages=messages
    )

    return response["message"]["content"]