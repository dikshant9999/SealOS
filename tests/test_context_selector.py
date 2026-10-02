from core.context_selector import select_context


def test_keeps_only_the_most_recent_messages():
    history = [{"role": "user", "content": str(index)} for index in range(10)]
    assert select_context(history, "hi") == history[-6:]
    assert select_context(history, "hi", max_messages=2) == history[-2:]


def test_empty_history():
    assert select_context([], "hi") == []
