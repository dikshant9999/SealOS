"""The loop breaker: a model stuck repeating itself must be cut off, not streamed forever."""

import itertools
import logging

from llm import ollama_client
from llm.ollama_client import generate, generate_stream


class Endless:
    """A stream that never ends by itself; records whether the reader closed it."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.closed = False
        self.served = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise StopIteration
        self.served += 1
        return {"message": {"content": next(self.pieces)}}

    def close(self):
        self.closed = True


def install(monkeypatch, *, stream_obj=None, content="Fine.", chunks=None):
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            return stream_obj if stream_obj is not None else iter(chunks)
        return {"message": {"content": content}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    return calls


def looping_story():
    yield "Ek baar ki baat hai.\n"
    while True:
        yield "Mujhe puchha, 'Tumne kya khaya?'\n"


def test_endless_repeating_lines_stop_and_keep_one_copy(monkeypatch, caplog):
    stream = Endless(looping_story())
    install(monkeypatch, stream_obj=stream)
    with caplog.at_level(logging.WARNING):
        text = "".join(generate_stream([], model="qwen3:8b"))
    assert text.count("Tumne kya khaya") == 1
    assert text.startswith("Ek baar ki baat hai.")
    assert stream.closed and stream.served < 30
    assert "qwen3:8b" in caplog.text and "repeating" in caplog.text


def test_partial_duplicate_line_is_not_shown(monkeypatch):
    stream = Endless(itertools.cycle(["Wahi purani baat\n", "Wahi purani ", "baat\n"]))
    install(monkeypatch, stream_obj=stream)
    assert "".join(generate_stream([])) == "Wahi purani baat\n"


def test_short_repeated_line_is_untouched(monkeypatch):
    install(monkeypatch, chunks=[
        {"message": {"content": "Haha\nHaha\n"}},
        {"message": {"content": "Mazaa aaya na?"}, "done": True},
    ])
    assert "".join(generate_stream([])) == "Haha\nHaha\nMazaa aaya na?"


def test_no_newline_loop_stops(monkeypatch):
    stream = Endless(itertools.cycle(["tumne kya khaya? "]))
    install(monkeypatch, stream_obj=stream)
    text = "".join(generate_stream([]))
    assert text.count("tumne kya khaya?") == 1
    assert stream.closed and stream.served < 20


def test_non_streaming_result_is_trimmed(monkeypatch):
    install(monkeypatch, content="Shuru.\n" + "Wahi purani baat\n" * 20)
    assert generate([]) == "Shuru.\nWahi purani baat"


def test_num_predict_is_sent_for_both_thinking_modes(monkeypatch):
    calls = install(monkeypatch, chunks=[{"message": {"content": "Ok ji."}, "done": True}])
    list(generate_stream([], think=False))
    list(generate_stream([], think=True))
    generate([], think=False)
    assert [call["options"]["num_predict"] for call in calls] == [1024, 4096, 1024]
