"""Phase 4: list (4.1), explain (4.2) and forget (4.3) saved memories, without the model."""

import pytest

import app
from core.brain import Brain
from core.router import detect_intent
from memory.manager import load_memory, load_memory_provenance, profile_paths, remember


def brain(answers=(), asked=None):
    replies = list(answers)

    def confirm(tool, arguments):
        if asked is not None:
            asked.append(tool.describe(arguments))
        return replies.pop(0)

    def no_model(_messages):
        raise AssertionError("memory commands must not use the model")

    return Brain(generator=no_model, extractor=lambda _: {"memories": []}, confirm=confirm)


@pytest.fixture
def saved(isolated_sealos):
    remember("personal", "name", "Kaiser", source_message="remember that my name is Kaiser", saved_at="2026-10-03T10:00:00+00:00")
    remember("preferences", "favorite_game", "chess", source_message="remember my favourite game is chess")
    remember("preferences", "favorite_game", "football", source_message="remember I also love football")
    remember("people", "sister_name", "Riya", source_message="yaad rakhna meri behen ka naam Riya hai")


@pytest.mark.parametrize("message, intent", [
    ("what do you remember about me?", "memory_list"),
    ("What do you know about me", "memory_list"),
    ("show my memories", "memory_list"),
    ("tumhe mere baare mein kya yaad hai", "memory_list"),
    ("मेरे बारे में क्या याद है", "memory_list"),
    ("how do you know my sister's name?", "memory_explain"),
    ("how do you know that", "memory_explain"),
    ("tumhe kaise pata", "memory_explain"),
    ("forget my favourite game", "memory_forget"),
    ("please forget that", "memory_forget"),
    ("delete chess from your memory", "memory_forget"),
    ("meri behen ka naam bhool jao", "memory_forget"),
    ("forget everything", "memory_forget_all"),
    ("sab kuch bhool jao", "memory_forget_all"),
    ("remember that my favourite game is chess", "remember"),
    ("do you remember my birthday", "llm"),
    ("how do you know so much", "llm"),
])
def test_memory_requests_are_routed(message, intent):
    assert detect_intent(message) == intent


def test_list_shows_everything(saved):
    reply = brain().chat("what do you remember about me")
    assert "- name: Kaiser" in reply and "- favourite game: chess, football" in reply and "- sister name: Riya" in reply
    assert "That's 3 things." in reply


def test_list_when_empty(isolated_sealos):
    assert brain().chat("what do you remember about me").startswith("I don't have anything saved about you yet.")


def test_explain_says_when_and_from_what(saved):
    reply = brain().chat("how do you know my name?")
    assert reply == 'I saved your name (Kaiser) on 3 October 2026 because you said: "remember that my name is Kaiser".'


def test_explain_one_of_several_values(saved):
    reply = brain().chat("how do you know I like football?")
    assert "favourite game (football)" in reply and "remember I also love football" in reply and "chess" not in reply


def test_explain_something_not_saved_is_honest(saved):
    assert brain().chat("how do you know my birthday?").startswith("I don't have that saved in my memory.")


def test_explain_that_refers_to_the_last_answer(saved):
    seal = brain()
    seal.chat("forget my birthday")  # nothing saved: no question asked, nothing deleted
    history = [{"role": "user", "content": "who is riya"}, {"role": "assistant", "content": "Riya is your sister."}]
    seal.history_loader = lambda: list(history)
    assert "sister name (Riya)" in seal.chat("how do you know that?")


def test_forget_asks_and_deletes(saved):
    asked = []
    reply = brain([True], asked).chat("forget my sister's name")
    assert asked == ["forget your sister name (Riya)"]
    assert reply == "Done. I've forgotten your sister name (Riya)."
    assert "people" not in load_memory() and "people" not in load_memory_provenance()


def test_forget_one_value_keeps_the_others(saved):
    brain([True]).chat("forget chess")
    assert load_memory()["preferences"]["favorite_game"] == ["football"]
    assert [record["value"] for record in load_memory_provenance()["preferences"]["favorite_game"]] == ["football"]


def test_saying_no_keeps_the_memory(saved):
    assert brain([False]).chat("forget my name") == "Okay, I'll keep it."
    assert load_memory()["personal"]["name"] == "Kaiser"


def test_nothing_is_forgotten_without_a_way_to_ask(saved):
    seal = Brain(generator=lambda _: "x", extractor=lambda _: {"memories": []})
    assert seal.chat("forget my name") == "I need to ask you before forgetting anything, so I kept it."
    assert load_memory()["personal"]["name"] == "Kaiser"


def test_forget_unknown_thing(saved):
    asked = []
    assert brain([], asked).chat("forget my car").startswith("I don't have anything saved about that.")
    assert asked == []


def test_forget_everything_also_removes_safety_copies(saved):
    _, memory_path = profile_paths()
    recovery = memory_path.parent / "recovery"
    recovery.mkdir(exist_ok=True)
    (recovery / "memory.json.partial-20261001T000000Z").write_text("{}", encoding="utf-8")
    (recovery / "history.json.corrupt-20261001T000000Z").write_text("[]", encoding="utf-8")
    asked = []
    reply = brain([True], asked).chat("forget everything")
    assert asked == ["forget everything it remembers about you (3 things)"]
    assert reply == "Done. I've forgotten all 3 things I remembered about you."
    assert load_memory() == {}
    assert [path.name for path in recovery.iterdir()] == ["history.json.corrupt-20261001T000000Z"]


def test_terminal_question_wording(saved, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: print(prompt, end="") or "haan")
    app.print_reply(Brain(generator=lambda _: "x", extractor=lambda _: {"memories": []}, confirm=app.ask_permission),
                    "forget my favourite game")
    out = capsys.readouterr().out
    assert "(Seal wants to forget your favourite game (chess, football). Allow? y/n)" in out
    assert "I've forgotten your favourite game (chess, football)." in out


def test_trailing_line_breaks_are_not_printed(isolated_sealos, capsys):
    class Streaming:
        def respond(self, message, on_text, on_status):
            for piece in ("Hello", " there.\n", "\n\n"):
                on_text(piece)
            from core.brain import ChatResult
            return ChatResult("Hello there.", streamed=True, tool_labels=("files",))

    app.print_reply(Streaming(), "hi")
    assert capsys.readouterr().out == "\nSeal: Hello there.\n\n(Used: files.)\n"
