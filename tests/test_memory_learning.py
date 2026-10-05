"""Phase 4: contradictions (4.9), corrections (4.4) and the "to ask" list of noticed facts (4.8)."""

import pytest

import app
from core import brain as brain_module
from core.brain import Brain
from core.router import detect_intent
from memory.manager import add_suggestions, load_memory, load_suggestions, remember


def fact(key, value, category="personal"):
    return {"memories": [{"category": category, "key": key, "value": value}]}


def brain(extracted=None, answers=None, asked=None, **options):
    replies = list(answers or [])

    def confirm(tool, arguments):
        if asked is not None:
            asked.append(tool.describe(arguments))
        return replies.pop(0)

    seal = Brain(generator=lambda _: "Nice!", extractor=lambda _: extracted or {"memories": []},
                 confirm=None if answers is None else confirm, **options)
    seal.notice_in_background = False
    return seal


@pytest.mark.parametrize("message, intent", [
    ("actually my age is 18", "memory_correct"),
    ("No, my favourite game is football", "memory_correct"),
    ("change my city to Delhi", "memory_correct"),
    ("nahi, mera naam Kaiser hai", "memory_correct"),
    ("actually my age is 18?", "llm"),
    ("actually I think you're right", "llm"),
    ("what did you notice?", "memory_review"),
    ("review suggestions", "memory_review"),
    ("kya notice kiya", "memory_review"),
])
def test_routing(message, intent):
    assert detect_intent(message) == intent


# 4.9 contradictions

def test_a_clashing_fact_asks_before_replacing(isolated_sealos):
    remember("personal", "age", 17)
    asked = []
    reply = brain(fact("age", 18), [True], asked).chat("remember that my age is 18")
    assert asked == ["replace your age (17) with 18"]
    assert reply == "Updated your age: 18 (was 17)."
    assert load_memory() == {"personal": {"age": 18}}


def test_saying_no_keeps_the_old_fact(isolated_sealos):
    remember("personal", "age", 17)
    assert brain(fact("age", 18), [False]).chat("remember that my age is 18") == "Okay, I kept your age as 17."
    assert load_memory() == {"personal": {"age": 17}}


def test_favourites_can_keep_both_even_with_another_spelling(isolated_sealos):
    remember("preferences", "favorite_game", "gta 5")
    asked = []
    reply = brain(fact("favourite_game", "chess", "preferences"), [False], asked).chat("remember my favourite game is chess")
    assert asked == ["replace your favourite game (gta 5) with chess instead of keeping both"]
    assert reply == "Got it. I'll remember favourite game: chess."
    assert load_memory() == {"preferences": {"favorite_game": ["gta 5", "chess"]}}


def test_old_spellings_fold_into_one_memory(isolated_sealos):
    remember("preferences", "favorite_game", "gta 5")
    remember("preferences", "favourite_game", "chess")
    assert load_memory() == {"preferences": {"favorite_game": ["gta 5", "chess"]}}


def test_hobbies_just_grow(isolated_sealos):
    remember("preferences", "hobby", "chess")
    asked = []
    assert brain(fact("hobby", "guitar", "preferences"), [], asked).chat("remember I play guitar") == \
        "Got it. I'll remember hobby: guitar."
    assert asked == [] and load_memory()["preferences"]["hobby"] == ["chess", "guitar"]


def test_something_already_known(isolated_sealos):
    remember("personal", "name", "Kaiser")
    assert brain(fact("name", "kaiser"), []).chat("remember my name is Kaiser") == "I already knew your name is kaiser."


def test_without_a_way_to_ask_the_clash_waits_on_the_list(isolated_sealos):
    remember("personal", "age", 17)
    reply = brain(fact("age", 18)).chat("remember that my age is 18")
    assert reply == "You told me before that your age is 17. I'll ask you later whether 18 should replace it."
    assert load_memory() == {"personal": {"age": 17}}
    assert [(item["key"], item["value"]) for item in load_suggestions()] == [("age", 18)]


# 4.4 corrections

def test_a_correction_replaces_without_asking(isolated_sealos):
    remember("preferences", "favorite_game", "gta 5")
    asked = []
    reply = brain(fact("favorite_game", "football", "preferences"), [], asked).chat("actually my favourite game is football")
    assert asked == [] and reply == "Updated your favourite game: football (was gta 5)."
    assert load_memory() == {"preferences": {"favorite_game": ["football"]}}


def test_a_correction_of_something_new_just_saves_it(isolated_sealos):
    assert brain(fact("location", "Delhi")).chat("change my city to Delhi") == "Got it. I'll remember location: Delhi."


# 4.8 noticing and the "to ask" list

def test_ordinary_messages_about_the_user_are_noticed_not_saved(isolated_sealos):
    seal = brain(notice=True, suggester=lambda message: fact("exam_date", "12 October"))
    assert seal.chat("my exam is on 12 October, I'm nervous") == "Nice!"
    assert load_memory() == {}
    [item] = load_suggestions()
    assert (item["key"], item["value"], item["message"]) == ("exam_date", "12 October", "my exam is on 12 October, I'm nervous")


@pytest.mark.parametrize("message", ["what is the capital of France", "what's my exam date?", "tell me a joke"])
def test_questions_and_other_messages_are_not_noticed(isolated_sealos, message):
    seal = brain(notice=True, suggester=lambda message: pytest.fail("should not look for facts"))
    seal.chat(message)
    assert load_suggestions() == []


def test_noticing_can_be_turned_off(isolated_sealos):
    seal = brain(suggester=lambda message: pytest.fail("noticing is off"))
    seal.chat("my exam is on 12 October")


def test_noticing_failures_never_disturb_the_answer(isolated_sealos):
    def broken(_message):
        raise RuntimeError("model down")

    assert brain(notice=True, suggester=broken).chat("my exam is on 12 October") == "Nice!"


def test_known_and_repeated_facts_are_not_queued(isolated_sealos):
    remember("personal", "name", "Kaiser")
    add_suggestions(fact("exam_date", "12 October")["memories"])
    added = add_suggestions([{"category": "personal", "key": "name", "value": "kaiser"},
                             {"category": "facts", "key": "exam_date", "value": "12 october"}])
    assert added == [] and len(load_suggestions()) == 1


def test_review_saves_yes_and_deletes_no(isolated_sealos):
    remember("personal", "age", 17)
    add_suggestions(fact("exam_date", "12 October", "facts")["memories"], source_message="my exam is on 12 October")
    add_suggestions(fact("pet", "Bruno")["memories"])
    add_suggestions(fact("age", 18)["memories"])
    asked = []
    reply = brain(None, [True, False, True], asked).chat("what did you notice?")
    assert asked == ['remember that your exam date is 12 October (from when you said "my exam is on 12 October")',
                     "remember that your pet is Bruno", "replace your age (17) with 18"]
    assert reply == "Saved exam date: 12 October; age: 18. I deleted the 1 you said no to."
    assert load_memory() == {"personal": {"age": 18}, "facts": {"exam_date": "12 October"}}
    assert load_suggestions() == []


def test_review_with_nothing_noticed(isolated_sealos):
    assert brain(None, []).chat("what did you notice") == "I haven't noticed anything new to ask you about."


def test_seal_mentions_noticed_things_when_you_come_back(isolated_sealos, monkeypatch):
    add_suggestions(fact("pet", "Bruno")["memories"])
    clock = iter([0, 10, 10 + brain_module.RETURN_AFTER_SECONDS])
    monkeypatch.setattr(brain_module, "monotonic", lambda: next(clock))
    seal = brain()
    assert "I noticed" not in seal.chat("hello")
    assert "I noticed" not in seal.chat("hello again")
    assert seal.chat("I'm back").endswith(
        "I noticed 1 thing you might want me to remember. Say \"what did you notice\" to go through them.")


def test_app_mentions_noticed_things_at_start(isolated_sealos, monkeypatch, capsys):
    add_suggestions(fact("pet", "Bruno")["memories"])
    monkeypatch.setattr("builtins.input", lambda _prompt: "quit")
    app.main(brain_factory=lambda: brain(), health_check=lambda _s: type("H", (), {"ok": True})())
    assert "Seal: I noticed 1 thing you might want me to remember." in capsys.readouterr().out


def test_forget_everything_also_clears_the_list(isolated_sealos):
    remember("personal", "age", 17)
    add_suggestions(fact("pet", "Bruno")["memories"])
    brain(None, [True]).chat("forget everything")
    assert load_suggestions() == []


# "did you save it?" is answered from the files, never guessed by the model

@pytest.mark.parametrize("message", ["did you saved it?", "did you save that", "have you remembered it?", "kya save kiya"])
def test_saved_check_routing(message):
    assert detect_intent(message) == "memory_saved_check"


@pytest.mark.parametrize("message", ["did you save my file in the workspace", "did you remember to set the timer for pasta?"])
def test_longer_questions_are_not_saved_checks(message):
    assert detect_intent(message) != "memory_saved_check"


def test_noticed_but_not_saved_says_so(isolated_sealos):
    seal = brain(notice=True, suggester=lambda message: fact("exam_date", "12 October", "facts"))
    seal.chat("my exam is on 12 October")
    assert seal.chat("did you saved it?") == ('Not yet. I noted exam date: 12 October to ask you about. '
                                              'Say "what did you notice" and I\'ll save it if you say yes.')


def test_saved_after_remember(isolated_sealos):
    seal = brain(fact("age", 18), [])
    seal.chat("remember that my age is 18")
    assert seal.chat("did you save it?") == "Yes, I saved age: 18."


def test_nothing_saved(isolated_sealos):
    seal = brain()
    seal.chat("tell me a joke")
    assert seal.chat("did you save that?") == "No, I didn't save anything from that. Say \"remember that ...\" and I will."


def test_saved_check_mentions_noted_things_from_earlier(isolated_sealos):
    add_suggestions(fact("exam_date", "12 October", "facts")["memories"], source_message="my exam is on 12 October")
    seal = brain()
    seal.chat("tell me a joke")
    assert seal.chat("did you save it?").startswith("Nothing from your last message. I have noted exam date: 12 October, but")


def test_noted_things_reach_the_model_marked_as_not_saved(isolated_sealos):
    add_suggestions(fact("exam_date", "12 October", "facts")["memories"], source_message="my exam is on 12 October")
    prompts = []
    seal = Brain(generator=lambda prompt: prompts.append(prompt) or "Soon!", extractor=lambda _: {"memories": []})
    seal.chat("when is the exam i told you about")
    system = prompts[0][0]["content"]
    assert "noted but have NOT saved yet" in system and '"exam_date": "12 October"' in system


def test_asking_the_same_thing_again_hides_the_old_answer_and_asks_for_new_words(isolated_sealos):
    prompts = []
    seal = Brain(generator=lambda prompt: prompts.append(prompt) or f"Answer {len(prompts)}", extractor=lambda _: {"memories": []})
    seal.chat("yk i am your creator?")
    seal.chat("Yk I am your creator?")
    second = prompts[1]
    assert all("Answer 1" not in entry["content"] for entry in second)
    assert "sent this same message 2 times" in second[0]["content"]
    assert "same message" not in prompts[0][0]["content"]
