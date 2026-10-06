"""Phase 4: lessons from corrections (4.10), memory on the tool registry (4.5), searching old chats (4.6)
and Hindi / Hinglish for the memory commands (4.7)."""

import json
import logging
from datetime import datetime, timedelta, timezone

import pytest

import app
from commands.time_tools import SystemClock
from core.brain import Brain
from core.chat_search import parse_request, period_range
from core.lessons import extract_lesson, is_answer_correction, select_lessons
from core.router import detect_intent
from memory import manager
from memory.manager import add_lesson, add_suggestions, load_lessons, load_suggestions, remember

NOW = datetime(2026, 10, 5, 18, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
CLOCK = SystemClock("Asia/Kolkata", lambda: NOW)


def seal(replies=None, answers=None, asked=None, *, lesson=None, prompts=None, **options):
    """A Brain with a scripted model. ``answers`` are the user's yes/no answers (None: no way to ask)."""
    replies = iter(replies or ["Okay!"] * 10)
    yes_no = list(answers or [])

    def generator(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return next(replies)

    def confirm(tool, arguments):
        if asked is not None:
            asked.append(arguments.get("question") or tool.describe(arguments))
        return yes_no.pop(0)

    options.setdefault("clock", CLOCK)
    return Brain(generator=generator, extractor=lambda _: {"memories": []}, lesson_extractor=lambda *_: lesson,
                 confirm=None if answers is None else confirm, **options)


# 4.10 lessons from corrections

@pytest.mark.parametrize("message, correction", [
    ("no, it was played at Lord's", True),
    ("that's wrong, the capital is Canberra", True),
    ("galat hai, final Lord's mein hua tha", True),
    ("no thanks", False),
    ("nope", False),
    ("no need, I'm fine", False),
    ("what is the capital of Australia", False),
])
def test_answer_corrections_are_recognised(message, correction):
    assert is_answer_correction(message) is correction
    assert detect_intent(message) == "llm"


def test_a_correction_offers_a_lesson_and_yes_keeps_it(isolated_sealos):
    asked = []
    brain = seal(["The final was at The Oval.", "You're right, it was Lord's."], [True], asked,
                 lesson="The 2019 Cricket World Cup final was played at Lord's, London.")
    brain.chat("where was the 2019 world cup final played")
    reply = brain.chat("no, it was played at Lord's")
    assert asked == ['keep this lesson for next time: "The 2019 Cricket World Cup final was played at Lord\'s, London."']
    assert reply == "You're right, it was Lord's.\n\nThanks for correcting me. I'll remember that next time."
    [saved] = load_lessons()
    assert saved["lesson"] == "The 2019 Cricket World Cup final was played at Lord's, London."
    assert saved["question"] == "where was the 2019 world cup final played" and saved["correction"] == "no, it was played at Lord's"


def test_saying_no_keeps_no_lesson(isolated_sealos):
    brain = seal(["The Oval.", "Ah, Lord's."], [False], lesson="The 2019 final was at Lord's.")
    brain.chat("where was the 2019 final")
    assert brain.chat("no, it was at Lord's").endswith("Okay, I won't keep that as a lesson.")
    assert load_lessons() == []


def test_nothing_lasting_to_learn_asks_nothing(isolated_sealos):
    asked = []
    brain = seal(["Want a joke?", "Okay."], [], asked, lesson=None)
    brain.chat("hi")
    assert brain.chat("no, I want a recipe instead") == "Okay."
    assert asked == [] and load_lessons() == []


def test_without_a_way_to_ask_the_lesson_waits_on_the_list_and_review_saves_it(isolated_sealos):
    brain = seal(["The Oval.", "Lord's, right."], lesson="The 2019 final was at Lord's.")
    brain.chat("where was the 2019 final")
    assert brain.chat("no, it was at Lord's").endswith("I'll ask you later whether to keep that as a lesson.")
    [queued] = load_suggestions()
    assert (queued["category"], queued["value"], queued["question"]) == ("lesson", "The 2019 final was at Lord's.",
                                                                         "where was the 2019 final")
    asked = []
    assert seal(answers=[True], asked=asked).chat("what did you notice") == "Saved lesson: The 2019 final was at Lord's."
    assert asked == ['keep this lesson for next time: "The 2019 final was at Lord\'s."']
    assert [item["lesson"] for item in load_lessons()] == ["The 2019 final was at Lord's."]


def test_lessons_reach_the_model_only_for_related_questions(isolated_sealos):
    add_lesson("The 2019 Cricket World Cup final was played at Lord's, London.")
    add_lesson("Seal's creator is called Dikshant.")
    prompts = []
    brain = seal(prompts=prompts)
    brain.chat("where was the 2019 cricket final")
    brain.chat("tell me a joke")
    assert "Lord's, London" in prompts[0][0]["content"] and "Lessons from the user's earlier corrections" in prompts[0][0]["content"]
    assert "Dikshant" not in prompts[0][0]["content"]
    assert "Lessons from" not in prompts[1][0]["content"]


def test_select_lessons_prefers_the_best_match():
    lessons = [{"lesson": "Pizza margherita has basil."}, {"lesson": "The 2019 cricket final was at Lord's."},
               {"lesson": "The 2019 cricket world cup was won by England."}]
    assert select_lessons(lessons, "who won the 2019 cricket world cup")[0] == "The 2019 cricket world cup was won by England."
    assert select_lessons(lessons, "hello") == []


def test_extract_lesson_reads_the_model_json():
    assert extract_lesson("q", "a", "no, b", generator=lambda _: '{"lesson": "  B is right.  "}') == "B is right."
    assert extract_lesson("q", "a", "no thanks", generator=lambda _: '{"lesson": null}') is None
    assert extract_lesson("q", "a", "c", generator=lambda _: "not json") is None


def test_listing_and_forgetting_lessons(isolated_sealos):
    add_lesson("The 2019 Cricket World Cup final was played at Lord's, London.")
    add_lesson("Margherita pizza has tomato, mozzarella and basil.")
    listing = seal().chat("what have you learned")
    assert listing.startswith("Here's what I've learned from your corrections:\n- The 2019") and "That's 2 lessons." in listing
    asked = []
    assert seal(answers=[True], asked=asked).chat("forget the lesson about pizza") == "Done. I've forgotten 1 lesson."
    assert asked == ['forget this lesson: "Margherita pizza has tomato, mozzarella and basil."']
    assert [item["lesson"] for item in load_lessons()] == ["The 2019 Cricket World Cup final was played at Lord's, London."]
    assert seal(answers=[True]).chat("forget all lessons") == "Done. I've forgotten 1 lesson."
    assert seal().chat("what have you learned").startswith("I haven't learned any lessons yet.")


def test_forget_everything_also_forgets_lessons(isolated_sealos):
    remember("personal", "age", 17)
    add_lesson("The 2019 final was at Lord's.")
    seal(answers=[True]).chat("forget everything")
    assert load_lessons() == []


# 4.5 memory on the tool registry

MEMORY_TOOL_NAMES = {"remember", "correct_memory", "list_memories", "explain_memory", "forget_memory", "forget_all_memories",
                     "review_noticed", "check_saved", "list_lessons", "forget_lesson", "save_lesson", "notice_memories", "search_chats"}


def test_memory_tools_are_on_the_registry_but_never_offered_to_the_model(isolated_sealos):
    toolbox = seal().toolbox
    assert MEMORY_TOOL_NAMES <= toolbox.names()
    assert not MEMORY_TOOL_NAMES & toolbox.names(model_only=True)
    assert not MEMORY_TOOL_NAMES & {spec["function"]["name"] for spec in toolbox.model_specs()}


def test_a_memory_tool_can_be_turned_off_in_the_settings(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "remember=block, save_lesson=block")
    brain = seal(["The Oval.", "Lord's."], [], lesson="The final was at Lord's.")
    assert brain.chat("remember that my age is 17") == \
        "The remember tool is turned off in your settings, so I can't save things to my memory."
    brain.chat("where was the final")
    assert brain.chat("no, it was at Lord's") == "Lord's."
    assert load_lessons() == [] and manager.load_memory() == {}


def test_memory_commands_are_in_the_audit_log(isolated_sealos, caplog):
    with caplog.at_level(logging.INFO, logger="core.tool_registry"):
        seal().chat("what do you remember about me")
    assert "tool_audit tool=list_memories caller=user outcome=ok" in caplog.text
    assert "what do you remember" not in caplog.text  # only argument names are logged


def test_noticing_runs_through_the_registry_and_obeys_its_setting(isolated_sealos, monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "notice_memories=ask")
    brain = seal(notice=True, suggester=lambda _message: pytest.fail("noticing is not allowed without asking"))
    brain.notice_in_background = False
    brain.chat("my exam is on 12 October")


# 4.6 searching old chats

def dated(role, content, days_ago, hour=12):
    moment = (NOW - timedelta(days=days_ago)).replace(hour=hour)
    return {"role": role, "content": content, "at": moment.astimezone(timezone.utc).isoformat()}


def save_old_chats(entries, archived=()):
    if archived:
        folder = manager.history_archive_dir()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "2026-09.json").write_text(json.dumps({"schema_version": 1, "entries": list(archived)}), encoding="utf-8")
    manager.save_history(entries)


@pytest.mark.parametrize("message, topic, period", [
    ("what did I say about pizza last week?", "pizza", "last_week"),
    ("did I ever tell you about my exam", "exam", None),
    ("when did we talk about chess", "chess", None),
    ("search our chats for Josh Brolin", "josh brolin", None),
    ("maine pichle hafte pizza ke baare mein kya kaha tha", "pizza", "last_week"),
    ("humne chess ke baare mein kab baat ki", "chess", None),
    ("what did i say about my sister in the last 3 days", "sister", "days:3"),
])
def test_search_requests_are_recognised(message, topic, period):
    assert detect_intent(message) == "chat_search"
    assert parse_request(message) == (topic, period)


def test_periods_cover_whole_days_in_local_time():
    start, end = period_range("yesterday", NOW)
    assert (start.day, start.hour, end.day, end.hour) == (4, 0, 5, 0)
    start, _end = period_range("last_week", NOW)  # 5 October 2026 is a Monday
    assert (start.month, start.day) == (9, 28)
    assert period_range(None, NOW) == (None, None)


def test_search_finds_what_was_said_and_gives_it_to_the_model_with_dates(isolated_sealos):
    save_old_chats([dated("user", "I want a margherita pizza from Dominos on Friday", 3), dated("assistant", "Sounds tasty!", 3),
                    dated("user", "tell me a joke", 2), dated("assistant", "Why did the chicken...", 2)],
                   archived=[dated("user", "pizza is overrated", 40), dated("assistant", "Fair enough.", 40)])
    prompts = []
    reply = seal(["You said you wanted a margherita pizza from Dominos on Friday."], prompts=prompts).chat(
        "what did I say about pizza last week?")
    assert reply == "You said you wanted a margherita pizza from Dominos on Friday."
    excerpts = prompts[0][-2]["content"]
    assert excerpts.startswith("EXCERPTS FROM OUR PAST CONVERSATIONS")
    assert "[Friday 2 October 2026 at 12:00] The user said: I want a margherita pizza from Dominos on Friday" in excerpts
    assert "You (Seal) replied: Sounds tasty!" in excerpts
    assert "overrated" not in excerpts and "joke" not in excerpts  # outside last week / not about pizza
    assert "Searching past conversations" in prompts[0][0]["content"]


def test_without_a_period_older_and_archived_chats_count(isolated_sealos):
    save_old_chats([dated("user", "tell me a joke", 2)], archived=[dated("user", "pizza is overrated", 40)])
    prompts = []
    seal(prompts=prompts).chat("did I ever talk about pizza")
    assert "pizza is overrated" in prompts[0][-2]["content"]


def test_old_messages_without_a_date_are_used_only_when_nothing_dated_matches(isolated_sealos):
    save_old_chats([{"role": "user", "content": "my exam is on 12 October"}, {"role": "assistant", "content": "Good luck!"}])
    prompts = []
    seal(prompts=prompts).chat("what did i say about my exam last week")
    assert "[date not recorded] The user said: my exam is on 12 October" in prompts[0][-2]["content"]


def test_nothing_found_is_said_plainly_without_the_model(isolated_sealos):
    save_old_chats([dated("user", "pizza tonight?", 20)])
    brain = seal(["should not be used"])
    assert brain.chat("what did I say about pizza yesterday") == "I couldn't find anything about pizza in our past chats from yesterday."
    assert brain.chat("what did I say about") == "What should I look for? For example: what did I say about pizza last week?"


def test_earlier_searches_are_not_search_results(isolated_sealos):
    save_old_chats([dated("user", "what did I say about pizza", 1), dated("assistant", "You said pizza is great.", 1)])
    assert seal().chat("what did I say about pizza") == "I couldn't find anything about pizza in our past chats."


def test_new_messages_are_saved_with_the_time_they_were_sent(isolated_sealos):
    seal(["Hi!"]).chat("hello")
    first, second = manager.load_history()
    assert first["at"] == second["at"] == "2026-10-05T12:30:00+00:00"


def test_the_model_never_sees_message_times(isolated_sealos):
    prompts = []
    brain = seal(["Hi!", "Hello again!"], prompts=prompts)
    brain.chat("hello")
    brain.chat("how are you")
    assert all(set(entry) == {"role", "content"} for entry in prompts[1])


# 4.7 Hindi and Hinglish

def test_hinglish_memory_commands_get_hinglish_replies(isolated_sealos):
    remember("personal", "age", 17)
    listing = seal().chat("tumhe kya yaad hai")
    assert listing.startswith("Mujhe aapke baare mein ye yaad hai:\n- age: 17") and "Kul 1 cheezein" in listing
    asked = []
    assert seal(answers=[True], asked=asked).chat("meri age bhool jao") == "Ho gaya. Maine aapka age (17) bhula diya."
    assert asked == ["aapka age (17) bhool jaun?"]


def test_devanagari_memory_commands_get_hindi_replies(isolated_sealos):
    assert seal().chat("तुम्हें क्या याद है") == ("अभी आपके बारे में कुछ सेव नहीं है। कुछ सेव करना हो तो बोलिए "
                                               "\"याद रखना कि ...\"।")
    assert detect_intent("क्या नोटिस किया") == "memory_review"
    assert detect_intent("क्या सेव किया?") == "memory_saved_check"
    assert detect_intent("क्या सीखा") == "lessons_list"
    assert detect_intent("नहीं, मेरा नाम कैसर है") == "memory_correct"


def test_hinglish_clash_question_and_reply(isolated_sealos):
    remember("personal", "age", 17)
    asked = []
    brain = seal(answers=[False], asked=asked)
    brain.extractor = lambda _: {"memories": [{"category": "personal", "key": "age", "value": 18}]}
    assert brain.chat("yaad rakhna ki meri age 18 hai") == "Theek hai, aapka age 17 hi rakha hai."
    assert asked == ["Aapka age (17) badal kar 18 kar doon?"]


def test_hinglish_search_reply(isolated_sealos):
    assert seal().chat("maine pichle hafte pizza ke baare mein kya kaha tha") == \
        "Hamari purani baaton mein pizza ke baare mein kuch nahi mila (last week)."


def test_the_terminal_shows_questions_in_the_users_language(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: print(prompt, end="") or "हाँ")
    assert app.ask_permission(seal().toolbox._tools["remember"], {"what": "x", "question": "यह सबक रखूँ?"}) is True
    assert "(यह सबक रखूँ? y/n)" in capsys.readouterr().out


@pytest.mark.parametrize("typed", ["y", "haan", "ji", "हाँ", "theek hai", "okay"])
def test_yes_in_any_language(monkeypatch, typed):
    monkeypatch.setattr("builtins.input", lambda _prompt: typed)
    assert app.ask_permission(seal().toolbox._tools["remember"], {"what": "x"}) is True


# Fixes after the first real run: dates in search answers, "when did I ask", honest learning, "aap" and one gender

@pytest.mark.parametrize("message", [
    "so when did i asked about the pizza?",
    "when did I ask you about pizza",
    "what did I ask you about pizza?",
    "maine pizza ke baare mein kab pucha tha",
])
def test_asking_when_something_was_asked_searches_old_chats(message):
    assert detect_intent(message) == "chat_search"
    assert parse_request(message)[0] == "pizza"


@pytest.mark.parametrize("message, intent", [
    ("tumhe kya yaad hain?", "memory_list"),
    ("aapko kya yaad hai", "memory_list"),
    ("did you learned something from your mistake?", "lessons_list"),
    ("did you learn anything?", "lessons_list"),
])
def test_more_ways_to_ask_what_seal_remembers_or_learned(message, intent):
    assert detect_intent(message) == intent


def test_did_you_learn_answers_from_the_saved_lessons_not_the_model(isolated_sealos):
    reply = seal(["Yes, I learned to be careful!"]).chat("did you learn something from your mistake?")
    assert reply.startswith("I haven't learned any lessons yet.")


def test_a_search_answer_without_a_date_gets_the_date_added(isolated_sealos):
    save_old_chats([dated("user", "why is pizza so cheesy?", 0, hour=14), dated("assistant", "Cheese makes it pizza.", 0, hour=14)])
    reply = seal(["You asked why pizza is so cheesy."]).chat("what did I say about pizza?")
    assert reply == "You asked why pizza is so cheesy.\n\n(That was today at 14:00.)"


def test_a_search_answer_that_says_when_gets_no_extra_note(isolated_sealos):
    save_old_chats([dated("user", "why is pizza so cheesy?", 1, hour=9)])
    reply = seal(["Yesterday morning you asked why pizza is so cheesy."]).chat("when did I ask about pizza?")
    assert reply == "Yesterday morning you asked why pizza is so cheesy."


def test_the_date_note_follows_the_hinglish_style(isolated_sealos):
    save_old_chats([dated("user", "pizza mein cheese kyun hota hai", 0, hour=14)])
    reply = seal(["Aapne pizza ke cheese ke baare mein pucha tha."]).chat("maine pizza ke baare mein kya kaha tha")
    assert reply.endswith("(Ye baat aaj 14:00 baje ki hai.)")


def test_a_nearly_identical_question_hides_the_earlier_answer(isolated_sealos):
    manager.save_history([{"role": "user", "content": "what's the best pizza topping?"},
                          {"role": "assistant", "content": "Pineapple, obviously."}])
    prompts = []
    seal(prompts=prompts).chat("whats the best pizza topping")
    assert all("Pineapple" not in message["content"] for message in prompts[0])
    assert "same message 2 times" in prompts[0][0]["content"]


def test_prompt_rules_for_learning_dates_aap_and_gender():
    from core.prompt_builder import build_prompt
    system = build_prompt({}, [], "kya haal hai")[0]["content"]
    assert "never claim you have\n  learned from it" in system
    assert "Never guess or make up the date or time" in system
    assert '"aap"' in system and "masculine" in system


# Fixes after the second run: Seal trusts the clock, tool results and saved chats over its own earlier replies

def test_the_model_always_gets_the_current_date_and_time(isolated_sealos):
    prompts = []
    seal(prompts=prompts).chat("so today is 12th october?")
    system = prompts[0][0]["content"]
    assert "Right now, from the computer's clock" in system and "Monday 5 October 2026, 18:00 (" in system  # "(IST)" without tzdata
    assert 'Never say "let me check"' in system and "earlier replies in this conversation can be wrong" in system


def test_a_made_up_date_in_a_search_answer_gets_the_real_one_added(isolated_sealos):
    save_old_chats([dated("user", "why is pizza so cheesy?", 0, hour=14), dated("assistant", "Cheese makes it pizza.", 0, hour=14)])
    reply = seal(["You asked about pizza on October 12th, your exam date."]).chat("so when did i ask about pizza?")
    assert reply.endswith("(That was today at 14:00.)")


def test_a_correct_date_in_a_search_answer_is_enough(isolated_sealos):
    save_old_chats([dated("user", "pizza is overrated", 3, hour=11)])
    reply = seal(["You said pizza is overrated on 2nd October."]).chat("when did I say something about pizza?")
    assert reply == "You said pizza is overrated on 2nd October."


def test_earlier_wrong_search_answers_are_hidden_from_the_model(isolated_sealos):
    save_old_chats([dated("user", "why is pizza so cheesy?", 0, hour=14), dated("assistant", "Cheese!", 0, hour=14),
                    dated("user", "so when did i asked about pizza?", 0, hour=15),
                    dated("assistant", "On October 12th, your exam date.", 0, hour=15)])
    prompts = []
    seal(prompts=prompts).chat("you were wrong, tell me on what date i asked you about pizza")
    assert all("October 12th" not in message["content"] for message in prompts[0])
    assert "why is pizza so cheesy?" in prompts[0][-2]["content"]


@pytest.mark.parametrize("a, b, same", [
    ("so when did i ask about pizza?", "So when did I asked about the pizza", True),
    ("what's the best pizza topping?", "whats the best pizza topping", True),
    ("so today is 12th october?", "today is 13th october?", False),
    ("hi", "hi", True),
])
def test_nearly_identical_questions(a, b, same):
    from core.brain import _same_question
    assert _same_question(a, b) is same


def test_you_were_wrong_is_a_correction():
    assert is_answer_correction("you were wrong, the final was at Lord's")


# Fixes after the third run: more ways to ask about old chats, and "aap" even when the model says "tum"

@pytest.mark.parametrize("message", [
    "remember the time when i asked you about this pizza",
    "when i asked about the pizza?",
    "do you remember when i said something about pizza",
])
def test_more_ways_to_ask_about_old_chats(message):
    assert detect_intent(message) == "chat_search"
    assert parse_request(message)[0] == "pizza"


@pytest.mark.parametrize("message", ["remember that my favourite food is pizza", "when i said that you were funny"])
def test_these_are_not_chat_searches(message):
    assert detect_intent(message) != "chat_search"


def test_hinglish_replies_say_aap_even_if_the_model_says_tum():
    from core.reply_cleanup import ReplyCleaner, clean_reply
    assert clean_reply("Aap, tum mujhe jaante ho. Main tumhare saath hoon.", "kya tum mujhe jante ho?") == \
        "Aap mujhe jaante ho. Main aapke saath hoon."
    cleaner = ReplyCleaner("kya tum mujhe jante ho?")
    pieces = ["Haan, tu", "m Daksh ho, aur tum", "hare hobbies ", "GTA hain."]
    assert "".join(cleaner.feed(piece) for piece in pieces) + cleaner.finish() == "Haan, aap Daksh ho, aur aapke hobbies GTA hain."
    assert clean_reply("तुम्हारा नाम क्या है?", "तुम कैसे हो") == "आपका नाम क्या है?"


def test_english_replies_are_left_alone():
    from core.reply_cleanup import clean_reply
    assert clean_reply("Tum is a word I made up.", "what does tum mean in english") == "Tum is a word I made up."
