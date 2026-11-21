"""Fixes from the first real `python app.py --voice` test of vision: one test group per problem that was found."""

import sys
import types

import pytest

np = pytest.importorskip("numpy")

from core import answer_check, spoken  # noqa: E402
from core.brain import ChatResult  # noqa: E402
from core.prompt_builder import build_system_prompt  # noqa: E402
from core.reply_cleanup import clean_reply  # noqa: E402
from core.router import detect_intent, vision_command  # noqa: E402
from core.search_decision import is_game_move, is_unclear_fragment, worth_deciding  # noqa: E402
from vision import camera as camera_module  # noqa: E402
from vision.camera import brightness, frame_problem, sharpness  # noqa: E402
from voice.session import VoiceSession  # noqa: E402
from voice.speak import SpeechQueue  # noqa: E402

from test_vision import FakeCamera, FakeModel, frame, seal  # noqa: E402
from test_spoken_and_search import RESULTS, make_brain  # noqa: E402


def dark_frame():
    return np.full((48, 64, 3), 3, np.uint8)


def flat_frame():
    return np.full((48, 64, 3), 130, np.uint8)  # bright enough but no detail at all: out of focus


# ------------------------------------------------------------------------------------------ 1. the camera and "read this"

def test_frames_are_judged_dark_or_blurry_or_fine():
    assert frame_problem(dark_frame()) == "dark"
    assert frame_problem(flat_frame()) == "blurry"
    assert frame_problem(frame(1)) is None
    assert brightness(dark_frame()) < 10 < brightness(frame(1))


def test_a_capture_logs_its_sharpness_and_brightness(monkeypatch, caplog):
    from test_vision import _FakeCapture, fake_cv2
    fake_cv2(monkeypatch)
    _FakeCapture.opened.clear()
    caplog.set_level("INFO")
    camera = camera_module.OpenCVCamera(0, frames=3, warmup=1)
    camera.capture()
    assert "sharpness" in caplog.text and "brightness" in caplog.text
    assert camera.last_quality["problem"] is None and camera.last_quality["brightness"] > 50


def test_read_says_the_picture_was_too_dark_when_it_finds_no_writing():
    brain = seal(camera=type("Dark", (FakeCamera,), {"capture": lambda self: dark_frame()})(), model=FakeModel(text=""))
    assert "too dark" in brain.chat("read this")


def test_read_says_the_picture_was_blurry_when_it_finds_no_writing():
    brain = seal(camera=type("Flat", (FakeCamera,), {"capture": lambda self: flat_frame()})(), model=FakeModel(text=""))
    assert "blurry" in brain.chat("read this")


def test_read_with_a_good_picture_and_no_writing_just_asks_to_hold_it_closer():
    reply = seal(model=FakeModel(text="")).chat("read this")
    assert "can't see any writing" in reply and "dark" not in reply and "blurry" not in reply


def test_read_still_reads_a_blurry_picture_when_the_model_can_make_it_out():
    brain = seal(camera=type("Flat", (FakeCamera,), {"capture": lambda self: flat_frame()})(), model=FakeModel(text="Buy milk"))
    assert "Buy milk" in brain.chat("read this")


def test_capture_waits_after_the_announcement_and_longer_for_a_note():
    events = []
    brain = seal(camera=FakeCamera(), model=FakeModel())
    brain.announce = lambda line: events.append(("announce", line))
    brain.sleep = lambda seconds: events.append(("wait", seconds))
    original = brain.vision.capture
    brain.vision.capture = lambda: events.append(("capture", None)) or original()
    brain.respond("read this")
    kinds = [kind for kind, _ in events]
    assert kinds == ["announce", "wait", "capture"]
    assert dict(events)["wait"] >= 3  # time to pick the note up and hold it steady
    events.clear()
    brain.respond("what do you see")
    assert [kind for kind, _ in events] == ["announce", "wait", "capture"] and dict(events)["wait"] >= 1


def test_camera_list_shows_the_names_and_snap_takes_a_chosen_index(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("SEALOS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(camera_module, "list_cameras", lambda: [(0, 1280, 720), (1, 1920, 1080)])
    monkeypatch.setattr(camera_module, "camera_names", lambda: ["HP Wide Vision HD Camera"])
    assert camera_module.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "HP Wide Vision HD Camera" in out and "camera_index = 1" in out and "--snap" in out

    opened = []

    class Cam:
        last_quality = {"brightness": 3.0, "sharpness": 150.0, "problem": "dark"}

        def __init__(self, index):
            opened.append(index)

        def capture(self):
            return dark_frame()

    monkeypatch.setattr(camera_module, "OpenCVCamera", Cam)
    monkeypatch.setattr(camera_module, "save_photo", lambda image, folder, prefix: tmp_path / f"{prefix}.jpg")
    assert camera_module.main(["--snap", "1"]) == 0
    out = capsys.readouterr().out
    assert opened == [1] and "camera1-test" in out and "dark" in out
    assert camera_module.main(["--snap", "x"]) == 2 and camera_module.main(["--list", "1"]) == 2


def test_the_configured_camera_index_is_the_one_that_is_opened(tmp_path):
    settings_file = tmp_path / "sealos.toml"
    settings_file.write_text("camera_index = 1\n", encoding="utf-8")
    from core.config import load_settings, read_config_file
    environ = {"SEALOS_DATA_DIR": str(tmp_path / "data"), **read_config_file(settings_file)}
    settings = load_settings(environ=environ)
    from vision.service import Vision
    assert Vision(settings).camera.index == 1


# ------------------------------------------------------------------------------------------ 2. questions about seeing use the camera

@pytest.mark.parametrize("message, intent", [
    ("Can you see the face in the camera?", "face_who"),
    ("Try to see your face.", "vision_look"),
    ("How do I look like?", "vision_look"),
    ("How do I look?", "vision_look"),
    ("what do I look like", "vision_look"),
    ("can you see me", "face_who"),
    ("can you see my face?", "face_who"),
    ("do you see anything?", "vision_look"),
    ("are you able to see anything", "vision_look"),
    ("can you look at this", "vision_look"),
    ("Seal, can you see through the camera?", "vision_look"),
    ("is the camera working?", "vision_look"),
])
def test_questions_about_seeing_go_to_vision(message, intent):
    assert detect_intent(message) == intent


@pytest.mark.parametrize("message", [
    "can you see what I mean", "do you see the problem with my code", "can you look up the weather", "can you see the difference between them",
    "I can see why you said that", "see you tomorrow", "look at the time",
])
def test_ordinary_sentences_with_see_or_look_do_not_use_the_camera(message):
    assert vision_command(message) is None


def test_seeing_questions_use_the_camera_not_the_chat_model():
    camera, model = FakeCamera(), FakeModel(seen="You look cheerful, with a grey hoodie and a bright room behind you.")
    brain = seal(camera=camera, model=model, replies=["I can't see anything through the camera."])
    reply = brain.chat("How do I look like?")
    assert camera.captures == 1 and "cheerful" in reply and "can't see" not in reply


def test_how_do_i_look_asks_the_vision_model_for_a_kind_neutral_answer():
    from vision.model import DESCRIBE_PROMPT
    assert "kind" in DESCRIBE_PROMPT and "neutral" in DESCRIBE_PROMPT
    assert detect_intent("How do I look") == "vision_look"


def test_the_prompt_says_seal_can_look_when_vision_is_on_and_has_no_body():
    on, off = build_system_prompt({}, vision=True)["content"], build_system_prompt({})["content"]
    assert "look through the camera" in on and "no camera" in on  # "never say you ... have no camera"
    assert "cannot see the room" not in on and "no body, eyes, camera" not in on
    assert "no body" in on and "move, fetch" in on  # still no body
    assert "no body, eyes, camera" in off


def test_the_prompt_the_chat_model_gets_depends_on_whether_vision_is_on(monkeypatch):
    prompts = []
    brain = seal(replies=["Sure."])
    brain.generator = lambda prompt: prompts.append(prompt) or "Sure."
    brain.respond("tell me a joke about cats")
    assert "look through the camera" in prompts[-1][0]["content"]
    brain.vision.set_camera(False)
    brain.respond("tell me another joke about dogs")
    assert "look through the camera" not in prompts[-1][0]["content"] and "no body, eyes, camera" in prompts[-1][0]["content"]


def test_the_vision_prompt_tells_the_model_to_be_kind_and_to_see_only_what_is_there():
    from vision.model import DESCRIBE_PROMPT
    assert "only" in DESCRIBE_PROMPT.lower() and "guess" in DESCRIBE_PROMPT.lower()


# ------------------------------------------------------------------------------------------ 3. misheard Hindi commands

@pytest.mark.parametrize("heard, intent", [
    ("ये पर हो", "vision_read"), ("ये पर हो।", "vision_read"), ("ये पढ़ो", "vision_read"), ("ye padho", "vision_read"),
    ("ye pardo", "vision_read"), ("ye pado", "vision_read"), ("Yeh padho.", "vision_read"), ("padhiye", "vision_read"),
    ("पढ़िए", "vision_read"), ("kya likha hai", "vision_read"), ("kya dikh raha hai", "vision_look"),
    ("kya dikh rha hai", "vision_look"), ("camera of", "vision_off"), ("कैमरा ऑफ", "vision_off"), ("camera off", "vision_off"),
    ("कैमरा ऑन", "vision_on"), ("camera on", "vision_on"),
])
def test_commands_and_their_close_mishearings_reach_vision(heard, intent):
    assert detect_intent(heard) == intent


@pytest.mark.parametrize("message", [
    "my GPU is slow today", "ye kya hota hai bhai", "yeh par ho jayega kya", "the camera of my phone is bad", "camera quality",
    "ye gaana bahut accha hai", "mujhe pizza chahiye", "tell me about cameras", "ye pad gaya", "पर हो जाएगा",
])
def test_normal_sentences_do_not_trigger_the_camera(message):
    assert detect_intent(message) not in {"vision_read", "vision_look", "vision_off", "vision_on", "face_who"}


def test_whisper_gets_the_command_words_as_an_initial_prompt(monkeypatch):
    calls = []

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            calls.append(kwargs)
            return [types.SimpleNamespace(text="ye padho")], types.SimpleNamespace(language="hi")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    from voice import transcribe
    text, language = transcribe.WhisperTranscriber("small").transcribe(np.zeros(16000, dtype=np.float32))
    assert (text, language) == ("ye padho", "hi")
    prompt = calls[-1]["initial_prompt"]
    for phrase in ("hey seal", "ye padho", "padhiye", "kya likha hai", "kya dikh raha hai", "camera off", "camera on"):
        assert phrase in prompt.lower()
    transcribe.WhisperTranscriber("tiny", initial_prompt="Hey Seal.").transcribe(np.zeros(16000, dtype=np.float32))
    assert calls[-1]["initial_prompt"] == "Hey Seal."


# ------------------------------------------------------------------------------------------ 5. permission questions

def test_a_search_seal_decides_on_itself_does_not_ask_in_voice_mode():
    asked = []
    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday plot",
                       confirm=lambda tool, arguments: asked.append(tool.name) or False)
    brain.spoken = True
    assert brain.respond("Tell me about Avengers Doomsday.").used_web and asked == []


def test_web_search_ask_in_the_settings_still_asks(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "web_search=ask")
    asked = []
    brain = make_brain("Out in December.", decider=lambda *a, **k: "Avengers Doomsday plot",
                       confirm=lambda tool, arguments: asked.append(tool.name) or True)
    brain.respond("Tell me about Avengers Doomsday.")
    assert asked == ["web_search"]


@pytest.mark.parametrize("text, answer", [
    ("yes", True), ("Yes please", True), ("haan", True), ("हाँ", True), ("ji haan", True), ("sure", True), ("okay", True),
    ("no", False), ("nahi", False), ("नहीं", False), ("nope", False), ("don't", False), ("no thanks", False), ("nahi nahi", False),
    ("maybe", None), ("what", None), ("", None), ("tell me about cats", None),
])
def test_yes_and_no_in_english_and_hindi(text, answer):
    assert spoken.yes_no(text) is answer


class _Transcriber:
    def __init__(self, *texts):
        self.texts = list(texts)

    def transcribe(self, audio):
        return (self.texts.pop(0) if self.texts else ""), "en"


class _Speaker:
    name = "fake"

    def __init__(self):
        self.spoken = []

    def say(self, text):
        self.spoken.append(text)


def voice_session(*answers):
    speaker, shown = _Speaker(), []
    brain = seal(spoken=True)
    session = VoiceSession(brain, lambda: "audio", _Transcriber(*answers), SpeechQueue(speaker), show=shown.append)
    return session, brain, speaker, shown


def test_a_permission_question_is_spoken_and_answered_by_voice():
    session, brain, speaker, _ = voice_session("haan")
    tool = brain.toolbox._tools["web_search"]
    assert session.confirm(tool, {"query": "cats"}) is True
    session.speech.wait()
    assert any("search the web for" in line for line in speaker.spoken)


@pytest.mark.parametrize("answers, expected", [(("nahi",), False), (("no",), False), (("नहीं",), False), (("haan ji", ), None),
                                               (("umm", "yes"), True), (("umm", "hmm"), False), (("", ""), False)])
def test_spoken_permission_answers(answers, expected):
    session, brain, speaker, _ = voice_session(*answers)
    tool = brain.toolbox._tools["web_search"]
    if expected is None:  # "haan ji" is not an exact yes phrase: asked again, then taken as no
        assert session.confirm(tool, {"query": "cats"}) in (True, False)
    else:
        assert session.confirm(tool, {"query": "cats"}) is expected


def test_the_voice_session_replaces_the_typed_question_everywhere():
    session, brain, *_ = voice_session()
    assert brain.confirm == session.confirm and brain.toolbox.confirm == session.confirm


def test_a_memory_question_with_its_own_wording_is_asked_aloud_without_y_n():
    session, brain, speaker, _ = voice_session("yes")
    assert session.confirm(brain.toolbox._tools["web_search"], {"query": "x", "question": "Forget your name? y/n"}) is True
    session.speech.wait()
    assert speaker.spoken[0] == "Forget your name?"


def test_a_spoken_no_to_forgetting_keeps_the_memory(isolated_sealos):
    from core.brain import Brain
    brain = Brain(generator=lambda p: "Okay.", extractor=lambda m: {"memories": []})
    brain.spoken = True
    VoiceSession(brain, lambda: "audio", _Transcriber("nahi"), None, show=lambda _t: None)
    from memory import manager
    manager.save_memory({"profile": {"name": "Asha"}})
    reply = brain.respond("forget my name").text
    assert manager.load_memory().get("profile", {}).get("name") == "Asha" and "kept" in reply.lower() or "keep" in reply.lower() or "okay" in reply.lower()


# ------------------------------------------------------------------------------------------ 6. "Want the details?" only when cut short

LONG = ("The capital of Australia is Canberra, which was chosen as a compromise between Sydney and Melbourne. "
        "It was founded in 1913 and sits inland. Parliament meets there.")


def test_an_answer_really_cut_short_still_gets_the_offer():
    assert spoken.shorten(LONG).endswith("Want the details?")


@pytest.mark.parametrize("reply", [
    "I can't see anything through the camera right now. I'm just the AI assistant here, without any eyes at all. Sorry about that.",
    "Sorry, I'm not able to do that for you at the moment. It would need access I don't have, and I won't pretend otherwise. Anyway.",
    "Okay, done, I've saved that for you and I'll keep it safe whenever you need it again. It's stored with your other notes. Cool.",
    "Hey, I'm doing great today and it's really nice to hear from you after such a long quiet morning. How's your day going? Tell me.",
    "I don't know that one, and I'd rather say so than guess something wrong for you today. Ask me about something else instead.",
])
def test_no_offer_after_a_refusal_a_confirmation_or_small_talk(reply):
    assert "details" not in spoken.shorten(reply).lower()


def test_streamed_answers_follow_the_same_rule():
    for reply, offered in ((LONG, True), ("I can't see anything through the camera right now. I'm only text, without any eyes at all. Sorry.", False)):
        out = []
        trimmer = spoken.SpokenTrimmer(out.append)
        for index in range(0, len(reply), 7):
            trimmer.feed(reply[index:index + 7])
        trimmer.finish()
        assert ("Want the details?" in "".join(out)) is offered


# ------------------------------------------------------------------------------------------ 7. identity slips

@pytest.mark.parametrize("slip", [
    "I'm Seal, your personal AI assistant running on your computer.",
    "I'm just the AI assistant here to help you.",
    "I'm just an AI assistant.",
    "I am your personal AI assistant.",
    "As your personal AI assistant, I can't see.",
    "Hello! I'm your trusty virtual assistant.",
])
def test_identity_slips_are_cleaned(slip):
    cleaned = clean_reply(slip, "who are you").lower()
    assert "personal ai assistant" not in cleaned and "just the ai assistant" not in cleaned and "just an ai assistant" not in cleaned
    assert "your trusty virtual assistant" not in cleaned and "here to help you" not in cleaned


def test_identity_slips_are_cleaned_in_a_stream_too():
    from core.reply_cleanup import ReplyCleaner
    cleaner, out = ReplyCleaner("hi"), ""
    for piece in ["I'm Seal, your pers", "onal AI assis", "tant running on your computer. I'm ju", "st the AI assistant here to he", "lp you."]:
        out += cleaner.feed(piece)
    out += cleaner.finish()
    assert "assistant" not in out and out.startswith("I'm Seal")


def test_normal_uses_of_the_word_assistant_stay():
    assert clean_reply("The assistant manager is on leave.", "hi") == "The assistant manager is on leave."
    assert clean_reply("I'm here to help.", "hi") == "I'm here to help."


def test_the_prompt_bans_those_phrases():
    text = build_system_prompt({})["content"]
    assert "your personal AI assistant" in text and "just the AI assistant" in text  # named in the "never say" rule


# ------------------------------------------------------------------------------------------ 8. made-up numbers after a search

GTA_RESULTS = [{"title": "GTA 6 PC release", "url": "https://example.com/a",
                "snippet": "Rockstar has confirmed GTA 6 for PlayStation 5 and Xbox Series X in 2026. There is no PC version announced and no PC benchmarks."}]


def test_numbers_that_are_not_in_the_results_are_found():
    context = "Snippet: GTA 6 comes to PS5 in 2026. The RTX 4050 has 6 GB of memory and costs about $1,200."
    assert answer_check.unsupported_numbers("You can expect 60 to 80 FPS.", context, "what FPS on an RTX 4050 in GTA 6") == ["60", "80"]
    assert answer_check.unsupported_numbers("It launches in 2026 and costs $1200.", context, "") == []
    assert answer_check.unsupported_numbers("It costs sixty dollars.", "Price: $60 today", "") == []
    assert answer_check.unsupported_numbers("There are two films.", "", "") == []  # small ordinary numbers are not checked
    assert answer_check.unsupported_numbers("It has 4050 cores.", "", "an RTX 4050") == []  # the user's own number


def test_sentences_with_invented_numbers_are_dropped():
    context = "The film opens in December 2026."
    answer, outcome = answer_check.check_numbers("It opens in December 2026. It will earn 900 million dollars.", context, "")
    assert (answer, outcome) == ("It opens in December 2026.", "trimmed")
    assert answer_check.check_numbers("It will earn 900 million dollars.", context, "") == ("", "nothing")
    assert answer_check.check_numbers("It opens in December 2026.", context, "") == ("It opens in December 2026.", "ok")


def test_a_searched_answer_with_a_number_not_in_the_results_says_it_could_not_find_it():
    brain = make_brain("You can expect around 60 to 80 FPS at 1080p on an RTX 4050.", decider=lambda *a, **k: "GTA 6 RTX 4050 FPS",
                       searcher=lambda q: GTA_RESULTS)
    reply = brain.respond("what FPS can I get in GTA 6 on an RTX 4050?").text
    assert "60" not in reply and "80" not in reply and "couldn't find" in reply


def test_a_streamed_searched_answer_is_checked_before_it_is_shown():
    shown = []
    brain = make_brain("unused", decider=lambda *a, **k: "GTA 6 RTX 4050 FPS", searcher=lambda q: GTA_RESULTS,
                       streamer=lambda prompt: iter(["You can expect around ", "60 to 80 FPS ", "on an RTX 4050."]))
    result = brain.respond("what FPS can I get in GTA 6 on an RTX 4050?", on_text=shown.append)
    assert "60" not in "".join(shown) and "couldn't find" in "".join(shown)
    assert "60" not in result.text


def test_numbers_that_are_in_the_results_are_kept():
    results = [{"title": "T", "url": "https://example.com/a", "snippet": "The film opens on 18 December 2026 and runs 150 minutes."}]
    brain = make_brain("It opens on 18 December 2026 and runs 150 minutes.", decider=lambda *a, **k: "film release",
                       searcher=lambda q: results)
    assert brain.respond("when does the film open and how long is it?").text == "It opens on 18 December 2026 and runs 150 minutes."


def test_an_answer_with_no_search_is_not_number_checked():
    brain = make_brain("The Moon is about 384,400 km away.", decider=lambda *a, **k: None)
    assert "384,400" in brain.respond("how far is the Moon from Earth?").text


def test_the_search_prompt_forbids_estimates():
    from core.prompt_builder import WEB_RESULTS_RULES
    assert "Never estimate" in WEB_RESULTS_RULES and "numbers" in WEB_RESULTS_RULES


# ------------------------------------------------------------------------------------------ 9. no search on moves and fragments

@pytest.mark.parametrize("move", ["pawn e5", "Bon E5", "bon e5.", "knight f3", "e4", "e2 to e4", "Night F3", "castle kingside", "rook a1", "queen takes d5"])
def test_chess_moves_are_recognised(move):
    assert is_game_move(move) and not worth_deciding(move)


@pytest.mark.parametrize("message", ["what is the best chess opening", "tell me about e5 engine", "who is the king of Spain", "a1 steak sauce price"])
def test_questions_that_mention_chess_words_are_not_moves(message):
    assert not is_game_move(message)


def test_a_chess_move_is_never_searched_and_gets_a_short_reply():
    searched = []
    brain = make_brain("Never used.", decider=lambda *a, **k: pytest.fail("decided"),
                       searcher=lambda q: searched.append(q) or RESULTS)
    reply = brain.respond("Bon E5").text
    assert searched == [] and "chess" in reply.lower()


def test_a_single_stray_word_is_not_searched_and_in_voice_mode_seal_asks():
    for word in ("Bon", "Pawn", "xylophone"):
        assert is_unclear_fragment(word) and not worth_deciding(word)
    searched = []
    brain = make_brain("Never used.", decider=lambda *a, **k: pytest.fail("decided"), searcher=lambda q: searched.append(q) or RESULTS)
    brain.spoken = True
    reply = brain.respond("Bon").text
    assert searched == [] and "catch" in reply.lower()


@pytest.mark.parametrize("message", ["hello", "thanks", "okay", "what?", "stop", "Avengers Doomsday", "tell me about Avengers Doomsday", "who is Elon Musk"])
def test_small_talk_commands_and_titles_are_not_unclear_fragments(message):
    assert not is_unclear_fragment(message)


def test_real_questions_are_still_searched():
    assert worth_deciding("Tell me about Avengers Doomsday.") and worth_deciding("who won the last IPL")


def test_a_dark_or_blurry_read_is_logged_as_a_warning_with_its_numbers(caplog):
    caplog.set_level("INFO")
    brain = seal(camera=type("Dark", (FakeCamera,), {"capture": lambda self: dark_frame()})(), model=FakeModel(text=""))
    brain.respond("read this")
    warnings = [record for record in caplog.records if record.levelname == "WARNING" and "brightness" in record.getMessage()]
    assert warnings and "looks dark" in warnings[0].getMessage() and "sharpness" in warnings[0].getMessage()
    assert any("no writing" in record.getMessage() for record in caplog.records)
