"""Phase 6: vision on the laptop. The camera, the vision model and the face models are replaced by fakes."""

import json
import sys
import types

import pytest

np = pytest.importorskip("numpy")

import app  # noqa: E402
from core.brain import Brain, _reading_parts  # noqa: E402
from core.config import ConfigurationError, load_settings, read_config_file  # noqa: E402
from core.router import detect_intent, face_person  # noqa: E402
from vision import camera as camera_module  # noqa: E402
from vision import model as model_module  # noqa: E402
from vision.camera import CameraUnavailable, OpenCVCamera, sharpest, sharpness  # noqa: E402
from vision.faces import OWNER, Face, FaceStore, similarity  # noqa: E402
from vision.model import NO_TEXT, OllamaVision, clean_transcription  # noqa: E402
from vision.service import Vision  # noqa: E402
from voice.session import VoiceSession  # noqa: E402


# ------------------------------------------------------------------------------------------------ fakes

def frame(seed: int = 0, sharp: bool = True):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, (48, 64, 3)).astype(np.uint8) if sharp else np.full((48, 64, 3), 120, np.uint8)
    return image


class FakeCamera:
    name = "fake camera"

    def __init__(self, error: Exception | None = None):
        self.captures, self.error = 0, error

    def capture(self):
        self.captures += 1
        if self.error:
            raise self.error
        return frame()


class FakeModel:
    def __init__(self, seen="You're holding a blue coffee mug.", text="Buy milk\nCall Ravi at 5"):
        self.seen, self.text, self.questions = seen, text, []

    def describe(self, image, question, style):
        self.questions.append((question, style))
        return self.seen

    def transcribe(self, image):
        return self.text


def embedding(*values):
    vector = list(values) + [0.0] * (128 - len(values))
    return tuple(vector)


ME, MOM, STRANGER = embedding(1, 0, 0), embedding(0, 1, 0), embedding(0, 0, 1)


class FakeFaces:
    def __init__(self, *embeddings):
        self.embeddings = list(embeddings)

    def faces(self, image):
        return [Face((0, 0, 100 - index, 100 - index), emb) for index, emb in enumerate(self.embeddings)]


class _Seal(Brain):
    def chat(self, message: str) -> str:
        """The reply alone, without notes such as "(Used: camera.)" (tested separately)."""
        return self.respond(message).text


def seal(*, camera=None, model=None, faces=None, answers=None, asked=None, replies=None, spoken=False, statuses=None):
    """A Brain with fake eyes. ``answers`` are the user's yes/no answers (None: no way to ask)."""
    settings = load_settings()
    vision = Vision(settings, camera=camera or FakeCamera(), model=model or FakeModel(), faces=faces or FakeFaces())
    yes_no = list(answers or [])
    replies = iter(replies or ["Okay!"] * 10)

    def confirm(tool, arguments):
        if asked is not None:
            asked.append(arguments.get("question") or tool.describe(arguments))
        return yes_no.pop(0)

    brain = _Seal(generator=lambda prompt: next(replies), extractor=lambda message: {"memories": []},
                  confirm=None if answers is None else confirm, vision=vision, sleep=lambda _seconds: None)
    brain.spoken = spoken
    return brain


# ------------------------------------------------------------------------------------------------ 6.1 the camera

def test_the_sharpest_frame_is_kept():
    blurry, sharp = frame(sharp=False), frame(1)
    assert sharpness(sharp) > sharpness(blurry)
    assert sharpest([blurry, sharp, None]) is sharp
    assert sharpest([]) is None


class _FakeCapture:
    opened = []

    def __init__(self, index, backend=None, works=True, frames=None):
        self.index, self.works, self.released = index, works, False
        self.frames = list(frames) if frames is not None else [frame(i) for i in range(20)]
        _FakeCapture.opened.append(self)

    def isOpened(self):
        return self.works

    def set(self, *_):
        return True

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


def fake_cv2(monkeypatch, capture=_FakeCapture):
    module = types.SimpleNamespace(VideoCapture=capture, CAP_DSHOW=700, CAP_MSMF=1400, CAP_ANY=0, CAP_PROP_FRAME_WIDTH=3,
                                   CAP_PROP_FRAME_HEIGHT=4)
    monkeypatch.setitem(sys.modules, "cv2", module)
    _FakeCapture.opened = []
    return module


def test_the_camera_is_opened_for_one_capture_and_closed_again(monkeypatch):
    fake_cv2(monkeypatch)
    image = OpenCVCamera(0, frames=3, warmup=2).capture()
    assert image.shape == (48, 64, 3)
    assert _FakeCapture.opened and all(capture.released for capture in _FakeCapture.opened)


def test_a_camera_that_will_not_open_is_explained(monkeypatch):
    fake_cv2(monkeypatch, lambda index, backend=None: _FakeCapture(index, works=False))
    with pytest.raises(CameraUnavailable) as caught:
        OpenCVCamera(3).capture()
    assert "couldn't open camera 3" in caught.value.user_message
    assert "--list" in caught.value.user_message


def test_a_camera_that_gives_no_picture_is_explained_and_closed(monkeypatch):
    fake_cv2(monkeypatch, lambda index, backend=None: _FakeCapture(index, frames=[]))
    with pytest.raises(CameraUnavailable) as caught:
        OpenCVCamera(0).capture()
    assert "no picture" in caught.value.user_message
    assert all(capture.released for capture in _FakeCapture.opened)


def test_missing_opencv_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(CameraUnavailable) as caught:
        OpenCVCamera(0).capture()
    assert "requirements-vision.txt" in caught.value.user_message


def test_camera_list_shows_cameras_that_give_a_picture(monkeypatch, capsys):
    fake_cv2(monkeypatch, lambda index, backend=None: _FakeCapture(index, works=index in (0, 2)))
    assert camera_module.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "camera_index = 0" in out and "camera_index = 2" in out and "camera_index = 1" not in out


def test_vision_settings_have_safe_defaults_and_are_checked(monkeypatch, tmp_path):
    settings = load_settings()
    assert settings.vision_enabled is True and settings.camera_index == 0 and settings.vision_model
    monkeypatch.setenv("SEALOS_VISION", "off")
    monkeypatch.setenv("SEALOS_CAMERA_INDEX", "2")
    monkeypatch.setenv("SEALOS_VISION_MODEL", "qwen3-vl:8b")
    settings = load_settings()
    assert (settings.vision_enabled, settings.camera_index, settings.vision_model) == (False, 2, "qwen3-vl:8b")
    monkeypatch.setenv("SEALOS_CAMERA_INDEX", "front")
    with pytest.raises(ConfigurationError, match="camera number"):
        load_settings()
    path = tmp_path / "sealos.toml"
    path.write_text('vision = false\ncamera_index = 1\nvision_model = "gemma3:4b"\n', encoding="utf-8")
    assert read_config_file(path) == {"SEALOS_VISION": "off", "SEALOS_CAMERA_INDEX": "1", "SEALOS_VISION_MODEL": "gemma3:4b"}


@pytest.mark.parametrize("message", ["camera off", "Stop using the camera", "camera band karo", "turn off the camera",
                                     "कैमरा बंद करो"])
def test_camera_off_survives_a_restart_until_camera_on(message):
    camera = FakeCamera()
    brain = seal(camera=camera)
    assert brain.chat(message).startswith(("Okay, camera off", "Theek hai, camera band", "ठीक है, कैमरा बंद"))
    again = seal(camera=camera)  # a new start reads the saved choice
    reply = again.respond("what do you see?")
    assert "camera is off" in reply.text and camera.captures == 0
    assert "on" in again.chat("camera on").lower()
    assert "coffee mug" in seal(camera=camera).chat("what do you see?") and camera.captures == 1


def test_camera_off_reply_and_state_file(isolated_sealos):
    brain = seal()
    assert brain.chat("camera off") == "Okay, camera off. I won't use it until you say \"camera on\"."
    assert json.loads((isolated_sealos / "vision.json").read_text(encoding="utf-8")) == {"camera": False}
    assert brain.chat("camera off").startswith("My camera's already off")
    assert seal().chat("camera band karo").startswith("Camera pehle se band hai")


def test_vision_false_in_the_settings_cannot_be_overruled(monkeypatch):
    monkeypatch.setenv("SEALOS_VISION", "off")
    camera = FakeCamera()
    brain = seal(camera=camera)
    assert "turned off in your settings" in brain.chat("camera on")
    assert "turned off in your settings" in brain.chat("what do you see")
    assert camera.captures == 0


def test_frames_are_not_saved_unless_asked(isolated_sealos, monkeypatch):
    brain = seal()
    brain.chat("what do you see?")
    brain.chat("read this")
    assert not list(isolated_sealos.parent.rglob("*.jpg")) and not list(isolated_sealos.parent.rglob("*.png"))
    saved = []
    monkeypatch.setattr(camera_module, "save_photo", lambda image, folder, prefix="photo": saved.append(folder) or folder / "photo-1.jpg")
    reply = brain.respond("take a photo")
    assert saved == [isolated_sealos / "photos"] and "photo-1.jpg" in reply.text and reply.tool_labels == ("camera",)


def test_camera_use_is_shown_like_other_tools():
    result = seal().respond("what do you see?")
    assert result.tool_labels == ("camera",)
    assert "(Used: camera.)" in result.display_text()


def test_the_camera_tool_follows_the_permission_settings(monkeypatch):
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "camera=block")
    camera = FakeCamera()
    reply = seal(camera=camera).chat("what do you see?")
    assert "turned off in your settings" in reply and camera.captures == 0


def test_the_camera_tool_is_never_offered_to_the_model():
    brain = seal()
    assert "camera" in brain.toolbox.names() and "camera" not in brain.toolbox.names(model_only=True)
    assert brain.toolbox.policy("camera") == "ask"  # "sensitive": only a direct request runs it without asking


def test_a_camera_problem_is_explained_not_crashed_on():
    camera = FakeCamera(CameraUnavailable("gone", "I couldn't open camera 0. Is it plugged in?"))
    result = seal(camera=camera).respond("what do you see?")
    assert result.text == "I couldn't look just now. I couldn't open camera 0. Is it plugged in?"
    assert result.error == "VisionError"


def test_a_missing_vision_model_is_explained(monkeypatch):
    from llm import ollama_client

    def missing(*_args, **_kwargs):
        raise ollama_client.LLMModelMissingError("missing", "qwen2.5vl:7b")

    monkeypatch.setattr(model_module, "encode_jpeg", lambda image: b"jpeg")
    settings = load_settings()
    vision = Vision(settings, camera=FakeCamera(), model=OllamaVision("qwen2.5vl:7b", generator=missing), faces=FakeFaces())
    brain = Brain(generator=lambda prompt: "x", vision=vision, sleep=lambda _s: None)
    assert "ollama pull qwen2.5vl:7b" in brain.chat("what do you see")


# ------------------------------------------------------------------------------------------------ 6.2 what is in front of Seal

@pytest.mark.parametrize("message", ["what do you see?", "What's in front of you?", "what am I holding", "look at this",
                                     "kya dikh raha hai", "ye kya hai", "क्या दिख रहा है"])
def test_looking_intents(message):
    assert detect_intent(message) == "vision_look"


@pytest.mark.parametrize("message", ["what is my name", "who is the president of india", "read this file", "this is my car",
                                     "mera best friend kaun hai", "what is 5 plus 3", "what's that song called",
                                     "remember that my favourite game is chess", "forget my birthday"])
def test_ordinary_messages_do_not_open_the_camera(message):
    assert not detect_intent(message).startswith(("vision", "face"))


def test_seal_says_a_short_line_and_waits_before_looking():
    statuses, waits = [], []
    model = FakeModel()
    settings = load_settings()
    brain = Brain(generator=lambda prompt: "x", vision=Vision(settings, camera=FakeCamera(), model=model, faces=FakeFaces()),
                  sleep=waits.append)
    result = brain.respond("what am I holding?", on_status=statuses.append)
    assert statuses == ["Hold it up, I'm looking."] and waits == [2.0]
    assert result.text == "You're holding a blue coffee mug." and model.questions == [("what am I holding?", None)]


def test_in_voice_mode_the_line_is_spoken_and_the_answer_stays_short():
    model = FakeModel(seen="A blue coffee mug with a white handle. It has a chip on the rim. There is a pen next to it. "
                           "Behind it is a bookshelf.")
    brain = seal(model=model, spoken=True)
    said = []
    VoiceSession(brain, hear=lambda: None, transcriber=None, speech=None, show=said.append)
    result = brain.respond("what do you see")
    assert any("Hold it up, I'm looking." in line for line in said)
    assert result.text.count(".") <= 3 and "bookshelf" not in result.text


def test_hinglish_questions_get_hinglish_answers():
    model = FakeModel(seen="Aapke haath mein ek neela mug hai.")
    statuses = []
    settings = load_settings()
    brain = Brain(generator=lambda prompt: "x", sleep=lambda _s: None,
                  vision=Vision(settings, camera=FakeCamera(), model=model, faces=FakeFaces()))
    assert brain.respond("ye kya hai", on_status=statuses.append).text == "Aapke haath mein ek neela mug hai."
    assert model.questions[0][1] == "hinglish" and statuses == ["Saamne rakhiye, main dekh raha hoon."]


def test_the_vision_model_gets_one_picture_and_short_spoken_instructions(monkeypatch):
    calls = []
    monkeypatch.setattr(model_module, "encode_jpeg", lambda image: b"jpeg-bytes")

    def generator(messages, **options):
        calls.append((messages, options))
        return "A mug."

    vision = OllamaVision("qwen3-vl:8b", generator=generator)
    assert vision.describe(frame(), "what am I holding?", "hinglish") == "A mug."
    (message,), options = calls[0]
    assert message["images"] == [b"jpeg-bytes"] and options["model"] == "qwen3-vl:8b" and options["think"] is False
    assert "what am I holding?" in message["content"] and "aap" in message["content"]
    assert "one or two short sentences" in message["content"]


# ------------------------------------------------------------------------------------------------ 6.3 reading a note

@pytest.mark.parametrize("message", ["read this", "read this note", "what does this say", "ye padho", "isme kya likha hai",
                                     "ये पढ़ो", "इसमें क्या लिखा है"])
def test_reading_intents(message):
    assert detect_intent(message) == "vision_read"


def test_the_transcription_prompt_asks_for_exact_text(monkeypatch):
    calls = []
    monkeypatch.setattr(model_module, "encode_jpeg", lambda image: b"jpeg")
    OllamaVision("m", generator=lambda messages, **options: calls.append(messages) or "Buy milk").transcribe(frame())
    prompt = calls[0][0]["content"]
    assert "exactly" in prompt and "Do not summarise" in prompt and "[unclear]" in prompt and "Devanagari" in prompt


@pytest.mark.parametrize("raw, clean", [
    ("Here is the transcription:\nBuy milk\nCall Ravi", "Buy milk\nCall Ravi"),
    ("```\nBuy milk\n```", "Buy milk"),
    ("Buy (unclear) milk", "Buy [unclear] milk"),
    ("Buy [illegible] milk", "Buy [unclear] milk"),
    (NO_TEXT, ""),
    ("NO_TEXT.", ""),
    ("दूध लाना\nरवि को फ़ोन करना", "दूध लाना\nरवि को फ़ोन करना"),
])
def test_transcriptions_are_cleaned_but_never_changed(raw, clean):
    assert clean_transcription(raw) == clean


def test_seal_reads_the_whole_note():
    statuses = []
    settings = load_settings()
    brain = Brain(generator=lambda prompt: "x", sleep=lambda _s: None,
                  vision=Vision(settings, camera=FakeCamera(), model=FakeModel(), faces=FakeFaces()))
    result = brain.respond("read this", on_status=statuses.append)
    assert result.text == "It says:\nBuy milk\nCall Ravi at 5"
    assert statuses == ["Hold it up to the camera, I'm reading."] and result.tool_labels == ("camera",)


def test_hindi_stays_in_devanagari_and_the_reply_is_in_hindi():
    model = FakeModel(text="दूध लाना\nरवि को फ़ोन करना")
    assert seal(model=model).chat("ye padho").startswith("Isme likha hai:\nदूध लाना\nरवि को फ़ोन करना")
    assert seal(model=model).chat("ये पढ़ो").startswith("इसमें लिखा है:\nदूध लाना")


def test_no_writing_is_said_plainly():
    assert seal(model=FakeModel(text="")).chat("read this").startswith("I can't see any writing")


def test_a_long_note_is_read_in_parts_in_voice_mode():
    words = [f"word{i}" for i in range(300)]
    note = "\n".join(" ".join(words[i:i + 10]) for i in range(0, 300, 10))
    brain = seal(model=FakeModel(text=note), spoken=True)
    first = brain.chat("read this")
    assert first.endswith("That's the first part. Shall I go on?") and "word119" in first and "word120" not in first
    second = brain.chat("yes")
    assert "word120" in second and "word239" in second and "word240" not in second
    third = brain.chat("go on")
    assert "word299" in third and "Shall I go on?" not in third
    # Typed (text mode), the whole note is shown at once.
    assert "word299" in seal(model=FakeModel(text=note)).chat("read this")


def test_reading_on_stops_when_the_user_moves_on():
    note = " ".join(f"w{i}." for i in range(300))
    brain = seal(model=FakeModel(text=note), spoken=True, replies=["Sure, here's a joke."])
    assert brain.chat("read this").endswith("Shall I go on?")
    assert brain.chat("tell me a joke").startswith("Sure")
    assert brain._reading_rest == ""


def test_reading_parts_cut_at_a_sentence():
    text = " ".join(["word"] * 100) + ". " + " ".join(["more"] * 100)
    part, rest = _reading_parts(text, 120)
    assert part.endswith("word.") and rest.startswith("more")
    assert _reading_parts("short note", 120) == ("short note", "")


def test_save_this_after_reading_saves_the_note_through_memory():
    seen = []
    settings = load_settings()
    brain = Brain(generator=lambda prompt: "x", sleep=lambda _s: None,
                  extractor=lambda message: seen.append(message) or {"memories": []},
                  vision=Vision(settings, camera=FakeCamera(), model=FakeModel(), faces=FakeFaces()))
    brain.chat("read this")
    brain.chat("save this")
    assert seen == ["save this: Buy milk\nCall Ravi at 5"]


def test_summarise_it_sees_the_note_in_the_conversation():
    prompts = []
    settings = load_settings()
    brain = Brain(generator=lambda prompt: prompts.append(prompt) or "Groceries and a call.", sleep=lambda _s: None,
                  vision=Vision(settings, camera=FakeCamera(), model=FakeModel(), faces=FakeFaces()))
    brain.chat("read this")
    brain.chat("summarise it")
    assert "Call Ravi at 5" in json.dumps(prompts[-1], ensure_ascii=False)


def test_model_comparison_scores():
    from vision.compare import accuracy
    assert accuracy("Buy milk\nCall Ravi at 5", "buy milk, call Ravi at 5") == (1.0, 1.0)
    chars, words = accuracy("Buy milk today", "Buy [unclear] today")
    assert words == pytest.approx(2 / 3) and chars < 1
    assert accuracy("दूध लाना", "दूध लाना") == (1.0, 1.0)
    assert accuracy("abc", "")[0] == 0.0


# ------------------------------------------------------------------------------------------------ 6.4 who is there

@pytest.mark.parametrize("message, intent, person", [
    ("remember my face", "face_enroll", "me"), ("this is my mom", "face_enroll", "mom"),
    ("this is my friend rahul", "face_enroll", "Rahul"), ("remember rahul's face", "face_enroll", "Rahul"),
    ("who is there?", "face_who", "me"), ("who am i", "face_who", "me"), ("kaun hai", "face_who", "me"),
    ("forget my face", "face_forget", "me"), ("forget mom's face", "face_forget", "mom"),
])
def test_face_intents(message, intent, person):
    assert detect_intent(message) == intent and face_person(message) == person


def test_face_store_keeps_only_embeddings(isolated_sealos):
    store = FaceStore(isolated_sealos / "faces")
    assert store.enroll(OWNER, ME) == 1 and store.enroll(OWNER, ME) == 2
    saved = json.loads((isolated_sealos / "faces" / "me.json").read_text(encoding="utf-8"))
    assert set(saved) == {"name", "embeddings", "saved_at"} and len(saved["embeddings"][0]) == 128
    assert store.identify(ME) == OWNER and store.identify(STRANGER) is None
    assert store.forget(OWNER) and store.names() == [] and not store.forget(OWNER)


def test_similarity():
    assert similarity(ME, ME) == pytest.approx(1.0) and similarity(ME, MOM) == pytest.approx(0.0)


def test_remember_my_face_asks_first_then_recognises_me(isolated_sealos):
    asked = []
    brain = seal(faces=FakeFaces(ME), answers=[True], asked=asked)
    reply = brain.chat("remember my face")
    assert asked == ["remember your face (only a face embedding is saved, never a photo)"]
    assert reply.startswith("Got it, I'll know your face now.")
    assert [path.name for path in (isolated_sealos / "faces").iterdir()] == ["me.json"]
    assert brain.chat("who is there?") == "I can see you."
    assert brain.chat("who am i") == "I know your face, but you haven't told me your name yet."


def test_who_am_i_uses_the_saved_name(isolated_sealos):
    from memory.manager import remember
    remember("personal", "name", "Daksh")
    brain = seal(faces=FakeFaces(ME), answers=[True])
    brain.chat("remember my face")
    assert brain.chat("who am i") == "You're Daksh."
    assert brain.chat("who is there") == "I can see you, Daksh."


def test_a_no_saves_nothing(isolated_sealos):
    brain = seal(faces=FakeFaces(ME), answers=[False])
    assert brain.chat("remember my face") == "Okay, I didn't save anything."
    assert not (isolated_sealos / "faces").exists()


def test_without_a_way_to_ask_no_face_is_saved(isolated_sealos):
    assert seal(faces=FakeFaces(ME)).chat("remember my face").startswith("I need your yes")
    assert not (isolated_sealos / "faces").exists()


def test_another_person_is_saved_under_their_name_and_strangers_are_never_named():
    faces = FakeFaces(MOM)
    brain = seal(faces=faces, answers=[True, True])
    asked = []
    brain.confirm = lambda tool, arguments: asked.append(tool.describe(arguments)) or True
    assert brain.chat("this is my mom") == ("Got it, I'll know your mom from now on. Only the face embedding is saved, "
                                            "never a photo.")
    assert "remember this face as your mom" in asked[0]
    assert brain.chat("who is there") == "I can see your mom."
    faces.embeddings = [STRANGER]
    assert brain.chat("who is there") == "I don't know this person."
    faces.embeddings = [MOM, STRANGER]
    assert brain.chat("who is there") == "I can see your mom and someone I don't know."
    faces.embeddings = []
    assert brain.chat("who is there") == "I don't see anyone in front of me right now."


def test_two_unknown_faces_are_not_guessed_between(isolated_sealos):
    brain = seal(faces=FakeFaces(MOM, STRANGER), answers=[True])
    assert brain.chat("this is my mom").startswith("I can see more than one face I don't know")
    assert not (isolated_sealos / "faces").exists()


def test_enrolling_with_the_user_beside_them_picks_the_new_face():
    faces = FakeFaces(ME)
    brain = seal(faces=faces, answers=[True, True])
    brain.chat("remember my face")
    faces.embeddings = [ME, MOM]  # the user stands next to mom
    assert brain.chat("this is my mom").startswith("Got it, I'll know your mom")
    assert brain.vision.store.identify(MOM) == "mom"


def test_forgetting_a_face_asks_first(isolated_sealos):
    brain = seal(faces=FakeFaces(ME), answers=[True, False, True])
    brain.chat("remember my face")
    assert brain.chat("forget my face") == "Okay, I kept it."
    assert brain.chat("forget my face") == "Done, I've forgotten your face."
    assert brain.vision.store.names() == []
    assert seal(answers=[]).chat("forget mom's face") == "I don't have your mom's face saved."


def test_forgetting_a_face_works_with_the_camera_off():
    brain = seal(faces=FakeFaces(MOM), answers=[True, True])
    brain.chat("this is my mom")
    brain.chat("camera off")
    assert brain.chat("forget mom's face") == "Done, I've forgotten your mom's face."


def test_who_am_i_without_saved_faces_is_answered_from_memory():
    assert seal(replies=["I don't know your name yet."]).chat("Who am I?") == "I don't know your name yet."


def test_hindi_who_is_there():
    brain = seal(faces=FakeFaces(STRANGER))
    assert brain.chat("kaun hai") == "Main is insaan ko nahi jaanta."


def test_the_live_check_sequence_with_fakes(isolated_sealos):
    """The five live checks from the plan, end to end with fakes."""
    camera, faces = FakeCamera(), FakeFaces(ME)
    brain = seal(camera=camera, faces=faces, answers=[True],
                 model=FakeModel(seen="I see you at your desk holding a phone.", text="Meeting at 4"))
    assert brain.chat("what do you see?").startswith("I see you at your desk")
    assert brain.chat("read this").startswith("It says:\nMeeting at 4")
    brain.vision._model = FakeModel(text="कल स्कूल जाना है")
    assert brain.chat("ye padho").startswith("Isme likha hai:\nकल स्कूल जाना है")
    assert brain.chat("remember my face").startswith("Got it")
    assert brain.chat("who is there?").startswith("I can see you.")
    brain.chat("camera off")
    before = camera.captures
    assert "camera is off" in brain.chat("what do you see?") and camera.captures == before


def test_the_terminal_permission_question_covers_faces(monkeypatch):
    answers = iter(["y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    settings = load_settings()
    brain = Brain(generator=lambda prompt: "x", confirm=app.ask_permission, sleep=lambda _s: None,
                  vision=Vision(settings, camera=FakeCamera(), model=FakeModel(), faces=FakeFaces(ME)))
    assert brain.chat("remember my face").startswith("Got it")
