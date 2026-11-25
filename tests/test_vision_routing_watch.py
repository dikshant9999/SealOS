"""Vision that was never used: routing, no made-up sights, noise, the faces store, and the live watch mode."""

import threading
import time

import pytest

np = pytest.importorskip("numpy")

from core import honesty  # noqa: E402
from core.brain import ChatResult  # noqa: E402
from core.garble import looks_garbled, unsure_transcript  # noqa: E402
from core.router import detect_intent  # noqa: E402
from core.search_decision import worth_deciding  # noqa: E402
from core.vision_words import canonical_tokens, loose_vision_command, mentions_vision, watch_seconds  # noqa: E402
from vision.faces import OWNER, Face, FaceStore  # noqa: E402
from vision.watch import ABSENT_AFTER, PRESENT_AFTER, Arrival, Watcher  # noqa: E402

from test_vision import FakeCamera, FakeModel, ME, MOM, embedding, seal  # noqa: E402


# ------------------------------------------------------------------------------ 1. the vision lines from the real session

TRANSCRIPT = [
    ("What do you see in front of you?", "vision_look"),
    ("stop assuming bruh use the camera to see", "vision_look"),
    ("who is the person in frpont of the camera", "face_who"),
    ("use samera", "vision_look"),
    ("do you remember my face?", "face_known"),
    ("Watch for 20 seconds and if there is a person coming to my route within the 20 seconds", "watch_start"),
    ("Did you see anyone?", "watch_report"),
    ("तो जो जो दिदे देवन यूस्त कैमरा।", "vision_look"),
]


@pytest.mark.parametrize("message, intent", TRANSCRIPT)
def test_every_line_of_the_real_session_reaches_vision(message, intent):
    assert detect_intent(message) == intent  # these were all "llm" before: the strict phrase lists wanted the exact sentence


@pytest.mark.parametrize("message, intent", [
    ("use the camera", "vision_look"), ("use camera", "vision_look"), ("look", "vision_look"), ("see me", "vision_look"),
    ("can you see me", "face_who"), ("who is in front of the camera", "face_who"), ("who is this", "face_who"), ("who's there", "face_who"),
    ("who’s there", "face_who"), ("use kemra", "vision_look"), ("use the kamera please", "vision_look"), ("what's in front of you", "vision_look"),
    ("what do you see", "vision_look"), ("what do you see through the camera right now", "vision_look"),
    ("who is the person in front of you", "face_who"), ("check the camera", "vision_look"), ("open the webcam", "vision_look"),
    ("can you look at me", "vision_look"), ("kemra use karo", "vision_look"), ("camera", "vision_look"),
    ("who is in frpont of the samera", "face_who"), ("read what is on the camera", "vision_read"),
])
def test_typos_and_mishearings_still_reach_vision(message, intent):
    assert detect_intent(message) == intent


@pytest.mark.parametrize("message, intent", [
    ("nazar rakho", "watch_start"), ("watch the door", "watch_start"), ("watch for 2 minutes", "watch_start"),
    ("watch for 20 seconds and tell me if someone comes", "watch_start"), ("keep watch for me", "watch_start"),
    ("stop watching", "watch_stop"), ("watching band karo", "watch_stop"), ("did anyone come?", "watch_report"),
    ("was there anyone at the door", "watch_report"), ("did you see someone", "watch_report"),
    ("do you know my face?", "face_known"), ("do you recognise my face", "face_known"), ("kya aapko mera chehra yaad hai", "face_known"),
])
def test_watching_and_the_faces_store_have_their_own_intents(message, intent):
    assert detect_intent(message) == intent


@pytest.mark.parametrize("message", [
    "watch a movie with me", "look up the weather in Delhi", "I will see you tomorrow", "see you later", "my phone camera is broken",
    "camera quality is bad", "tell me about cameras", "who is Elon Musk", "who is the president of France", "what do you think about it",
    "can you remember my favourite colour", "look at the stars", "I can see why", "watch out for the step", "what is the best camera phone",
])
def test_ordinary_sentences_do_not_use_the_camera(message):
    assert detect_intent(message) not in {"vision_look", "face_who", "face_known", "watch_start", "watch_stop", "watch_report"}


def test_words_are_fixed_before_they_are_read():
    assert canonical_tokens("who is in frpont of the samera") == ["who", "is", "in", "front", "of", "the", "camera"]
    assert canonical_tokens("कैमरा चालू") == ["camera", "on"]
    assert mentions_vision("use samera") and mentions_vision("do you remember my face") and not mentions_vision("what time is it")


def test_watch_durations():
    assert watch_seconds("watch for 20 seconds") == 20 and watch_seconds("watch for 2 minutes") == 120
    assert watch_seconds("watch the door") is None and watch_seconds("watch for 1 min") == 60


@pytest.mark.parametrize("message", ["use samera", "who is the person in frpont of the camera", "do you remember my face?", "what do you see in front of you?",
                                     "तो जो जो दिदे देवन यूस्त कैमरा।", "look at me", "did you see anyone"])
def test_nothing_about_the_camera_seeing_or_faces_is_ever_a_web_search(message):
    assert not worth_deciding(message)
    brain = seal(model=FakeModel("You are sitting in a room."))
    brain.searcher = lambda query: pytest.fail("searched the web")
    brain.respond(message)


def test_the_real_session_never_reaches_the_chat_model_or_the_web():
    brain = seal(model=FakeModel("You are sitting in a bright room."), replies=[])
    brain.watch_flow.watcher.start = lambda seconds, arrived, ended: None
    brain.generator = lambda prompt: pytest.fail("the chat model answered a camera question")
    brain.searcher = lambda query: pytest.fail("searched the web")
    brain.search_decider = lambda *a, **k: pytest.fail("the search decision ran")
    for message, _ in TRANSCRIPT:
        assert brain.respond(message).text


# ------------------------------------------------------------------------------ the camera is off: say so, never answer from chat

def test_with_the_camera_off_every_vision_question_says_so_and_never_goes_to_chat():
    brain = seal(model=FakeModel("never used"))
    brain.generator = lambda prompt: pytest.fail("answered from chat")
    brain.respond("camera off")
    for message in ("what do you see in front of you?", "use samera", "who is in front of the camera", "look", "read this", "watch the door"):
        assert brain.respond(message).text == 'The camera is off. Say "camera on" to turn it back on.'


def test_the_camera_off_choice_is_kept_and_camera_on_brings_vision_back():
    camera = FakeCamera()
    brain = seal(camera=camera, model=FakeModel("A room."))
    brain.respond("camera off")
    assert camera.captures == 0 and brain.respond("what do you see?").text.startswith("The camera is off")
    brain.respond("camera on")
    assert "A room." in brain.respond("what do you see in front of you?").text and camera.captures == 1


def test_vision_off_in_the_settings_is_said_plainly(monkeypatch):
    monkeypatch.setenv("SEALOS_VISION", "off")
    brain = seal()
    assert "vision = false" in brain.respond("use the camera").text


# ------------------------------------------------------------------------------ "do you remember my face?"

def test_do_you_remember_my_face_answers_from_the_faces_store(tmp_path):
    brain = seal(model=FakeModel("never"))
    brain.generator = lambda prompt: pytest.fail("answered from chat")
    assert brain.respond("do you remember my face?").text == "No, I don't know your face yet. Want me to remember it?"
    brain.vision._store = FaceStore(tmp_path / "faces")
    brain.vision.store.enroll(OWNER, ME)
    assert brain.respond("do you remember my face?").text == "Yes, I know your face."


def test_a_yes_to_remember_it_starts_the_normal_face_flow_with_its_own_consent():
    from test_vision import FakeFaces
    asked = []
    brain = seal(faces=FakeFaces(ME), answers=[True], asked=asked)
    assert brain.respond("do you remember my face?").text.endswith("Want me to remember it?")
    reply = brain.respond("yes").text
    assert reply.startswith("Got it, I'll know your face now.") and len(asked) == 1 and "face" in asked[0]
    assert brain.vision.store.names() == [OWNER]


def test_the_question_is_not_asked_after_a_yes_in_another_context():
    brain = seal()
    brain.respond("do you remember my face?")
    brain.respond("what is a good name for a cat")
    assert brain._face_offer is False


# ------------------------------------------------------------------------------ 2. never pretend to see or do

PRETEND = "I see a blank screen. You're holding a phone in one hand and a notebook in the other."


@pytest.mark.parametrize("reply, kind", [
    (PRETEND, "sight"), ("I'm watching.", "sight"), ("Alright, I'll turn on the camera. What would you like me to look at?", "sight"),
    ("I can see you smiling.", "sight"), ("No, I didn't see anyone.", "sight"), ("Nobody came by.", None),
    ("I've turned on the camera.", "sight"), ("I've sent the message to Rahul.", "action"), ("I am calling mom now.", "action"),
    ("I see what you mean.", None), ("I can see why you'd say that.", None), ("I'm looking forward to it.", None),
    ("The camera is on your laptop.", None), ("Paris is the capital of France.", None),
])
def test_claims_of_seeing_or_doing_are_found(reply, kind):
    assert honesty.claims(reply) == kind


def test_claiming_sentences_are_removed_and_the_honest_line_is_said_when_nothing_real_is_left():
    assert honesty.clean(PRETEND) == honesty.SIGHT_LINE
    assert honesty.clean("I'm watching.") == honesty.SIGHT_LINE
    assert honesty.clean("I've sent the message to Rahul.") == honesty.ACTION_LINE
    assert honesty.clean("The weather in Goa is warm in winter, with sea breezes most evenings. I'm watching the sky for you.") \
        == "The weather in Goa is warm in winter, with sea breezes most evenings."
    assert honesty.clean("I see what you mean, and Paris is the capital of France.") == "I see what you mean, and Paris is the capital of France."


@pytest.mark.parametrize("message", ["describe the sunset you saw once", "tell me what you can see from a mountain", "are you watching me",
                                     "send a note to the neighbours about the noise"])
def test_a_chat_reply_that_claims_to_see_or_do_something_never_reaches_the_user(message):
    from test_vision import _Seal
    brain = seal(replies=[PRETEND] * 3)
    shown = []
    result = brain.respond(message, on_text=shown.append)
    assert result.text == honesty.SIGHT_LINE and "blank screen" not in "".join(shown)


def test_the_hold_applies_while_streaming_and_without_streaming():
    brain = seal(replies=[PRETEND, PRETEND])
    assert brain.respond("describe the sunset you saw once").text == honesty.SIGHT_LINE
    streamed = []
    brain.respond("describe the sunset you saw once", on_text=streamed.append)
    assert "".join(streamed).strip() == honesty.SIGHT_LINE


def test_a_message_without_risky_words_is_not_held_or_changed():
    shown = []
    brain = seal(replies=["Canberra is the capital of Australia."])
    brain.respond("what is the capital of Australia?", on_text=shown.append)
    assert "".join(shown).strip() == "Canberra is the capital of Australia."


def test_the_prompt_forbids_claiming_to_watch_or_do_things():
    from core.prompt_builder import build_system_prompt
    for vision in (True, False):
        text = build_system_prompt({}, vision=vision)["content"]
        assert "never say you are watching, seeing or looking" in text


def test_did_you_see_anyone_is_answered_from_what_really_happened():
    brain = seal()
    assert "wasn't watching" in brain.respond("Did you see anyone?").text


# ------------------------------------------------------------------------------ garbled transcripts

@pytest.mark.parametrize("message", [
    "kya haal hai यूsत", "जो जो जो", "yes yes yes yes", "दिदे देवन यूस्त मकले पवान हसर",
])
def test_noise_is_garbled(message):
    assert looks_garbled(message)


@pytest.mark.parametrize("message", [
    "आप कैसे हैं", "मुझे कल सुबह सात बजे उठना है", "भारत की राजधानी क्या है", "kya haal hai", "what is the capital of France", "mujhe pizza chahiye",
    "सोनू निगम के गाने सुनाओ", "मेरा नाम दक्ष है और मैं जयपुर में रहता हूँ", "नमस्ते", "ok", "हाँ", "remind me to call mom at 5 pm",
])
def test_real_sentences_are_never_garbled(message):
    assert not looks_garbled(message)


def test_garbled_input_is_never_searched_or_chatted_about():
    brain = seal()
    brain.generator = lambda prompt: pytest.fail("chatted about noise")
    brain.searcher = lambda query: pytest.fail("searched the web for noise")
    from core.phrases import say
    assert brain.respond("दिदे देवन यूस्त मकले पवान हसर").text == say("not_caught_ask", "devanagari")
    assert brain.respond("yes yes yes yes").text == "Sorry, I didn't catch that. Can you say it again?"
    assert "Sorry, I didn't catch that. Can you say it again?" == say("not_caught_ask")


def test_whispers_own_doubt_is_a_reason_not_to_act():
    assert unsure_transcript(-1.6) and unsure_transcript(-1.0, 0.95) and not unsure_transcript(-0.4, 0.1) and not unsure_transcript(None, None)


def test_the_transcriber_reports_how_sure_it_was(monkeypatch):
    import sys
    import types

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            return [types.SimpleNamespace(text="hello", avg_logprob=-1.7, no_speech_prob=0.1)], types.SimpleNamespace(language="en")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    from voice.transcribe import WhisperTranscriber
    transcriber = WhisperTranscriber("small")
    assert transcriber.transcribe(np.zeros(16000, dtype=np.float32))[0] == "hello" and transcriber.last_confidence[0] == -1.7


def test_voice_drops_an_unsure_transcript_and_says_it_did_not_catch_it():
    from voice.session import VoiceSession
    from voice.speak import SpeechQueue

    class Transcriber:
        last_confidence = (-1.8, 0.1)

        def transcribe(self, audio):
            return "तो जो जो दिदे देवन यूस्त", "hi"

    class Speaker:
        name = "fake"

        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    speaker, shown = Speaker(), []
    session = VoiceSession(seal(), lambda: "audio", Transcriber(), SpeechQueue(speaker), show=shown.append, sleep=lambda s: None)
    inputs = iter(["", ""])

    def read(prompt):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    session.push_to_talk(read)
    session.speech.wait()
    assert session.last_unsure and "Sorry, I didn't catch that. Can you say it again?" in speaker.said


# ------------------------------------------------------------------------------ 4. watch mode

class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeStop:
    """Stands in for the Event: waiting just moves the fake clock on."""

    def __init__(self, clock):
        self.clock, self.flag = clock, False

    def is_set(self):
        return self.flag

    def wait(self, seconds=None):
        self.clock.now += seconds or 0

    def set(self):
        self.flag = True

    def clear(self):
        self.flag = False


class FakeStream:
    def __init__(self, script, clock):
        self.script, self.clock, self.closed, self.reads = list(script), clock, False, 0

    def read(self):
        self.reads += 1
        marker = self.script.pop(0) if self.script else 0
        return np.full((4, 4, 3), marker, dtype=np.uint8)

    def close(self):
        self.closed = True


class WatchFaces:
    """count() is cheap and reads the marker in the frame; faces() (embeddings) is what the arrival uses."""

    def __init__(self, embeddings=(ME,)):
        self.counts, self.embedding_calls, self.embeddings = 0, 0, list(embeddings)

    def count(self, frame):
        self.counts += 1
        return int(frame[0, 0, 0])

    def faces(self, frame):
        self.embedding_calls += 1
        return [Face((0, 0, 50, 50), self.embeddings[index % len(self.embeddings)]) for index in range(int(frame[0, 0, 0]))]


class FakeVision:
    def __init__(self, faces, store):
        self.faces, self.store, self.described, self.camera = faces, store, 0, None

    def find_faces(self, frame):
        return self.faces.faces(frame)

    def describe(self, *a, **k):
        self.described += 1
        raise AssertionError("the vision model must not be called while watching")


def make_watcher(script, tmp_path, *, people=None, seconds=20, per_second=3.0):
    clock = FakeClock()
    faces = WatchFaces()
    store = FaceStore(tmp_path / "faces")
    for name, vector in (people or {}).items():
        store.enroll(name, vector)
    vision = FakeVision(faces, store)
    stream = FakeStream(script, clock)
    vision.camera = type("Cam", (), {"open_stream": lambda self: stream})()
    watcher = Watcher(vision, monotonic=clock, sleep=lambda s: None, per_second=per_second)
    watcher._stop = FakeStop(clock)
    events, ended = [], []
    watcher.start = None  # not used: the loop is run directly, in this thread
    watcher.current = type("R", (), {})()
    from vision.watch import WatchReport
    watcher.current = WatchReport(started=clock.now, asked_seconds=seconds)
    return watcher, stream, faces, vision, events, ended, seconds


def run(watcher, stream, seconds, events, ended):
    watcher._run(stream, seconds, events.append, ended.append)


def test_someone_arriving_is_reported_once_after_a_steady_detection(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 5 + [1] * 10 + [0] * 6 + [0] * 100, tmp_path, seconds=10)
    run(watcher, stream, seconds, events, ended)
    assert len(events) == 1 and events[0].names == [None]  # someone not known
    assert ended[0].ended_by == "time" and len(ended[0].arrivals) == 1 and stream.closed


def test_a_single_flicker_is_not_a_person(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0, 0, 1, 0, 0, 0, 1, 0, 0] + [0] * 100, tmp_path, seconds=10)
    run(watcher, stream, seconds, events, ended)
    assert events == [] and ended[0].arrivals == []


def test_someone_who_leaves_and_comes_back_counts_twice(tmp_path):
    script = [1] * 6 + [0] * (ABSENT_AFTER + 2) + [1] * 6 + [0] * 100
    watcher, stream, faces, vision, events, ended, seconds = make_watcher(script, tmp_path, seconds=15)
    run(watcher, stream, seconds, events, ended)
    assert len(events) == 2


def test_someone_who_stays_is_one_arrival(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([1] * 100, tmp_path, seconds=10)
    run(watcher, stream, seconds, events, ended)
    assert len(events) == 1


def test_an_enrolled_face_is_named(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 3 + [1] * 10, tmp_path, people={"mom": MOM}, seconds=8)
    faces.embeddings = [MOM]
    run(watcher, stream, seconds, events, ended)
    assert events[0].names == ["mom"]


def test_only_the_cheap_detector_runs_every_time_and_embeddings_only_on_arrival(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 10 + [1] * 30 + [0] * 100, tmp_path, seconds=20)
    run(watcher, stream, seconds, events, ended)
    assert faces.counts > 20 and faces.embedding_calls == 1 and vision.described == 0


def test_it_checks_only_a_few_times_a_second(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 1000, tmp_path, seconds=10)
    run(watcher, stream, seconds, events, ended)
    assert 25 <= faces.counts <= 35  # about 3 a second for 10 seconds, not a loop that never rests


def test_the_time_limit_ends_the_watch_and_closes_the_camera(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 1000, tmp_path, seconds=5)
    run(watcher, stream, seconds, events, ended)
    assert ended[0].ended_by == "time" and 4.9 <= ended[0].seconds <= 5.5 and stream.closed and watcher.snapshot() is None


def test_stopping_ends_it_at_once_and_closes_the_camera(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 1000, tmp_path, seconds=600)
    original = stream.read

    def read():
        if stream.reads == 5:
            watcher._stop.flag = True
        return original()

    stream.read = read
    watcher.current.ended_by = "stopped"
    run(watcher, stream, seconds, events, ended)
    assert stream.closed and ended[0].seconds < 5


def test_an_error_while_watching_still_closes_the_camera(tmp_path):
    watcher, stream, faces, vision, events, ended, seconds = make_watcher([0] * 10, tmp_path, seconds=5)
    faces.count = lambda frame: 1 / 0
    run(watcher, stream, seconds, events, ended)
    assert stream.closed and ended[0].ended_by == "error"


# ---- in conversation, with a real watching thread and a fast fake camera

class LiveStream:
    """A camera whose picture can be changed from the test: 0 is an empty room, 1 is one person."""

    def __init__(self):
        self.marker, self.closed = 0, threading.Event()

    def read(self):
        time.sleep(0.005)
        return np.full((4, 4, 3), self.marker, dtype=np.uint8)

    def close(self):
        self.closed.set()


def watching_brain(tmp_path, stream=None, **options):
    brain = seal(**options)
    stream = stream or LiveStream()
    brain.vision._camera = type("Cam", (), {"open_stream": lambda self: stream, "capture": lambda self: np.zeros((8, 8, 3), np.uint8)})()
    brain.vision._faces = WatchFaces()
    brain.vision._store = FaceStore(tmp_path / "faces")
    brain.watch_flow.watcher.per_second = 100.0
    said = []
    brain.aside = lambda text, speak=True: said.append((text, speak))
    return brain, stream, said


def wait_for(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_watching_in_conversation_says_when_someone_comes_and_sums_up(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    statuses = []
    reply = brain.respond("watch for 1 second and tell me if someone comes", on_status=statuses.append)
    assert reply.text.startswith("Okay, I'll watch for 1 second") and "(Camera on: watching)" not in reply.text
    assert statuses == ["Camera on: watching"] and brain.watch_flow.active
    stream.marker = 1
    assert wait_for(lambda: any("Someone just came in." in text for text, _ in said))
    assert wait_for(lambda: not brain.watch_flow.active)
    assert stream.closed.is_set()
    assert ("Someone came by.", True) in said and ("Camera off.", False) in said


def test_nobody_came(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("watch for 1 second")
    assert wait_for(lambda: not brain.watch_flow.active)
    assert any(text.startswith("Nobody came in those 1 second") for text, _ in said)
    assert brain.respond("did you see anyone?").text.startswith("No. Nobody came in")


def test_a_known_face_is_named(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.vision.store.enroll("mom", embedding(0, 1, 0))
    brain.vision._faces.embeddings = [embedding(0, 1, 0)]
    brain.respond("watch the door")
    stream.marker = 1
    assert wait_for(lambda: any(text == "your mom is here." or "mom" in text and "here" in text for text, _ in said))
    brain.respond("stop watching")


def test_two_people_came_by(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("watch for 2 seconds")
    stream.marker = 1
    assert wait_for(lambda: len([1 for text, _ in said if "just came in" in text]) == 1)
    stream.marker = 0
    time.sleep(0.15)
    stream.marker = 1
    assert wait_for(lambda: len([1 for text, _ in said if "just came in" in text]) == 2)
    assert wait_for(lambda: not brain.watch_flow.active, 8)
    assert ("2 people came by.", True) in said


def test_camera_off_stops_the_watch_at_once_and_closes_the_camera(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("watch the door")
    assert brain.watch_flow.active
    reply = brain.respond("camera off").text
    assert reply.startswith("Okay, camera off, and I've stopped watching.") and not brain.watch_flow.active and stream.closed.is_set()
    assert brain.respond("what do you see?").text.startswith("The camera is off")


def test_stop_watching_says_how_it_went(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("nazar rakho")
    reply = brain.respond("stop watching").text
    assert reply.startswith("Okay, I've stopped watching.") and "Nobody came" in reply and not brain.watch_flow.active
    assert not any("Nobody came in those" in text for text, _ in said)  # said once, in the reply, not again by the thread
    assert brain.respond("stop watching").text == "I'm not watching right now."


def test_a_second_watch_while_watching_is_refused(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("watch the door")
    assert brain.respond("watch the door").text.startswith("I'm already watching")
    brain.respond("stop watching")


def test_what_do_you_see_while_watching_uses_the_open_camera(tmp_path):
    brain, stream, said = watching_brain(tmp_path, model=FakeModel("A person in a room."))
    brain.respond("watch the door")
    assert wait_for(lambda: brain.watch_flow.watcher.snapshot() is not None)
    assert "A person in a room." in brain.respond("what do you see?").text
    brain.respond("stop watching")


def test_the_vision_model_is_not_called_just_because_it_is_watching(tmp_path):
    model = FakeModel("A room.")
    brain, stream, said = watching_brain(tmp_path, model=model)
    brain.respond("watch for 1 second")
    stream.marker = 1
    assert wait_for(lambda: not brain.watch_flow.active)
    assert model.questions == []


def test_did_you_see_anyone_while_still_watching(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("watch the door")
    assert brain.respond("did you see anyone?").text == "Not yet. I'm still watching."
    stream.marker = 1
    assert wait_for(lambda: any("just came in" in text for text, _ in said))
    assert brain.respond("did you see anyone?").text.startswith("So far, yes.")
    brain.respond("stop watching")


def test_watching_needs_the_camera_to_be_on_and_allowed(tmp_path, monkeypatch):
    brain, stream, said = watching_brain(tmp_path)
    brain.vision.set_camera(False)
    assert brain.respond("watch the door").text.startswith("The camera is off") and not brain.watch_flow.active
    brain.vision.set_camera(True)
    monkeypatch.setenv("SEALOS_TOOL_PERMISSIONS", "camera=block")
    blocked, _, _ = watching_brain(tmp_path)
    assert "turned off" in blocked.respond("watch the door").text and not blocked.watch_flow.active


def test_a_camera_that_cannot_open_is_explained(tmp_path):
    from vision.camera import CameraUnavailable

    def fail():
        raise CameraUnavailable("busy", "I couldn't open camera 0.")

    brain, stream, said = watching_brain(tmp_path)
    brain.vision._camera = type("Cam", (), {"open_stream": lambda self: fail()})()
    assert "couldn't open camera 0" in brain.respond("watch the door").text and not brain.watch_flow.active


def test_quiet_hours_keep_the_watch_silent_but_not_forgotten(tmp_path):
    from datetime import datetime, timedelta, timezone
    from commands.time_tools import SystemClock
    night = datetime(2026, 11, 24, 23, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    brain, stream, said = watching_brain(tmp_path)
    brain.clock = SystemClock(None, now_provider=lambda: night)
    reply = brain.respond("watch for 1 second").text
    assert "quiet hours" in reply
    stream.marker = 1
    assert wait_for(lambda: not brain.watch_flow.active)
    assert [text for text, speak in said if speak] == []  # nothing said unasked
    assert brain.respond("did you see anyone?").text.startswith("Yes. Someone came by.")


def test_the_watch_limit_is_a_setting(tmp_path, monkeypatch):
    from core.config import ConfigurationError, load_settings
    assert load_settings().watch_max_minutes == 10
    monkeypatch.setenv("SEALOS_WATCH_MAX_MINUTES", "3")
    assert load_settings().watch_max_minutes == 3
    brain, stream, said = watching_brain(tmp_path)
    seen = []
    brain.watch_flow.watcher.start = lambda seconds, a, e: seen.append(seconds)
    brain.respond("watch for 60 minutes")
    brain.respond("nazar rakho")
    assert seen == [180, 180]  # asked for an hour, the limit is 3 minutes; no time given means the limit
    for bad in ("0", "999", "abc"):
        monkeypatch.setenv("SEALOS_WATCH_MAX_MINUTES", bad)
        with pytest.raises(ConfigurationError):
            load_settings()


def test_the_default_limit_is_ten_minutes_when_no_time_is_given(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    seen = []
    brain.watch_flow.watcher.start = lambda seconds, a, e: seen.append(seconds)
    brain.respond("watch the door")
    assert seen == [600]


def test_closing_seal_closes_the_camera(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.respond("watch the door")
    brain.watch_flow.close()
    assert stream.closed.is_set() and not brain.watch_flow.active


def test_the_text_app_prints_a_watch_event_on_its_own_line(capsys):
    import app
    app.print_aside("Someone just came in.")
    assert capsys.readouterr().out == "\n\nSeal: Someone just came in.\n\nYou: "
    app.print_aside("Camera off.", speak=False)
    assert "(Camera off.)" in capsys.readouterr().out


def test_voice_says_a_watch_event_but_only_shows_the_status():
    from voice.session import VoiceSession
    from voice.speak import SpeechQueue

    class Speaker:
        name = "fake"

        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    speaker, shown = Speaker(), []
    brain = seal()
    session = VoiceSession(brain, lambda: None, None, SpeechQueue(speaker), show=shown.append, sleep=lambda s: None)
    assert brain.aside == session.deliver_aside
    brain.aside("Someone just came in.", True)
    brain.aside("Camera off.", False)
    session.speech.wait()
    assert speaker.said == ["Someone just came in."] and any("Camera off." in str(line) for line in shown)


def test_the_owner_is_greeted_properly_whether_or_not_seal_knows_their_name(tmp_path):
    brain, stream, said = watching_brain(tmp_path)
    brain.vision.store.enroll(OWNER, ME)
    brain.vision._faces.embeddings = [ME]
    brain.respond("watch for 1 second")
    stream.marker = 1
    assert wait_for(lambda: not brain.watch_flow.active)
    spoken = [text for text, speak in said if speak]
    assert "You're here." in spoken and "You came by." in spoken and not any("you is" in text for text in spoken)
    brain._owner_name = lambda: "Daksh"
    brain.watch_flow.watcher.last.arrivals[0].names = [OWNER]
    assert brain.watch_flow.report() == "Yes. Daksh came by."
