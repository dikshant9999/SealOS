"""The microphone and Seal's own voice: it is muted while Seal speaks, and a reminder never talks over you."""

import queue
import threading
import time

import pytest

np = pytest.importorskip("numpy")

from voice import session as session_module  # noqa: E402
from voice.listen import FRAME_SECONDS, SAMPLE_RATE, ListenSettings, Microphone, record_utterance  # noqa: E402
from voice.session import VoiceSession  # noqa: E402
from voice.speak import SpeechQueue  # noqa: E402

FRAME = int(SAMPLE_RATE * FRAME_SECONDS)


class FakeMic:
    def __init__(self, log):
        self.log, self.user_speaking = log, False

    def mute(self):
        self.log.append("mute")

    def unmute(self):
        self.log.append("unmute")


class FakeSpeaker:
    name = "fake"

    def __init__(self, log):
        self.log, self.said = log, []

    def say(self, text):
        self.log.append(f"say:{text}")
        self.said.append(text)


class FakeFlow:
    @staticmethod
    def after_fire(reminders):
        pass


class FakeBrain:
    spoken = False
    reminder_flow = FakeFlow

    def reminder_text(self, reminder):
        return "Reminder: stand up."

    def respond(self, message, on_text=None, on_status=None):
        from core.brain import ChatResult
        on_text("Hello there.")
        return ChatResult("Hello there.", streamed=True)


class Reminder:
    id = "x"


def make_session(log, sleep=lambda seconds: None):
    speaker = FakeSpeaker(log)
    session = VoiceSession(FakeBrain(), lambda: None, None, SpeechQueue(speaker), show=lambda text: None, mic=FakeMic(log), sleep=sleep)
    return session, speaker


def loud(frames=20):
    return [np.full(FRAME, 0.2, dtype=np.float32) for _ in range(frames)]


def quiet(frames=40):
    return [np.zeros(FRAME, dtype=np.float32) + 0.001 for _ in range(frames)]


# ------------------------------------------------------------------------------ the microphone

def test_record_utterance_reports_when_speech_starts_and_ends():
    events = []
    audio = record_utterance(iter(quiet(12) + loud(20) + quiet(60)), ListenSettings(), on_speech=events.append)
    assert audio is not None and events == [True, False]


def test_record_utterance_reports_the_end_even_when_nobody_spoke():
    events = []
    assert record_utterance(iter(quiet(400)), ListenSettings(start_timeout=1), on_speech=events.append) is None
    assert events == [False]


def bare_microphone():
    mic = Microphone.__new__(Microphone)
    mic._queue, mic._muted, mic.user_speaking = queue.Queue(), threading.Event(), False
    return mic


def test_frames_are_thrown_away_while_muted_and_kept_afterwards():
    mic = bare_microphone()
    mic._on_audio(np.ones((FRAME, 1), dtype=np.float32), FRAME, None, None)
    assert mic._queue.qsize() == 1
    mic.mute()
    assert mic._queue.qsize() == 0  # what was captured just before is dropped too
    mic._on_audio(np.ones((FRAME, 1), dtype=np.float32), FRAME, None, None)
    assert mic._queue.qsize() == 0  # Seal's own voice
    mic.unmute()
    mic._on_audio(np.ones((FRAME, 1), dtype=np.float32), FRAME, None, None)
    assert mic._queue.qsize() == 1


def test_unmuting_discards_what_was_captured_meanwhile():
    mic = bare_microphone()
    mic._queue.put(np.ones(FRAME, dtype=np.float32))
    mic.unmute()
    assert mic._queue.qsize() == 0


def test_user_speaking_follows_the_recording():
    mic = bare_microphone()
    seen = []
    mic.frames = lambda: iter(quiet(12) + loud(20) + quiet(60))
    real = mic._set_speaking
    mic._set_speaking = lambda value: (seen.append(value), real(value))
    mic.listen()
    assert seen == [True, False] and mic.user_speaking is False


# ------------------------------------------------------------------------------ muting while Seal speaks

def test_a_spoken_line_is_said_with_the_microphone_muted():
    log = []
    session, _ = make_session(log)
    session.say("Hello")
    assert log == ["mute", "say:Hello", "unmute"]


def test_a_reply_ends_with_a_muted_wait_before_listening_again():
    log = []
    session, speaker = make_session(log)
    session.answer("hi")
    assert speaker.said == ["Hello there."]
    assert log[-1] == "unmute" and log.count("mute") == log.count("unmute") == 1


def test_nested_speech_unmutes_once_at_the_end():
    log = []
    session, _ = make_session(log)
    with session._muted():
        with session._muted():
            pass
        assert "unmute" not in log
    assert log == ["mute", "unmute"]


def test_a_reminder_is_spoken_with_the_microphone_muted_and_its_audio_discarded():
    log = []
    session, speaker = make_session(log)
    session.deliver_reminder(Reminder())
    assert speaker.said == ["Reminder: stand up."]
    assert log == ["mute", "say:Reminder: stand up.", "unmute"]  # unmute() drains whatever was heard meanwhile


def test_the_microphone_stays_muted_for_a_moment_after_the_voice_stops():
    naps = []
    session, _ = make_session([], sleep=naps.append)
    session.say("Hello")
    assert session_module.SPEECH_TAIL_SECONDS in naps


# ------------------------------------------------------------------------------ a reminder never talks over you

def test_a_reminder_waits_until_you_have_finished_speaking():
    log = []
    session, speaker = make_session(log, sleep=lambda seconds: time.sleep(0.01))
    session.mic.user_speaking = True
    thread = threading.Thread(target=session.deliver_reminder, args=(Reminder(),))
    thread.start()
    time.sleep(0.15)
    assert speaker.said == [] and log == []  # you are mid-sentence: nothing is said and the microphone is not touched
    session.mic.user_speaking = False
    thread.join(5)
    assert speaker.said == ["Reminder: stand up."]


def test_a_reminder_does_not_wait_for_ever(monkeypatch):
    log = []
    session, speaker = make_session(log)
    session.mic.user_speaking = True  # never clears
    monkeypatch.setattr(session_module, "REMINDER_PATIENCE_SECONDS", 0.5)
    session.deliver_reminder(Reminder())
    assert speaker.said == ["Reminder: stand up."]


def test_a_reminder_waits_for_an_answer_in_progress():
    log = []
    session, speaker = make_session(log)
    session._turn.acquire()  # an answer is being worked out on the main thread
    thread = threading.Thread(target=session.deliver_reminder, args=(Reminder(),))
    thread.start()
    time.sleep(0.15)
    assert speaker.said == []
    session._turn.release()
    thread.join(5)
    assert speaker.said == ["Reminder: stand up."]


def test_without_a_microphone_everything_still_works():
    speaker = FakeSpeaker([])
    session = VoiceSession(FakeBrain(), lambda: None, None, SpeechQueue(speaker), show=lambda t: None)
    session.say("Hello")
    session.deliver_reminder(Reminder())
    assert speaker.said == ["Hello", "Reminder: stand up."]
