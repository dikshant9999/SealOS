"""Phase 5: voice on the laptop. Microphone, Whisper and the voices are replaced by fakes."""

from pathlib import Path

import pytest

import app
from core.brain import ChatResult
from core.config import ConfigurationError, DEFAULT_WAKE_PHRASES, load_settings, read_config_file
from voice.session import VoiceSession
from voice.speak import SpeechQueue, VoiceUnavailable, make_speaker
from voice.text import SpeechSplitter, language_of, speakable
from voice.wake import greeting_for, match_wake_phrase


# Turning a streamed reply into sentences to speak

def test_sentences_come_out_as_they_complete():
    splitter = SpeechSplitter()
    assert splitter.feed("Good evening, sir. The ti") == ["Good evening, sir."]
    assert splitter.feed("me is 8 PM! Anything") == ["The time is 8 PM!"]
    assert splitter.finish() == ["Anything"]


def test_hindi_full_stop_ends_a_sentence():
    splitter = SpeechSplitter()
    assert splitter.feed("नमस्ते सर" + chr(0x0964) + " आप कैसे हैं?\n") == ["नमस्ते सर" + chr(0x0964), "आप कैसे हैं?"]


def test_very_long_sentences_are_split_at_a_comma():
    splitter = SpeechSplitter()
    long = "word " * 50 + ", and then " + "more " * 5
    spoken = splitter.feed(long)
    assert len(spoken) == 1 and spoken[0].endswith(",")


def test_links_and_markdown_are_not_read_aloud():
    assert speakable("**Note:** see https://example.com for - details") == "Note: see for - details"
    assert speakable("- first\n2. second") == "first second"


@pytest.mark.parametrize("text, language", [("Hello there", "en"), ("आप कैसे हैं", "hi"), ("Haan bhai, kya haal hai", "en"),
                                            ("", "en")])
def test_the_voice_follows_the_script(text, language):
    assert language_of(text) == language


# Listening

np = pytest.importorskip("numpy")
from voice.listen import FRAME_SECONDS, ListenSettings, record_utterance  # noqa: E402

FRAME = int(16000 * FRAME_SECONDS)


def quiet(seconds):
    return [np.zeros(FRAME, dtype=np.float32) + 0.001 for _ in range(int(seconds / FRAME_SECONDS))]


def loud(seconds):
    return [np.full(FRAME, 0.2, dtype=np.float32) for _ in range(int(seconds / FRAME_SECONDS))]


def test_recording_stops_when_the_speaker_goes_quiet():
    audio = record_utterance(quiet(0.5) + loud(1.0) + quiet(2.0) + loud(1.0))
    assert audio is not None
    seconds = len(audio) / 16000
    assert 1.8 < seconds < 2.4  # a little before the speech, the speech, then the 0.9 s of quiet


def test_nothing_said_gives_none():
    assert record_utterance(quiet(10)) is None


def test_a_click_is_not_speech():
    assert record_utterance(quiet(0.5) + loud(0.09) + quiet(2)) is None


def noise(seconds, value=0.03):
    return [np.full(FRAME, value, dtype=np.float32) for _ in range(int(seconds / FRAME_SECONDS))]


def test_recording_stops_in_a_noisy_room_even_if_the_microphone_starts_silent():
    # A fan louder than the minimum speech level, after a few silent frames from the microphone starting up.
    frames = quiet(0.1) + noise(0.5) + loud(1.0) + noise(3.0) + loud(1.0)
    audio = record_utterance(frames)
    assert audio is not None
    assert len(audio) / 16000 < 3.0  # stopped in the fan noise, not at the next speech or the 30 s limit


def test_long_speech_is_cut_at_the_limit():
    audio = record_utterance(quiet(0.3) + loud(5), ListenSettings(max_seconds=2))
    assert len(audio) / 16000 <= 2.1


# Wake phrases

@pytest.mark.parametrize("heard, phrase, rest", [
    ("Hey Seal.", "hey seal", ""),
    ("hey seel, what's the time?", "hey seal", "whats the time"),
    ("Wake up, Seal!", "wake up seal", ""),
    ("Seal, wake up.", "seal wake up", ""),
    ("I'm home, Seal.", "i'm home seal", ""),
    ("I am home Seal", "i'm home seal", ""),
    ("Daddy's home, Cecil!", "daddy's home seal", ""),
])
def test_wake_phrases_are_recognised(heard, phrase, rest):
    assert match_wake_phrase(heard, DEFAULT_WAKE_PHRASES) == (phrase, rest)


@pytest.mark.parametrize("heard", ["I went home early", "the seal at the zoo", "hey there", ""])
def test_other_talk_does_not_wake_seal(heard):
    assert match_wake_phrase(heard, DEFAULT_WAKE_PHRASES) is None


def test_home_phrases_get_a_welcome_and_others_a_short_answer():
    first = lambda options: options[0]
    assert greeting_for("i'm home seal", 20, first) == "Good evening, sir. Welcome home."
    assert greeting_for("daddy's home seal", 2, first) == "Welcome home, sir. It's rather late."
    assert greeting_for("hey seal", 20, first) == "Yes, sir?"


# The voice session, with fakes

class FakeBrain:
    def __init__(self, answer="Good evening, sir. It is eight o'clock."):
        self.answer, self.messages = answer, []

    def respond(self, message, on_text=None, on_status=None):
        self.messages.append(message)
        for piece in (self.answer[:10], self.answer[10:]):
            on_text(piece)
        return ChatResult(self.answer, streamed=True)


class FakeTranscriber:
    def __init__(self, *texts):
        self.texts = list(texts)

    def transcribe(self, audio):
        return self.texts.pop(0), "en"


class FakeSpeaker:
    name = "fake"

    def __init__(self):
        self.spoken = []

    def say(self, text):
        self.spoken.append(text)


def session(brain, transcriber, speaker, heard=("audio",)):
    sounds = list(heard)
    shown = []
    speech = SpeechQueue(speaker) if speaker else None
    return VoiceSession(brain, lambda: sounds.pop(0) if sounds else None, transcriber, speech, show=shown.append), shown


def test_push_to_talk_hears_answers_and_speaks_sentence_by_sentence():
    brain, speaker = FakeBrain(), FakeSpeaker()
    voice, shown = session(brain, FakeTranscriber("what time is it"), speaker)
    typed = iter(["", "quit"])
    assert voice.push_to_talk(read=lambda _prompt: next(typed)) == 0
    assert brain.messages == ["what time is it"]
    assert "You said: what time is it" in shown
    assert speaker.spoken == ["Good evening, sir.", "It is eight o'clock.", "Goodbye, sir."]


def test_typing_still_works_in_voice_mode():
    brain = FakeBrain()
    voice, _shown = session(brain, FakeTranscriber(), FakeSpeaker())
    typed = iter(["hello", "exit"])
    voice.push_to_talk(read=lambda _prompt: next(typed))
    assert brain.messages == ["hello"]


def test_silence_is_not_sent_to_the_brain():
    brain = FakeBrain()
    voice, shown = session(brain, FakeTranscriber(), FakeSpeaker(), heard=(None,))
    typed = iter(["", "quit"])
    voice.push_to_talk(read=lambda _prompt: next(typed))
    assert brain.messages == [] and "\n(I didn't catch that.)" in shown


def test_saying_goodbye_ends_voice_mode():
    brain = FakeBrain()
    voice, _shown = session(brain, FakeTranscriber("Goodbye, Seal."), FakeSpeaker())
    assert voice.push_to_talk(read=lambda _prompt: "") == 0
    assert brain.messages == []


def test_hands_free_waits_for_a_wake_phrase_then_listens():
    brain, speaker = FakeBrain("Sure."), FakeSpeaker()
    voice, _shown = session(brain, FakeTranscriber("set a timer for five minutes"), speaker)
    wake = FakeTranscriber("just chatting with a friend", "I'm home, Seal", "hey seal what is two plus two", "hey seal, goodbye seal")
    sounds = iter(["a", "b", "c", "d"])
    voice.clock = type("Clock", (), {"now": staticmethod(lambda: type("T", (), {"hour": 20})())})()
    assert voice.hands_free(wake, DEFAULT_WAKE_PHRASES, lambda: next(sounds)) == 0
    assert brain.messages == ["set a timer for five minutes", "what is two plus two"]
    assert speaker.spoken[0] in {"Good evening, sir. Welcome home.", "Welcome back, sir. How was the day?"}


def test_text_only_when_there_is_no_voice():
    brain = FakeBrain()
    voice, shown = session(brain, FakeTranscriber("hi"), None)
    typed = iter(["", "quit"])
    voice.push_to_talk(read=lambda _prompt: next(typed))
    assert brain.messages == ["hi"]


# Choosing a voice engine and settings

def test_voice_off_means_no_speaker(isolated_sealos):
    assert make_speaker(load_settings(environ={"SEALOS_VOICE_ENGINE": "off"})) is None


def test_a_missing_engine_says_what_to_install(isolated_sealos, tmp_path):
    with pytest.raises(VoiceUnavailable, match="voice.download kokoro"):
        make_speaker(load_settings(environ={"SEALOS_VOICE_ENGINE": "kokoro", "SEALOS_VOICE_DIR": str(tmp_path)}))


def test_voice_settings_are_checked():
    settings = load_settings(environ={"SEALOS_VOICE_SPEED": "1.2", "SEALOS_VOICE_ENGLISH": "bm_fable",
                                      "SEALOS_WAKE_PHRASES": "Hey Seal, Jarvis wake up", "SEALOS_SPEECH_LANGUAGE": "hi"})
    assert settings.voice_speed == 1.2 and settings.voice_english == "bm_fable" and settings.speech_language == "hi"
    assert settings.wake_phrases == ("hey seal", "jarvis wake up")
    assert load_settings(environ={}).wake_phrases == DEFAULT_WAKE_PHRASES
    for name, value in [("SEALOS_VOICE_SPEED", "5"), ("SEALOS_VOICE_ENGINE", "alexa"), ("SEALOS_WAKE_PHRASES", "seal"),
                        ("SEALOS_VOICE_HINDI", "../../evil"), ("SEALOS_SPEECH_DEVICE", "tpu")]:
        with pytest.raises(ConfigurationError):
            load_settings(environ={name: value})


def test_wake_phrases_can_be_a_list_in_the_settings_file(tmp_path):
    path = tmp_path / "sealos.toml"
    path.write_text('wake_phrases = ["hey seal", "seal wake up"]\nvoice_engine = "piper"\n', encoding="utf-8")
    assert read_config_file(path) == {"SEALOS_WAKE_PHRASES": "hey seal, seal wake up", "SEALOS_VOICE_ENGINE": "piper"}


def test_unknown_command_line_options_show_the_usage(capsys):
    assert app.main(["--fly"]) == 2
    assert app.main(["--hands-free"]) == 2
    assert "--voice" in capsys.readouterr().out
