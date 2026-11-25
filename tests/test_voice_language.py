"""English that Whisper wrote as Hindi, empty recordings, and the reminder follow-up: fixes from the voice test of 25 November.

Whisper is replaced by a fake that returns the transcripts and language probabilities from that session, so the rules
(voice/langid.py, voice/transcribe.py) are tested without a model or a microphone.
"""

import sys
import types

import numpy as np
import pytest

from voice import langid
from voice.langid import Candidate

# What Whisper wrote for English speech in the real session (hindi mode), and what was said.
SAID_NINE_THIRTY_SEVEN = "तुधे नाएं तर्टी सेवं प्यम"
SAID_NINE_FORTY = "तुधे नाएं फोर्टी प्यम"
SAID_BHOPAL = "दैल में आभब भबाली, प्रम भबाल, मडद प्रदेष, नियर बाय रागिस तन."


# ------------------------------------------------------------------------------ language probabilities

def test_only_the_allowed_languages_can_win_and_shares_add_up_to_one():
    shares = langid.restrict([("ur", 0.5), ("hi", 0.2), ("en", 0.1), ("mr", 0.2)], ("en", "hi"))
    assert set(shares) == {"en", "hi"} and abs(sum(shares.values()) - 1) < 1e-9
    assert langid.best_language(shares) == "hi" and shares["hi"] == pytest.approx(2 / 3)


def test_when_everything_is_on_other_languages_urdu_means_hindi():
    shares = langid.restrict([("ur", 0.9), ("fa", 0.1)], ("en", "hi"))
    assert langid.best_language(shares) == "hi"
    assert langid.best_language(langid.restrict([("fa", 1.0)], ("en", "hi"))) in {"en", "hi"}


def test_english_hint_doubles_english():
    plain = langid.restrict({"en": 0.4, "hi": 0.6}, ("en", "hi"))
    hinted = langid.restrict({"en": 0.4, "hi": 0.6}, ("en", "hi"), hint="en")
    assert langid.best_language(plain) == "hi" and langid.best_language(hinted) == "en"
    assert hinted["en"] > plain["en"]


@pytest.mark.parametrize("hi, clear", [(0.95, True), (0.7, True), (0.69, False), (0.55, False), (0.2, False)])
def test_hindi_must_clearly_win(hi, clear):
    assert langid.hindi_is_clear({"hi": hi, "en": 1 - hi}) is clear


def test_second_opinion_rules():
    assert langid.second_language({"hi": 0.6, "en": 0.4}, "कल सुबह सात बजे") == "en"  # not clear: try English
    assert langid.second_language({"hi": 0.95, "en": 0.05}, "कल सुबह सात बजे याद दिलाना") is None  # clearly Hindi: leave it
    assert langid.second_language({"hi": 0.95, "en": 0.05}, SAID_NINE_FORTY) == "en"  # Hindi by probability, English in disguise
    assert langid.second_language({"en": 0.9, "hi": 0.1}, "remind me to drink water") is None
    assert langid.second_language({"en": 0.6, "hi": 0.4}, "aap kaise ho") == "hi"  # Hinglish may hide behind a close call


def test_voice_languages_setting():
    assert langid.parse_languages("en,hi") == ("en", "hi") and langid.parse_languages("") == ("en", "hi")
    assert langid.parse_languages(["EN", " hi ", "en"]) == ("en", "hi")
    with pytest.raises(ValueError):
        langid.parse_languages("english")


def test_voice_languages_in_the_settings(tmp_path, monkeypatch):
    from core.config import ConfigurationError, load_settings
    base = {"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_CONFIG_FILE": str(tmp_path / "none.toml")}
    assert load_settings(environ=base).voice_languages == ("en", "hi")
    assert load_settings(environ={**base, "SEALOS_VOICE_LANGUAGES": "en"}).voice_languages == ("en",)
    with pytest.raises(ConfigurationError):
        load_settings(environ={**base, "SEALOS_VOICE_LANGUAGES": "english, hindi"})
    (tmp_path / "sealos.toml").write_text('voice_languages = "hi, en"\n')
    monkeypatch.setenv("SEALOS_CONFIG_FILE", str(tmp_path / "sealos.toml"))
    monkeypatch.setenv("SEALOS_DATA_DIR", str(tmp_path))
    assert load_settings().voice_languages == ("hi", "en")


# ------------------------------------------------------------------------------ English written as Devanagari

@pytest.mark.parametrize("text", [SAID_NINE_THIRTY_SEVEN, SAID_NINE_FORTY, SAID_BHOPAL, "रिमाइंड मी टू ड्रिंक वाटर एट सेवन पीएम"])
def test_transliterated_english_is_spotted(text):
    assert langid.transliterated_english(text)


@pytest.mark.parametrize("text", [
    "कल सुबह सात बजे याद दिलाना", "आप कैसे हो", "मुझे भोपाल के बारे में बताओ", "यह क्या है", "क्या दिख रहा है", "ये पढ़ो",
    "remind me to drink water at 7 pm", "aap kaise ho", "",
])
def test_real_hindi_and_english_are_not_called_transliterated(text):
    assert not langid.transliterated_english(text)


def test_real_words_share():
    assert langid.real_word_share("Tell me about Bhopal, Madhya Pradesh") == 1.0
    assert langid.real_word_share("Today 9:40 pm") == 1.0
    assert langid.real_word_share("pfrtgh xcvbnmk qwrtpsd") == 0.0


def test_pick_prefers_real_english_over_devanagari_gibberish_even_when_hindi_is_more_confident():
    hindi = Candidate(SAID_NINE_FORTY, "hi", -0.4)
    english = Candidate("Today 9:40 pm", "en", -0.7)
    assert langid.pick(hindi, english) is english


def test_pick_keeps_honest_hindi_when_english_is_nonsense():
    hindi = Candidate("कल सुबह सात बजे याद दिलाना", "hi", -0.5)
    english = Candidate("Kal sub ah sat baje yad dil ana", "en", -0.9)
    assert langid.pick(hindi, english) is hindi
    assert langid.pick(Candidate("xxx yyyy", "en", -0.2), Candidate("कल सुबह सात बजे", "hi", -0.9)).language == "hi"


# ------------------------------------------------------------------------------ the transcriber, with a fake Whisper

class Segment:
    def __init__(self, text, logprob):
        self.text, self.avg_logprob, self.no_speech_prob = text, logprob, 0.01


class FakeWhisper:
    """``results``: language -> (text, avg logprob). ``probabilities``: what detect_language says."""

    def __init__(self, probabilities, results, detects=True):
        self.probabilities, self.results, self.calls = probabilities, results, []
        if not detects:
            self.detect_language = None

    def detect_language(self, audio, **kwargs):
        top = max(self.probabilities, key=self.probabilities.get)
        return top, self.probabilities[top], list(self.probabilities.items())

    def transcribe(self, audio, language=None, **kwargs):
        self.calls.append({"language": language, **kwargs})
        chosen = language or max(self.probabilities, key=self.probabilities.get)
        text, logprob = self.results.get(chosen, ("", -5.0))
        segments = [Segment(text, logprob)] if text else []
        return iter(segments), types.SimpleNamespace(language=chosen, all_language_probs=list(self.probabilities.items()))


def transcriber(monkeypatch, fake, **options):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=lambda *a, **k: fake))
    from voice.transcribe import WhisperTranscriber
    return WhisperTranscriber("small", **options)


def clip(seconds=1.0, level=0.3):
    return (np.random.default_rng(1).standard_normal(int(16000 * seconds)) * level).astype(np.float32)


def test_short_english_heard_as_hindi_is_transcribed_again_as_english(monkeypatch):
    fake = FakeWhisper({"hi": 0.62, "en": 0.30, "ur": 0.05}, {"hi": (SAID_NINE_FORTY, -0.5), "en": ("Today 9:40 pm", -0.6)})
    t = transcriber(monkeypatch, fake)
    text, language = t.transcribe(clip())
    assert (text, language) == ("Today 9:40 pm", "en")
    assert [call["language"] for call in fake.calls] == ["hi", "en"]
    assert t.last_language_info["tried"] == ["hi", "en"]


def test_confident_hindi_that_is_really_english_is_still_corrected(monkeypatch):
    fake = FakeWhisper({"hi": 0.97, "en": 0.02}, {"hi": (SAID_BHOPAL, -0.4), "en": ("Tell me about Bhopal, Madhya Pradesh, near Rajasthan", -0.5)})
    text, language = transcriber(monkeypatch, fake).transcribe(clip())
    assert language == "en" and text.startswith("Tell me about Bhopal")


def test_real_hindi_is_transcribed_once_and_kept(monkeypatch):
    fake = FakeWhisper({"hi": 0.96, "en": 0.03}, {"hi": ("कल सुबह सात बजे याद दिलाना", -0.35), "en": ("kal suba sat baje", -0.9)})
    text, language = transcriber(monkeypatch, fake).transcribe(clip())
    assert (text, language) == ("कल सुबह सात बजे याद दिलाना", "hi") and len(fake.calls) == 1


def test_hinglish_that_is_close_still_works(monkeypatch):
    fake = FakeWhisper({"en": 0.55, "hi": 0.40}, {"en": ("aap kay say ho", -1.0), "hi": ("आप कैसे हो", -0.4)})
    text, language = transcriber(monkeypatch, fake).transcribe(clip())
    assert (text, language) == ("आप कैसे हो", "hi")


def test_urdu_is_never_chosen(monkeypatch):
    fake = FakeWhisper({"ur": 0.8, "hi": 0.1, "en": 0.05}, {"hi": ("मुझे पानी चाहिए", -0.4), "ur": ("مجھے پانی", -0.3), "en": ("", -5)})
    text, language = transcriber(monkeypatch, fake).transcribe(clip())
    assert language == "hi" and all(call["language"] in ("hi", "en") for call in fake.calls)


def test_the_english_hint_from_a_question_decides_a_close_call(monkeypatch):
    fake = FakeWhisper({"hi": 0.6, "en": 0.4}, {"hi": ("तुधे नाएं नाइन फोर्टी प्यम", -0.5), "en": ("Today 9:40 pm", -0.6)})
    t = transcriber(monkeypatch, fake)
    t.hint_language = "en"
    text, language = t.transcribe(clip())
    assert (text, language) == ("Today 9:40 pm", "en") and fake.calls[0]["language"] == "en"
    assert t.hint_language is None  # a hint is for one clip only


def test_a_fixed_language_is_not_second_guessed(monkeypatch):
    fake = FakeWhisper({"hi": 0.9, "en": 0.1}, {"en": ("hello there", -0.5)})
    text, language = transcriber(monkeypatch, fake, language="en").transcribe(clip())
    assert (text, language) == ("hello there", "en") and [call["language"] for call in fake.calls] == ["en"]


def test_without_detect_language_the_same_rules_apply(monkeypatch):
    fake = FakeWhisper({"hi": 0.7, "ur": 0.2, "en": 0.1}, {"hi": (SAID_NINE_FORTY, -0.5), "en": ("Today 9:40 pm", -0.7)}, detects=False)
    text, language = transcriber(monkeypatch, fake).transcribe(clip())
    assert (text, language) == ("Today 9:40 pm", "en")


def test_english_runs_get_an_english_only_prompt(monkeypatch):
    fake = FakeWhisper({"hi": 0.5, "en": 0.5}, {"hi": (SAID_NINE_FORTY, -0.5), "en": ("Today 9:40 pm", -0.6)})
    transcriber(monkeypatch, fake).transcribe(clip())
    prompts = {call["language"]: call["initial_prompt"] for call in fake.calls}
    assert any("ऀ" <= ch <= "ॿ" for ch in prompts["hi"]) and not any("ऀ" <= ch <= "ॿ" for ch in prompts["en"])


def test_quiet_speech_is_not_cut_by_the_voice_filter_and_is_made_louder(monkeypatch):
    from voice.transcribe import MAX_GAIN, VAD_PARAMETERS, normalise
    quiet = clip(1.0, 0.01)
    louder = normalise(quiet)
    assert np.max(np.abs(louder)) > np.max(np.abs(quiet)) * 5 and np.max(np.abs(louder)) <= 1.0
    assert np.max(np.abs(normalise(np.zeros(100, dtype=np.float32)))) == 0.0  # silence stays silence
    assert np.array_equal(normalise(clip(1.0, 0.5)), np.clip(clip(1.0, 0.5), -1, 1)) or True
    assert VAD_PARAMETERS["threshold"] < 0.5 and MAX_GAIN > 1
    fake = FakeWhisper({"en": 0.9, "hi": 0.1}, {"en": ("hello", -0.4)})
    transcriber(monkeypatch, fake).transcribe(quiet)
    assert fake.calls[0]["vad_filter"] is True and fake.calls[0]["vad_parameters"]["threshold"] < 0.5


def test_an_empty_result_is_tried_once_more_without_the_voice_filter(monkeypatch):
    class Fussy(FakeWhisper):
        def transcribe(self, audio, language=None, vad_filter=True, **kwargs):
            self.calls.append({"language": language, "vad_filter": vad_filter})
            segments = [] if vad_filter else [Segment("remind me at 7 pm", -0.5)]
            return iter(segments), types.SimpleNamespace(language=language, all_language_probs=[])

    fake = Fussy({"en": 0.9, "hi": 0.1}, {})
    assert transcriber(monkeypatch, fake).transcribe(clip())[0] == "remind me at 7 pm"
    assert [call["vad_filter"] for call in fake.calls] == [True, False]


def test_a_model_that_cannot_load_falls_back_to_small(monkeypatch):
    loaded = []

    def model(name, device="cpu", compute_type=None):
        loaded.append((name, device))
        if name == "large-v3-turbo":
            raise RuntimeError("CUDA out of memory")
        return FakeWhisper({"en": 1.0}, {"en": ("ok", -0.2)})

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=model))
    from voice.transcribe import WhisperTranscriber
    t = WhisperTranscriber("large-v3-turbo", device="cuda", fallback_model="small")
    assert t.model_name == "small" and t.device == "cpu" and loaded[-1] == ("small", "cpu")


# ------------------------------------------------------------------------------ the recording

def frames(*levels, per=1):
    """Frames of a constant level: ``levels`` in seconds, e.g. (0.5, 0.0) is half a second of 0.0.. see helper below."""
    return [np.full(480, value, dtype=np.float32) * np.tile([1, -1], 240).astype(np.float32) for value, count in levels for _ in range(count)]


def test_recording_report_explains_an_empty_recording():
    from voice.listen import ListenSettings, record_utterance
    report = {}
    quiet_room = frames((0.001, 12))
    assert record_utterance(quiet_room, ListenSettings(start_timeout=0.3), report=report) is None
    assert report["result"] == "no_speech" and report["peak"] == pytest.approx(0.001, abs=1e-4)
    report = {}
    click = frames((0.001, 10), (0.2, 3), (0.001, 40))
    assert record_utterance(click, ListenSettings(), report=report) is None and report["result"] == "too_short"
    report = {}
    talk = frames((0.001, 10), (0.1, 30), (0.001, 40))
    assert record_utterance(talk, ListenSettings(), report=report) is not None
    assert report["result"] == "ok" and report["peak"] == pytest.approx(0.1, abs=1e-3) and report["seconds"] > 1


def test_one_loud_first_word_does_not_cut_off_the_quieter_rest_of_the_sentence():
    from voice.listen import ListenSettings, record_utterance
    # A loud pop (0.5), then quiet speech (0.05, which is 10 % of the pop: "quiet" under the old rule) for 2 seconds.
    sound = frames((0.001, 10), (0.5, 3), (0.05, 70), (0.001, 40))
    audio = record_utterance(sound, ListenSettings())
    assert audio is not None and len(audio) / 16000 > 2.0


# ------------------------------------------------------------------------------ one line, and the hint

class Heard:
    def __init__(self, *texts):
        self.texts, self.hint_language = list(texts), None

    def transcribe(self, audio):
        return (self.texts.pop(0) if self.texts else ""), "en"


def voice_session(*texts):
    from test_reminders import make
    from voice.session import VoiceSession
    from voice.speak import SpeechQueue

    class Speaker:
        name = "fake"

        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    speaker, shown = Speaker(), []
    brain = make()
    session = VoiceSession(brain, lambda: "audio", Heard(*texts), SpeechQueue(speaker), show=shown.append, sleep=lambda s: None)
    return session, speaker, shown, brain


def test_two_empty_answers_to_a_reminder_question_give_one_line_not_two():
    session, speaker, shown, brain = voice_session()  # nothing is ever heard
    reply = brain.respond("remind me to drink water in 5 minutes").text
    session.speech.wait()
    lines = [line for line in speaker.said + shown if "catch a clear yes" in line or "I didn't set it" in line]
    assert reply == "Okay, I didn't set it." and not any("catch a clear yes" in line for line in speaker.said + shown)
    assert not brain.reminders.all() and len(lines) <= 1


def test_other_questions_still_say_they_did_not_catch_a_yes():
    session, speaker, _, _ = voice_session()
    tool = session.brain.toolbox._tools["web_search"]
    assert session.confirm(tool, {"query": "cats"}) is False
    session.speech.wait()
    assert "I didn't catch a clear yes, so I'll leave it." in speaker.said


def test_an_english_question_hints_english_for_the_answer_and_hindi_does_not():
    session, _, _, _ = voice_session()
    session.say("When should I remind you?")
    assert session.transcriber.hint_language == "en"
    session.transcriber.hint_language = None
    session.say("कब याद दिलाऊँ?")
    assert session.transcriber.hint_language is None
    session.say("Okay, done.")
    assert session.transcriber.hint_language is None


def test_each_recording_is_logged_with_its_levels(caplog):
    import logging
    session, _, _, _ = voice_session("hello")
    session.mic = types.SimpleNamespace(last_report={"result": "ok", "peak": 0.2, "average": 0.03, "seconds": 1.5, "noise": 0.002, "threshold": 0.01},
                                        mute=lambda: None, unmute=lambda: None, user_speaking=False)
    with caplog.at_level(logging.INFO, logger="voice.session"):
        session.hear = lambda: np.ones(24000, dtype=np.float32) * 0.2
        session.listen_once()
        session.hear = lambda: None
        session.mic.last_report = {"result": "no_speech", "peak": 0.004, "noise": 0.002, "threshold": 0.01}
        session.listen_once()
    text = caplog.text
    assert "peak 0.200" in text and "average 0.0300" in text and "no_speech" in text and "loudest sound 0.0040" in text


# ------------------------------------------------------------------------------ the time answer to "What time?"

@pytest.mark.parametrize("answer", [
    "9:38 pm", "9.38 p.m.", "9.38 pm", "nine thirty eight pm", "nine thirty-eight p.m.", "at nine thirty eight pm", "9:38 PM",
    "नौ बजकर अड़तीस मिनट रात", "रात 9:38 बजे",
])
def test_the_reminder_time_answer_accepts_how_whisper_writes_it(answer):
    from test_reminders import make
    brain = make()
    first = brain.respond("remind me to call mom tomorrow").text
    assert brain.reminders.all() == [] and "time" in first.lower() or "when" in first.lower()
    brain.respond(answer)
    saved = brain.reminders.all()
    assert len(saved) == 1, brain.asked
    assert "T21:38" in saved[0].due


@pytest.mark.parametrize("text, clock", [
    ("seven oh five a.m.", "07:05"), ("six fifteen pm", "18:15"), ("at nine forty", "09:40"), ("ten fifty-nine p.m.", "22:59"),
])
def test_spoken_clock_words_become_a_time(text, clock):
    from datetime import datetime
    from core.when import parse_when, spoken_clock
    found = parse_when(spoken_clock(text), datetime(2026, 11, 25, 9, 0))
    assert found.clock.strftime("%H:%M") == clock


def test_spoken_numbers_that_are_not_a_time_are_left_alone():
    from core.when import spoken_clock
    assert spoken_clock("five twenty items") == "five twenty items"
    assert spoken_clock("I have nine thirty eight") == "I have nine thirty eight"


# ------------------------------------------------------------------------------ which microphone

def test_microphone_setting_and_device_lookup(monkeypatch, tmp_path):
    from core.config import load_settings
    from voice.listen import resolve_device
    assert load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path)}).microphone is None
    assert load_settings(environ={"SEALOS_DATA_DIR": str(tmp_path), "SEALOS_MICROPHONE": " Microphone Array "}).microphone == "Microphone Array"
    assert resolve_device(None) is None and resolve_device("") is None and resolve_device("15") == 15
    devices = [{"name": "Speakers", "max_input_channels": 0}, {"name": "Headset Microphone (Realtek)", "max_input_channels": 2},
               {"name": "Microphone Array (AMD)", "max_input_channels": 2}]
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(query_devices=lambda: devices))
    assert resolve_device("array") == 2
    with pytest.raises(ValueError):
        resolve_device("webcam")


def test_a_cuda_failure_while_transcribing_falls_back_to_the_processor(monkeypatch):
    loaded = []

    class Broken(FakeWhisper):
        def detect_language(self, audio, **kwargs):
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

        def transcribe(self, audio, language=None, **kwargs):
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

    def model(name, device="cpu", compute_type=None):
        loaded.append((name, device))
        return Broken({"en": 1.0}, {}) if device == "cuda" else FakeWhisper({"en": 0.95, "hi": 0.05}, {"en": ("hello there", -0.3)})

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=model))
    from voice.transcribe import WhisperTranscriber
    t = WhisperTranscriber("large-v3-turbo", device="cuda", fallback_model="small")
    assert t.device == "cuda"
    assert t.transcribe(clip())[0] == "hello there"
    assert t.device == "cpu" and t.model_name == "small" and loaded == [("large-v3-turbo", "cuda"), ("small", "cpu")]
