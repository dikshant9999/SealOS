"""seal_gender: the setting, the default voices, the Hindi self-forms in the prompt and in Seal's fixed replies."""

import sys
import types

import pytest

from core.config import ConfigurationError, load_settings, read_config_file
from core.phrases import PHRASES, say, set_gender
from core.prompt_builder import build_prompt
from voice.speak import KokoroSpeaker, PiperSpeaker

STYLES = [None, "hinglish", "devanagari"]


@pytest.fixture(autouse=True)
def male_again():
    yield
    set_gender("male")


# Setting

def test_seal_is_male_by_default():
    assert load_settings(environ={}).seal_gender == "male"


def test_seal_gender_is_read_and_checked():
    assert load_settings(environ={"SEALOS_SEAL_GENDER": "Female"}).seal_gender == "female"
    for value in ("robot", "she"):
        with pytest.raises(ConfigurationError, match="SEALOS_SEAL_GENDER"):
            load_settings(environ={"SEALOS_SEAL_GENDER": value})


def test_seal_gender_can_come_from_the_settings_file(tmp_path):
    path = tmp_path / "sealos.toml"
    path.write_text('seal_gender = "female"\n', encoding="utf-8")
    assert read_config_file(path) == {"SEALOS_SEAL_GENDER": "female"}


# Voices

@pytest.fixture
def fake_engines(monkeypatch, tmp_path):
    """Kokoro and Piper stand-ins that load nothing; Piper's voices are the file names it was asked to load."""
    (tmp_path / "kokoro-v1.0.onnx").write_bytes(b"x")
    (tmp_path / "voices-v1.0.bin").write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=lambda *paths: object()))

    class FakePiperVoice:
        @staticmethod
        def load(path):
            return path.replace("\\", "/").rsplit("/", 1)[-1]

    monkeypatch.setitem(sys.modules, "piper", types.SimpleNamespace(PiperVoice=FakePiperVoice))
    for name in ("en_GB-alan-medium", "hi_IN-pratham-medium", "en_GB-jenny_dioco-medium", "hi_IN-priyamvada-medium",
                 "en_US-ryan-high"):
        (tmp_path / f"{name}.onnx").write_bytes(b"x")
    return tmp_path


@pytest.mark.parametrize("gender, english, hindi", [("male", "bm_george", "hm_omega"), ("female", "bf_isabella", "hf_beta")])
def test_kokoro_default_voices_follow_the_gender(fake_engines, gender, english, hindi):
    speaker = KokoroSpeaker(fake_engines, {"en": None, "hi": None}, gender=gender)
    assert speaker.voices == {"en": english, "hi": hindi}
    assert KokoroSpeaker(fake_engines, {}).voices["en"] == "bm_george"  # male when not told


def test_an_explicit_voice_beats_the_gender(fake_engines):
    speaker = KokoroSpeaker(fake_engines, {"en": "bm_fable", "hi": None}, gender="female")
    assert speaker.voices == {"en": "bm_fable", "hi": "hf_beta"}
    piper = PiperSpeaker(fake_engines, {"en": "en_US-ryan-high", "hi": None}, gender="female")
    assert piper._voices == {"en": "en_US-ryan-high.onnx", "hi": "hi_IN-priyamvada-medium.onnx"}


@pytest.mark.parametrize("gender, english, hindi", [("male", "en_GB-alan-medium", "hi_IN-pratham-medium"),
                                                    ("female", "en_GB-jenny_dioco-medium", "hi_IN-priyamvada-medium")])
def test_piper_default_voices_follow_the_gender(fake_engines, gender, english, hindi):
    speaker = PiperSpeaker(fake_engines, {}, gender=gender)
    assert speaker._voices == {"en": f"{english}.onnx", "hi": f"{hindi}.onnx"}


def test_make_speaker_passes_the_gender_on(fake_engines, isolated_sealos):
    from voice.speak import make_speaker
    settings = load_settings(environ={"SEALOS_VOICE_ENGINE": "kokoro", "SEALOS_VOICE_DIR": str(fake_engines),
                                      "SEALOS_SEAL_GENDER": "female", "SEALOS_VOICE_HINDI": "hm_psi"})
    assert make_speaker(settings).voices == {"en": "bf_isabella", "hi": "hm_psi"}


# Prompt

MASCULINE = ["karta hoon", "samajh gaya", "bataunga", "gaya,", "करता हूँ", "बताऊँगा"]


@pytest.mark.parametrize("message, feminine", [
    ("mujhe ek chhota sa joke sunao", ["karti hoon", "samajh gayi", "bataungi"]),
    ("आसमान नीला क्यों है?", ["करती हूँ", "गई", "बताऊँगी"]),
    ("hello there my friend", ["karti hoon", "bataungi"]),
])
@pytest.mark.parametrize("language", [None, "Hindi"])
def test_the_female_prompt_uses_feminine_forms_only(message, feminine, language):
    system = build_prompt({}, [], message, language=language, gender="female")[0]["content"]
    for form in feminine:
        assert form in system
    for form in MASCULINE:
        assert form not in system
    assert "never the masculine" in system and "never the feminine" not in system


def test_the_prompt_stays_masculine_by_default():
    system = build_prompt({}, [], "mujhe ek chhota sa joke sunao")[0]["content"]
    assert "karta hoon" in system and "karti hoon" not in system
    assert system == build_prompt({}, [], "mujhe ek chhota sa joke sunao", gender="male")[0]["content"]


# Fixed replies

SAMPLE_VALUES = dict(facts="x", name="n", value="v", old="o", items="i", count=2, things="things", lessons="l",
                     lesson="l", topic="t", period="p", when="w", date="d", message="m", noticed="",
                     reason="r", who="w", whose="w's", people="p", text="t", task="k", what="x", time="t", repeat="r",
                     percent=10, noun="reminders", duration="d", summary="s")


@pytest.mark.parametrize("gender", ["male", "female"])
@pytest.mark.parametrize("key", sorted(PHRASES))
@pytest.mark.parametrize("style", STYLES)
def test_every_phrase_resolves_cleanly(key, style, gender):
    text = say(key, style, gender=gender, **SAMPLE_VALUES)
    if text is not None:
        assert "{" not in text and "}" not in text and "|" not in text


def test_gendered_phrases_differ_and_the_rest_do_not():
    gendered = {"got_it", "ask_replace_both", "lesson_kept", "lesson_declined", "clash_queued", "lesson_queued",
                "lessons_empty", "save_failed", "explain_unknown", "forget_kept", "forget_all_kept", "review_need_ask",
                "check_first", "check_noted", "check_waiting", "check_nothing",
                # Vision (Phase 6)
                "look_announce", "read_announce", "photo_announce", "camera_off_done", "camera_is_off", "camera_disabled",
                "camera_failed", "ask_face_me", "face_saved_me", "face_saved_other", "face_cant_ask", "face_is_known",
                "who_unknown", "who_am_i_face", "who_am_i_unknown", "numbers_missing", "chess_move", "read_blurry", "call_me_done", "call_me_kept",
                    "copy_failed", "call_me_cant_ask", "phone_unsupported", "messaging_unsupported", "reminder_ask_time", "reminder_saved_plain",
                    "reminder_snoozed", "offer_saved", "offer_declined", "watch_started", "watch_started_open", "watch_quiet"}
    for key in PHRASES:
        for style in ("hinglish", "devanagari"):
            male, female = (say(key, style, gender=g, **SAMPLE_VALUES) for g in ("male", "female"))
            assert (male != female) == (key in gendered), (key, style)
        assert say(key, None, gender="male", **SAMPLE_VALUES) == say(key, None, gender="female", **SAMPLE_VALUES)


def test_female_hinglish_and_hindi_use_feminine_forms():
    assert say("got_it", "hinglish", gender="female", facts="x") == "Theek hai, yaad rakhungi: x."
    assert say("got_it", "devanagari", gender="female", facts="x") == "ठीक है, याद रखूँगी: x।"
    assert say("check_first", "hinglish", gender="female").startswith("Main tabhi save karti hoon")
    assert "karta" not in say("explain_unknown", "hinglish", gender="female", name="n", value="v")


def test_the_gender_comes_from_set_gender_unless_given():
    set_gender("female")
    assert say("forget_kept", "hinglish") == "Theek hai, rehne deti hoon."
    assert say("forget_kept", "hinglish", gender="male") == "Theek hai, rehne deta hoon."
    set_gender("male")
    assert say("forget_kept", "hinglish") == "Theek hai, rehne deta hoon."
