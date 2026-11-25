"""Speech to text with faster-whisper, fully offline after the model's first download.

Language: Whisper's own guess is not trusted on its own. It guesses for every clip, and for a short clip or one with Indian names
it often says Hindi and then writes English in Devanagari. So the clip's language probabilities are read, only the languages in
``voice_languages`` (English and Hindi) can win, and when Hindi does not clearly win (or its text is English in disguise) the clip is
transcribed again as English; the better transcript is kept (voice/langid.py).
"""

import logging

from voice import langid
from voice.listen import SAMPLE_RATE

logger = logging.getLogger(__name__)


# The Devanagari half of the prompt is for Hindi only. Measured on the same clip: with it, Whisper "medium" wrote "Today 9:40 pm" as
# "तोड़े 9.40 पियम" even when the language was forced to English; without it the text came out right. English runs use ENGLISH_PROMPT.
# Whisper "small" mishears short Hindi commands ("ye padho" -> "ye par ho"). Seeding it with Seal's command words, written the
# way Seal expects them, makes it far more likely to pick them over similar-sounding nonsense.
ENGLISH_PROMPT = "Hey Seal. Remind me. Remind me to call mom after 2 minutes. Yaad dilana. Ye padho. Padhiye. Kya likha hai? Kya dikh raha hai? Camera off. Camera on."
COMMAND_PROMPT = (ENGLISH_PROMPT + " ये पढ़ो। पढ़िए। क्या लिखा है? क्या दिख रहा है? कैमरा ऑफ। कैमरा ऑन।")

# Quiet speech was being cut out by the voice-activity filter (its default threshold is 0.5) and by a weak microphone signal.
VAD_PARAMETERS = {"threshold": 0.3, "min_silence_duration_ms": 600, "speech_pad_ms": 400, "min_speech_duration_ms": 150}
TARGET_PEAK = 0.7  # quiet recordings are brought up to this peak before Whisper hears them
MAX_GAIN = 12.0


def normalise(audio):
    """The audio with its loudest sample brought to ``TARGET_PEAK`` (never louder than ``MAX_GAIN`` times, never made quieter)."""
    import numpy as np
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak <= 1e-4 or peak >= TARGET_PEAK:
        return audio
    return np.clip(audio * min(MAX_GAIN, TARGET_PEAK / peak), -1.0, 1.0).astype(np.float32)


def recording_levels(audio) -> tuple[float, float]:
    """(peak, average level) of a recording, for the log: they show a microphone that is too quiet."""
    import numpy as np
    if audio is None or len(audio) == 0:
        return 0.0, 0.0
    audio = np.asarray(audio, dtype=np.float32)
    return float(np.max(np.abs(audio))), float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def add_cuda_libraries() -> None:
    """Make the CUDA libraries installed with pip (nvidia-cublas-cu12, nvidia-cudnn-cu12) findable on Windows."""
    import os
    import site
    from pathlib import Path
    for root in [*site.getsitepackages(), site.getusersitepackages()]:
        for folder in Path(root, "nvidia").glob("*/bin"):
            try:
                os.add_dll_directory(str(folder))
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
            except (OSError, AttributeError):
                pass


def load_model(name: str, device: str = "cpu", compute_type: str | None = None):
    """A faster-whisper model on ``device`` ("auto" tries the graphics card first and falls back to the processor)."""
    from faster_whisper import WhisperModel
    if device in ("cuda", "auto"):
        add_cuda_libraries()
        try:
            return WhisperModel(name, device="cuda", compute_type=compute_type or "int8_float16"), "cuda"
        except Exception as error:  # no CUDA, or no memory left next to the language model
            logger.warning("Whisper '%s' could not use the graphics card (%s); using the processor.", name, error)
    return WhisperModel(name, device="cpu", compute_type=compute_type if device == "cpu" and compute_type else "int8"), "cpu"


class WhisperTranscriber:
    def __init__(self, model: str = "small", device: str = "cpu", language: str | None = None,
                 initial_prompt: str | None = COMMAND_PROMPT, languages=langid.DEFAULT_LANGUAGES, fallback_model: str | None = None,
                 compute_type: str | None = None):
        logger.info("Loading Whisper model %s on %s.", model, device)
        try:
            self._model, self.device = load_model(model, device, compute_type)
        except Exception as error:
            if not fallback_model or fallback_model == model:
                raise
            logger.warning("Whisper '%s' could not be loaded (%s); using '%s'.", model, error, fallback_model)
            self._model, self.device = load_model(fallback_model, "cpu")
            model = fallback_model
        self.model_name = model
        self.fallback_model = fallback_model
        self.language = language  # a fixed language ("en" or "hi"), or None to choose between ``languages`` for every clip
        self.languages = tuple(langid.parse_languages(languages))
        self.initial_prompt = initial_prompt
        self.hint_language: str | None = None  # Seal's last question was in this language: the answer probably is too
        self.last_confidence = (None, None)  # (average log-probability, no-speech probability) of the last transcription
        self.last_language_info: dict = {}  # what was decided for the last clip (shares, languages tried), for the log and tests

    # ------------------------------------------------------------ one pass of Whisper
    def _prompt_for(self, language: str | None) -> str | None:
        if self.initial_prompt == COMMAND_PROMPT and language == "en":
            return ENGLISH_PROMPT  # the Devanagari half of the prompt pulls English speech towards Hindi
        return self.initial_prompt

    def _run(self, audio, language: str | None, vad: bool = True):
        segments, info = self._model.transcribe(audio, language=language, beam_size=5, vad_filter=vad,
                                                vad_parameters=VAD_PARAMETERS if vad else None,
                                                condition_on_previous_text=False, initial_prompt=self._prompt_for(language))
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        logprobs = [getattr(segment, "avg_logprob", None) for segment in segments]
        logprobs = [value for value in logprobs if isinstance(value, (int, float))]
        no_speech = [getattr(segment, "no_speech_prob", None) for segment in segments]
        no_speech = [value for value in no_speech if isinstance(value, (int, float))]
        confidence = (sum(logprobs) / len(logprobs) if logprobs else None, max(no_speech) if no_speech else None)
        return text, getattr(info, "language", None) or language, confidence, info

    def _detect(self, audio) -> dict[str, float]:
        """Shares of the allowed languages for this clip, from Whisper's probabilities."""
        try:
            _language, _probability, probabilities = self._model.detect_language(audio)
        except Exception as error:  # an older or faked model without detect_language: fall back to its own guess
            logger.info("Language probabilities unavailable (%s).", error)
            return {}
        return langid.restrict(probabilities, self.languages, self.hint_language)

    # ------------------------------------------------------------ the public call
    def transcribe(self, audio) -> tuple[str, str | None]:
        """(text, language code) for 16 kHz mono float32 audio. If the graphics card fails while transcribing (its memory is
        taken by the language model, or a CUDA library is missing) the model is reloaded on the processor and the clip is redone."""
        if audio is None or len(audio) < SAMPLE_RATE * 0.2:
            return "", None
        try:
            return self._transcribe(audio)
        except RuntimeError as error:
            if self.device != "cuda":
                raise
            fallback = self.fallback_model or "small"
            logger.warning("Whisper '%s' failed on the graphics card (%s); using '%s' on the processor.", self.model_name, str(error)[:120], fallback)
            self._model, self.device = load_model(fallback, "cpu")
            self.model_name = fallback
            return self._transcribe(audio)

    def _transcribe(self, audio) -> tuple[str, str | None]:
        audio = normalise(audio)
        self.last_language_info = {}
        if self.language:  # the user fixed the language: nothing to decide
            text, language, confidence, _ = self._run(audio, self.language)
            if not text:
                text, language, confidence, _ = self._run(audio, self.language, vad=False)
            self.last_confidence = confidence
            return text, language

        shares = self._detect(audio)
        if shares:
            language = langid.best_language(shares)
            text, _, confidence, _ = self._run(audio, language)
        else:  # no probabilities available: Whisper's own detection, then the same checks on what it wrote
            text, detected, confidence, info = self._run(audio, None)
            probabilities = getattr(info, "all_language_probs", None) or [(detected or "en", 1.0)]
            shares = langid.restrict(probabilities, self.languages, self.hint_language)
            language = langid.best_language(shares)
            if detected != language and text:  # it chose Urdu or something else: redo the clip in the language that fits
                text, _, confidence, _ = self._run(audio, language)
        first = langid.Candidate(text, language, confidence[0])
        best, best_confidence = first, confidence
        other = langid.second_language(shares, first.text)
        tried = [first.language]
        if other is not None and other in self.languages:
            text2, _, confidence2, _ = self._run(audio, other)
            second = langid.Candidate(text2, other, confidence2[0])
            tried.append(other)
            best = langid.pick(first, second)
            best_confidence = confidence2 if best is second else confidence
        if not best.text.strip():  # nothing came out: the voice filter may have cut quiet speech, so try once without it
            text3, language3, confidence3, _ = self._run(audio, first.language, vad=False)
            if text3.strip():
                best, best_confidence = langid.Candidate(text3, language3 or first.language, confidence3[0]), confidence3
                tried.append("novad")
        self.last_confidence = best_confidence
        self.last_language_info = {"shares": shares, "tried": tried, "chosen": best.language, "hint": self.hint_language}
        logger.info("Heard %r as %s (languages %s, tried %s, confidence %s).", best.text[:60], best.language,
                    {k: round(v, 2) for k, v in shares.items()}, tried, best.logprob)
        self.hint_language = None  # a hint is for the next clip only
        return best.text.strip(), best.language
