"""Speech to text with faster-whisper, fully offline after the model's first download."""

import logging

from voice.listen import SAMPLE_RATE

logger = logging.getLogger(__name__)


# Whisper "small" mishears short Hindi commands ("ye padho" -> "ye par ho"). Seeding it with Seal's command words, written the
# way Seal expects them, makes it far more likely to pick them over similar-sounding nonsense.
COMMAND_PROMPT = ("Hey Seal. Remind me. Remind me to call mom after 2 minutes. Yaad dilana. Ye padho. Padhiye. Kya likha hai? Kya dikh raha hai? Camera off. Camera on. "
                  "ये पढ़ो। पढ़िए। क्या लिखा है? क्या दिख रहा है? कैमरा ऑफ। कैमरा ऑन।")


class WhisperTranscriber:
    def __init__(self, model: str = "small", device: str = "cpu", language: str | None = None,
                 initial_prompt: str | None = COMMAND_PROMPT):
        from faster_whisper import WhisperModel
        compute_type = "int8" if device == "cpu" else "default"
        logger.info("Loading Whisper model %s on %s.", model, device)
        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language
        self.initial_prompt = initial_prompt

    def transcribe(self, audio) -> tuple[str, str | None]:
        """(text, detected language code) for 16 kHz mono float32 audio."""
        if audio is None or len(audio) < SAMPLE_RATE * 0.2:
            return "", None
        segments, info = self._model.transcribe(audio, language=self.language, beam_size=5, vad_filter=True,
                                                condition_on_previous_text=False,
                                                initial_prompt=self.initial_prompt)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return text, getattr(info, "language", None)
