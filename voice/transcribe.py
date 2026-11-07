"""Speech to text with faster-whisper, fully offline after the model's first download."""

import logging

from voice.listen import SAMPLE_RATE

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    def __init__(self, model: str = "small", device: str = "cpu", language: str | None = None):
        from faster_whisper import WhisperModel
        compute_type = "int8" if device == "cpu" else "default"
        logger.info("Loading Whisper model %s on %s.", model, device)
        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language

    def transcribe(self, audio) -> tuple[str, str | None]:
        """(text, detected language code) for 16 kHz mono float32 audio."""
        if audio is None or len(audio) < SAMPLE_RATE * 0.2:
            return "", None
        segments, info = self._model.transcribe(audio, language=self.language, beam_size=5, vad_filter=True,
                                                condition_on_previous_text=False)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return text, getattr(info, "language", None)
