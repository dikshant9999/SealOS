"""Speaking: text-to-speech engines and a queue that speaks sentence by sentence while Seal is still thinking.

Engines, most natural first:
- kokoro: natural voices (male: "bm_george", Hindi "hm_omega"; female: "bf_isabella", "hf_beta"), needs kokoro-onnx and its two model files.
- piper: fast and light, needs piper-tts and one voice file per language.
- windows: the voices built into Windows. Robotic, but nothing to install.
"""

import base64
import logging
import queue
import subprocess
import sys
import threading
from pathlib import Path

from voice.text import language_of

logger = logging.getLogger(__name__)

KOKORO_MODEL = "kokoro-v1.0.onnx"
KOKORO_VOICES = "voices-v1.0.bin"
KOKORO_DEFAULTS = {
    "male": {"en": "bm_george", "hi": "hm_omega"},
    "female": {"en": "bf_isabella", "hi": "hf_beta"},
}
KOKORO_LANGS = {"en": "en-gb", "hi": "hi"}
PIPER_DEFAULTS = {
    "male": {"en": "en_GB-alan-medium", "hi": "hi_IN-pratham-medium"},
    "female": {"en": "en_GB-jenny_dioco-medium", "hi": "hi_IN-priyamvada-medium"},
}


class VoiceUnavailable(RuntimeError):
    """The chosen engine can't run here; the message says what to install or download."""


def _play(samples, sample_rate: int) -> None:
    import sounddevice as sd
    sd.play(samples, sample_rate)
    sd.wait()


class KokoroSpeaker:
    name = "kokoro"

    def __init__(self, voice_dir: Path, voices: dict[str, str], speed: float = 1.0, player=_play, gender: str = "male"):
        model, voice_file = voice_dir / KOKORO_MODEL, voice_dir / KOKORO_VOICES
        if not (model.is_file() and voice_file.is_file()):
            raise VoiceUnavailable(f"Kokoro needs {KOKORO_MODEL} and {KOKORO_VOICES} in {voice_dir}. "
                                   "Run: python -m voice.download kokoro")
        try:
            from kokoro_onnx import Kokoro
        except ImportError as error:
            raise VoiceUnavailable("Kokoro is not installed. Run: python -m pip install kokoro-onnx") from error
        self._kokoro = Kokoro(str(model), str(voice_file))
        self.voices = {**KOKORO_DEFAULTS[gender], **{lang: name for lang, name in voices.items() if name}}
        self.speed, self._play = speed, player

    def say(self, text: str) -> None:
        lang = language_of(text)
        samples, rate = self._kokoro.create(text, voice=self.voices[lang], speed=self.speed, lang=KOKORO_LANGS[lang])
        self._play(samples, rate)


class PiperSpeaker:
    name = "piper"

    def __init__(self, voice_dir: Path, voices: dict[str, str], speed: float = 1.0, player=_play, gender: str = "male"):
        try:
            from piper import PiperVoice
        except ImportError as error:
            raise VoiceUnavailable("Piper is not installed. Run: python -m pip install piper-tts") from error
        names = {**PIPER_DEFAULTS[gender], **{lang: name for lang, name in voices.items() if name}}
        self._voices = {}
        for lang, name in names.items():
            path = voice_dir / f"{name}.onnx"
            if path.is_file():
                self._voices[lang] = PiperVoice.load(str(path))
        if "en" not in self._voices:
            raise VoiceUnavailable(f"Piper needs the voice file {names['en']}.onnx in {voice_dir}. Run: python -m voice.download piper")
        self.speed, self._play = speed, player

    def say(self, text: str) -> None:
        import numpy as np
        from piper import SynthesisConfig
        voice = self._voices.get(language_of(text), self._voices["en"])
        chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(length_scale=1 / self.speed)))
        if chunks:
            self._play(np.concatenate([chunk.audio_float_array for chunk in chunks]), chunks[0].sample_rate)


# Reads one line at a time, "<lang>|<text>", speaks it with a voice for that language when Windows has one,
# and answers "done". The text never appears on a command line.
_WINDOWS_SCRIPT = r"""
Add-Type -AssemblyName System.Speech
[Console]::InputEncoding = [Text.Encoding]::UTF8
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = RATE
$voices = @{}
foreach ($v in $s.GetInstalledVoices()) { $c = $v.VoiceInfo.Culture.TwoLetterISOLanguageName; if (-not $voices[$c]) { $voices[$c] = $v.VoiceInfo.Name } }
while ($null -ne ($line = [Console]::In.ReadLine())) {
  $lang, $text = $line.Split('|', 2)
  if ($voices[$lang]) { $s.SelectVoice($voices[$lang]) } elseif ($voices['en']) { $s.SelectVoice($voices['en']) }
  try { $s.Speak($text) } catch { }
  [Console]::Out.WriteLine('done'); [Console]::Out.Flush()
}
"""


class WindowsSpeaker:
    name = "windows"

    def __init__(self, speed: float = 1.0):
        if sys.platform != "win32":
            raise VoiceUnavailable("The built-in voice needs Windows.")
        rate = max(-10, min(10, round((speed - 1) * 10)))
        script = base64.b64encode(_WINDOWS_SCRIPT.replace("RATE", str(rate)).encode("utf-16-le")).decode("ascii")
        self._process = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", script],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def say(self, text: str) -> None:
        line = " ".join(text.split()).replace("|", " ")
        self._process.stdin.write(f"{language_of(line)}|{line}\n")
        self._process.stdin.flush()
        self._process.stdout.readline()

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.stdin.close()
            self._process.wait(timeout=5)


def make_speaker(settings):
    """The speaker the settings ask for, or for "auto" the most natural one that works here. None when off."""
    voice_dir = settings.voice_dir or settings.data_dir / "voices"
    voices = {"en": settings.voice_english, "hi": settings.voice_hindi}
    builders = {
        "kokoro": lambda: KokoroSpeaker(voice_dir, voices, settings.voice_speed, gender=settings.seal_gender),
        "piper": lambda: PiperSpeaker(voice_dir, voices, settings.voice_speed, gender=settings.seal_gender),
        "windows": lambda: WindowsSpeaker(settings.voice_speed),
    }
    if settings.voice_engine == "off":
        return None
    if settings.voice_engine != "auto":
        return builders[settings.voice_engine]()  # VoiceUnavailable tells the user what is missing
    problems = []
    for name, build in builders.items():
        try:
            return build()
        except VoiceUnavailable as error:
            problems.append(str(error))
    raise VoiceUnavailable("No voice engine is ready. " + " ".join(problems))


class SpeechQueue:
    """Speaks sentences in a background thread, in order, so Seal can keep thinking while it talks."""

    def __init__(self, speaker):
        self._speaker = speaker
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="seal-voice", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while (text := self._queue.get()) is not None:
            try:
                self._speaker.say(text)
            except Exception:  # a voice problem must never stop the conversation
                logger.warning("Could not speak a sentence.", exc_info=True)
            finally:
                self._queue.task_done()
        self._queue.task_done()

    def say(self, text: str) -> None:
        if text.strip():
            self._queue.put(text)

    def wait(self) -> None:
        """Block until everything queued has been spoken."""
        self._queue.join()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=10)
        if hasattr(self._speaker, "close"):
            self._speaker.close()
