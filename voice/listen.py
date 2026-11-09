"""Listening: record from the microphone until the speaker goes quiet.

``record_utterance`` works on any stream of audio frames, so it is tested without a microphone;
``Microphone`` supplies real frames through the sounddevice library.
"""

from dataclasses import dataclass
from typing import Iterable, Iterator

SAMPLE_RATE = 16000  # what Whisper expects
FRAME_SECONDS = 0.03


@dataclass(frozen=True)
class ListenSettings:
    start_timeout: float = 8.0  # give up if nobody starts speaking
    silence_seconds: float = 0.9  # this much quiet after speech ends the recording
    max_seconds: float = 30.0
    pre_roll_seconds: float = 0.3  # keep a little audio from just before speech started
    min_speech_seconds: float = 0.25  # shorter sounds (a click, a cough) are ignored
    min_level: float = 0.01  # quietest level counted as speech (RMS of samples in -1..1)
    noise_factor: float = 3.0  # speech must be this many times louder than the room's noise
    end_ratio: float = 0.2  # once speaking, frames below this share of the loudest speech count as quiet


def level(frame) -> float:
    """Loudness of one frame: the root mean square of its samples."""
    import numpy as np
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if len(frame) else 0.0


def record_utterance(frames: Iterable, settings: ListenSettings = ListenSettings(), noise: float | None = None):
    """Audio of one spoken utterance from ``frames`` (float32 arrays), or None if nothing was said.

    ``noise`` is the room's background level; if not given, the first few frames are taken as background.
    """
    import numpy as np
    frames = iter(frames)
    if noise is None:
        # The median of the first 0.3 s, not the minimum: a microphone often starts with a few silent frames,
        # and a too-low noise level made a fan or traffic count as speech, so Seal never stopped listening.
        warmup = [level(frame) for frame in (next(frames, None) for _ in range(10)) if frame is not None]
        noise = float(np.median(warmup)) if warmup else 0.0
    threshold = max(settings.min_level, noise * settings.noise_factor)
    per_second = 1 / FRAME_SECONDS
    pre_roll, recorded = [], []
    waited = speech = quiet = 0
    peak = 0.0
    for frame in frames:
        loudness = level(frame)
        # Quiet is judged against the speaker too: room noise is far softer than the voice that just spoke.
        loud = loudness >= max(threshold, peak * settings.end_ratio)
        if loud:
            peak = max(peak, loudness)
        if not recorded:
            pre_roll = (pre_roll + [frame])[-max(1, int(settings.pre_roll_seconds * per_second)):]
            if loud:
                recorded = list(pre_roll)
                speech = 1
            else:
                waited += 1
                if waited >= settings.start_timeout * per_second:
                    return None
            continue
        recorded.append(frame)
        if loud:
            speech, quiet = speech + 1, 0
        else:
            quiet += 1
        if quiet >= settings.silence_seconds * per_second or len(recorded) >= settings.max_seconds * per_second:
            break
    if speech < settings.min_speech_seconds * per_second:
        return None
    return np.concatenate(recorded).astype(np.float32)


class Microphone:
    """The default microphone (needs the sounddevice package). It records all the time into a queue; each
    ``listen`` first throws away what was captured meanwhile, so Seal never hears its own last answer."""

    def __init__(self, device=None):
        import queue
        import sounddevice as sd
        self._queue: queue.Queue = queue.Queue()
        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device,
                                      blocksize=int(SAMPLE_RATE * FRAME_SECONDS),
                                      callback=lambda data, _frames, _time, _status: self._queue.put(data[:, 0].copy()))
        self._stream.start()

    def frames(self) -> Iterator:
        while True:
            yield self._queue.get()

    def drain(self) -> None:
        import queue
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def listen(self, settings: ListenSettings = ListenSettings()):
        self.drain()
        return record_utterance(self.frames(), settings)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


def show_levels(seconds: float = 8.0) -> None:
    """Print the microphone's loudness for a few seconds, to see why Seal does or does not hear the end of speech."""
    import time
    mic = Microphone()
    settings = ListenSettings()
    print(f"Stay quiet for 2 seconds, then talk. (speech counts from {settings.min_level}; Ctrl+C to stop)")
    try:
        end = time.monotonic() + seconds
        for frame in mic.frames():
            value = level(frame)
            print(f"{value:7.4f} {'#' * min(60, int(value * 600))}")
            if time.monotonic() > end:
                break
    finally:
        mic.close()


if __name__ == "__main__":
    show_levels()
