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
    end_ratio: float = 0.2  # once speaking, frames below this share of the recent speech level count as quiet
    peak_decay: float = 0.97  # per frame (about 1 s to halve): one loud pop or first word must not make the rest of a sentence "quiet"


def level(frame) -> float:
    """Loudness of one frame: the root mean square of its samples."""
    import numpy as np
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if len(frame) else 0.0


def record_utterance(frames: Iterable, settings: ListenSettings = ListenSettings(), noise: float | None = None, on_speech=None,
                     report: dict | None = None):
    """Audio of one spoken utterance from ``frames`` (float32 arrays), or None if nothing was said.

    ``noise`` is the room's background level; if not given, the first few frames are taken as background.
    ``on_speech(True)`` is called when someone starts speaking and ``on_speech(False)`` when the recording is over, so another
    thread can wait for the speaker to finish (a reminder is said after you stop talking, never over you).
    ``report``, if given, is filled with what happened: "result" ("ok", "no_speech" or "too_short"), "noise", "threshold", "peak"
    and "average" (levels of the whole recording, 0 to 1) and "seconds"; it explains an empty recording.
    """
    try:
        return _record(frames, settings, noise, on_speech, report if report is not None else {})
    finally:
        if on_speech is not None:
            on_speech(False)


def _record(frames: Iterable, settings: ListenSettings, noise: float | None, on_speech, report: dict):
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
    heard_peak = 0.0  # the loudest frame of everything heard, even when nobody was speaking yet (for the report)
    report.update(result="no_speech", noise=noise, threshold=threshold, peak=0.0, average=0.0, seconds=0.0)
    for frame in frames:
        loudness = level(frame)
        heard_peak = max(heard_peak, loudness)
        # Quiet is judged against the speaker too: room noise is far softer than the voice that just spoke. The speaker's level
        # fades over a second or so, so one loud word at the start does not turn the rest of the sentence into "silence".
        peak *= settings.peak_decay
        loud = loudness >= max(threshold, peak * settings.end_ratio)
        if loud:
            peak = max(peak, loudness)
        if not recorded:
            pre_roll = (pre_roll + [frame])[-max(1, int(settings.pre_roll_seconds * per_second)):]
            if loud:
                recorded = list(pre_roll)
                speech = 1
                if on_speech is not None:
                    on_speech(True)
            else:
                waited += 1
                if waited >= settings.start_timeout * per_second:
                    report.update(peak=heard_peak)
                    return None
            continue
        recorded.append(frame)
        if loud:
            speech, quiet = speech + 1, 0
        else:
            quiet += 1
        if quiet >= settings.silence_seconds * per_second or len(recorded) >= settings.max_seconds * per_second:
            break
    audio = np.concatenate(recorded).astype(np.float32) if recorded else None
    if audio is not None:
        report.update(peak=float(np.max(np.abs(audio))), average=level(audio), seconds=len(audio) / SAMPLE_RATE)
    if not recorded:
        report.update(peak=heard_peak)  # the stream ended before anyone spoke
        return None
    if speech < settings.min_speech_seconds * per_second:
        report["result"] = "too_short"
        return None
    report["result"] = "ok"
    return audio


class Microphone:
    """The default microphone (needs the sounddevice package). It records all the time into a queue; each
    ``listen`` first throws away what was captured meanwhile, so Seal never hears its own last answer."""

    def __init__(self, device=None):
        import queue
        import sounddevice as sd
        import threading
        self._queue: queue.Queue = queue.Queue()
        self._muted = threading.Event()  # set while Seal speaks: frames are thrown away instead of queued
        self.last_report: dict = {}  # how the last recording went (see record_utterance), for the log
        self.device_name = ""
        self.user_speaking = False  # true from the first spoken sound of an utterance until it has been recorded
        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device,
                                      blocksize=int(SAMPLE_RATE * FRAME_SECONDS), callback=self._on_audio)
        self._stream.start()
        try:
            self.device_name = sd.query_devices(device if device is not None else sd.default.device[0])["name"]
        except Exception:
            pass

    def _on_audio(self, data, _frames, _time, _status) -> None:
        if not self._muted.is_set():
            self._queue.put(data[:, 0].copy())

    def _set_speaking(self, value: bool) -> None:
        self.user_speaking = value

    def mute(self) -> None:
        """Stop hearing while Seal speaks (its own voice is thrown away, not recorded)."""
        self._muted.set()
        self.drain()

    def unmute(self) -> None:
        """Hear again; anything captured while muted is discarded."""
        self.drain()
        self._muted.clear()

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
        self.last_report = {}
        return record_utterance(self.frames(), settings, on_speech=self._set_speaking, report=self.last_report)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


def resolve_device(device):
    """A device number, a part of a device's name, or None (the default input), as the number sounddevice wants."""
    if device is None or device == "":
        return None
    import sounddevice as sd
    text = str(device).strip()
    if text.isdigit():
        return int(text)
    matches = [index for index, info in enumerate(sd.query_devices()) if info["max_input_channels"] > 0 and text.lower() in info["name"].lower()]
    if not matches:
        raise ValueError(f"No input device matches '{text}'. See them with: python -m voice.listen --list")
    return matches[0]


def list_devices() -> None:
    import sounddevice as sd
    default = sd.default.device[0]
    for index, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] > 0:
            print(f"{'*' if index == default else ' '} {index:3d}  {info['name']}  ({sd.query_hostapis(info['hostapi'])['name']})")
    print("* = the Windows default input")


def show_levels(seconds: float = 10.0, device=None) -> None:
    """Show which microphone is used and its loudness for a few seconds: the room's noise first, then your voice. Ends with the
    numbers that decide whether Seal hears you (the start-of-speech threshold) and a note if the voice is too quiet for it."""
    import time
    mic = Microphone(resolve_device(device))
    settings = ListenSettings()
    print(f"Microphone: {mic.device_name or 'default input'}")
    print(f"Stay quiet for 2 seconds, then talk normally. (speech counts from {settings.min_level}; {seconds:.0f} seconds)")
    started = time.monotonic()
    quiet, spoken = [], []
    try:
        for frame in mic.frames():
            value = level(frame)
            elapsed = time.monotonic() - started
            (quiet if elapsed < 2 else spoken).append(value)
            print(f"{value:7.4f} {'#' * min(60, int(value * 600))}")
            if elapsed > seconds:
                break
    finally:
        mic.close()
    noise = sorted(quiet)[len(quiet) // 2] if quiet else 0.0
    voice = sorted(spoken)[int(len(spoken) * 0.95)] if spoken else 0.0
    start = max(settings.min_level, noise * settings.noise_factor)
    print(f"\nRoom noise (median): {noise:.4f}   Voice (95th percentile): {voice:.4f}   Seal starts listening above: {start:.4f}")
    if voice < start * 1.5:
        print("Your voice is close to the start threshold: quiet words can be missed. Move closer, raise the microphone's level in "
              "Windows (Settings > System > Sound > Input), or try another input.")
    else:
        print("The level is fine.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Show which microphone Seal hears and how loud you are.")
    parser.add_argument("--list", action="store_true", help="list the input devices")
    parser.add_argument("--device", default=None, help="device number or part of its name")
    parser.add_argument("--seconds", type=float, default=10.0)
    arguments = parser.parse_args()
    list_devices() if arguments.list else show_levels(arguments.seconds, arguments.device)
