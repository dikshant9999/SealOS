"""Compare Whisper models on the same recorded clips: what each writes, how long it takes, and the graphics memory it uses.

    python -m voice.compare_models --record            # say the five test lines (saved in data/voice_test/real)
    python -m voice.compare_models                      # run every model on the saved clips
    python -m voice.compare_models --synthetic          # make test clips with Seal's own voices first (not your voice)
    python -m voice.compare_models --models small,large-v3-turbo --old

``--old`` also runs the old behaviour (one pass, language guessed by Whisper) so the language fix can be seen on the same clips.
Run it with Ollama holding a model (``ollama run qwen3:8b``) to see the memory the speech model has to share.
"""

import argparse
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

# (file name, what to say, a check that the text is right). The checks look at meaning, not spelling.
LINES = [
    ("today_940", "Today 9:40 pm"),
    ("bhopal", "Tell me about Bhopal"),
    ("water_7pm", "Remind me to drink water at 7 pm"),
    ("kal_subah", "kal subah 7 baje yaad dilana"),
    ("aap_kaise", "aap kaise ho"),
]

# (model name, device, compute type) rows tried by default. "turbo" is the large-v3-turbo model.
DEFAULT_MODELS = [("small", "cpu", "int8"), ("small", "cuda", "int8_float16"), ("medium", "cpu", "int8"), ("medium", "cuda", "int8_float16"),
                  ("large-v3-turbo", "cuda", "int8_float16"), ("large-v3-turbo", "cuda", "int8"), ("large-v3-turbo", "cpu", "int8")]


def correct(name: str, text: str) -> bool:
    """Whether ``text`` says the right thing for line ``name`` (English or Devanagari, any spelling that means the same)."""
    from datetime import datetime

    from core.reminders import reminder_task
    from core.when import parse_when
    lowered = text.lower()
    now = datetime(2026, 11, 25, 12, 0)
    if name == "today_940":
        found = parse_when(text, now)
        return found.clock is not None and found.clock.strftime("%H:%M") == "21:40"
    if name == "bhopal":
        return "bhopal" in lowered or "भोपाल" in text
    if name == "water_7pm":
        found = parse_when(text, now)
        return found.clock is not None and found.clock.hour in (7, 19) and ("water" in lowered or "पानी" in text)
    if name == "kal_subah":
        found = parse_when(text, now)
        return found.clock is not None and found.clock.hour == 7 and found.day == now.date().replace(day=26)
    if name == "aap_kaise":
        return bool(re.search(r"aap\s+kaise|app\s+kaise|आप\s+कैसे|आप\s+कैसी", lowered if "आप" not in text else text))
    return False


# ------------------------------------------------------------------------------ clips

def save_wav(path: Path, audio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())


def load_wav(path: Path):
    with wave.open(str(path), "rb") as source:
        rate, raw = source.getframerate(), source.readframes(source.getnframes())
        channels = source.getnchannels()
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = np.interp(np.linspace(0, len(audio), int(len(audio) * SAMPLE_RATE / rate), endpoint=False), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def record_lines(folder: Path) -> None:
    from voice.listen import Microphone
    mic = Microphone()
    print(f"Microphone: {mic.device_name or 'default input'}. Saving to {folder}")
    try:
        for name, line in LINES:
            input(f"\nPress Enter, then say:  {line}   ")
            audio = mic.listen()
            if audio is None:
                print("  (nothing heard, skipped. Try again.)")
                continue
            save_wav(folder / f"{name}.wav", audio)
            print(f"  saved {name}.wav ({len(audio) / SAMPLE_RATE:.1f} s, peak {float(np.max(np.abs(audio))):.3f})")
    finally:
        mic.close()


def make_synthetic(folder: Path) -> None:
    """Clips spoken by Seal's own voices (Kokoro): English for the first three lines, Hindi for the rest. Clean audio, so a
    friendlier test than a real microphone: use --record for the real thing."""
    from kokoro_onnx import Kokoro
    voices = Path(__file__).resolve().parent.parent / "data" / "voices"
    kokoro = Kokoro(str(voices / "kokoro-v1.0.onnx"), str(voices / "voices-v1.0.bin"))
    spoken = {"today_940": ("Today, nine forty pm", "bm_fable", "en-us"), "bhopal": ("Tell me about Bhopal, Madhya Pradesh, near Rajasthan", "bm_fable", "en-us"),
              "water_7pm": ("Remind me to drink water at seven pm", "bm_fable", "en-us"),
              "kal_subah": ("कल सुबह सात बजे याद दिलाना", "hm_omega", "hi"), "aap_kaise": ("आप कैसे हो", "hm_omega", "hi")}
    for name, (text, voice, lang) in spoken.items():
        samples, rate = kokoro.create(text, voice=voice, speed=1.0, lang=lang)
        samples = np.asarray(samples, dtype=np.float32)
        samples = np.interp(np.linspace(0, len(samples), int(len(samples) * SAMPLE_RATE / rate), endpoint=False), np.arange(len(samples)), samples)
        pad = np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32)
        save_wav(folder / f"{name}.wav", np.concatenate([pad, samples * 0.3, pad]))  # quiet, like a laptop microphone
        print(f"  made {name}.wav")


# ------------------------------------------------------------------------------ models

def gpu_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def run_model(name: str, device: str, compute: str, clips: dict, old: bool):
    """(rows, load seconds, graphics memory used by the model in MB) for one model setting."""
    from voice.transcribe import COMMAND_PROMPT, WhisperTranscriber
    before = gpu_used_mb()
    started = time.perf_counter()
    try:
        transcriber = WhisperTranscriber(name, device, compute_type=compute)
    except Exception as error:
        return None, 0.0, f"could not load: {str(error).splitlines()[0][:80]}"
    if transcriber.device != device:
        return None, 0.0, f"could not use {device} (it fell back to {transcriber.device})"
    load, model = time.perf_counter() - started, transcriber._model
    rows = []
    for clip_name, audio in clips.items():
        for mode in (["old", "new"] if old else ["new"]):
            started = time.perf_counter()
            if mode == "new":
                text, language = transcriber.transcribe(audio)
            else:  # the behaviour before the fix: one pass, Whisper's own language guess
                segments, info = model.transcribe(audio, beam_size=5, vad_filter=True, condition_on_previous_text=False, initial_prompt=COMMAND_PROMPT)
                text, language = " ".join(s.text.strip() for s in segments).strip(), info.language
            rows.append((clip_name, mode, text, language, time.perf_counter() - started, correct(clip_name, text)))
    peak = gpu_used_mb()
    used = (peak - before) if (peak is not None and before is not None and device == "cuda") else None
    del model, transcriber
    return rows, load, used


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", help="record the five test lines with the microphone")
    parser.add_argument("--synthetic", action="store_true", help="make test clips with Seal's own voices")
    parser.add_argument("--clips", type=Path, default=None, help="folder of wav files named like the test lines (default: data/voice_test/real)")
    parser.add_argument("--models", default=None, help="comma list of model[:device[:compute]], e.g. small,large-v3-turbo:cuda:int8")
    parser.add_argument("--old", action="store_true", help="also show the old single-pass behaviour")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Hindi text on a Windows console
    root = Path(__file__).resolve().parent.parent / "data" / "voice_test"
    if args.record:
        record_lines(root / "real")
        return 0
    folder = args.clips or root / ("synthetic" if args.synthetic else "real")
    if args.synthetic:
        make_synthetic(folder)
    clips = {name: load_wav(folder / f"{name}.wav") for name, _ in LINES if (folder / f"{name}.wav").is_file()}
    if not clips:
        print(f"No clips in {folder}. Run: python -m voice.compare_models --record")
        return 1
    models = DEFAULT_MODELS
    if args.models:
        models = [(parts[0], parts[1] if len(parts) > 1 else "cpu", parts[2] if len(parts) > 2 else "int8")
                  for parts in (item.split(":") for item in args.models.split(","))]
    print(f"Clips: {', '.join(clips)} from {folder}\n")
    summary = []
    for name, device, compute in models:
        label = f"{name} {device} {compute}"
        rows, load, used = run_model(name, device, compute, clips, args.old)
        if rows is None:
            print(f"== {label}: {used}\n")
            summary.append((label, None, None, used))
            continue
        print(f"== {label}  (load {load:.1f} s{f', graphics memory +{used} MB' if used is not None else ''})")
        for clip_name, mode, text, language, seconds, ok in rows:
            print(f"  {clip_name:10s} {mode:3s} [{language}] {seconds:5.2f} s {'OK ' if ok else 'BAD'}  {text}")
        new = [row for row in rows if row[1] == "new"]
        summary.append((label, sum(row[5] for row in new), sum(row[4] for row in new) / len(new), used))
        print()
    print("Summary (new behaviour): model, correct, average seconds per clip, graphics memory")
    for label, right, seconds, used in summary:
        if right is None:
            print(f"  {label:34s} {used}")
        else:
            print(f"  {label:34s} {right}/{len(clips)}   {seconds:5.2f} s   {f'{used} MB' if used is not None else '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
