"""Compare vision models on your own webcam: which one reads your notes best, and how fast.

    python -m vision.compare
    python -m vision.compare --models qwen3-vl:8b,qwen2.5vl:7b

For each test item (a printed English page, a handwritten English note, a handwritten Hindi note) you hold it up,
press Enter, and every model reads the same picture. If you type what the item really says, each reading is scored:
character accuracy (1 - character error rate) and word accuracy, both after ignoring case, spacing and punctuation.
The pictures stay in memory and are never saved. Models are only used if Ollama already has them.
"""

import argparse
import re
import sys
import time
import unicodedata

CANDIDATES = ("qwen3-vl:8b", "qwen3-vl:4b", "qwen2.5vl:7b", "gemma3:4b")
ITEMS = ("a printed English page", "a handwritten English note", "a handwritten Hindi note")


def _distance(a: list, b: list) -> int:
    """Levenshtein distance between two sequences."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _normalised(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().replace("[unclear]", " ")
    text = "".join(char if char.isalnum() or unicodedata.category(char).startswith("M") or char.isspace() else " "
                   for char in text)
    return " ".join(text.split())


def accuracy(truth: str, reading: str) -> tuple[float, float]:
    """(character accuracy, word accuracy), each from 0 to 1."""
    truth, reading = _normalised(truth), _normalised(reading)
    if not truth:
        return (1.0, 1.0) if not reading else (0.0, 0.0)
    chars = max(0.0, 1 - _distance(list(truth), list(reading)) / len(truth))
    words = max(0.0, 1 - _distance(truth.split(), reading.split()) / len(truth.split()))
    return chars, words


def installed(models: list[str]) -> list[str]:
    from core.config import load_settings
    from llm.ollama_client import _installed_models, create_client
    names = set(_installed_models(create_client(load_settings()).list()))
    return [model for model in models if model in names or f"{model}:latest" in names]


def read_input(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Compare vision models on your webcam.")
    parser.add_argument("--models", default=",".join(CANDIDATES))
    parser.add_argument("--describe", action="store_true", help="also ask each model what it sees")
    options = parser.parse_args(argv)
    from core.config import load_settings
    from vision.camera import CameraUnavailable, OpenCVCamera
    from vision.model import OllamaVision
    settings = load_settings()
    models = installed([name.strip() for name in options.models.split(",") if name.strip()])
    if not models:
        print("None of these models is installed in Ollama. Pull one first, e.g.: ollama pull qwen2.5vl:7b")
        return 1
    print(f"Models: {', '.join(models)}. Camera {settings.camera_index}.")
    camera = OpenCVCamera(settings.camera_index)
    scores: dict[str, list] = {model: [] for model in models}
    for item in ITEMS:
        if read_input(f"\nHold up {item} and press Enter (or type s to skip): ").strip().lower() == "s":
            continue
        try:
            frame = camera.capture()
        except CameraUnavailable as error:
            print(error.user_message)
            return 1
        print("(Got the picture; the camera is closed. You can put it down.)")
        truth = read_input("Type exactly what it says, using \\n for new lines (or press Enter to skip scoring):\n").strip()
        truth = truth.replace("\\n", "\n")
        for model in models:
            vision = OllamaVision(model)
            started = time.perf_counter()
            try:
                reading = vision.transcribe(frame)
            except Exception as error:  # a model that fails is reported, and the others still run
                print(f"\n--- {model}: failed ({type(error).__name__}: {error})")
                scores[model].append((item, None, None, None))
                continue
            seconds = time.perf_counter() - started
            chars, words = accuracy(truth, reading) if truth else (None, None)
            scores[model].append((item, chars, words, seconds))
            score = f"  chars {chars:.0%}, words {words:.0%}" if truth else ""
            print(f"\n--- {model} ({seconds:.1f} s){score}\n{reading or '(no text found)'}")
            if options.describe:
                print(f"  sees: {vision.describe(frame, 'What do you see?', None)}")
    print("\n=== Summary")
    for model, rows in scores.items():
        for item, chars, words, seconds in rows:
            if seconds is None:
                print(f"{model:14} {item:28} failed")
            elif chars is None:
                print(f"{model:14} {item:28} {seconds:5.1f} s   (not scored)")
            else:
                print(f"{model:14} {item:28} {seconds:5.1f} s   chars {chars:4.0%}   words {words:4.0%}")
        scored = [row for row in rows if row[1] is not None]
        if scored:
            mean = sum(row[1] for row in scored) / len(scored)
            print(f"{model:14} {'average':28} {sum(row[3] for row in scored) / len(scored):5.1f} s   chars {mean:4.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
