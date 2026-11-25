"""Knowing faces the user introduced, all on this computer.

OpenCV's YuNet finds faces in a frame and SFace turns each face into an embedding (a list of 128 numbers). Only those
embeddings are saved, never photos, under data/users/<user>/faces/: one file per person, made only after the user's
yes. A face is named only if it matches someone enrolled; Seal never guesses names.

Model files come from: python -m vision.download
"""

import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
# SFace's published cosine-similarity threshold for "same person"; a little stricter, since a wrong name is worse than none.
MATCH_THRESHOLD = 0.40
MAX_SAMPLES = 10  # embeddings kept per person; more samples (lighting, angles) make recognition steadier
OWNER = "me"  # the user's own face


class FacesUnavailable(RuntimeError):
    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        self.user_message = user_message or message


@dataclass(frozen=True)
class Face:
    box: tuple[int, int, int, int]  # x, y, width, height
    embedding: tuple[float, ...]

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


def _normalised(values) -> tuple[float, ...]:
    total = sum(value * value for value in values) ** 0.5
    return tuple(float(value) / total for value in values) if total else tuple(float(value) for value in values)


def similarity(a, b) -> float:
    """Cosine similarity of two embeddings, from -1 to 1."""
    a, b = _normalised(a), _normalised(b)
    return sum(x * y for x, y in zip(a, b))


class OpenCVFaces:
    """YuNet detection and SFace embeddings. Loaded on first use; missing pieces raise FacesUnavailable."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._detector = self._recognizer = None

    def _load(self):
        if self._detector is not None:
            return
        os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")  # OpenCV's own warnings are noise for the user
        try:
            import cv2
        except ImportError:
            raise FacesUnavailable("OpenCV is not installed.", "I need OpenCV to recognise faces. Install the vision extras with: "
                                   "python -m pip install -r requirements-vision.txt") from None
        detector, recognizer = self.model_dir / YUNET_FILE, self.model_dir / SFACE_FILE
        if not detector.is_file() or not recognizer.is_file():
            raise FacesUnavailable(f"Face models missing in {self.model_dir}.",
                                   "I don't have my face models yet. Download them with: python -m vision.download")
        self._detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), 0.8, 0.3, 5000)
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def count(self, frame) -> int:
        """How many faces there are, and nothing else: the cheap check used while watching (YuNet on a small copy)."""
        self._load()
        import cv2
        height, width = frame.shape[:2]
        if width > 640:
            frame = cv2.resize(frame, (640, max(1, round(height * 640 / width))), interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
        self._detector.setInputSize((width, height))
        _ok, found = self._detector.detect(frame)
        return 0 if found is None else len(found)

    def faces(self, frame) -> list[Face]:
        """Every face in the frame with its embedding, largest first."""
        self._load()
        height, width = frame.shape[:2]
        self._detector.setInputSize((width, height))
        _ok, found = self._detector.detect(frame)
        faces = []
        for row in [] if found is None else found:
            aligned = self._recognizer.alignCrop(frame, row)
            embedding = self._recognizer.feature(aligned).flatten()
            faces.append(Face(tuple(int(value) for value in row[:4]), _normalised(embedding.tolist())))
        return sorted(faces, key=lambda face: face.area, reverse=True)


def _file_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    return f"{slug or 'person'}.json"


class FaceStore:
    """Saved face embeddings, one JSON file per person: {"name": "mom", "embeddings": [[...], ...], "saved_at": ...}."""

    def __init__(self, folder: Path):
        self.folder = folder

    def _path(self, name: str) -> Path:
        return self.folder / _file_name(name)

    def people(self) -> dict[str, list[tuple[float, ...]]]:
        """Everyone enrolled: name -> embeddings. Unreadable files are skipped (and logged), never guessed from."""
        people = {}
        if not self.folder.is_dir():
            return people
        for path in sorted(self.folder.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                people[str(data["name"])] = [tuple(float(value) for value in sample) for sample in data["embeddings"]]
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("Skipping unreadable face file %s.", path.name)
        return people

    def names(self) -> list[str]:
        return list(self.people())

    def enroll(self, name: str, embedding) -> int:
        """Add a sample of this person's face; returns how many samples are now saved for them."""
        path = self._path(name)
        samples = self.people().get(name, []) if path.is_file() else []
        samples = (samples + [_normalised(embedding)])[-MAX_SAMPLES:]
        self.folder.mkdir(parents=True, exist_ok=True)
        record = {"name": name, "embeddings": [list(sample) for sample in samples],
                  "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        partial = path.with_suffix(".json.part")
        partial.write_text(json.dumps(record), encoding="utf-8")
        partial.replace(path)
        logger.info("Saved a face sample (%d in total) for one person.", len(samples))
        return len(samples)

    def forget(self, name: str) -> bool:
        path = self._path(name)
        if not path.is_file():
            return False
        path.unlink()
        logger.info("Deleted the saved face of one person.")
        return True

    def identify(self, embedding, threshold: float = MATCH_THRESHOLD) -> str | None:
        """The enrolled person this face belongs to, or None if it matches no one well enough."""
        best_name, best_score = None, threshold
        for name, samples in self.people().items():
            score = max((similarity(embedding, sample) for sample in samples), default=-1.0)
            if score >= best_score:
                best_name, best_score = name, score
        return best_name
