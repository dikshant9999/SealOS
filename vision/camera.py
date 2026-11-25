"""The camera, privacy first: opened only for the moment a request needs it, then closed again.

A ``Camera`` is anything with a ``capture()`` method that returns one frame (a numpy array, height x width x 3, BGR).
``OpenCVCamera`` is the laptop's webcam; a phone camera can implement the same method later.

    python -m vision.camera --list    the cameras that can be opened, with their index (for camera_index)
    python -m vision.camera --snap [N]  save one test photo (camera N, default camera_index) to data/ so you can check it
"""

import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

INSTALL_HINT = "Install the vision extras with: python -m pip install -r requirements-vision.txt"
FRAMES_TO_COMPARE = 5  # frames grabbed per capture; the sharpest one is kept
WARMUP_FRAMES = 8  # frames thrown away while the webcam settles its exposure and focus


class CameraUnavailable(RuntimeError):
    """The camera could not be opened or gave no picture. ``user_message`` says why, in words for the user."""

    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        self.user_message = user_message or message


class Camera(Protocol):
    name: str

    def capture(self):
        """Open the camera, take one good frame, close the camera, and return the frame (BGR numpy array)."""


def sharpness(frame) -> float:
    """How sharp a frame is: the variance of its Laplacian (blurry frames have few strong edges). Pure numpy."""
    import numpy as np
    image = np.asarray(frame, dtype=np.float64)
    gray = image.mean(axis=2) if image.ndim == 3 else image
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    laplacian = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    return float(laplacian.var())


DARK_BRIGHTNESS = 45.0  # mean pixel value (0-255) below which a frame is too dark to read from
BLURRY_SHARPNESS = 20.0  # Laplacian variance below which a frame is too blurry to read from (a plain wall scores ~40, writing hundreds)


def brightness(frame) -> float:
    """The mean pixel value of a frame, 0 (black) to 255 (white)."""
    import numpy as np
    return float(np.asarray(frame, dtype=np.float64).mean())


def frame_problem(frame) -> str | None:
    """Why a frame is hard to read from: "dark" or "blurry", or None when it looks fine."""
    if brightness(frame) < DARK_BRIGHTNESS:
        return "dark"
    if sharpness(frame) < BLURRY_SHARPNESS:
        return "blurry"
    return None


def sharpest(frames: list):
    """The sharpest of the frames, or None if there are none."""
    usable = [frame for frame in frames if frame is not None]
    return max(usable, key=sharpness) if usable else None


def _cv2():
    # OpenCV prints warnings for every camera index it probes; Seal explains problems itself.
    os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")
    try:
        import cv2
    except ImportError as error:
        raise CameraUnavailable(f"OpenCV is not installed ({error}).",
                                f"I need OpenCV to use the camera. {INSTALL_HINT}") from None
    return cv2


def _open(cv2, index: int):
    """Open a camera by index. On Windows DirectShow opens most webcams fastest; fall back to the default backend."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            return capture
        capture.release()
    return None


def _ask_resolution(cv2, capture, width: int, height: int) -> None:
    """Ask for the full resolution. Webcams give 1080p over USB only compressed, so ask for MJPG first."""
    fourcc = getattr(cv2, "VideoWriter_fourcc", None)
    if fourcc is not None and hasattr(cv2, "CAP_PROP_FOURCC"):
        capture.set(cv2.CAP_PROP_FOURCC, fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)


class OpenCVCamera:
    """A webcam (USB or built in) reached through OpenCV. It is open only while ``capture`` runs."""

    def __init__(self, index: int = 0, *, frames: int = FRAMES_TO_COMPARE, warmup: int = WARMUP_FRAMES,
                 width: int = 1920, height: int = 1080):
        self.index, self.frames, self.warmup = index, frames, warmup
        self.width, self.height = width, height
        self.name = f"camera {index}"
        self.last_quality: dict = {}  # brightness, sharpness and problem ("dark"/"blurry"/None) of the last capture

    def open_stream(self, width: int = 640, height: int = 480) -> "CameraStream":
        """Open the camera for watching (a small picture is plenty for finding faces). The caller closes it."""
        cv2 = _cv2()
        capture = _open(cv2, self.index)
        if capture is None:
            raise CameraUnavailable(f"Camera {self.index} could not be opened.",
                                    f"I couldn't open camera {self.index}. Is it plugged in and not used by another app?")
        _ask_resolution(cv2, capture, width, height)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return CameraStream(capture)

    def capture(self):
        cv2 = _cv2()
        capture = _open(cv2, self.index)
        if capture is None:
            raise CameraUnavailable(f"Camera {self.index} could not be opened.",
                                    f"I couldn't open camera {self.index}. Is it plugged in and not used by another app? "
                                    "You can list cameras with: python -m vision.camera --list")
        try:
            _ask_resolution(cv2, capture, self.width, self.height)
            for _ in range(self.warmup):
                capture.read()
            frames = []
            for _ in range(self.frames):
                ok, frame = capture.read()
                if ok and frame is not None and frame.size:
                    frames.append(frame)
        finally:
            capture.release()  # never left open: Seal does not watch in the background
        best = sharpest(frames)
        if best is None:
            raise CameraUnavailable(f"Camera {self.index} gave no picture.",
                                    f"Camera {self.index} opened but gave me no picture. Try another camera_index.")
        self.last_quality = {"brightness": brightness(best), "sharpness": sharpness(best), "problem": frame_problem(best)}
        # A dark or blurry frame is logged as a warning so it reaches the log file even with log_timings off.
        logger.log(logging.WARNING if self.last_quality["problem"] else logging.INFO, "Captured a frame from camera %d (%dx%d, sharpness %.0f, brightness %.0f%s).", self.index, best.shape[1],
                    best.shape[0], self.last_quality["sharpness"], self.last_quality["brightness"],
                    f", looks {self.last_quality['problem']}" if self.last_quality["problem"] else "")
        return best


class CameraStream:
    """An open camera that hands out the newest frame each time it is asked: for watching, where the camera stays open for a
    limited time. ``close()`` must be called (the Watcher does it, whatever happens)."""

    def __init__(self, capture):
        self._capture = capture

    def read(self):
        for _ in range(2):  # skip frames that queued up while the last one was being looked at
            self._capture.grab()
        ok, frame = self._capture.read()
        return frame if ok and frame is not None and getattr(frame, "size", 1) else None

    def close(self) -> None:
        self._capture.release()


def list_cameras(max_index: int = 6) -> list[tuple[int, int, int]]:
    """(index, width, height) of every camera that opens and gives a picture."""
    cv2 = _cv2()
    found = []
    for index in range(max_index):
        capture = _open(cv2, index)
        if capture is None:
            continue
        try:
            _ask_resolution(cv2, capture, 1920, 1080)
            ok, frame = capture.read()
            if ok and frame is not None:
                found.append((index, frame.shape[1], frame.shape[0]))
        finally:
            capture.release()
    return found


def camera_names() -> list[str]:
    """The names Windows knows its cameras by, in the order it lists them (best effort: [] anywhere else or on failure).
    DirectShow numbers cameras in much the same order, but only a test photo proves which index is which."""
    if sys.platform != "win32":
        return []
    import subprocess
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-PnpDevice -Class Camera,Image -PresentOnly | Select-Object -ExpandProperty FriendlyName"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def save_photo(frame, folder: Path, prefix: str = "photo") -> Path:
    """Save a frame as a JPEG in the folder and return its path. Only for an explicit "take a photo"."""
    cv2 = _cv2()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.jpg"
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not write {path}.")
    return path


def encode_jpeg(frame, quality: int = 90, max_side: int = 1600) -> bytes:
    """The frame as JPEG bytes for the vision model, scaled down so its longer side is at most ``max_side``."""
    cv2 = _cv2()
    height, width = frame.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise CameraUnavailable("Could not encode the frame.", "I couldn't prepare the picture.")
    return data.tobytes()


def main(argv: list[str]) -> int:
    from core.config import load_settings
    if not argv or argv[0] not in ("--list", "--snap") or (argv[0] == "--list" and len(argv) > 1) or len(argv) > 2             or (len(argv) == 2 and not argv[1].isdigit()):
        print(__doc__)
        return 2
    try:
        if argv[0] == "--list":
            cameras = list_cameras()
            if not cameras:
                print("No camera could be opened. Is it plugged in and not used by another app?")
                return 1
            names = camera_names()
            if names:
                print("Cameras Windows knows: " + "; ".join(names))
            for index, width, height in cameras:
                print(f"  camera_index = {index}   (gives {width}x{height})")
            print("Take a test photo of each (python -m vision.camera --snap 0, then 1) to see which one is which.")
            return 0
        settings = load_settings()
        index = int(argv[1]) if len(argv) == 2 else settings.camera_index
        print(f"Opening camera {index}...")
        started = time.perf_counter()
        camera = OpenCVCamera(index)
        frame = camera.capture()
        path = save_photo(frame, settings.data_dir, f"camera{index}-test")
        quality = camera.last_quality
        print(f"Saved {path} ({frame.shape[1]}x{frame.shape[0]}, sharpness {quality['sharpness']:.0f}, brightness "
              f"{quality['brightness']:.0f}/255, {time.perf_counter() - started:.1f} s). The camera is closed again.")
        if quality["problem"]:
            print(f"Note: this picture is {quality['problem']}.")
        return 0
    except CameraUnavailable as error:
        print(error.user_message)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
