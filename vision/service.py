"""What the brain uses to see: the camera, the vision model and the face store, each made on first use.

Missing pieces (OpenCV, the vision model, the face models, a camera) are explained in words through
``VisionUnavailable.user_message``, never crashed on. "Camera off" is kept in data/users/<user>/vision.json, so it
survives a restart; ``vision = false`` in the settings turns vision off completely.
"""

import json
import logging
from pathlib import Path

from vision.camera import CameraUnavailable, INSTALL_HINT

logger = logging.getLogger(__name__)
STATE_FILE = "vision.json"


class VisionUnavailable(RuntimeError):
    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        self.user_message = user_message or message


class Vision:
    def __init__(self, settings, *, camera=None, model=None, faces=None, store=None):
        self.settings = settings
        self._camera, self._model, self._faces, self._store = camera, model, faces, store
        self.state_path: Path = settings.user_dir / STATE_FILE

    # ------------------------------------------------------------ on / off
    @property
    def allowed(self) -> bool:
        """Vision is on in the settings (vision = true). When false, "camera on" cannot turn it on."""
        return self.settings.vision_enabled

    def _state(self) -> dict:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @property
    def camera_on(self) -> bool:
        """The user has not said "camera off" (or has said "camera on" since)."""
        return self._state().get("camera", True) is not False

    @property
    def enabled(self) -> bool:
        return self.allowed and self.camera_on

    def set_camera(self, on: bool) -> None:
        state = {**self._state(), "camera": bool(on)}
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.state_path.with_suffix(".json.part")
        partial.write_text(json.dumps(state), encoding="utf-8")
        partial.replace(self.state_path)
        logger.info("Camera turned %s by the user.", "on" if on else "off")

    # ------------------------------------------------------------ pieces, made on first use
    @property
    def camera(self):
        if self._camera is None:
            from vision.camera import OpenCVCamera
            self._camera = OpenCVCamera(self.settings.camera_index)
        return self._camera

    @property
    def model(self):
        if self._model is None:
            from vision.model import OllamaVision
            self._model = OllamaVision(self.settings.vision_model)
        return self._model

    @property
    def faces(self):
        if self._faces is None:
            from vision.faces import OpenCVFaces
            self._faces = OpenCVFaces(self.settings.vision_dir)
        return self._faces

    @property
    def store(self):
        if self._store is None:
            from vision.faces import FaceStore
            self._store = FaceStore(self.settings.user_dir / "faces")
        return self._store

    # ------------------------------------------------------------ actions
    def capture(self):
        """One frame from the camera (opened and closed again for this capture only)."""
        try:
            return self.camera.capture()
        except CameraUnavailable as error:
            raise VisionUnavailable(str(error), error.user_message) from None
        except ImportError:
            raise VisionUnavailable("numpy or OpenCV is missing.", f"I need numpy and OpenCV to see. {INSTALL_HINT}") from None

    def _model_call(self, call):
        from llm.ollama_client import LLMError, LLMModelMissingError
        try:
            return call()
        except LLMModelMissingError:
            model = self.settings.vision_model
            raise VisionUnavailable(f"Vision model {model} is not installed.",
                                    f"My vision model {model} isn't installed. Install it with: ollama pull {model}") from None
        except LLMError as error:
            raise VisionUnavailable(str(error), error.user_message) from None
        except CameraUnavailable as error:
            raise VisionUnavailable(str(error), error.user_message) from None

    def describe(self, frame, question: str, style: str | None) -> str:
        return self._model_call(lambda: self.model.describe(frame, question, style))

    def transcribe(self, frame) -> str:
        return self._model_call(lambda: self.model.transcribe(frame))

    def find_faces(self, frame) -> list:
        from vision.faces import FacesUnavailable
        try:
            return self.faces.faces(frame)
        except FacesUnavailable as error:
            raise VisionUnavailable(str(error), error.user_message) from None
