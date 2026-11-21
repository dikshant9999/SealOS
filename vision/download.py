"""Download the face models (OpenCV's YuNet and SFace, about 40 MB) into data/vision.

    python -m vision.download

The vision model itself comes from Ollama: ollama pull <vision_model> (see sealos.example.toml).
"""

import sys

from core.config import load_settings
from vision.faces import SFACE_FILE, YUNET_FILE
from voice.download import _fetch

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
FILES = {
    YUNET_FILE: ZOO + "face_detection_yunet/" + YUNET_FILE,
    SFACE_FILE: ZOO + "face_recognition_sface/" + SFACE_FILE,
}


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__)
        return 2
    settings = load_settings()
    folder = settings.vision_dir
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        _fetch(url, folder / name)
    print(f"Face models are in {folder}.")
    print(f"The vision model comes from Ollama: ollama pull {settings.vision_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
