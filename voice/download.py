"""Download voice files into the voice folder (data/voices by default).

    python -m voice.download kokoro     natural voices (about 340 MB)
    python -m voice.download piper      light voices: British English and Hindi (about 130 MB)
    python -m voice.download piper en_US-ryan-high   a particular Piper voice
"""

import sys
import urllib.request
from pathlib import Path

from core.config import load_settings
from voice.speak import KOKORO_MODEL, KOKORO_VOICES, PIPER_DEFAULTS

KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


def _fetch(url: str, target: Path) -> None:
    if target.is_file() and target.stat().st_size > 0:
        print(f"{target.name}: already downloaded.")
        return
    partial = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {target.name} ...")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            print(f"\r  {min(100, blocks * block_size * 100 // total)}%", end="", flush=True)

    urllib.request.urlretrieve(url, partial, progress)
    partial.replace(target)
    print("\r  done.")


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"kokoro", "piper"}:
        print(__doc__)
        return 2
    folder = load_settings().voice_dir
    folder.mkdir(parents=True, exist_ok=True)
    if argv[0] == "kokoro":
        for name in (KOKORO_MODEL, KOKORO_VOICES):
            _fetch(KOKORO_URL + name, folder / name)
    else:
        from piper.download_voices import download_voice
        for voice in argv[1:] or PIPER_DEFAULTS[load_settings().seal_gender].values():
            print(f"Downloading Piper voice {voice} ...")
            download_voice(voice, folder)
    print(f"Voices are in {folder}. Start voice mode with: python app.py --voice")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
