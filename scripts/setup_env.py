#!/usr/bin/env python3
"""Check ffmpeg and create the skill's own venv. Safe to run repeatedly. Uses only the standard library."""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VENV, log  # noqa: E402

PY = VENV / "bin" / "python"
PKGS = ["faster-whisper==1.2.1", "numpy", "pillow", "opencv-python-headless"]
OCR = ["rapidocr==3.10.1"]      # optional, about 50 MB with its models: python3 setup_env.py --with-ocr


def ready():
    return PY.exists() and subprocess.run([PY, "-c", "import faster_whisper, numpy, PIL, cv2"],
                                          capture_output=True).returncode == 0


def install(pkgs):
    """Use venv and pip, or uv on a system whose Python has no ensurepip (some containers)."""
    uv = shutil.which("uv")
    if not PY.exists():
        if importlib.util.find_spec("ensurepip"):
            subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
        elif uv:
            subprocess.run([uv, "venv", "-q", "--python", sys.executable, VENV], check=True)
        else:
            raise SystemExit("This Python cannot create a venv. Install python3-venv or uv.")
    if (VENV / "bin" / "pip").exists():
        subprocess.run([PY, "-m", "pip", "install", "-q", "--disable-pip-version-check", *pkgs], check=True)
    else:
        subprocess.run([uv or "uv", "pip", "install", "-q", "--python", PY, *pkgs], check=True)


def ensure():
    for tool in ("ffmpeg", "ffprobe"):
        if subprocess.run(["which", tool], capture_output=True).returncode:
            raise SystemExit(f"{tool} is missing. Install ffmpeg first.")
    filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    missing = [f for f in ("ass", "perspective", "loudnorm", "select") if f" {f} " not in filters]
    if missing:
        raise SystemExit(f"This ffmpeg build lacks the filters: {', '.join(missing)}")
    if not ready():
        log("creating the skill venv in", VENV)
        install(PKGS)
        if not ready():
            raise SystemExit("The venv was created but its packages do not import.")
    return PY


def reexec():
    """Continue the calling script inside the skill venv."""
    if Path(sys.prefix).resolve() != VENV.resolve():
        py = ensure()
        os.execv(py, [str(py), *sys.argv])


if __name__ == "__main__":
    print(ensure())
    if "--with-ocr" in sys.argv:
        install(OCR)
        print("OCR installed")
