#!/usr/bin/env python3
"""Copy of a video with the voice alone, without the music of the service, separated by Demucs on this machine.
Optional: python3 voice_only.py VIDEO -o OUT.mp4, or edit_reel.py --voice-only. The first run installs about 1 GB in .venv-voz."""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VENV, log, probe  # noqa: E402

VOICE_VENV = VENV.with_name(".venv-voz")        # apart from the engine, so torch never changes what the engine uses
PY = VOICE_VENV / "bin" / "python"
MODEL = "htdemucs"
MAX_S = 600                                     # the whole sound stays in memory


def ensure():
    if PY.exists() and subprocess.run([PY, "-c", "import demucs, torch, soundfile"], capture_output=True).returncode == 0:
        return
    log("installing Demucs, about 1 GB, only this time")
    uv = shutil.which("uv")
    if not PY.exists():
        if importlib.util.find_spec("ensurepip"):
            subprocess.run([sys.executable, "-m", "venv", VOICE_VENV], check=True)
        elif uv:
            subprocess.run([uv, "venv", "-q", "--python", sys.executable, VOICE_VENV], check=True)
        else:
            raise RuntimeError("This Python cannot create a venv. Install python3-venv or uv.")
    pip = [PY, "-m", "pip", "install", "-q", "--disable-pip-version-check"] if (VOICE_VENV / "bin" / "pip").exists() \
        else [uv or "uv", "pip", "install", "-q", "--python", PY]
    subprocess.run([*pip, "torch", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*pip, "demucs==4.1.0", "soundfile"], check=True)


def demucs(wav, folder):
    """The path of the voice that Demucs wrote."""
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    subprocess.run(["nice", "-n", "10", PY, "-m", "demucs", "-d", "cpu", "-n", MODEL, "--two-stems", "vocals", "-o", folder, wav],
                   check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=env)
    return Path(folder) / MODEL / Path(wav).stem / "vocals.wav"


def make(video, out):
    """Same picture, same length, only the voice. An earlier result for the same file is used again."""
    video, out = Path(video), Path(out)
    info = probe(video)
    if not info["acodec"]:
        raise RuntimeError("The video has no sound to separate.")
    if info["duration"] > MAX_S:
        raise RuntimeError(f"--voice-only takes up to {MAX_S // 60} minutes. Cut the part you want first.")
    if out.exists():                            # edit_reel puts the fingerprint of the video in this name
        return out
    ensure()
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"separating the voice, about {info['duration'] * 4 / 60:.0f} to {info['duration'] * 8 / 60:.0f} min on a busy machine")
    part = out.with_name(out.stem + ".part.mp4")
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        wav = Path(t) / "som.wav"
        # first_pts=0 keeps the lips in place when the sound of the source starts later than the picture
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", "44100", wav],
                       check=True, stdin=subprocess.DEVNULL)
        voice = demucs(wav, t)
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", voice, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", part], check=True, stdin=subprocess.DEVNULL)
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    if Path(a.out).resolve() == Path(a.video).resolve():
        raise SystemExit("The output would overwrite the source.")
    if Path(a.out).exists():
        raise SystemExit(f"Already there: {a.out}")
    print(make(a.video, a.out))
