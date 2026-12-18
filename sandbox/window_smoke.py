"""Smoke tests for the branch Docker endpoint, with a local face video as fixture."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

endpoint = sys.argv[1]
source = Path(sys.argv[2])


def upload(path):
    with path.open("rb") as video:
        response = requests.post(endpoint + "/analyze", files={"file": video}, timeout=600)
    response.raise_for_status()
    result = response.json()
    assert result["label"] == "LOW CONFIDENCE" and result["message"]
    assert result["coherence"] is None and result["pulse_windows"] == 0
    print(path.name, result["n_windows"], result["message"])
    return result


with TemporaryDirectory() as temp:
    root = Path(temp)
    broken = root / "broken.mp4"
    broken.write_bytes(b"invalid")
    assert upload(broken)["n_windows"] == 0
    for fmt, fps, size in [("webm", 12, "320:240"), ("mov", 60, "720:406"),
                           ("mp4", 8, "640:360"), ("mkv", 24, "480:270")]:
        path = root / ("short."+fmt)
        codec = "libvpx-vp9" if fmt == "webm" else "libx264"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(source),
                        "-vf", "fps="+str(fps)+",scale="+size, "-frames:v", "8",
                        "-an", "-c:v", codec, str(path)], check=True)
        assert upload(path)["n_windows"] == 1
    blank = root / "blank.mkv"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=black:s=3840x2160:r=2", "-frames:v", "5", str(blank)], check=True)
    assert upload(blank)["verdict_basis"] == "no-face"
