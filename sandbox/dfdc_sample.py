"""Fetch the official 400-file sample through the Kaggle CLI. No test files."""
import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("D:/dfdc/sample")
SAMPLE = ROOT / "train_sample_videos"
OUT = Path("D:/dfdc_subset")


def guard():
    if datetime.datetime.now().hour >= 20 or shutil.disk_usage(ROOT).free < 3_800_000_000:
        raise RuntimeError("Time or disk safety stop")


def get(name):
    assert re.fullmatch(r"[a-z]+\.mp4|metadata\.json", name)
    path = SAMPLE / name
    def ready():
        archive = Path(str(path)+".zip")
        return path.exists() or (archive.exists() and zipfile.is_zipfile(archive))
    if (OUT / ("sample_" + path.stem + ".npz")).exists() or ready():
        return True
    for attempt in range(3):
        while len(list(SAMPLE.glob("*.mp4.zip"))) > 80:
            guard()
            time.sleep(1)
        guard()
        proc = subprocess.Popen(["kaggle", "competitions", "download",
            "deepfake-detection-challenge", "-f", "train_sample_videos/"+name,
            "-p", str(ROOT), "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                guard()
                time.sleep(.25)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        if proc.returncode == 0 and ready():
            return True
        time.sleep(2**attempt)
    return False


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    assert get("metadata.json")
    metadata = json.loads((SAMPLE / "metadata.json").read_text())
    assert len(metadata) == 400 and all(r["split"] == "train" for r in metadata.values())
    failed = 0
    with ThreadPoolExecutor(4) as pool:
        for i, ok in enumerate(pool.map(get, sorted(metadata)), 1):
            failed += int(not ok)
            if i % 20 == 0:
                print(i, "failed", failed, "free", shutil.disk_usage(ROOT).free)
    print("complete", failed)
