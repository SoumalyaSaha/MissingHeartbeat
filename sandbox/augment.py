"""Run from repo root with FFMPEG set to an executable with libx264."""
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import embed
import moon
from celeb import combined
from crops import CACHE, ROOT, face_crops
from normalized import normalize
from transfer import KEYS

OUT = Path("D:/dfdc_subset")
DEST = CACHE / "aug_v1"


def train_rows():
    extra = json.loads((OUT / "part01.json").read_text())
    rows = [r for r in combined() if r["split"] == "train"]
    rows += [r for r in extra if r["split"] == "train" and r["clips"]]
    assert len(rows) == len({r["video_id"] for r in rows}) == 1749
    return rows


def compress(x):
    cmd = [os.environ["FFMPEG"], "-loglevel", "error", "-threads", "1", "-filter_threads", "1"]
    def pipe(args, data):
        return subprocess.run(cmd + args.split() + ["pipe:1"], input=data,
                              stdout=subprocess.PIPE, check=True).stdout
    stream = pipe("-f rawvideo -pix_fmt rgb24 -s 224x224 -r 8 -i pipe:0 "
                  "-c:v libx264 -threads 1 -pix_fmt yuv420p -preset ultrafast -b:v 80k -f h264",
                  x.tobytes())
    raw = pipe("-f h264 -i pipe:0 -threads 1 -pix_fmt rgb24 -f rawvideo", stream)
    return np.frombuffer(raw, np.uint8).reshape(x.shape)


def variant(x, path, kind):
    if kind in ("720", "480"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        if h > int(kind):
            y = face_crops(path, int(kind))
            if len(y):
                return kind, y
        # Never upscale low-resolution sources to simulate degradation.
        kind = "backlight"
    if kind == "h264":
        return kind, compress(x)
    if kind == "crop":
        return kind, np.stack([cv2.resize(f[10:-10, 10:-10], (224, 224))
                               for f in x.reshape(-1, 224, 224, 3)]).reshape(x.shape)
    if kind == "backlight":
        y, z = np.mgrid[-112:112, -112:112]
        edge = np.clip(((z/86)**2 + (y/106)**2 - .55)*1.5, 0, 1)[..., None]
        out = x * (.48 + .68*edge) + 55*edge
    else:
        gamma, shift = (.77, 12) if kind == "bright" else (1.4, -10)
        out = 255*(x.astype(np.float32)/255)**gamma + shift
    return kind, out.clip(0, 255).astype(np.uint8)


class Encoder:
    def __init__(self):
        self.x = embed.load_encoder()
        self.m = moon.load_encoder()
        config = json.loads((CACHE / "preprocessor_config.json").read_text())
        self.stats = [torch.tensor(config[k], device="cuda") for k in ("image_mean", "image_std")]
        self.calls = 0

    def __call__(self, crops):
        self.calls += 1
        frames = normalize(crops)
        x = embed.encode(self.x, frames, *self.stats)
        m = moon.encode(self.m, frames, self.calls)
        return np.concatenate([x[k] for k in KEYS] + [m])


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows = train_rows()
    DEST.mkdir(exist_ok=True)
    kinds = ["bright", "dark", "backlight", "crop", "720", "480", "h264"]
    order = np.random.default_rng(42).permutation(len(rows))
    encoder = Encoder()
    start = time.monotonic()
    counts = Counter()
    with zipfile.ZipFile("D:/dfdc_train_part_01.zip") as archive:
        for i, j in enumerate(order, 1):
            r = rows[j]
            assert r["split"] == "train"
            key = r["video_id"]
            dest = DEST / (key + ".npz")
            if dest.exists():
                with np.load(dest) as d:
                    counts[str(d["kind"])] += 1
                continue
            assert shutil.disk_usage(DEST).free > 120_000_000
            with tempfile.TemporaryDirectory(dir=DEST) as tmp:
                if "filename" in r:
                    path = Path(tmp) / "input.mp4"
                    member = archive.getinfo("dfdc_train_part_1/" + r["filename"])
                    assert member.file_size < shutil.disk_usage(DEST).free - 100_000_000
                    path.write_bytes(archive.read(member))
                    x = face_crops(path)
                else:
                    path = ROOT / r["path"]
                    x = np.load(CACHE / (key + ".npy"))
                kind, y = variant(x, path, kinds[(i-1) % len(kinds)])
                vectors = np.stack([encoder(x), encoder(y)])
                temp = Path(tmp) / "pair.npz"
                np.savez(temp, features=vectors, kind=kind)
                temp.replace(dest)
            counts[kind] += 1
            if i <= 10 or i % 50 == 0:
                print(i, round(time.monotonic()-start, 1), counts)
    print("done", counts)


if __name__ == "__main__":
    main()
