"""Run from repository root. Only use the combined manifest's train and val rows."""
import csv
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

CACHE = Path("sandbox/cache")
ROOT = Path(os.getenv("VIDEO_ROOT", "D:/datasets"))


def rows():
    with open("data/manifest.csv", newline="") as f:
        data = [r for r in csv.DictReader(f) if r["split"] in ("train", "val")]
    for key in ("group_id", "path", "video_id"):
        assert not {r[key] for r in data if r["split"] == "train"}.intersection(
            r[key] for r in data if r["split"] == "val")
    assert len(set(r["video_id"] for r in data)) == len(data)
    assert all(r["path"].startswith(("ffpp/", "rtfs/")) for r in data)
    return data


def extract(r):
    dest = CACHE / (r["video_id"] + ".npy")
    if dest.exists():
        return
    np.save(dest, face_crops(ROOT / r["path"]))


def face_crops(path, height=None):
    net = cv2.FaceDetectorYN.create(str(CACHE / "face.onnx"), "", (320, 320), 0.65)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_N_THREADS, 1])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clips = []
    for frac in (.5, .2, .8):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frac*n)-16))
        crops = []
        for i in range(29):
            if not cap.grab():
                break
            if i % 4:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if height and h > height:
                frame = cv2.resize(frame, (round(w*height/h), height), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            scale = 480/max(h, w)
            small = cv2.resize(frame, None, fx=scale, fy=scale)
            net.setInputSize(small.shape[1::-1])
            faces = net.detect(small)[1]
            if faces is None:
                continue
            x, y, a, b = max(faces, key=lambda box: box[2]*box[3])[:4]/scale
            size = min(w, h, int(max(a, b)*1.28))
            l = int(np.clip(x+(a-size)/2, 0, w-size))
            t = int(np.clip(y+(b-size)/2, 0, h-size))
            crops.append(cv2.resize(frame[t:t+size, l:l+size], (224, 224))[:, :, ::-1])
        if len(crops) >= 4:
            clips.append(np.stack(crops)[np.linspace(0, len(crops)-1, 8).round().astype(int)])
    cap.release()
    return np.asarray(clips)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(extract, rows()), 1):
            if i % 50 == 0:
                print(i, flush=True)
    print("complete")
