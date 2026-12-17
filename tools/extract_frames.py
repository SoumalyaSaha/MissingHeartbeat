"""Cache small frame clips for the CAN model.

For every manifest row, store 16 evenly spaced frames as uint8 grayscale
[16, 64, 64] in cache/frames/<video_id>.npy (resumable, skips existing).

Usage: python tools/extract_frames.py --workers 4
"""

import argparse
import csv
import multiprocessing as mp
import os

import cv2
import numpy as np

ROOT = "D:\\heartbeat"
DATA_ROOT = "D:\\datasets"
N_FRAMES = 16
SIZE = 64


def work(job):
    path, video_id, out_dir = job
    dest = os.path.join(out_dir, video_id + ".npy")
    if os.path.exists(dest):
        return video_id, "cached"
    try:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            cap.release()
            return video_id, "ERROR no frames"
        idxs = np.linspace(0, total - 1, N_FRAMES).astype(int)
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            frames.append(g)
        cap.release()
        if len(frames) < 4:
            return video_id, "ERROR too few frames"
        while len(frames) < N_FRAMES:
            frames.append(frames[-1])
        np.save(dest, np.stack(frames).astype(np.uint8))
        return video_id, "ok"
    except Exception as e:
        return video_id, "ERROR " + repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+",
                    default=[os.path.join(ROOT, "data", "manifest_ffpp.csv"),
                             os.path.join(ROOT, "data", "manifest_rtfs.csv")])
    ap.add_argument("--out", default=os.path.join(ROOT, "cache", "frames"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs, seen = [], set()
    for mf in args.manifests:
        for r in csv.DictReader(open(mf, newline="", encoding="utf-8")):
            if r["video_id"] in seen:
                continue
            seen.add(r["video_id"])
            jobs.append((os.path.join(DATA_ROOT, r["path"]), r["video_id"], args.out))
    print("jobs:", len(jobs), flush=True)
    with mp.Pool(args.workers) as pool:
        for vid, status in pool.imap_unordered(work, jobs, chunksize=4):
            print(vid, status, flush=True)


if __name__ == "__main__":
    main()
