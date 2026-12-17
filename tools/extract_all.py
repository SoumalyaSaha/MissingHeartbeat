"""Extract PPG caches for all videos in one or more manifests.

Usage:
    python tools/extract_all.py --manifests data/manifest_ffpp.csv \
        data/manifest_rtfs.csv --data-root D:\datasets --workers 4

Skips videos whose cache already exists; resumable.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
import traceback

ROOT = "D:\\heartbeat"
sys.path.insert(0, ROOT)

CACHE = os.path.join(ROOT, "cache")
DATA_ROOT = "D:\\datasets"


def work(job):
    path, video_id, cache_dir = job
    try:
        if os.path.exists(os.path.join(cache_dir, video_id + ".npz")):
            return video_id, "cached"
        from ppg.extract import extract_ppg
        res = extract_ppg(path, video_id=video_id, cache_dir=cache_dir)
        return video_id, "ok n_seg=%d coh=%.3f" % (res["n_segments"], res["coherence"])
    except Exception as e:
        return video_id, "ERROR " + repr(e) + " " + traceback.format_exc()[-300:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+",
                    default=[os.path.join(ROOT, "data", "manifest_ffpp.csv"),
                             os.path.join(ROOT, "data", "manifest_rtfs.csv")])
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    jobs = []
    seen = set()
    for mf in args.manifests:
        if not os.path.exists(mf):
            print("missing manifest", mf)
            continue
        with open(mf, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vid = r["video_id"]
                if vid in seen:
                    continue
                seen.add(vid)
                path = os.path.join(args.data_root, r["path"])
                jobs.append((path, vid, args.cache))
    print("jobs:", len(jobs), flush=True)

    with mp.Pool(args.workers) as pool:
        for vid, status in pool.imap_unordered(work, jobs, chunksize=1):
            print(vid, status, flush=True)


if __name__ == "__main__":
    main()
