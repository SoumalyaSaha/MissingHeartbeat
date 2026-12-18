"""Extract rPPG scores for all labeled camera clips.

For each real_*.mp4 / fake_*.mp4 in --dir: resample to 30 fps when the clip
has fewer frames than the 256-frame window (same helper as the backend),
run the project extraction and the deployed CNN, and record coherence,
per-ROI coherence and prob_fake.

Writes results/camera_scores.json.

Usage: python tools/camera_sweep.py --dir D:\datasets\camera_test
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = "D:\\heartbeat"
sys.path.insert(0, ROOT)

from model.cnn import PPGCNN, normalize_map  # noqa: E402
from ppg.extract import extract_ppg  # noqa: E402
from tools.camera_common import ensure_analyzable, probe  # noqa: E402

TARGET_FPS = 30.0


def label_of(name):
    low = name.lower()
    if low.startswith("real"):
        return 0
    if low.startswith("fake"):
        return 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="D:\\datasets\\camera_test")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "model", "best.pt"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache", "ppg", "camera"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "camera_scores.json"))
    args = ap.parse_args()

    d = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    model = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5),
                   sigmoid=True)
    model.load_state_dict(d["model_state"])
    model.eval()
    os.makedirs(args.cache, exist_ok=True)

    rows = []
    for f in sorted(os.listdir(args.dir)):
        if not f.endswith(".mp4"):
            continue
        y = label_of(f)
        if y is None:
            continue
        src = os.path.join(args.dir, f)
        fps0, n0 = probe(src)
        path = ensure_analyzable(src, os.path.join(ROOT, "cache", "resampled"))
        fps, n = probe(path)
        vid = os.path.splitext(f)[0]
        try:
            res = extract_ppg(path, video_id=vid, cache_dir=args.cache)
        except Exception as e:
            print(f, "SKIP", repr(e))
            continue
        probs = []
        with torch.no_grad():
            for s in range(res["maps"].shape[0]):
                x = torch.tensor(normalize_map(res["maps"][s, 0]).reshape(1, 1, 128, 64),
                                 dtype=torch.float32)
                probs.append(float(model(x)[0].item()))
        p = float(np.mean(probs)) if probs else 0.5
        rows.append({
            "clip": f,
            "label": y,
            "source": "whatsapp" if vid in ("real_3", "real_4") else "direct",
            "duration_s": round(n0 / fps0, 2) if fps0 else None,
            "analyzed_fps": round(fps, 2),
            "analyzed_frames": n,
            "prob_fake": p,
            "coherence": float(res["coherence"]),
            "roi_coherence": [float(v) for v in np.ravel(res["roi_coherence"])],
            "valid_frames": int(res.get("valid_frames", 0)),
        })
        print(f, "label", y, "p_fake", round(p, 3), "coh", round(res["coherence"], 3), flush=True)

    json.dump(rows, open(args.out, "w"), indent=2)
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()
