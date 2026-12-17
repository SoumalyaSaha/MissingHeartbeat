"""Evaluate the trained model on local camera clips.

Expected layout: a directory of clips named real_* or fake_*
(e.g. real_01.mp4, fake_03.webm). Uses the same PPG extraction and CNN as
the backend, prints a per-clip table and a confusion matrix.

Usage: python tools/camera_eval.py --dir D:\datasets\camera_test
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = "D:\\heartbeat"
sys.path.insert(0, ROOT)

from model.cnn import PPGCNN, normalize_map  # noqa: E402
from ppg.extract import extract_ppg  # noqa: E402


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
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "camera_eval.json"))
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
        if os.path.splitext(f)[1].lower() not in (".mp4", ".webm", ".mov", ".avi"):
            continue
        y = label_of(f)
        if y is None:
            continue
        try:
            res = extract_ppg(os.path.join(args.dir, f), video_id=f,
                              cache_dir=args.cache)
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
        rows.append({"file": f, "label": y, "prob_fake": p,
                     "coherence": float(res["coherence"])})
        print(f"{f:40s} true={'FAKE' if y else 'REAL'} p_fake={p:.3f}")

    if rows:
        cm = np.zeros((2, 2), dtype=int)
        for r in rows:
            cm[r["label"], int(r["prob_fake"] >= 0.5)] += 1
        acc = float(np.mean([int(r["prob_fake"] >= 0.5) == r["label"] for r in rows]))
        import json
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"n": len(rows), "accuracy": acc, "confusion_matrix": cm.tolist(),
                   "rows": rows}, open(args.out, "w"), indent=2)
        print("accuracy", round(acc, 3), "n", len(rows))
        print("confusion matrix (rows=true REAL/FAKE, cols=pred REAL/FAKE):")
        print(cm)


if __name__ == "__main__":
    main()
