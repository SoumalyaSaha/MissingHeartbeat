"""Evaluate the CAN checkpoint. Threshold chosen on validation only.

Usage: python evaluate_can.py --manifest data/manifest.csv \
    --frames cache/frames --ckpt model/can_best.pt --split val
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.can import CAN  # noqa: E402
from train_can import load_split, roc_auc  # noqa: E402


def choose_threshold(y, s):
    y = np.asarray(y)
    best_t, best_j = 0.5, -1e9
    for t in np.unique(s):
        pred = (s >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        if tp + fn == 0 or fp + tn == 0:
            continue
        j = tp / (tp + fn) - fp / (fp + tn)
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="D:\\heartbeat\\data\\manifest.csv")
    ap.add_argument("--frames", default="D:\\heartbeat\\cache\\frames")
    ap.add_argument("--ckpt", default="D:\\heartbeat\\model\\can_best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    model = CAN(dropout=cfg.get("dropout", 0.5))
    model.load_state_dict(d["model_state"])
    model.eval()
    data = load_split(csv.DictReader(open(args.manifest, newline="", encoding="utf-8")),
                      args.frames)
    vx, vy = data["val"]
    with torch.no_grad():
        vp = torch.sigmoid(model(torch.tensor(vx))).numpy()
    thr = choose_threshold(vy, vp)

    x, y = data[args.split]
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(x))).numpy()
    pred = (p >= thr).astype(int)
    from sklearn.metrics import f1_score
    cm = np.zeros((2, 2), dtype=int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    m = {"split": args.split, "n": int(len(y)), "threshold": thr,
         "val_auc": roc_auc(vy, vp), "accuracy": float(np.mean(pred == y)),
         "auc": roc_auc(y, p), "f1": float(f1_score(y, pred, zero_division=0)),
         "confusion_matrix": cm.tolist(), "checkpoint": args.ckpt}
    print(json.dumps(m, indent=2))
    if args.out:
        json.dump(m, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
