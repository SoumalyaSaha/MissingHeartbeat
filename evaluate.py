"""Evaluate the trained model on a held-out split.

Video-level metrics: accuracy, AUC, F1, confusion matrix,
per-manipulation accuracy. Threshold is chosen on the validation split
only. Writes results/metrics.json.

Usage:
    python evaluate.py --manifest data/manifest.csv --cache cache \
        --ckpt model/best.pt --split test --out results/metrics.json
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.cnn import PPGCNN, load_cache, CoherenceBaseline, baseline_features, normalize_map  # noqa: E402


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def fit_baseline(manifest, cache_dir):
    """Fit the coherence baseline on TRAIN rows only (no leakage)."""
    X, y = [], []
    for row in manifest:
        if row["split"] != "train":
            continue
        cf = os.path.join(cache_dir, row["video_id"] + ".npz")
        if not os.path.exists(cf):
            continue
        c = load_cache(cf)
        X.append(baseline_features(c))
        y.append(int(row["label"]))
    if len(X) < 2:
        return None
    b = CoherenceBaseline(kind="logreg")
    b.fit(np.asarray(X), np.asarray(y))
    return b


def video_scores(manifest, cache_dir, model, baseline):
    """Per row: cnn_score (mean sigmoid prob over segment maps) and
    baseline_score (coherence-baseline logistic prob)."""
    out = []
    model.eval()
    for row in manifest:
        cf = os.path.join(cache_dir, row["video_id"] + ".npz")
        if not os.path.exists(cf):
            continue
        c = load_cache(cf)
        maps = c["maps"]
        probs = []
        with torch.no_grad():
            for s in range(maps.shape[0]):
                x = torch.tensor(normalize_map(maps[s, 0]).reshape(1, 1, 128, 64),
                                  dtype=torch.float32)
                p = model(x)
                probs.append(float(torch.sigmoid(p[0]).item()))
        cnn_score = float(np.mean(probs)) if len(probs) else 0.5
        if baseline is not None:
            feat = baseline_features(c).reshape(1, -1)
            bprob = float(baseline.predict_proba(feat)[0])
        else:
            bprob = 0.5
        out.append({"row": row, "cnn_score": cnn_score,
                     "baseline_score": bprob,
                     "score": (cnn_score + bprob) / 2.0})
    return out


def choose_threshold(y_true, scores):
    """Threshold maximizing Youden index (TPR - FPR)."""
    y = np.asarray(y_true)
    s = np.asarray(scores)
    best_t, best_j = None, -1e9
    for t in np.unique(s):
        pred = (s >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        if tp + fn == 0:
            continue
        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        j = tpr - fpr
        if j > best_j + 1e-9:
            best_j = j
            best_t = float(t)
    return float(best_t) if best_t is not None else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="D:\\heartbeat\\data\\manifest.csv")
    ap.add_argument("--cache", default="D:\\heartbeat\\cache")
    ap.add_argument("--ckpt", default="D:\\heartbeat\\model\\best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="D:\\heartbeat\\results\\metrics.json")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    ckpt = load_checkpoint(args.ckpt)
    cfg = ckpt.get("config", {})
    model = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5),
                   sigmoid=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    baseline = fit_baseline(manifest, args.cache)
    all_scores = video_scores(manifest, args.cache, model, baseline)

    # threshold on validation split only
    val_scores = [s for s in all_scores if s["row"]["split"] == "val"]
    if val_scores:
        threshold = choose_threshold([int(s["row"]["label"]) for s in val_scores],
                                      [s["score"] for s in val_scores])
    else:
        threshold = 0.5

    target = [s for s in all_scores if s["row"]["split"] == args.split]
    y_true, y_pred = [], []
    per_manip = {}
    cm = np.zeros((2, 2), dtype=int)
    scores_target = []
    for s in target:
        pred = 1 if s["score"] >= threshold else 0
        y = int(s["row"]["label"])
        y_true.append(y)
        y_pred.append(pred)
        cm[y, pred] += 1
        m = s["row"]["manipulation"]
        d = per_manip.setdefault(m, {"correct": 0, "total": 0})
        d["total"] += 1
        if pred == y:
            d["correct"] += 1
        scores_target.append(s["score"])

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float(np.mean(y_pred == y_true)) if len(y_true) else 0.0

    from sklearn.metrics import roc_auc_score, f1_score
    if len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, np.asarray(scores_target)))
        f1 = float(f1_score(y_true, y_pred, average="binary"))
    else:
        auc = None
        f1 = None

    metrics = {
        "split": args.split,
        "threshold": float(threshold),
        "n_videos": len(target),
        "accuracy": acc,
        "auc": auc,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "per_manipulation": {k: {"correct": v["correct"], "total": v["total"]}
                              for k, v in per_manip.items()},
        "split_sizes": {
            "train": sum(1 for r in manifest if r["split"] == "train"),
            "val": sum(1 for r in manifest if r["split"] == "val"),
            "test": sum(1 for r in manifest if r["split"] == args.split),
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
