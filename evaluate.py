"""Evaluate the trained CNN, the feature head and their ensemble.

Video-level accuracy/AUC/F1/confusion and per-manipulation accuracy.
The ensemble weight and the decision threshold are chosen on the
VALIDATION split only; the test split is evaluated once with those values.

Usage:
    python evaluate.py --manifest data/manifest.csv \
        --cache cache/ppg/chrom256-v1 --ckpt model/best.pt \
        --split val  --out results/metrics_val.json
    python evaluate.py ... --split test --out results/metrics.json
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.cnn import PPGCNN, load_cache, normalize_map  # noqa: E402
from model.features import FeatureHead, video_features  # noqa: E402


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cnn_scores(rows, cache_dir, model):
    out = []
    model.eval()
    for r in rows:
        cf = os.path.join(cache_dir, r["video_id"] + ".npz")
        if not os.path.exists(cf):
            out.append(np.nan)
            continue
        c = load_cache(cf)
        maps = c["maps"]
        probs = []
        with torch.no_grad():
            for s in range(maps.shape[0]):
                x = torch.tensor(normalize_map(maps[s, 0]).reshape(1, 1, 128, 64),
                                  dtype=torch.float32)
                probs.append(float(model(x)[0].item()))
        out.append(float(np.mean(probs)) if probs else np.nan)
    return np.asarray(out, dtype=np.float64)


def feature_matrix(rows, cache_dir, use_raw=True):
    X = []
    for r in rows:
        cf = os.path.join(cache_dir, r["video_id"] + ".npz")
        if not os.path.exists(cf):
            X.append(None)
            continue
        X.append(video_features(load_cache(cf), use_raw=use_raw))
    return X


def auc_score(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    s = np.asarray(s)
    ok = np.isfinite(s)
    if len(np.unique(y[ok])) < 2:
        return None
    return float(roc_auc_score(y[ok], s[ok]))


def choose_threshold(y, s):
    """Youden-index threshold."""
    y = np.asarray(y)
    s = np.asarray(s)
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
        if j > best_j + 1e-9:
            best_j, best_t = j, float(t)
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="D:\\heartbeat\\data\\manifest.csv")
    ap.add_argument("--cache", default="D:\\heartbeat\\cache\\ppg\\chrom256-v1")
    ap.add_argument("--ckpt", default="D:\\heartbeat\\model\\best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="D:\\heartbeat\\results\\metrics_val.json")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--no-raw", action="store_true",
                    help="ablation: drop raw amplitude features")
    args = ap.parse_args()

    rows = [r for r in load_manifest(args.manifest)
            if os.path.exists(os.path.join(args.cache, r["video_id"] + ".npz"))]
    if not rows:
        print("ERROR: no cached videos")
        return
    y = np.asarray([int(r["label"]) for r in rows])
    splits = np.asarray([r["split"] for r in rows])

    # CNN scores
    if args.no_cnn:
        cnn = np.full(len(rows), np.nan)
    else:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model = PPGCNN(mode=cfg.get("mode", "cpu"),
                       dropout=cfg.get("dropout", 0.5), sigmoid=True)
        model.load_state_dict(ckpt["model_state"])
        cnn = cnn_scores(rows, args.cache, model)

    feats = feature_matrix(rows, args.cache, use_raw=not args.no_raw)
    have = np.asarray([f is not None for f in feats])
    X = np.stack([f for f in feats if f is not None])

    tr = have & (splits == "train")
    va = have & (splits == "val")
    te = have & (splits == args.split) if args.split != "val" else va

    head = FeatureHead().fit(X[tr], y[tr])
    head_all = np.full(len(rows), np.nan)
    head_all[have] = head.predict_proba(X)

    # ensemble weight on validation only
    best_w, best_auc = 0.5, -1.0
    if np.isfinite(cnn).any():
        for w in np.linspace(0, 1, 21):
            s = w * cnn[va] + (1 - w) * head_all[va]
            a = auc_score(y[va], s)
            if a is not None and a > best_auc:
                best_auc, best_w = a, float(w)
    else:
        best_w = 0.0

    ens = best_w * cnn + (1 - best_w) * head_all
    va_ok = va & np.isfinite(ens)
    thr = choose_threshold(y[va_ok], ens[va_ok]) if va_ok.any() else 0.5

    def report(mask, name, s):
        from sklearn.metrics import f1_score
        mask = mask & np.isfinite(s)
        yy = y[mask]
        ss = s[mask]
        pred = (ss >= thr).astype(int)
        acc = float(np.mean(pred == yy)) if len(yy) else 0.0
        a = auc_score(yy, ss)
        f1 = float(f1_score(yy, pred, zero_division=0)) if len(yy) else 0.0
        cm = np.zeros((2, 2), dtype=int)
        for t, p in zip(yy, pred):
            cm[t, p] += 1
        per = {}
        for r, p in zip([r for r, m in zip(rows, mask) if m], pred):
            d = per.setdefault(r["manipulation"], {"correct": 0, "total": 0})
            d["total"] += 1
            d["correct"] += int(p == int(r["label"]))
        return {"name": name, "n": int(mask.sum()), "accuracy": acc,
                "auc": a, "f1": f1, "confusion_matrix": cm.tolist(),
                "per_manipulation": per}

    metrics = {
        "split": args.split,
        "threshold": thr,
        "ensemble_weight_cnn": best_w,
        "val_auc_ensemble": auc_score(y[va], ens[va]) if va.any() else None,
        "val_auc_cnn": auc_score(y[va], cnn[va]) if va.any() else None,
        "val_auc_head": auc_score(y[va], head_all[va]) if va.any() else None,
        "split_sizes": {"train": int((splits == "train").sum()),
                         "val": int((splits == "val").sum()),
                         "test": int((splits == "test").sum())},
        "results": {
            "cnn": report(te, "cnn", cnn) if np.isfinite(cnn[te]).any() else None,
            "head": report(te, "head", head_all),
            "ensemble": report(te, "ensemble", ens),
        },
        "checkpoint": args.ckpt,
        "cache": args.cache,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # append measured numbers to the loop log
    try:
        import datetime
        lp = os.path.join(os.path.dirname(args.out) or ".", "loop_log.json")
        entries = []
        if os.path.exists(lp):
            try:
                entries = json.load(open(lp, encoding="utf-8"))
            except Exception:
                entries = []
        if not isinstance(entries, list):
            entries = []
        entries.append({
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "stage": "evaluate",
            "split": args.split,
            "hypothesis": "frozen val protocol",
            "change": {"ensemble_weight_cnn": best_w,
                        "threshold": thr},
            "val_auc_cnn": metrics["val_auc_cnn"],
            "val_auc_head": metrics["val_auc_head"],
            "val_auc_ensemble": metrics["val_auc_ensemble"],
            "split_accuracy_ensemble": metrics["results"]["ensemble"]["accuracy"],
            "split_auc_ensemble": metrics["results"]["ensemble"]["auc"],
            "n": metrics["results"]["ensemble"]["n"],
        })
        json.dump(entries, open(lp, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        print("loop log error", e)
    print(json.dumps({k: metrics[k] for k in
                      ("split", "threshold", "ensemble_weight_cnn",
                       "val_auc_ensemble", "val_auc_cnn", "val_auc_head",
                       "split_sizes")}, indent=2))
    for k, v in metrics["results"].items():
        if v:
            print(k, "acc", round(v["accuracy"], 3), "auc", v["auc"], "f1", round(v["f1"], 3))


if __name__ == "__main__":
    main()
