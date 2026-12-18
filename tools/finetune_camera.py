"""Head-only fine-tune experiment on 6 camera clips.

Train ONLY on real_1..3 + fake_1..3 (backbone frozen, fc/out trained).
Two learning rates (1e-4, 3e-5) with weight decay; the LR and epoch count
are chosen by leave-one-clip-out (LOCO) on those 6 clips.
Held-out: real_4/5 + fake_4/5 - evaluated once at the end.

Accept only if held-out >= 3/4 correct AND dataset validation AUC drops
<= 0.02 vs the baseline (0.531).

Usage: python tools/finetune_camera.py
"""

import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = "D:\\heartbeat"
sys.path.insert(0, ROOT)

from model.cnn import PPGCNN, load_cache, normalize_map  # noqa: E402

TRAIN_CLIPS = ["real_1", "real_2", "real_3", "fake_1", "fake_2", "fake_3"]
HELD_OUT = ["real_4", "real_5", "fake_4", "fake_5"]
LRS = [1e-4, 3e-5]
WD = 1e-2
MAX_EPOCHS = 30
VAL_AUC_BASELINE = 0.5312769628990509
MAX_AUC_DROP = 0.02


def clip_map(clip, cache_dir):
    c = load_cache(os.path.join(cache_dir, clip + ".npz"))
    return normalize_map(c["maps"][0, 0]).reshape(1, 1, 128, 64)


def clip_label(clip):
    return 1 if clip.startswith("fake") else 0


def new_head_model(base_state):
    model = PPGCNN(mode="cpu", dropout=0.5, sigmoid=False)
    model.load_state_dict(base_state)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.") or name.startswith("out.")
    model.eval()
    return model


def train_head(base_state, clips, cache_dir, lr, epochs):
    """Train the head on `clips`; returns the model and per-epoch snapshots."""
    model = new_head_model(base_state)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=lr, weight_decay=WD)
    crit = nn.BCEWithLogitsLoss()
    xs = [torch.tensor(clip_map(c, cache_dir)) for c in clips]
    ys = [torch.tensor(float(clip_label(c))) for c in clips]
    snaps = []
    for ep in range(epochs):
        model.train()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            loss = crit(model(x).squeeze(), y)
            loss.backward()
            opt.step()
        snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    return model, snaps


def predict_with_snapshot(base_state, snap, clip, cache_dir):
    model = new_head_model(base_state)
    model.load_state_dict(snap, strict=False)
    model.eval()
    with torch.no_grad():
        return float(torch.sigmoid(model(torch.tensor(clip_map(clip, cache_dir))))[0])


def dataset_val_auc(model, cache_dir, manifest="D:\\heartbeat\\data\\manifest.csv"):
    import csv
    rows = [r for r in csv.DictReader(open(manifest, encoding="utf-8"))
            if r["split"] == "val"]
    model.eval()
    y, p = [], []
    with torch.no_grad():
        for r in rows:
            cf = os.path.join(cache_dir, r["video_id"] + ".npz")
            if not os.path.exists(cf):
                continue
            c = load_cache(cf)
            probs = [float(torch.sigmoid(model(
                torch.tensor(normalize_map(c["maps"][s, 0]).reshape(1, 1, 128, 64))))[0])
                for s in range(c["maps"].shape[0])]
            p.append(float(np.mean(probs)))
            y.append(int(r["label"]))
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="D:\\heartbeat\\cache\\ppg\\camera")
    ap.add_argument("--ckpt", default="D:\\heartbeat\\model\\best.pt")
    ap.add_argument("--out", default="D:\\heartbeat\\model\\best_camera_ft.pt")
    args = ap.parse_args()

    d = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_state = d["model_state"]

    results = {}
    for lr in LRS:
        folds = {}
        for clip in TRAIN_CLIPS:
            others = [c for c in TRAIN_CLIPS if c != clip]
            _, snaps = train_head(base_state, others, args.cache, lr, MAX_EPOCHS)
            folds[clip] = [predict_with_snapshot(base_state, s, clip, args.cache)
                           for s in snaps]
        accs = []
        margins = []
        for ep in range(MAX_EPOCHS):
            correct, margin = 0, 0.0
            for clip in TRAIN_CLIPS:
                p = folds[clip][ep]
                correct += int((1 if p >= 0.5 else 0) == clip_label(clip))
                margin += abs(p - 0.5)
            accs.append(correct / len(TRAIN_CLIPS))
            margins.append(margin / len(TRAIN_CLIPS))
        best_ep = int(np.argmax([a + 0.01 * m for a, m in zip(accs, margins)]))
        results[lr] = {"loco_acc": accs[best_ep], "margin": margins[best_ep],
                        "epochs": best_ep + 1}
        print(f"lr {lr}: LOCO acc {accs[best_ep]:.2f} at epoch {best_ep+1} "
              f"(margin {margins[best_ep]:.3f})")

    best_lr = max(LRS, key=lambda lr: (results[lr]["loco_acc"],
                                       results[lr]["margin"]))
    best_ep = results[best_lr]["epochs"]
    print("chosen:", best_lr, "epochs", best_ep)

    model, snaps = train_head(base_state, TRAIN_CLIPS, args.cache, best_lr, best_ep)
    model.load_state_dict(snaps[-1])
    model.eval()

    held_correct = 0
    print("held-out (untouched until now):")
    with torch.no_grad():
        for clip in HELD_OUT:
            p = float(torch.sigmoid(model(torch.tensor(clip_map(clip, args.cache))))[0])
            pred = 1 if p >= 0.5 else 0
            ok = pred == clip_label(clip)
            held_correct += int(ok)
            print(f"  {clip:8s} true={'FAKE' if clip_label(clip) else 'REAL'} "
                  f"p_fake={p:.3f} pred={'FAKE' if pred else 'REAL'} "
                  f"{'OK' if ok else 'WRONG'}")

    val_auc = dataset_val_auc(model, "D:\\heartbeat\\cache\\ppg\\chrom256-v1")
    drop = VAL_AUC_BASELINE - val_auc if val_auc is not None else None
    accepted = bool(held_correct >= 3 and drop is not None and drop <= MAX_AUC_DROP)
    print(f"held-out {held_correct}/4, dataset val AUC {val_auc:.3f} "
          f"(baseline {VAL_AUC_BASELINE:.3f}, drop {drop:.3f}) -> "
          f"{'ACCEPT' if accepted else 'DISCARD'}")

    if accepted:
        torch.save({"model_state": model.state_dict(),
                    "config": {"fine_tuned": "camera-head", "lr": best_lr,
                                "epochs": best_ep,
                                "held_out_correct": held_correct,
                                "dataset_val_auc": val_auc}}, args.out)
        print("saved", args.out)

    entry = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
             "stage": "camera_head_finetune",
             "hypothesis": "head-only fine-tune on 6 camera clips improves camera verdicts",
             "change": {"lrs": LRS, "weight_decay": WD,
                         "loco": {str(k): v for k, v in results.items()}},
             "held_out_correct": held_correct,
             "dataset_val_auc": val_auc,
             "dataset_val_auc_baseline": VAL_AUC_BASELINE,
             "accepted": accepted}
    lp = os.path.join(ROOT, "results", "loop_log.json")
    entries = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else []
    entries.append(entry)
    json.dump(entries, open(lp, "w", encoding="utf-8"), indent=2)
    json.dump(entry, open(os.path.join(ROOT, "results", "camera_finetune.json"), "w"),
              indent=2)


if __name__ == "__main__":
    main()
