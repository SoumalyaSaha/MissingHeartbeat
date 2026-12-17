"""Train the PPG CNN.

Usage:
    python train.py --manifest data/manifest.csv --cache cache \
        --out model/best.pt --mode cpu --epochs 40 --batch 32 \
        --lr 1e-3 --dropout 0.5 --patience 5 --seed 42

Training: Adam, BCEWithLogitsLoss, batch 32, max 40 epochs,
early stop on validation AUC, class weighting, fixed seed.
Logs every run to results/runs.md.
"""

import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.cnn import PPGCNN, load_cache, normalize_map  # noqa: E402


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_samples(manifest, cache_dir):
    """Return (train_x, train_y, val_x, val_y) — one sample per PPG map."""
    train_x, train_y = [], []
    val_x, val_y = [], []
    for row in manifest:
        cache_file = os.path.join(cache_dir, row["video_id"] + ".npz")
        if not os.path.exists(cache_file):
            continue
        cache = load_cache(cache_file)
        maps = cache["maps"]  # (n_seg, 1, 128, 64)
        label = int(row["label"])
        split = row["split"]
        for s in range(maps.shape[0]):
            x = normalize_map(maps[s, 0])  # (128, 64)
            if split == "train":
                train_x.append(x)
                train_y.append(label)
            elif split == "val":
                val_x.append(x)
                val_y.append(label)
    return (np.asarray(train_x), np.asarray(train_y),
            np.asarray(val_x), np.asarray(val_y))


def class_weight_tensor(y):
    classes = np.unique(y)
    w = {}
    for c in classes:
        idx = np.where(y == c)[0]
        w[c] = len(y) / (len(classes) * len(idx))
    return torch.tensor([w[c] for c in y], dtype=torch.float32)


def roc_auc(y_true, probs):
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, probs))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="D:\\heartbeat\\data\\manifest.csv")
    ap.add_argument("--cache", default="D:\\heartbeat\\cache")
    ap.add_argument("--out", default="D:\\heartbeat\\model\\best.pt")
    ap.add_argument("--mode", default="cpu")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default="D:\\heartbeat\\results\\runs.md")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    set_seed(args.seed)
    manifest = load_manifest(args.manifest)
    train_x, train_y, val_x, val_y = build_samples(manifest, args.cache)
    if len(train_x) == 0 or len(val_x) == 0:
        print("ERROR: no train/val samples", len(train_x), len(val_x))
        return
    print(f"samples: train={len(train_x)} val={len(val_x)}")

    model = PPGCNN(mode=args.mode, dropout=args.dropout, sigmoid=False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.BCEWithLogitsLoss(weight=class_weight_tensor(train_y))

    device = "cpu"
    model.to(device)

    best_auc = None
    epochs_no_improve = 0
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train_x))
        total_loss = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            xb = torch.tensor(train_x[b], dtype=torch.float32)
            yb = torch.tensor(train_y[b], dtype=torch.float32)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(b)
        # validation AUC / accuracy
        model.eval()
        with torch.no_grad():
            probs = []
            for i in range(len(val_x)):
                x = torch.tensor(val_x[i:i + 1], dtype=torch.float32)
                logits = model(x)
                probs.append(float(torch.sigmoid(logits[0]).item()))
        probs = np.asarray(probs)
        yv = val_y
        auc = roc_auc(yv, probs)
        acc = float(np.mean((probs >= 0.5).astype(int) == yv))
        print(f"epoch {epoch} loss {total_loss/len(order):.4f} "
              f"val_auc {auc} val_acc {acc}")

        if auc is not None and (best_auc is None or auc > best_auc):
            best_auc = auc
            epochs_no_improve = 0
            # never overwrite a better checkpoint
            prev_auc = -1.0
            if os.path.exists(args.out):
                try:
                    prev = torch.load(args.out, map_location="cpu",
                                      weights_only=False)
                    prev_auc = float(prev.get("config", {}).get("val_auc") or -1.0)
                except Exception:
                    prev_auc = -1.0
            if auc > prev_auc:
                best_cfg = {"epoch": epoch, "model_state": model.state_dict(),
                            "config": {"mode": args.mode, "lr": args.lr,
                                       "batch": args.batch, "dropout": args.dropout,
                                       "seed": args.seed, "val_auc": auc,
                                       "val_acc": acc}}
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                torch.save(best_cfg, args.out)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print("early stop")
                break

    print("saved", args.out)
    # append to results/runs.md
    try:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(f"- run epochs={args.epochs} mode={args.mode} lr={args.lr} "
                    f"batch={args.batch} patience={args.patience} "
                    f"val_auc={best_auc} val_acc={acc}\n")
    except Exception as e:
        print("log error", e)

    # append structured loop log
    try:
        import json
        import datetime
        lp = os.path.join(os.path.dirname(args.log), "loop_log.json")
        entries = []
        if os.path.exists(lp):
            try:
                entries = json.load(open(lp, encoding="utf-8"))
            except Exception:
                entries = []
        entries.append({
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": args.note,
            "change": {"mode": args.mode, "lr": args.lr, "batch": args.batch,
                        "dropout": args.dropout, "epochs": args.epochs,
                        "patience": args.patience, "seed": args.seed},
            "val_auc": best_auc,
            "val_acc": acc,
            "train_samples": int(len(train_x)),
            "val_samples": int(len(val_x)),
        })
        json.dump(entries, open(lp, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        print("loop log error", e)


if __name__ == "__main__":
    main()
