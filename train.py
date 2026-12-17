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
    """pos_weight for BCEWithLogitsLoss: n_negative / n_positive."""
    y = np.asarray(y)
    n_pos = max(int(np.sum(y == 1)), 1)
    n_neg = max(int(np.sum(y == 0)), 1)
    return torch.tensor(float(n_neg) / float(n_pos), dtype=torch.float32)


def roc_auc(y_true, probs):
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, probs))
    except Exception:
        return None


def augment_maps(x, rng, heavy=False):
    """Light augmentation: gaussian noise + time shift.

    heavy=True adds frequency-band dropout and amplitude scaling.
    """
    out = x.copy()
    for i in range(out.shape[0]):
        m = out[i]
        if rng.random() < 0.5:
            m = m + rng.normal(0, 0.05 * (m.std() + 1e-6), m.shape).astype(np.float32)
        if rng.random() < 0.5:
            m = np.roll(m, int(rng.integers(-8, 9)), axis=0)
        if heavy:
            if rng.random() < 0.3:
                f0 = int(rng.integers(0, 56))
                m[:, f0:f0 + 8] = 0.0
            if rng.random() < 0.3:
                m = m * float(rng.uniform(0.8, 1.2))
        out[i] = m
    return out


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
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="EMA decay for weights (0 disables)")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="cap training samples per class (0 = all)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-gap", type=float, default=0.15,
                    help="stop when train-val AUC gap exceeds this for 2 epochs")
    args = ap.parse_args()

    set_seed(args.seed)
    manifest = load_manifest(args.manifest)
    train_x, train_y, val_x, val_y = build_samples(manifest, args.cache)
    if len(train_x) == 0 or len(val_x) == 0:
        print("ERROR: no train/val samples", len(train_x), len(val_x))
        return
    print(f"samples: train={len(train_x)} val={len(val_x)}")

    if args.max_per_class > 0:
        rng = np.random.default_rng(args.seed)
        keep = []
        for c in (0, 1):
            idx = np.where(train_y == c)[0]
            if len(idx) > args.max_per_class:
                idx = rng.choice(idx, args.max_per_class, replace=False)
            keep.extend(idx.tolist())
        keep = np.asarray(sorted(keep))
        train_x, train_y = train_x[keep], train_y[keep]
        print(f"capped: train={len(train_x)} (max_per_class={args.max_per_class})")

    model = PPGCNN(mode=args.mode, dropout=args.dropout, sigmoid=False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    crit = nn.BCEWithLogitsLoss(pos_weight=class_weight_tensor(train_y))

    device = "cpu"
    model.to(device)

    best_auc = None
    epochs_no_improve = 0
    epochs_overfit = 0
    epoch = 0
    ema_state = None
    if args.ema > 0:
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    aug_rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train_x))
        total_loss = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            xb = train_x[b]
            if args.augment:
                xb = augment_maps(xb, aug_rng)
            xb = torch.tensor(xb, dtype=torch.float32).unsqueeze(1)
            yb = torch.tensor(train_y[b], dtype=torch.float32)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            if ema_state is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k in ema_state:
                            ema_state[k].mul_(args.ema).add_(v.detach(), alpha=1 - args.ema)
            total_loss += float(loss.detach()) * len(b)
        # validation + train AUC / accuracy
        model.eval()
        with torch.no_grad():
            probs = []
            for i in range(len(val_x)):
                x = torch.tensor(val_x[i:i + 1], dtype=torch.float32).unsqueeze(1)
                logits = model(x)
                probs.append(float(torch.sigmoid(logits[0]).item()))
            tr_probs = []
            for i in range(0, len(train_x), 64):
                xb = torch.tensor(train_x[i:i + 64], dtype=torch.float32).unsqueeze(1)
                tr_probs.extend(torch.sigmoid(model(xb)).tolist())
        probs = np.asarray(probs)
        yv = val_y
        auc = roc_auc(yv, probs)
        acc = float(np.mean((probs >= 0.5).astype(int) == yv))
        train_auc = roc_auc(train_y, np.asarray(tr_probs))
        gap = (train_auc - auc) if (train_auc is not None and auc is not None) else None
        print(f"epoch {epoch} loss {total_loss/len(order):.4f} "
              f"train_auc {train_auc} val_auc {auc} val_acc {acc} gap {gap}")

        if gap is not None and gap > args.max_gap:
            epochs_overfit += 1
        else:
            epochs_overfit = 0
        if epochs_overfit >= 2:
            print(f"stop: overfit gap {gap} > {args.max_gap} for 2 epochs")
            break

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
                                       "val_acc": acc, "train_auc": train_auc,
                                       "gap": gap,
                                       "weight_decay": args.weight_decay}}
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
                    f"wd={args.weight_decay} augment={args.augment} "
                    f"train_auc={train_auc} val_auc={best_auc} val_acc={acc} "
                    f"gap={gap}\n")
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
                        "patience": args.patience, "seed": args.seed,
                        "weight_decay": args.weight_decay,
                        "augment": args.augment, "ema": args.ema,
                        "max_per_class": args.max_per_class},
            "val_auc": best_auc,
            "val_acc": acc,
            "train_auc": train_auc,
            "gap": gap,
            "train_samples": int(len(train_x)),
            "val_samples": int(len(val_x)),
        })
        json.dump(entries, open(lp, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        print("loop log error", e)


if __name__ == "__main__":
    main()
