"""Train the CAN-style raw+difference attention model on cached frame clips.

Usage:
    python train_can.py --manifest data/manifest.csv --frames cache/frames \
        --out model/can_best.pt --epochs 40 --batch 32 --lr 1e-3

Early stop on validation AUC; keeps the best-val checkpoint only; logs the
train/val AUC gap to results/loop_log.json.
"""

import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.can import CAN, count_params  # noqa: E402


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_manifest(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def load_split(manifest, frames_dir):
    out = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for r in manifest:
        p = os.path.join(frames_dir, r["video_id"] + ".npy")
        if not os.path.exists(p):
            continue
        clip = np.load(p).astype(np.float32) / 255.0
        clip = np.stack([clip] * 3, axis=1)  # [T,3,64,64]
        clip = (clip - 0.5) / 0.25
        x, y = out[r["split"]]
        x.append(clip)
        y.append(int(r["label"]))
    return {k: (np.asarray(v[0], dtype=np.float32), np.asarray(v[1]))
            for k, v in out.items()}


def roc_auc(y, s):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def augment(clip, rng):
    if rng.random() < 0.5:
        clip = clip[:, :, :, ::-1]
    if rng.random() < 0.5:
        clip = clip + rng.normal(0, 0.02, clip.shape).astype(np.float32)
    return clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="D:\\heartbeat\\data\\manifest.csv")
    ap.add_argument("--frames", default="D:\\heartbeat\\cache\\frames")
    ap.add_argument("--out", default="D:\\heartbeat\\model\\can_best.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--max-gap", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    set_seed(args.seed)
    data = load_split(load_manifest(args.manifest), args.frames)
    tx, ty = data["train"]
    vx, vy = data["val"]
    print(f"samples: train={len(tx)} val={len(vx)}")
    if len(tx) == 0 or len(vx) == 0 or len(np.unique(ty)) < 2:
        print("ERROR: need both classes in train and a non-empty val")
        return

    model = CAN(dropout=args.dropout)
    print("params", count_params(model))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    pos = max(int((ty == 1).sum()), 1)
    neg = max(int((ty == 0).sum()), 1)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(neg) / pos))

    rng = np.random.default_rng(args.seed)
    best_auc, no_improve, overfit, acc = None, 0, 0, 0.0
    train_auc = None
    gap = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(tx))
        total = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            xb = torch.tensor(np.stack([augment(tx[j], rng) for j in b]))
            if rng.random() < 0.5:  # temporal crop, same for the batch
                start = int(rng.integers(0, 4))
                xb = xb[:, start:start + 12]
            yb = torch.tensor(ty[b], dtype=torch.float32)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(torch.tensor(vx))).numpy()
            tp = torch.sigmoid(model(torch.tensor(tx))).numpy()
        auc = roc_auc(vy, vp)
        train_auc = roc_auc(ty, tp)
        acc = float(np.mean((vp >= 0.5).astype(int) == vy))
        gap = (train_auc - auc) if (train_auc is not None and auc is not None) else None
        print(f"epoch {epoch} loss {total/len(order):.4f} train_auc {train_auc} "
              f"val_auc {auc} val_acc {acc} gap {gap}", flush=True)
        if auc is not None and (best_auc is None or auc > best_auc):
            best_auc, no_improve = auc, 0
            prev = -1.0
            if os.path.exists(args.out):
                try:
                    prev = float(torch.load(args.out, map_location="cpu",
                                            weights_only=False).get("val_auc", -1.0))
                except Exception:
                    prev = -1.0
            if auc > prev:
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                torch.save({"model_state": model.state_dict(), "val_auc": auc,
                            "val_acc": acc, "train_auc": train_auc, "gap": gap,
                            "config": vars(args)}, args.out)
        else:
            no_improve += 1
        if gap is not None and gap > args.max_gap:
            overfit += 1
            if overfit >= 2:
                print("stop: overfit gap")
                break
        else:
            overfit = 0
        if no_improve >= args.patience:
            print("early stop")
            break

    try:
        import json, datetime
        lp = "D:\\heartbeat\\results\\loop_log.json"
        entries = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else []
        entries.append({"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                        "stage": "can_train", "note": args.note,
                        "change": vars(args), "val_auc": best_auc,
                        "val_acc": acc, "train_auc": train_auc, "gap": gap})
        json.dump(entries, open(lp, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        print("loop log error", e)


if __name__ == "__main__":
    main()
