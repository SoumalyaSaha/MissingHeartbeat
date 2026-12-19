"""Task 2: search ensemble weight, threshold and abstain band.

Objective: minimise confident errors at a fixed coverage.  Because the DFDC
sample is 323 fake / 77 real, the headline objective is class-balanced
(mean of the confident false-negative and false-positive rates over all
class members); the raw error count is reported alongside it.

Selection uses the pooled 822 validation videos.  Leave-one-dataset-out
stability and the held-out camera clips are reported, never used to select.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

OUT = common.ROOT / "results" / "calibration" / "search.json"

W_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)
T_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
B_GRID = np.array([0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30])
TARGETS = [0.80, 0.85, 0.90, 0.95]


def load_scores(kind):
    data = []
    for ds in common.datasets():
        px, pm, _ = common.scores(ds, kind, 1.0)  # px only
        _, _, _ = common.scores(ds, kind, 0.0)    # pm only
        data.append({"ds": ds, "px": px, "pm": pm})
    return data


def pooled_auc(data, w):
    y = np.concatenate([d["ds"]["y"] for d in data])
    m = np.concatenate([d["ds"]["have"] for d in data])
    p = np.concatenate([w * d["px"] + (1 - w) * d["pm"] for d in data])
    return common.auc(y, p, m)


def berr(y, conf, pred, mask):
    fake = mask & (y == 1)
    real = mask & (y == 0)
    fn = int((conf & fake & ~pred).sum())
    fp = int((conf & real & pred).sum())
    return 0.5 * (fn / max(int(fake.sum()), 1) + fp / max(int(real.sum()), 1)), fn, fp


def evaluate(data, w, t, b):
    ys, ps, ms, idx = [], [], [], []
    for i, d in enumerate(data):
        ys.append(d["ds"]["y"])
        ms.append(d["ds"]["have"])
        ps.append(w * d["px"] + (1 - w) * d["pm"])
        idx.append(np.full(len(d["ds"]["y"]), i))
    y, p, m, idx = map(np.concatenate, (ys, ps, ms, idx))
    conf = m & (np.abs(p - t) > b)
    pred = p > t
    pooled = berr(y, conf, pred, m)
    per = []
    for i, d in enumerate(data):
        part = idx == i
        per.append(berr(y[part], conf[part], pred[part], m[part]))
    return {
        "w": float(w), "threshold": float(t), "band": float(b),
        "coverage": float(conf.sum() / m.sum()),
        "confident": int(conf.sum()),
        "errors": int((conf & (pred != y)).sum()),
        "balanced_error": float(pooled[0]),
        "fn": pooled[1], "fp": pooled[2],
        "per_dataset": [
            {
                "name": d["ds"]["name"],
                "coverage": float(conf[idx == i].sum() / max(int(m[idx == i].sum()), 1)),
                "errors": int((conf & (pred != y) & (idx == i)).sum()),
                "balanced_error": float(per[i][0]),
                "fn": per[i][1], "fp": per[i][2],
            }
            for i, d in enumerate(data)
        ],
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report = {"grid": {"weights": W_GRID.tolist(), "thresholds": T_GRID.tolist(),
                       "bands": B_GRID.tolist()}, "targets": TARGETS, "heads": {}}

    for kind in ("deployed", "ff_rtfs"):
        data = load_scores(kind)
        print(f"\n=== {kind} heads")
        # Threshold-independent weight scan.
        weights = []
        for w in W_GRID:
            row = {"w": float(w), "pooled_auc": pooled_auc(data, w)}
            for d in data:
                ds = d["ds"]
                p = w * d["px"] + (1 - w) * d["pm"]
                row[ds["name"]] = common.auc(ds["y"], p, ds["have"])
            weights.append(row)
        best_w = max(weights, key=lambda r: r["pooled_auc"])
        print("AUC-optimal weight:", best_w)
        report["heads"][kind] = {"weight_scan": weights, "auc_best_weight": best_w,
                                 "selected": {}}

        # Grid search per coverage target.
        for target in TARGETS:
            best_pooled, best_robust = None, None
            for w in W_GRID:
                for t in T_GRID:
                    for b in B_GRID:
                        if b == 0.0 and t in (0.05, 0.95):
                            continue
                        r = evaluate(data, w, t, b)
                        if r["coverage"] + 1e-12 < target:
                            continue
                        key = (r["balanced_error"], r["errors"], -r["coverage"])
                        if best_pooled is None or key < best_pooled[0]:
                            best_pooled = (key, r)
                        robust = max(x["balanced_error"] for x in r["per_dataset"])
                        rkey = (robust, r["balanced_error"], r["errors"], -r["coverage"])
                        if best_robust is None or rkey < best_robust[0]:
                            best_robust = (rkey, r)
            if best_pooled is None:
                print(f"target {target}: no setting reaches coverage")
                continue
            print(f"\ntarget coverage >= {target:.2f}")
            for label, pick in (("pooled-best", best_pooled[1]),
                                ("robust-best", best_robust[1])):
                print(f"  {label}: w={pick['w']:.2f} t={pick['threshold']:.2f} "
                      f"band={pick['band']:.2f} cov={pick['coverage']:.3f} "
                      f"conf={pick['confident']} err={pick['errors']} "
                      f"BER={pick['balanced_error']:.4f} "
                      f"(fn={pick['fn']} fp={pick['fp']})")
                for part in pick["per_dataset"]:
                    print(f"      {part['name']:<18} cov={part['coverage']:.3f} "
                          f"err={part['errors']:>4} BER={part['balanced_error']:.4f} "
                          f"fn={part['fn']:>4} fp={part['fp']:>3}")
            report["heads"][kind]["selected"][str(target)] = {
                "pooled_best": best_pooled[1], "robust_best": best_robust[1]}

        # Leave-one-dataset-out stability for the primary 0.80 target.
        loo = {}
        for held in range(len(data)):
            train = [d for i, d in enumerate(data) if i != held]
            best = None
            for w in W_GRID:
                for t in T_GRID:
                    for b in B_GRID:
                        if b == 0.0 and t in (0.05, 0.95):
                            continue
                        r = evaluate(train, w, t, b)
                        if r["coverage"] + 1e-12 < 0.80:
                            continue
                        key = (r["balanced_error"], r["errors"], -r["coverage"])
                        if best is None or key < best[0]:
                            best = (key, r)
            held_ds = data[held]["ds"]
            p = best[1]["w"] * data[held]["px"] + (1 - best[1]["w"]) * data[held]["pm"]
            conf = held_ds["have"] & (np.abs(p - best[1]["threshold"]) > best[1]["band"])
            pred = p > best[1]["threshold"]
            b_err, fn, fp = berr(held_ds["y"], conf, pred, held_ds["have"])
            loo[held_ds["name"]] = {
                "selected": {k: best[1][k] for k in ("w", "threshold", "band", "coverage")},
                "held_coverage": float(conf.sum() / held_ds["have"].sum()),
                "held_errors": int((conf & (pred != held_ds["y"])).sum()),
                "held_balanced_error": float(b_err),
                "held_fn": fn, "held_fp": fp,
            }
            print(f"LOO held {held_ds['name']}: {loo[held_ds['name']]}")
        report["heads"][kind]["leave_one_dataset_out_080"] = loo

    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
