"""Validation-only check of a head-disagreement abstain gate.

Pre-specified setting (no tuning):
  * deployed appearance heads on the frozen validation embeddings;
  * conservative point: w = 0.50, threshold = 0.35, band = +/-0.15;
  * disagreement gate: if |p_XCLIP - p_MoonViT| > 0.25, force LOW CONFIDENCE.

Reports confident errors and coverage on the pooled 822 validation videos
(FF++/RTFS val 244, Celeb-DF v2 val 178, DFDC sample-400) and per dataset.
No owner clips are read, scored, or used to choose the gate.

Run from the repository root:
    python sandbox/calibration/disagreement_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

OUT = common.ROOT / "results" / "calibration" / "disagreement_gate.json"

WEIGHT = 0.50
THRESHOLD = 0.35
BAND = 0.15
MAX_DISAGREEMENT = 0.25
EXPECTED_N = 822


def metrics(y, have, p, conf):
    n = int(have.sum())
    fake = have & (y == 1)
    real = have & (y == 0)
    wrong = conf & ((p > THRESHOLD) != y)
    fn = int((wrong & fake).sum())
    fp = int((wrong & real).sum())
    fake_total = int(fake.sum())
    real_total = int(real.sum())
    errors = int(wrong.sum())
    confident = int(conf.sum())
    return {
        "n": n,
        "confident": confident,
        "coverage": round(float(confident / n), 6) if n else None,
        "errors": errors,
        "confident_error_rate": (
            round(float(errors / confident), 6) if confident else None),
        "errors_per_100": round(float(100.0 * errors / n), 4) if n else None,
        "fn": fn,
        "fp": fp,
        "fake_total": fake_total,
        "real_total": real_total,
        "balanced_error": round(float(
            0.5 * (fn / max(fake_total, 1) + fp / max(real_total, 1))
        ), 6) if n else None,
    }


def evaluate(y, have, px, pm, p):
    base_conf = have & (np.abs(p - THRESHOLD) > BAND)
    disagree = have & (np.abs(px - pm) > MAX_DISAGREEMENT)
    gate_conf = base_conf & ~disagree
    base = metrics(y, have, p, base_conf)
    gate = metrics(y, have, p, gate_conf)
    pred = p > THRESHOLD
    removed = base_conf & disagree
    removed_wrong = removed & (pred != y)
    removed_block = {
        "confident": int(removed.sum()),
        "correct": int((removed & ~removed_wrong).sum()),
        "errors": int(removed_wrong.sum()),
        "fn": int((removed_wrong & (y == 1)).sum()),
        "fp": int((removed_wrong & (y == 0)).sum()),
        "share_of_base_confident": (
            round(float(removed.sum() / base["confident"]), 6)
            if base["confident"] else None),
    }
    return {
        "base": base,
        "gate": gate,
        "removed_from_confident": removed_block,
        "all_disagreeing": {
            "n": int(disagree.sum()),
            "share_of_validation": round(float(disagree.sum() / have.sum()), 6),
            "already_abstaining": int((disagree & ~base_conf).sum()),
        },
        "delta": {
            "errors": int(gate["errors"] - base["errors"]),
            "coverage": round(float(gate["coverage"] - base["coverage"]), 6),
            "coverage_pp": round(
                float(100.0 * (gate["coverage"] - base["coverage"])), 2),
            "errors_pct": (
                round(float(100.0 * (gate["errors"] - base["errors"])
                            / base["errors"]), 2)
                if base["errors"] else None),
        },
    }


def main():
    data = common.datasets()
    arrays = []
    by_dataset = []
    for ds in data:
        px, pm, p = common.scores(ds, "deployed", WEIGHT)
        y, have = ds["y"], ds["have"]
        arrays.append((ds["name"], y, have, px, pm, p))
        row = {"name": ds["name"], **evaluate(y, have, px, pm, p)}
        by_dataset.append(row)

    y = np.concatenate([a[1] for a in arrays])
    have = np.concatenate([a[2] for a in arrays])
    px = np.concatenate([a[3] for a in arrays])
    pm = np.concatenate([a[4] for a in arrays])
    p = np.concatenate([a[5] for a in arrays])
    assert len(y) == EXPECTED_N and int(have.sum()) == EXPECTED_N, (
        len(y), int(have.sum()))
    pooled = evaluate(y, have, px, pm, p)
    assert pooled["base"]["errors"] == 164, pooled["base"]["errors"]
    assert round(pooled["base"]["coverage"], 3) == 0.815

    report = {
        "settings": {
            "heads": "deployed",
            "base_point": {
                "xclip_weight": WEIGHT,
                "threshold": THRESHOLD,
                "band": BAND,
            },
            "disagreement_gate": {
                "rule": "force LOW CONFIDENCE if |p_xclip - p_moon| > 0.25",
                "max_abs_xclip_minus_moon": MAX_DISAGREEMENT,
            },
            "validation_videos": int(have.sum()),
            "datasets": [
                {"name": a[0], "n": int(a[2].sum())} for a in arrays
            ],
            "note": ("Validation-only comparison; no owner clips were read, "
                     "scored, or used to tune the gate."),
        },
        "pooled": pooled,
        "by_dataset": by_dataset,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("                              n  base conf  base err  base cov  "
          "gate conf  gate err  gate cov   d_err   d_cov_pp")
    rows = [{"name": "POOLED", **pooled}] + by_dataset
    for r in rows:
        b, g = r["base"], r["gate"]
        print(f"{r['name']:<28}{r['base']['n']:>4} {b['confident']:>10} "
              f"{b['errors']:>9} {b['coverage']:>9.4f} {g['confident']:>10} "
              f"{g['errors']:>9} {g['coverage']:>9.4f} "
              f"{r['delta']['errors']:>+7} {r['delta']['coverage_pp']:>+9.2f}")
    print("pooled base FN/FP:", pooled["base"]["fn"], pooled["base"]["fp"],
          "| gate FN/FP:", pooled["gate"]["fn"], pooled["gate"]["fp"])
    print("pooled removed:", pooled["removed_from_confident"],
          "| all disagreeing:", pooled["all_disagreeing"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
