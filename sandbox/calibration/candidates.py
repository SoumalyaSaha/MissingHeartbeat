"""Compare candidate operating points on pooled validation + held-out demo clips.

The demo clips are the ten files in sandbox/demo_check.json (five Celeb-DF
originals, five real phone recordings) scored by the deployed model.  They
are a held-out sanity check, never used to select the operating point.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

DEMO = Path("D:/heartbeat/sandbox/demo_check.json")
OUT = common.ROOT / "results" / "calibration" / "candidates.json"

CANDIDATES = [
    ("shipped", 0.50, 0.49963460053677866, 0.10),
    ("rec80", 0.45, 0.20, 0.15),
    ("rec85", 0.35, 0.16, 0.10),
    ("mid", 0.50, 0.35, 0.15),
    ("conservative", 0.50, 0.35, 0.20),
]


def load_demo():
    data = json.loads(DEMO.read_text())
    rows = []
    for i in range(1, 6):
        rows.append((1, float(data[f"source_fake_{i}"]["verdict_score"])))
        rows.append((0, float(data[f"real_{i}"]["verdict_score"])))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def berr(y, conf, pred):
    fake, real = y == 1, y == 0
    fn = int((conf & fake & ~pred).sum())
    fp = int((conf & real & pred).sum())
    return 0.5 * (fn / max(int(fake.sum()), 1) + fp / max(int(real.sum()), 1)), fn, fp


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = []
    for ds in common.datasets():
        px, pm, _ = common.scores(ds, "deployed", 1.0)
        data.append((ds, px, pm))
    y_all = np.concatenate([d[0]["y"] for d in data])
    m_all = np.concatenate([d[0]["have"] for d in data])
    demo_y, demo_p = load_demo()

    report = {}
    print(f"{'setting':<14}{'w':>5}{'t':>7}{'band':>6}{'cov':>7}{'err':>5}"
          f"{'BER':>8}{'demo cov':>9}{'demo err':>9}{'demo FN':>8}{'demo FP':>8}")
    for name, w, t, b in CANDIDATES:
        p_all = np.concatenate([w * px + (1 - w) * pm for _, px, pm in data])
        conf = m_all & (np.abs(p_all - t) > b)
        pred = p_all > t
        b_err, fn, fp = berr(y_all, conf, pred)
        conf_d = np.abs(demo_p - t) > b
        pred_d = demo_p > t
        d_err, d_fn, d_fp = berr(demo_y, conf_d, pred_d)
        row = {
            "w": w, "threshold": t, "band": b,
            "coverage": float(conf.sum() / m_all.sum()),
            "errors": int((conf & (pred != y_all)).sum()),
            "balanced_error": float(b_err), "fn": fn, "fp": fp,
            "per_dataset": {},
            "demo_coverage": float(conf_d.mean()),
            "demo_errors": int((conf_d & (pred_d != demo_y)).sum()),
            "demo_fn": d_fn, "demo_fp": d_fp,
            "demo_fake_flagged": int((conf_d & (demo_y == 1) & pred_d).sum()),
            "demo_real_cleared": int((conf_d & (demo_y == 0) & ~pred_d).sum()),
            "demo_abstained": int((~conf_d).sum()),
        }
        for ds, px, pm in data:
            p = w * px + (1 - w) * pm
            c = ds["have"] & (np.abs(p - t) > b)
            pr = p > t
            e, f, g = berr(ds["y"], c, pr)
            row["per_dataset"][ds["name"]] = {
                "coverage": float(c.sum() / max(int(ds["have"].sum()), 1)),
                "errors": int((c & (pr != ds["y"])).sum()),
                "balanced_error": float(e), "fn": f, "fp": g,
            }
        report[name] = row
        print(f"{name:<14}{w:>5.2f}{t:>7.3f}{b:>6.2f}{row['coverage']:>7.3f}"
              f"{row['errors']:>5}{b_err:>8.4f}{row['demo_coverage']:>9.2f}"
              f"{row['demo_errors']:>9}{d_fn:>8}{d_fp:>8}"
              f"  fakeflag={row['demo_fake_flagged']} realclear={row['demo_real_cleared']}"
              f" abstain={row['demo_abstained']}")
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
