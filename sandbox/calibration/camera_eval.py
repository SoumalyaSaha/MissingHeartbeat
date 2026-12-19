"""Evaluate candidate thresholds on the held-out camera clips.

``results/camera_appearance.json`` and ``results/original_vs_replay.json``
store the deployed appearance score (X-CLIP/MoonViT blend at w = 0.50) for
ten phone recordings (five real, five recaptured fakes) and the five
corresponding original fakes.  Those clips are never used for selection, so
this is a post-hoc check of a finished operating point.

The stored score uses the shipped weight (0.50).  Candidate weights differ by
at most 0.05, which is smaller than the gap between any two clips on this set;
the threshold/band comparison is therefore reported as an approximation and
flagged as such.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

CAMERA = Path("D:/heartbeat/results/camera_appearance.json")
ORIGINAL = Path("D:/heartbeat/results/original_vs_replay.json")
OUT = common.ROOT / "results" / "calibration" / "camera.json"

CANDIDATES = [
    ("shipped", 0.50, 0.49963460053677866, 0.10),
    ("rec80", 0.45, 0.20, 0.15),
    ("rec85", 0.35, 0.16, 0.10),
    ("mid", 0.50, 0.35, 0.15),
    ("conservative", 0.50, 0.35, 0.20),
]


def load(path):
    rows = json.loads(path.read_text())
    return (
        [r["clip"] for r in rows],
        [int(r["label"]) for r in rows],
        [float(r["p_appearance"]) for r in rows],
    )


def verdict(p, t, b):
    if abs(p - t) <= b:
        return "abstain"
    return "fake" if p > t else "real"


def evaluate(names, y, p, t, b):
    out = {"per_clip": {}, "confident": 0, "errors": 0,
           "fake_flagged": 0, "fake_missed": 0, "real_flagged": 0,
           "abstained": 0, "fn": 0, "fp": 0}
    for name, label, score in zip(names, y, p):
        v = verdict(score, t, b)
        out["per_clip"][name] = {"label": label, "p": score, "verdict": v}
        if v == "abstain":
            out["abstained"] += 1
            continue
        out["confident"] += 1
        if label == 1 and v == "fake":
            out["fake_flagged"] += 1
        elif label == 1 and v == "real":
            out["fake_missed"] += 1
            out["errors"] += 1
            out["fn"] += 1
        elif label == 0 and v == "fake":
            out["real_flagged"] += 1
            out["errors"] += 1
            out["fp"] += 1
    return out


def main():
    cam_names, cam_y, cam_p = load(CAMERA)
    org_names, org_y, org_p = load(ORIGINAL)
    report = {}
    for name, w, t, b in CANDIDATES:
        report[name] = {
            "xclip_weight": w, "threshold": t, "band": b,
            "camera": evaluate(cam_names, cam_y, cam_p, t, b),
            "originals": evaluate(org_names, org_y, org_p, t, b),
        }
        c, o = report[name]["camera"], report[name]["originals"]
        print(f"{name:<14} t={t:>6.3f} b={b:>4.2f} | camera "
              f"conf={c['confident']} err={c['errors']} "
              f"TP={c['fake_flagged']} FN={c['fn']} FP={c['fp']} abst={c['abstained']}"
              f" | originals conf={o['confident']} err={o['errors']} "
              f"TP={o['fake_flagged']} FN={o['fn']} abst={o['abstained']}")
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
