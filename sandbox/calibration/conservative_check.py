"""Follow-up Task 1: conservative operating point on held-out camera/source clips.

Scores exactly eleven named files with the deployed appearance ensemble
(sandbox/crops.py face crops -> sandbox/normalized.py -> deployed heads) and
applies three fixed operating points; no threshold is tuned on these clips.

Usage (worktree root, pinned transformers venv for MoonViT):
    D:/venv_calibration/Scripts/python.exe sandbox/calibration/conservative_check.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("D:/heartbeat_calibration")
OUT = ROOT / "results" / "calibration" / "conservative_check.json"
EMB = ROOT / "results" / "calibration" / "artifacts" / "conservative"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sandbox"))
sys.path.insert(0, str(ROOT / "sandbox" / "calibration"))

import common  # noqa: E402

# clip id, label (1=fake, 0=real), group, exact path
CLIPS = [
    *[(f"real_{i}", 0, "laptop_real" if i == 1 else "phone_real",
       Path(f"D:/datasets/camera_test/real_{i}.mp4")) for i in range(1, 6)],
    *[(f"source_fake_{i}", 1, "source_fake",
       Path(f"D:/replay_sources/source_fake_{i}.mp4")) for i in range(1, 6)],
    ("gen_prompt_indian_man", 1, "generative",
     Path("D:/generate a video of a indian man 257661 aki.mp4")),
]

SHIPPED = {"w": 0.50, "t": 0.49963460053677866, "band": 0.10}
CONSERVATIVE = {"w": 0.50, "t": 0.35, "band": 0.15}
REC80 = {"w": 0.45, "t": 0.20, "band": 0.15}


def verdict(p, setting):
    if abs(p - setting["t"]) <= setting["band"]:
        return "LOW CONFIDENCE"
    return "FAKE" if p > setting["t"] else "REAL"


def main():
    import torch
    torch.set_num_threads(8)
    from crops import face_crops
    from normalized import normalize
    from backend.appearance import vectors

    hx, hm = common.heads("deployed")
    EMB.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, label, group, path in CLIPS:
        t0 = time.time()
        rec = {"clip": cid, "label": label, "group": group, "path": str(path)}
        if not path.is_file():
            rec["error"] = f"missing file: {path}"
            print(cid, rec["error"], flush=True)
        else:
            clips = face_crops(path)
            if len(clips) == 0:
                rec["error"] = "no face crops"
                print(cid, rec["error"], flush=True)
            else:
                x, m = vectors(normalize(clips))
                np.savez(EMB / f"{cid}.npz", x=x.astype("float32"),
                         m=m.astype("float32"))
                px = float(common.head_scores(hx, x[None, :])[0])
                pm = float(common.head_scores(hm, m[None, :])[0])
                p50 = 0.5 * px + 0.5 * pm
                p45 = 0.45 * px + 0.55 * pm
                rec.update({
                    "n_clips": int(len(clips)),
                    "p_xclip": px, "p_moon": pm,
                    "p_w050": p50, "p_w045": p45,
                    "verdict_shipped": verdict(p50, SHIPPED),
                    "verdict_conservative": verdict(p50, CONSERVATIVE),
                    "verdict_rec80": verdict(p45, REC80),
                })
                print(f"{cid:<24} x={px:.6f} m={pm:.6f} p50={p50:.4f} "
                      f"p45={p45:.4f} | shipped={rec['verdict_shipped']} "
                      f"cons={rec['verdict_conservative']} "
                      f"rec80={rec['verdict_rec80']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        rows.append(rec)
        OUT.write_text(json.dumps({
            "settings": {"shipped": SHIPPED, "conservative": CONSERVATIVE,
                         "rec80": REC80},
            "clips": rows,
        }, indent=2) + "\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
