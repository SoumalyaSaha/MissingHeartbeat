"""BPM + appearance check for owner-recorded real clips against a fixed gate.

Only the exact paths in the selected batch are opened.  Pulse measurement
reuses the pre-declared gate from pulse.py (CHROM, forehead + left/right
cheek, 0.7-3.5 Hz, coherence >= 0.30 and SNR >= 0 dB); no threshold is changed
or tuned here.  Appearance scoring uses the deployed heads at the conservative
operating point (w = 0.50, t = 0.35, band +/-0.15: FAKE > 0.50, REAL < 0.20,
else LOW CONFIDENCE).

Run with the pinned venv (MoonViT needs transformers 4.57.6):
    D:/venv_calibration/Scripts/python.exe sandbox/calibration/owner_check.py
    D:/venv_calibration/Scripts/python.exe sandbox/calibration/owner_check.py --batch 1080p
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("D:/heartbeat_calibration")
RES = ROOT / "results" / "calibration"
BATCHES = {
    "4k": {
        "out": RES / "owner_clips.json",
        "emb": RES / "artifacts" / "owner",
        "clips": [
            ("VID20261219070208", Path("D:/VID20261219070208.mp4")),
            ("VID20261219070501", Path("D:/VID20261219070501.mp4")),
        ],
    },
    "1080p": {
        "out": RES / "owner_clips_1080.json",
        "emb": RES / "artifacts" / "owner_1080",
        "clips": [
            ("VID20261219071336", Path("D:/VID20261219071336.mp4")),
            ("VID20261219071420", Path("D:/VID20261219071420.mp4")),
        ],
    },
}
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sandbox"))
sys.path.insert(0, str(ROOT / "sandbox" / "calibration"))

import common  # noqa: E402
import pulse  # noqa: E402

CONSERVATIVE = {"w": 0.50, "t": 0.35, "band": 0.15}


def verdict(p, setting):
    if abs(p - setting["t"]) <= setting["band"]:
        return "LOW CONFIDENCE"
    return "FAKE" if p > setting["t"] else "REAL"


def source_dims(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, None
        return (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def appearance(path, cid, hx, hm, emb_dir):
    import torch
    from crops import face_crops
    from normalized import normalize
    from backend.appearance import vectors

    torch.set_num_threads(6)
    clips = face_crops(path)
    rec = {"n_clips": int(len(clips))}
    if len(clips) == 0:
        rec.update(error="no face crops", p_w050=None,
                   verdict_conservative=None)
        return rec
    x, m = vectors(normalize(clips))
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.savez(emb_dir / f"{cid}.npz", x=x.astype("float32"),
             m=m.astype("float32"), count=len(clips))
    px = float(common.head_scores(hx, x[None, :])[0])
    pm = float(common.head_scores(hm, m[None, :])[0])
    p = 0.5 * px + 0.5 * pm
    rec.update(p_xclip=px, p_moon=pm, p_w050=p,
               verdict_conservative=verdict(p, CONSERVATIVE))
    return rec


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=sorted(BATCHES), default="4k")
    args = parser.parse_args()
    batch = BATCHES[args.batch]
    out_path = batch["out"]
    emb_dir = batch["emb"]

    torch.set_num_threads(6)
    hx, hm = common.heads("deployed")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, path in batch["clips"]:
        t0 = time.time()
        rec = {"clip": cid, "path": str(path), "label": 0}
        if not path.is_file():
            rec["error"] = f"missing file: {path}"
        else:
            pm = pulse.measure_clip(cid, "owner_real", path)
            rec.update(pm)
            # pulse.measure_clip records the 640-wide analysis frames; keep the
            # source video dimensions separately for the report.
            sw, sh = source_dims(path)
            rec["source_width"], rec["source_height"] = sw, sh
            rec["analysis_width"], rec["analysis_height"] = (
                rec.get("width"), rec.get("height"))
            rec["appearance"] = appearance(path, cid, hx, hm, emb_dir)
            rec["verdict_conservative"] = rec["appearance"].get(
                "verdict_conservative")
            rec["p_w050"] = rec["appearance"].get("p_w050")
        rec["elapsed_sec"] = round(time.time() - t0, 1)
        rows.append(rec)
        out_path.write_text(json.dumps({
            "batch": args.batch,
            "settings": {"conservative": CONSERVATIVE,
                         "pulse_gate": {"coherence_min": pulse.MIN_COHERENCE,
                                        "snr_min_db": pulse.MIN_SNR_DB}},
            "clips": rows,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"{cid} quality={rec.get('waveform_quality')} "
              f"bpm={rec.get('bpm')} coh={rec.get('coherence')} "
              f"snr={rec.get('snr_db')} p={rec.get('p_w050')} "
              f"verdict={rec.get('verdict_conservative')} "
              f"({rec['elapsed_sec']}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
