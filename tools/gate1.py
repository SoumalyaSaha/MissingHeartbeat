"""Gate 1 smoke test: PPG extraction on 20 videos (10 real, 10 fake).

Plots forehead/left-cheek/right-cheek waveforms for real vs fake and
reports mean coherence per class. Commits the plot to results/.

Usage: python tools/gate1.py
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, "D:\\heartbeat")
from ppg.extract import extract_ppg  # noqa: E402

ROOT = "D:\\heartbeat"
CACHE = os.path.join(ROOT, "cache")
DATA = "D:\\datasets\\rtfs"


def pick(rows, n_real=10, n_fake=10):
    real = [r for r in rows if r["label"] == "0"][:n_real]
    fake = [r for r in rows if r["label"] == "1"][:n_fake]
    return real + fake


def main():
    with open(os.path.join(ROOT, "data", "manifest.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    sel = pick(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cohs = {0: [], 1: []}
    for r in sel:
        path = os.path.join(DATA, r["path"])
        if not os.path.exists(path):
            continue
        res = extract_ppg(path, video_id=r["video_id"], cache_dir=CACHE, force=True)
        label = int(r["label"])
        cohs[label].append(res["coherence"])
        ax = axes[label]
        wf = res["waveforms"]
        t = np.arange(wf.shape[1])
        for k, name in enumerate(["forehead", "left", "right"]):
            ax.plot(t, wf[k] + k * 3, label=name, lw=0.8)
        ax.set_title(("REAL" if label == 0 else "FAKE") + " " + r["video_id"][:20])
        ax.set_yticks([])
    axes[0].set_ylabel("waveform (offset)")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.suptitle("Gate 1: rPPG waveforms real vs fake")
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "gate1_waveforms.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print("saved", out)
    print("mean coherence real:", float(np.mean(cohs[0])) if cohs[0] else None)
    print("mean coherence fake:", float(np.mean(cohs[1])) if cohs[1] else None)
    print("n real:", len(cohs[0]), "n fake:", len(cohs[1]))


if __name__ == "__main__":
    main()
