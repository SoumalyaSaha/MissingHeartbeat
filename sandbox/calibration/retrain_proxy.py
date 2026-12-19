"""Task 4 proxy: does adding a generative domain to head training help?

The requested NFI text-to-video corpus is not present locally and has no
verified public endpoint from this machine.  The closest available
generative domain is Celeb-DF v2 synthesis (GAN faces), whose paired
train/val identities are already cached.  This script compares three
fixed recipes on the same 422 validation videos:

  ff_rtfs  : trained on FF++/RTFS train only          (w = 0.55)
  rescue   : trained on FF++/RTFS + Celeb-DF train     (w = 0.50)
  deployed : trained on FF++/RTFS + DFDC part01 train  (w = 0.50)

No test split, camera clip or deployed artifact is modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

OUT = common.ROOT / "results" / "calibration" / "retrain_proxy.json"


def evaluate(heads, weight):
    parts = {}
    pooled_y, pooled_p = [], []
    for ds in common.datasets():
        hx, hm = heads
        px = common.head_scores(hx, ds["x"])
        pm = common.head_scores(hm, ds["m"])
        p = np.where(ds["have"], weight * px + (1 - weight) * pm, 0.5)
        parts[ds["name"]] = {
            "n": int(ds["have"].sum()),
            "auc": common.auc(ds["y"], p, ds["have"]),
        }
        pooled_y.append(ds["y"][ds["have"]])
        pooled_p.append(p[ds["have"]])
    y = np.concatenate(pooled_y)
    p = np.concatenate(pooled_p)
    parts["pooled 822"] = {"n": len(y), "auc": common.auc(y, p, np.ones(len(y), bool))}
    n_first_two = sum(len(a) for a in pooled_y[:2])
    parts["combined 422"] = {
        "n": n_first_two,
        "auc": common.auc(y[:n_first_two], p[:n_first_two], np.ones(n_first_two, bool)),
    }
    return parts


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    recipes = {
        "ff_rtfs": (common.heads("ff_rtfs"), 0.55,
                    "FF++/RTFS train only"),
        "rescue": ((common.load_npz(common.CACHE / "rescue" / "xclip_lr1.npz"),
                    common.load_npz(common.CACHE / "rescue" / "moon_mlp.npz")), 0.50,
                   "FF++/RTFS + Celeb-DF train"),
        "deployed": (common.heads("deployed"), 0.50,
                     "FF++/RTFS + DFDC part01 train"),
    }
    report = {}
    print(f"{'recipe':<10}{'training data':<32}{'FF++/RTFS':>10}{'Celeb':>8}"
          f"{'DFDC':>8}{'422':>8}{'822':>8}")
    for name, (heads, weight, description) in recipes.items():
        parts = evaluate(heads, weight)
        report[name] = {"training": description, "xclip_weight": weight, **parts}
        print(f"{name:<10}{description:<32}"
              f"{parts['FF++/RTFS val']['auc']:>10.4f}"
              f"{parts['Celeb-DF v2 val']['auc']:>8.4f}"
              f"{parts['DFDC sample-400']['auc']:>8.4f}"
              f"{parts['combined 422']['auc']:>8.4f}"
              f"{parts['pooled 822']['auc']:>8.4f}")
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
