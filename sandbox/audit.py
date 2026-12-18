"""Check split integrity and report fixed scores on mixed-label groups."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from crops import CACHE, rows


def audit():
    data = rows()
    seen = {"train": set(), "val": set()}
    ff_ids = {"train": set(), "val": set()}
    for r in data:
        p = CACHE / (r["video_id"] + ".npy")
        with p.open("rb") as f:
            seen[r["split"]].add(hashlib.file_digest(f, "sha256").digest())
        if r["path"].startswith("ffpp/"):
            ff_ids[r["split"]].update(Path(r["path"]).stem.split("_"))
    result = {"shared_crop_stacks": len(seen["train"] & seen["val"]),
              "shared_ffpp_ids": len(ff_ids["train"] & ff_ids["val"])}
    val = [r for r in data if r["split"] == "val"]
    y = np.array([int(r["label"]) for r in val])
    groups = np.array([r["group_id"] for r in val])
    ff = np.array([r["path"].startswith("ffpp/") for r in val])
    mixed = set(groups[y == 1]) & set(groups[y == 0])
    paired = np.isin(groups, sorted(mixed))
    result.update(groups=len(set(groups)), mixed_groups=len(mixed),
                  mixed_videos=int(paired.sum()), mixed_real=int((paired & (y == 0)).sum()))

    def metrics(s):
        return {name: float(roc_auc_score(y[m], s[m])) for name, m in [
            ("val", np.ones(len(y), bool)), ("mixed", paired),
            ("ffpp_mixed", paired & ff), ("rtfs_mixed", paired & ~ff)]}

    scores = {}
    for branch in ("xclip", "moon"):
        path = CACHE / (branch + "_scores.npz")
        if not path.exists():
            continue
        with np.load(path) as d:
            assert np.array_equal(d["ids"], [r["video_id"] for r in val])
            assert np.array_equal(y, d["y"])
            scores[branch] = d["encoder"]
        result[branch] = metrics(scores[branch])
    if len(scores) == 2 and min(result[b]["val"] for b in scores) >= 0.60:
        grid = np.linspace(0, 1, 21)
        candidates = [w*scores["xclip"] + (1-w)*scores["moon"] for w in grid]
        aucs = [float(roc_auc_score(y, s)) for s in candidates]
        idx = int(np.argmax(aucs))
        result["ensemble"] = dict(metrics(candidates[idx]), xclip_weight=float(grid[idx]),
                                  auc_by_step=aucs)
    print(result)
    Path("sandbox/audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    audit()
