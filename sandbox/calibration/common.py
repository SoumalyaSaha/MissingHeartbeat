"""Shared loaders and scoring for the calibration study.

Validation only:
  * FF++/RTFS manifest ``val`` split (244 videos)
  * Celeb-DF paired ``val`` identities (178 videos)
  * DFDC public 400-file sample (400 videos; never used to fit these heads)

The locked FF++/RTFS ``test`` split, the deployed backend and ``master`` are
never read or modified.  All embeddings and heads are the frozen artifacts
from the earlier experiments; this module only loads them.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path("D:/heartbeat_calibration")
LIVE = Path("D:/heartbeat")
CACHE = LIVE / "sandbox" / "cache"
RESCUE = CACHE / "rescue"
DFDC = Path("D:/dfdc_subset")
HEADS = LIVE / "models" / "appearance"

KEYS = ("video", "motion", "mean3", "std3", "mean6", "std6", "mean9", "std9")
XCLIP_DIM = 512 + 512 + 6 * 768
MOON_DIM = 1152

# The recipe that ships in models/appearance/recipe.json.
DEPLOYED = {"xclip_weight": 0.5, "threshold": 0.49963460053677866, "band": 0.1}
# The frozen FF++/RTFS-only heads selected in sandbox/RESULTS.md.
FF_RTFS = {"xclip_weight": 0.55, "threshold": 0.5, "band": 0.1}


def load_npz(path):
    return np.load(path, allow_pickle=False)


def head_scores(head, x):
    """Forward a saved head.

    Two on-disk conventions exist: ``W``/``b`` (plus ``W2``/``b2`` for the
    MLP) in ``models/appearance`` and ``W0``/``b0``/... in
    ``sandbox/cache/*_head.npz``.
    """
    z = (x - head["mean"]) / head["scale"]
    if "W" in head.files:
        z = z @ head["W"] + head["b"]
        if "W2" in head.files:
            z = np.maximum(z, 0.0) @ head["W2"] + head["b2"]
    else:
        i = 0
        while f"W{i}" in head.files:
            if i:
                z = np.maximum(z, 0.0)
            z = z @ head[f"W{i}"] + head[f"b{i}"]
            i += 1
    return 1.0 / (1.0 + np.exp(-z.ravel()))


def heads(kind):
    if kind == "deployed":
        return load_npz(HEADS / "xclip.npz"), load_npz(HEADS / "moon.npz")
    if kind == "ff_rtfs":
        return load_npz(CACHE / "xclip_head.npz"), load_npz(CACHE / "moon_head.npz")
    raise ValueError(kind)


def _stack(folder, moon_folder, ids):
    x = np.full((len(ids), XCLIP_DIM), np.nan, np.float32)
    m = np.full((len(ids), MOON_DIM), np.nan, np.float32)
    have = np.zeros(len(ids), bool)
    for i, vid in enumerate(ids):
        fp, mp = folder / (vid + ".npz"), moon_folder / (vid + ".npz")
        if not fp.exists() or not mp.exists():
            continue
        with load_npz(fp) as d, load_npz(mp) as e:
            if int(d["count"]) == 0 or int(e["count"]) == 0:
                continue
            x[i] = np.concatenate([d[k] for k in KEYS])
            m[i] = e["video"]
            have[i] = True
    return x, m, have


def ff_rtfs_val():
    with open(ROOT / "data" / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    ids = [r["video_id"] for r in rows]
    x, m, have = _stack(CACHE, CACHE / "moon", ids)
    return {
        "name": "FF++/RTFS val",
        "ids": ids,
        "y": np.array([int(r["label"]) for r in rows]),
        "x": x,
        "m": m,
        "have": have,
        "source": np.array(
            ["FF++" if r["path"].startswith("ffpp/") else "RTFS" for r in rows]
        ),
    }


def celeb_val():
    rows = [
        r
        for r in json.loads((RESCUE / "rows.json").read_text())
        if r["split"] == "val"
    ]
    ids = [r["video_id"] for r in rows]
    x, m, have = _stack(RESCUE, RESCUE / "moon", ids)
    return {
        "name": "Celeb-DF v2 val",
        "ids": ids,
        "y": np.array([int(r["label"]) for r in rows]),
        "x": x,
        "m": m,
        "have": have,
        "source": np.array(["Celeb-DF"] * len(ids)),
    }


def dfdc_sample():
    rows = json.loads((DFDC / "sample.json").read_text())
    ids = [r["video_id"] for r in rows]
    x, m, have = _stack(DFDC, DFDC / "moon", ids)
    return {
        "name": "DFDC sample-400",
        "ids": ids,
        "y": np.array([int(r["label"]) for r in rows]),
        "x": x,
        "m": m,
        "have": have,
        "source": np.array(["DFDC"] * len(ids)),
    }


def datasets():
    return [ff_rtfs_val(), celeb_val(), dfdc_sample()]


def scores(ds, kind, weight):
    hx, hm = heads(kind)
    with np.errstate(invalid="ignore"):
        px = head_scores(hx, ds["x"])
        pm = head_scores(hm, ds["m"])
    p = weight * px + (1.0 - weight) * pm
    p = np.where(ds["have"], p, 0.5)
    return px, pm, p


def auc(y, p, mask):
    y, p = y[mask], p[mask]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def confident_errors(ds, p, threshold, band):
    """Return the confident subset, its errors and the class breakdown."""
    have = ds["have"]
    y = ds["y"]
    conf = have & (np.abs(p - threshold) > band)
    pred = p > threshold
    wrong = conf & (pred != y)
    fake = y == 1
    real = y == 0
    return {
        "n": int(have.sum()),
        "coverage": float(conf.sum() / have.sum()) if have.sum() else float("nan"),
        "confident": int(conf.sum()),
        "errors": int(wrong.sum()),
        "confident_error_rate": (
            float(wrong.sum() / conf.sum()) if conf.sum() else float("nan")
        ),
        "errors_per_100": (
            float(100.0 * wrong.sum() / have.sum()) if have.sum() else float("nan")
        ),
        "fake_total": int((have & fake).sum()),
        "fake_flagged": int((conf & fake & pred).sum()),
        "fake_missed_confident": int((wrong & fake).sum()),
        "real_total": int((have & real).sum()),
        "real_cleared": int((conf & real & ~pred).sum()),
        "real_flagged_confident": int((wrong & real).sum()),
        "abstained": int((have & ~conf).sum()),
    }


def summarise(ds, kind, settings):
    _, _, p = scores(ds, kind, settings["xclip_weight"])
    m = ds["have"]
    out = {
        "n": int(m.sum()),
        "pos": int((m & (ds["y"] == 1)).sum()),
        "neg": int((m & (ds["y"] == 0)).sum()),
        "auc": auc(ds["y"], p, m),
        **confident_errors(ds, p, settings["threshold"], settings["band"]),
    }
    if len(np.unique(ds["source"])) > 1:
        out["by_source"] = {
            s: {
                "n": int((m & (ds["source"] == s)).sum()),
                "auc": auc(ds["y"], p, m & (ds["source"] == s)),
            }
            for s in sorted(set(ds["source"]))
        }
    return out, p
