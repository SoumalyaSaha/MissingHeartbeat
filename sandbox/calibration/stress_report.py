"""Aggregate Task 3 stress results and Task 4 local generative clips.

Run after the workers finish:
    python sandbox/calibration/stress_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("D:/heartbeat_calibration")
ART = ROOT / "results" / "calibration" / "artifacts" / "stress"
OUT = ROOT / "results" / "calibration" / "stress.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sandbox"))
sys.path.insert(0, str(ROOT / "sandbox" / "calibration"))

import common  # noqa: E402
from model.cnn import PPGCNN, normalize_map  # noqa: E402

RECOMMENDED = {"xclip_weight": 0.45, "threshold": 0.20, "band": 0.15}
DEPLOYED = common.DEPLOYED

# Provenance status of the local generative candidates.  Only the
# prompt-named clip is asserted synthetic by the brief; the two Downloads
# files have no verified AI-generation evidence (see PROVENANCE.md) and are
# excluded from claims.
PROVENANCE = {
    "gen_prompt_indian_man": ("asserted", 1),
    "gen_avatar": ("unverified", None),
    "gen_unknown_hash": ("unverified", None),
}


def load_rppg():
    d = torch.load(ROOT / "model" / "best.pt", map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    net = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5), sigmoid=True)
    net.load_state_dict(d["model_state"])
    net.eval()
    return net


def rppg_from_cache(net, video_id):
    root = ROOT / "cache" / "ppg"
    path = root / "chrom256-v2" / (video_id + ".npz")
    if not path.exists():
        path = root / "chrom256-v1" / (video_id + ".npz")
    if not path.exists():
        return None, None
    with np.load(path, allow_pickle=False) as c:
        maps = np.asarray(c["maps"])
        coh = float(c["coherence"])
    with torch.no_grad():
        probs = [
            float(net(torch.tensor(normalize_map(maps[s, 0])).reshape(1, 1, 128, 64)))
            for s in range(maps.shape[0])
        ]
    return float(np.mean(probs)), coh


def original_rows(jobs, heads):
    hx_d, hm_d = heads["deployed"]
    hx_f, hm_f = heads["ff_rtfs"]
    net = load_rppg()
    rows = {}
    for job in jobs:
        vid = job["video_id"]
        if vid in rows:
            continue
        with np.load(ROOT / "sandbox" / "cache" / (vid + ".npz")) as d, \
                np.load(ROOT / "sandbox" / "cache" / "moon" / (vid + ".npz")) as e:
            x = np.concatenate([d[k] for k in common.KEYS])
            m = e["video"]
        p_rppg, coh = rppg_from_cache(net, vid)
        rows[vid] = {
            "video_id": vid, "label": job["label"], "source": job["source"],
            "xclip_deployed": float(common.head_scores(hx_d, x[None, :])[0]),
            "moon_deployed": float(common.head_scores(hm_d, m[None, :])[0]),
            "xclip_ff_rtfs": float(common.head_scores(hx_f, x[None, :])[0]),
            "moon_ff_rtfs": float(common.head_scores(hm_f, m[None, :])[0]),
            "rppg_prob": p_rppg, "coherence": coh,
        }
    return rows


def blend(row, w):
    return w * row["xclip_deployed"] + (1 - w) * row["moon_deployed"]


def berr(y, conf, pred, mask):
    fake, real = mask & (y == 1), mask & (y == 0)
    fn = int((conf & fake & ~pred).sum())
    fp = int((conf & real & pred).sum())
    return 0.5 * (fn / max(int(fake.sum()), 1) + fp / max(int(real.sum()), 1)), fn, fp


def metrics(rows, settings, head="deployed", w=None):
    rows = [r for r in rows if r.get("label") is not None
            and "xclip_" + head in r]
    if not rows:
        return None
    y = np.array([r["label"] for r in rows])
    w = settings["xclip_weight"] if w is None else w
    p = np.array([w * r["xclip_" + head] + (1 - w) * r["moon_" + head] for r in rows])
    m = np.ones(len(rows), bool)
    conf = np.abs(p - settings["threshold"]) > settings["band"]
    pred = p > settings["threshold"]
    b, fn, fp = berr(y, conf, pred, m)
    return {
        "n": len(rows),
        "real": int((y == 0).sum()), "fake": int((y == 1).sum()),
        "auc": common.auc(y, p, m),
        "mean_p_real": float(p[y == 0].mean()) if (y == 0).any() else None,
        "mean_p_fake": float(p[y == 1].mean()) if (y == 1).any() else None,
        "coverage": float(conf.mean()),
        "errors": int((conf & (pred != y)).sum()),
        "balanced_error": float(b), "fn": fn, "fp": fp,
    }


def main():
    jobs = json.loads((ART / "jobs.json").read_text())
    stress_jobs = [j for j in jobs if j["group"] == "stress"]
    gen_jobs = [j for j in jobs if j["group"] == "generative"]
    heads = {k: common.heads(k) for k in ("deployed", "ff_rtfs")}
    originals = original_rows(stress_jobs, heads)

    results = {}
    for path in sorted(ART.glob("results_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                results[rec["id"]] = rec

    report = {"recommended": RECOMMENDED, "deployed": DEPLOYED,
              "n_jobs": len(jobs), "n_results": len(results),
              "variants": {}, "per_video": [], "generative": []}

    variants = ["original"] + sorted({j["variant"] for j in stress_jobs})
    for variant in variants:
        if variant == "original":
            rows = list(originals.values())
        else:
            rows = [results[j["id"]] for j in stress_jobs
                    if j["variant"] == variant and j["id"] in results]
            rows = [r for r in rows if "xclip_deployed" in r]
        if not rows:
            continue
        report["variants"][variant] = {
            "deployed_recommended": metrics(rows, RECOMMENDED, "deployed"),
            "deployed_shipped": metrics(rows, DEPLOYED, "deployed"),
            "ff_rtfs_selected": metrics(rows, common.FF_RTFS, "ff_rtfs"),
            "rppg": {
                "n": int(sum(1 for r in rows if r.get("rppg_prob") is not None)),
                "auc": (
                    common.auc(
                        np.array([r["label"] for r in rows if r.get("rppg_prob") is not None]),
                        np.array([r["rppg_prob"] for r in rows if r.get("rppg_prob") is not None]),
                        np.ones(sum(1 for r in rows if r.get("rppg_prob") is not None), bool),
                    )
                    if sum(1 for r in rows if r.get("rppg_prob") is not None) >= 4
                    and len({r["label"] for r in rows if r.get("rppg_prob") is not None}) > 1
                    else None
                ),
                "mean_real": (
                    float(np.mean([r["rppg_prob"] for r in rows
                                   if r.get("rppg_prob") is not None and r["label"] == 0]))
                    if any(r.get("rppg_prob") is not None and r["label"] == 0 for r in rows) else None
                ),
                "mean_fake": (
                    float(np.mean([r["rppg_prob"] for r in rows
                                   if r.get("rppg_prob") is not None and r["label"] == 1]))
                    if any(r.get("rppg_prob") is not None and r["label"] == 1 for r in rows) else None
                ),
            },
        }

    # Per-video rows: original and each transform.
    by_id = {}
    for vid, row in originals.items():
        by_id[vid] = {"video_id": vid, "label": row["label"], "source": row["source"],
                      "original": blend(row, RECOMMENDED["xclip_weight"])}
    for job in stress_jobs:
        rec = results.get(job["id"])
        if not rec or "xclip_deployed" not in rec:
            continue
        by_id.setdefault(job["video_id"], {"video_id": job["video_id"],
                                           "label": job["label"], "source": job["source"]})
        by_id[job["video_id"]][job["variant"]] = blend(rec, RECOMMENDED["xclip_weight"])
    report["per_video"] = sorted(by_id.values(), key=lambda r: (r["source"], r["label"], r["video_id"]))

    # Task 4 local generative clips.
    for job in gen_jobs:
        rec = results.get(job["id"])
        if not rec:
            continue
        p = blend(rec, RECOMMENDED["xclip_weight"]) if "xclip_deployed" in rec else None
        verdict = None
        if p is not None:
            verdict = ("LOW CONFIDENCE" if abs(p - RECOMMENDED["threshold"]) <= RECOMMENDED["band"]
                       else ("FAKE" if p > RECOMMENDED["threshold"] else "REAL"))
        prov, eff_label = PROVENANCE.get(job["id"], ("unverified", None))
        report["generative"].append({
            "id": job["id"], "label": eff_label, "provenance": prov,
            "excluded_from_claims": prov == "unverified",
            "file": Path(job["path"]).name,
            "n_clips": rec.get("n_clips"),
            "p_deployed": p,
            "p_xclip_deployed": rec.get("xclip_deployed"),
            "p_moon_deployed": rec.get("moon_deployed"),
            "p_ff_rtfs": (
                common.FF_RTFS["xclip_weight"] * rec["xclip_ff_rtfs"]
                + (1 - common.FF_RTFS["xclip_weight"]) * rec["moon_ff_rtfs"]
                if "xclip_ff_rtfs" in rec else None
            ),
            "rppg_prob": rec.get("rppg_prob"), "coherence": rec.get("coherence"),
            "verdict_recommended": verdict,
            "error": rec.get("error"),
        })

    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
