"""Worker: score prepared videos with the deployed appearance ensemble.

Usage:
    python sandbox/calibration/worker.py <worker_index> <worker_count>

Reads results/calibration/artifacts/stress/jobs.json and writes one JSONL
file per worker.  Models are loaded once per process; each worker is meant
to run in parallel with the others (CPU-only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("D:/heartbeat_calibration")
ART = ROOT / "results" / "calibration" / "artifacts" / "stress"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sandbox"))
sys.path.insert(0, str(ROOT / "sandbox" / "calibration"))

import common  # noqa: E402
from crops import face_crops  # noqa: E402
from backend.appearance import vectors  # noqa: E402
from model.cnn import PPGCNN, normalize_map  # noqa: E402
from ppg.extract import extract_ppg  # noqa: E402

torch.set_num_threads(5)


def load_rppg():
    d = torch.load(ROOT / "model" / "best.pt", map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    net = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5), sigmoid=True)
    net.load_state_dict(d["model_state"])
    net.eval()
    return net


def rppg(net, path, job_id):
    try:
        res = extract_ppg(path, video_id=job_id, cache_dir=ART / "ppg")
    except Exception as exc:  # short clips, no landmarks, ...
        return None, None, f"{type(exc).__name__}: {exc}"
    maps = np.asarray(res["maps"])
    with torch.no_grad():
        probs = [
            float(net(torch.tensor(normalize_map(maps[s, 0])).reshape(1, 1, 128, 64)))
            for s in range(maps.shape[0])
        ]
    return float(np.mean(probs)), float(res["coherence"]), None


def main():
    index, count = int(sys.argv[1]), int(sys.argv[2])
    jobs = json.loads((ART / "jobs.json").read_text())[index::count]
    out = ART / f"results_{index}.jsonl"
    hx_d, hm_d = common.heads("deployed")
    hx_f, hm_f = common.heads("ff_rtfs")
    net = load_rppg()
    (ART / "embeddings").mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for n, job in enumerate(jobs, 1):
            rec = dict(job)
            try:
                clips = face_crops(job["path"])
                if len(clips) == 0:
                    rec.update(error="no face crops", n_clips=0)
                else:
                    x, m = vectors(clips)
                    np.savez(ART / "embeddings" / (job["id"] + ".npz"),
                             x=x.astype(np.float32), m=m.astype(np.float32),
                             count=len(clips))
                    rec.update(
                        n_clips=int(len(clips)),
                        xclip_deployed=float(common.head_scores(hx_d, x[None, :])[0]),
                        moon_deployed=float(common.head_scores(hm_d, m[None, :])[0]),
                        xclip_ff_rtfs=float(common.head_scores(hx_f, x[None, :])[0]),
                        moon_ff_rtfs=float(common.head_scores(hm_f, m[None, :])[0]),
                    )
                    p_rppg, coh, err = rppg(net, job["path"], job["id"])
                    rec.update(rppg_prob=p_rppg, coherence=coh, rppg_error=err)
            except Exception as exc:
                rec.update(error=f"{type(exc).__name__}: {exc}")
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{index}] {n}/{len(jobs)} {job['id']} "
                  f"{rec.get('xclip_deployed', '-')} {rec.get('error', '')}", flush=True)
    print(f"[{index}] done -> {out}")


if __name__ == "__main__":
    main()
