"""Score ORIGINAL replay sources vs real camera clips with the 55/45 ensemble.

source_fake_1..5: D:/replay_sources (originals, no screen/phone capture)
real_1..5:        D:/datasets/camera_test (already cached rPPG)

Run from the repository root: python sandbox/original_score.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "D:/heartbeat")
sys.path.insert(0, "D:/heartbeat/sandbox")

from camera_score import F, XCLIP_W, crops_for, embed, head_predict  # noqa: E402
from ppg.extract import extract_ppg  # noqa: E402
from model.cnn import PPGCNN, load_cache, normalize_map  # noqa: E402

ROOT = Path("D:/heartbeat")
CACHE = ROOT / "sandbox" / "cache"
PPG_CACHE = ROOT / "cache" / "ppg" / "camera"


def cnn_prob(cache):
    d = torch.load(ROOT / "model" / "best.pt", map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    m = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5), sigmoid=True)
    m.load_state_dict(d["model_state"])
    m.eval()
    with torch.no_grad():
        probs = [float(m(torch.tensor(normalize_map(cache["maps"][s, 0]).reshape(1, 1, 128, 64))))
                 for s in range(cache["maps"].shape[0])]
    return float(np.mean(probs))


def rppg_for(path, clip_id):
    cf = PPG_CACHE / (clip_id + ".npz")
    if cf.exists():
        c = load_cache(str(cf))
    else:
        res = extract_ppg(str(path), video_id=clip_id, cache_dir=str(PPG_CACHE))
        c = {"maps": res["maps"], "coherence": res["coherence"]}
    return cnn_prob(c), float(c["coherence"])


def main():
    head = np.load(CACHE / "xclip_head.npz", allow_pickle=False)
    keys = [str(k) for k in head["keys"]]
    clips = [(f"source_fake_{i}", Path(f"D:/replay_sources/source_fake_{i}.mp4"), 1)
             for i in range(1, 6)]
    clips += [(f"real_{i}", Path(f"D:/datasets/camera_test/real_{i}.mp4"), 0)
              for i in range(1, 6)]
    out = []
    for clip_id, path, label in clips:
        clips_arr = crops_for(path)
        if len(clips_arr) == 0:
            out.append({"clip": clip_id, "label": label, "error": "no face crops"})
            continue
        feats = embed(clips_arr)
        x = np.concatenate([feats[k] for k in keys])
        p_app = head_predict(head, x[None, :])
        p_rppg, coh = rppg_for(path, clip_id)
        p = XCLIP_W * p_app + (1 - XCLIP_W) * p_rppg
        verdict = "LOW CONFIDENCE" if (0.4 <= p <= 0.6 or coh < 0.08) else (
            "FAKE" if p >= 0.5 else "REAL")
        out.append({"clip": clip_id, "label": label, "p_appearance": p_app,
                    "p_rppg": p_rppg, "coherence": coh, "p_ensemble": p,
                    "verdict": verdict})
        print(clip_id, out[-1], flush=True)
    json.dump(out, open(ROOT / "results" / "original_vs_replay.json", "w"), indent=2)
    fakes = [x for x in out if x["label"] == 1 and "error" not in x]
    reals = [x for x in out if x["label"] == 0 and "error" not in x]
    print("fake judged FAKE", sum(1 for x in fakes if x["verdict"] == "FAKE"), "/", len(fakes))
    print("real judged REAL", sum(1 for x in reals if x["verdict"] == "REAL"), "/", len(reals))


if __name__ == "__main__":
    main()
