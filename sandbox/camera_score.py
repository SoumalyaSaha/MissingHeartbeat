"""Score the camera_test clips offline with the frozen X-CLIP head and the
55/45 appearance+rPPG ensemble.

Run from the repository root:
    python sandbox/camera_score.py

Uses sandbox/cache (X-CLIP weights, YuNet detector, xclip_head.npz) and the
rPPG CNN (model/best.pt) for the supporting pulse branch. Writes
results/camera_appearance.json.
"""

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path("D:/heartbeat")
CACHE = ROOT / "sandbox" / "cache"
CAM_DIR = Path("D:/datasets/camera_test")
sys.path.insert(0, str(ROOT))

CLIPS = [f"real_{i}" for i in range(1, 6)] + [f"fake_{i}" for i in range(1, 6)]
XCLIP_W = 0.55


def label_of(name):
    return 1 if name.startswith("fake") else 0


def crops_for(path, n_frames=29, every=4):
    """Face crops [n_clips, 8, 224, 224, 3] (RGB), same recipe as crops.py."""
    net = cv2.FaceDetectorYN.create(str(CACHE / "face.onnx"), "", (320, 320), 0.65)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clips = []
    for frac in (.5, .2, .8):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frac * n) - 16))
        crops = []
        for i in range(n_frames):
            if not cap.grab():
                break
            if i % every:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            scale = 480 / max(h, w)
            small = cv2.resize(frame, None, fx=scale, fy=scale)
            net.setInputSize(small.shape[1::-1])
            faces = net.detect(small)[1]
            if faces is None:
                continue
            x, y, a, b = max(faces, key=lambda box: box[2] * box[3])[:4] / scale
            size = min(w, h, int(max(a, b) * 1.28))
            l = int(np.clip(x + (a - size) / 2, 0, w - size))
            t = int(np.clip(y + (b - size) / 2, 0, h - size))
            crops.append(cv2.resize(frame[t:t + size, l:l + size], (224, 224))[:, :, ::-1])
        if len(crops) >= 4:
            clips.append(np.stack(crops)[np.linspace(0, len(crops) - 1, 8).round().astype(int)])
    cap.release()
    return np.asarray(clips)


@torch.inference_mode()
def embed(clips):
    from transformers import XCLIPModel
    model = XCLIPModel.from_pretrained(str(CACHE), local_files_only=True).eval()
    config = json.loads((CACHE / "preprocessor_config.json").read_text())
    mean = torch.tensor(config["image_mean"])
    sd = torch.tensor(config["image_std"])
    x = ((torch.from_numpy(clips).float() / 255 - mean) / sd)
    v = model.vision_model(x.flatten(0, 1).permute(0, 3, 1, 2), output_hidden_states=True)
    projected = model.visual_projection(v.pooler_output).reshape(len(x), 8, -1)
    video = model.mit(projected, return_dict=True).pooler_output
    feats = {"video": F.normalize(video).mean(0).numpy(),
             "motion": projected.std(1).mean(0).numpy()}
    for layer in (3, 6, 9):
        patches = v.hidden_states[layer][:, 1:]
        feats[f"mean{layer}"] = patches.mean((0, 1)).numpy()
        feats[f"std{layer}"] = patches.std(1).mean(0).numpy()
    return feats


def head_predict(head, x):
    z = (x - head["mean"]) / head["scale"]
    i = 0
    while f"W{i}" in head.files:
        if i:
            z = np.maximum(z, 0)
        z = z @ head[f"W{i}"] + head[f"b{i}"]
        i += 1
    return float(1.0 / (1.0 + np.exp(-z.ravel()[0])))


def rppg_prob(clip):
    from model.cnn import PPGCNN, load_cache, normalize_map
    d = torch.load(ROOT / "model" / "best.pt", map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    m = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5), sigmoid=True)
    m.load_state_dict(d["model_state"])
    m.eval()
    c = load_cache(str(ROOT / "cache" / "ppg" / "camera" / (clip + ".npz")))
    with torch.no_grad():
        probs = [float(m(torch.tensor(normalize_map(c["maps"][s, 0]).reshape(1, 1, 128, 64)))) for s in range(c["maps"].shape[0])]
    return float(np.mean(probs)), float(c["coherence"])


def main():
    head = np.load(CACHE / "xclip_head.npz", allow_pickle=False)
    keys = [str(k) for k in head["keys"]]
    out = []
    for clip in CLIPS:
        path = CAM_DIR / (clip + ".mp4")
        clips = crops_for(path)
        y = label_of(clip)
        if len(clips) == 0:
            out.append({"clip": clip, "label": y, "error": "no face crops"})
            continue
        feats = embed(clips)
        x = np.concatenate([feats[k] for k in keys])
        p_app = head_predict(head, x[None, :])
        p_rppg, coh = rppg_prob(clip)
        p = XCLIP_W * p_app + (1 - XCLIP_W) * p_rppg
        if 0.4 <= p <= 0.6 or coh < 0.08:
            verdict = "LOW CONFIDENCE"
        else:
            verdict = "FAKE" if p >= 0.5 else "REAL"
        out.append({"clip": clip, "label": y, "p_appearance": p_app,
                    "p_rppg": p_rppg, "coherence": coh, "p_ensemble": p,
                    "verdict": verdict, "n_clips": int(len(clips))})
        print(clip, out[-1], flush=True)
    json.dump(out, open(ROOT / "results" / "camera_appearance.json", "w"), indent=2)


if __name__ == "__main__":
    main()
