"""Offline upload inference. No webcam frames or rPPG scores enter this model."""
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sandbox"))
from crops import CACHE
from backend.windows import sample
from normalized import normalize
from rescue_fit import scores
from transfer import KEYS

HEADS = CACHE if (CACHE / "recipe.json").exists() else ROOT / "models/appearance"


def ready():
    return all((HEADS / f).is_file() for f in ("recipe.json", "xclip.npz", "moon.npz")) and all(
        (CACHE / f).is_file() for f in ("face.onnx", "model.safetensors", "moon/model.safetensors"))


def verdict(p, threshold):
    if threshold - .1 <= p <= threshold + .1:
        return "LOW CONFIDENCE"
    return "FAKE" if p > threshold else "REAL"


@lru_cache(maxsize=1)
def encoders():
    for f, sha in {
        "configuration_moonvit.py": "ab2557ba6e169b370a5136915f91264c1d694678d0f7fe40854c7325986b7a12",
        "modeling_moonvit.py": "3bad36cabba8740f9545be8d8dc6459c3ec92499c30f286ea1f45de58d1d688d",
    }.items():
        if hashlib.sha256((CACHE / "moon" / f).read_bytes()).hexdigest() != sha:
            raise RuntimeError("MoonViT code verification failed")
    from transformers import XCLIPModel
    import moon
    xclip = XCLIPModel.from_pretrained(CACHE, local_files_only=True).eval()
    image = moon.MoonVitPretrainedModel.from_pretrained(
        moon.MOON, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa").eval()
    moon.VL_VISION_ATTENTION_FUNCTIONS["sdpa"] = moon.per_frame
    return xclip, image


@torch.inference_mode()
def vectors(clips):
    xclip, image = encoders()
    config = json.loads((CACHE / "preprocessor_config.json").read_text())
    mean, sd = [torch.tensor(config[k]) for k in ("image_mean", "image_std")]
    frames = torch.from_numpy(clips).flatten(0, 1).float()
    x = (frames/255 - mean)/sd
    v = xclip.vision_model(x.permute(0, 3, 1, 2), output_hidden_states=True)
    projected = xclip.visual_projection(v.pooler_output).reshape(len(clips), 8, -1)
    video = xclip.mit(projected, return_dict=True).pooler_output
    feats = {"video": torch.nn.functional.normalize(video).mean(0),
             "motion": projected.std(1).mean(0)}
    for layer in (3, 6, 9):
        patches = v.hidden_states[layer][:, 1:]
        feats[f"mean{layer}"] = patches.mean((0, 1))
        feats[f"std{layer}"] = patches.std(1).mean(0)
    pooled = []
    for batch in frames.split(4):
        x = batch/127.5 - 1
        patches = x.reshape(-1, 16, 14, 16, 14, 3).permute(0, 1, 3, 5, 2, 4)
        grid = torch.full((len(x), 2), 16, dtype=torch.long)
        tokens = torch.stack(image(patches.reshape(-1, 3, 14, 14), grid))
        pooled.append(tokens.mean((1, 2)))
    return torch.cat([feats[k] for k in KEYS]).numpy(), torch.cat(pooled).mean(0).numpy()


def analyze(path):
    if not ready():
        raise RuntimeError("Run sandbox/prepare_demo.py before serving uploads")
    windows, attempted = sample(path)
    if not windows:
        return dict(label="LOW CONFIDENCE", prob_fake=None, verdict_score=None,
                    verdict_basis="no-face", n_windows=0, attempted_windows=attempted,
                    message="No usable face. Upload a readable video with a clear, visible face.")
    recipe = json.loads((HEADS / "recipe.json").read_text())
    w, t = recipe["xclip_weight"], recipe["threshold"]
    with np.load(HEADS / "xclip.npz") as hx, np.load(HEADS / "moon.npz") as hm:
        def predict(clip):
            x, m = vectors(clip[None])
            return np.array([scores(hx, x[None])[0], scores(hm, m[None])[0]])

        views = []
        details = []
        for center, clip in windows:
            normal = normalize(clip[None])[0]
            pair = np.stack([predict(normal), predict(normal[:, :, ::-1].copy())])
            views.append(pair)
            raw, flipped = pair @ [w, 1-w]
            details.append(dict(frame=int(center), original=raw, flipped=flipped, mean=(raw+flipped)/2))
    parts = np.mean(views, axis=(0, 1))
    p = float(parts @ [w, 1-w])
    if not np.isfinite(p):
        raise ValueError("Nonfinite appearance score")
    return dict(label=verdict(p, t), prob_fake=p, verdict_score=p, verdict_basis="xclip-moonvit",
                n_windows=len(windows), attempted_windows=attempted, windows=details,
                appearance=dict(xclip=parts[0], moon=parts[1]), threshold=t, abstention=[t-.1, t+.1])
