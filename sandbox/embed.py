"""Frozen X-CLIP descriptors, one file per video. Can run alongside crops.py."""
import time
from functools import lru_cache
import json
import numpy as np
import torch
from transformers import XCLIPModel
from crops import CACHE, rows


@lru_cache(maxsize=1)
def load_encoder():
    model = XCLIPModel.from_pretrained(CACHE, local_files_only=True).eval()
    model.requires_grad_(False).half().cuda()
    return model


@torch.inference_mode()
def encode(model, clips, mean, sd):
    x = ((torch.from_numpy(clips).cuda()/255 - mean)/sd).half()
    v = model.vision_model(x.flatten(0, 1).permute(0, 3, 1, 2), output_hidden_states=True)
    projected = model.visual_projection(v.pooler_output).reshape(len(x), 8, -1)
    video = model.mit(projected, return_dict=True).pooler_output.float()
    features = {"video": torch.nn.functional.normalize(video).mean(0),
                "motion": projected.float().std(1).mean(0)}
    for layer in (3, 6, 9):
        patches = v.hidden_states[layer][:, 1:].float()
        features[f"mean{layer}"] = patches.mean((0, 1))
        features[f"std{layer}"] = patches.std(1).mean(0)
    assert all(torch.isfinite(z).all() for z in features.values())
    return {k: z.cpu().numpy() for k, z in features.items()}


@torch.inference_mode()
def main(data=None, output=None, transform=None):
    model = load_encoder()
    config = json.loads((CACHE / "preprocessor_config.json").read_text())
    mean, sd = [torch.tensor(config[k], device="cuda") for k in ("image_mean", "image_std")]
    for i, r in enumerate(rows() if data is None else data, 1):
        src = CACHE / (r["video_id"] + ".npy")
        out = (output or CACHE) / (r["video_id"] + ".npz")
        if out.exists():
            continue
        if "crops" in r:
            clips = r["crops"]
        else:
            for _ in range(300):
                try:
                    clips = np.load(src)
                    break
                except (OSError, ValueError, EOFError):
                    time.sleep(1)
            else:
                raise RuntimeError(src)
        if transform is not None:
            clips = transform(clips)
        if len(clips) == 0:
            np.savez(out, count=0)
            continue
        features = encode(model, clips, mean, sd)
        np.savez(out, count=len(x), **features)
        if i == 1 or i % 100 == 0:
            print(i, {k: len(z) for k, z in features.items()})
    print("complete")


if __name__ == "__main__":
    main()
