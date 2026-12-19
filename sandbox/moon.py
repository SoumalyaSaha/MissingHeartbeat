"""Mean-pool MoonViT over patches, then over all the same cropped frames."""
import hashlib
import time
from functools import lru_cache
import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention
from crops import CACHE, rows
import transformers.activations as activations

# The upstream model imports a helper removed since Transformers 4.50.
if not hasattr(activations, "PytorchGELUTanh"):
    activations.PytorchGELUTanh = lambda: torch.nn.GELU(approximate="tanh")
from cache.moon.modeling_moonvit import MoonVitPretrainedModel, VL_VISION_ATTENTION_FUNCTIONS

MOON = CACHE / "moon"


def per_frame(q, k, v, **kwargs):
    # Each 224x224 input has exactly 16x16 patches. Keep images independent
    # without allocating an attention mask spanning every frame in a video.
    def batch(t):
        return t.reshape(-1, 256, *t.shape[1:]).transpose(1, 2)
    out = scaled_dot_product_attention(batch(q), batch(k), batch(v))
    return out.transpose(1, 2).reshape(len(q), -1)


@lru_cache(maxsize=1)
def load_encoder():
    with open(MOON / "model.safetensors", "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == (
            "a375216ea19430d70c8f68d4d205fae011f1b2ad9a124238bcd7006324e1fdde")
    model = MoonVitPretrainedModel.from_pretrained(
        MOON, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.requires_grad_(False).eval().cuda()
    VL_VISION_ATTENTION_FUNCTIONS["sdpa"] = per_frame
    return model


@torch.inference_mode()
def encode(model, clips, i):
    frames = torch.from_numpy(clips).flatten(0, 1).cuda()
    x = (frames.float()/127.5 - 1).bfloat16()
    patches = x.reshape(-1, 16, 14, 16, 14, 3).permute(0, 1, 3, 5, 2, 4)
    patches = patches.reshape(-1, 3, 14, 14)
    grid = torch.full((len(x), 2), 16, device="cuda", dtype=torch.long)
    tokens = torch.stack(model(patches, grid))
    frame_vectors = tokens.float().mean((1, 2))
    if i == 1:
        # Check the batched attention against upstream single-frame SDPA.
        from cache.moon.modeling_moonvit import sdpa_attention
        VL_VISION_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention
        single = model(patches[:256], grid[:1])[0].float().mean((0, 1))
        VL_VISION_ATTENTION_FUNCTIONS["sdpa"] = per_frame
        sim = torch.cosine_similarity(frame_vectors[0], single, dim=0).item()
        print("single-frame cosine", sim)
        assert sim > 0.995
    vector = frame_vectors.mean(0).cpu().numpy()
    assert np.isfinite(vector).all()
    return vector


@torch.inference_mode()
def main(data=None, output=None, transform=None):
    model = load_encoder()
    start = time.monotonic()
    for i, r in enumerate(rows() if data is None else data, 1):
        out = (output or MOON) / (r["video_id"] + ".npz")
        if out.exists():
            continue
        clips = r["crops"] if "crops" in r else np.load(CACHE / (r["video_id"] + ".npy"))
        if transform is not None:
            clips = transform(clips)
        if not len(clips):
            np.savez(out, count=0)
            continue
        vector = encode(model, clips, i)
        np.savez(out, count=len(clips), video=vector)
        if i in (1, 10) or i % 50 == 0:
            print(i, round(time.monotonic()-start, 1))
    print("complete")


if __name__ == "__main__":
    main()
