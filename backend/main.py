"""FastAPI backend: POST /analyze (upload), live-window endpoint,
GET /health; serves the frontend."""

import base64
import os
import sys

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile as StUploadFile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.cnn import PPGCNN, load_cache  # noqa: E402
from ppg.extract import extract_ppg  # noqa: E402

app = FastAPI(title="MissingHeartbeat")

# load model lazily
_model = None


def get_model():
    global _model
    if _model is None:
        ckpt_path = os.path.join(ROOT, "model", "best.pt")
        if not os.path.exists(ckpt_path):
            raise HTTPException(status_code=503, detail="model not trained")
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = d.get("config", {})
        m = PPGCNN(mode=cfg.get("mode", "cpu"), dropout=cfg.get("dropout", 0.5),
                   sigmoid=True)
        m.load_state_dict(d["model_state"])
        m.eval()
        _model = m
    return _model


def cache_dir():
    return os.path.join(ROOT, "cache")


def analyze_video_file(path):
    """Extract PPG from a video file and return the analysis dict."""
    vid = os.path.splitext(os.path.basename(path))[0]
    res = extract_ppg(path, video_id=vid, cache_dir=cache_dir())
    # run model on all segment maps
    model = get_model()
    probs = []
    maps = res["maps"]
    with torch.no_grad():
        for s in range(maps.shape[0]):
            x = torch.tensor(maps[s, 0].astype(np.float32).reshape(1, 1, 128, 64),
                              dtype=torch.float32)
            p = model(x)
            probs.append(float(torch.sigmoid(p[0]).item()))
    prob_fake = float(np.mean(probs)) if len(probs) else 0.5
    label = "FAKE" if prob_fake >= 0.5 else "REAL"
    return {
        "label": label,
        "prob_fake": prob_fake,
        "coherence": float(res["coherence"]),
        "n_windows": int(res["n_segments"]),
        "waveforms": {
            "forehead": res["waveforms"][0].tolist(),
            "left_cheek": res["waveforms"][1].tolist(),
            "right_cheek": res["waveforms"][2].tolist(),
        },
        "ppg_maps": [m.shape for m in maps] if hasattr(maps, "shape") else None,
        "_maps": maps,
    }


def png_base64(map_img):
    """Render a 128x64 map to a base64 PNG."""
    import io
    from PIL import Image
    arr = np.asarray(map_img, dtype=np.float32)
    # normalize to 0-255
    img = Image.fromarray((arr - arr.min()) / max(1e-8, arr.max() - arr.min()) * 255).astype(np.uint8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(None)):
    if file is None:
        raise HTTPException(status_code=400, detail="no file")
    content = await file.read()
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(file.filename or "x.mp4")[1] or ".mp4", delete=False) as f:
        f.write(content)
        path = f.name
    try:
        res = analyze_video_file(path)
    finally:
        os.unlink(path)
    maps = res.pop("_maps", None)
    if maps is not None:
        # add base64 of the first map
        res["ppg_map_png_base64"] = png_base64(maps[0, 0])
    return JSONResponse(content=res)


@app.get("/live")
def live(window: int = 0, video: str = ""):
    if not video:
        raise HTTPException(status_code=400, detail="video required")
    if not os.path.exists(video):
        raise HTTPException(status_code=404, detail="video not found")
    res = analyze_video_file(video)
    maps = res.pop("_maps", None)
    if maps is not None:
        res["ppg_map_png_base64"] = png_base64(maps[window % maps.shape[0], 0])
    return JSONResponse(content=res)


# serve frontend
frontend_dir = os.path.join(ROOT, "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir), name="frontend")
