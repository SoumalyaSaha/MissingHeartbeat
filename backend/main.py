"""FastAPI backend: POST /analyze (upload), GET /live (live-window),
GET /health; serves the frontend."""

import logging
import threading
from starlette.concurrency import run_in_threadpool
from backend import appearance
import base64
import io
import os
import sys
import tempfile

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# keep temp/spool files on the project drive (C: can be full)
import tempfile  # noqa: E402
_TMP = os.path.join(ROOT, "cache", "tmp")
os.makedirs(_TMP, exist_ok=True)
tempfile.tempdir = _TMP

from model.cnn import PPGCNN, load_cache, normalize_map  # noqa: E402
from ppg.extract import extract_ppg  # noqa: E402

app = FastAPI(title="MissingHeartbeat")

_model = None
_calibration = None


def get_calibration():
    """Camera calibration blob (results/camera_calibration.json) or None."""
    global _calibration
    if _calibration is None:
        path = os.path.join(ROOT, "results", "camera_calibration.json")
        if os.path.exists(path):
            import json
            try:
                _calibration = json.load(open(path, encoding="utf-8"))
            except Exception:
                _calibration = {}
        else:
            _calibration = {}
    return _calibration or None


def calibrated_verdict(prob_fake, coherence):
    """Informational camera-calibration score.

    The calibration failed its held-out check (0/2, LOO 37.5%), so it is
    NOT the primary verdict - it is only reported as an extra field.
    Returns dict(score) or None when no calibration is available.
    """
    cal = get_calibration()
    if not cal:
        return None
    mu = np.asarray(cal["scaler"]["mu"], dtype=np.float64)
    sd = np.asarray(cal["scaler"]["sd"], dtype=np.float64)
    coef = np.asarray(cal["coef"], dtype=np.float64)
    b = float(cal["intercept"])
    z = (np.asarray([prob_fake, coherence], dtype=np.float64) - mu) / sd
    score = float(1.0 / (1.0 + np.exp(-(z @ coef + b))))
    return {"score": score}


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


def png_base64(map_img):
    """Render a 128x64 map to a base64 PNG."""
    arr = np.asarray(map_img, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        arr = np.zeros_like(arr)
    else:
        arr = (arr - lo) / (hi - lo) * 255.0
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def frame_png_base64(path):
    """First frame with ROI overlay, as a base64 PNG (best effort)."""
    try:
        import cv2
        from ppg import landmarks
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return ""
        h, w = frame.shape[:2]
        if w > 640:
            sc = 640.0 / w
            frame = cv2.resize(frame, (640, int(round(h * sc))))
            h, w = frame.shape[:2]
        bboxes, pts_list = landmarks.track_faces([frame], fps=30.0)
        pts = pts_list[0] if pts_list else None
        bbox = bboxes[0] if bboxes else None
        masks = None
        if pts is not None:
            masks = landmarks.roi_masks_from_landmarks(pts, w, h)
        elif bbox is not None:
            masks = landmarks.roi_masks(bbox, w, h)
        colors = {"forehead": (0, 255, 0), "left_cheek": (255, 128, 0),
                  "right_cheek": (0, 128, 255), "mid_face": (255, 0, 255)}
        if masks:
            for k, m in masks.items():
                ys, xs = np.where(m)
                if len(xs) == 0:
                    continue
                cv2.rectangle(frame, (int(xs.min()), int(ys.min())),
                               (int(xs.max()), int(ys.max())), colors[k], 2)
        ok, buf = cv2.imencode(".png", frame)
        return base64.b64encode(buf.tobytes()).decode() if ok else ""
    except Exception:
        return ""


def supporting_pulse(path, vid=None):
    """Extract PPG from a video file and return the analysis dict."""
    if vid is None:
        import hashlib
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        vid = "api_" + h.hexdigest()[:12]
    # short/slow clips (e.g. 5 s webcam) are resampled to 30 fps
    from tools.camera_common import ensure_analyzable
    work_path = ensure_analyzable(path, os.path.join(ROOT, "cache", "resampled"))
    res = extract_ppg(work_path, video_id=vid, cache_dir=cache_dir())
    model = get_model()
    probs = []
    maps = res["maps"]
    with torch.no_grad():
        for s in range(maps.shape[0]):
            x = torch.tensor(normalize_map(maps[s, 0]).reshape(1, 1, 128, 64),
                             dtype=torch.float32)
            probs.append(float(model(x)[0].item()))
    prob_fake = float(np.mean(probs)) if probs else 0.5
    coherence = float(res["coherence"])
    cal = calibrated_verdict(prob_fake, coherence)
    return {
        "rppg_prob_fake": prob_fake,
        "camera_calibration_score": cal["score"] if cal else None,
        "coherence": coherence,
        "n_windows": int(res["n_segments"]),
        "waveforms": {
            "forehead": res["waveforms"][0].tolist(),
            "left_cheek": res["waveforms"][1].tolist(),
            "right_cheek": res["waveforms"][2].tolist(),
        },
        "ppg_map_png_base64": png_base64(maps[0, 0]) if len(maps) else "",
        "frame_png_base64": frame_png_base64(work_path),
    }


_inference_lock = threading.Lock()


def analyze_video_file(path, webcam=False):
    with _inference_lock:
        result = dict(label="LOW CONFIDENCE", verdict_basis="webcam-abstain",
                      prob_fake=None, verdict_score=None)
        if not webcam:
            if not appearance.ready():
                raise HTTPException(status_code=503, detail="Appearance assets missing")
            result = appearance.analyze(path)
        try:
            result.update(supporting_pulse(path))
        except Exception:
            logging.exception("Pulse evidence unavailable")
            result.update(rppg_prob_fake=None, coherence=None, n_windows=0)
        return result


@app.get("/health")
def health():
    return {"status": "ok", "appearance_ready": appearance.ready()}


@app.post("/analyze")
async def analyze(request: Request):
    # parse the multipart body ourselves: 4K camera clips exceed the
    # 1 MB default part size of starlette's form parser
    form = await request.form(max_part_size=2**31)
    file = form.get("file")
    if file is None:
        raise HTTPException(status_code=400, detail="no file")
    content = await file.read()
    suffix = os.path.splitext(file.filename or "x.mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(content)
        path = f.name
    try:
        webcam = form.get("source", "upload") != "upload" or file.filename == "webcam.webm"
        return JSONResponse(content=await run_in_threadpool(analyze_video_file, path, webcam))
    finally:
        os.unlink(path)


@app.get("/live")
def live(window: int = 0, video: str = ""):
    if not video:
        raise HTTPException(status_code=400, detail="video required")
    if not os.path.exists(video):
        raise HTTPException(status_code=404, detail="video not found")
    return JSONResponse(content=analyze_video_file(video, webcam=True))


from fastapi.responses import StreamingResponse
from backend.pulse import stream
import json


@app.post("/pulse")
async def pulse(request: Request):
    form = await request.form(max_part_size=2**31)
    file = form.get("file")
    if not hasattr(file, "file"):
        raise HTTPException(status_code=400, detail="video required")
    try:
        with tempfile.NamedTemporaryFile(suffix=".video",delete=False) as f:
            path = f.name
            while chunk := await file.read(1024*1024):
                f.write(chunk)
    except Exception:
        if "path" in locals():
            os.unlink(path)
        raise
    finally:
        await file.close()

    async def events():
        rows = stream(path)
        try:
            while True:
                row = await run_in_threadpool(next, rows, None)
                if row is None:
                    break
                yield json.dumps(row,allow_nan=False)+"\n"
        finally:
            rows.close()
            os.unlink(path)

    return StreamingResponse(events(),media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering":"no"})


frontend_dir = os.path.join(ROOT, "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
