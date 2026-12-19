"""FastAPI backend: POST /analyze (upload), GET /live (live-window),
GET /health; serves the frontend."""

import logging
import shutil
import json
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
    work_path = ensure_analyzable(path, os.path.join(ROOT, "cache", "resampled", vid))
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
        "pulse_windows": int(res["n_segments"]),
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
            try:
                result = appearance.analyze(path)
            except Exception:
                logging.exception("Video analysis failed")
                return dict(label="LOW CONFIDENCE", prob_fake=None, verdict_score=None,
                            verdict_basis="unavailable", n_windows=0, attempted_windows=0,
                            pulse_windows=0, coherence=None, message="Unable to analyze this video.")
            if result["verdict_basis"] == "no-face":
                return dict(result, pulse_windows=0, coherence=None)
        try:
            pulse = supporting_pulse(path)
            json.dumps(pulse, allow_nan=False)
            if not pulse["pulse_windows"] or pulse["coherence"] is None:
                raise ValueError("No measurable pulse")
            result.update(pulse)
        except Exception:
            logging.exception("Pulse evidence unavailable")
            result.update(rppg_prob_fake=None, coherence=None, pulse_windows=0,
                          label="LOW CONFIDENCE",
                          message=((result.get("message") or "") + " Pulse coherence unavailable. Appearance score only.").strip())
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
    if not hasattr(file, "file"):
        raise HTTPException(status_code=400, detail="invalid file")
    suffix = os.path.splitext(file.filename or "x.mp4")[1] or ".mp4"
    if suffix.lower() not in {".mp4", ".mov", ".webm", ".mkv"}:
        suffix = ".video"
    with tempfile.TemporaryDirectory(dir=_TMP) as folder:
        path = os.path.join(folder, "input" + suffix)
        try:
            with open(path, "wb") as target:
                await run_in_threadpool(shutil.copyfileobj, file.file, target)
        finally:
            await file.close()
        webcam = form.get("source", "upload") != "upload"
        return JSONResponse(content=await run_in_threadpool(analyze_video_file, path, webcam))


@app.get("/live")
def live(window: int = 0, video: str = ""):
    if not video:
        raise HTTPException(status_code=400, detail="video required")
    if not os.path.exists(video):
        raise HTTPException(status_code=404, detail="video not found")
    return JSONResponse(content=analyze_video_file(video, webcam=True))


frontend_dir = os.path.join(ROOT, "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
