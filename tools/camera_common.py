"""Shared helpers for camera clips (backend + sweep).

The rPPG extraction needs ~243+ frames for its 256-frame window. Camera
clips can be shorter or slower (e.g. 157 frames at 15 fps); we resample
them to 30 fps by nearest frames, preserving duration (and therefore pulse
frequencies), and downscale to 640 px width (the extraction's working size).
"""

import os

import cv2

TARGET_FPS = 30.0
MIN_FRAMES = 243
MAX_WIDTH = 640


def probe(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return float(fps), n


def ensure_analyzable(path, out_dir):
    """Return a path usable by the extraction (resampled copy if needed)."""
    fps, n = probe(path)
    if n >= MIN_FRAMES or not (1 <= fps <= 240) or n <= 0:
        return path
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, "resampled_" + os.path.splitext(os.path.basename(path))[0] + ".mp4")
    if os.path.exists(dest):
        return dest
    cap = cv2.VideoCapture(path)
    out = None
    k = 0
    try:
        for idx in range(max(n, 1)):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > MAX_WIDTH:
                sc = MAX_WIDTH / float(w)
                frame = cv2.resize(frame, (MAX_WIDTH, int(round(h * sc))),
                                   interpolation=cv2.INTER_AREA)
            if out is None:
                hh, ww = frame.shape[:2]
                out = cv2.VideoWriter(dest, cv2.VideoWriter_fourcc(*"mp4v"),
                                      TARGET_FPS, (ww, hh))
            # emit this source frame for every output slot it covers
            while k / TARGET_FPS < (idx + 1) / fps:
                out.write(frame)
                k += 1
    finally:
        cap.release()
        if out is not None:
            out.release()
    return dest
