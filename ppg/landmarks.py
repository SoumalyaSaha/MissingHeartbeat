"""Face landmark tracking and ROI definition.

Primary: MediaPipe Tasks FaceLandmarker (VIDEO running mode) with
models/face_landmarker.task.
Fallbacks: dlib HOG + 68-point predictor, then Haar cascade bbox with
temporal smoothing.

ROIs (forehead, left cheek, right cheek, mid_face) are pixel masks built
from an ~32 subregion grid inside the face bounding box.
"""

import os

import cv2
import numpy as np

ROIS = ("forehead", "left_cheek", "right_cheek", "mid_face")

_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "models", "face_landmarker.task")


def make_landmarker(model_path=None):
    """Create a MediaPipe Tasks FaceLandmarker in VIDEO mode, or None."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except Exception:
        return None
    path = model_path or _MODEL
    if not os.path.exists(path):
        return None
    try:
        base = python.BaseOptions(model_asset_path=path)
        opts = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        return vision.FaceLandmarker.create_from_options(opts)
    except Exception:
        return None


def _mp_detect(landmarker, frame, timestamp_ms):
    """Run FaceLandmarker on a BGR frame. Returns (pts Nx3 or None, bbox)."""
    import mediapipe as mp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect_for_video(img, timestamp_ms)
    if not res.face_landmarks:
        return None, None
    pts = np.asarray([[p.x, p.y, p.z] for p in res.face_landmarks[0]],
                     dtype=np.float32)
    h, w = frame.shape[:2]
    xs = np.clip(pts[:, 0], 0, 1) * w
    ys = np.clip(pts[:, 1], 0, 1) * h
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return pts, bbox


def _dlib_detect(frame, detector=None, predictor=None):
    try:
        import dlib
    except Exception:
        return None, None
    try:
        if detector is None:
            detector = dlib.get_frontal_face_detector()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)
        if not faces:
            return None, None
        r = max(faces, key=lambda f: f.width() * f.height())
        return None, (r.left(), r.top(), r.right(), r.bottom())
    except Exception:
        return None, None


def _haar_detect(frame, cascade=None):
    try:
        if cascade is None:
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades.replace("\\", "/") +
                "/haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        return (int(x), int(y), int(x + w), int(y + h))
    except Exception:
        return None


def _smooth_bboxes(bboxes, alpha=0.3):
    """Temporal smoothing; interpolate gaps linearly."""
    out = []
    last = None
    for b in bboxes:
        if b is None:
            out.append(last)
            continue
        b = np.asarray(b, dtype=np.float64)
        if last is None:
            last = b
        else:
            last = alpha * b + (1 - alpha) * last
        out.append(tuple(int(round(v)) for v in last))
    # forward fill leading gaps
    first = next((b for b in out if b is not None), None)
    out = [b if b is not None else first for b in out]
    return out


def track_faces(frames, detect_every=3, fps=30.0, model_path=None):
    """Track the face over a list of BGR frames.

    Returns (bboxes, pts_list):
      bboxes: (x0,y0,x1,y1) or None per frame (temporally smoothed)
      pts_list: Nx3 normalized landmarks or None per frame
    """
    n = len(frames)
    bboxes = [None] * n
    pts_list = [None] * n
    landmarks = {}
    landmarker = make_landmarker(model_path)
    if landmarker is not None:
        try:
            for i in range(n):
                if i % detect_every != 0 and i > 0 and bboxes[i - 1] is not None:
                    bboxes[i] = bboxes[i - 1]
                    pts_list[i] = pts_list[i - 1]
                    continue
                ts = int(i * 1000.0 / max(fps, 1.0))
                pts, bbox = _mp_detect(landmarker, frames[i], ts)
                if pts is not None:
                    landmarks[i] = pts
                bboxes[i] = bbox
                pts_list[i] = pts
        finally:
            try:
                landmarker.close()
            except Exception:
                pass
        if any(b is not None for b in bboxes):
            return _smooth_bboxes(bboxes), pts_list

    # fallback: dlib then Haar
    for i in range(0, n, detect_every):
        _, bbox = _dlib_detect(frames[i])
        if bbox is None:
            bbox = _haar_detect(frames[i])
        bboxes[i] = bbox
    # fill gaps between detections
    last = None
    for i in range(n):
        if bboxes[i] is None:
            bboxes[i] = last
        else:
            last = bboxes[i]
    return _smooth_bboxes(bboxes), pts_list


def roi_masks(bbox, w, h, n_subregions=32):
    """Boolean masks for the ROIs, built from a subregion grid."""
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(x0, w - 1))
    y0 = max(0, min(y0, h - 1))
    x1 = max(x0 + 1, min(x1, w - 1))
    y1 = max(y0 + 1, min(y1, h - 1))
    bw = float(x1 - x0 + 1)
    bh = float(y1 - y0 + 1)
    masks = {k: np.zeros((h, w), dtype=bool) for k in ROIS}
    xs = np.linspace(x0, x1, n_subregions + 1)
    ys = np.linspace(y0, y1, n_subregions + 1)
    for i in range(n_subregions):
        xa = max(0, min(int(round(xs[i])), w - 1))
        xb = max(xa, min(int(round(xs[i + 1])), w - 1))
        ya = max(0, min(int(round(ys[i])), h - 1))
        yb = max(ya, min(int(round(ys[i + 1])), h - 1))
        sub = np.zeros((h, w), dtype=bool)
        if yb > ya:
            sub[ya:yb + 1, xa:xb + 1] = True
        cx = ((xs[i] + xs[i + 1]) / 2 - x0) / bw
        cy = ((ys[i] + ys[i + 1]) / 2 - y0) / bh
        if cy < 0.35:
            name = "forehead"
        elif cx < 0.5:
            name = "left_cheek"
        elif cx > 0.5:
            name = "right_cheek"
        else:
            name = "mid_face"
        masks[name] |= sub
    return masks


def roi_masks_from_landmarks(pts, w, h):
    """ROI masks from FaceLandmarker points (normalized x, y).

    Uses canonical FaceMesh indices for face geometry:
      10 top of forehead, 152 chin, 234 left edge, 454 right edge,
      brows 107/336/66/296, eyes 159/386, lips 13/14, nose 1.
    Falls back to roi_masks(bbox) if the point count is too small.
    """
    if pts is None or len(pts) < 468:
        if pts is not None:
            xs = np.clip(pts[:, 0], 0, 1) * w
            ys = np.clip(pts[:, 1], 0, 1) * h
            return roi_masks((int(xs.min()), int(ys.min()),
                              int(xs.max()), int(ys.max())), w, h)
        return None
    p = pts[:, :2] * np.array([w, h], dtype=np.float32)

    def P(i):
        return p[i]

    top_y = P(10)[1]
    chin_y = P(152)[1]
    lx = P(234)[0]
    rx = P(454)[0]
    brow_y = float(np.mean([P(107)[1], P(336)[1], P(66)[1], P(296)[1]]))
    eye_y = float(np.mean([P(159)[1], P(386)[1]]))
    mouth_y = float(np.mean([P(13)[1], P(14)[1]]))
    nose_x = float(P(1)[0])
    fh = max(chin_y - top_y, 1.0)
    fw = max(rx - lx, 1.0)

    masks = {k: np.zeros((h, w), dtype=bool) for k in ROIS}

    def rect(xa, ya, xb, yb):
        xa = max(0, min(int(xa), w - 1))
        xb = max(xa + 1, min(int(xb), w - 1))
        ya = max(0, min(int(ya), h - 1))
        yb = max(ya + 1, min(int(yb), h - 1))
        m = np.zeros((h, w), dtype=bool)
        m[ya:yb, xa:xb] = True
        return m

    masks["forehead"] = rect(lx + 0.18 * fw, top_y + 0.06 * fh,
                            rx - 0.18 * fw, brow_y - 0.02 * fh)
    masks["left_cheek"] = rect(lx + 0.08 * fw, eye_y + 0.03 * fh,
                              nose_x - 0.12 * fw, mouth_y - 0.06 * fh)
    masks["right_cheek"] = rect(nose_x + 0.12 * fw, eye_y + 0.03 * fh,
                               rx - 0.08 * fw, mouth_y - 0.06 * fh)
    masks["mid_face"] = rect(nose_x - 0.10 * fw, eye_y + 0.03 * fh,
                            nose_x + 0.10 * fw, mouth_y - 0.06 * fh)
    return masks
