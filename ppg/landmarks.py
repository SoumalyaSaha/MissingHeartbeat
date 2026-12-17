"""VIDEO face tracking with smoothed image-left and image-right ROIs."""

import os

import cv2
import numpy as np

ROIS = ("forehead", "left_cheek", "right_cheek", "mid_face")

_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "face_landmarker.task",
)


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
    pts = np.asarray([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
    h, w = frame.shape[:2]
    xs = np.clip(pts[:, 0], 0, 1) * w
    ys = np.clip(pts[:, 1], 0, 1) * h
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return pts, bbox


def track_faces(
    frames, detect_every=2, fps=30.0, model_path=None, stats=None, *, rectangles=False
):
    """Interpolate geometry between detections. Never mix landmark layouts."""
    from functools import lru_cache
    from scipy.ndimage import gaussian_filter1d

    @lru_cache(None)
    def dlib_models():
        path = os.getenv(
            "DLIB_68_MODEL",
            os.path.join(
                os.path.dirname(_MODEL), "shape_predictor_68_face_landmarks.dat"
            ),
        )
        try:
            import dlib

            return dlib.get_frontal_face_detector(), dlib.shape_predictor(path)
        except (ImportError, RuntimeError, OSError):
            return None

    @lru_cache(None)
    def haar():
        return cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        )

    def fallback(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        models = dlib_models()
        if models:
            detector, predictor = models
            faces = detector(gray, 0)
            if faces:
                face = max(faces, key=lambda r: r.area())
                pts = np.array([(p.x, p.y) for p in predictor(gray, face).parts()])
                if len(pts) == 68:
                    return "dlib", pts
        cascade = haar()
        if not cascade.empty():
            faces = cascade.detectMultiScale(gray, 1.1, 5)
            if len(faces):
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                return "haar", np.array([[x, y], [x + w, y + h]])
        return "missing", None

    tracker = make_landmarker(model_path)
    samples = []
    boxes, landmarks = [], []
    try:
        for i in range(0, len(frames), detect_every):
            frame = frames[i]
            pts = None
            if tracker is not None:
                try:
                    pts, _ = _mp_detect(tracker, frame, round(i * 1000 / fps))
                except (RuntimeError, ValueError):
                    tracker.close()
                    tracker = None
            if pts is None:
                kind, points = fallback(frame)
            else:
                kind, points = "mediapipe", pts[:, :2] * frame.shape[1::-1]
            if stats is not None:
                stats[kind] = stats.get(kind, 0) + 1
            if rectangles:
                samples.append(None if points is None else geometry(points))
            else:
                # Preserve the preview API used by the backend.
                box = normalized = None
                if points is not None:
                    box = tuple(np.r_[points.min(0), points.max(0)].round().astype(int))
                    if kind != "haar":
                        normalized = (
                            pts if pts is not None else points / frame.shape[1::-1]
                        )
                count = min(detect_every, len(frames) - i)
                boxes.extend([box] * count)
                landmarks.extend([normalized] * count)
    finally:
        if tracker is not None:
            tracker.close()
    if not rectangles:
        return boxes, landmarks
    valid = [i for i, x in enumerate(samples) if x is not None]
    if not valid:
        return [None] * len(frames)
    times = np.array(valid) * detect_every
    t = np.arange(len(frames))
    values = np.stack([samples[i] for i in valid]).reshape(len(valid), -1)
    rects = np.stack([np.interp(t, times, col) for col in values.T], axis=1)
    rects = gaussian_filter1d(rects, max(0.7, fps * 0.04), axis=0)
    near = np.searchsorted(times, t)
    dist = np.minimum(
        abs(times[near - 1] - t), abs(times[near.clip(max=len(times) - 1)] - t)
    )
    return [
        r if d <= fps * 0.2 else None for r, d in zip(rects.reshape(-1, 3, 4), dist)
    ]


def geometry(p):
    """Return pixel rectangles for forehead and both cheeks."""
    x, y = p.T
    if len(p) == 2:
        a, b = p[0]
        w, h = p[1] - p[0]
        return np.array(
            [
                [0.24, 0.10, 0.76, 0.29],
                [0.12, 0.53, 0.38, 0.74],
                [0.62, 0.53, 0.88, 0.74],
            ]
        ) * [w, h, w, h] + [a, b, a, b]
    if len(p) == 68:
        left, right, nose = x[1], x[15], x[30]
        brow = y[17:27].mean()
        top = brow - 0.36 * (y[8] - brow)
        eyes, mouth = y[36:48].max(), y[[48, 54]].mean()
    else:
        left, right, nose = x[234], x[454], x[1]
        top, brow = y[10], y[[107, 336, 66, 296]].mean()
        eyes, mouth = y[[145, 374]].max(), y[[61, 291]].mean()
    w = right - left
    a, b = eyes + 0.10 * (mouth - eyes), mouth - 0.16 * (mouth - eyes)
    # Limit margins to the visible half-face during yaw.
    lw = min(w, 2.8 * (nose - left))
    rw = min(w, 2.8 * (right - nose))
    return np.array(
        [
            [
                left + 0.23 * w,
                top + 0.17 * (brow - top),
                right - 0.23 * w,
                brow - 0.13 * (brow - top),
            ],
            [left + 0.10 * lw, a, nose - 0.13 * lw, b],
            [nose + 0.13 * rw, a, right - 0.10 * rw, b],
        ]
    )


def _masks(rects, w, h):
    masks = {}
    for name, (x, y, u, v) in zip(ROIS, np.maximum(0, rects.round().astype(int))):
        mask = np.zeros((h, w), dtype=bool)
        mask[y:v, x:u] = True
        masks[name] = mask
    return masks


def roi_masks(bbox, w, h):
    return _masks(geometry(np.asarray(bbox).reshape(2, 2)), w, h)


def roi_masks_from_landmarks(pts, w, h):
    return _masks(geometry(pts[:, :2] * [w, h]), w, h)
