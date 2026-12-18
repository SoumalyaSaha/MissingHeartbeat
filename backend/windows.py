"""Bounded-memory face sampling for uploads, including unindexed streams."""
import cv2
import numpy as np

from crops import CACHE, detect_crop


def sample(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        # Count decoded frames because WebM/MKV may lack a valid frame count.
        n = 0
        while cap.grab():
            n += 1
    finally:
        cap.release()
    if n < 4:
        return [], 0
    fps = fps if np.isfinite(fps) and fps > 0 else 30
    span = min(n, max(8, round(min(240, fps))))
    count = min(5, max(1, n // span))
    net = cv2.FaceDetectorYN.create(str(CACHE / "face.onnx"), "", (320, 320), .65)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    windows = []
    pos = -1
    try:
        for i in range(count):
            center = int((i + .5) * n / count)
            start = max(0, min(n-span, center-span//2))
            crops = []
            for idx in np.unique(np.linspace(start, start+span-1, 8).round().astype(int)):
                while pos < idx:
                    if not cap.grab():
                        return windows, count
                    pos += 1
                ok, frame = cap.retrieve()
                if ok:
                    crop = detect_crop(frame, net)
                    if crop is not None:
                        crops.append(crop)
            if len(crops) >= 4:
                indices = np.linspace(0, len(crops)-1, 8).round().astype(int)
                windows.append((center, np.stack(crops)[indices]))
    finally:
        cap.release()
    return windows, count
