"""One centered 256-frame sample per clip, with native-rate processing."""

from pathlib import Path

import cv2
import numpy as np
from scipy import signal

from . import landmarks

SEG = 256
ROIS = ("forehead", "left_cheek", "right_cheek")
BAND = (0.7, 3.0)
METHODS = ("GREEN", "CHROM", "POS")


DEFAULT = "CHROM"
CACHE_VERSION = "chrom256-v2"


def collect(path, first=False, adaptive=False):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 6:
            raise ValueError("Missing or insufficient frame rate")
        start = (
            0 if first else max(0, (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - SEG) // 2)
        )
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("Cannot seek to center")
        for _ in range(SEG):
            ok, frame = cap.read()
            if not ok:
                break
            scale = min(1.0, 640 / frame.shape[1])
            frames.append(
                cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            )
    finally:
        cap.release()
    if len(frames) < SEG * 0.95:
        raise ValueError("Insufficient frames")
    stats = {}
    boxes = landmarks.track_faces(frames, fps=fps, stats=stats, rectangles=True)
    rgb = np.full((3, len(frames), 3), np.nan)
    lower, upper = (25, 130, 75), (249, 180, 132)
    if adaptive:
        # Calibrate once per window from interior cheek/forehead pixels.
        samples = []
        for frame, rects in zip(frames[::8], boxes[::8]):
            if rects is None:
                continue
            for x, y, u, v in np.maximum(0, rects.round().astype(int)):
                patch = frame[y:v:3, x:u:3]
                if patch.size:
                    samples.append(
                        cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
                    )
        if not samples:
            raise ValueError("No face")
        _, cr, cb = map(int, np.median(np.concatenate(samples), axis=0))
        lower = (20, max(117, cr - 12), max(64, cb - 12))
        upper = (249, min(190, cr + 12), min(145, cb + 12))
        stats["adaptive"] = 1
    for i, (frame, rects) in enumerate(zip(frames, boxes)):
        if rects is None:
            continue
        for k, (x, y, u, v) in enumerate(np.maximum(0, rects.round().astype(int))):
            patch = frame[y:v, x:u]
            if not patch.size:
                continue
            mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb), lower, upper)
            if cv2.countNonZero(mask) >= max(20, mask.size * 0.1):
                rgb[k, i] = cv2.mean(patch, mask)[:3][::-1]
    return rgb, fps, stats


def signals(rgb, fps):
    """Window-normalized projections. Reject unreliable tracks before filling gaps."""
    n = rgb.shape[1]
    t = np.arange(n)
    data = rgb.copy()
    for roi in data:
        good = np.flatnonzero(np.isfinite(roi).all(axis=1))
        if len(good) < 0.85 * n or np.diff(np.r_[-1, good, n]).max() - 1 > 0.4 * fps:
            raise ValueError("Insufficient usable skin samples")
        for channel in roi.T:
            channel[:] = np.interp(t, good, channel[good])
    data = np.pad(data, ((0, 0), (0, SEG - n), (0, 0)), mode="reflect")
    # raw amplitude statistics of the un-normalized masked-mean RGB traces
    raw = signal.detrend(data, axis=1)
    raw_power = np.zeros(data.shape[0], dtype=np.float64)
    for k in range(data.shape[0]):
        raw_power[k] = float(np.mean(np.abs(raw[k]) ** 2))
    raw_std = data.std(axis=1).mean(axis=1)
    raw_range = (data.max(axis=1) - data.min(axis=1)).mean(axis=1)
    normalized = data / data.mean(axis=1, keepdims=True) - 1
    sos = signal.butter(3, BAND, btype="bandpass", fs=fps, output="sos")
    r, g, b = signal.sosfiltfilt(
        sos, signal.detrend(normalized, axis=1), axis=1
    ).transpose(2, 0, 1)

    def project(x, y, sign):
        return x + sign * y * x.std(1, keepdims=True) / np.maximum(
            y.std(1, keepdims=True), 1e-10
        )

    projections = (
        g,
        project(3 * r - 2 * g, 1.5 * r + g - 1.5 * b, -1),
        project(g - b, g + b - 2 * r, 1),
    )
    result = {}
    for name, x in zip(METHODS, projections):
        sd = x.std(1, keepdims=True)
        if np.any(sd < 1e-9):
            raise ValueError("Constant projection")
        result[name] = ((x - x.mean(1, keepdims=True)) / sd).astype(np.float32)
    return result, {
        "raw_std": raw_std.astype(np.float32),
        "raw_range": raw_range.astype(np.float32),
        "raw_pulse_power": raw_power.astype(np.float32),
    }


def coherence(waves):
    """Each ROI against its two peers, then the three-pair mean."""
    c = np.corrcoef(waves)
    np.fill_diagonal(c, 0)
    return np.r_[c.sum(1) / 2, c.sum() / 6]


def make_map(waves, fps):
    """128 time positions by 64 pulse frequencies, averaged across ROIs."""
    width = min(SEG, round(4 * fps))
    padded = np.pad(waves, ((0, 0), (width // 2, (width - 1) // 2)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1)[:, ::2]
    taper = np.hanning(width)
    spectra = np.abs(np.fft.rfft(windows * taper, n=1024)) / taper.sum()
    freq = np.fft.rfftfreq(1024, 1 / fps)
    grid = np.linspace(*BAND, 64)
    return np.array(
        [np.interp(grid, freq, row) for row in spectra.mean(0)], dtype=np.float16
    )


def analyze(path):
    """Use the first window only when the center fails signal quality checks."""
    for first, adaptive in [(False, False), (False, True), (True, True)]:
        try:
            rgb, fps, stats = collect(path, first=first, adaptive=adaptive)
            waves, raw = signals(rgb, fps)
        except ValueError:
            if first:
                raise
            continue
        stats["first_window"] = int(first)
        return waves, fps, rgb.shape[1], stats, raw


def extract_ppg(path, video_id=None, cache_dir=None, force=False):
    """Keep the existing map shape and expose both aggregate and ROI scores."""
    key = video_id or Path(path).stem
    cache = Path(cache_dir) / (key + ".npz") if cache_dir else None
    if cache and cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved.get("version", "")) == CACHE_VERSION:
                return {
                    k: saved[k].item() if saved[k].ndim == 0 else saved[k]
                    for k in saved.files
                    if k != "version"
                }
    waves, fps, n, stats, raw = analyze(path)
    w = waves[DEFAULT]
    c = coherence(w[:, :n])
    result = dict(
        maps=make_map(w, fps)[None, None],
        waveforms=w,
        coherence=float(c[-1]),
        roi_coherence=c[:3],
        right_cheek_coherence=float(c[2]),
        n_segments=1,
        valid_frames=n,
        fps=fps,
        method=DEFAULT,
        **stats,
        **raw,
    )
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, version=CACHE_VERSION, **result)
    return result
