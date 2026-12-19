"""Follow-up Task 2: pulse measurement only (not classification).

For real_2..5, source_fake_1..5 and the prompt-named generative clip:
  * decode all frames, track the face with the repository MediaPipe tracker
    and sample forehead + left/right cheek RGB means over skin pixels;
  * band-pass each ROI's normalised RGB at 0.7-3.5 Hz and compute the CHROM
    projection (3R-2G - alpha*(1.5R+G-1.5B));
  * report forehead-vs-cheek waveform coherence, pulse-band SNR, the BPM
    estimate from the averaged ROI spectrum, and a waveform-quality grade.

Weak or absent signals are reported as "not measurable" with BPM = null.
The rPPG CNN probability is deliberately not computed or used.

No clips other than the ten exact paths below are opened.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import signal as sps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "calibration" / "pulse_measurement.json"
sys.path.insert(0, str(ROOT))

from ppg import landmarks  # noqa: E402

BAND = (0.7, 3.5)  # Hz
ROIS = ("forehead", "left_cheek", "right_cheek")
LOWER = (25, 130, 75)   # YCrCb skin gate, same as ppg/extract.py
UPPER = (249, 180, 132)
MIN_COVERAGE = 0.85     # same valid-frame requirement as ppg/extract.py
MAX_GAP_SEC = 0.4
MIN_DURATION_SEC = 4.0  # need at least a few pulse cycles to measure anything

# Pre-declared measurability criteria (no tuning on these clips):
MIN_COHERENCE = 0.30    # forehead-vs-cheek CHROM correlation
MIN_SNR_DB = 0.0        # peak-band power >= rest-of-band power
GOOD_COHERENCE = 0.50
GOOD_SNR_DB = 6.0

CLIPS = [
    *[(f"real_{i}", "phone_real", Path(f"D:/datasets/camera_test/real_{i}.mp4"))
      for i in range(2, 6)],
    *[(f"source_fake_{i}", "source_fake",
       Path(f"D:/replay_sources/source_fake_{i}.mp4")) for i in range(1, 6)],
    ("gen_prompt_indian_man", "generative",
     Path("D:/generate a video of a indian man 257661 aki.mp4")),
]


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            scale = min(1.0, 640.0 / frame.shape[1])
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        cap.release()
    return frames, fps


def roi_rgb(frames, fps):
    """Mean RGB for forehead, left cheek, right cheek per frame."""
    stats = {}
    rects = landmarks.track_faces(frames, detect_every=2, fps=fps,
                                  rectangles=True, stats=stats)
    n = len(frames)
    rgb = np.full((3, n, 3), np.nan, np.float64)
    skin_frac = np.zeros((3, n), np.float64)
    for i, (frame, r) in enumerate(zip(frames, rects)):
        if r is None:
            continue
        for k, (x, y, u, v) in enumerate(np.maximum(0, r.round().astype(int))):
            patch = frame[y:v, x:u]
            if patch.size == 0:
                continue
            mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb),
                               LOWER, UPPER)
            count = cv2.countNonZero(mask)
            if count >= max(20, mask.size * 0.1):
                rgb[k, i] = cv2.mean(patch, mask)[:3][::-1]
                skin_frac[k, i] = count / mask.size
    return rgb, skin_frac, stats


def roi_validity(rgb, fps):
    out = []
    n = rgb.shape[1]
    for k in range(3):
        good = np.isfinite(rgb[k]).all(axis=1)
        coverage = float(good.mean()) if n else 0.0
        if good.any():
            idx = np.flatnonzero(good)
            gaps = np.diff(np.r_[-1, idx, n]) - 1
            max_gap_frames = int(gaps.max())
        else:
            max_gap_frames = n
        out.append({
            "roi": ROIS[k],
            "coverage": round(coverage, 4),
            "max_gap_sec": round(max_gap_frames / fps, 3) if fps else None,
            "ok": bool(coverage >= MIN_COVERAGE
                       and max_gap_frames <= MAX_GAP_SEC * fps),
        })
    return out


def chrom_signals(rgb, fps, valid):
    """Band-passed CHROM waveform per valid ROI (z-scored)."""
    sigs = {}
    n = rgb.shape[1]
    sos = sps.butter(3, BAND, btype="bandpass", fs=fps, output="sos")
    t = np.arange(n)
    for k in range(3):
        if not valid[k]["ok"]:
            continue
        roi = rgb[k]
        good = np.isfinite(roi).all(axis=1)
        filled = np.empty_like(roi)
        for c in range(3):
            filled[:, c] = np.interp(t, t[good], roi[good, c])
        norm = filled / filled.mean(axis=0, keepdims=True) - 1.0
        r, g, b = sps.sosfiltfilt(
            sos, sps.detrend(norm, axis=0), axis=0
        ).T
        x = 3.0 * r - 2.0 * g
        y = 1.5 * r + g - 1.5 * b
        s = x - (x.std() / max(y.std(), 1e-10)) * y
        sd = s.std()
        if not np.isfinite(sd) or sd < 1e-12:
            continue
        sigs[k] = (s - s.mean()) / sd
    return sigs


def spectrum(sigs, fps):
    """Average one-sided PSD over valid ROI CHROM waveforms."""
    n = len(next(iter(sigs.values())))
    nfft = 32768
    psd_sum = None
    freqs = None
    for s in sigs.values():
        f, p = sps.periodogram(s, fs=fps, window="hann", detrend=False,
                               scaling="density", nfft=nfft)
        psd_sum = p if psd_sum is None else psd_sum + p
        freqs = f
    psd = psd_sum / len(sigs)
    duration = n / fps
    band_mask = (freqs >= BAND[0]) & (freqs <= BAND[1])
    f_band, p_band = freqs[band_mask], psd[band_mask]
    peak_i = int(np.argmax(p_band))
    f_peak = float(f_band[peak_i])
    band_total = float(np.trapezoid(p_band, f_band))
    half = max(0.10, 2.0 / duration)  # covers the Hann main lobe
    peak_mask = np.abs(f_band - f_peak) <= half
    peak_power = float(np.trapezoid(p_band[peak_mask], f_band[peak_mask]))
    rest_power = max(band_total - peak_power, 1e-30)
    snr_db = float(10.0 * math.log10(max(peak_power, 1e-30) / rest_power))
    concentration = float(peak_power / max(band_total, 1e-30))
    return {
        "f_peak_hz": f_peak,
        "bpm": f_peak * 60.0,
        "snr_db": snr_db,
        "peak_halfwidth_hz": half,
        "peak_concentration": concentration,
        "resolution_hz": 1.0 / duration,
    }


def measure_clip(cid, group, path):
    t0 = time.time()
    rec = {"clip": cid, "group": group, "path": str(path)}
    if not path.is_file():
        rec.update(error=f"missing file: {path}", measurable=False,
                   waveform_quality="not measurable", bpm=None)
        return rec
    try:
        frames, fps = read_frames(path)
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}", measurable=False,
                   waveform_quality="not measurable", bpm=None)
        return rec
    n = len(frames)
    rec.update(width=int(frames[0].shape[1]) if frames else None,
               height=int(frames[0].shape[0]) if frames else None,
               fps=round(fps, 3), frames=n,
               duration_sec=round(n / fps, 3) if fps else None)
    if n == 0 or not np.isfinite(fps) or fps <= 6:
        rec.update(error="missing/insufficient frame rate or frames",
                   measurable=False, waveform_quality="not measurable",
                   bpm=None)
        return rec
    if n / fps < MIN_DURATION_SEC:
        rec.update(error=f"clip too short: {n / fps:.2f}s",
                   measurable=False, waveform_quality="not measurable",
                   bpm=None)
        return rec

    try:
        rgb, skin_frac, track_stats = roi_rgb(frames, fps)
    except Exception as exc:
        rec.update(error=f"ROI extraction failed: {type(exc).__name__}: {exc}",
                   measurable=False, waveform_quality="not measurable",
                   bpm=None)
        return rec
    valid = roi_validity(rgb, fps)
    rec["tracker"] = track_stats
    rec["roi"] = [
        {**v, "mean_skin_fraction": round(float(np.nanmean(skin_frac[k])), 4)
         if np.isfinite(skin_frac[k]).any() else None}
        for k, v in enumerate(valid)
    ]
    sigs = chrom_signals(rgb, fps, valid)
    # forehead must be usable, and at least one cheek must be usable
    cheeks = [k for k in (1, 2) if k in sigs]
    if 0 not in sigs or not cheeks:
        rec.update(error="ROI extraction failed: forehead and at least one cheek "
                         "required", measurable=False,
                   waveform_quality="not measurable", bpm=None)
        return rec
    pairs = {}
    for k in cheeks:
        pairs[f"forehead_vs_{ROIS[k]}"] = float(
            np.corrcoef(sigs[0], sigs[k])[0, 1])
    coherence = float(np.mean(list(pairs.values())))
    rec["coherence_detail"] = pairs
    # Pairwise ROI matrix and each ROI's mean correlation with its peers.
    keys = [0] + cheeks
    names = [ROIS[k] for k in keys]
    cm = np.corrcoef([sigs[k] for k in keys])
    rec["coherence_pairs"] = {
        f"{names[i]}_vs_{names[j]}": round(float(cm[i, j]), 4)
        for i in range(len(names)) for j in range(i + 1, len(names))
    }
    rec["coherence_roi"] = {
        names[i]: round(float((cm[i].sum() - 1.0) / (len(names) - 1)), 4)
        for i in range(len(names))
    }
    rec["coherence"] = round(coherence, 4)
    spec = spectrum(sigs, fps)
    rec.update({k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in spec.items()})
    measurable = bool(rec["snr_db"] >= MIN_SNR_DB
                      and rec["coherence"] >= MIN_COHERENCE)
    rec["measurable"] = measurable
    if measurable:
        quality = ("good" if rec["coherence"] >= GOOD_COHERENCE
                   and rec["snr_db"] >= GOOD_SNR_DB else "fair")
        rec["waveform_quality"] = quality
        rec["bpm"] = round(rec["bpm"], 1)  # from spec update above
    else:
        rec["waveform_quality"] = "not measurable"
        rec["bpm"] = None
        reasons = []
        if rec["coherence"] < MIN_COHERENCE:
            reasons.append(f"coherence {rec['coherence']:.3f} < {MIN_COHERENCE}")
        if rec["snr_db"] < MIN_SNR_DB:
            reasons.append(f"SNR {rec['snr_db']:.2f} dB < {MIN_SNR_DB:.1f} dB")
        rec["not_measurable_reason"] = "; ".join(reasons)
    rec["elapsed_sec"] = round(time.time() - t0, 1)
    return rec


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for cid, group, path in CLIPS:
        rec = measure_clip(cid, group, path)
        out.append(rec)
        print(f"{cid:<24} {rec.get('waveform_quality')} "
              f"coh={rec.get('coherence')} snr={rec.get('snr_db')} "
              f"bpm={rec.get('bpm')} err={rec.get('error')} "
              f"({rec.get('elapsed_sec')}s)", flush=True)
        OUT.write_text(json.dumps({
            "method": {
                "band_hz": list(BAND), "rois": list(ROIS),
                "chrom": "3R-2G - (std(3R-2G)/std(1.5R+G-1.5B))*(1.5R+G-1.5B)",
                "coherence": "mean Pearson r of forehead CHROM vs each usable cheek",
                "snr_db": "10*log10(peak-band PSD / rest-of-band PSD); peak band "
                          "= f_peak +/- max(0.10 Hz, 2/T) covering the Hann main lobe",
                "measurable_if": f"coherence >= {MIN_COHERENCE} and SNR >= {MIN_SNR_DB} dB",
                "good_if": f"coherence >= {GOOD_COHERENCE} and SNR >= {GOOD_SNR_DB} dB",
                "min_coverage": MIN_COVERAGE, "max_gap_sec": MAX_GAP_SEC,
                "min_duration_sec": MIN_DURATION_SEC,
            },
            "clips": out,
        }, indent=2) + "\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
