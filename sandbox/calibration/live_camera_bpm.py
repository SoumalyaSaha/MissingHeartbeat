"""Live-camera BPM measurement from raw webcam frames (no recording/encoding).

Captures a fixed 20 s window of raw webcam frames into memory, then reuses the
pre-declared pulse measurement from pulse.py: MediaPipe face tracking,
forehead + left/right cheek skin-masked RGB, 0.7-3.5 Hz CHROM, coherence
>= 0.30 and pulse-band SNR >= 0 dB.  BPM is printed only when the gate passes;
otherwise it prints "not measurable".  Nothing is written to disk, no video
or image frames are encoded, and the rPPG CNN is not used.

Run from the repository root with the pinned venv:
    D:/venv_calibration/Scripts/python.exe sandbox/calibration/live_camera_bpm.py
Optional camera index (default 0):
    D:/venv_calibration/Scripts/python.exe sandbox/calibration/live_camera_bpm.py --camera 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sandbox" / "calibration"))
sys.path.insert(0, str(ROOT))

import pulse  # noqa: E402

CAPTURE_SEC = 20.0
PREVIEW_SEC = 10.0
MAX_WIDTH = 640.0  # same 640-wide cap as pulse.py


def scale_frame(frame):
    scale = min(1.0, MAX_WIDTH / frame.shape[1])
    if scale < 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    return frame


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    return cap


def preview_window(cap, seconds=PREVIEW_SEC):
    """Warm up the camera and give the owner a live framing countdown.

    Only guides capture setup; frames shown here are discarded and do not
    enter the fixed 20 s measurement window. Nothing is written to disk.
    """
    if seconds <= 0:
        return
    from ppg import landmarks
    win = "Live camera BPM check"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    tracker = landmarks.make_landmarker()
    start = time.perf_counter()
    last_ts = 0
    try:
        while True:
            now = time.perf_counter()
            remain = seconds - (now - start)
            if remain <= 0:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame = scale_frame(frame)
            disp = frame.copy()
            ts = max(last_ts + 1, int((now - start) * 1000))
            last_ts = ts
            # Keep MediaPipe timestamps moving on the preview frames.
            detected = None
            if tracker is not None:
                try:
                    pts, bbox = landmarks._mp_detect(tracker, frame, ts)
                    detected = bbox if pts is not None else None
                except (RuntimeError, ValueError):
                    detected = None
            if detected is not None:
                x1, y1, x2, y2 = (int(v) for v in detected)
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 220, 0), 2)
                status = "FACE DETECTED - hold still"
                color = (0, 200, 0)
            else:
                status = "NO FACE - center your face, face a light"
                color = (0, 0, 255)
            cv2.putText(disp, f"Capture starts in {remain:0.0f}s", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                        cv2.LINE_AA)
            cv2.putText(disp, status, (12, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                        cv2.LINE_AA)
            cv2.putText(disp, "Sit still in front of the camera; 20 s capture",
                        (12, disp.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.imshow(win, disp)
            cv2.waitKey(1)
        cv2.waitKey(1)
    finally:
        if tracker is not None:
            tracker.close()
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass
        cv2.waitKey(1)


def capture_frames(cap, seconds=CAPTURE_SEC):
    """Hold raw frames in memory for the capture window; write nothing."""
    frames, stamps = [], []
    src_w = src_h = None
    first_ts = None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        now = time.perf_counter()
        if first_ts is None:
            first_ts = now
            src_h, src_w = frame.shape[:2]
        if frames and now - first_ts > seconds:
            break
        frames.append(scale_frame(frame))
        stamps.append(now)
        if now - first_ts >= seconds:
            break
    return frames, stamps, src_w, src_h


def measure_rgb(rgb, fps, skin_frac=None, tracker=None):
    """Apply the exact pulse.py CHROM/coherence/SNR gate to in-memory RGB."""
    valid = pulse.roi_validity(rgb, fps)
    rec = {
        "tracker": tracker or {},
        "roi": [
            {**v, "mean_skin_fraction": (
                round(float(np.nanmean(skin_frac[k])), 4)
                if skin_frac is not None and np.isfinite(skin_frac[k]).any()
                else None)}
            for k, v in enumerate(valid)
        ],
        "coherence": None,
        "coherence_pairs": {},
        "snr_db": None,
        "bpm": None,
        "measurable": False,
        "waveform_quality": "not measurable",
        "not_measurable_reason": "ROI extraction failed",
    }
    sigs = pulse.chrom_signals(rgb, fps, valid)
    cheeks = [k for k in (1, 2) if k in sigs]
    if 0 not in sigs or not cheeks:
        rec["not_measurable_reason"] = (
            "forehead and at least one cheek ROI must pass the validity gate")
        return rec

    pairs = {}
    for k in cheeks:
        pairs[f"forehead_vs_{pulse.ROIS[k]}"] = float(
            np.corrcoef(sigs[0], sigs[k])[0, 1])
    coherence = float(np.mean(list(pairs.values())))
    if not np.isfinite(coherence):
        rec["not_measurable_reason"] = "non-finite coherence"
        return rec
    rec["coherence_detail"] = pairs
    rec["coherence"] = round(coherence, 4)
    keys = [0] + cheeks
    names = [pulse.ROIS[k] for k in keys]
    cm = np.corrcoef([sigs[k] for k in keys])
    rec["coherence_pairs"] = {
        f"{names[i]}_vs_{names[j]}": round(float(cm[i, j]), 4)
        for i in range(len(names)) for j in range(i + 1, len(names))
    }
    spec = pulse.spectrum(sigs, fps)
    rec.update({k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in spec.items()})
    measurable = bool(rec["snr_db"] >= pulse.MIN_SNR_DB
                      and rec["coherence"] >= pulse.MIN_COHERENCE)
    rec["measurable"] = measurable
    if measurable:
        rec["waveform_quality"] = (
            "good" if rec["coherence"] >= pulse.GOOD_COHERENCE
            and rec["snr_db"] >= pulse.GOOD_SNR_DB else "fair")
        rec["bpm"] = round(rec["bpm"], 1)
        rec["not_measurable_reason"] = None
    else:
        reasons = []
        if rec["coherence"] < pulse.MIN_COHERENCE:
            reasons.append(
                f"coherence {rec['coherence']:.3f} < {pulse.MIN_COHERENCE}")
        if rec["snr_db"] < pulse.MIN_SNR_DB:
            reasons.append(
                f"SNR {rec['snr_db']:.2f} dB < {pulse.MIN_SNR_DB:.1f} dB")
        rec["not_measurable_reason"] = "; ".join(reasons)
    return rec


def print_failure(reason):
    print("coherence: not measurable")
    print("snr_db: not measurable")
    print("bpm: not measurable")
    print("waveform_quality: not measurable")
    print(f"result: not measurable ({reason})", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="20 s live webcam CHROM BPM check (no recording)")
    parser.add_argument("--camera", type=int, default=0,
                        help="OpenCV webcam index (default 0)")
    parser.add_argument("--preview", type=float, default=PREVIEW_SEC,
                        help="Live framing countdown before the 20 s capture "
                             "(default 10 s; frames discarded)")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    cap = open_camera(args.camera)
    if not cap.isOpened():
        cap.release()
        print(f"error: could not open camera index {args.camera}")
        print_failure("camera open failed")
        return 2
    try:
        if args.preview > 0:
            print(f"preview: get ready in front of the camera; capture starts "
                  f"in {args.preview:.0f} s...", flush=True)
            preview_window(cap, args.preview)
        print(f"capturing {CAPTURE_SEC:.0f} s of raw webcam frames in memory "
              "(no recording/encoding)...", flush=True)
        frames, stamps, src_w, src_h = capture_frames(cap)
    finally:
        cap.release()

    if len(frames) < 2 or stamps[-1] <= stamps[0]:
        print("error: camera returned too few frames")
        print_failure("insufficient frames")
        return 2
    span = stamps[-1] - stamps[0]
    fps = (len(frames) - 1) / span
    print(f"captured: {len(frames)} frames over {span:.2f} s "
          f"({fps:.2f} effective fps)")
    print(f"source_resolution: {src_w}x{src_h}")
    print(f"analysis_resolution: {frames[0].shape[1]}x{frames[0].shape[0]}")
    if span < CAPTURE_SEC - 1.0:
        print(f"error: capture ended after {span:.2f} s, expected "
              f"{CAPTURE_SEC:.0f} s")
        print_failure("capture shorter than 20 s")
        return 2
    if fps <= 6 or len(frames) / fps < pulse.MIN_DURATION_SEC:
        print("error: frame rate/duration below measurement minimum")
        print_failure("frame rate/duration below minimum")
        return 2

    try:
        rgb, skin_frac, track_stats = pulse.roi_rgb(frames, fps)
        rec = measure_rgb(rgb, fps, skin_frac, track_stats)
    except Exception as exc:  # keep the printed result explicit
        print(f"error: analysis failed: {type(exc).__name__}: {exc}")
        print_failure("analysis failed")
        return 2

    expected = (len(frames) + 1) // 2
    tracked = sum(v for k, v in track_stats.items() if k != "missing")
    stats_txt = ", ".join(f"{k} {v}" for k, v in track_stats.items()) or "none"
    print(f"tracking: {tracked}/{expected} samples ({stats_txt})")
    cov = []
    for x in rec["roi"]:
        mark = "" if x["ok"] else "*"
        cov.append(f"{x['roi']} {100 * x['coverage']:.1f}%{mark}")
    print("roi_coverage: " + "; ".join(cov)
          + " (* = below the 85% / 0.4 s gate)")
    if rec["coherence"] is not None:
        print(f"coherence: {rec['coherence']:.4f} "
              f"(gate >= {pulse.MIN_COHERENCE:.2f})")
        pairs = rec.get("coherence_pairs") or {}
        if pairs:
            print("coherence_pairs: " + ", ".join(
                f"{k}={v:.4f}" for k, v in pairs.items()))
    else:
        print("coherence: not measurable")
    if rec["snr_db"] is not None:
        print(f"snr_db: {rec['snr_db']:.2f} "
              f"(gate >= {pulse.MIN_SNR_DB:.1f} dB)")
    else:
        print("snr_db: not measurable")
    if rec["measurable"]:
        print(f"bpm: {rec['bpm']:.1f}")
        print(f"waveform_quality: {rec['waveform_quality']}")
        print(f"result: measurable (coherence {rec['coherence']:.4f}, "
              f"SNR {rec['snr_db']:.2f} dB)")
    else:
        print("bpm: not measurable")
        print("waveform_quality: not measurable")
        print(f"result: not measurable "
              f"({rec['not_measurable_reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
