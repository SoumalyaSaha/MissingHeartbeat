"""rPPG extraction: chrominance PPG from portrait videos.

Pipeline per video:
  1. read frames (cv2)
  2. MediaPipe Tasks FaceLandmarker every 3rd frame (VIDEO mode);
     ROIs (forehead, left_cheek, right_cheek) from FaceMesh geometry
  3. mean RGB per ROI over skin pixels (YCrCb skin range); CHROM
     chrominance (de Haan 2013): X = 3R-2G, Y = 1.5R+G-1.5B,
     bandpass 0.7-4 Hz, alpha = std(X)/std(Y), S = X - alpha*Y
  4. split into 128-frame segments; one 128x64 spectral map per segment
  5. waveforms: best segment's three ROI signals; coherence = mean pairwise
     correlation
Cache: cache/ppg/<video_id>.npz with maps (n_segments,1,128,64) float16,
waveforms (3,128) float32, coherence float.
"""

import os

import cv2
import numpy as np

try:
    from . import landmarks
except ImportError:
    import landmarks

SEG = 128
BAND = (0.7, 4.0)
FPS_DEFAULT = 30
ROIS = ["forehead", "left_cheek", "right_cheek"]
N_FREQ = 64


def read_video(path, max_width=640):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = FPS_DEFAULT
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            f = cv2.resize(f, (max_width, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    return frames, float(fps)


def skin_mask(frame):
    """Boolean skin mask from YCrCb ranges."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    return ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127) &
            (y > 40) & (y < 250))


def roi_rgb_means(frame, masks, skin=None):
    """Mean R, G, B over each ROI (restricted to skin pixels).

    Returns dict roi -> np.array([R, G, B]) (0 if empty).
    """
    if skin is None:
        skin = skin_mask(frame)
    b, g, r = frame[:, :, 0].astype(np.float64), \
        frame[:, :, 1].astype(np.float64), frame[:, :, 2].astype(np.float64)
    out = {}
    for roi in ROIS:
        m = masks[roi] & skin if masks[roi] is not None else None
        if m is None or not m.any():
            out[roi] = np.zeros(3, dtype=np.float64)
            continue
        out[roi] = np.array([r[m].mean(), g[m].mean(), b[m].mean()])
    return out


def bandpass(x, fs, lo=BAND[0], hi=BAND[1]):
    """Zero-phase FFT bandpass with mean removal."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    if n == 0:
        return x
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= lo) & (freqs <= hi)
    return np.fft.irfft(X * mask, n=n)


def chrom(rgb):
    """CHROM chrominance signal from an (n, 3) RGB array. Returns n-vector."""
    rgb = np.asarray(rgb, dtype=np.float64)
    R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    X = 3.0 * R - 2.0 * G
    Y = 1.5 * R + G - 1.5 * B
    return X, Y


def pos_signal(rgb, fs):
    """POS (Wang 2017): plane-orthogonal-to-skin projection, bandpassed."""
    rgb = np.asarray(rgb, dtype=np.float64)
    R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    S1 = G - B
    S2 = G + B - 2.0 * R
    s1, s2 = np.std(S1), np.std(S2)
    alpha = (s1 / s2) if s2 > 1e-8 else 0.0
    H = S1 + alpha * S2
    H = bandpass(H, fs)
    s = np.std(H)
    return (H - H.mean()) / s if s > 1e-8 else H


def chrom_signal(rgb, fs):
    """CHROM: bandpass X and Y, combine S = X - alpha*Y, normalize."""
    X, Y = chrom(rgb)
    Xf = bandpass(X, fs)
    Yf = bandpass(Y, fs)
    sx, sy = np.std(Xf), np.std(Yf)
    alpha = (sx / sy) if sy > 1e-8 else 0.0
    S = Xf - alpha * Yf
    s = np.std(S)
    if s > 1e-8:
        S = (S - S.mean()) / s
    return S


def segment_signal(sig, seg=SEG):
    return [sig[i:i + seg] for i in range(0, len(sig), seg)]


def make_map(x, n_freq=N_FREQ, win=32):
    """128x64 spectral map for a 128-sample segment.

    Sliding-window STFT (window=32, hop=1, nfft=127 -> 64 rfft bins),
    magnitude, transposed to (time, freq) and padded to 128 time rows.
    """
    from scipy.signal import stft
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    nfft = 2 * n_freq - 1
    if n < win:
        x = np.pad(x, (0, win - n))
    _, _, Z = stft(x, window="hann", nperseg=win, noverlap=win - 1,
                   nfft=nfft, boundary=None, padded=False)
    M = np.abs(Z[:n_freq]).T  # (n_time, n_freq)
    out = np.zeros((SEG, n_freq), dtype=np.float32)
    m = min(SEG, M.shape[0])
    out[:m] = M[:m]
    if m < SEG and m > 0:
        out[m:] = M[m - 1]
    return out.astype(np.float16)


def _collect_rgb(frames, fps):
    """Mean RGB per ROI per frame -> dict roi -> (n, 3) array."""
    n = len(frames)
    rgb = {roi: np.zeros((n, 3), dtype=np.float64) for roi in ROIS}
    bboxes, pts_list = landmarks.track_faces(frames, fps=fps)
    last_vals = None
    for i, frame in enumerate(frames):
        bbox = bboxes[i] if i < len(bboxes) else None
        pts = pts_list[i] if i < len(pts_list) else None
        h, w = frame.shape[:2]
        masks = None
        if pts is not None:
            masks = landmarks.roi_masks_from_landmarks(pts, w, h)
        elif bbox is not None:
            masks = landmarks.roi_masks(bbox, w, h)
        if masks is None:
            if last_vals is not None:
                for roi in ROIS:
                    rgb[roi][i] = last_vals[roi]
            continue
        vals = roi_rgb_means(frame, masks)
        last_vals = vals
        for roi in ROIS:
            rgb[roi][i] = vals[roi]
    return rgb


def extract_ppg(path, video_id=None, cache_dir=None, force=False):
    """Extract PPG cache for a video.

    Returns dict with 'maps', 'waveforms', 'coherence', 'n_segments'.
    """
    if video_id is None:
        video_id = os.path.splitext(os.path.basename(path))[0]
    cache_path = os.path.join(cache_dir, video_id + ".npz") if cache_dir else None
    if cache_path and not force and os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        return {"maps": d["maps"],
                "waveforms": d["waveforms"],
                "coherence": float(d["coherence"]),
                "n_segments": int(d["maps"].shape[0])}

    frames, fps = read_video(path)
    rgb = _collect_rgb(frames, fps)

    # POS signal per ROI (best coherence separation in the Gate 1 probe)
    sig = {roi: pos_signal(rgb[roi], fps) for roi in ROIS}

    segs = {roi: segment_signal(sig[roi], SEG) for roi in ROIS}
    n_seg = max(len(segs[roi]) for roi in ROIS) if ROIS else 0

    maps = np.zeros((n_seg, 1, SEG, N_FREQ), dtype=np.float16)
    for s in range(n_seg):
        acc = None
        cnt = 0
        for roi in ROIS:
            if s < len(segs[roi]) and len(segs[roi][s]) > 0:
                segx = segs[roi][s]
                if len(segx) < SEG:
                    segx = np.pad(segx, (0, SEG - len(segx)))
                m = make_map(segx)
                acc = m.astype(np.float32) if acc is None else acc + m.astype(np.float32)
                cnt += 1
        if acc is not None and cnt > 0:
            maps[s, 0] = (acc / cnt)[:SEG, :N_FREQ]

    def seg_energy(s):
        e = 0.0
        for roi in ROIS:
            if s < len(segs[roi]) and len(segs[roi][s]) > 0:
                e += float(np.sum(np.abs(segs[roi][s][:SEG]) ** 2))
        return e

    if n_seg == 0:
        waveforms = np.zeros((3, SEG), dtype=np.float32)
        coherence = 0.0
    else:
        best = int(np.argmax([seg_energy(s) for s in range(n_seg)]))
        wf_rows = []
        for roi in ROIS:
            segx = segs[roi][best]
            if len(segx) < SEG:
                segx = np.pad(segx, (0, SEG - len(segx)))
            wf_rows.append(segx[:SEG])
        waveforms = np.stack(wf_rows).astype(np.float32)

        def corr(a, b):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            a = a - a.mean()
            b = b - b.mean()
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na < 1e-8 or nb < 1e-8:
                return 0.0
            return float(np.dot(a, b) / (na * nb))

        coh = [corr(waveforms[0], waveforms[1]),
               corr(waveforms[0], waveforms[2]),
               corr(waveforms[1], waveforms[2])]
        coherence = float(np.mean(coh))

    result = {"maps": maps, "waveforms": waveforms,
              "coherence": coherence, "n_segments": n_seg}
    if cache_path:
        np.savez(cache_path, maps=maps, waveforms=waveforms,
                 coherence=np.float64(coherence))
    return result
