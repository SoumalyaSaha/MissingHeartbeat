"""Hand-crafted rPPG features + a small linear head.

Features per video (from a PPG cache):
  - coherence, the three per-ROI coherences, right-cheek coherence
  - per ROI waveform: pulse-band SNR, spectral peak frequency, peak
    sharpness (peak / band power), spectral entropy
  - spectral-map statistics: mean, std, max, entropy
  - valid-frame ratio

The head is a class-weighted logistic regression (or SVM) trained on the
train split only.
"""

import numpy as np

BAND = (0.7, 4.0)


def _band_spectrum(wave, fps=30.0):
    w = np.asarray(wave, dtype=np.float64)
    w = w - w.mean()
    if len(w) < 8:
        return None, None
    P = np.abs(np.fft.rfft(w)) ** 2
    f = np.fft.rfftfreq(len(w), 1.0 / fps)
    band = (f >= BAND[0]) & (f <= BAND[1])
    return f[band], P[band]


def waveform_features(wave, fps=30.0):
    f, P = _band_spectrum(wave, fps)
    if f is None or len(f) == 0 or P.sum() <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    peak = float(P.max())
    med = float(np.median(P)) + 1e-12
    snr = peak / med
    peak_hz = float(f[int(np.argmax(P))])
    sharp = float(peak / (P.sum() + 1e-12))
    q = P / (P.sum() + 1e-12)
    ent = float(-(q * np.log(q + 1e-12)).sum())
    return [snr, peak_hz, sharp, ent]


def _xcorr(a, b):
    """Best lag (samples) and normalized peak cross-correlation of a vs b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    c = np.correlate(a, b, mode="full") / max(1, len(a))
    lag = int(np.argmax(c)) - (len(b) - 1)
    return lag, float(c.max())


def _hrv(wave, fps=30.0):
    """Peak-frequency variability over quarter windows."""
    w = np.asarray(wave, dtype=np.float64)
    n = len(w)
    peaks = []
    win = max(32, n // 4)
    for s in range(0, n - win + 1, win):
        f, P = _band_spectrum(w[s:s + win], fps)
        if f is None or len(f) == 0 or P.sum() <= 0:
            continue
        peaks.append(float(f[int(np.argmax(P))]))
    if len(peaks) < 2:
        return [0.0, 0.0]
    return [float(np.std(peaks)), float(np.mean(peaks))]


def map_features(maps):
    m = np.asarray(maps, dtype=np.float32).reshape(-1, 128, 64).mean(0)
    q = np.abs(m).ravel()
    q = q / (q.sum() + 1e-12)
    ent = float(-(q * np.log(q + 1e-12)).sum())
    # average over time -> frequency profile
    prof = np.abs(m).mean(0)
    prof = prof / (prof.sum() + 1e-12)
    peak_ratio = float(prof.max())
    centroid = float((prof * np.arange(len(prof))).sum() / (prof.sum() + 1e-12))
    top5 = float(np.sort(prof)[-5:].sum())
    # ridge stability: argmax frequency per time row
    ridges = np.abs(m).argmax(1).astype(np.float64)
    ridge_std = float(ridges.std())
    flux = float(np.abs(np.diff(np.abs(m), axis=0)).mean())
    return [float(m.mean()), float(m.std()), float(m.max()), ent,
            peak_ratio, centroid, top5, ridge_std, flux]


def video_features(cache, fps=None, use_raw=True):
    """Feature vector for one loaded cache dict."""
    wf = np.asarray(cache["waveforms"], dtype=np.float64)
    fps = float(fps or cache.get("fps", 30.0) or 30.0)
    feats = [float(cache["coherence"])]
    rc = cache.get("roi_coherence")
    if rc is not None:
        rc = np.ravel(rc)[:3]
        feats.extend([float(x) for x in rc])
        feats.extend([float(rc.min()), float(rc.std())] if len(rc) else [0.0, 0.0])
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    feats.append(float(cache.get("right_cheek_coherence", 0.0) or 0.0))
    peak_hz = []
    for i in range(min(3, wf.shape[0])):
        wf_feats = waveform_features(wf[i], fps)
        peak_hz.append(wf_feats[1])
        feats.extend(wf_feats)
    if len(peak_hz) == 3:
        feats.extend([float(np.std(peak_hz)), float(max(peak_hz) - min(peak_hz))])
    else:
        feats.extend([0.0, 0.0])
    # inter-ROI lag and peak correlation (real pulse arrives together)
    if wf.shape[0] >= 3:
        for a, b in ((0, 1), (0, 2), (1, 2)):
            lag, peak = _xcorr(wf[a], wf[b])
            feats.extend([float(lag), peak])
        feats.append(float(np.std([_xcorr(wf[0], wf[1])[0],
                                    _xcorr(wf[0], wf[2])[0],
                                    _xcorr(wf[1], wf[2])[0]])))
    else:
        feats.extend([0.0] * 7)
    hrv = _hrv(wf[0], fps) if wf.shape[0] else [0.0, 0.0]
    feats.extend(hrv)
    feats.extend(map_features(cache["maps"]))
    # raw amplitude features (present with cache version chrom256-v2+)
    for key in ("raw_std", "raw_range", "raw_pulse_power"):
        v = cache.get(key) if use_raw else None
        if v is None:
            feats.extend([0.0, 0.0, 0.0])
        else:
            v = np.ravel(v)[:3]
            v = np.pad(v, (0, 3 - len(v)))
            feats.extend([float(x) for x in v])
    vf = float(cache.get("valid_frames", 0) or 0)
    feats.append(vf / max(1.0, fps * 10.0))
    return np.asarray(feats, dtype=np.float64)


def feature_names():
    names = ["coherence", "roi_coh_fh", "roi_coh_lc", "roi_coh_rc",
             "roi_coh_min", "roi_coh_std", "right_cheek_coh"]
    for roi in ("forehead", "left", "right"):
        names += [roi + "_snr", roi + "_peak_hz", roi + "_sharp", roi + "_ent"]
    names += ["peak_hz_std", "peak_hz_range"]
    names += ["lag_fh_lc", "xcorr_fh_lc", "lag_fh_rc", "xcorr_fh_rc",
              "lag_lc_rc", "xcorr_lc_rc", "lag_std"]
    names += ["hrv_std", "hrv_mean"]
    names += ["map_mean", "map_std", "map_max", "map_ent", "map_peak_ratio",
              "map_centroid", "map_top5", "map_ridge_std", "map_flux"]
    names += ["raw_std_fh", "raw_std_lc", "raw_std_rc",
              "raw_range_fh", "raw_range_lc", "raw_range_rc",
              "raw_power_fh", "raw_power_lc", "raw_power_rc"]
    names += ["valid_ratio"]
    return names


class FeatureHead:
    """Standardize + logistic regression (class weighted)."""

    def __init__(self, C=1.0):
        self.C = C
        self.mu = None
        self.sd = None
        self.model = None

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        X = np.asarray(X, dtype=np.float64)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        self.model = LogisticRegression(C=self.C, max_iter=3000,
                                         class_weight="balanced")
        self.model.fit(Z, y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        Z = (X - self.mu) / self.sd
        return self.model.predict_proba(Z)[:, 1]
