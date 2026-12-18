"""Model: small CNN on PPG spectral maps + coherence baseline.

CNN variants:
  cpu: input 128x64x1 -> conv 16 -> conv 32 -> conv 64
  gpu: input 128x64x1 -> conv 32 -> conv 64 -> conv 128
Each conv is followed by BatchNorm, ReLU and a 2x2 maxpool.
After the conv stack, adaptive average pooling to 1x1, a dense layer to
128, dropout and a sigmoid output (fake probability).

Coherence baseline: correlation features (forehead/left, forehead/right,
left/right, coherence) + logistic regression / SVM.
"""

import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


class PPGCNN(nn.Module):
    def __init__(self, mode="cpu", dropout=0.5, sigmoid=True):
        super().__init__()
        self.mode = mode
        self.sigmoid = sigmoid
        if mode == "cpu":
            c1, c2, c3 = 16, 32, 64
        else:
            c1, c2, c3 = 32, 64, 128
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(2)
        self.adaptive = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c3, 128)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(128, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.adaptive(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.out(x)
        if self.sigmoid:
            x = torch.sigmoid(x)
        return x.squeeze(1)


def load_cache(path):
    """Load a ppg cache npz -> dict with maps, waveforms, coherence (+ extras)."""
    d = np.load(path, allow_pickle=True)
    out = {
        "maps": d["maps"],
        "waveforms": d["waveforms"],
        "coherence": float(d["coherence"]),
    }
    for k in ("raw_std", "raw_range", "raw_pulse_power", "roi_coherence",
              "right_cheek_coherence", "valid_frames", "fps", "method"):
        if k in d.files:
            v = d[k]
            out[k] = v.item() if v.ndim == 0 else v
    return out


def normalize_map(x):
    """Per-map standardization to zero mean / unit std."""
    x = np.asarray(x, dtype=np.float32)
    m = float(x.mean())
    s = float(x.std())
    if s > 1e-6:
        return (x - m) / s
    return x - m


def waveform_correlations(wf):
    """Pairwise correlations of the three waveforms (0,1),(0,2),(1,2)."""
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
    return [corr(wf[0], wf[1]), corr(wf[0], wf[2]), corr(wf[1], wf[2])]


def baseline_features(cache):
    """Feature vector from a cache: waveform correlations + coherence."""
    wf = cache["waveforms"]
    coh = cache["coherence"]
    c = waveform_correlations(wf)
    feats = list(c) + [coh]
    return np.asarray(feats, dtype=np.float64)


class CoherenceBaseline:
    """Logistic regression / SVM on correlation features."""

    def __init__(self, kind="logreg", C=1.0):
        self.kind = kind
        self.C = C
        self.model = None

    def fit(self, X, y):
        if self.kind == "logreg":
            self.model = LogisticRegression(C=self.C, max_iter=2000)
        else:
            self.model = SVC(kernel="rbf", C=self.C, probability=True)
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))
