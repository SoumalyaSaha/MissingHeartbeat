"""CAN-style model (raw + difference frames, attention), our own PyTorch
implementation. Idea from "Lips Don't Lie: A Generalisable and Robust
Approach to Face Forgery Detection" (Haliassos et al.) and DeepFakesON-Phys.
No code or weights copied.

Input: a clip tensor [B, T, 3, H, W] (T frames, RGB, H=W=64).
The model builds a raw branch and a temporal-difference branch, fuses them,
applies channel+spatial attention and classifies REAL/FAKE.
"""

import torch
import torch.nn as nn


class ChannelSpatialAttention(nn.Module):
    """CBAM-style attention: channel (avg+max pool) then spatial."""

    def __init__(self, ch, reduction=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(ch, max(ch // reduction, 4)),
            nn.ReLU(),
            nn.Linear(max(ch // reduction, 4), ch),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)
        x = x * w
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)],
                      dim=1)
        return x * torch.sigmoid(self.spatial(s))


class CANBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU()
        self.att = ChannelSpatialAttention(cout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(self.att(self.act(self.bn(self.conv(x)))))
        return x


class CAN(nn.Module):
    """Raw + difference frame attention network."""

    def __init__(self, dropout=0.5):
        super().__init__()
        # raw branch takes the middle frame stacked with the temporal mean
        self.raw = nn.Sequential(
            CANBlock(3, 32), CANBlock(32, 64), CANBlock(64, 128),
        )
        # difference branch takes |frame_t - frame_{t-1}| mean over time
        self.diff = nn.Sequential(
            CANBlock(3, 32), CANBlock(32, 64), CANBlock(64, 128),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.att = ChannelSpatialAttention(128)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(128, 1)

    def forward(self, clip):
        # clip: [B, T, 3, H, W]
        b, t, c, h, w = clip.shape
        raw = clip.mean(dim=1)                       # [B,3,H,W]
        if t > 1:
            diffs = (clip[:, 1:] - clip[:, :-1]).abs().mean(dim=1)
        else:
            diffs = torch.zeros_like(raw)
        fr = self.raw(raw)
        fd = self.diff(diffs)
        x = self.fuse(torch.cat([fr, fd], dim=1))
        x = self.att(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x).squeeze(1)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))
