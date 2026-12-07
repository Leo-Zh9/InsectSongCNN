"""Step 9 networks.

ChirpCNN (models A and B): 4 blocks of [conv 3x3, batch norm, ReLU, max pool 2x2] with
16, 32, 64 and 128 channels, then global average pooling and one linear output.
Input is one window, 1 x F x T (background subtracted, standardised per bin).

RhythmCNN (CNN v2): ChirpCNN's listener with RhythmHead, which reads repeats up to 2.5 s apart.

EnvCNN (model C, "V1 additions"): the same shape in 1D, 4 blocks of [conv k=9, batch norm,
ReLU, max pool 4], global average pooling, one linear output. Input is 4 x 10,000: the
envelope and the 2-4, 4-8 and 8-16 kHz octave traces at 2 kHz, in dB, standardised.
"""
import resource

import torch
from torch import nn

CHANNELS = (16, 32, 64, 128)
OPEN_FILES = 10_240


class ChirpCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 1
        for c in CHANNELS:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        return self.head(x.mean(dim=(2, 3))).squeeze(1)


class RhythmHead(nn.Module):
    """CNN v2 decider. Input: the listener's per-step features averaged over frequency, B x 128 x T
    (steps of 23 ms). Per learned channel (1x1 conv to 16), the normalised autocorrelation at lags
    1..107 steps (23 ms to 2.5 s), plus the time-averaged 128 features, into one linear output."""
    LAGS = 107

    def __init__(self, c_in=CHANNELS[-1], channels=16):
        super().__init__()
        self.proj = nn.Conv1d(c_in, channels, 1)
        self.out = nn.Linear(channels * self.LAGS + c_in, 1)

    def forward(self, f):
        h = self.proj(f)
        h = h - h.mean(dim=2, keepdim=True)
        n = 2 * max(h.shape[2], self.LAGS + 1)          # zero padding: no wrap-around, short inputs work
        ac = torch.fft.irfft(torch.fft.rfft(h, n=n).abs() ** 2, n=n)[..., :self.LAGS + 1]
        ac = ac[..., 1:] / (ac[..., :1] + 1e-6)
        return self.out(torch.cat([ac.flatten(1), f.mean(dim=2)], dim=1)).squeeze(1)


class RhythmCNN(nn.Module):
    """CNN v2: ChirpCNN's listener (same layers, so its weights load by name) with RhythmHead in
    place of the plain average, so it can read how regularly the song repeats, not only how much
    of it there is."""

    def __init__(self):
        super().__init__()
        self.features = ChirpCNN().features
        self.head = RhythmHead()

    def forward(self, x):
        return self.head(self.features(x).mean(dim=2))


class EnvCNN(nn.Module):
    def __init__(self, c_in=4):
        super().__init__()
        layers = []
        for c in CHANNELS:
            layers += [nn.Conv1d(c_in, c, 9, padding=4), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(4)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=2)).squeeze(1)


def raise_open_files():
    """Each shard is a memory-mapped file; macOS allows 256 open files by default."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = OPEN_FILES if hard == resource.RLIM_INFINITY else min(OPEN_FILES, hard)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]
