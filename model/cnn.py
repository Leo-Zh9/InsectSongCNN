"""First- and second-round networks: ChirpCNN (models A, B), EnvCNN (C) and the CNN v2 rhythm models.

ChirpCNN (models A and B): 4 blocks of [conv 3x3, batch norm, ReLU, max pool 2x2] with
16, 32, 64 and 128 channels, then global average pooling and one linear output.
Input is one window, 1 x F x T (background subtracted, standardised per bin).

RhythmCNN (CNN v2): ChirpCNN's listener with RhythmHead, which reads repeats up to 2.5 s apart.
SpeciesRhythmCNN (species-aware CNN v2): the same listener; names the species, takes K rhythm readings and
reads them with species-specific slopes that lean on the family's.

EnvCNN (model C, envelope input): the same shape in 1D, 4 blocks of [conv k=9, batch norm,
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


def rhythm_autocorr(h, lags):
    """Normalised autocorrelation of each channel of h (B x C x T) at lags 1..lags, zero padded."""
    h = h - h.mean(dim=2, keepdim=True)
    n = 2 * max(h.shape[2], lags + 1)
    ac = torch.fft.irfft(torch.fft.rfft(h, n=n).abs() ** 2, n=n)[..., :lags + 1]
    return ac[..., 1:] / (ac[..., :1] + 1e-6)


class SpeciesRhythmHead(nn.Module):
    """Species-aware CNN v2 decider. From the listener's per-step features f (B x 128 x T):
    - clf: names the species from the time-averaged features (trained with a second, species loss);
    - r: K rhythm readings from the rhythm autocorrelation (16 learned channels, 23 ms to 2.5 s) and the
      time-averaged features;
    - temperature = sum over species of p(species) x [A(species) + sum_k slope(species, k) x r_k], where
      slope = the family's slope + a small, penalised species adjustment, so rare species lean on their family.
    Parameter names match the frozen-feature probe, so a probe-trained head loads directly."""
    LAGS = 107

    def __init__(self, fam_of_species, base, K=4, c_in=CHANNELS[-1], channels=16):
        super().__init__()
        S, F = len(fam_of_species), int(max(fam_of_species)) + 1
        self.register_buffer("fam", torch.as_tensor(fam_of_species, dtype=torch.long))
        self.register_buffer("A0", torch.as_tensor(base, dtype=torch.float32))
        self.proj = nn.Conv1d(c_in, channels, 1)
        self.r = nn.Linear(channels * self.LAGS + c_in, K)
        self.clf = nn.Linear(c_in, S)
        self.A = nn.Parameter(self.A0.clone())
        self.Bfam = nn.Parameter(torch.ones(F, K))
        self.Boff = nn.Parameter(torch.zeros(S, K))

    def forward(self, f, p=None, r=None):
        """Returns (temperature, species logits, rhythm readings). p or r, if given, replace the species mix
        or the readings (recording-level species pooling; the rhythm-off check)."""
        m = f.mean(dim=2)
        logits = self.clf(m)
        if r is None:
            r = self.r(torch.cat([rhythm_autocorr(self.proj(f), self.LAGS).flatten(1), m], dim=1))
        if p is None:
            p = logits.softmax(1)
        slope = self.Bfam[self.fam] + self.Boff
        return p @ self.A + ((p @ slope) * r).sum(1), logits, r

    def penalty(self):
        """Pulls species adjustments to zero and baselines to their shrunk train means."""
        return (self.Boff ** 2).sum() + ((self.A - self.A0) ** 2).sum()


class SpeciesRhythmCNN(nn.Module):
    """Species-aware CNN v2: ChirpCNN's listener (its weights load by name) with SpeciesRhythmHead."""

    def __init__(self, fam_of_species, base, K=4):
        super().__init__()
        self.features = ChirpCNN().features
        self.head = SpeciesRhythmHead(fam_of_species, base, K)

    def forward(self, x, parts=False):
        out = self.head(self.features(x).mean(dim=2))
        return out if parts else out[0]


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
