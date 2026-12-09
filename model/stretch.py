"""Time and pitch stretches for evaluate.py's claim 2b, applied to stored inputs (audio is not kept).

Inputs are the background-subtracted values before standardisation: a spectrogram is
F x T dB (frequency bins x frames), an envelope input is 4 x 10,000 dB traces.

time(x, f): f times faster. The time axis is resampled to round(T / f) samples with one
band-limited kernel (Kaiser-windowed sinc, cut-off CUTOFF cycles per input sample, reflect
padding); the other axis is untouched, so no frequency bin moves. f = 1.1 gives a shorter
input (T / 1.1 frames) whose pulses come 1.1 times as often per frame. Every factor, f = 1.0
included, goes through the same low-pass, so the processed f = 1.0 input differs from the
others only by the rate change (a resize that lines up with the input frames would smooth
less; a check on 2 Dec measured that). CUTOFF = 0.4 sits below every output Nyquist
for 0.8 <= f <= 1.25, so nothing aliases.

freq(x, f): the pitch check. The frequency axis is resampled the same way to round(F f),
then cut or filled back to F bins; vacated bins are 0 dB (the background level).

crop(x, n): centre crop of the time axis, for the fixed-length duration check.

Known limit: stretching stored frames also stretches the 5.8 ms STFT blur by f.
"""
import functools

import numpy as np
import torch

FRAME_HZ = 44_100 / 64          # spectrogram frames per second (H = 64)
GATE = (0.9, 0.95, 1.05, 1.1)
EXTRA = (0.8, 1.2)
CROP_TO = 1.2                   # fixed-length variant: round(T / 1.2) frames
HALF = 64                       # kernel half-width, input samples
CUTOFF = 0.4                    # cycles per input sample (Nyquist / 1.25)
BETA = 8.6                      # Kaiser window shape


@functools.lru_cache(maxsize=64)
def _plan(n, size):
    """Input indices (into the reflect-padded axis) and weights for each output sample.
    Output sample k sits at input position (k + 0.5) n / size - 0.5 (pixel centres)."""
    pos = (np.arange(size) + 0.5) * n / size - 0.5
    j = np.floor(pos).astype(np.int64)[:, None] + np.arange(-HALF + 1, HALF + 1)[None, :]
    tau = pos[:, None] - j
    win = np.i0(BETA * np.sqrt(np.clip(1 - (tau / HALF) ** 2, 0, None))) / np.i0(BETA)
    w = 2 * CUTOFF * np.sinc(2 * CUTOFF * tau) * win
    w /= w.sum(axis=1, keepdims=True)                       # unit DC gain: levels are kept
    return torch.from_numpy(j + HALF + 1), torch.from_numpy(w.astype(np.float32))


def _resample(x, size):
    """Band-limited resampling of the last axis of a 2-D array to `size` samples."""
    x = np.asarray(x, np.float32)
    idx, w = _plan(x.shape[1], size)
    xp = torch.from_numpy(np.pad(x, ((0, 0), (HALF + 1, HALF + 1)), mode="reflect"))
    return (xp[:, idx] * w).sum(dim=2).numpy()


def time(x, f):
    return _resample(x, round(x.shape[1] / f))


def freq(x, f):
    n = x.shape[0]
    y = _resample(np.asarray(x).T, round(n * f)).T
    if y.shape[0] >= n:
        return np.ascontiguousarray(y[:n])
    return np.concatenate([y, np.zeros((n - y.shape[0], y.shape[1]), np.float32)])


def crop(x, n):
    a = (x.shape[1] - n) // 2
    return x[:, a:a + n]


def band_rate(x_db, lo_hz, hi_hz, frame_hz=FRAME_HZ, pad=16):
    """Pulse rate of a spectrogram: the peak of the zero-padded (x pad) spectrum of the
    band-summed power trace, searched in [lo_hz, hi_hz]. Peak-location granularity is
    frame_hz / (pad T), about 0.0125 Hz for a 5 s window; true resolution stays 1 / duration."""
    trace = (10.0 ** (np.asarray(x_db, np.float64) / 10)).sum(axis=0)
    trace = trace - trace.mean()
    n = len(trace) * pad
    spec = np.abs(np.fft.rfft(trace, n))
    hz = np.fft.rfftfreq(n, 1 / frame_hz)
    m = (hz >= lo_hz) & (hz <= hi_hz)
    return float(hz[m][np.argmax(spec[m])])
