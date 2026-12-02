"""Step 10 stretches for claim 2b, applied to stored inputs (audio is not kept).

Inputs are the background-subtracted values before standardisation: a spectrogram is
F x T dB (frequency bins x frames), an envelope input is 4 x 10,000 dB traces.

time(x, f): f times faster. The time axis is resized to round(1.5 T) and then to
round(T / f), both bilinear with antialiasing; the other axis is untouched, so no frequency
bin moves. f = 1.1 gives a shorter input (T / 1.1 frames) whose pulses come 1.1 times as
often per frame. Every factor, f = 1.0 included, goes through the same two resizes, so the
processed f = 1.0 input is the reference that carries the same interpolation.

freq(x, f): the pitch check. The frequency axis is resized the same way to round(F f), then
cut or filled back to F bins; vacated bins are 0 dB (the background level).

crop(x, n): centre crop of the time axis, for the fixed-length duration check.

Known limit: stretching stored frames also stretches the 5.8 ms STFT blur by f.
"""
import numpy as np
import torch
import torch.nn.functional as F

FRAME_HZ = 44_100 / 64          # spectrogram frames per second (H = 64)
GATE = (0.9, 0.95, 1.05, 1.1)
EXTRA = (0.8, 1.2)
CROP_TO = 1.2                   # fixed-length variant: round(T / 1.2) frames


def _resize(x, size):
    """Resize the last axis of a 2-D array to `size`; rows are untouched."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]
    y = F.interpolate(t, size=(x.shape[0], size), mode="bilinear", antialias=True, align_corners=False)
    return y[0, 0].numpy()


def time(x, f):
    T = x.shape[1]
    return _resize(_resize(x, round(1.5 * T)), round(T / f))


def freq(x, f):
    n = x.shape[0]
    y = _resize(_resize(x.T, round(1.5 * n)), round(n * f)).T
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
