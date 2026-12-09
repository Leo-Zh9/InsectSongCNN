"""Turn every eligible recording into spectrogram shards on disk.

For each recording: stream the first 60 s from its URL, decode it once into mono at
44.1 kHz and mono at its native rate, cut 5 s windows, and store per window a dB
spectrogram, loudness statistics, a pulse envelope and eight octave-band power traces,
plus a background spectrum and a 1 kHz band profile per recording. Audio is never
written to disk. Ten recordings make one shard:

    spec_NNNNN.npy  float16, windows x F x T        dB spectrograms (44.1 kHz)
    env_NNNNN.npy   float16, windows x 10000        envelope above 2 kHz at 2 kHz
    oenv_NNNNN.npy  float16, windows x 8 x 10000    octave-band power (dB) at 2 kHz, native
                                                    rate; NaN where the band is missing
    bg_NNNNN.npy    float16, recordings x F         per-recording background (dB)
    nb_NNNNN.npy    float32, recordings x 3 x 191   1 kHz bands: centre Hz, mean dB,
                                                    modulation score; NaN past Nyquist

data/clips.csv indexes every window; data/decoded.csv has one row per recording with
its sample counts and the SHA-256 of both decoded signals (the first 60 s as decoded,
not the source file); data/prepare_failures.csv lists recordings that could not be
read. MP3s are skipped. A rerun resumes where the last one stopped, and only with the
same code and settings. The settings must match config.json. Run from the repo root:

    uv run python data/prepare_data.py --w 256 --h 64
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt, stft

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.csv"
CONFIG = HERE.parent / "config.json"
SCHEMA = 3

SR = 44_100
WINDOW_S = 5
WINDOW = SR * WINDOW_S
MAX_S = 60
FLOOR_DB = -100.0
BAND_HZ = 2_000          # loudness statistics and the envelope use only sound above this
ENV_SR = 2_000
ENV_UP, ENV_DOWN = 40, 882   # 44,100 x 40 / 882 = 2,000
ENV_LEN = ENV_SR * WINDOW_S
BATCH = 10
WORKERS = 4
NET_TIMEOUT_S = 60       # ffmpeg gives up if the server sends nothing for this long
RECORDING_TIMEOUT_S = 600  # hard limit on one whole download and decode
LENGTH_TOLERANCE_S = 1.0
DUAL_TOLERANCE_S = 0.01  # the two decoder outputs must cover the same time
SKIP_FORMATS = ("audio/mpeg",)   # MP3 cuts the top band by encoder, a recorder cue (P1)
BG = "median"
CLIP_LEVEL = 0.999       # a native sample at or above this magnitude counts as clipped
GB_MARGIN = 2.0          # stop this far before --max-gb, not after passing it

# Octave bands from native-rate audio (chosen by the checks in data/pilot_repr.py, C1 and C4).
OCT_BANDS = [(1000 * 2 ** k, 2000 * 2 ** k) for k in range(7)] + [(128_000, 192_000)]
OCT_FLOOR_DB = -100.0
OCT_EPS = 1e-20          # resampling can ring below zero; clamp before the log
NB_MAX_HZ = 192_000
NB_BINS = 191            # 1 kHz bins from 1 kHz to below 192 kHz
NB_LAG_S = (0.002, 0.5)

# A decode error was a network failure in 8 of 8 pilot cases, so it gets one retry.
PERMANENT = {"http_404", "too_short"}
TRANSIENT = {"timeout", "connection_reset", "length_mismatch", "http_error", "decode_error",
             "rate_limited", "server_busy"}

# Being a fair guest on xeno-canto's server (its terms discourage heavy automated use).
USER_AGENT = "chirp-thermometer/1.0 (research download; https://github.com/Leo-Zh9/chirp-thermometer)"
STOP_REASONS = {"access_denied"}            # HTTP 401 or 403: stop the whole run at once
BRAKE_REASONS = {"rate_limited", "server_busy"}   # HTTP 429 or 5xx: every worker waits
BRAKE_FIRST_S, BRAKE_MAX_S = 3600, 4 * 3600  # 1 h, doubling up to 4 h
STREAK_LIMIT = 10                           # this many failures in a row pauses the run
STREAK_PAUSE_S = 1800
STREAK_PAUSES_MAX = 3                       # the third such pause stops the run
NOT_RUN = "not_attempted"                   # a worker skipped its download because of a stop

CLIP_COLUMNS = ["clip_id", "recording_id", "shard", "index", "start_s", "bg_index",
                "native_sr", "native_channels", "p5_db", "med_db", "p95_db",
                "digital_silence_frac", "excess_p99_db", "clip_frac"]
DECODED_COLUMNS = ["recording_id", "shard", "bg_index", "native_sr", "native_channels",
                   "n_samples_native", "n_samples_44k", "decoded_s",
                   "sha256_native", "sha256_44k", "retrieved_utc", "audio_url", "input_kbps"]
FAIL_COLUMNS = ["recording_id", "reason", "attempts", "detail"]
FAIL_LOG_COLUMNS = ["time_utc", "recording_id", "reason", "detail"]
BITRATE = re.compile(r"Duration: [^\n]*?bitrate: (\d+) kb/s")
STREAM_INFO = re.compile(r"Stream #0:\d+.*?: Audio: [^,]+, (\d+) Hz, ([^,\n]+)")
CHANNEL_NAMES = {"mono": 1, "stereo": 2}


class Failure(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = " ".join(str(detail).split())[-200:]


# ---------- audio ----------

def ffmpeg_failure(err):
    """Name an ffmpeg failure from its stderr."""
    if "404" in err:
        return Failure("http_404")
    if re.search(r"Server returned (401|403)", err):
        return Failure("access_denied", err[-200:])
    if re.search(r"Server returned 429", err):
        return Failure("rate_limited", err[-200:])
    if re.search(r"Server returned (5\d\d|5XX)", err):
        return Failure("server_busy", err[-200:])
    if re.search(r"Server returned [45]\d\d", err):
        return Failure("http_error", err[-200:])
    if re.search(r"timed out|Operation timed out", err, re.IGNORECASE):
        return Failure("timeout", err[-200:])
    if re.search(r"Connection reset|reset by peer|End of file|I/O error|resolve|"
                 r"Network is unreachable|Connection refused", err, re.IGNORECASE):
        return Failure("connection_reset", err[-200:])
    return Failure("decode_error", err[-200:])


def stream_info(err):
    m = STREAM_INFO.search(err)
    if not m:
        raise Failure("decode_error", "no audio stream")
    layout = m.group(2).strip()
    channels = CHANNEL_NAMES.get(layout)
    if channels is None:
        n = re.match(r"(\d+) channels", layout)
        channels = int(n.group(1)) if n else 0
    return int(m.group(1)), channels


def ua_args(url):
    """ffmpeg's -user_agent is an HTTP option; local files take none."""
    return ["-user_agent", USER_AGENT] if re.match(r"https?://", str(url)) else []


def decode(url):
    """Stream up to MAX_S of a recording as mono float32 at SR. Returns (audio, native_sr, channels)."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-rw_timeout", str(NET_TIMEOUT_S * 1_000_000),
           *ua_args(url), "-t", str(MAX_S), "-i", url, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=RECORDING_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise Failure("timeout", f"over {RECORDING_TIMEOUT_S} s")
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode != 0:
        raise ffmpeg_failure(err)
    native_sr, channels = stream_info(err)
    return np.frombuffer(p.stdout, dtype="<f4"), native_sr, channels


def decode_dual(url):
    """One ffmpeg per URL with two outputs: mono at SR (exactly as decode) and mono at the
    native rate. All three pipes are drained in threads so neither output can block the
    other. Returns (audio_44k, audio_native, native_sr, channels, input_kbps); input_kbps
    is ffmpeg's reading of the source bitrate, so bytes fetched are about kbps x seconds / 8."""
    r3, w3 = os.pipe()     # the child sees this pipe under the same fd number
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-rw_timeout", str(NET_TIMEOUT_S * 1_000_000),
           *ua_args(url), "-t", str(MAX_S), "-i", url,
           "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
           "-map", "0:a:0", "-ac", "1", "-f", "f32le", f"pipe:{w3}"]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=(w3,))
    except BaseException:
        os.close(r3)
        raise
    finally:
        os.close(w3)
    bufs = {}

    def drain(name, f):
        bufs[name] = f.read()

    with os.fdopen(r3, "rb") as f3:
        threads = [threading.Thread(target=drain, args=("a", p.stdout), daemon=True),
                   threading.Thread(target=drain, args=("n", f3), daemon=True),
                   threading.Thread(target=drain, args=("e", p.stderr), daemon=True)]
        for t in threads:
            t.start()
        try:
            p.wait(timeout=RECORDING_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise Failure("timeout", f"over {RECORDING_TIMEOUT_S} s")
        finally:
            for t in threads:
                t.join(timeout=30)
    if any(t.is_alive() for t in threads):
        raise Failure("decode_error", "an output pipe did not close")
    err = bufs["e"].decode("utf-8", "replace")
    if p.returncode != 0:
        raise ffmpeg_failure(err)
    native_sr, channels = stream_info(err)
    a = np.frombuffer(bufs["a"], dtype="<f4")
    n = np.frombuffer(bufs["n"], dtype="<f4")
    if abs(len(a) / SR - len(n) / native_sr) > DUAL_TOLERANCE_S:
        raise Failure("length_mismatch", f"44.1 kHz output {len(a) / SR:.3f} s, "
                      f"native output {len(n) / native_sr:.3f} s")
    kb = BITRATE.search(err)
    return a, n, native_sr, channels, int(kb.group(1)) if kb else 0


def sha256(audio):
    return hashlib.sha256(np.ascontiguousarray(audio, dtype="<f4").tobytes()).hexdigest()


def check_length(audio, duration_s):
    expected = min(float(duration_s), MAX_S)
    got = len(audio) / SR
    if abs(got - expected) > LENGTH_TOLERANCE_S:
        raise Failure("length_mismatch", f"decoded {got:.2f} s, expected {expected:.2f} s")
    if len(audio) < WINDOW:
        raise Failure("too_short", f"{got:.2f} s")


# ---------- features ----------

class Spec:
    """Fixed STFT settings: Hann window of w samples, hop h, no centring or padding."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.f = w // 2 + 1
        self.t = 1 + (WINDOW - w) // h
        self.window = get_window("hann", w).astype(np.float64)
        # A full-scale sine has peak |X| = sum(window) / 2, so it reads 0 dB.
        self.ref_power = (self.window.sum() / 2) ** 2
        # Summed over bins, that sine's power is larger by the window's noise
        # bandwidth (1.5 bins for Hann), so band levels use their own reference.
        self.band_ref = self.ref_power * w * (self.window ** 2).sum() / self.window.sum() ** 2
        self.band = np.fft.rfftfreq(w, 1 / SR) >= BAND_HZ

    def power(self, x):
        """Power spectrogram of one window, shape F x T."""
        frames = np.lib.stride_tricks.sliding_window_view(x, self.w)[::self.h]
        assert frames.shape == (self.t, self.w), frames.shape
        return (np.abs(np.fft.rfft(frames * self.window, axis=1)) ** 2).T

    def db(self, p):
        return np.maximum(10 * np.log10(np.maximum(p / self.ref_power, 1e-30)), FLOOR_DB)


HIGHPASS = butter(4, BAND_HZ, btype="highpass", fs=SR, output="sos")


def envelope(audio):
    """Rectified high-passed audio, low-passed and resampled to ENV_SR."""
    rect = np.abs(sosfiltfilt(HIGHPASS, audio.astype(np.float64)))
    return resample_poly(rect, ENV_UP, ENV_DOWN)


def features(audio, spec):
    """Return (spec_db, env, bg, stats) for one decoded recording."""
    n = len(audio) // WINDOW
    env = envelope(audio)
    specs, envs, stats = [], [], []
    for i in range(n):
        x = audio[i * WINDOW:(i + 1) * WINDOW].astype(np.float64)
        p = spec.power(x)
        specs.append(spec.db(p))
        band_db = 10 * np.log10(np.maximum(p[spec.band].sum(axis=0) / spec.band_ref, 1e-30))
        band_db = np.maximum(band_db, FLOOR_DB)
        stats.append({
            "p5_db": float(np.percentile(band_db, 5)),
            "med_db": float(np.median(band_db)),
            "p95_db": float(np.percentile(band_db, 95)),
            "digital_silence_frac": float(np.mean(band_db <= FLOOR_DB)),
        })
        envs.append(env[i * ENV_LEN:(i + 1) * ENV_LEN])
    specs = np.stack(specs)
    # Background: each bin's median over the recording's frames that are not
    # silent at the floor in every bin.
    frames = np.concatenate(list(specs), axis=1)
    live = frames.max(axis=0) > FLOOR_DB
    bg = np.median(frames[:, live], axis=1) if live.any() else np.full(spec.f, FLOOR_DB)
    return specs, np.stack(envs), bg, stats


def octave_missing(native_sr):
    """Which of the 8 octave bands a recording at this native rate cannot have."""
    return np.array([band_top(lo, hi, native_sr) is None for lo, hi in OCT_BANDS])


def band_top(lo, hi, sr):
    """The band's filter rate and top edge, or None when the band is missing: it starts at
    or above Nyquist, or Nyquist leaves too little of it for a band-pass."""
    if lo >= sr / 2:
        return None
    d = max(1, int(sr // (4 * hi)))
    rate = Fraction(sr, d)
    top = min(hi, 0.98 * float(rate) / 2)
    return None if top <= 1.05 * lo else (d, rate, top)


def octave_envelopes(x, sr, n_win):
    """n_win x 8 x ENV_LEN float16 dB. Each band is band-passed (4th-order Butterworth,
    forward and back), squared, and resampled to ENV_SR by resample_poly. Power is
    relative to full scale, clamped at OCT_EPS before the log (resampling can ring
    negative) and floored at OCT_FLOOR_DB. Missing bands are NaN; a band cut by Nyquist
    keeps what exists below 0.98 x Nyquist. Low bands are filtered after decimating by
    sr // (4 x band top), so a 1-2 kHz band at 384 kHz costs no more than at 8 kHz."""
    n_out = n_win * ENV_LEN
    out = np.full((len(OCT_BANDS), n_out), np.nan, dtype=np.float32)
    x = np.asarray(x, dtype=np.float64)
    dec = {}
    for b, (lo, hi) in enumerate(OCT_BANDS):
        t = band_top(lo, hi, sr)
        if t is None:
            continue
        d, rate, top = t
        if d not in dec:
            dec[d] = x if d == 1 else resample_poly(x, 1, d)
        sos = butter(4, [lo, top], btype="bandpass", fs=float(rate), output="sos")
        y = sosfiltfilt(sos, dec[d])
        ratio = Fraction(ENV_SR) / rate
        pw = resample_poly(y * y, ratio.numerator, ratio.denominator)[:n_out]
        pw = np.pad(pw, (0, n_out - len(pw)))
        out[b] = np.maximum(10 * np.log10(np.maximum(pw, OCT_EPS)), OCT_FLOOR_DB)
    return out.reshape(len(OCT_BANDS), n_win, ENV_LEN).transpose(1, 0, 2).astype(np.float16)


def autocorr(e):
    e = e - e.mean()
    n = len(e)
    spec = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    return ac / ac[0] if ac[0] > 0 else np.zeros(n)


def local_peaks(ac, lo, hi):
    k = np.arange(max(lo, 1), min(hi, len(ac) - 1))
    return k[(ac[k] > ac[k - 1]) & (ac[k] >= ac[k + 1])]


def band_profile(x, sr):
    """NB_BINS x 3 float32 per recording: for each ~1 kHz band from 1 kHz up to Nyquist (at
    most NB_MAX_HZ), its centre Hz, mean power (dB) and modulation score (the largest
    autocorrelation peak of the band's power at 2-500 ms lags), from ~1 ms STFT frames over
    the whole decoded audio. Rows past the recording's Nyquist are NaN."""
    n = int(sr // 1000)
    hop = max(1, int(round(sr / 1000)))
    f, _, Z = stft(np.asarray(x, dtype=np.float64), fs=sr, nperseg=n, noverlap=n - hop,
                   boundary=None, padded=False)
    P = np.abs(Z) ** 2
    fr = sr / hop
    keep = (f >= 1000) & (f < min(sr / 2, NB_MAX_HZ))
    f, P = f[keep], P[keep]
    lo, hi = int(NB_LAG_S[0] * fr), int(NB_LAG_S[1] * fr)
    score = np.zeros(len(f))
    for i in range(len(f)):
        ac = autocorr(P[i])
        pk = local_peaks(ac, lo, hi + 1)
        score[i] = float(ac[pk].max()) if len(pk) else 0.0
    mean_db = 10 * np.log10(np.maximum(P.mean(axis=1), 1e-30))
    out = np.full((3, NB_BINS), np.nan, dtype=np.float32)
    out[:, :len(f)] = np.stack([f, mean_db, score])
    return out


def excess_p99(spec_db, bg_db, band):
    """The song rule's statistic, R3: per frame, the loudest bin above BAND_HZ minus the
    recording's background, smoothed over 3 frames; then the 99th percentile over the
    window. Computed from the float16 values as stored, so it can be recomputed exactly
    from disk, and as the pilot fitted theta on."""
    ex = (spec_db.astype(np.float64) - bg_db.astype(np.float64)[:, None])[band].max(axis=0)
    return float(np.percentile(np.convolve(ex, np.ones(3) / 3, "same"), 99))


def clip_fracs(native, sr, n_win):
    """Per window, the share of native-rate samples at full scale."""
    per = WINDOW_S * sr
    return [float(np.mean(np.abs(native[i * per:(i + 1) * per]) >= CLIP_LEVEL))
            if len(native[i * per:(i + 1) * per]) else 0.0 for i in range(n_win)]


def featurise(row, audio, native, native_sr, channels, spec):
    """Everything stored for one decoded recording."""
    specs, envs, bg, stats = features(audio, spec)
    specs, bg = specs.astype(np.float16), bg.astype(np.float16)
    n_win = len(specs)
    clips = clip_fracs(native, native_sr, n_win)
    for i, st in enumerate(stats):
        st["excess_p99_db"] = excess_p99(specs[i], bg, spec.band)
        st["clip_frac"] = clips[i]
    return {"row": row, "native_sr": native_sr, "channels": channels,
            "spec": specs, "env": envs.astype(np.float16), "bg": bg,
            "oenv": octave_envelopes(native, native_sr, n_win),
            "nb": band_profile(native, native_sr), "stats": stats,
            "decoded": {"n_samples_native": len(native), "n_samples_44k": len(audio),
                        "decoded_s": f"{len(audio) / SR:.4f}",
                        "sha256_native": sha256(native), "sha256_44k": sha256(audio)}}


class Brake:
    """Shared by all workers. An access denial stops every worker before its next download;
    a rate limit or server error makes every worker wait, 1 h doubling to 4 h; a streak of
    failures pauses the run, and too many such pauses stop it."""

    def __init__(self, sleep=time.sleep, now=time.time):
        self.lock = threading.Lock()
        self.sleep, self.now = sleep, now
        self.pause_until = 0.0
        self.stop_reason = None
        self.brakes = 0          # rate-limit pauses since the last success
        self.streak = 0          # failures in a row
        self.streak_pauses = 0

    def wait(self):
        """Called before each download. False means do not download."""
        while True:
            with self.lock:
                if self.stop_reason:
                    return False
                left = self.pause_until - self.now()
            if left <= 0:
                return True
            self.sleep(min(left, 30))

    def record(self, result):
        with self.lock:
            if not isinstance(result, Failure):
                self.streak, self.brakes = 0, 0
                return
            if result.reason == NOT_RUN:
                return
            if result.reason in STOP_REASONS:
                self.stop_reason = f"{result.reason}: {result.detail}"
                return
            if result.reason in BRAKE_REASONS:
                wait = min(BRAKE_FIRST_S * 2 ** self.brakes, BRAKE_MAX_S)
                self.brakes += 1
                self.pause_until = max(self.pause_until, self.now() + wait)
                print(f"  server says {result.reason}; every worker waits {wait // 60:.0f} min",
                      flush=True)
            self.streak += 1
            if self.streak >= STREAK_LIMIT:
                self.streak = 0
                self.streak_pauses += 1
                if self.streak_pauses >= STREAK_PAUSES_MAX:
                    self.stop_reason = f"{STREAK_LIMIT} failures in a row, {STREAK_PAUSES_MAX} times"
                else:
                    self.pause_until = max(self.pause_until, self.now() + STREAK_PAUSE_S)
                    print(f"  {STREAK_LIMIT} failures in a row; pausing {STREAK_PAUSE_S // 60} min",
                          flush=True)


def process(row, spec, brake=None):
    """Download and featurise one recording. Returns a result dict or a Failure."""
    if brake is not None and not brake.wait():
        return Failure(NOT_RUN, "run stopping")
    try:
        retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        audio, native, native_sr, channels, kbps = decode_dual(row["audio_url"])
        check_length(audio, row["duration_s"])
        r = featurise(row, audio, native, native_sr, channels, spec)
        r["decoded"].update(retrieved_utc=retrieved, audio_url=row["audio_url"], input_kbps=kbps)
        result = r
    except Failure as f:
        result = f
    except Exception as e:   # a bad file must not stop the run at the same place every rerun
        result = Failure("decode_error", repr(e)[:200])
    if brake is not None:
        brake.record(result)
    return result


# ---------- files ----------

def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_atomic(path, arr):
    tmp = path.with_name(path.name[:-len(".npy")] + ".tmp.npy")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


KINDS = ("spec", "env", "oenv", "bg", "nb")   # per window: spec, env, oenv; per recording: bg, nb
SHARD_FILE = re.compile(r"(spec|env|oenv|bg|nb)_(\d+)\.npy")


def shard_paths(out, k):
    return [out / f"{kind}_{k:05d}.npy" for kind in KINDS]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv_atomic(path, columns, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_appended(path):
    """Rows of an append-only CSV, dropping a half-written last line."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        text = f.read()
    if text and not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    return list(csv.DictReader(text.splitlines()))


def recover(out, clips_path, decoded_path):
    """Bring the shard folder, clips.csv and decoded.csv back to a consistent state after
    a crash.

    A shard is written in this order: its five arrays, then its decoded.csv rows, then its
    clips.csv rows. clips.csv is the source of truth: a shard exists only if clips.csv lists
    all of its windows and decoded.csv lists all of its recordings. Anything else is
    removed and the shard is redone. Returns (clips rows, decoded rows) that survive."""
    for p in out.glob("*.tmp.npy"):
        p.unlink()
    for path in (clips_path, decoded_path):
        if path.with_suffix(".tmp").exists():
            path.with_suffix(".tmp").unlink()
    rows = read_appended(clips_path)
    decoded = read_appended(decoded_path)
    # A crash during the clips append can leave only part of the last shard listed.
    if rows:
        last = max(int(r["shard"]) for r in rows)
        listed = sum(int(r["shard"]) == last for r in rows)
        paths = dict(zip(KINDS, shard_paths(out, last)))
        n = {kind: np.load(paths[kind], mmap_mode="r").shape[0] if paths[kind].exists() else -1
             for kind in KINDS}
        n_rec = len({r["recording_id"] for r in rows if int(r["shard"]) == last})
        if not (n["spec"] == n["env"] == n["oenv"] == listed and n["bg"] == n["nb"] == n_rec):
            print(f"recover: shard {last} arrays {n} do not match clips.csv "
                  f"({listed} windows, {n_rec} recordings); removing it")
            rows = [r for r in rows if int(r["shard"]) != last]
    # Every listed recording needs its decoded row (written before its clips rows).
    have = {(d["recording_id"], d["shard"]) for d in decoded}
    bad = {r["shard"] for r in rows if (r["recording_id"], r["shard"]) not in have}
    if bad:
        print(f"recover: shards {sorted(bad, key=int)} have no decoded.csv rows; removing them")
        rows = [r for r in rows if r["shard"] not in bad]
    listed = {int(r["shard"]) for r in rows}
    kept_ids = {(r["recording_id"], r["shard"]) for r in rows}
    n_dec = len(decoded)
    decoded = [d for d in decoded if (d["recording_id"], d["shard"]) in kept_ids]
    if len(decoded) != n_dec:
        print(f"recover: dropping {n_dec - len(decoded)} decoded.csv rows of unlisted shards")
    if clips_path.exists():
        write_csv_atomic(clips_path, CLIP_COLUMNS, rows)
    if decoded_path.exists():
        write_csv_atomic(decoded_path, DECODED_COLUMNS, decoded)
    for p in out.glob("*_*.npy"):
        m = SHARD_FILE.fullmatch(p.name)
        if m and int(m.group(2)) not in listed:
            print(f"recover: removing unlisted {p.name}")
            p.unlink()
    return rows, decoded


def verify_shard(out, k, spec, rows, n_rec):
    """Re-read a shard just written and check shapes, ranges and where NaN may appear."""
    s, e, o, b, nb = (np.load(p, mmap_mode="r") for p in shard_paths(out, k))
    n = len(rows)
    assert s.shape == (n, spec.f, spec.t), s.shape
    assert e.shape == (n, ENV_LEN), e.shape
    assert o.shape == (n, len(OCT_BANDS), ENV_LEN) and o.dtype == np.float16, o.shape
    assert b.shape == (n_rec, spec.f), b.shape
    assert nb.shape == (n_rec, 3, NB_BINS), nb.shape
    for a in (s, e, b):
        assert np.isfinite(a).all(), "NaN or Inf in shard"
    assert s.min() >= FLOOR_DB and s.max() <= 40, (float(s.min()), float(s.max()))
    assert b.min() >= FLOOR_DB and b.max() <= 40
    assert np.abs(e).max() <= 10
    assert all(0 <= int(r["bg_index"]) < n_rec for r in rows)
    o = np.asarray(o)
    for i, r in enumerate(rows):
        missing = octave_missing(int(r["native_sr"]))
        nan = np.isnan(o[i])
        assert (nan.all(axis=1) == missing).all() and not nan[~missing].any(), \
            f"{r['clip_id']}: NaN outside the missing bands"
        live = o[i][~missing].astype(np.float32)
        assert live.min() >= OCT_FLOOR_DB and live.max() <= 40, (float(live.min()), float(live.max()))
    assert np.isfinite(np.asarray(nb)[:, :, 0]).any(axis=1).all(), "a recording with no nb band"


def fmt(key, v):
    return f"{v:.4f}" if key in ("digital_silence_frac", "excess_p99_db") else \
        f"{v:.6f}" if key == "clip_frac" else f"{v:.2f}"


def append_rows(path, columns, rows):
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=columns)
        if new_file:
            w.writeheader()
        w.writerows(rows)
        f.write(buf.getvalue())   # one write, so a crash leaves at most one partial line
        f.flush()
        os.fsync(f.fileno())


def write_shard(out, clips_path, decoded_path, k, results, spec):
    arrays = {"spec": np.concatenate([r["spec"] for r in results]),
              "env": np.concatenate([r["env"] for r in results]),
              "oenv": np.concatenate([r["oenv"] for r in results]),
              "bg": np.stack([r["bg"] for r in results]),
              "nb": np.stack([r["nb"] for r in results])}
    rows, decoded = [], []
    for bg_i, r in enumerate(results):
        rid = r["row"]["recording_id"]
        decoded.append({"recording_id": rid, "shard": k, "bg_index": bg_i,
                        "native_sr": r["native_sr"], "native_channels": r["channels"],
                        **r["decoded"]})
        for w, st in enumerate(r["stats"]):
            rows.append({"clip_id": f"{rid}_{w:02d}", "recording_id": rid, "shard": k,
                         "index": len(rows), "start_s": w * WINDOW_S, "bg_index": bg_i,
                         "native_sr": r["native_sr"], "native_channels": r["channels"],
                         **{key: fmt(key, v) for key, v in st.items()}})
    for path, kind in zip(shard_paths(out, k), KINDS):
        save_atomic(path, arrays[kind])
    fsync_dir(out)
    verify_shard(out, k, spec, rows, len(results))
    append_rows(decoded_path, DECODED_COLUMNS, decoded)
    append_rows(clips_path, CLIP_COLUMNS, rows)
    return len(rows)


def take_lock(out):
    """One run per output folder: a second process exits instead of writing alongside."""
    f = open(out / ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another prepare_data.py is already writing to {out}")
    return f


def folder_gb(out):
    return sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1e9


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "data/prepare_data.py"],
                               cwd=HERE.parent, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def ffmpeg_version():
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    except OSError:
        return "missing"


def settings(spec):
    """Everything that decides what lands on disk. A folder resumes only if all of it,
    including this file's own hash, is unchanged."""
    return {"schema": SCHEMA, "SR": SR, "W": spec.w, "H": spec.h, "F": spec.f, "T": spec.t,
            "window_s": WINDOW_S, "max_s": MAX_S, "floor_db": FLOOR_DB, "band_hz": BAND_HZ,
            "env_sr": ENV_SR, "batch_size": BATCH, "spec_dtype": "float16",
            "skip_formats": list(SKIP_FORMATS), "bg": BG,
            "octave": {"bands_hz": [list(b) for b in OCT_BANDS], "sr": ENV_SR,
                       "floor_db": OCT_FLOOR_DB, "eps": OCT_EPS},
            "nb": {"max_hz": NB_MAX_HZ, "bins": NB_BINS, "lag_s": list(NB_LAG_S)},
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "ffmpeg": ffmpeg_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def config_mismatch(cfg, config_path=CONFIG):
    """Keys where this code disagrees with config.json (the committed spec)."""
    want = json.loads(Path(config_path).read_text())
    keys = ["SR", "W", "H", "F", "T", "window_s", "max_s", "floor_db", "band_hz", "env_sr",
            "batch_size", "spec_dtype", "skip_formats", "bg"]
    bad = [k for k in keys if want.get(k) != cfg[k]]
    for k in ("bands_hz", "sr", "floor_db", "eps"):
        if want["octave"].get(k) != cfg["octave"][k]:
            bad.append(f"octave.{k}")
    if want["nb"].get("max_hz") != NB_MAX_HZ or want["nb"].get("lag_s") != list(NB_LAG_S):
        bad.append("nb")
    return bad


def check_config(out, spec, config_path=CONFIG):
    cfg = settings(spec)
    bad = config_mismatch(cfg, config_path)
    if bad:
        sys.exit(f"settings differ from {config_path.name} on {bad}")
    path = out / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        old_cmp = {k: v for k, v in old.items() if k != "commit"}
        if old_cmp != cfg:
            diff = sorted(k for k in set(old_cmp) | set(cfg) if old_cmp.get(k) != cfg.get(k))
            sys.exit(f"{out} was made with different code or settings ({diff}); use another --out")
    else:
        path.write_text(json.dumps({**cfg, "commit": git_commit()}, indent=2) + "\n")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w", type=int, required=True, help="STFT window length in samples")
    ap.add_argument("--h", type=int, required=True, help="STFT hop in samples")
    ap.add_argument("--out", type=Path, default=HERE / "spectrograms")
    ap.add_argument("--clips", type=Path, default=HERE / "clips.csv")
    ap.add_argument("--decoded", type=Path, default=HERE / "decoded.csv")
    ap.add_argument("--failures", type=Path, default=HERE / "prepare_failures.csv")
    ap.add_argument("--failure-log", type=Path, default=HERE / "prepare_failures_log.csv",
                    help="append-only history of every failed attempt")
    ap.add_argument("--workers", type=int, default=WORKERS, help="downloads at a time")
    ap.add_argument("--records", type=Path, default=RECORDS, help=argparse.SUPPRESS)  # tests
    ap.add_argument("--ids", type=Path, help="file with one recording_id per line (default: all eligible)")
    ap.add_argument("--max-gb", type=float, default=150.0, help="stop before the output folder passes this")
    ap.add_argument("--min-free-gb", type=float, default=20.0, help="stop if the disk has less free space")
    args = ap.parse_args()

    spec = Spec(args.w, args.h)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = take_lock(args.out)   # noqa: F841  (held until the process exits)
    check_config(args.out, spec)

    with open(args.records, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["eligible"] == "True"]
    n_skip = sum(r["audio_format"] in SKIP_FORMATS for r in rows)
    rows = [r for r in rows if r["audio_format"] not in SKIP_FORMATS]
    print(f"skipping {n_skip} eligible recordings in {', '.join(SKIP_FORMATS)}")
    if args.ids:
        wanted = [l.strip() for l in args.ids.read_text().splitlines() if l.strip()]
        by_id = {r["recording_id"]: r for r in rows}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            sys.exit(f"--ids lists {len(missing)} recordings that are not eligible or are skipped formats, e.g. {missing[:3]}")
        rows = [by_id[i] for i in wanted]

    clips, _ = recover(args.out, args.clips, args.decoded)
    done = {r["recording_id"] for r in clips}
    failures = {r["recording_id"]: r for r in read_csv(args.failures)}
    wanted_ids = {r["recording_id"] for r in rows}
    skip = {i for i, r in failures.items() if i in wanted_ids
            and (r["reason"] in PERMANENT or int(r["attempts"]) >= 2)}
    todo = [r for r in rows if r["recording_id"] not in done and r["recording_id"] not in skip]
    next_shard = max((int(r["shard"]) for r in clips), default=-1) + 1
    print(f"{len(rows)} recordings: {len(done & wanted_ids)} done, "
          f"{len(skip)} skipped as failed, {len(todo)} to do; F={spec.f} T={spec.t}; "
          f"next shard {next_shard}", flush=True)

    n_done = n_windows = 0
    brake = Brake()
    queue = iter(todo)
    inflight = {}            # future -> row; kept at 2 x workers so no worker ever waits
    ready = []               # finished recordings not yet written; a shard takes the first BATCH
    with ThreadPoolExecutor(args.workers) as ex:
        def top_up():
            while len(inflight) < 2 * args.workers and not brake.stop_reason:
                row = next(queue, None)
                if row is None:
                    return
                inflight[ex.submit(process, row, spec, brake)] = row

        top_up()
        while inflight or ready:
            if inflight:
                finished, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            else:
                finished = []
            log = []
            for f in finished:
                row, r = inflight.pop(f), f.result()
                rid = row["recording_id"]
                if isinstance(r, Failure):
                    if r.reason == NOT_RUN:
                        continue
                    prev = int(failures.get(rid, {}).get("attempts", 0))
                    # A busy server is not the file's fault, so it uses up no attempt.
                    failures[rid] = {"recording_id": rid, "reason": r.reason,
                                     "attempts": prev + (r.reason not in BRAKE_REASONS),
                                     "detail": r.detail}
                    log.append({"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "recording_id": rid, "reason": r.reason, "detail": r.detail})
                else:
                    failures.pop(rid, None)
                    ready.append(r)
            if log:
                append_rows(args.failure_log, FAIL_LOG_COLUMNS, log)
            top_up()
            # Write a shard of BATCH recordings in the order they finished; at the end (or on
            # a stop) write whatever is left.
            last = not inflight
            while len(ready) >= BATCH or (last and ready):
                good, ready = ready[:BATCH], ready[BATCH:]
                if folder_gb(args.out) + GB_MARGIN > args.max_gb:
                    sys.exit(f"stopped: {args.out} is within {GB_MARGIN} GB of {args.max_gb} GB")
                if shutil.disk_usage(args.out).free / 1e9 < args.min_free_gb:
                    sys.exit(f"stopped: less than {args.min_free_gb} GB free on disk")
                n_windows += write_shard(args.out, args.clips, args.decoded, next_shard, good, spec)
                next_shard += 1
                n_done += len(good)
                write_csv_atomic(args.failures, FAIL_COLUMNS,
                                 sorted(failures.values(), key=lambda r: r["recording_id"]))
                print(f"  {n_done} recordings, {n_windows} windows, "
                      f"{len(failures)} failures listed, {folder_gb(args.out):.2f} GB", flush=True)
            if log:
                write_csv_atomic(args.failures, FAIL_COLUMNS,
                                 sorted(failures.values(), key=lambda r: r["recording_id"]))
    if brake.stop_reason:
        sys.exit(f"stopped to protect the server: {brake.stop_reason}. Nothing is lost; "
                 f"rerun the same command to resume once it is safe.")
    print("done")


if __name__ == "__main__":
    main()
