"""From an audio file to groups of song windows, as the released networks trained on them.

Each step repeats the file sources.json names beside it, with the same arithmetic in the same order:
- decode (data/prepare_data.py): one ffmpeg call reads the first 60 s into mono at 44.1 kHz and mono at the native
  rate. Only an existing local file reaches ffmpeg, under the file protocol alone, so no address fetches anything.
  A header-only call comes first: it names the codec, the declared rate and the duration, and a declared rate above
  RATE_CAP_HZ stops before any audio decodes.
- windows (data/prepare_data.py): non-overlapping 5 s windows; per window a dB spectrogram (Hann 256, hop 64,
  129 x 3442, floor -100), the envelope above 2 kHz at 2 kHz and eight octave-band power traces from the native
  rate (NaN for a band the rate lacks); per recording a median background. Rounded to float16, as the shards.
- song rule (data/song_rule.py, config.json): a window is song when excess_p99_db, written to 4 decimals as the
  clip table writes it, reaches 13 dB and under half of its frames sit at the digital floor.
- backgrounds and pooling (model/cache_v3.py): over every window of the recording a 10th-percentile background
  per bin and per envelope channel; each song window minus it, time pooled 8x to 430 frames; two spectrogram
  channels and eight envelope channels (a missing or dead band is 0). Rounded to float16, as the caches.
- groups (model/flagship.py): the song windows in consecutive groups of 4, the last one padded and masked; octave
  bands the native rate does not hold whole are 0; cont marks a window that follows the previous one in time.
network.standardise takes the crop and the standardisation from there.

No speech check runs here: one training cache (the BioAcoustica rows) leaves out song windows a speech scan
flags, and that scan is no part of this folder.
"""
import functools
import os
import re
import subprocess
import threading
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt

SR = 44_100
WINDOW_S = 5
WINDOW = SR * WINDOW_S
MAX_S = 60
FLOOR_DB = -100.0
BAND_HZ = 2_000          # the song rule and the envelope use only sound above this
ENV_SR = 2_000
ENV_UP, ENV_DOWN = 40, 882   # 44,100 x 40 / 882 = 2,000
ENV_LEN = ENV_SR * WINDOW_S
NFFT, HOP = 256, 64
DECODE_TIMEOUT_S = 120   # 60 s of a local file decodes in about a second
PROBE_TIMEOUT_S = 30
RATE_CAP_HZ = 500_000    # the highest native rate any training cache holds
DUAL_TOLERANCE_S = 0.01  # the two decoder outputs must cover the same time
OCT_BANDS = [(1000 * 2 ** k, 2000 * 2 ** k) for k in range(7)] + [(128_000, 192_000)]
OCT_FLOOR_DB = -100.0
OCT_EPS = 1e-20          # resampling can ring below zero; clamp before the log
SONG_STAT, THETA_DB, SILENCE_MAX = "excess_p99_db", 13.0, 0.5
POOL = 8
N_ENV = 8                # broadband + octave bands 1-2 ... 64-128 kHz
GROUP = 4
STREAM_INFO = re.compile(r"Stream #0:\d+.*?: Audio: ([^\s,]+)[^,]*, (\d+) Hz, ([^,\n]+)")
DURATION = re.compile(r"Duration: (\d+):(\d\d):(\d\d(?:\.\d+)?)")
CHANNEL_NAMES = {"mono": 1, "stereo": 2}
FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-protocol_whitelist", "file"]
LOSSLESS = ("flac", "alac", "wavpack", "ape", "tta", "tak", "mlp", "truehd", "shorten", "wmalossless", "mp4als")


class NoReading(Exception):
    """A file the front end gives no groups for; reason is not_a_file, no_ffmpeg, unreadable, rate_above_cap,
    too_short or no_song."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def settings():
    """The settings of this file under config.json's front-end keys."""
    return {"SR": SR, "W": NFFT, "H": HOP, "F": NFFT // 2 + 1, "T": 1 + (WINDOW - NFFT) // HOP,
            "window_s": WINDOW_S, "max_s": MAX_S, "floor_db": FLOOR_DB, "band_hz": BAND_HZ, "env_sr": ENV_SR,
            "spec_dtype": "float16", "bg": "median",
            "song_rule": {"stat": SONG_STAT, "theta_db": THETA_DB, "silence_max": SILENCE_MAX},
            "octave": {"bands_hz": [list(b) for b in OCT_BANDS], "sr": ENV_SR, "floor_db": OCT_FLOOR_DB,
                       "eps": OCT_EPS, "dtype": "float16"}}


def check_settings(given):
    """Stop unless a release's frontend.json (config.json's front-end keys) names the settings of this file."""
    wrong = []
    for k, v in settings().items():
        if isinstance(v, dict):
            wrong += [f"{k}.{j}" for j, x in v.items() if given.get(k, {}).get(j) != x]
        elif given.get(k) != v:
            wrong.append(k)
    if wrong:
        raise ValueError(f"the release's front-end settings differ from this front end: {wrong}")


# ---------- decode ----------

def run_ffmpeg(args, **kw):
    try:
        return subprocess.Popen(FFMPEG + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    except FileNotFoundError:
        raise NoReading("no_ffmpeg", "ffmpeg is not on the path") from None


@functools.lru_cache(maxsize=1)
def ffmpeg_version():
    """The first line of ffmpeg -version up to the copyright note, as a release's manifest records it."""
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=PROBE_TIMEOUT_S).stdout
    except FileNotFoundError:
        raise NoReading("no_ffmpeg", "ffmpeg is not on the path") from None
    return out.split("\n")[0].split(" Copyright")[0]


def why(err, source):
    """ffmpeg's last line with every path out of it."""
    lines = [x.strip() for x in err.replace(source, "the file").splitlines() if x.strip()]
    words = (lines[-1] if lines else "ffmpeg gave no message").split()
    return " ".join("(a path)" if "/" in w or "\\" in w else w for w in words)[-200:]


def source_info(source):
    """Header facts of a file ffmpeg opens, before any audio decodes: codec, declared rate, channels, duration in
    seconds (None when the header gives none). Stops at a declared rate above RATE_CAP_HZ."""
    p = run_ffmpeg(["-i", source])
    try:
        err = p.communicate(timeout=PROBE_TIMEOUT_S)[1].decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise NoReading("unreadable", f"ffmpeg took over {PROBE_TIMEOUT_S} s to read the header") from None
    m = STREAM_INFO.search(err)
    if not m:
        raise NoReading("unreadable", why(err, source))
    rate, layout = int(m.group(2)), m.group(3).strip()
    if rate > RATE_CAP_HZ:
        raise NoReading("rate_above_cap", f"{rate} Hz declared, above {RATE_CAP_HZ}")
    channels = CHANNEL_NAMES.get(layout)
    if channels is None:
        n = re.match(r"(\d+) channels", layout)
        channels = int(n.group(1)) if n else 0
    d = DURATION.search(err)
    seconds = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else None
    return {"codec": m.group(1), "native_sr": rate, "channels": channels, "source_s": seconds}


def lossless(codec):
    return codec.startswith("pcm_") or codec in LOSSLESS


def decode(path):
    """An existing local file -> (mono float32 at SR, mono float32 at the native rate, source_info): up to MAX_S
    from one ffmpeg call with two outputs, all three pipes drained in threads so neither output blocks the other."""
    if not isinstance(path, (str, os.PathLike)) or not os.path.isfile(path):
        raise NoReading("not_a_file", "pass the path of an existing local file")
    source = "file:" + str(Path(path).resolve())
    info = source_info(source)
    native_sr = info["native_sr"]
    r3, w3 = os.pipe()     # the child sees this pipe under the same fd number
    try:
        p = run_ffmpeg(["-t", str(MAX_S), "-i", source,
                        "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
                        "-map", "0:a:0", "-ac", "1", "-f", "f32le", f"pipe:{w3}"], pass_fds=(w3,))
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
            p.wait(timeout=DECODE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise NoReading("unreadable", f"ffmpeg ran over {DECODE_TIMEOUT_S} s") from None
        finally:
            for t in threads:
                t.join(timeout=30)
    if any(t.is_alive() for t in threads):
        raise NoReading("unreadable", "an output pipe did not close")
    if p.returncode != 0:
        raise NoReading("unreadable", why(bufs["e"].decode("utf-8", "replace"), source))
    a = np.frombuffer(bufs["a"], dtype="<f4")
    n = np.frombuffer(bufs["n"], dtype="<f4")
    if abs(len(a) / SR - len(n) / native_sr) > DUAL_TOLERANCE_S:
        raise NoReading("unreadable", f"44.1 kHz output {len(a) / SR:.3f} s, native output {len(n) / native_sr:.3f} s")
    return a, n, info


# ---------- windows ----------

class Spec:
    """Fixed STFT settings: Hann window of w samples, hop h, no centring or padding."""

    def __init__(self, w=NFFT, h=HOP):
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
        return (np.abs(np.fft.rfft(frames * self.window, axis=1)) ** 2).T

    def db(self, p):
        return np.maximum(10 * np.log10(np.maximum(p / self.ref_power, 1e-30)), FLOOR_DB)


SPEC = Spec()
HIGHPASS = butter(4, BAND_HZ, btype="highpass", fs=SR, output="sos")


def envelope(audio):
    """Rectified high-passed audio, low-passed and resampled to ENV_SR."""
    rect = np.abs(sosfiltfilt(HIGHPASS, audio.astype(np.float64)))
    return resample_poly(rect, ENV_UP, ENV_DOWN)


def features(audio, spec=SPEC):
    """(dB spectrograms n x F x T, envelopes n x ENV_LEN, background F, share of frames at the floor n) for one
    decoded recording."""
    n = len(audio) // WINDOW
    env = envelope(audio)
    specs, envs, silence = [], [], []
    for i in range(n):
        x = audio[i * WINDOW:(i + 1) * WINDOW].astype(np.float64)
        p = spec.power(x)
        specs.append(spec.db(p))
        band_db = 10 * np.log10(np.maximum(p[spec.band].sum(axis=0) / spec.band_ref, 1e-30))
        band_db = np.maximum(band_db, FLOOR_DB)
        silence.append(float(np.mean(band_db <= FLOOR_DB)))
        envs.append(env[i * ENV_LEN:(i + 1) * ENV_LEN])
    specs = np.stack(specs)
    # Background: each bin's median over the recording's frames that are not
    # silent at the floor in every bin.
    frames = np.concatenate(list(specs), axis=1)
    live = frames.max(axis=0) > FLOOR_DB
    bg = np.median(frames[:, live], axis=1) if live.any() else np.full(spec.f, FLOOR_DB)
    return specs, np.stack(envs), bg, silence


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
    """n_win x 8 x ENV_LEN float16 dB. Each band: band-pass (4th-order Butterworth, forward and back), square,
    resample to ENV_SR by resample_poly. Power is relative to full scale, clamped at OCT_EPS before the log and
    floored at OCT_FLOOR_DB. Missing bands are NaN; a band cut by Nyquist keeps what exists below 0.98 x Nyquist.
    Low bands filter after decimating by sr // (4 x band top)."""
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


def excess_p99(spec_db, bg_db, band):
    """The song rule's statistic: per frame, the loudest bin above BAND_HZ minus the recording's background,
    smoothed over 3 frames; then the 99th percentile over the window. From the float16 values."""
    ex = (spec_db.astype(np.float64) - bg_db.astype(np.float64)[:, None])[band].max(axis=0)
    return float(np.percentile(np.convolve(ex, np.ones(3) / 3, "same"), 99))


def is_song(excess, silence):
    """The rule on the two statistics as the clip table holds them, 4 decimals each."""
    return float(f"{excess:.4f}") >= THETA_DB and float(f"{silence:.4f}") < SILENCE_MAX


def windows(audio, native, native_sr):
    """Decoded audio -> what a shard stores for the recording, float16: spec n x F x T, env n x ENV_LEN, oenv
    n x 8 x ENV_LEN, bg F; and per window the rule's two statistics (excess, silence) and its verdict (song)."""
    if len(audio) < WINDOW:
        raise NoReading("too_short", f"{len(audio) / SR:.2f} s, under {WINDOW_S}")
    specs, envs, bg, silence = features(audio)
    specs, bg = specs.astype(np.float16), bg.astype(np.float16)
    excess = np.array([excess_p99(s, bg, SPEC.band) for s in specs])
    silence = np.array(silence)
    song = np.array([is_song(e, q) for e, q in zip(excess, silence)])
    return {"spec": specs, "env": envs.astype(np.float16), "oenv": octave_envelopes(native, native_sr, len(specs)),
            "bg": bg, "excess": excess, "silence": silence, "song": song}


# ---------- backgrounds and pooling ----------

def spec_background(specs):
    """specs: m x F x T dB windows (all of a recording's windows) -> (p10 per bin over
    live frames, level scalar). With no live frame the background is the floor."""
    s = np.asarray(specs, dtype=np.float32)
    frames = s.transpose(1, 0, 2).reshape(s.shape[1], -1)
    live = frames.max(axis=0) > FLOOR_DB
    if not live.any():
        p10 = np.full(s.shape[1], FLOOR_DB, dtype=np.float32)
    else:
        p10 = np.percentile(frames[:, live], 10, axis=1).astype(np.float32)
    return p10, float(p10.mean())


def pool_time(x):
    """Mean over consecutive groups of POOL frames on the last axis; leftover frames dropped."""
    t = x.shape[-1] // POOL * POOL
    return x[..., :t].reshape(*x.shape[:-1], t // POOL, POOL).mean(axis=-1)


def spec_window(spec, p10, level):
    """One F x T window -> 2 x F x T/8: minus the p10 background, and minus the level scalar."""
    pooled = pool_time(np.asarray(spec, dtype=np.float32))
    return np.stack([pooled - p10[:, None], pooled - np.float32(level)])


def env_raw(env, oenv):
    """m windows of env (m x L) and oenv (m x 8 x L) -> m x 8 x L float32: broadband envelope
    in dB, then oenv rows 0..6."""
    e = np.asarray(env, dtype=np.float32)
    env_db = np.maximum(20 * np.log10(np.maximum(e, np.float32(1e-30))), FLOOR_DB)
    return np.concatenate([env_db[:, None], np.asarray(oenv, dtype=np.float32)[:, :N_ENV - 1]], axis=1)


def env_background(raw):
    """raw: m x C x L (all windows) -> per-channel p10 over live samples (finite and
    above the floor); NaN for a channel with none (a missing band or a dead channel)."""
    p10 = np.full(raw.shape[1], np.nan, dtype=np.float32)
    for c in range(raw.shape[1]):
        v = raw[:, c].ravel()
        v = v[np.isfinite(v) & (v > FLOOR_DB)]
        if v.size:
            p10[c] = np.percentile(v, 10)
    return p10


def env_window(raw_win, p10):
    """One C x L window minus its channel backgrounds; missing or dead channels are 0."""
    out = raw_win - p10[:, None]
    out[~np.isfinite(p10)] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def song_arrays(win):
    """windows() -> the song windows as a cache holds them, float16: spec n x 2 x F x 430, env n x 8 x ENV_LEN.
    Backgrounds come from every window of the recording, song or not."""
    pick = np.flatnonzero(win["song"])
    p10, level = spec_background(win["spec"])
    spec = np.stack([spec_window(win["spec"][j], p10, level) for j in pick]).astype(np.float16)
    raw = env_raw(win["env"], win["oenv"])
    ep10 = env_background(raw)
    env = np.stack([env_window(raw[j], ep10) for j in pick]).astype(np.float16)
    return spec, env


# ---------- groups ----------

def available(native_sr):
    """8 env channels -> True where usable: broadband always, an octave band if the native rate holds all of it."""
    out = [True]
    for lo, hi in OCT_BANDS[:N_ENV - 1]:
        t = band_top(lo, hi, int(native_sr))
        out.append(t is not None and t[2] == hi)
    return np.array(out)


def groups(spec, env, positions, native_sr):
    """Song windows (song_arrays) at window numbers `positions` -> consecutive groups of GROUP, float32: spec
    G x 4 x 2 x F x 430, env G x 4 x 8 x ENV_LEN (unavailable bands 0), mask G x 4 (real windows), cont G x 4 (the
    window after the previous one of its group)."""
    n = len(positions)
    g = -(-n // GROUP)
    s = np.zeros((g, GROUP) + spec.shape[1:], np.float32)
    e = np.zeros((g, GROUP) + env.shape[1:], np.float32)
    mask, cont = np.zeros((g, GROUP), bool), np.zeros((g, GROUP), bool)
    avail = available(native_sr)
    for i in range(n):
        a, b = divmod(i, GROUP)
        s[a, b], e[a, b], mask[a, b] = spec[i], env[i], True
        e[a, b, ~avail] = 0.0
        cont[a, b] = b > 0 and positions[i] == positions[i - 1] + 1
    return s, e, mask, cont


def prepare(path):
    """An audio file -> the groups the networks read and what the read covered: spec, env, mask, cont (groups),
    windows and song_windows (counts), native_rate_hz, channels, codec, source_seconds (None when the header gives
    none), read_seconds. Raises NoReading for a path that is no local file, a missing ffmpeg, a file ffmpeg cannot
    read, a declared rate above RATE_CAP_HZ, under 5 s of audio, or no song window."""
    audio, native, info = decode(path)
    native_sr = info["native_sr"]
    win = windows(audio, native, native_sr)
    positions = np.flatnonzero(win["song"])
    if not len(positions):
        raise NoReading("no_song", f"none of the {len(win['song'])} windows passes the song rule")
    spec, env = song_arrays(win)
    s, e, mask, cont = groups(spec, env, positions, native_sr)
    return {"spec": s, "env": e, "mask": mask, "cont": cont, "windows": len(win["song"]),
            "song_windows": len(positions), "native_rate_hz": native_sr, "channels": info["channels"],
            "codec": info["codec"], "source_seconds": info["source_s"], "read_seconds": len(audio) / SR}
