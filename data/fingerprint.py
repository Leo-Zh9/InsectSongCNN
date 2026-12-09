"""An audio fingerprint that survives re-encoding, resampling, gain and trimming.

It answers one question: is this file a copy of a recording we already hold? It is used to keep copies of
held-out recordings (fold-1 val and test, ECO-test) out of training, and second copies of training
recordings out of the expanded set. It reads no labels.

What is compared. A recording is the dB spectrogram prepare_data.py stores (5 s windows, the first 60 s,
whole windows only). The bins of each of 44 bands (344 Hz wide, 1.0 to 16.2 kHz) are summed as power and
averaged over 23 ms; that band power is what a store holds. The fingerprint is one sign per band edge and
frame: band energy in dB over 46 ms frames, differenced in time (a frame against the next frame that does
not overlap it) and then across neighbouring bands, and only the sign kept. Gain, a tilted frequency
response and a steady hum all drop out of a double difference; a codec changes few signs. New audio is
decoded by ffmpeg and goes through prepare_data.Spec and the same float16 dB values as a stored shard, so
a fingerprint from a file and one from that file's shard are the same array.

Score. Two fingerprints are slid against each other. At every lag where they overlap by at least 4 s, the
score is the normalised cross-correlation of the overlapping parts (one correlation over all bands and
frames, the mean over the overlap taken off each side). The pair's score is the largest over lags, and the
lag says where the second recording starts inside the first. Unrelated recordings score near 0.03, an
untouched copy 1.0.

Candidates. A recording is compared with every reference recording of its genus plus the 20 references
nearest by a coarse spectrum (the mean spectrum in dB of each 5 s stretch), so a wrong genus label does not
hide a copy.

Store. A folder: index.csv (key, bytes, frames, start, note), power.f32 (frames x bands float32, band power,
all recordings end to end) and meta.json (the layout). The key is a
recording id for shards and a file name for audio files; a file is redone only when its name or size changes.

    uv run --offline python -I data/fingerprint.py fingerprint --out data/.cache/expand/fp/NAME \\
        (--audio-dir DIR | --files LIST | --shards DIR --clips CSV --ids LIST) [--workers 4]
    uv run --offline python -I data/fingerprint.py score --query STORE --ref STORE --out matches.csv \\
        [--query-genus CSV --ref-genus CSV] [--threshold T] [--workers 4]

Audio files are untrusted: only ffmpeg opens them (local-file protocol only), and this script is run with
-I from the repo. The settings below were chosen and the threshold measured by data/fingerprint_gate.py;
see experiments/expand_data/FINGERPRINT.md.
"""
import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import fft as sfft

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_data as pd  # noqa: E402

CFG = json.loads(pd.CONFIG.read_text())
SPEC_W, SPEC_H = CFG["W"], CFG["H"]
BIN_HZ = pd.SR / SPEC_W                       # 172.3 Hz
HOPS = 8                                      # STFT hops per base frame (11.6 ms)
BASE_PER_WINDOW = (1 + (pd.WINDOW - SPEC_W) // SPEC_H) // HOPS    # 430; the last 2 hops of a window are dropped
BASE_S = pd.WINDOW_S / BASE_PER_WINDOW
POWER_FLOOR = 1e-12                           # under the shards' own floor (-100 dB a bin)
NEAREST = 20
FP_ROOT = HERE / ".cache" / "expand" / "fp"


@dataclass(frozen=True)
class Layout:
    """What a store holds: n_bands bands of band_bins STFT bins from lo_bin up, one row per `pool` base frames."""
    lo_bin: int = 6          # 1,034 Hz
    band_bins: int = 2       # 344.5 Hz a band
    n_bands: int = 44        # up to 16,193 Hz
    pool: int = 2            # a row every 23.3 ms

    @property
    def frame_s(self):
        return BASE_S * self.pool

    @property
    def hi_bin(self):
        return self.lo_bin + self.band_bins * self.n_bands

    @property
    def band_hz(self):
        return (self.lo_bin * BIN_HZ, self.hi_bin * BIN_HZ)

    @property
    def max_frames(self):
        return BASE_PER_WINDOW * (pd.MAX_S // pd.WINDOW_S) // self.pool


@dataclass(frozen=True)
class Settings:
    """How stored band power becomes a fingerprint, and the least overlap a lag needs."""
    taps: int = 2            # stored frames averaged into one fingerprint frame (46.5 ms)
    scale: str = "db"        # "db", "dbfloorNN" (dB, clamped NN dB under the 99th percentile) or "powG" (power ** G)
    diff: str = "tf"         # "tf": sign of the change frame to frame and band to band; "t": frame to frame only;
    #                          "": no differences, the energy with each band's median taken off
    min_overlap_s: float = 4.0


LAYOUT = Layout()
SETTINGS = Settings()
THRESHOLD = 0.0825           # the gate's value: experiments/expand_data/fingerprint_gate.json


# ---------- from audio or shards to band power ----------

def decode(path):
    """The first 60 s of a local file as mono float32 at 44.1 kHz, as prepare_data decodes it. ffmpeg may
    open local files only, so a file that is really a playlist cannot fetch anything."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file,pipe",
           "-t", str(pd.MAX_S), "-i", "file:" + os.path.abspath(path), "-map", "0:a:0", "-ac", "1",
           "-ar", str(pd.SR), "-f", "f32le", "pipe:1"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=pd.RECORDING_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise pd.Failure("timeout", f"over {pd.RECORDING_TIMEOUT_S} s")
    if p.returncode != 0:
        raise pd.Failure("decode_error", p.stderr.decode("utf-8", "replace")[-200:])
    return np.frombuffer(p.stdout, dtype="<f4")


def spec_windows(audio, spec=None):
    """Whole 5 s windows of decoded audio as float16 dB, exactly the values a shard would hold."""
    spec = spec or pd.Spec(SPEC_W, SPEC_H)
    n = len(audio) // pd.WINDOW
    out = np.empty((n, spec.f, spec.t), dtype=np.float16)
    for i in range(n):
        out[i] = spec.db(spec.power(audio[i * pd.WINDOW:(i + 1) * pd.WINDOW].astype(np.float64)))
    return out


def band_power(spec_db, layout=LAYOUT):
    """n x F x T stored dB windows -> frames x bands float32 power (relative to a full-scale sine).
    Within a window: bins of a band summed, 8 hops averaged. Then `pool` of those frames averaged, running
    on across window borders; a leftover at the end is dropped."""
    s = np.asarray(spec_db)
    n = s.shape[0]
    t = BASE_PER_WINDOW * HOPS
    x = s[:, layout.lo_bin:layout.hi_bin, :t].astype(np.float32)
    p = np.power(np.float32(10.0), x / np.float32(10.0))
    p = p.reshape(n, layout.n_bands, layout.band_bins, BASE_PER_WINDOW, HOPS).sum(axis=2, dtype=np.float64).mean(axis=3)
    p = p.transpose(0, 2, 1).reshape(n * BASE_PER_WINDOW, layout.n_bands)
    return coarsen(p, 1, layout.pool).astype(np.float32)


def coarsen(power, band_merge=1, pool=1):
    """Merge neighbouring bands (power adds) and average `pool` frames; leftovers at the end are dropped."""
    p = np.asarray(power, dtype=np.float64)
    if band_merge > 1:
        b = p.shape[1] // band_merge
        p = p[:, :b * band_merge].reshape(len(p), b, band_merge).sum(axis=2)
    if pool > 1:
        t = len(p) // pool
        p = p[:t * pool].reshape(t, pool, p.shape[1]).mean(axis=1)
    return p


def window_spectra(power, layout=LAYOUT):
    """The coarse spectrum: the mean spectrum in dB of each whole 5 s stretch, stretches x bands."""
    w = BASE_PER_WINDOW // layout.pool
    p = np.asarray(power, dtype=np.float64)
    n = len(p) // w
    return 10 * np.log10(np.maximum(p[:n * w].reshape(n, w, p.shape[1]).mean(axis=1), POWER_FLOOR))


def power_from_audio(path, layout=LAYOUT, spec=None):
    return band_power(spec_windows(decode(path), spec), layout)


class Shards:
    """Reads a recording's stored windows from spec_NNNNN.npy by offset, without mapping the file and
    without filling the file cache (a training run may be reading its own cache from the same disk)."""

    def __init__(self, spectro, clips):
        self.spectro = Path(spectro)
        self.where = {}
        with open(clips, newline="") as f:
            for r in csv.DictReader(f):
                self.where.setdefault(r["recording_id"], []).append((float(r["start_s"]), int(r["shard"]), int(r["index"])))
        for v in self.where.values():
            v.sort()
        self.headers = {}

    def _header(self, shard):
        if shard not in self.headers:
            with open(self.spectro / f"spec_{shard:05d}.npy", "rb") as f:
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = read(f)
                assert not fortran and dtype == np.float16, (shard, fortran, dtype)
                self.headers[shard] = (shape, f.tell())
        return self.headers[shard]

    def read(self, recording_id):
        """All stored windows of one recording, in time order: n x F x T float16."""
        rows = self.where[recording_id]
        out = []
        for _, shard, index in rows:
            shape, offset = self._header(shard)
            per = int(np.prod(shape[1:]))
            with open(self.spectro / f"spec_{shard:05d}.npy", "rb", buffering=0) as f:
                if hasattr(fcntl, "F_NOCACHE"):
                    fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
                f.seek(offset + index * per * 2)
                buf = f.read(per * 2)
            out.append(np.frombuffer(buf, dtype=np.float16).reshape(shape[1:]))
        return np.stack(out)

    def power(self, recording_id, layout=LAYOUT):
        return band_power(self.read(recording_id), layout)


# ---------- fingerprint and score ----------

def scale_energy(power, scale):
    p = np.maximum(np.asarray(power, dtype=np.float64), POWER_FLOOR)
    if scale.startswith("pow"):
        return p ** float(scale[3:])
    d = 10 * np.log10(p)
    if scale == "db":
        return d
    if scale.startswith("dbfloor"):
        return np.maximum(d, np.percentile(d, 99) - float(scale[7:])) if d.size else d
    raise ValueError(scale)


def fingerprint(power, settings=SETTINGS):
    """Stored band power -> fingerprint, frames x bands float64.

    A fingerprint frame is the mean power of `taps` stored frames, on the energy scale. With diff "tf" each
    value is the sign of a double difference: how the step from one band to the next changed between a
    frame and the frame right after it (the two frames do not overlap, and a value is given at every
    stored frame). The sign is +1, -1, or 0 where nothing changed. A level change, a steady hum and the
    slow shape of the song all drop out; what is left is the fine grain of the recording. With diff "t"
    the difference is in time only. With diff "" there are no differences: the energy, each band minus its
    median. Empty when the recording is too short for one value."""
    p = np.asarray(power, dtype=np.float64)
    k = settings.taps
    need = k if settings.diff == "" else 2 * k
    if len(p) < need:
        return np.zeros((0, p.shape[1] - (settings.diff == "tf")))
    if k > 1:
        c = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, axis=0)])
        p = (c[k:] - c[:-k]) / k
    e = scale_energy(p, settings.scale)
    if settings.diff == "":
        return e - np.median(e, axis=0)
    d = e[k:] - e[:-k]
    if settings.diff == "tf":
        d = d[:, :-1] - d[:, 1:]
    elif settings.diff != "t":
        raise ValueError(settings.diff)
    return np.sign(d)


class Prepared:
    """A fingerprint with the running sums the score needs. per_band keeps one running sum per band (the
    plain fingerprint takes each band's mean off inside the overlap); otherwise one sum over all bands."""
    __slots__ = ("f", "n", "bands", "cs", "cq", "fft")

    def __init__(self, f, per_band=False):
        f = np.asarray(f, dtype=np.float64)
        self.n, self.bands = f.shape
        rows = f if per_band else f.sum(axis=1)
        self.cs = np.concatenate([np.zeros((1,) + rows.shape[1:]), np.cumsum(rows, axis=0)])
        self.cq = np.concatenate([[0.0], np.cumsum((f * f).sum(axis=1))])
        self.f = f.astype(np.float32)          # only the transform reads it
        self.fft = None


def _peak(ref, qry, cross, m):
    """Largest normalised cross-correlation over lags with at least m frames of overlap. cross[k % L] is
    sum_t ref[t + k] . qry[t]. Returns (score, lag in frames): the query starts `lag` frames into the reference."""
    if ref.n < m or qry.n < m:
        return 0.0, 0
    k = np.arange(-(qry.n - m), ref.n - m + 1)
    a0, b0 = np.maximum(k, 0), np.maximum(-k, 0)
    n = np.minimum(ref.n - a0, qry.n - b0)
    sa = ref.cs[a0 + n] - ref.cs[a0]
    sb = qry.cs[b0 + n] - qry.cs[b0]
    if sa.ndim == 2:        # each band's own mean over the overlap
        ab, aa, bb = (sa * sb).sum(axis=1) / n, (sa * sa).sum(axis=1) / n, (sb * sb).sum(axis=1) / n
    else:                   # one mean over the whole overlap
        cells = n * ref.bands
        ab, aa, bb = sa * sb / cells, sa * sa / cells, sb * sb / cells
    num = cross[k] - ab
    va = ref.cq[a0 + n] - ref.cq[a0] - aa
    vb = qry.cq[b0 + n] - qry.cq[b0] - bb
    # a stretch with next to no variation (digital silence) has no shape to match
    ok = (va > 1e-6 * ref.cq[-1] + 1e-9) & (vb > 1e-6 * qry.cq[-1] + 1e-9)
    s = np.clip(np.where(ok, num / np.sqrt(np.where(ok, va * vb, 1.0)), 0.0), -1.0, 1.0)
    i = int(np.argmax(s))
    return float(s[i]), int(k[i])


def min_frames(settings=SETTINGS, layout=LAYOUT):
    return math.ceil(settings.min_overlap_s / layout.frame_s - 1e-9)


def score_direct(ref, qry, settings=SETTINGS, layout=LAYOUT):
    """The score written out lag by lag: the definition, and what the tests hold the fast version to.
    ref and qry are fingerprints (frames x bands)."""
    a, b = np.asarray(ref, dtype=np.float64), np.asarray(qry, dtype=np.float64)
    m = min_frames(settings, layout)
    axis = 0 if settings.diff == "" else None
    best, lag = 0.0, 0
    for k in range(-(len(b) - m), len(a) - m + 1):
        a0, b0 = max(k, 0), max(-k, 0)
        n = min(len(a) - a0, len(b) - b0)
        x, y = a[a0:a0 + n], b[b0:b0 + n]
        x, y = x - x.mean(axis=axis), y - y.mean(axis=axis)
        den = math.sqrt((x * x).sum() * (y * y).sum())
        s = float((x * y).sum() / den) if den > 1e-9 else 0.0
        if s > best:
            best, lag = s, k
    return best, lag


class Scorer:
    """Scores a query against references. One FFT length serves every pair, so a reference's transform is
    computed once and reused for every query."""

    def __init__(self, layout=LAYOUT, settings=SETTINGS):
        self.layout, self.settings = layout, settings
        self.m = min_frames(settings, layout)
        self.L = sfft.next_fast_len(2 * layout.max_frames - 1, real=True)

    def prepare(self, power):
        return Prepared(fingerprint(power, self.settings), per_band=self.settings.diff == "")

    def transform(self, p):
        if p.fft is None:
            p.fft = sfft.rfft(p.f, self.L, axis=0)
        return p.fft

    def score(self, qry, refs, block=64):
        """qry: Prepared. refs: list of Prepared. Returns (scores, lags in frames)."""
        scores, lags = np.zeros(len(refs)), np.zeros(len(refs), dtype=np.int64)
        if qry.n < self.m:
            return scores, lags
        qc = np.conj(self.transform(qry))
        for s in range(0, len(refs), block):
            part = [i for i in range(s, min(s + block, len(refs))) if refs[i].n >= self.m]
            if not part:
                continue
            x = np.empty((len(part), self.L // 2 + 1), dtype=np.complex64)
            for j, i in enumerate(part):
                x[j] = np.einsum("fb,fb->f", self.transform(refs[i]), qc)
            cross = sfft.irfft(x, self.L, axis=1).astype(np.float64)
            for j, i in enumerate(part):
                scores[i], lags[i] = _peak(refs[i], qry, cross[j], self.m)
        return scores, lags


def score_pair(ref_power, qry_power, settings=SETTINGS, layout=LAYOUT):
    """(score, lag in seconds) for two stored band-power arrays; the query starts lag seconds into the reference."""
    sc = Scorer(layout, settings)
    s, k = sc.score(sc.prepare(qry_power), [sc.prepare(ref_power)])
    return float(s[0]), float(k[0]) * layout.frame_s


# ---------- candidates ----------

COARSE_TOPS_HZ = (6000, 8000, 10300, 12700)   # where a comparison may stop when the top of the band is empty
EDGE_MARGIN_HZ = 2000                         # stop this far under the highest live band (a filter's slope)
LIVE_DB = 3                                   # a band is live when this far above the shards' floor


def band_steps(layout=LAYOUT):
    """Band counts a coarse comparison may use: up to each of COARSE_TOPS_HZ, and all bands."""
    width = layout.band_bins * BIN_HZ
    steps = {round((hz - layout.band_hz[0]) / width) for hz in COARSE_TOPS_HZ}
    return sorted({t for t in steps if 0 < t < layout.n_bands} | {layout.n_bands})


def usable_bands(spectra, layout=LAYOUT):
    """How many bands, counted from the bottom, a recording's coarse spectrum can be compared over. All of
    them when the top band is live. A low sample rate or a codec's cut-off leaves the top empty; then the
    largest step that ends EDGE_MARGIN_HZ under the highest live band (the lowest step if none does)."""
    steps = band_steps(layout)
    floor_db = 10 * np.log10(layout.band_bins * 10 ** (pd.FLOOR_DB / 10))
    live = np.flatnonzero(np.asarray(spectra).mean(axis=0) > floor_db + LIVE_DB) if len(spectra) else []
    edge = int(live[-1]) + 1 if len(live) else 0
    if edge == layout.n_bands:
        return layout.n_bands
    limit = edge - EDGE_MARGIN_HZ / (layout.band_bins * BIN_HZ)
    return max([t for t in steps if t <= limit], default=steps[0])


def _centred(x, t):
    x = np.asarray(x, dtype=np.float64)[:, :t]
    return x - x.mean(axis=1, keepdims=True)


def nearest(q_spectra, r_spectra, layout=LAYOUT, k=NEAREST):
    """For each query, the k references with the nearest coarse spectrum: queries x min(k, references).

    q_spectra and r_spectra are lists of window_spectra arrays. Two recordings are as far apart as their
    two closest 5 s stretches, so a trimmed copy is still near its original. Stretches are compared over
    the bands the query can use (usable_bands: a copy can lose the top of the band, it cannot gain it),
    each spectrum with its own mean over those bands taken off, so gain drops out."""
    k = min(k, len(r_spectra))
    out = np.empty((len(q_spectra), k), dtype=np.int64)
    if k == 0:
        return out
    counts = np.asarray([len(x) for x in r_spectra])
    assert counts.min() > 0, "a reference without a whole window"
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    r_all = np.concatenate(r_spectra)
    cache = {}
    for i, q in enumerate(q_spectra):
        t = usable_bands(q, layout)
        if t not in cache:
            c = _centred(r_all, t)
            cache[t] = (c, (c * c).sum(axis=1))
        c, c2 = cache[t]
        d = np.full(len(r_all), np.inf)
        if len(q):
            qc = _centred(q, t)
            d = ((qc * qc).sum(axis=1)[:, None] + c2[None, :] - 2 * qc @ c.T).min(axis=0)
        per_ref = np.minimum.reduceat(d, starts)
        part = np.argpartition(per_ref, k - 1)[:k] if k < len(per_ref) else np.arange(k)
        out[i] = part[np.argsort(per_ref[part], kind="stable")]
    return out


def candidates(q_genus, q_spectra, r_genus, r_spectra, layout=LAYOUT, k=NEAREST):
    """Per query, the sorted reference indices to score: every reference of the query's genus (when the
    genus is known) plus the k nearest by coarse spectrum."""
    by_genus = {}
    for i, g in enumerate(r_genus):
        if g:
            by_genus.setdefault(g, []).append(i)
    near = nearest(q_spectra, r_spectra, layout, k)
    return [np.unique(np.concatenate([np.asarray(by_genus.get(g, []) if g else [], dtype=np.int64), near[i]]))
            for i, g in enumerate(q_genus)]


# ---------- store ----------

INDEX_COLUMNS = ["key", "bytes", "frames", "start", "note"]


class Store:
    """A folder of stored band power. Rows are only ever appended; the last row of a key wins."""
    # index.csv: key, bytes (of an audio file; empty for a shard id), frames, start (row of power.f32), note

    def __init__(self, path, layout=None):
        self.path = Path(path)
        meta = self.path / "meta.json"
        if meta.exists():
            self.layout = Layout(**json.loads(meta.read_text())["layout"])
            if layout is not None and layout != self.layout:
                raise SystemExit(f"{self.path} holds {self.layout}, asked for {layout}")
        else:
            self.layout = layout or LAYOUT
            self.path.mkdir(parents=True, exist_ok=True)
            meta.write_text(json.dumps({"layout": asdict(self.layout), "band_hz": self.layout.band_hz,
                                        "frame_s": self.layout.frame_s, "spec": [SPEC_W, SPEC_H]}, indent=1))
        self.rows = pd.read_appended(self.path / "index.csv")
        self.at = {r["key"]: i for i, r in enumerate(self.rows)}
        self._power = None

    # reading
    def __len__(self):
        return len(self.rows)

    @property
    def keys(self):
        return [r["key"] for r in self.rows]

    def live(self):
        """Index rows that are the latest for their key and hold at least one frame."""
        return [i for i, r in enumerate(self.rows) if self.at[r["key"]] == i and int(r["frames"]) > 0]

    def power(self, i):
        if self._power is None:
            self._power = np.memmap(self.path / "power.f32", dtype=np.float32, mode="r").reshape(-1, self.layout.n_bands)
        r = self.rows[i]
        return self._power[int(r["start"]):int(r["start"]) + int(r["frames"])]

    def spectra(self, rows):
        """The coarse spectrum (window_spectra) of each of these index rows."""
        return [window_spectra(self.power(i), self.layout) for i in rows]

    def has(self, key, size=""):
        i = self.at.get(key)
        return i is not None and self.rows[i]["bytes"] == str(size)

    # writing (one writer at a time)
    def _open(self):
        """Cut the data files back to what index.csv lists (a crash between the appends leaves a tail)."""
        frames = sum(int(r["frames"]) for r in self.rows)
        nb = self.layout.n_bands
        size = frames * nb * 4
        with open(self.path / "power.f32", "ab") as f:
            if os.path.getsize(self.path / "power.f32") < size:
                raise SystemExit(f"{self.path / 'power.f32'} is shorter than index.csv says")
            f.truncate(size)
        new = not (self.path / "index.csv").exists()
        self._fp = open(self.path / "power.f32", "ab")
        self._fi = open(self.path / "index.csv", "a", newline="")
        self._w = csv.DictWriter(self._fi, fieldnames=INDEX_COLUMNS)
        if new:
            self._w.writeheader()
        self._frames = frames

    def add(self, key, power, size="", note=""):
        if not hasattr(self, "_w"):
            self._open()
        p = np.ascontiguousarray(power, dtype=np.float32).reshape(-1, self.layout.n_bands)
        self._fp.write(p.tobytes())
        self._fp.flush()
        row = {"key": key, "bytes": str(size), "frames": len(p), "start": self._frames, "note": note}
        self._w.writerow(row)
        self._fi.flush()
        self._frames += len(p)
        self.at[key] = len(self.rows)
        self.rows.append({k: str(v) for k, v in row.items()})
        self._power = None

    def close(self):
        if hasattr(self, "_w"):
            for f in (self._fp, self._fi):
                f.flush()
                os.fsync(f.fileno())
                f.close()
            del self._w


# ---------- fingerprint a list of files or shard ids ----------

_W = {}


def _init_worker(layout, shards):
    _W["layout"] = layout
    _W["spec"] = pd.Spec(SPEC_W, SPEC_H)
    _W["shards"] = Shards(*shards) if shards else None


def _one(job):
    """(key, size, power or None, note) for one audio path or one shard id."""
    kind, key, src, size = job
    try:
        if kind == "shard":
            p = _W["shards"].power(src, _W["layout"])
        else:
            p = power_from_audio(src, _W["layout"], _W["spec"])
        return key, size, p, "" if len(p) else "too_short"
    except pd.Failure as e:
        return key, size, None, f"{e.reason}: {e.detail}"[:160]
    except Exception as e:      # one bad file must not stop the run
        return key, size, None, f"error: {e!r}"[:160]


def build(store, jobs, shards=None, workers=4, log=print):
    """Add every job not already in the store. jobs: (kind, key, source, size). Returns counts."""
    todo = [j for j in jobs if not store.has(j[1], j[3])]
    log(f"{len(jobs)} listed, {len(jobs) - len(todo)} already stored, {len(todo)} to do", flush=True)
    counts, t0 = {"ok": 0, "too_short": 0, "failed": 0}, time.time()
    if not todo:
        return counts
    args = (store.layout, shards)
    if workers > 1:
        pool = get_context("spawn").Pool(workers, initializer=_init_worker, initargs=args)
        results = pool.imap(_one, todo, chunksize=4)
    else:
        _init_worker(*args)
        pool, results = None, map(_one, todo)
    try:
        for i, (key, size, p, note) in enumerate(results, 1):
            store.add(key, p if p is not None else np.zeros((0, store.layout.n_bands), dtype=np.float32), size, note)
            counts["ok" if not note else "too_short" if note == "too_short" else "failed"] += 1
            if i % 500 == 0 or i == len(todo):
                log(f"  {i} of {len(todo)} in {time.time() - t0:.0f} s  {counts}", flush=True)
    finally:
        if pool:
            pool.terminate()
        store.close()
    with open(store.path / "build.log", "a") as f:        # one line per run: what was added and how fast
        f.write(json.dumps({"kind": todo[0][0], "added": counts, "seconds": round(time.time() - t0, 1),
                            "workers": workers}) + "\n")
    return counts


def audio_jobs(paths):
    return [("audio", Path(p).name, str(p), os.path.getsize(p)) for p in paths]


def shard_jobs(ids):
    return [("shard", i, i, "") for i in ids]


# ---------- score a set against a set ----------

def genus_of(genus, key):
    """A store key's genus: looked up as it is, then without a file extension (INAT1_2.wav -> INAT1_2)."""
    return genus.get(key) or genus.get(key.rsplit(".", 1)[0], "")


def read_genus(path, key_col=None, genus_col="genus"):
    """key -> genus from a csv. The key column is `key_col`, else recording_id. A store of audio files is
    keyed by file name; genus_of also tries the name without its extension, which is the recording id in
    the download listings."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    col = key_col or "recording_id"
    return {r[col]: r[genus_col] for r in rows if r.get(col)}


BLOCK = 192                  # references prepared at a time by one worker


def blocks(pairs, r_order, block=BLOCK):
    """Turn query -> reference rows into tasks of (reference rows, [(query row, positions in them)]), each
    with at most `block` references, taken in r_order so neighbours share their queries."""
    rank = {r: i for i, r in enumerate(r_order)}
    by_block = {}
    for q, refs in pairs.items():
        for r in refs:
            by_block.setdefault(rank[int(r)] // block, {}).setdefault(q, []).append(rank[int(r)] % block)
    tasks = []
    for b, qs in by_block.items():
        tasks.append((np.asarray(r_order[b * block:(b + 1) * block]), [(q, np.asarray(sorted(v))) for q, v in sorted(qs.items())]))
    tasks.sort(key=lambda t: -sum(len(v) for _, v in t[1]))
    return tasks


def score_task(sc, q_power, r_power, task, threshold):
    """One task from blocks(): returns (query row, reference row, score, lag in frames) at or above threshold."""
    r_rows, queries = task
    used = sorted({int(j) for _, pos in queries for j in pos})
    refs = {j: sc.prepare(r_power(int(r_rows[j]))) for j in used}
    out = []
    for q, pos in queries:
        s, lag = sc.score(sc.prepare(q_power(q)), [refs[int(j)] for j in pos])
        for i in np.flatnonzero(s >= threshold):
            out.append((q, int(r_rows[pos[i]]), float(s[i]), int(lag[i])))
    return out


_S = {}


def _init_scorer(q_path, r_path, settings, threshold):
    q, r = Store(q_path), Store(r_path)
    _S.update(q=q, r=r, sc=Scorer(q.layout, settings), thr=threshold)


def _score_task(task):
    return score_task(_S["sc"], _S["q"].power, _S["r"].power, task, _S["thr"])


def score_sets(q_path, r_path, q_genus=None, r_genus=None, settings=SETTINGS, threshold=THRESHOLD,
               workers=4, same_key_ok=False, pairs=None, log=print):
    """Score every query in one store against its candidates in another. Returns rows of
    (query key, reference key, score, lag in seconds, candidates scored for that query) at or above the
    threshold. A recording is never scored against a reference with its own key unless same_key_ok.
    `pairs` (query row -> reference rows) replaces the candidate search."""
    q, r = Store(q_path), Store(r_path)
    if q.layout != r.layout:
        raise SystemExit(f"layouts differ: {q.layout} and {r.layout}")
    q_genus, r_genus = q_genus or {}, r_genus or {}
    ql, rl = q.live(), r.live()
    if pairs is None:
        qg, rg = [genus_of(q_genus, q.rows[i]["key"]) for i in ql], [genus_of(r_genus, r.rows[i]["key"]) for i in rl]
        log(f"genus known for {sum(map(bool, qg))} of {len(qg)} queries and {sum(map(bool, rg))} of {len(rg)} references",
            flush=True)
        cand = candidates(qg, q.spectra(ql), rg, r.spectra(rl), q.layout)
        rl_a = np.asarray(rl, dtype=np.int64)
        pairs = {qi: rl_a[c] for qi, c in zip(ql, cand)}
    if not same_key_ok:
        pairs = {qi: np.asarray([i for i in c if r.rows[i]["key"] != q.rows[qi]["key"]], dtype=np.int64)
                 for qi, c in pairs.items()}
    n_cand = {qi: len(c) for qi, c in pairs.items()}
    r_order = sorted({int(i) for c in pairs.values() for i in c}, key=lambda i: (genus_of(r_genus, r.rows[i]["key"]), i))
    tasks = blocks(pairs, r_order)
    log(f"{len(pairs)} queries, {len(r_order)} references, {sum(n_cand.values())} pairs, {len(tasks)} blocks", flush=True)
    args = (str(q.path), str(r.path), settings, threshold)
    t0, rows = time.time(), []
    if workers > 1 and len(tasks) > 1:
        with get_context("spawn").Pool(workers, initializer=_init_scorer, initargs=args) as pool:
            for done, part in enumerate(pool.imap_unordered(_score_task, tasks), 1):
                rows.extend(part)
                if done % max(1, len(tasks) // 10) == 0:
                    log(f"  {done} of {len(tasks)} blocks in {time.time() - t0:.0f} s", flush=True)
    else:
        _init_scorer(*args)
        for t in tasks:
            rows.extend(_score_task(t))
    dt = q.layout.frame_s
    rows.sort(key=lambda x: (x[0], -x[2], x[1]))
    return [(q.rows[a]["key"], r.rows[b]["key"], s, lag * dt, n_cand[a]) for a, b, s, lag in rows]


MATCH_COLUMNS = ["query", "reference", "score", "lag_s", "candidates"]


def write_matches(path, rows):
    pd.write_csv_atomic(Path(path), MATCH_COLUMNS,
                        [dict(zip(MATCH_COLUMNS, (a, b, f"{s:.4f}", f"{lag:.2f}", n))) for a, b, s, lag, n in rows])


# ---------- command line ----------

def _lines(path):
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fingerprint", help="store band power for audio files or shard ids")
    f.add_argument("--out", type=Path, required=True, help="store folder, under data/.cache/expand/fp/")
    f.add_argument("--audio-dir", type=Path, help="every file in this folder (names ending .part are skipped)")
    f.add_argument("--files", type=Path, help="text file with one audio path per line")
    f.add_argument("--shards", type=Path, help="spectrogram shard folder")
    f.add_argument("--clips", type=Path, help="the clips.csv that indexes --shards")
    f.add_argument("--ids", type=Path, help="text file with one recording id per line (with --shards)")
    f.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("score", help="score one store against another and write the matches")
    s.add_argument("--query", type=Path, required=True)
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True, help="csv: query, reference, score, lag_s, candidates")
    s.add_argument("--query-genus", type=Path, help="csv with a key column and a genus column")
    s.add_argument("--ref-genus", type=Path)
    s.add_argument("--query-key", help="key column of --query-genus (default recording_id)")
    s.add_argument("--ref-key", help="key column of --ref-genus (default recording_id)")
    s.add_argument("--threshold", type=float, default=THRESHOLD, help="-1 writes every pair scored")
    s.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    workers = max(1, min(a.workers, 4))          # never more than 4: a training run may share the machine
    if a.cmd == "fingerprint":
        store = Store(a.out)
        if a.shards:
            if not (a.clips and a.ids):
                ap.error("--shards needs --clips and --ids")
            jobs, shards = shard_jobs(_lines(a.ids)), (str(a.shards), str(a.clips))
        else:
            paths = _lines(a.files) if a.files else sorted(
                str(p) for p in a.audio_dir.iterdir() if p.is_file() and not p.name.endswith(".part")
                and not p.name.startswith("."))
            jobs, shards = audio_jobs(paths), None
        print(build(store, jobs, shards, workers), flush=True)
    else:
        rows = score_sets(a.query, a.ref,
                          read_genus(a.query_genus, a.query_key) if a.query_genus else None,
                          read_genus(a.ref_genus, a.ref_key) if a.ref_genus else None,
                          threshold=a.threshold, workers=workers)
        write_matches(a.out, rows)
        print(f"{len(rows)} pairs at or above {a.threshold} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
