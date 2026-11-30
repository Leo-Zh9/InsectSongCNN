"""Turn every eligible recording into spectrogram shards on disk.

For each recording: stream the first 60 s from its URL, decode to mono 44.1 kHz,
cut 5 s windows, and store per window a dB spectrogram, loudness statistics and
a pulse envelope, plus one background spectrum per recording. Audio is never
written to disk. Ten recordings make one shard:

    spec_NNN.npy  float16, windows x F x T   dB spectrograms
    env_NNN.npy   float16, windows x 10000   envelope at 2 kHz
    bg_NNN.npy    float16, recordings x F    per-recording background (dB)

data/clips.csv indexes every window; data/prepare_failures.csv lists recordings
that could not be read. A rerun resumes where the last one stopped. Run from the
repo root:

    uv run python data/prepare_data.py --w 512 --h 128
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.csv"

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

PERMANENT = {"http_404", "decode_error", "too_short"}
TRANSIENT = {"timeout", "connection_reset", "length_mismatch", "http_error"}

CLIP_COLUMNS = ["clip_id", "recording_id", "shard", "index", "start_s", "bg_index",
                "native_sr", "native_channels", "p5_db", "med_db", "p95_db",
                "digital_silence_frac"]
FAIL_COLUMNS = ["recording_id", "reason", "attempts"]
STREAM_INFO = re.compile(r"Stream #0:\d+.*?: Audio: [^,]+, (\d+) Hz, ([^,\n]+)")
CHANNEL_NAMES = {"mono": 1, "stereo": 2}


class Failure(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


# ---------- audio ----------

def decode(url):
    """Stream up to MAX_S of a recording as mono float32 at SR. Returns (audio, native_sr, channels)."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-rw_timeout", str(NET_TIMEOUT_S * 1_000_000),
           "-t", str(MAX_S), "-i", url, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=RECORDING_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise Failure("timeout", f"over {RECORDING_TIMEOUT_S} s")
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode != 0:
        if "404" in err:
            raise Failure("http_404")
        if re.search(r"Server returned [45]\d\d", err):
            raise Failure("http_error", err[-200:])
        if re.search(r"timed out|Operation timed out", err, re.IGNORECASE):
            raise Failure("timeout")
        if re.search(r"Connection reset|reset by peer|End of file|I/O error|resolve|"
                     r"Network is unreachable|Connection refused", err, re.IGNORECASE):
            raise Failure("connection_reset", err[-200:])
        raise Failure("decode_error", err[-200:])
    m = STREAM_INFO.search(err)
    if not m:
        raise Failure("decode_error", "no audio stream")
    layout = m.group(2).strip()
    channels = CHANNEL_NAMES.get(layout)
    if channels is None:
        n = re.match(r"(\d+) channels", layout)
        channels = int(n.group(1)) if n else 0
    audio = np.frombuffer(p.stdout, dtype="<f4")
    return audio, int(m.group(1)), channels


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


def process(row, spec):
    """Download and featurise one recording. Returns a result dict or a Failure."""
    try:
        audio, native_sr, channels = decode(row["audio_url"])
        check_length(audio, row["duration_s"])
        specs, envs, bg, stats = features(audio, spec)
        return {"row": row, "native_sr": native_sr, "channels": channels,
                "spec": specs.astype(np.float16), "env": envs.astype(np.float16),
                "bg": bg.astype(np.float16), "stats": stats}
    except Failure as f:
        return f
    except Exception as e:   # a bad file must not stop the run at the same place every rerun
        return Failure("decode_error", repr(e)[:200])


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


def shard_paths(out, k):
    return [out / f"{kind}_{k:05d}.npy" for kind in ("spec", "env", "bg")]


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


def recover(out, clips_path):
    """Bring the shard folder and clips.csv back to a consistent state after a crash.

    clips.csv is the source of truth: a shard exists only if clips.csv lists all of
    its windows. Returns the clips rows that survive."""
    for p in out.glob("*.tmp.npy"):
        p.unlink()
    if clips_path.with_suffix(".tmp").exists():
        clips_path.with_suffix(".tmp").unlink()
    rows = []
    if clips_path.exists():
        with open(clips_path, newline="") as f:
            text = f.read()
        if text and not text.endswith("\n"):
            text = text[:text.rfind("\n") + 1]   # drop a half-written last line
        rows = list(csv.DictReader(text.splitlines()))
        # A crash during the append can leave only part of the last shard listed.
        if rows:
            last = max(int(r["shard"]) for r in rows)
            listed = sum(int(r["shard"]) == last for r in rows)
            spec_path = shard_paths(out, last)[0]
            n = np.load(spec_path, mmap_mode="r").shape[0] if spec_path.exists() else -1
            if listed != n:
                print(f"recover: shard {last} has {n} windows but clips.csv lists {listed}; removing it")
                rows = [r for r in rows if int(r["shard"]) != last]
        write_csv_atomic(clips_path, CLIP_COLUMNS, rows)
    listed = {int(r["shard"]) for r in rows}
    for p in out.glob("*_*.npy"):
        m = re.fullmatch(r"(spec|env|bg)_(\d+)\.npy", p.name)
        if m and int(m.group(2)) not in listed:
            print(f"recover: removing unlisted {p.name}")
            p.unlink()
    return rows


def verify_shard(out, k, spec, n_windows, n_rec, bg_index):
    s, e, b = (np.load(p, mmap_mode="r") for p in shard_paths(out, k))
    assert s.shape == (n_windows, spec.f, spec.t), s.shape
    assert e.shape == (n_windows, ENV_LEN), e.shape
    assert b.shape == (n_rec, spec.f), b.shape
    for a in (s, e, b):
        assert np.isfinite(a).all(), "NaN or Inf in shard"
    assert s.min() >= FLOOR_DB and s.max() <= 40, (float(s.min()), float(s.max()))
    assert b.min() >= FLOOR_DB and b.max() <= 40
    assert np.abs(e).max() <= 10
    assert all(0 <= i < n_rec for i in bg_index)


def write_shard(out, clips_path, k, results, spec):
    specs = np.concatenate([r["spec"] for r in results])
    envs = np.concatenate([r["env"] for r in results])
    bgs = np.stack([r["bg"] for r in results])
    rows = []
    for bg_i, r in enumerate(results):
        rid = r["row"]["recording_id"]
        for w, st in enumerate(r["stats"]):
            rows.append({"clip_id": f"{rid}_{w:02d}", "recording_id": rid, "shard": k,
                         "index": len(rows), "start_s": w * WINDOW_S, "bg_index": bg_i,
                         "native_sr": r["native_sr"], "native_channels": r["channels"],
                         **{key: f"{v:.2f}" if key != "digital_silence_frac" else f"{v:.4f}"
                            for key, v in st.items()}})
    for path, arr in zip(shard_paths(out, k), (specs, envs, bgs)):
        save_atomic(path, arr)
    fsync_dir(out)
    verify_shard(out, k, spec, len(rows), len(results), [r["bg_index"] for r in rows])
    new_file = not clips_path.exists() or clips_path.stat().st_size == 0
    with open(clips_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLIP_COLUMNS)
        if new_file:
            w.writeheader()
        buf = io.StringIO()
        csv.DictWriter(buf, fieldnames=CLIP_COLUMNS).writerows(rows)
        f.write(buf.getvalue())   # one write, so a crash leaves at most one partial line
        f.flush()
        os.fsync(f.fileno())
    return len(rows)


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


def check_config(out, spec):
    cfg = {"SR": SR, "W": spec.w, "H": spec.h, "F": spec.f, "T": spec.t,
           "window_s": WINDOW_S, "max_s": MAX_S, "floor_db": FLOOR_DB, "band_hz": BAND_HZ,
           "env_sr": ENV_SR, "batch_size": BATCH}
    path = out / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        old_cmp = {k: v for k, v in old.items() if k != "commit"}
        if old_cmp != cfg:
            sys.exit(f"{out} was made with different settings: {old_cmp}; use another --out")
    else:
        path.write_text(json.dumps({**cfg, "commit": git_commit()}, indent=2) + "\n")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w", type=int, required=True, help="STFT window length in samples")
    ap.add_argument("--h", type=int, required=True, help="STFT hop in samples")
    ap.add_argument("--out", type=Path, default=HERE / "spectrograms")
    ap.add_argument("--clips", type=Path, default=HERE / "clips.csv")
    ap.add_argument("--failures", type=Path, default=HERE / "prepare_failures.csv")
    ap.add_argument("--ids", type=Path, help="file with one recording_id per line (default: all eligible)")
    ap.add_argument("--max-gb", type=float, default=150.0, help="stop before the output folder passes this")
    ap.add_argument("--min-free-gb", type=float, default=20.0, help="stop if the disk has less free space")
    args = ap.parse_args()

    spec = Spec(args.w, args.h)
    args.out.mkdir(parents=True, exist_ok=True)
    check_config(args.out, spec)

    with open(RECORDS, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["eligible"] == "True"]
    if args.ids:
        wanted = [l.strip() for l in args.ids.read_text().splitlines() if l.strip()]
        by_id = {r["recording_id"]: r for r in rows}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            sys.exit(f"--ids lists {len(missing)} recordings that are not eligible, e.g. {missing[:3]}")
        rows = [by_id[i] for i in wanted]

    clips = recover(args.out, args.clips)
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

    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    n_done = n_windows = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        # Keep two batches downloading while the current one is written.
        pending = deque()
        queue = iter(batches)
        for b in queue:
            pending.append((b, [ex.submit(process, r, spec) for r in b]))
            if len(pending) == 2:
                break
        while pending:
            batch, futures = pending.popleft()
            b = next(queue, None)
            if b is not None:
                pending.append((b, [ex.submit(process, r, spec) for r in b]))
            results = [f.result() for f in futures]
            good = [r for r in results if not isinstance(r, Failure)]
            for row, r in zip(batch, results):
                rid = row["recording_id"]
                if isinstance(r, Failure):
                    prev = int(failures.get(rid, {}).get("attempts", 0))
                    failures[rid] = {"recording_id": rid, "reason": r.reason, "attempts": prev + 1}
                else:
                    failures.pop(rid, None)
            if good:
                if folder_gb(args.out) > args.max_gb:
                    sys.exit(f"stopped: {args.out} is over {args.max_gb} GB")
                if shutil.disk_usage(args.out).free / 1e9 < args.min_free_gb:
                    sys.exit(f"stopped: less than {args.min_free_gb} GB free on disk")
                n_windows += write_shard(args.out, args.clips, next_shard, good, spec)
                next_shard += 1
                n_done += len(good)
            write_csv_atomic(args.failures, FAIL_COLUMNS,
                             sorted(failures.values(), key=lambda r: r["recording_id"]))
            print(f"  {n_done} recordings, {n_windows} windows, "
                  f"{len(failures)} failures listed, {folder_gb(args.out):.2f} GB", flush=True)
    print("done")


if __name__ == "__main__":
    main()
