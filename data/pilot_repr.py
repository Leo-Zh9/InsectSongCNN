"""Representation checks before the full data preparation: which rhythm inputs to store, and how.

The full preparation run is the only pass over the audio, so this settles what extra it stores:
octave-band power envelopes from native-rate audio, a per-recording 1 kHz band profile,
and 8-bit spectrograms. It uses only the 200 pilot recordings (never test scoring) and
never reads a temperature. Run from the repo root, in this order:

    uv run --with matplotlib python data/pilot_repr.py stream   # re-stream, features, images
    (blind reads of the images into data/pilot/repr_reads.csv, before any rule output)
    uv run python data/pilot_repr.py checks                     # C1-C6, S1, S2
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import threading
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot  # noqa: E402
import prepare_data as pd  # noqa: E402

OUT = pilot.CACHE / "repr"
IMG = pilot.CACHE / "repr_img"
WH = 256
BANDS = [(1000 * 2 ** k, 2000 * 2 ** k) for k in range(7)] + [(128_000, 192_000)]
OCT_FLOOR_DB = -100.0
OCT_EPS = 1e-20
NB_MAX_HZ = 192_000
# Decoded again on 1 Dec through prepare_data.decode itself, this file no longer matches the
# 29 Nov shards (every window differs by up to 70 dB, same length): the source changed on
# xeno-canto. The dual decode matches the single decode on it, so it is left out of C1 and S1.
SOURCE_CHANGED = {"XC866913"}
U8_LO, U8_STEP = -100.0, 0.5           # uint8 v means U8_LO + U8_STEP * v dB: -100 to +27.5


# ---------- production path (what prepare_data.py adds) ----------

def decode_dual(url):
    """One ffmpeg per URL: mono at 44.1 kHz exactly as prepare_data.decode, plus mono at the
    native rate. Both stay in memory."""
    import os
    r3, w3 = os.pipe()     # the child keeps the same fd number
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-rw_timeout", str(pd.NET_TIMEOUT_S * 1_000_000),
           "-t", str(pd.MAX_S), "-i", url,
           "-map", "0:a:0", "-ac", "1", "-ar", str(pd.SR), "-f", "f32le", "pipe:1",
           "-map", "0:a:0", "-ac", "1", "-f", "f32le", f"pipe:{w3}"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=(w3,))
    os.close(w3)
    bufs = {}

    def drain(name, f):
        bufs[name] = f.read()
    with os.fdopen(r3, "rb") as f3:
        ts = [threading.Thread(target=drain, args=("a", p.stdout)),
              threading.Thread(target=drain, args=("n", f3)),
              threading.Thread(target=drain, args=("e", p.stderr))]
        for t in ts:
            t.start()
        try:
            p.wait(timeout=pd.RECORDING_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            raise pd.Failure("timeout")
        for t in ts:
            t.join()
    err = bufs["e"].decode("utf-8", "replace")
    m = pd.STREAM_INFO.search(err)
    if p.returncode != 0 or not m:
        raise pd.Failure("decode_error", err[-200:])
    return (np.frombuffer(bufs["a"], dtype="<f4"), np.frombuffer(bufs["n"], dtype="<f4"),
            int(m.group(1)))


def octave_envelopes(x, sr, n_win):
    """n_win x 8 x ENV_LEN float16 dB. Each band is band-passed (zero phase), squared,
    low-passed and resampled to 2 kHz by resample_poly. Power is relative to full scale,
    clamped at 1e-20 before the log (resampling can ring negative) and floored at -100 dB.
    Bands that start at or above Nyquist are NaN; a band cut by Nyquist keeps what exists."""
    nyq = sr / 2
    n_out = n_win * pd.ENV_LEN
    out = np.full((len(BANDS), n_out), np.nan, dtype=np.float32)
    x = x.astype(np.float64)
    dec = {}
    for b, (lo, hi) in enumerate(BANDS):
        if lo >= nyq:
            continue
        d = max(1, int(sr // (4 * hi)))
        if d not in dec:
            dec[d] = x if d == 1 else resample_poly(x, 1, d)
        xw, rw = dec[d], Fraction(sr, d)
        top = min(hi, 0.98 * float(rw) / 2)
        sos = (butter(4, [lo, top], btype="bandpass", fs=float(rw), output="sos") if top > lo * 1.05
               else butter(4, lo, btype="highpass", fs=float(rw), output="sos"))
        y = sosfiltfilt(sos, xw)
        ratio = Fraction(pd.ENV_SR) / rw
        p = resample_poly(y * y, ratio.numerator, ratio.denominator)[:n_out]
        p = np.pad(p, (0, n_out - len(p)))
        out[b] = np.maximum(10 * np.log10(np.maximum(p, OCT_EPS)), OCT_FLOOR_DB)
    return out.reshape(len(BANDS), n_win, pd.ENV_LEN).transpose(1, 0, 2).astype(np.float16)


def band_profile(x, sr):
    """Per 1 kHz band from 1 kHz up to Nyquist (or 192 kHz): mean power (dB) and a modulation
    score (largest normalised autocorrelation peak of the band's power at 2-500 ms lags)."""
    from scipy.signal import stft
    n = int(sr // 1000)                        # 1 kHz bins
    hop = max(1, int(round(sr / 1000)))        # ~1 ms frames
    f, _, Z = stft(x, fs=sr, nperseg=n, noverlap=n - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    fr = sr / hop
    keep = (f >= 1000) & (f < min(sr / 2, NB_MAX_HZ))
    f, P = f[keep], P[keep]
    lo, hi = int(0.002 * fr), int(0.5 * fr)
    score = np.zeros(len(f))
    for i in range(len(f)):
        ac = pilot.autocorr(P[i])
        pk = pilot.local_peaks(ac, lo, hi + 1)
        score[i] = float(ac[pk].max()) if len(pk) else 0.0
    mean_db = 10 * np.log10(np.maximum(P.mean(axis=1), 1e-30))
    return np.stack([f, mean_db, score]).astype(np.float32)


def quantize(spec_db):
    """uint8 spectrogram and the number of values outside the mapped range (never silent)."""
    v = np.round((spec_db.astype(np.float32) - U8_LO) / U8_STEP)
    out = int(((v < 0) | (v > 255)).sum())
    return np.clip(v, 0, 255).astype(np.uint8), out


def dequantize(u):
    return U8_LO + U8_STEP * u.astype(np.float32)


# ---------- stream ----------

def check_files(recs):
    """About 95 files to read blind: 10 random per family (seed 0) plus all Acrididae, the
    ultrasound files and the continuous singers (recordings behind song windows the median
    background erased). Each gets its R3 song window with the largest excess."""
    rows = pilot.add_excess(pilot.clips(WH, recs), WH)
    song = {c["clip_id"] for c in pilot.song_windows(WH, recs)}
    by_rec = defaultdict(list)
    for c in rows:
        if c["clip_id"] in song:
            by_rec[c["recording_id"]].append(c)
    rng = random.Random(0)
    fam = defaultdict(list)
    for k in sorted(by_rec):
        fam[recs[k]["family"]].append(k)
    draw = set()
    for f in pilot.FAMILIES:
        draw |= set(fam[f] if f == "Acrididae" else rng.sample(fam[f], min(10, len(fam[f]))))
    native = pilot.read_json("native.json")
    over = {r["recording_id"]: r["loses_main"] == "True"
            for r in csv.DictReader(open(pilot.PILOT / "native_overrides.csv"))}
    ultra = {k for k, v in native.items() if over.get(k, v.get("loses_main", False))}
    med = pilot.read_json(f"bg_{WH}.json")["median"]
    lab = pilot.final_labels(recs)
    erased_clips = {cid: cid.rsplit("_", 1)[0] for cid, s in med["s"].items()
                    if lab.get(cid, (None, False))[1] and s < med["cutoff_db"]}
    erased = set(erased_clips.values())
    sets = {"random": draw, "ultrasound": ultra, "continuous": erased}
    chosen = {}
    for k in draw | ultra:
        if by_rec.get(k):
            chosen[k] = max(by_rec[k], key=lambda c: c["excess"])["clip_id"]
    for cid, k in erased_clips.items():     # the erased window itself is the one to read
        chosen[k] = cid
    # the 20 hand-checked windows and the 4 fastest
    chk = pilot.read_json("check_512.json")["windows"]
    fixed = {w["clip_id"]: w["kind"] for w in chk}
    return chosen, sets, fixed


def draw(path, rid, sr, x, spec_win, oct_win, env_win, w0, title):
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    seg = x[int(w0 * sr):int((w0 + pd.WINDOW_S) * sr)].astype(np.float64)
    ff, tt, S = spectrogram(seg, fs=sr, nperseg=max(256, int(sr / 250)), noverlap=int(sr / 500))
    present = [b for b in range(len(BANDS)) if not np.isnan(oct_win[b]).all()]
    amp = 10 ** (oct_win.astype(np.float32) / 20)
    env_amp = env_win.astype(np.float32)
    # the 200 ms zoom starts 50 ms before the loudest moment of the summed bands
    tot = np.nansum(10 ** (oct_win.astype(np.float32) / 10), axis=0)
    z = int(0.2 * pd.ENV_SR)
    i0 = int(np.clip(np.argmax(tot[:len(tot) - z]) - 0.05 * pd.ENV_SR, 0, len(tot) - z))
    rows = 2 + len(present) + 1
    fig, ax = plt.subplots(rows, 1, figsize=(11, 2.0 * rows),
                           gridspec_kw={"height_ratios": [3, 1.3] + [1] * (len(present) + 1)})
    db = 10 * np.log10(S + 1e-20)
    ax[0].imshow(db, origin="lower", aspect="auto", cmap="magma", extent=[0, pd.WINDOW_S, 0, sr / 2000],
                 vmin=np.percentile(db, 20), vmax=db.max())
    ax[0].set_ylabel("kHz")
    ax[0].set_yticks(np.arange(0, sr / 2000 + 1, 10 if sr <= 96000 else 20))
    ax[0].grid(axis="y", color="w", lw=0.3, alpha=0.5)
    ax[0].set_title(title, fontsize=9)
    t = np.arange(pd.ENV_LEN) / pd.ENV_SR
    for b in present:
        ax[1].plot(t, amp[b] / max(amp[b].max(), 1e-12) + b, lw=0.3)
    ax[1].set_yticks(present, [f"{BANDS[b][0] // 1000}-{BANDS[b][1] // 1000}" for b in present], fontsize=6)
    ax[1].axvspan(t[i0], t[i0 + z - 1], color="grey", alpha=0.2)
    ax[1].set_title("each octave band over the 5 s (kHz), own scale; grey = zoom", fontsize=8)
    tz = 1000 * t[i0:i0 + z]
    for j, b in enumerate(present + ["env"]):
        a = ax[2 + j]
        y = env_amp[i0:i0 + z] if b == "env" else amp[b][i0:i0 + z]
        a.plot(tz, y, lw=0.7)
        lab = "stored 44.1 kHz env (>2 kHz)" if b == "env" else f"{BANDS[b][0] // 1000}-{BANDS[b][1] // 1000} kHz"
        a.text(0.005, 0.85, lab, transform=a.transAxes, fontsize=7)
        a.set_xticks(np.arange(tz[0] // 10 * 10, tz[-1], 10), minor=True)
        a.grid(which="minor", lw=0.3)
        a.set_yticks([])
    ax[-1].set_xlabel("ms (grid 10 ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def stream(args):
    import matplotlib
    matplotlib.use("Agg")
    from concurrent.futures import ThreadPoolExecutor
    recs = pilot.records()
    rows = pilot.clips(WH, recs)
    old = pilot.Shards(pilot.run_paths(WH)[0])
    by_rec = defaultdict(list)
    for c in rows:
        by_rec[c["recording_id"]].append(c)
    chosen, sets, fixed = check_files(recs)
    want_img = defaultdict(set)
    for k, cid in chosen.items():
        want_img[k].add(cid)
    for cid in fixed:
        want_img[cid.rsplit("_", 1)[0]].add(cid)
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    spec = pd.Spec(WH, {512: 128, 256: 64}[WH])
    log = pilot.PILOT / "repr_stream.json"
    res = json.loads(log.read_text()) if log.exists() else {}
    ids = [k for k in sorted(by_rec) if "error" in res.get(k, {"error": 1})]
    print(f"{len(by_rec)} recordings, {len(ids)} to do", flush=True)

    def one(k):
        r = recs[k]
        for attempt in (1, 2):
            try:
                t0 = time.time()
                a, x, sr = decode_dual(r["audio_url"])
                t_net = time.time() - t0
                pd.check_length(a, r["duration_s"])
                if abs(len(x) / sr - len(a) / pd.SR) > 0.05:
                    raise pd.Failure("length_mismatch", f"native {len(x) / sr:.2f} s")
                c0 = time.process_time(); w0 = time.perf_counter()
                specs, envs, bg, _ = pd.features(a, spec)
                specs, envs = specs.astype(np.float16), envs.astype(np.float16)
                t_base = time.perf_counter() - w0
                w1 = time.perf_counter()
                oct_ = octave_envelopes(x, sr, len(specs))
                nb = band_profile(x.astype(np.float64), sr)
                u8 = [quantize(s) for s in specs]
                t_extra = time.perf_counter() - w1
                # C1: same 44.1 kHz output as the stored pilot run
                cs = sorted(by_rec[k], key=lambda c: c["index"])
                d = [np.abs(specs[i].astype(np.float32) - old.spec(c)) for i, c in enumerate(cs)]
                c1 = {"n_old": len(cs), "n_new": len(specs),
                      "p999_abs_db": float(np.percentile(np.concatenate([v.ravel() for v in d]), 99.9))
                      if len(cs) == len(specs) else None,
                      "env_max_abs": float(max(np.abs(envs[i].astype(np.float32) - old.env(c)).max()
                                               for i, c in enumerate(cs))) if len(cs) == len(specs) else None,
                      "bg_max_abs": float(np.abs(bg.astype(np.float32) - old.bg(cs[0])).max())}
                np.save(OUT / f"{k}_oct.npy", oct_)
                np.save(OUT / f"{k}_nb.npy", nb)
                np.save(OUT / f"{k}_u8.npy", np.stack([u for u, _ in u8]))
                for cid in want_img[k]:
                    i = int(cid.rsplit("_", 1)[1])
                    if i < len(specs):
                        draw(IMG / f"{cid}.png", k, sr, x, specs[i], oct_[i], envs[i], i * pd.WINDOW_S,
                             f"{cid}  native {sr} Hz, window {i * pd.WINDOW_S}-{(i + 1) * pd.WINDOW_S} s")
                return k, {"native_sr": sr, "secs": round(len(x) / sr, 2), "net_s": round(t_net, 2),
                           "base_s": round(t_base, 3), "extra_s": round(t_extra, 3),
                           "u8_out_of_range": sum(o for _, o in u8), "c1": c1, "attempts": attempt}
            except pd.Failure as f:
                err = {"error": f"{f.reason}: {f}"[:200], "attempts": attempt}
            except Exception as e:
                err = {"error": repr(e)[:200], "attempts": attempt}
        return k, err

    t_all = time.time()
    lock = threading.Lock()
    with ThreadPoolExecutor(pd.WORKERS) as ex:
        for n, (k, r) in enumerate(ex.map(one, ids), 1):
            with lock:
                res[k] = r
                log.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
            print(n, k, {kk: r[kk] for kk in r if kk != "c1"}, flush=True)
    res_meta = {"wall_s": round(time.time() - t_all, 1), "n": len(ids)}
    (OUT / "stream_meta.json").write_text(json.dumps(res_meta) + "\n")
    print("done", res_meta, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stream", "checks", "files"])
    ap.add_argument("--reads", help="checks: blind-read csv (default data/pilot/repr_reads.csv)")
    args = ap.parse_args()
    if args.cmd == "files":
        chosen, sets, fixed = check_files(pilot.records())
        print(len(chosen), {k: len(v) for k, v in sets.items()}, len(fixed))
        return
    {"stream": stream, "checks": checks}[args.cmd](args)


# ---------- checks ----------

def rule_rate(env, fs):
    """Pulse rule (a) at any envelope rate: the shortest lag that is a local autocorrelation
    peak with r >= 0.2 and >= half the largest peak, lags 2-500 ms."""
    ac = pilot.autocorr(np.asarray(env, dtype=np.float64))
    pk = pilot.local_peaks(ac, int(0.002 * fs), int(0.5 * fs) + 1)
    if not len(pk):
        return None
    top = ac[pk].max()
    ok = pk[(ac[pk] >= 0.2) & (ac[pk] >= 0.5 * top)]
    return float(fs / ok[0]) if len(ok) else None


def top_r(env, fs):
    """Modulation-peak prominence: the largest autocorrelation peak at 2-500 ms lags."""
    ac = pilot.autocorr(np.asarray(env, dtype=np.float64))
    pk = pilot.local_peaks(ac, int(0.002 * fs), int(0.5 * fs) + 1)
    return float(ac[pk].max()) if len(pk) else 0.0


def spanned(lo_hz, hi_hz):
    return [b for b, (a, z) in enumerate(BANDS) if a < hi_hz and z > lo_hz]


def band_amp(oct_win, bands, half=False):
    """Amplitude envelope of the summed linear power of some octave bands."""
    p = np.nansum(10 ** (oct_win[bands].astype(np.float64) / 10), axis=0) if bands else np.zeros(oct_win.shape[1])
    fs = pd.ENV_SR
    if half:
        p, fs = np.maximum(resample_poly(p, 1, 2), OCT_EPS), fs // 2
    return np.sqrt(np.maximum(p, OCT_EPS)), fs


def find_band(nb, sr):
    """Training-time band finder on the 1 kHz profile: (lo_hz, hi_hz, pick_hz, flags)."""
    f, mdb, sc = nb
    ok = mdb >= mdb.max() - 30
    s = np.where(ok, sc, 0)
    i = int(np.argmax(s))
    if s[i] < 0.2:
        return None, None, None, {"none"}
    half = int(np.argmin(np.abs(f - f[i] / 2)))
    if abs(f[half] - f[i] / 2) <= 1000 and s[half] >= 0.8 * s[i] and mdb[half] >= mdb[i] - 10:
        i = half
    keep = (s >= 0.7 * s[i]) & (mdb >= mdb[i] - 12)
    a = z = i
    while a > 0 and keep[a - 1]:
        a -= 1
    while z < len(f) - 1 and keep[z + 1]:
        z += 1
    lo, hi = float(f[a]) - 500, float(f[z]) + 500
    flags = set()
    if hi / max(lo, 1) >= 3:
        flags.add("broadband")
    if hi >= min(sr / 2, NB_MAX_HZ) - 1000:
        flags.add("truncated")
    out = [j for j in range(len(f)) if (j < a - 2 or j > z + 2) and s[j] >= 0.8 * s[i]]
    if any(abs(f[j] / f[i] - round(f[j] / f[i])) > 0.1 for j in out):
        flags.add("two_sources")
    return lo, hi, float(f[i]), flags


def mod_spectrum(env, fs, n=24):
    """Normalised log modulation spectrum on 24 log-spaced bins from 1 to 500 Hz."""
    e = np.asarray(env, dtype=np.float64)
    m = np.abs(np.fft.rfft(e - e.mean()))
    fr = np.fft.rfftfreq(len(e), 1 / fs)
    edges = np.geomspace(1, min(500, fs / 2), n + 1)
    v = np.array([m[(fr >= a) & (fr < b)].mean() if ((fr >= a) & (fr < b)).any() else 0
                  for a, b in zip(edges[:-1], edges[1:])])
    return np.log(v / max(v.sum(), 1e-30) + 1e-6)


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def logreg_fit(X, y, lam=1.0, iters=50):
    w = np.zeros(X.shape[1] + 1)
    A = np.hstack([X, np.ones((len(X), 1))])
    R = lam * np.eye(A.shape[1])
    R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + R @ w
        H = A.T @ (A * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, g)
    return w


def leave_recordist_out(X, y, groups):
    X = np.asarray(X, float)
    pred = np.zeros(len(y))
    for g in sorted(set(groups)):
        te = np.array([x == g for x in groups])
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-9
        w = logreg_fit((X[~te] - mu) / sd, y[~te].astype(float))
        pred[te] = np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))]) @ w
    return auc(pred, y)


def read_reads(path):
    out = {}
    for r in csv.DictReader(open(path)):
        def num(k):
            return float(r[k]) if r[k].strip() else None
        out[r["clip_id"]] = {"lo": num("band_lo_khz"), "hi": num("band_hi_khz"), "pulse": num("pulse_hz"),
                             "flags": {k for k in ("broadband", "two_sources", "truncated", "no_song")
                                       if r[k].strip() == "1"}}
    return out


def wnum(clip_id):
    """Window number within its recording (clips.csv "index" is the row in the shard)."""
    return int(clip_id.rsplit("_", 1)[1])


def match(rate, ref):
    if ref is None:
        return rate is None
    return rate is not None and abs(rate - ref) <= 0.1 * ref


def checks(args):
    recs = pilot.records()
    wts = pilot.family_weights(recs)
    rows = pilot.add_excess(pilot.clips(WH, recs), WH)
    by_id = {c["clip_id"]: c for c in rows}
    by_rec = defaultdict(list)
    for c in rows:
        by_rec[c["recording_id"]].append(c)
    old = pilot.Shards(pilot.run_paths(WH)[0])
    st = json.loads((pilot.PILOT / "repr_stream.json").read_text())
    reads = read_reads(Path(args.reads) if args.reads else pilot.PILOT / "repr_reads.csv")
    chosen, sets, fixed = check_files(recs)
    rule = pilot.read_json(f"rule_{WH}.json")
    theta = rule["theta_db"]
    band2k = np.fft.rfftfreq(WH, 1 / pd.SR) >= pd.BAND_HZ
    oct_ = {k: np.load(OUT / f"{k}_oct.npy", mmap_mode="r") for k in by_rec if "native_sr" in st.get(k, {})}
    nbs = {k: np.load(OUT / f"{k}_nb.npy") for k in oct_}
    srs = {k: st[k]["native_sr"] for k in oct_}
    win = lambda cid: oct_[by_id[cid]["recording_id"]][wnum(cid)]  # noqa: E731
    res = {"n_streamed": len(oct_), "errors": {k: v["error"] for k, v in st.items() if "error" in v}}

    # C1: 44.1 kHz output unchanged
    c1 = [v["c1"] for k, v in st.items() if "c1" in v and k not in SOURCE_CHANGED]
    res["C1"] = {"recordings": len(c1),
                 "window_count_mismatch": sum(x["n_old"] != x["n_new"] for x in c1),
                 "max_p999_abs_db": max((x["p999_abs_db"] or 0) for x in c1),
                 "max_env_abs": max((x["env_max_abs"] or 0) for x in c1),
                 "max_bg_abs": max(x["bg_max_abs"] for x in c1)}
    res["C1"]["pass"] = (res["C1"]["window_count_mismatch"] == 0 and res["C1"]["max_p999_abs_db"] <= 0.1
                         and len(c1) == len(by_rec) - len(SOURCE_CHANGED))
    res["C1"]["source_changed"] = sorted(SOURCE_CHANGED)

    # C2: cost
    ok = [v for v in st.values() if "extra_s" in v]
    mp = OUT / "stream_meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {"wall_s": float("nan"), "n": 1}
    extra = float(np.mean([v["extra_s"] for v in ok]))
    res["C2"] = {"extra_s_per_recording": extra, "base_s_per_recording": float(np.mean([v["base_s"] for v in ok])),
                 "projected_extra_hours": extra * 13_397 / pd.WORKERS / 3600,
                 "stream_wall_s_per_recording": meta["wall_s"] / max(meta["n"], 1),
                 "step5_wall_s_per_recording": 12.6}

    # C4 + S2: pulses kept, on the 20 hand-checked windows and the ultrasound files
    def c4(cids):
        out = []
        for cid in cids:
            rd = reads.get(cid)
            if rd is None or cid not in by_id or by_id[cid]["recording_id"] not in oct_:
                continue
            ref = None if "no_song" in rd["flags"] else rd["pulse"]
            bands = spanned(1000 * rd["lo"], 1000 * rd["hi"]) if rd["lo"] is not None else \
                [b for b in range(len(BANDS)) if not np.isnan(win(cid)[b]).all()]
            r_env = rule_rate(old.env(by_id[cid]), pd.ENV_SR)
            a, fs = band_amp(win(cid), bands)
            a1, fs1 = band_amp(win(cid), bands, half=True)
            r_oct, r_half = rule_rate(a, fs), rule_rate(a1, fs1)
            out.append({"clip_id": cid, "blind_hz": ref, "env_hz": r_env, "oct_hz": r_oct, "oct_1k_hz": r_half,
                        "env_ok": match(r_env, ref), "oct_ok": match(r_oct, ref), "oct_1k_ok": match(r_half, ref)})
        return out
    five6 = [cid for cid, kind in fixed.items() if kind == "check"]
    t20 = c4(five6)
    ultra = c4([chosen[k] for k in sets["ultrasound"] if k in chosen])
    cnt = lambda t, k: sum(x[k] for x in t)  # noqa: E731
    res["C4"] = {"windows": t20, "n": len(t20), "env_matches": cnt(t20, "env_ok"), "oct_matches": cnt(t20, "oct_ok"),
                 "ultrasound": {"windows": ultra, "n": len(ultra), "env_matches": cnt(ultra, "env_ok"),
                                "oct_matches": cnt(ultra, "oct_ok")}}
    res["C4"]["pass"] = res["C4"]["oct_matches"] >= res["C4"]["env_matches"]
    res["S2"] = {"oct_2k_matches": res["C4"]["oct_matches"], "oct_1k_matches": cnt(t20, "oct_1k_ok"),
                 "ultrasound_2k": res["C4"]["ultrasound"]["oct_matches"], "ultrasound_1k": cnt(ultra, "oct_1k_ok"),
                 "n": len(t20), "n_ultrasound": len(ultra)}

    # C3: training-time band finder against the blind reads
    c3 = {}
    for k, cid in chosen.items():
        rd = reads.get(cid)
        if rd is None or k not in nbs:
            continue
        lo, hi, pick, flags = find_band(nbs[k], srs[k])
        if "no_song" in rd["flags"]:
            verdict = "flagged_right" if "none" in flags else "wrong"
        elif pick is not None and 1000 * rd["lo"] - 1000 <= pick <= 1000 * rd["hi"] + 1000 and \
                flags == rd["flags"] - {"no_song"}:
            verdict = "flagged_right" if flags else "right"
        else:
            verdict = "wrong"
        c3[k] = {"clip_id": cid, "finder": [lo, hi, pick, sorted(flags)],
                 "blind": [rd["lo"], rd["hi"], sorted(rd["flags"])], "verdict": verdict}

    def tally(keys):
        keys = [k for k in keys if k in c3]
        fam_n = defaultdict(int)
        for k in keys:
            fam_n[recs[k]["family"]] += 1
        w = {k: wts[recs[k]["family"]] / fam_n[recs[k]["family"]] for k in keys}
        tot = sum(w.values()) or 1
        return {"n": len(keys), **{v: sum(c3[k]["verdict"] == v for k in keys) for v in ("right", "flagged_right", "wrong")},
                "weighted": {v: sum(w[k] for k in keys if c3[k]["verdict"] == v) / tot
                             for v in ("right", "flagged_right", "wrong")}}
    res["C3"] = {"random": tally(sets["random"]), "ultrasound": tally(sets["ultrasound"]),
                 "continuous": tally(sets["continuous"]), "per_recording": c3}

    # C5: leak of the native rate, leave-recordist-out
    song = {c["clip_id"] for c in pilot.song_windows(WH, recs)}
    keys = sorted(k for k in oct_ if any(c["clip_id"] in song for c in by_rec[k]))
    f_hz = np.fft.rfftfreq(WH, 1 / pd.SR)
    feats = defaultdict(list)
    for k in keys:
        sw = [c for c in by_rec[k] if c["clip_id"] in song]
        ms = np.mean([old.spec(c).mean(axis=1) for c in sw], axis=0)
        feats["spec_2_19k"].append(ms[(f_hz >= 2000) & (f_hz <= 19000)])
        feats["spec_2_22k"].append(ms[f_hz >= 2000])
        lo, hi, _, _ = find_band(nbs[k], srs[k])
        fb = spanned(lo, hi) if lo is not None else [1, 2, 3]
        feats["mod_finder_band"].append(np.mean([mod_spectrum(*band_amp(oct_[k][wnum(c["clip_id"])], fb)) for c in sw], axis=0))
        feats["mod_2_16k"].append(np.concatenate([np.mean([mod_spectrum(*band_amp(oct_[k][wnum(c["clip_id"])], [b])) for c in sw],
                                                          axis=0) for b in (1, 2, 3)]))
        feats["family_only"].append([recs[k]["family"] == f for f in pilot.FAMILIES])
    y = np.array([srs[k] > 48000 for k in keys])
    groups = [recs[k]["recordist"] for k in keys]
    res["C5"] = {"n": len(keys), "n_high_rate": int(y.sum()), "n_recordists": len(set(groups)),
                 "auc": {name: leave_recordist_out(X, y, groups) for name, X in feats.items()}}

    # C6: song vs no-song separation
    lab = pilot.final_labels(recs)
    sc_env, sc_fb, yl = [], [], []
    for cid, (_, is_song) in lab.items():
        c = by_id.get(cid)
        if c is None or c["recording_id"] not in oct_:
            continue
        k = c["recording_id"]
        lo, hi, _, _ = find_band(nbs[k], srs[k])
        fb = spanned(lo, hi) if lo is not None else [1, 2, 3]
        sc_env.append(top_r(old.env(c), pd.ENV_SR))
        sc_fb.append(top_r(*band_amp(oct_[k][wnum(c["clip_id"])], fb)))
        yl.append(is_song)
    res["C6"] = {"n_song": int(sum(yl)), "n_no_song": int(len(yl) - sum(yl)),
                 "auc_stored_env": auc(sc_env, yl), "auc_finder_band": auc(sc_fb, yl)}

    # S1: uint8 spectrograms
    flips, dmax = 0, 0.0
    for k in oct_:
        if k in SOURCE_CHANGED:
            continue
        u = np.load(OUT / f"{k}_u8.npy", mmap_mode="r")
        for c in by_rec[k]:
            s0 = old.spec(c)
            s1 = dequantize(u[wnum(c["clip_id"])])
            dmax = max(dmax, float(np.abs(s1 - s0).max()))
            e1 = pilot.excess_p99(s1, old.bg(c), band2k)
            flips += (c["excess"] >= theta) != (e1 >= theta)
    rate_rec = pilot.read_json(f"rates_{WH}.json")["per_recording"]
    depth = []
    for cid, kind in fixed.items():
        c = by_id.get(cid)
        if c is None or c["recording_id"] not in oct_:
            continue
        rate = rate_rec.get(c["recording_id"]) if kind == "fast" else (reads.get(cid) or {}).get("pulse")
        if not rate:
            continue
        s0 = old.spec(c)
        s1 = dequantize(np.load(OUT / f"{c['recording_id']}_u8.npy", mmap_mode="r")[wnum(cid)])
        carrier = float(f_hz[band2k][np.argmax((10 ** (s0[band2k] / 10)).mean(axis=1))])
        fr = pd.SR / 64
        d0 = pilot.pulse_depth(pilot.band_trace(s0, carrier, WH), fr, rate)
        d1 = pilot.pulse_depth(pilot.band_trace(s1, carrier, WH), fr, rate)
        depth.append({"clip_id": cid, "kind": kind, "rate_hz": rate, "depth_f16": d0, "depth_u8": d1})
    oor = sum(v.get("u8_out_of_range", 0) for v in st.values())
    fast_d = [abs(x["depth_u8"] - x["depth_f16"]) for x in depth if x["kind"] == "fast"]
    res["S1"] = {"r3_flips": int(flips), "windows": sum(len(by_rec[k]) for k in oct_ if k not in SOURCE_CHANGED), "out_of_range_values": oor,
                 "max_abs_db": dmax, "depth": depth, "max_fast_depth_change_db": max(fast_d) if fast_d else None,
                 "max_any_depth_change_db": max(abs(x["depth_u8"] - x["depth_f16"]) for x in depth) if depth else None}
    res["S1"]["pass"] = flips == 0 and oor == 0 and bool(fast_d) and max(fast_d) <= 0.5

    n_win = 96_161
    spec_f16 = n_win * pd.Spec(WH, 64).f * pd.Spec(WH, 64).t * 2 / 1e9
    res["storage_gb"] = {"spec_float16": spec_f16, "spec_uint8": spec_f16 / 2,
                         "octave_bands": n_win * len(BANDS) * pd.ENV_LEN * 2 / 1e9,
                         "env": n_win * pd.ENV_LEN * 2 / 1e9}
    pilot.write_json("repr.json", res)
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, {a: b for a, b in v.items() if a not in ("windows", "per_recording", "depth")})
        else:
            print(k, v)


if __name__ == "__main__":
    main()
