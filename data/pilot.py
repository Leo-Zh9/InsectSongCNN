"""Step 5 pilot: settle the spectrogram settings on 200 recordings before the full run.

The pilot never reads a temperature. Its recordings are development data: their
whole leak groups are left out of every scored test list (data/pilot/excluded.csv).
Run from the repo root, in this order:

    uv run python data/pilot.py sample                 # pick the 200 recordings
    (prepare_data.py on data/pilot/ids.txt, see PLAN_5_7.md 5.2)
    uv run --with matplotlib python data/pilot.py label   # song-label images
    uv run python data/pilot.py rule                   # fit the song rule to the labels
    uv run python data/pilot.py rates                  # pulse rates
    uv run --with matplotlib python data/pilot.py check   # hand-check images
    uv run python data/pilot.py bg                     # background estimators
    uv run --with matplotlib python data/pilot.py native  # ultrasound at native rate
    uv run python data/pilot.py time                   # training speed and budget
"""
import argparse
import csv
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import prepare_data as pd  # noqa: E402

PILOT = HERE / "pilot"
CACHE = HERE / ".cache"
LABEL_DIR = CACHE / "pilot_labels"
QUOTA = {"Tettigoniidae": 114, "Acrididae": 26, "Gryllidae": 20,
         "Trigonidiidae": 20, "Gryllotalpidae": 20}
FAMILIES = list(QUOTA)
MAX_GROUP = 5        # sample only from small leak groups, so few test recordings are lost
PER_GROUP = 2
MP3 = "audio/mpeg"
SILENT = 0.5         # windows at least this digitally silent are never song
THETAS = np.arange(0, 60.01, 0.5)


# ---------- shared ----------

def load():
    """Eligible rows with their leak group; temperature removed on load."""
    import create_splits as cs
    rows = cs.load_rows()
    for r in rows:
        del r["temperature_c"]
    groups = cs.leak_groups(rows)
    for r in rows:
        r["group"] = groups[r["recording_id"]]
    return rows


def records():
    """recording_id -> eligible record, without the temperature."""
    with open(pd.RECORDS, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["eligible"] == "True"]
    for r in rows:
        del r["temperature_c"]
    return {r["recording_id"]: r for r in rows}


def family_weights(recs):
    """Each family's share of eligible WAVs."""
    n = defaultdict(int)
    for r in recs.values():
        if r["audio_format"] != MP3:
            n[r["family"]] += 1
    total = sum(n[f] for f in FAMILIES)
    return {f: n[f] / total for f in FAMILIES}


def run_paths(wh):
    return CACHE / f"pilot_{wh}", PILOT / f"clips_{wh}.csv"


def chosen_wh():
    p = PILOT / "wh.json"
    return json.loads(p.read_text())["wh"] if p.exists() else 512


def clips(wh, recs):
    _, path = run_paths(wh)
    rows = pd.read_csv(path)
    for r in rows:
        r["family"] = recs[r["recording_id"]]["family"]
        for k in ("p5_db", "med_db", "p95_db", "digital_silence_frac"):
            r[k] = float(r[k])
        r["shard"], r["index"], r["bg_index"] = int(r["shard"]), int(r["index"]), int(r["bg_index"])
        r["spread"] = r["p95_db"] - r["p5_db"]
    lowest = defaultdict(lambda: np.inf)
    for r in rows:
        lowest[r["recording_id"]] = min(lowest[r["recording_id"]], r["p5_db"])
    for r in rows:
        r["over_low"] = r["p95_db"] - lowest[r["recording_id"]]
    return rows


class Shards:
    def __init__(self, out):
        self.out, self.cache = out, {}

    def get(self, kind, k):
        if (kind, k) not in self.cache:
            self.cache[(kind, k)] = np.load(self.out / f"{kind}_{k:05d}.npy", mmap_mode="r")
        return self.cache[(kind, k)]

    def spec(self, c):
        return np.asarray(self.get("spec", c["shard"])[c["index"]], dtype=np.float32)

    def env(self, c):
        return np.asarray(self.get("env", c["shard"])[c["index"]], dtype=np.float64)

    def bg(self, c):
        return np.asarray(self.get("bg", c["shard"])[c["bg_index"]], dtype=np.float32)


def write_json(name, obj):
    (PILOT / name).write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def read_json(name):
    return json.loads((PILOT / name).read_text())


def wquantile(values, weights, q):
    o = np.argsort(values)
    v, w = np.asarray(values)[o], np.asarray(weights)[o]
    cw = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(cw, q)])


# ---------- 5.1 sample ----------

def sample(args):
    rows = load()
    by_id = {r["recording_id"]: r for r in rows}
    members = defaultdict(list)
    for r in rows:
        members[r["group"]].append(r["recording_id"])
    rng = random.Random(0)
    pilot = []
    for fam, quota in QUOTA.items():
        fam_groups = sorted({r["group"] for r in rows if r["family"] == fam and r["audio_format"] != MP3})
        small = [g for g in fam_groups if len(members[g]) <= MAX_GROUP]
        rng.shuffle(small)
        # A family short of small groups tops up from its smallest larger ones.
        big = sorted((g for g in fam_groups if len(members[g]) > MAX_GROUP), key=lambda g: (len(members[g]), g))
        fam_groups = small + big
        got = []
        for g in fam_groups:
            if len(got) == quota:
                break
            cand = sorted(i for i in members[g] if by_id[i]["family"] == fam
                          and by_id[i]["audio_format"] != MP3 and i not in pilot)
            got += rng.sample(cand, min(PER_GROUP, len(cand), quota - len(got)))
        if len(got) < quota:
            sys.exit(f"{fam}: only {len(got)} of {quota}")
        pilot += got
    PILOT.mkdir(exist_ok=True)
    (PILOT / "ids.txt").write_text("".join(i + "\n" for i in pilot))
    pilot_groups = {by_id[i]["group"] for i in pilot}
    excluded = sorted(i for g in pilot_groups for i in members[g])
    with open(PILOT / "excluded.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "pilot"])
        for i in excluded:
            w.writerow([i, i in set(pilot)])
    print(f"pilot: {len(pilot)} recordings from {len(pilot_groups)} leak groups; "
          f"{len(excluded)} recordings leave every test list")


# ---------- 5.3 label ----------

def draw_window(ax, spec_db, title, vmin=-100, vmax=0):
    ax.imshow(spec_db, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
              extent=[0, pd.WINDOW_S, 0, pd.SR / 2000])
    ax.set_ylabel("kHz")
    ax.set_title(title, fontsize=9)


def label(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = records()
    rows = clips(512, recs)
    out, _ = run_paths(512)
    sh = Shards(out)
    picked = []
    for fam in FAMILIES:
        pool = sorted((r for r in rows if r["family"] == fam), key=lambda r: (r["spread"], r["clip_id"]))
        spreads = np.array([r["spread"] for r in pool])
        per_rec = defaultdict(int)
        taken = set()
        for q in range(5, 100, 10):
            target = np.percentile(spreads, q)
            for j in np.argsort(np.abs(spreads - target), kind="stable"):
                r = pool[j]
                if r["clip_id"] not in taken and per_rec[r["recording_id"]] < 2:
                    taken.add(r["clip_id"])
                    per_rec[r["recording_id"]] += 1
                    picked.append((r, q))
                    break
    random.Random(0).shuffle(picked)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    table = []
    for n, (r, q) in enumerate(picked, 1):
        s = sh.spec(r)
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        draw_window(axes[0], s, f"item {n}: spectrogram (dB)")
        draw_window(axes[1], s - sh.bg(r)[:, None], "minus the recording's background (dB)", vmin=-10, vmax=40)
        axes[1].set_xlabel("seconds into the window")
        fig.tight_layout()
        fig.savefig(LABEL_DIR / f"{n:02d}.png", dpi=90)
        plt.close(fig)
        start = int(r["start_s"])
        table.append({"item": n, "clip_id": r["clip_id"], "recording_id": r["recording_id"],
                      "family": r["family"], "spread_pct": q, "start": f"{start // 60}:{start % 60:02d}",
                      "agent": "", "above15": "", "leo": "", "final": ""})
    with open(PILOT / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"{len(table)} images in {LABEL_DIR}; labels.csv written with empty labels")


def final_labels(recs):
    """clip_id -> (family, True/False) for labels settled as song or no song."""
    out = {}
    with open(PILOT / "labels.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["final"] in ("song", "no"):
                out[r["clip_id"]] = (r["family"], r["final"] == "song")
    return out


# ---------- 5.4 rule ----------

def excess_p99(spec_db, bg_db, band):
    """R3 statistic: per frame, the loudest bin above 2 kHz relative to the recording's
    background, smoothed over 3 frames; then the 99th percentile over the window. A short
    syllable fills only a few percent of a window, so a 95th percentile can miss it."""
    ex = (spec_db.astype(np.float64) - bg_db.astype(np.float64)[:, None])[band].max(axis=0)
    return float(np.percentile(np.convolve(ex, np.ones(3) / 3, "same"), 99))


def add_excess(rows, wh):
    sh = Shards(run_paths(wh)[0])
    band = np.fft.rfftfreq(wh, 1 / pd.SR) >= pd.BAND_HZ
    for r in rows:
        r["excess"] = excess_p99(sh.spec(r), sh.bg(r), band)
    return rows


RULE_KEY = {"R1": "spread", "R2": "over_low", "R3": "excess"}


def predict(rows, rule, theta):
    key = RULE_KEY[rule]
    return np.array([r[key] >= theta and r["digital_silence_frac"] < SILENT for r in rows])


def fit(rows, y, w):
    """Best (rule, theta) by weighted balanced accuracy; ties to R1, then the middle theta."""
    best = None
    for rule in ("R1", "R2", "R3"):
        scores = []
        for th in THETAS:
            p = predict(rows, rule, th)
            tpr = (w * (p & y)).sum() / max((w * y).sum(), 1e-12)
            tnr = (w * (~p & ~y)).sum() / max((w * ~y).sum(), 1e-12)
            scores.append((tpr + tnr) / 2)
        scores = np.round(scores, 9)
        top = scores.max()
        if best is None or top > best[0]:
            tied = THETAS[scores == top]
            best = (top, rule, float(tied[len(tied) // 2]))
    return best[1], best[2], float(best[0])


def rule(args):
    recs = records()
    wts = family_weights(recs)
    wh = args.wh or chosen_wh()
    rows_all = {r["clip_id"]: r for r in add_excess(clips(wh, recs), wh)}
    lab = final_labels(recs)
    ids = sorted(lab)
    rows = [rows_all[i] for i in ids]
    y = np.array([lab[i][1] for i in ids])
    fams = [lab[i][0] for i in ids]
    n_fam = defaultdict(int)
    for f in fams:
        n_fam[f] += 1
    w = np.array([wts[f] / n_fam[f] for f in fams])
    r_name, theta, bacc = fit(rows, y, w)
    loo = np.zeros(len(ids), bool)
    for i in range(len(ids)):
        keep = np.arange(len(ids)) != i
        rn, th, _ = fit([rows[j] for j in np.flatnonzero(keep)], y[keep], w[keep])
        loo[i] = predict([rows[i]], rn, th)[0]
    correct = loo == y
    by_fam = {}
    for f in FAMILIES:
        m = np.array([x == f for x in fams])
        bgm = m & ~loo
        by_fam[f] = {"n": int(m.sum()), "song": int((m & y).sum()),
                     "loo_agreement": float(correct[m].mean()) if m.any() else None,
                     "loo_bg_precision": float((~y[bgm]).mean()) if bgm.any() else None,
                     "n_rule_bg": int(bgm.sum())}
    all_rows = list(rows_all.values())
    pred = predict(all_rows, r_name, theta)
    song_frac = {}
    for f in FAMILIES:
        m = np.array([r["family"] == f for r in all_rows])
        song_frac[f] = float(pred[m].mean())
    out = {"wh": wh, "rule": r_name, "theta_db": theta, "fit_balanced_accuracy": bacc,
           "loo_agreement_weighted": float((w * correct).sum() / w.sum()),
           "by_family": by_fam, "song_fraction_by_family": song_frac,
           "n_labels": len(ids)}
    out["accept"] = out["loo_agreement_weighted"] >= 0.85 and all(
        v["loo_agreement"] is None or v["loo_agreement"] >= 0.7 for v in by_fam.values())
    write_json(f"rule_{wh}.json", out)
    print(json.dumps(out, indent=1))


def song_windows(wh, recs):
    r = read_json(f"rule_{wh}.json")
    rows = add_excess(clips(wh, recs), wh)
    return [c for c, p in zip(rows, predict(rows, r["rule"], r["theta_db"])) if p]


# ---------- 5.5 rates ----------

LAG_MIN, LAG_MAX = int(0.002 * pd.ENV_SR), int(0.5 * pd.ENV_SR)


def autocorr(env):
    e = env - env.mean()
    n = len(e)
    spec = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    return ac / ac[0] if ac[0] > 0 else np.zeros(n)


def local_peaks(ac, lo, hi):
    k = np.arange(max(lo, 1), min(hi, len(ac) - 1))
    return k[(ac[k] > ac[k - 1]) & (ac[k] >= ac[k + 1])]


def pulse_rate(env):
    """5.5: the shortest lag that is a local peak with r >= 0.2 and >= half the largest peak."""
    ac = autocorr(env)
    pk = local_peaks(ac, LAG_MIN, LAG_MAX + 1)
    if not len(pk):
        return None
    top = ac[pk].max()
    ok = pk[(ac[pk] >= 0.2) & (ac[pk] >= 0.5 * top)]
    return float(pd.ENV_SR / ok[0]) if len(ok) else None


def global_peak_rate(env):
    """5.6 (b): the largest autocorrelation peak between 2 and 300 Hz."""
    ac = autocorr(env)
    pk = local_peaks(ac, int(pd.ENV_SR / 300), LAG_MAX + 1)
    return float(pd.ENV_SR / pk[np.argmax(ac[pk])]) if len(pk) else None


def rates(args):
    recs = records()
    wts = family_weights(recs)
    wh = args.wh or chosen_wh()
    out, _ = run_paths(wh)
    sh = Shards(out)
    per_rec = defaultdict(list)
    for c in song_windows(wh, recs):
        r = pulse_rate(sh.env(c))
        if r is not None:
            per_rec[c["recording_id"]].append(r)
    rec_rate = {k: float(np.median(v)) for k, v in per_rec.items()}
    fam_n = defaultdict(int)
    for k in rec_rate:
        fam_n[recs[k]["family"]] += 1
    vals = list(rec_rate.values())
    w = [wts[recs[k]["family"]] / fam_n[recs[k]["family"]] for k in rec_rate]
    by_fam = {}
    for f in FAMILIES:
        v = sorted(x for k, x in rec_rate.items() if recs[k]["family"] == f)
        by_fam[f] = {"n": len(v), "median": float(np.median(v)) if v else None,
                     "max": max(v) if v else None}
    res = {"wh": wh, "p95_weighted_hz": wquantile(vals, w, 0.95), "by_family": by_fam,
           "per_recording": rec_rate}
    write_json(f"rates_{wh}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "per_recording"}, indent=1))


# ---------- 5.6 check ----------

def band_trace(spec_db, freq_hz, wh):
    """dB level of the 1 kHz band around freq_hz over time."""
    f = np.fft.rfftfreq(wh, 1 / pd.SR)
    m = np.abs(f - freq_hz) <= 500
    p = (10 ** (spec_db[m] / 10)).sum(axis=0)
    return 10 * np.log10(np.maximum(p, 1e-30))


def pulse_depth(trace, frame_rate, rate_hz):
    """Median peak-to-trough depth (dB) of a band trace at a pulse rate."""
    from scipy.signal import find_peaks
    period = frame_rate / rate_hz
    if period < 2:
        return 0.0
    peaks, _ = find_peaks(trace, distance=max(1, int(0.7 * period)))
    depths = [trace[a] - trace[a:b + 1].min() for a, b in zip(peaks[:-1], peaks[1:])]
    return float(np.median(depths)) if depths else 0.0


def check(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = records()
    wh = args.wh or chosen_wh()
    hop = {512: 128, 256: 64}[wh]
    frame_rate = pd.SR / hop
    out, _ = run_paths(wh)
    sh = Shards(out)
    rows = {r["clip_id"]: r for r in clips(wh, recs)}
    lab = final_labels(recs)
    rng = random.Random(0)
    items = []
    for f in FAMILIES:
        song = sorted(i for i, (fam, s) in lab.items() if fam == f and s)
        items += rng.sample(song, min(4, len(song)))
    rate_rec = read_json(f"rates_{wh}.json")["per_recording"]
    # The 4 song recordings with the fastest pulse rates also get the depth test.
    fastest = sorted(rate_rec, key=lambda k: -rate_rec[k])[:4]
    song_by_rec = defaultdict(list)
    for c in song_windows(wh, recs):
        song_by_rec[c["recording_id"]].append(c)
    d = CACHE / f"pilot_check_{wh}"
    d.mkdir(parents=True, exist_ok=True)
    table = []
    jobs = [("check", rows[i]) for i in items] + [("fast", song_by_rec[k][0]) for k in fastest]
    for n, (kind, c) in enumerate(jobs, 1):
        env, s = sh.env(c), sh.spec(c)
        ra, rb = pulse_rate(env), global_peak_rate(env)
        if kind == "fast":
            ra = rate_rec[c["recording_id"]]
        f_hz = np.fft.rfftfreq(wh, 1 / pd.SR)
        band = f_hz >= pd.BAND_HZ
        carrier = float(f_hz[band][np.argmax((10 ** (s[band] / 10)).mean(axis=1))])
        trace = band_trace(s, carrier, wh)
        depth = pulse_depth(trace, frame_rate, ra) if ra else None
        fig, ax = plt.subplots(4, 1, figsize=(11, 10))
        t = np.arange(len(env)) / pd.ENV_SR
        ax[0].plot(t, env, lw=0.4)
        ax[0].set_title(f"{n}. {c['clip_id']} ({kind})  5.5 rate {ra and round(ra, 1)} Hz, "
                        f"global peak {rb and round(rb, 1)} Hz", fontsize=9)
        z = int(0.2 * pd.ENV_SR)
        i0 = int(np.argmax(env[:len(env) - z]) - 0.05 * pd.ENV_SR)
        i0 = max(0, min(i0, len(env) - z))
        ax[1].plot(1000 * t[i0:i0 + z], env[i0:i0 + z], lw=0.8)
        ax[1].set_xticks(np.arange(1000 * t[i0] // 10 * 10, 1000 * t[i0 + z], 10), minor=True)
        ax[1].grid(which="minor", lw=0.3)
        ax[1].set_xlabel("ms (grid 10 ms)")
        if ra:
            for k in range(1, 20):
                x = 1000 * (t[i0] + 0.05 + k / ra)
                if x < 1000 * t[i0 + z - 1]:
                    ax[1].axvline(x, color="r", lw=0.5, alpha=0.5)
        ft = np.arange(len(trace)) / frame_rate
        m = (ft >= t[i0]) & (ft <= t[i0 + z - 1])
        ax[2].plot(1000 * ft[m], trace[m], ".-", lw=0.8)
        ax[2].set_title(f"spectrogram band {carrier / 1000:.1f} kHz, frame by frame; "
                        f"pulse depth {depth and round(depth, 1)} dB", fontsize=9)
        draw_window(ax[3], s, "spectrogram")
        fig.tight_layout()
        fig.savefig(d / f"{n:02d}.png", dpi=80)
        plt.close(fig)
        table.append({"n": n, "kind": kind, "clip_id": c["clip_id"], "family": c["family"],
                      "rate_a": ra, "rate_b": rb, "carrier_hz": carrier, "depth_db": depth})
    write_json(f"check_{wh}.json", table)
    for r in table:
        print(r)


# ---------- 5.8 bg ----------

def bg(args):
    recs = records()
    wts = family_weights(recs)
    wh = args.wh or chosen_wh()
    out, _ = run_paths(wh)
    sh = Shards(out)
    rows = clips(wh, recs)
    lab = final_labels(recs)
    by_rec = defaultdict(list)
    for c in rows:
        by_rec[c["recording_id"]].append(c)
    band = np.fft.rfftfreq(wh, 1 / pd.SR) >= pd.BAND_HZ
    res = {}
    labelled = [c for c in rows if c["clip_id"] in lab]
    for name, fn in (("median", lambda a: np.median(a, axis=1)),
                     ("p10", lambda a: np.percentile(a, 10, axis=1))):
        s = {}
        for c in labelled:
            frames = np.concatenate([sh.spec(x) for x in by_rec[c["recording_id"]]], axis=1)
            live = frames.max(axis=0) > pd.FLOOR_DB
            b = fn(frames[:, live]) if live.any() else np.full(frames.shape[0], pd.FLOOR_DB)
            s[c["clip_id"]] = excess_p99(sh.spec(c), b, band)    # the song rule's own statistic
        noise = [s[c["clip_id"]] for c in labelled
                 if not lab[c["clip_id"]][1] and c["digital_silence_frac"] < SILENT]
        cut = float(np.median(noise)) + 6
        song = [c for c in labelled if lab[c["clip_id"]][1]]
        fam_n = defaultdict(int)
        for c in song:
            fam_n[c["family"]] += 1
        erased = np.array([s[c["clip_id"]] < cut for c in song])
        w = np.array([wts[c["family"]] / fam_n[c["family"]] for c in song])
        res[name] = {"cutoff_db": cut, "n_noise": len(noise), "n_song": len(song),
                     "erased_weighted": float((w * erased).sum() / w.sum()),
                     "erased_by_family": {f: [int(sum(e for e, c in zip(erased, song) if c["family"] == f)),
                                              fam_n[f]] for f in FAMILIES},
                     "s": s}
    pick = "p10" if res["p10"]["erased_weighted"] < res["median"]["erased_weighted"] else "median"
    write_json(f"bg_{wh}.json", {"choice": pick, **res})
    for k in ("median", "p10"):
        print(k, {x: y for x, y in res[k].items() if x != "s"})
    print("choice:", pick)


# ---------- 5.9 native ----------

def decode_native(url):
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-rw_timeout", str(pd.NET_TIMEOUT_S * 1_000_000),
           "-t", str(pd.MAX_S), "-i", url, "-ac", "1", "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True, timeout=pd.RECORDING_TIMEOUT_S)
    err = p.stderr.decode("utf-8", "replace")
    m = pd.STREAM_INFO.search(err)
    if p.returncode != 0 or not m:
        raise RuntimeError(err[-200:])
    return np.frombuffer(p.stdout, dtype="<f4").astype(np.float64), int(m.group(1))


def native_one(rid, url, duration_s, img_dir):
    from scipy.signal import welch, spectrogram
    import matplotlib.pyplot as plt
    x, sr = decode_native(url)
    expected = min(float(duration_s), pd.MAX_S)
    if abs(len(x) / sr - expected) > pd.LENGTH_TOLERANCE_S:
        raise RuntimeError(f"decoded {len(x) / sr:.2f} s, expected {expected:.2f} s")
    f, p = welch(x, fs=sr, nperseg=int(sr / 500))
    edges = np.arange(2000, sr / 2 + 1, 1000)
    bands = np.array([p[(f >= a) & (f < a + 1000)].sum() for a in edges[:-1]])
    main = float(edges[np.argmax(bands)])
    above = float(bands[edges[:-1] >= 22050].sum() / bands.sum()) if bands.sum() > 0 else 0.0
    ff, tt, S = spectrogram(x, fs=sr, nperseg=2048, noverlap=0)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.imshow(10 * np.log10(S + 1e-20), origin="lower", aspect="auto", cmap="magma",
              extent=[0, tt[-1], 0, sr / 2000], vmin=np.percentile(10 * np.log10(S + 1e-20), 5))
    ax.axhline(22.05, color="c", lw=0.8)
    ax.set_title(f"{rid} at {sr} Hz; strongest 1 kHz band from {main / 1000:.0f} kHz; "
                 f"{above:.0%} of power above 22.05 kHz", fontsize=9)
    ax.set_ylabel("kHz")
    fig.tight_layout()
    fig.savefig(img_dir / f"{rid}.png", dpi=70)
    plt.close(fig)
    return {"native_sr": sr, "main_band_hz": main, "share_above": above,
            "loses_main": main >= 22050, "secs": round(len(x) / sr, 2)}


def native(args):
    import matplotlib
    matplotlib.use("Agg")
    from concurrent.futures import ThreadPoolExecutor
    recs = records()
    rows = clips(512, recs)
    srs = {}
    for c in rows:
        srs[c["recording_id"]] = int(c["native_sr"])
    high = sorted(k for k, v in srs.items() if v > 48000)
    img = CACHE / "pilot_native"
    img.mkdir(parents=True, exist_ok=True)
    path = PILOT / "native.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    todo = [k for k in high if k not in res or "error" in res[k] or "secs" not in res[k]]
    print(f"{len(srs)} pilot recordings, {len(high)} above 48 kHz, {len(todo)} to do", flush=True)

    def one(k):
        try:
            return k, native_one(k, recs[k]["audio_url"], recs[k]["duration_s"], img)
        except Exception as e:
            return k, {"error": repr(e)[:200]}
    with ThreadPoolExecutor(4) as ex:
        for k, r in ex.map(one, todo):
            if "song_below_22k" in res.get(k, {}):     # keep the eye-check note
                r["song_below_22k"] = res[k]["song_below_22k"]
            res[k] = r
            print(k, r, flush=True)
            path.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")


def native_summary(recs, wts):
    res = read_json("native.json")
    overrides = {}
    p = PILOT / "native_overrides.csv"
    if p.exists():
        with open(p, newline="") as f:
            overrides = {r["recording_id"]: r["loses_main"] == "True" for r in csv.DictReader(f)}
    pilot = [l.strip() for l in (PILOT / "ids.txt").read_text().split()]
    by_fam = {}
    num = 0.0
    for f in FAMILIES:
        ids = [i for i in pilot if recs[i]["family"] == f]
        high = [i for i in ids if i in res and "error" not in res[i]]
        lose = [i for i in high if overrides.get(i, res[i]["loses_main"])]
        by_fam[f] = {"n": len(ids), "n_high": len(high), "n_lose": len(lose),
                     "share_lose": len(lose) / len(ids),
                     "mean_share_power_above": float(np.mean([res[i]["share_above"] for i in high])) if high else None}
        num += wts[f] * len(lose) / len(ids)
    return {"weighted_share_lose": num, "by_family": by_fam,
            "errors": [k for k, v in res.items() if "error" in v], "overrides": overrides}


# ---------- 5.10 time ----------

class WindowSet:
    """Song windows as (1, F, T) float32, background subtracted and standardised."""

    def __init__(self, out, items, mean, std):
        self.out, self.items, self.mean, self.std = str(out), items, mean, std
        self.maps = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch
        if self.maps is None:
            self.maps = {}
        shard, idx, bgi = self.items[i]
        for kind in ("spec", "bg"):
            if (kind, shard) not in self.maps:
                self.maps[(kind, shard)] = np.load(f"{self.out}/{kind}_{shard:05d}.npy", mmap_mode="r")
        x = self.maps[("spec", shard)][idx].astype(np.float32) - \
            self.maps[("bg", shard)][bgi].astype(np.float32)[:, None]
        x = (x - self.mean[:, None]) / self.std[:, None]
        return torch.from_numpy(x[None]), torch.tensor(np.float32(np.random.randn()))


def window_counts(recs):
    """Known window count per eligible WAV, from its listed duration."""
    return {k: int(min(float(r["duration_s"].split()[0]), pd.MAX_S) // pd.WINDOW_S)
            for k, r in recs.items() if r["audio_format"] != MP3}


def budget(ms, recs, song_frac):
    """Projected days for the 23 runs at epoch caps 30 and 20 (PLAN step 9)."""
    n_win = window_counts(recs)
    files = sorted(p.stem for p in (HERE / "splits").glob("exp*.csv"))
    extra = ["exp1_fold1", "exp2_draw0", "exp3_acrididae"]
    per_file = {}
    for name in files:
        with open(HERE / "splits" / f"{name}.csv", newline="") as f:
            sp = list(csv.DictReader(f))
        tot = {"train": [0.0, 0.0], "val": [0.0, 0.0]}
        for r in sp:
            k = r["recording_id"]
            if r["split"] in tot and k in n_win:
                sf = song_frac[recs[k]["family"]]
                tot[r["split"]][0] += n_win[k] * sf
                tot[r["split"]][1] += n_win[k] * (1 - sf)
        per_file[name] = tot
    samples = 0.0
    for name in files:
        t = per_file[name]
        song = t["train"][0] + t["val"][0] / 3
        samples += song * (3 if name in extra else 1)
    for name in extra:
        t = per_file[name]
        bgw = t["train"][1] + t["val"][1] / 3
        samples += 2 * bgw     # background-only CNN and the matched song CNN, same size
    return {f"days_{e}": ms * samples * e / 1000 / 86400 for e in (30, 20)} | {"samples_per_epoch": samples}


def time_training(args):
    import resource
    import torch
    from torch.utils.data import DataLoader
    from model.cnn import ChirpCNN, raise_open_files
    recs = records()
    wh = args.wh or chosen_wh()
    out = Path(args.out) if args.out else run_paths(wh)[0]
    clips_path = Path(args.clips) if args.clips else run_paths(wh)[1]
    rows = pd.read_csv(clips_path)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
    limit = raise_open_files()
    shards = sorted({int(r["shard"]) for r in rows})
    held = [np.load(out / f"spec_{shards[i % len(shards)]:05d}.npy", mmap_mode="r") for i in range(6000)]
    print(f"open-files limit raised to {limit}; 6,000 memmaps open", flush=True)
    del held
    if args.clips:
        items = [(int(r["shard"]), int(r["index"]), int(r["bg_index"])) for r in rows]
    else:
        song = {c["clip_id"] for c in song_windows(wh, recs)}
        items = [(int(r["shard"]), int(r["index"]), int(r["bg_index"])) for r in rows if r["clip_id"] in song]
    rng = np.random.default_rng(0)
    sample_items = [items[i] for i in rng.choice(len(items), min(500, len(items)), replace=False)]
    probe = WindowSet(out, sample_items, np.zeros(1, np.float32), np.ones(1, np.float32))
    xs = np.stack([probe[i][0].numpy()[0] for i in range(len(sample_items))])
    mean, std = xs.mean(axis=(0, 2)), xs.std(axis=(0, 2)) + 1e-6
    ds = WindowSet(out, items, mean.astype(np.float32), std.astype(np.float32))
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=4, persistent_workers=True,
                    drop_last=True, multiprocessing_context="spawn")
    dev = torch.device("mps")
    torch.manual_seed(0)
    model = ChirpCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()
    import time
    n, t0 = 0, None
    while n < 110:
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
            n += 1
            if n == 10:
                torch.mps.synchronize()
                t0 = time.perf_counter()
            if n == 110:
                break
    torch.mps.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / (100 * 32)
    song_frac = read_json(f"rule_{wh}.json")["song_fraction_by_family"]
    res = {"wh": wh, "ms_per_sample": ms, "windows_available": len(items), "shards": out.name,
           **budget(ms, recs, song_frac)}
    name = "time_full.json" if args.clips else f"time_{wh}.json"
    write_json(name, res)
    print(json.dumps(res, indent=1))


def report(args):
    """5.11: one file with every pilot result step 6 and step 10 need."""
    recs = records()
    wts = family_weights(recs)
    wh = chosen_wh()
    rule_r = read_json(f"rule_{wh}.json")
    rows = add_excess(clips(wh, recs), wh)
    pred = predict(rows, rule_r["rule"], rule_r["theta_db"])
    has_song = defaultdict(bool)
    for c, s in zip(rows, pred):
        has_song[c["recording_id"]] |= bool(s)
    no_song = {}
    for f in FAMILIES:
        ids = [k for k in has_song if recs[k]["family"] == f]
        no_song[f] = [sum(not has_song[k] for k in ids), len(ids)]
    bg_r = read_json(f"bg_{wh}.json")
    n_win = sum(window_counts(recs).values())
    with open(PILOT / "excluded.csv", newline="") as fh:
        n_excl = sum(1 for _ in csv.DictReader(fh))
    out = {
        "wh": read_json("wh.json"),
        "song_rule": {k: rule_r[k] for k in ("rule", "theta_db", "loo_agreement_weighted", "by_family",
                                              "song_fraction_by_family", "n_labels", "accept")},
        "recordings_with_no_song_window": no_song,
        "pulse_check": read_json("check_512.json")["summary"],
        "background": {"choice": bg_r["choice"],
                       **{k: {x: y for x, y in bg_r[k].items() if x != "s"} for k in ("median", "p10")}},
        "ultrasound": {k: v for k, v in native_summary(recs, wts).items() if k != "overrides"},
        "training": read_json(f"time_{wh}.json"),
        "storage_gb_full_run": round(n_win * (wh // 2 + 1) * (1 + (pd.WINDOW - wh) // (wh // 4)) * 2 / 1e9
                                     + n_win * pd.ENV_LEN * 2 / 1e9, 1),
        "excluded_from_test": n_excl,
    }
    write_json("report.json", out)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "label", "rule", "rates", "check", "bg", "native", "time", "report"])
    ap.add_argument("--wh", type=int, choices=[512, 256], help="which pilot run (default: the chosen one)")
    ap.add_argument("--out", help="time: shard folder (default: the pilot run)")
    ap.add_argument("--clips", help="time: clips csv; all its windows are used")
    args = ap.parse_args()
    {"sample": sample, "label": label, "rule": rule, "rates": rates, "check": check,
     "bg": bg, "native": native, "time": time_training, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
