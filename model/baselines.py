"""Baselines, fitted on one split file's train recordings and scored at recording level.

    uv run python model/baselines.py --split exp1_fold1            # val, for debugging only
    uv run python model/baselines.py --split exp1_fold1 --eval test  # refused while data/TEST_LOCK exists

Fit population: exactly the CNN's train recordings, that is train rows of the split file
that are in clips.csv with at least one song window. Val and test are scored on the rows
marked val and test in the scored list (data/splits/scored/; the same val the CNN early-stops on).

- B0: the train mean.
- B1: species mean, else genus, else family, else B0.
- B2 (Dolbear-style, Exp1 and Exp2 only): the rate is the autocorrelation peak of the
  stored envelope inside a band of the group's median train rate x/÷ 1.5 (group: species in
  Exp1, genus in Exp2). Per family, a slope on log rate shared by its groups, fitted on
  group-demeaned train data; per group, an intercept. A recording without a usable rate,
  group or slope falls back to B1, and the share that did is reported.
- B3: the mean temperature of the most specific train cell with 3 or more rows among
  person x month, country x month and month (else B0), plus a linear adjustment for hour
  of day (sin, cos, missing flag) and native sample rate (category; under 20 train rows
  pooled as "other"). The adjustment is fitted on train residuals against
  leave-one-leak-group-out cell means.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(ROOT))
from model import metrics, paths  # noqa: E402

LOCK = DATA / "TEST_LOCK"
ROOT_LOCK = paths.DATA / "TEST_LOCK"     # the lock of the data root the caches and shards are read from
SPLITS = DATA / "splits"
SCORED = SPLITS / "scored"
SPECTRO = paths.SPECTRO
OUT = DATA / ".cache" / "baselines"

ENV_SR = 2_000
MAX_LAG = int(0.5 * ENV_SR)          # 500 ms
FIRST_PASS_HZ = (2.0, 300.0)
R_MIN = 0.2                          # a peak below this is no rate (pilot 5.5 rule (a))
BAND = 1.5
CELL_MIN = 3
CAT_MIN = 20
MODELS = ("B0", "B1", "B2", "B3")


# ---------- test lock ----------

def lock_files():
    """The TEST_LOCK files in force: this checkout's own and the one of the data root it reads (model.paths).
    Either one locks the test rows, so a checkout without the file cannot unlock another checkout's data."""
    return [p for p in dict.fromkeys((LOCK, ROOT_LOCK)) if p.exists()]


def check_lock(evaluating):
    locks = lock_files()
    if evaluating == "test" and locks:
        raise SystemExit(f"refused: {locks[0]} exists. Test scores wait until the training "
                         "settings and evaluation code are frozen; the lock is removed in its own commit.")


# ---------- rates ----------

def autocorr(env, max_lag=MAX_LAG):
    """Normalised autocorrelation of a window's envelope, lags 0..max_lag."""
    e = np.asarray(env, dtype=np.float64)
    e = e - e.mean()
    n = len(e)
    s = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(np.abs(s) ** 2)[:max_lag + 1]
    return ac / ac[0] if ac[0] > 0 else np.zeros(max_lag + 1)


def peak_rate(ac, lo_hz, hi_hz):
    """Rate (Hz) of the largest local autocorrelation peak with lag in [1/hi, 1/lo], or None
    if there is none or it is below R_MIN. Known limit: on a strictly periodic signal every
    multiple of the period peaks almost as high, so the rate can come out divided by a whole
    number; real songs jitter, which favours the period. A near-tie rule (shortest of the
    peaks within 10% of the largest) passed one fewer pilot hand-check window (16/20 vs 17/20)."""
    a = max(int(math.floor(ENV_SR / hi_hz)), 1)
    b = min(int(math.ceil(ENV_SR / lo_hz)), len(ac) - 2)
    if b <= a:
        return None
    k = np.arange(a, b + 1)
    k = k[(ac[k] > ac[k - 1]) & (ac[k] >= ac[k + 1])]
    if not len(k):
        return None
    j = k[np.argmax(ac[k])]
    return float(ENV_SR / j) if ac[j] >= R_MIN else None


def recording_rate(acs, lo_hz, hi_hz):
    """Median over a recording's song windows of the windows that have a rate."""
    rates = [r for r in (peak_rate(a, lo_hz, hi_hz) for a in acs) if r is not None]
    return float(np.median(rates)) if rates else None


# ---------- B0, B1 ----------

def fit_b0(train):
    return float(np.mean([r["y"] for r in train]))


def fit_b1(train):
    b0 = fit_b0(train)
    means = {}
    for key in ("species", "genus", "family"):
        by = defaultdict(list)
        for r in train:
            by[r[key]].append(r["y"])
        means[key] = {k: float(np.mean(v)) for k, v in by.items()}

    def predict(r):
        for key in ("species", "genus", "family"):
            if r[key] in means[key]:
                return means[key][r[key]]
        return b0
    return predict


# ---------- B2 ----------

def fit_b2(train, acs, group_key, b1):
    """acs: recording_id -> list of autocorrelations of its song windows.
    Returns predict(r) -> (prediction, used_fallback)."""
    first = defaultdict(list)
    for r in train:
        rate = recording_rate(acs.get(r["recording_id"], []), *FIRST_PASS_HZ)
        if rate is not None:
            first[r[group_key]].append(rate)
    median = {g: float(np.median(v)) for g, v in first.items()}

    def banded(r):
        m = median.get(r[group_key])
        if m is None:
            return None
        rate = recording_rate(acs.get(r["recording_id"], []), m / BAND, m * BAND)
        return math.log(rate) if rate is not None else None

    xs = defaultdict(list)                     # group -> [(x, y)]
    fam = {}
    for r in train:
        x = banded(r)
        if x is not None:
            xs[r[group_key]].append((x, r["y"]))
            fam[r[group_key]] = r["family"]
    num, den = defaultdict(float), defaultdict(float)
    for g, v in xs.items():
        x = np.array([a for a, _ in v])
        y = np.array([b for _, b in v])
        num[fam[g]] += float(np.sum((x - x.mean()) * (y - y.mean())))
        den[fam[g]] += float(np.sum((x - x.mean()) ** 2))
    slope = {f: num[f] / den[f] for f in den if den[f] > 1e-9}   # no rate variance, no slope
    icept = {}
    for g, v in xs.items():
        if fam[g] in slope:
            x = np.mean([a for a, _ in v])
            y = np.mean([b for _, b in v])
            icept[g] = y - slope[fam[g]] * x

    def predict(r):
        g = r[group_key]
        if g in icept:
            x = banded(r)
            if x is not None:
                return icept[g] + slope[r["family"]] * x, False
        return b1(r), True
    predict.slopes, predict.banded = slope, banded
    return predict


# ---------- B3 ----------

LEVELS = (("person", "month"), ("country", "month"), ("month",))


def cell_key(r, level):
    vals = tuple(r[k] for k in level)
    return None if any(v in ("", None) for v in vals) else vals


def hour_features(r):
    t = r.get("time") or ""
    if not t:
        return [0.0, 0.0, 1.0]
    h, m = t.split(":")
    a = 2 * math.pi * (int(h) + int(m) / 60) / 24
    return [math.sin(a), math.cos(a), 0.0]


def fit_b3(train):
    b0 = fit_b0(train)
    stats = {}                                  # (level index, key) -> {group: [sum, n]}
    for r in train:
        for i, level in enumerate(LEVELS):
            k = cell_key(r, level)
            if k is not None:
                d = stats.setdefault((i, k), defaultdict(lambda: [0.0, 0]))
                d[r["group"]][0] += r["y"]
                d[r["group"]][1] += 1

    by_group = defaultdict(lambda: [0.0, 0])
    for r in train:
        by_group[r["group"]][0] += r["y"]
        by_group[r["group"]][1] += 1
    by_group, total = dict(by_group), sum(r["y"] for r in train)

    def cell_mean(r, leave_group=None):
        for i, level in enumerate(LEVELS):
            k = cell_key(r, level)
            if k is None or (i, k) not in stats:
                continue
            s = n = 0
            for g, (a, c) in stats[(i, k)].items():
                if g != leave_group:
                    s, n = s + a, n + c
            if n >= CELL_MIN:
                return s / n
        if leave_group is None or leave_group not in by_group:
            return b0
        s, n = total - by_group[leave_group][0], len(train) - by_group[leave_group][1]
        return s / n if n else b0

    counts = defaultdict(int)
    for r in train:
        counts[r["native_sr"]] += 1
    cats = sorted(c for c, n in counts.items() if n >= CAT_MIN)

    def design(r):
        onehot = [1.0 if r["native_sr"] == c else 0.0 for c in cats]
        return [1.0] + hour_features(r) + onehot

    X = np.array([design(r) for r in train])
    res = np.array([r["y"] - cell_mean(r, r["group"]) for r in train])
    beta, *_ = np.linalg.lstsq(X, res, rcond=None)

    def predict(r):
        return cell_mean(r) + float(np.array(design(r)) @ beta)
    predict.beta, predict.categories, predict.cell_mean = beta, cats, cell_mean
    return predict


# ---------- data ----------

LOCKED_SPLITS = ("exp1_fold1",)       # the development file whose test rows the lock guards


def locked_test_ids():
    """Recordings whose temperature is hidden: the test rows of LOCKED_SPLITS while data/TEST_LOCK
    exists, else none. Split-scoped because every eligible recording is test in some file."""
    if not lock_files():
        return set()
    return {r["recording_id"] for name in LOCKED_SPLITS
            for r in csv.DictReader(open(SPLITS / f"{name}.csv")) if r["split"] == "test"}


def load_rows():
    """Eligible records with temperature y, normalised person, leak group, native rate, and the
    place and time fields of the kNN control. While data/TEST_LOCK exists, y is None for every
    locked test recording, so nothing downstream can read a test temperature by accident."""
    import create_splits as cs
    rows = cs.load_rows()
    groups = cs.leak_groups(rows)
    hidden = locked_test_ids()
    native = {}
    if (DATA / "decoded.csv").exists():
        native = {d["recording_id"]: d["native_sr"] for d in csv.DictReader(open(DATA / "decoded.csv"))}
    out = {}
    for r in rows:
        k = r["recording_id"]
        out[k] = {
            "recording_id": k, "y": None if k in hidden else r["temperature_c"],
            "species": r["species"], "genus": r["genus"], "family": r["family"],
            "person": r["person"], "group": groups[k],
            "month": r["month"], "country": r["country"], "time": r["time"],
            "native_sr": native.get(k, ""),
            "date": r.get("date", ""), "lat": _coord(r.get("lat")), "lon": _coord(r.get("lon")),
        }
    return out


def _coord(v):
    return float(v) if v not in ("", None) else None


def song_windows(clips_path=DATA / "clips.csv"):
    import song_rule
    rows = list(csv.DictReader(open(clips_path)))
    by = defaultdict(list)
    for r, k in zip(rows, song_rule.kinds(rows)):
        if k == "song":
            by[r["recording_id"]].append((int(r["shard"]), int(r["index"])))
    return by


def load_acs(ids, windows, spectro=SPECTRO):
    cache, acs = {}, {}
    for k in ids:
        out = []
        for shard, idx in windows.get(k, []):
            if shard not in cache:
                cache[shard] = np.load(spectro / f"env_{shard:05d}.npy", mmap_mode="r")
            out.append(autocorr(cache[shard][idx]).astype(np.float32))
        acs[k] = out
    return acs


def populations(name, rows, windows, evaluating):
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(SPLITS / f"{name}.csv"))}
    have = lambda k: k in rows and windows.get(k)  # noqa: E731
    train = [rows[k] for k, s in split.items() if s == "train" and have(k)]
    scored = [r["recording_id"] for r in csv.DictReader(open(SCORED / f"{name}.csv")) if r["split"] == evaluating]
    held = [rows[k] for k in scored if have(k)]
    if any("y" in r and r["y"] is None for r in train + held):
        raise SystemExit(f"refused: {name} uses recordings whose temperature {LOCK.name} hides "
                         f"(test rows of {', '.join(LOCKED_SPLITS)})")
    return train, held


def run(name, evaluating, rows, windows, spectro=SPECTRO):
    check_lock(evaluating)
    train, held = populations(name, rows, windows, evaluating)
    exp = name.split("_")[0]
    b0 = fit_b0(train)
    b1 = fit_b1(train)
    b3 = fit_b3(train)
    group_key = {"exp1": "species", "exp2": "genus"}.get(exp)
    b2 = None
    if group_key:
        acs = load_acs({r["recording_id"] for r in train + held}, windows, spectro)
        b2 = fit_b2(train, acs, group_key, b1)
    scored, fallback = [], 0
    for r in held:
        s = dict(r, B0=b0, B1=b1(r), B3=b3(r))
        if b2:
            s["B2"], fb = b2(r)
            fallback += fb
        scored.append(s)
    models = [m for m in MODELS if m != "B2" or b2]
    unit = "person" if exp == "exp1" else "group"
    cell_unit = "person" if exp == "exp1" else "cell"
    res = {"split": name, "eval": evaluating, "n_train": len(train), "n_scored": len(scored),
           "n_cells": len(metrics.cells(scored)),
           "b2": ({"fallback_share": fallback / len(scored) if scored else None,
                   "family_slopes": b2.slopes} if b2 else "not applicable (unseen family)"),
           "b3_native_categories": b3.categories, "metrics": {}}
    for m in models:
        res["metrics"][m] = {
            "pooled_mae": metrics.bootstrap(scored, "pooled_mae", [m], unit)[m],
            "species_mae": metrics.balanced_mae(scored, m, "species"),
            "within_cell_mae": metrics.bootstrap(scored, "within_cell_mae", [m], cell_unit)[m],
            "within_cell_slope": metrics.within_cell_slope(scored, m),
        }
        if exp == "exp1":
            res["metrics"][m]["recordist_mae"] = metrics.balanced_mae(scored, m, "person")
    return res, scored


def fingerprints(name):
    """What the baseline predictions were made from; split_sha is train.split_sha, so it
    matches the runs' value for the same split file and scored list."""
    from model import train
    return {"records_sha": train.records_sha(load_rows()), "clips_sha": train.file_sha(DATA / "clips.csv"),
            "config_sha": train.config_sha(), "split_sha": train.split_sha(name),
            "decoded_sha": train.file_sha(DATA / "decoded.csv")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--eval", default="val", choices=("val", "test"))
    a = ap.parse_args()
    check_lock(a.eval)
    res, scored = run(a.split, a.eval, load_rows(), song_windows())
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.split}_{a.eval}.json"
    path.write_text(json.dumps(res, indent=1))
    with open(OUT / f"{a.split}_{a.eval}_predictions.csv", "w", newline="") as f:
        cols = ["recording_id", "y"] + [m for m in MODELS if scored and m in scored[0]]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(scored)
    fp = fingerprints(a.split)
    (OUT / f"{a.split}_{a.eval}_fingerprints.json").write_text(json.dumps(fp, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
