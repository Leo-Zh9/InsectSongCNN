"""Recording quantity against recordist diversity, hierarchical sampling, and noise sources for background mixing.
No training, CPU only, saved val predictions only; nothing here selects a model, pass, threshold or setting.

    nice -n 10 uv run --offline python -m model.diversity_read noise-sim   # reads about 600 windows from the shards
    nice -n 10 uv run --offline python -m model.diversity_read read        # writes experiments/diversity/

Populations: fold-1 train (the v3 cache's train part), ECO-train (the ECO cache's train part, every id checked
against eco_part == train), fold-1 val (saved predictions in data/.cache/analysis/naming/). ECO rows other than
eco_part == train, fold-1 test rows and every locked label are skipped as they are read.

Part 1 rules (fixed before the read):
- species_s0 is read against the train set it saw (fold-1 train plus ECO-train), naming_s0 (the second network)
  against fold-1 train, its own train set.
- A recordist is a person, every name holding "Poveda" counted as one. The effective number of recordists of a
  species is the inverse Simpson index of its recordings per recordist: (sum n_r)^2 / sum n_r^2.
- Native-rate class: "low" is 44.1 or 48 kHz (a rate up to 48 kHz), "high" anything above.
- Stratified contrast D (diversity at fixed quantity): inside each band of train recordings (<20, 20-49, 50-99,
  100+), val species strictly above that band's median effective recordists minus the rest; the contrast is the
  mean of the band differences over bands with both sides. Contrast Q (quantity at fixed diversity): inside each
  tertile band of effective recordists (tertiles over the val species), species strictly above the band's median
  train recordings minus the rest. Cell value: recordist-balanced top-1 over the cell's val recordings (all 91
  species). A second version uses only species with >= 5 val recordings and >= 2 val recordists and averages
  per-species top-1 (species-balanced).
- Logistic model, one row per val recording: named correctly ~ log2(train recordings) + log2(effective
  recordists) + rate_common, where rate_common = 1 when at least half of the species' train recordings share the
  val recording's native-rate class. Coefficients are log-odds per doubling (or per 0/1 step).
- Ranges: 95%, 2,000 recordist-bootstrap draws (seed 0), on all val and on val without Poveda.
- A result is a "finding" only if its range excludes zero, it has the same sign without Poveda, and it has the
  same sign in the second network; otherwise "description".

Part 2: closed-form draw probabilities for species-then-recordist-then-recording sampling on the train set
(species weight n^a, recordist weight m^b inside the species, a recording uniformly inside the recordist), a
pass being as many draws as the trainer makes (train windows / 4 groups, rounded up to whole batches of 8).

Part 3: the noise pool is every stored window of a training recording that fails the song rule and is not
mostly digital silence (model.data.clip_windows' "low_song"), read from clips.csv with the rule in config.json.
The mixing simulation adds a pool window to a song window in the power domain and re-applies the rule.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from model import per_species_naming as psn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
V3 = DATA / ".cache" / "v3"
ECO = DATA / ".cache" / "eco"
ECO_V3 = ECO / "v3"
CACHE = DATA / ".cache" / "analysis" / "diversity"
OUT = ROOT / "experiments" / "diversity"
SPLIT = DATA / "splits" / "exp1_fold1.csv"
NETS = {"species_s0": "combined", "naming_s0": "fold1"}         # network -> the train set it saw
PRIMARY, SECOND = "species_s0", "naming_s0"
N_BOOT, SEED = 2_000, 0
MIN_N, MIN_RECORDISTS = 5, 2
LOW_RATE_MAX = 48_000
COUNT_BANDS = psn.RECORDING_BINS
SITE_DECIMALS = 2                       # lat/lon rounded to 0.01 degree, about 1 km
COMMON_SHARE = 0.5
RIDGE = 1e-4
W, BATCH_GROUPS = 4, 8
SMALL_RECORDIST = 5                     # "small": the recordist has under 5 recordings of that species
MC_PASSES = 200
SCHEMES = (("recording-uniform (stages 2, 3 now)", 1.0, 1.0),
           ("species n^0.5, recording uniform (stage 1 now)", 0.5, 1.0),
           ("species n^0.5, recordist m^0.5", 0.5, 0.5),
           ("species n^0.5, recordist uniform", 0.5, 0.0),
           ("species uniform, recording uniform", 0.0, 1.0),
           ("species uniform, recordist m^0.5", 0.0, 0.5),
           ("species uniform, recordist uniform", 0.0, 0.0))
THRESHOLDS = (13.0, 12.0, 11.0)
STATIONARY_BAND = (9.5, 12.0)           # scores a stationary background gives (white noise reads about 10.8)
SNRS = (30, 20, 15, 10, 5, 0, -5, -10)
N_SONG, N_NOISE = 200, 400
POOL = 8
SR, N_FFT, BAND_HZ = 44_100, 256, 2_000
PROM_HALF = 12                          # running-median half width in bins (about 2 kHz)
ULTRA_CUT_P = 0.3                       # flagship.ULTRA_CUT_P, one of three cut-offs uniformly
OCT_BANDS = ((16_000, 32_000), (32_000, 64_000), (64_000, 128_000))    # env channels 5, 6, 7
SIG_44K = "like 44.1/48 kHz (16-32k live, above empty)"


# ---------- small pieces ----------

def recordist(person):
    return psn.recordist(person)


def inv_simpson(counts):
    c = np.asarray(list(counts), np.float64)
    return float(c.sum() ** 2 / (c ** 2).sum()) if c.sum() > 0 else 0.0


def rate_class(sr):
    return "low" if int(sr) <= LOW_RATE_MAX else "high"


def rnd(x, k=4):
    return psn.rnd(x, k)


def profile(rows):
    """rows: dicts with species, recordist, date, lat, lon, native_sr -> species -> coverage figures."""
    by = defaultdict(list)
    for r in rows:
        by[r["species"]].append(r)
    out = {}
    for s, rs in by.items():
        per = Counter(r["recordist"] for r in rs)
        rates = Counter(int(r["native_sr"]) for r in rs)
        sites = {(round(r["lat"], SITE_DECIMALS), round(r["lon"], SITE_DECIMALS)) for r in rs
                 if r["lat"] is not None and r["lon"] is not None}
        out[s] = {"recordings": len(rs), "recordists": len(per), "eff_recordists": rnd(inv_simpson(per.values()), 3),
                  "top_recordist_share": rnd(max(per.values()) / len(rs), 3),
                  "dates": len({r["date"] for r in rs if r["date"]}), "sites": len(sites),
                  "with_coordinates": sum(r["lat"] is not None and r["lon"] is not None for r in rs),
                  "rates": {str(k): v for k, v in sorted(rates.items())},
                  "low_rate_share": rnd(sum(v for k, v in rates.items() if k <= LOW_RATE_MAX) / len(rs), 3)}
    return out


def band_of(v, bands):
    for i, (_, lo, hi) in enumerate(bands):
        if lo <= v <= hi:
            return i
    raise ValueError(v)


def tertile_bands(values):
    """Three bands by the tertiles of values: (label, lo, hi) with hi exclusive except the last."""
    a, b = np.percentile(np.asarray(values, float), [100 / 3, 200 / 3])
    return ((f"<{a:.2f}", -math.inf, a), (f"{a:.2f}-{b:.2f}", a, b), (f">={b:.2f}", b, math.inf))


def tertile_of(v, bands):
    return 0 if v < bands[0][2] else (1 if v < bands[1][2] else 2)


def sides(band, x):
    """Per species: 1 when x is strictly above the median of x among the species of its band, else 0."""
    band, x = np.asarray(band), np.asarray(x, float)
    out = np.zeros(len(x), int)
    for b in np.unique(band):
        m = band == b
        out[m] = x[m] > np.median(x[m])
    return out


def species_mean(v, sp):
    """Species-balanced mean: the mean over species present of each species' mean (NaN when empty)."""
    if len(v) == 0:
        return float("nan")
    s = np.bincount(sp, weights=v.astype(float))
    c = np.bincount(sp)
    return float(np.mean(s[c > 0] / c[c > 0]))


def band_contrast(v, uid, band, side, n_bands, sp=None):
    """Per band: value(side 1) - value(side 0), then their mean over bands holding both sides. Value is the
    recordist-balanced mean (psn.unit_mean), or the species-balanced mean when sp is given."""
    diffs = []
    for b in range(n_bands):
        hi, lo = (band == b) & (side == 1), (band == b) & (side == 0)
        if hi.any() and lo.any():
            f = (lambda m: species_mean(v[m], sp[m])) if sp is not None else (lambda m: psn.unit_mean(v[m], uid[m]))
            diffs.append(f(hi) - f(lo))
        else:
            diffs.append(float("nan"))
    ok = [d for d in diffs if np.isfinite(d)]
    return diffs, (float(np.mean(ok)) if ok else float("nan"))


def logit_fit(X, y, ridge=RIDGE, iters=40, w=None):
    """Logistic regression by Newton steps; a small ridge on the slopes keeps a separated draw finite. w: row
    weights (scaled to sum to the number of rows)."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, np.float64) * len(y) / np.sum(w)
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0.0
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (w * (y - p)) - pen * b
        h = (X * (w * p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(h, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def label(point, rng_, nop, second):
    fails = []
    if not psn.excludes_zero(rng_):
        fails.append("range includes zero")
    if psn.sign(nop) != psn.sign(point) or psn.sign(point) == 0:
        fails.append("sign differs without Poveda")
    if psn.sign(second) != psn.sign(point) or psn.sign(point) == 0:
        fails.append("sign differs in the second network")
    return {"label": "description" if fails else "finding", "failed": fails}


def boot_table(units, fn, n_boot=N_BOOT, seed=SEED):
    """fn(idx, uid) -> {key: value}: the point on all rows and the 95% range over recordist-bootstrap draws."""
    units = list(units)
    codes = {u: i for i, u in enumerate(dict.fromkeys(units))}
    point = fn(np.arange(len(units)), np.array([codes[u] for u in units]))
    draws = defaultdict(list)
    for idx, uid in psn.Boot(units, n_boot, seed).draws:
        for k, v in fn(idx, uid).items():
            draws[k].append(v)
    return {k: {"value": rnd(point[k]), "ci": psn.ci(draws[k])} for k in point}


# ---------- populations ----------

def _coord(v):
    """A coordinate, or None when it is missing or not a number (ECO holds a few malformed ones)."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_train(records):
    """(fold-1 train rows, ECO-train rows) for the recordings the caches hold as train."""
    fold = {}
    for r in csv.DictReader(open(V3 / "index.csv")):
        if r["part"] == "train" and r["recording_id"] not in fold:
            k, rec = r["recording_id"], records[r["recording_id"]]
            fold[k] = {"id": k, "source": "fold1", "species": rec["species"], "recordist": recordist(rec["person"]),
                       "date": rec["date"], "lat": rec["lat"], "lon": rec["lon"], "native_sr": int(r["native_sr"]),
                       "windows": int(r["n_win"])}
    eco_meta = {}
    for r in csv.DictReader(open(ECO / "records.csv", encoding="utf-8")):
        if r["eco_part"] != "train":            # ECO-test rows are skipped as they are read
            continue
        eco_meta[r["recording_id"]] = r
    eco = {}
    for r in csv.DictReader(open(ECO_V3 / "index.csv")):
        if r["part"] != "train" or r["recording_id"] in eco:
            continue
        k = r["recording_id"]
        if k not in eco_meta:
            raise SystemExit(f"{k} is train in the ECO cache but not eco_part == train")
        m = eco_meta[k]
        eco[k] = {"id": k, "source": "eco", "species": m["species"], "recordist": recordist(m["recordist"]),
                  "date": m["date"], "lat": _coord(m["lat"]), "lon": _coord(m["lon"]),
                  "native_sr": int(r["native_sr"]), "windows": int(r["n_win"])}
    return [fold[k] for k in sorted(fold)], [eco[k] for k in sorted(eco)]


def load_val(records):
    """One table of fold-1 val recordings with each network's top-1 flag."""
    arrs = {n: psn.load(n, "val") for n in NETS}
    ids = [str(k) for k in arrs[PRIMARY]["ids"]]
    for a in arrs.values():
        if [str(k) for k in a["ids"]] != ids:
            raise SystemExit("the saved val predictions cover different recordings")
    return {"ids": ids, "species": np.array([records[k]["species"] for k in ids]),
            "units": np.array([recordist(records[k]["person"]) for k in ids]),
            "rate": np.array([rate_class(records[k]["native_sr"]) for k in ids]),
            "ok": {n: psn.ranked(a)["ok"].astype(float) for n, a in arrs.items()}}


# ---------- part 1 ----------

def val_design(val, prof):
    """Per val recording, from the species' train profile: log2 recordings, log2 effective recordists,
    rate_common (0/1), the same-class share, and the species-level bands and sides of the two contrasts."""
    sp_names = sorted(set(val["species"]))
    n = np.array([prof[s]["recordings"] for s in sp_names], float)
    e = np.array([prof[s]["eff_recordists"] for s in sp_names], float)
    low = np.array([prof[s]["low_rate_share"] for s in sp_names], float)
    cb = np.array([band_of(v, COUNT_BANDS) for v in n])
    eb_bands = tertile_bands(e)
    eb = np.array([tertile_of(v, eb_bands) for v in e])
    sp = np.array([sp_names.index(s) for s in val["species"]])
    share = np.where(val["rate"] == "low", low[sp], 1 - low[sp])
    return {"sp_names": sp_names, "sp": sp, "n": n, "eff": e, "count_band": cb, "eff_band": eb,
            "recordists": np.array([prof[s]["recordists"] for s in sp_names], float),
            "eff_bands": eb_bands, "side_eff": sides(cb, e), "side_n": sides(eb, n), "eff_tertile": eb,
            "x_n": np.log2(n)[sp], "x_eff": np.log2(e)[sp], "share": share,
            "common": (share >= COMMON_SHARE).astype(float)}


def eligible_species(val):
    """Species with >= MIN_N val recordings and >= MIN_RECORDISTS val recordists."""
    out = set()
    for s in set(val["species"]):
        m = val["species"] == s
        if m.sum() >= MIN_N and len(set(val["units"][m])) >= MIN_RECORDISTS:
            out.add(s)
    return out


def contrast_fn(val, designs, keep):
    """The bootstrap function over the val rows in keep: every stratified contrast of both networks."""
    elig = np.isin(val["species"], sorted(eligible_species(val)))
    rows = np.flatnonzero(keep)

    def fn(idx, uid):
        r = rows[idx]
        out = {}
        for net, d in designs.items():
            v, sp = val["ok"][net][r], d["sp"][r]
            e = elig[r]
            for key, band, side, nb in (("D", d["count_band"], d["side_eff"], len(COUNT_BANDS)),
                                        ("Q", d["eff_band"], d["side_n"], 3)):
                diffs, pooled = band_contrast(v, uid, band[sp], side[sp], nb)
                out[f"{net}|{key}|pooled"] = pooled
                for b, x in enumerate(diffs):
                    out[f"{net}|{key}|band{b}"] = x
                _, pooled = band_contrast(v[e], uid[e], band[sp][e], side[sp][e], nb, sp=sp[e])
                out[f"{net}|{key}_species|pooled"] = pooled
            um = lambda m: psn.unit_mean(v[m], uid[m])
            t, cbv = d["eff_tertile"][sp], d["count_band"][sp]
            out[f"{net}|eff_raw"] = um(t == 2) - um(t == 0)
            out[f"{net}|count_raw"] = um(cbv == len(COUNT_BANDS) - 1) - um(cbv == 0)
            hi = val["rate"][r] == "high"
            out[f"{net}|top1_high_rate"], out[f"{net}|top1_low_rate"] = um(hi), um(~hi)
            out[f"{net}|rate_high_minus_low"] = out[f"{net}|top1_high_rate"] - out[f"{net}|top1_low_rate"]
        return out
    return fn


MODELS = {"full": ("x_n", "x_eff", "common"), "count_only": ("x_n",), "eff_only": ("x_eff",),
          "full_share": ("x_n", "x_eff", "share"), "full_balanced": ("x_n", "x_eff", "common")}
BALANCED = ("full_balanced",)           # every recordist weighs the same: row weight 1 / (the recordist's rows)
LOGIT_KEYS = ("full|x_n", "full|x_eff", "full|common", "count_only|x_n", "eff_only|x_eff", "full_share|share",
              "full_balanced|x_n", "full_balanced|x_eff", "full_balanced|common")
CONTRAST_KEYS = ("D|pooled", "Q|pooled", "D_species|pooled", "Q_species|pooled", "eff_raw", "count_raw",
                 "rate_high_minus_low")


def logit_fn(val, designs, keep):
    rows = np.flatnonzero(keep)

    def fn(idx, uid):
        r = rows[idx]
        out = {}
        for net, d in designs.items():
            y = val["ok"][net][r]
            for name, cols in MODELS.items():
                X = np.column_stack([np.ones(len(r))] + [d[c][r] for c in cols])
                b = logit_fit(X, y, w=1 / np.bincount(uid)[uid] if name in BALANCED else None)
                for c, v in zip(("const",) + cols, b):
                    out[f"{net}|{name}|{c}"] = float(v)
        return out
    return fn


def cell_counts(val, d, keep):
    """Species, val recordings and val recordists in every cell of the two contrasts."""
    out = {}
    sp = d["sp"]
    for key, band, side, labels in (("D", d["count_band"], d["side_eff"], [b[0] for b in COUNT_BANDS]),
                                    ("Q", d["eff_band"], d["side_n"], [b[0] for b in d["eff_bands"]])):
        for b, lab in enumerate(labels):
            for s, name in ((1, "above"), (0, "rest")):
                m = keep & (band[sp] == b) & (side[sp] == s)
                out[f"{key}|{lab}|{name}"] = {"species": int(len(set(sp[m]))), "val_recordings": int(m.sum()),
                                             "val_recordists": int(len(set(val["units"][m])))}
    return out


def balance(d, keep):
    """How well each contrast holds the other variable fixed: over the species of the kept rows, the mean over
    bands of the gap (above minus rest) in mean log2 train recordings and in mean log2 effective recordists."""
    sps = np.array(sorted(set(d["sp"][keep])))
    out = {}
    for key, band, side in (("D", d["count_band"], d["side_eff"]), ("Q", d["eff_band"], d["side_n"])):
        gn, ge = [], []
        for b in np.unique(band[sps]):
            hi, lo = sps[(band[sps] == b) & (side[sps] == 1)], sps[(band[sps] == b) & (side[sps] == 0)]
            if len(hi) and len(lo):
                gn.append(np.log2(d["n"][hi]).mean() - np.log2(d["n"][lo]).mean())
                ge.append(np.log2(d["eff"][hi]).mean() - np.log2(d["eff"][lo]).mean())
        out[key] = {"gap_log2_recordings": rnd(float(np.mean(gn)), 3) if gn else None,
                    "gap_log2_eff_recordists": rnd(float(np.mean(ge)), 3) if ge else None}
    return out


def collinearity(val, d, keep):
    """How far the two predictors move together: over val species and over val recordings."""
    sps = sorted(set(d["sp"][keep]))
    ln, le = np.log2(d["n"][sps]), np.log2(d["eff"][sps])
    r_sp = float(np.corrcoef(ln, le)[0, 1])
    r_rec = float(np.corrcoef(d["x_n"][keep], d["x_eff"][keep])[0, 1])
    is_high = (val["rate"][keep] == "high").astype(float)
    hi_n, hi_e = d["n"][sps] > np.median(d["n"][sps]), d["eff"][sps] > np.median(d["eff"][sps])
    return {"species": len(sps), "r_log_species": rnd(r_sp, 3), "r_log_recordings": rnd(r_rec, 3),
            "r_log_recordings_vs_log_recordist_count_species": rnd(
                float(np.corrcoef(ln, np.log2(d["recordists"][sps]))[0, 1]), 3),
            "median_recordings": rnd(float(np.median(d["n"][sps])), 1),
            "median_recordists": rnd(float(np.median(d["recordists"][sps])), 1),
            "median_eff_recordists": rnd(float(np.median(d["eff"][sps])), 2),
            "max_eff_recordists": rnd(float(d["eff"][sps].max()), 2),
            "vif_recordings": rnd(1 / (1 - r_rec ** 2), 3),
            "median_split_species": {"both_high": int((hi_n & hi_e).sum()),
                                     "count_high_only": int((hi_n & ~hi_e).sum()),
                                     "eff_high_only": int((~hi_n & hi_e).sum()),
                                     "both_low": int((~hi_n & ~hi_e).sum())},
            "rate_common_share": rnd(float(d["common"][keep].mean()), 3),
            "r_rate_common_vs_high_rate": rnd(float(np.corrcoef(d["common"][keep], is_high)[0, 1]), 3)
            if d["common"][keep].std() > 0 and is_high.std() > 0 else None}


def part1(val, profs, n_boot=N_BOOT):
    designs = {net: val_design(val, profs[which]) for net, which in NETS.items()}
    pops = {"all": np.ones(len(val["ids"]), bool), "no_poveda": val["units"] != psn.POVEDA}
    res = {"populations": {k: {"recordings": int(m.sum()), "recordists": len(set(val["units"][m])),
                               "species": len(set(val["species"][m]))} for k, m in pops.items()},
           "eligible_species": len(eligible_species(val)),
           "eff_bands": {net: [b[0] for b in d["eff_bands"]] for net, d in designs.items()},
           "count_bands": [b[0] for b in COUNT_BANDS], "contrasts": {}, "logit": {}, "cells": {}, "collinearity": {},
           "balance": {}}
    for pop, keep in pops.items():
        units = val["units"][keep]
        res["contrasts"][pop] = boot_table(units, contrast_fn(val, designs, keep), n_boot)
        res["logit"][pop] = boot_table(units, logit_fn(val, designs, keep), n_boot)
        for net, d in designs.items():
            res["cells"][f"{pop}|{net}"] = cell_counts(val, d, keep)
            res["collinearity"][f"{pop}|{net}"] = collinearity(val, d, keep)
            res["balance"][f"{pop}|{net}"] = balance(d, keep)
    labels = {}
    for group, keys in (("contrasts", CONTRAST_KEYS), ("logit", LOGIT_KEYS)):
        for k in keys:
            a, nop = res[group]["all"][f"{PRIMARY}|{k}"], res[group]["no_poveda"][f"{PRIMARY}|{k}"]
            labels[k] = label(a["value"], a["ci"], nop["value"], res[group]["all"][f"{SECOND}|{k}"]["value"])
    res["labels"] = labels
    return res, designs


# ---------- part 2 ----------

def draw_probs(species, recordists, a, b):
    """Per-recording draw probability: a species with weight n^a, then one of its recordists with weight m^b
    (m = that recordist's recordings of the species), then one of that recordist's recordings uniformly.
    (a, b) = (1, 1) is recording-uniform; (0.5, 1) is the trainer's tempered draw."""
    species, recordists = np.asarray(species), np.asarray(recordists)
    n_s = Counter(species)
    m_sr = Counter(zip(species, recordists))
    w_s = {s: n ** a for s, n in n_s.items()}
    z_s = sum(w_s.values())
    z_r = defaultdict(float)
    for (s, _), m in m_sr.items():
        z_r[s] += m ** b
    return np.array([w_s[s] / z_s * m_sr[(s, r)] ** b / z_r[s] / m_sr[(s, r)] for s, r in zip(species, recordists)])


def recordist_mode_probs(recordists, power=0.5):
    """flagship.GroupBatches "recordist": a recordist with weight n^power, then one of their recordings."""
    n = Counter(recordists)
    z = sum(v ** power for v in n.values())
    return np.array([n[r] ** power / z / n[r] for r in recordists])


def pass_draws(windows, w=W, groups=BATCH_GROUPS):
    """Draws in one pass, as train_flagship sets it: ceil(windows / (W x groups)) batches of `groups` draws."""
    return math.ceil(windows / (w * groups)) * groups


def sampling_stats(p, draws, small, recordists, pairs, batch=BATCH_GROUPS, mc=MC_PASSES, seed=SEED):
    """p: per-recording draw probability. small: the recording's recordist has under SMALL_RECORDIST recordings
    of its species. recordists, pairs: integer codes per recording."""
    p = np.asarray(p, np.float64)
    if abs(p.sum() - 1) > 1e-9:
        raise ValueError("probabilities do not sum to one")
    lam = draws * p
    rel = p * len(p)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(draws, p, size=mc)
    q, qp = np.bincount(recordists, weights=p), np.bincount(pairs, weights=p)
    return {"draws_per_pass": int(draws), "uniform_draws_per_recording": rnd(draws / len(p), 3),
            "relative_median": rnd(np.median(rel), 3), "relative_p95": rnd(np.percentile(rel, 95), 3),
            "relative_max": rnd(rel.max(), 2), "expected_median": rnd(np.median(lam), 3),
            "expected_p95": rnd(np.percentile(lam, 95), 2), "expected_max": rnd(lam.max(), 2),
            "expected_over_5": int((lam > 5).sum()), "expected_over_10": int((lam > 10).sum()),
            "drawn_over_5": rnd((counts > 5).sum(1).mean(), 1), "drawn_over_10": rnd((counts > 10).sum(1).mean(), 1),
            "distinct_recordings": rnd(float((1 - (1 - p) ** draws).sum()), 1),
            "distinct_share": rnd(float((1 - (1 - p) ** draws).mean()), 4),
            "effective_recordings": rnd(1 / (p ** 2).sum(), 1),
            "small_recordist_draw_share": rnd(float(p[small].sum()), 4),
            "small_recordist_expected_mean": rnd(float(lam[small].mean()) if small.any() else float("nan"), 2),
            "recordists_per_batch": rnd(float((1 - (1 - q) ** batch).sum()), 3),
            "species_recordist_pairs_per_batch": rnd(float((1 - (1 - qp) ** batch).sum()), 3),
            "effective_recordists": rnd(1 / (q ** 2).sum(), 2), "top_recordist_draw_share": rnd(float(q.max()), 4)}


def within_species_eff(p, species, recordists, which=None):
    """Median over species (those in `which`, or all) of the effective number of recordists among the draws of
    that species: the inverse Simpson index of the recordists' shares of the species' draw probability."""
    by = defaultdict(lambda: defaultdict(float))
    for pi, s_, r in zip(p, species, recordists):
        by[s_][r] += pi
    return float(np.median([inv_simpson(v.values()) for s_, v in by.items() if which is None or s_ in which]))


def part2(rows, label_, val_species=None):
    species = [r["species"] for r in rows]
    recs = [r["recordist"] for r in rows]
    m_sr = Counter(zip(species, recs))
    small = np.array([m_sr[(s, r)] < SMALL_RECORDIST for s, r in zip(species, recs)])
    rc = {u: i for i, u in enumerate(dict.fromkeys(recs))}
    pc = {u: i for i, u in enumerate(dict.fromkeys(zip(species, recs)))}
    rcode = np.array([rc[r] for r in recs])
    pcode = np.array([pc[x] for x in zip(species, recs)])
    draws = pass_draws(sum(r["windows"] for r in rows))
    out = {"train_set": label_, "recordings": len(rows), "species": len(set(species)), "recordists": len(rc),
           "species_recordist_pairs": len(pc), "small_recordist_recordings": int(small.sum()),
           "small_recordist_recording_share": rnd(float(small.mean()), 4), "schemes": {}}
    probs = {name: draw_probs(species, recs, a, b) for name, a, b in SCHEMES}
    p = probs["recordist n^0.5, recording uniform (GroupBatches 'recordist')"] = recordist_mode_probs(recs)
    for name, q in probs.items():
        out["schemes"][name] = sampling_stats(q, draws, small, rcode, pcode)
        out["schemes"][name]["within_species_eff_recordists_median"] = rnd(within_species_eff(q, species, recs), 2)
        if val_species is not None:
            out["schemes"][name]["within_val_species_eff_recordists_median"] = rnd(
                within_species_eff(q, species, recs, set(val_species)), 2)
    n_r = Counter(recs)
    lam = draws * p
    for cut in (10, 100):
        m = np.array([n_r[r] < cut for r in recs])
        out[f"recordist_mode_mean_draws_recordist_under_{cut}"] = rnd(float(lam[m].mean()), 2) if m.any() else None
    return out


# ---------- part 3: the pool, from clips.csv ----------

def load_rule():
    return json.loads((ROOT / "config.json").read_text())["song_rule"]


def pool_windows(clips_path, keep_ids, rule):
    """Stored windows of the recordings in keep_ids -> (noise candidates, recording -> song windows). A candidate
    fails the song rule and is not mostly digital silence; rows of any other recording are skipped as read."""
    cand, song = [], defaultdict(list)
    for r in csv.DictReader(open(clips_path)):
        k = r["recording_id"]
        if k not in keep_ids:
            continue
        score, sil = float(r[rule["stat"]]), float(r["digital_silence_frac"])
        item = {"id": k, "shard": int(r["shard"]), "index": int(r["index"]), "bg_index": int(r["bg_index"]),
                "score": score, "native_sr": int(r["native_sr"])}
        if score >= rule["theta_db"] and sil < rule["silence_max"]:
            song[k].append(item)
        elif sil < rule["silence_max"]:
            cand.append(item)
    return cand, dict(song)


def pool_summary(cand, song, meta):
    """meta: recording -> {"recordist", "species"}. Counts of the candidates as a noise pool."""
    if not cand:
        return {"windows": 0, "recordings": 0, "recordists": 0}
    per_rec = Counter(w["id"] for w in cand)
    per_person = Counter(meta[w["id"]]["recordist"] for w in cand)
    cls = Counter(rate_class(w["native_sr"]) for w in cand)
    rec_cls = Counter(rate_class(w["native_sr"]) for w in {w["id"]: w for w in cand}.values())
    person_cls = defaultdict(set)
    for w in cand:
        person_cls[rate_class(w["native_sr"])].add(meta[w["id"]]["recordist"])
    species_people = defaultdict(set)
    for w in cand:
        species_people[meta[w["id"]]["species"]].add(meta[w["id"]]["recordist"])
    top = per_person.most_common(3)
    low_person = Counter(meta[w["id"]]["recordist"] for w in cand if rate_class(w["native_sr"]) == "low")
    return {"windows": len(cand), "recordings": len(per_rec), "recordists": len(per_person),
            "effective_recordists": rnd(inv_simpson(per_person.values()), 2),
            "top_recordists": [[n, c] for n, c in top], "top_recordist_window_share": rnd(top[0][1] / len(cand), 3),
            "windows_by_recordist": dict(per_person.most_common()),
            "recordings_without_song_window": sum(k not in song for k in per_rec),
            "windows_from_recordings_without_song_window": sum(c for k, c in per_rec.items() if k not in song),
            "windows_by_rate_class": dict(cls), "recordings_by_rate_class": dict(rec_cls),
            "recordists_by_rate_class": {k: len(v) for k, v in person_cls.items()},
            "low_rate_window_share": rnd(cls.get("low", 0) / len(cand), 3),
            "low_rate_top_recordists": [[n, c] for n, c in low_person.most_common(3)],
            "low_rate_effective_recordists": rnd(inv_simpson(low_person.values()), 2) if low_person else 0,
            "windows_by_native_rate": {str(k): v for k, v in sorted(Counter(w["native_sr"] for w in cand).items())},
            "species_with_own_windows": len(species_people),
            "species_with_own_windows_2_recordists": sum(len(v) >= 2 for v in species_people.values())}


def pool_by_threshold(cand, song, meta):
    out = {}
    for t in THRESHOLDS:
        out[f"score < {t:g}"] = pool_summary([w for w in cand if w["score"] < t], song, meta)
    lo, hi = STATIONARY_BAND
    out[f"{lo:g} <= score < {hi:g}"] = pool_summary([w for w in cand if lo <= w["score"] < hi], song, meta)
    out[f"score < {lo:g}"] = pool_summary([w for w in cand if w["score"] < lo], song, meta)
    return out


def score_distribution(cand):
    s = np.array([w["score"] for w in cand])
    return {"n": len(s), "percentiles": {str(q): rnd(np.percentile(s, q), 2) for q in (1, 5, 25, 50, 75, 95, 99)},
            "share_in_stationary_band": rnd(float(((s >= STATIONARY_BAND[0]) & (s < STATIONARY_BAND[1])).mean()), 3)}


def octave_present(native_sr, bands=OCT_BANDS):
    """Which of the env channels 5, 6, 7 a recording at this native rate holds (config.json's octave rule: a band
    is missing when its bottom is at or past Nyquist or its capped top is within 5% of its bottom)."""
    out = []
    for lo, hi in bands:
        dec = max(1, int(native_sr) // (4 * hi))
        nyq = native_sr / dec / 2
        top = min(hi, 0.98 * nyq)
        out.append(bool(lo < native_sr / 2 and top > 1.05 * lo))
    return tuple(out)


def signature_after_cut(sig, cut):
    """Live channels (5, 6, 7) after an ultrasound cut-off at 16, 32 or 64 kHz (flagship.ULTRA_EDGES)."""
    dead = {16: (0, 1, 2), 32: (1, 2), 64: (2,)}[cut]
    return tuple(False if i in dead else v for i, v in enumerate(sig))


def signature_shares(rates, weights=None, p_cut=ULTRA_CUT_P):
    """Share of draws by ultrasound signature, before and after the ultrasound cut-off augmentation."""
    rates = list(rates)
    w = np.ones(len(rates)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    before, after = Counter(), Counter()
    for sr, wi in zip(rates, w):
        sig = octave_present(sr)
        before[sig] += wi
        after[sig] += wi * (1 - p_cut)
        for cut in (16, 32, 64):
            after[signature_after_cut(sig, cut)] += wi * p_cut / 3
    name = {(True, False, False): SIG_44K,
            (True, True, False): "like 96 kHz (64-128k empty)", (True, True, True): "all three live",
            (False, False, False): "all three empty"}
    return {k: {name.get(s, str(s)): rnd(v, 4) for s, v in sorted(c.items(), reverse=True)}
            for k, c in (("before", before), ("after", after))}


# ---------- part 3: the mixing simulation, from the shards ----------

class Shards:
    def __init__(self):
        self.maps = {}

    def _root(self, source):
        return DATA / "spectrograms" if source == "fold1" else ECO / "spectrograms"

    def get(self, source, kind, shard):
        key = (source, kind, shard)
        if key not in self.maps:
            self.maps[key] = np.load(self._root(source) / f"{kind}_{shard:05d}.npy", mmap_mode="r")
        return self.maps[key]

    def spec(self, w):
        return np.asarray(self.get(w["source"], "spec", w["shard"])[w["index"]], np.float64)

    def bg(self, w):
        return np.asarray(self.get(w["source"], "bg", w["shard"])[w["bg_index"]], np.float64)


def band_mask(n_fft=N_FFT, sr=SR, band_hz=BAND_HZ):
    return np.fft.rfftfreq(n_fft, 1 / sr) >= band_hz


def excess_p99(spec_db, bg_db, band):
    """The song rule's statistic, as data/prepare_data.py computes it."""
    ex = (np.asarray(spec_db, np.float64) - np.asarray(bg_db, np.float64)[:, None])[band].max(axis=0)
    return float(np.percentile(np.convolve(ex, np.ones(3) / 3, "same"), 99))


def db_sum(a, b):
    """dB of the sum of two powers given in dB."""
    return 10 * np.log10(10 ** (np.asarray(a, np.float64) / 10) + 10 ** (np.asarray(b, np.float64) / 10))


def mix_gain_db(song_db, noise_db, band, snr_db):
    """Gain (dB) on the noise window so the song window's mean band power sits snr_db above the noise's."""
    ps = (10 ** (song_db[band] / 10)).mean()
    pn = (10 ** (noise_db[band] / 10)).mean()
    return float(10 * np.log10(ps / pn) - snr_db)


def pool_time(x, pool=POOL):
    t = x.shape[-1] // pool * pool
    return x[..., :t].reshape(*x.shape[:-1], t // pool, pool).mean(axis=-1)


def mix_once(song_db, song_bg, noise_db, band, snr_db):
    """One mix: (rule score of the mix against the mixed background, noise level over the song recording's own
    background in dB, mean and 95th percentile absolute error and mean signed error in dB of mixing the 8x pooled
    dB values instead of the full-resolution ones). The mixed background is the power sum of the song
    recording's background and the scaled time-median spectrum of the noise window."""
    g = mix_gain_db(song_db, noise_db, band, snr_db)
    noise_med = np.median(noise_db, axis=1)
    mixed = db_sum(song_db, noise_db + g)
    score = excess_p99(mixed, db_sum(song_bg, noise_med + g), band)
    nbr = float(10 * np.log10((10 ** ((noise_med[band] + g) / 10)).mean() / (10 ** (song_bg[band] / 10)).mean()))
    err = db_sum(pool_time(song_db), pool_time(noise_db) + g) - pool_time(mixed)
    return score, nbr, float(np.abs(err).mean()), float(np.percentile(np.abs(err), 95)), float(err.mean())


def prominence(spec_db, band, half=PROM_HALF):
    """Narrow-band prominence of a window: its time-median spectrum minus that spectrum's running median over
    +-half bins, maximum over the band bins. A steady narrow-band carrier (a continuous song) reads high; a
    smooth background reads near zero."""
    from scipy.ndimage import median_filter
    med = np.median(spec_db, axis=1)
    base = median_filter(med, size=2 * half + 1, mode="nearest")
    return float((med - base)[band].max())


def pick(windows_by_rec, n, rng):
    """n recordings in a seeded order, one of each one's windows uniformly."""
    keys = sorted(windows_by_rec)
    take = [keys[i] for i in rng.permutation(len(keys))[:n]]
    return [windows_by_rec[k][int(rng.integers(0, len(windows_by_rec[k])))] for k in take]


def training_sets(records):
    """Recording meta for the noise pool: every fold-1 train-split recording and every eco_part == train record
    (the pool may hold recordings without a song window, which the caches leave out)."""
    meta = {}
    for r in csv.DictReader(open(SPLIT)):
        if r["split"] == "train" and r["recording_id"] in records:
            rec = records[r["recording_id"]]
            meta[r["recording_id"]] = {"source": "fold1", "recordist": recordist(rec["person"]),
                                       "species": rec["species"]}
    for r in csv.DictReader(open(ECO / "records.csv", encoding="utf-8")):
        if r["eco_part"] == "train":
            meta[r["recording_id"]] = {"source": "eco", "recordist": recordist(r["recordist"]),
                                       "species": r["species"]}
    return meta


def load_pools(meta):
    rule = load_rule()
    out = {}
    for source, path in (("fold1", DATA / "clips.csv"), ("eco", ECO / "clips.csv")):
        ids = {k for k, m in meta.items() if m["source"] == source}
        cand, song = pool_windows(path, ids, rule)
        for w in cand + [x for v in song.values() for x in v]:
            w["source"] = source
        out[source] = (cand, song)
    return out


def cmd_noise_sim(a):
    from model import baselines
    baselines.check_lock("val")
    records = baselines.load_rows()
    meta = training_sets(records)
    pools = load_pools(meta)
    fold, eco = load_train(records)
    cached = {r["id"] for r in fold + eco}
    rng = np.random.default_rng(SEED)
    song_by = {k: v for s in pools.values() for k, v in s[1].items() if k in cached}
    cand_by = defaultdict(list)
    for s in pools.values():
        for w in s[0]:
            cand_by[w["id"]].append(w)
    songs = pick(song_by, a.songs, rng)
    noises = pick(cand_by, a.noises, rng)
    band = band_mask()
    sh = Shards()
    theta = load_rule()["theta_db"]

    gate = 0.0
    n_prom, n_score = [], []
    for w in noises:
        x = sh.spec(w)
        gate = max(gate, abs(excess_p99(x, sh.bg(w), band) - w["score"]))
        n_prom.append(prominence(x, band))
        n_score.append(w["score"])
    mixed = np.full((len(songs), len(SNRS)), np.nan)
    nbr, err_mean, err_p95, err_bias = (np.full_like(mixed, np.nan) for _ in range(4))
    s_prom, s_score, same_person = [], [], []
    for i, w in enumerate(songs):
        x, bg = sh.spec(w), sh.bg(w)
        gate = max(gate, abs(excess_p99(x, bg, band) - w["score"]))
        s_prom.append(prominence(x, band))
        s_score.append(w["score"])
        j = i
        for step in range(len(songs)):          # the first pool window of another recordist, cycling
            j = (i + step) % len(songs)
            if meta[noises[j]["id"]]["recordist"] != meta[w["id"]]["recordist"]:
                break
        same_person.append(meta[noises[j]["id"]]["recordist"] == meta[w["id"]]["recordist"])
        n = sh.spec(noises[j])
        for c, snr in enumerate(SNRS):
            mixed[i, c], nbr[i, c], err_mean[i, c], err_p95[i, c], err_bias[i, c] = mix_once(x, bg, n, band, snr)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(songs)} song windows mixed", flush=True)
    if gate > 0.01:
        raise SystemExit(f"the rule's score recomputed from the shards is off by {gate:.4f} dB")
    print(f"score gate passed: max |recomputed - clips.csv| {gate:.5f} dB over {len(songs) + len(noises)} windows")

    # the cache: p10 minus the level is what channel 1 minus channel 0 holds; which ultra channels are live
    by_rate = defaultdict(list)
    for r in fold + eco:
        by_rate[(r["source"], r["native_sr"])].append(r["id"])
    spec_c = {"fold1": np.load(V3 / "spec.npy", mmap_mode="r"), "eco": np.load(ECO_V3 / "spec.npy", mmap_mode="r")}
    env_c = {"fold1": np.load(V3 / "env.npy", mmap_mode="r"), "eco": np.load(ECO_V3 / "env.npy", mmap_mode="r")}
    row0 = {}
    for source, path in (("fold1", V3 / "index.csv"), ("eco", ECO_V3 / "index.csv")):
        for r in csv.DictReader(open(path)):
            if r["part"] == "train":
                row0.setdefault((source, r["recording_id"]), int(r["row"]))
    env_check, const_std, mean_gap = [], [], []
    for (source, sr), ids in sorted(by_rate.items()):
        take = [ids[i] for i in rng.permutation(len(ids))[:5]]
        for k in take:
            e = np.asarray(env_c[source][row0[(source, k)]][5:8], np.float32)
            live = tuple(bool(np.any(c != 0)) for c in e)
            env_check.append((source, sr, k, live, octave_present(sr)))
            s = np.asarray(spec_c[source][row0[(source, k)]], np.float32)
            d = s[1] - s[0]
            const_std.append(float(d.std(axis=1).max()))
            mean_gap.append(float(d.mean()))
    bad = [x for x in env_check if x[3] != x[4]]
    print(f"ultra channels: {len(env_check)} recordings checked, {len(bad)} differ from the rate rule")
    for x in bad[:10]:
        print("  differs:", x)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "noise_sim.npz", snrs=np.array(SNRS), mixed=mixed, nbr=nbr, err_mean=err_mean, err_p95=err_p95,
             err_bias=err_bias, song_score=np.array(s_score), song_prom=np.array(s_prom),
             song_ids=np.array([w["id"] for w in songs]), noise_score=np.array(n_score),
             noise_prom=np.array(n_prom), noise_ids=np.array([w["id"] for w in noises]),
             noise_has_song=np.array([any(w["id"] in s[1] for s in pools.values()) for w in noises]),
             noise_rate=np.array([w["native_sr"] for w in noises]), same_person=np.array(same_person),
             theta=np.array(theta), gate=np.array(gate), env_checked=np.array(len(env_check)),
             env_differs=np.array(len(bad)),
             env_rates=np.array(sorted({f"{x[1]}:{''.join('1' if v else '0' for v in x[3])}" for x in env_check})),
             ch_diff_time_std_max=np.array(max(const_std)), ch_diff_mean_abs_max=np.array(np.abs(mean_gap).max()))
    print(f"wrote {CACHE / 'noise_sim.npz'}")


def sim_summary(path=None):
    z = dict(np.load(path or CACHE / "noise_sim.npz", allow_pickle=False))
    theta = float(z["theta"])
    still = z["mixed"] >= theta
    lowhalf = z["song_score"] < np.median(z["song_score"])
    lo, hi = STATIONARY_BAND
    bands = {"all": np.ones(len(z["noise_score"]), bool),
             f"{lo:g} <= score < {hi:g}": (z["noise_score"] >= lo) & (z["noise_score"] < hi),
             f"score < {lo:g}": z["noise_score"] < lo, f"score >= {hi:g}": z["noise_score"] >= hi,
             "recording has no song window": ~z["noise_has_song"]}
    prom = {k: {"windows": int(m.sum()), "median": rnd(np.median(z["noise_prom"][m]), 2) if m.any() else None,
                "share_over_6_db": rnd(float((z["noise_prom"][m] >= 6).mean()), 3) if m.any() else None,
                "share_over_10_db": rnd(float((z["noise_prom"][m] >= 10).mean()), 3) if m.any() else None}
            for k, m in bands.items()}
    prom["song windows (scale)"] = {"windows": len(z["song_prom"]), "median": rnd(np.median(z["song_prom"]), 2),
                                    "share_over_6_db": rnd(float((z["song_prom"] >= 6).mean()), 3),
                                    "share_over_10_db": rnd(float((z["song_prom"] >= 10).mean()), 3)}
    return {"song_windows": int(still.shape[0]), "noise_windows_measured": int(len(z["noise_score"])),
            "pairs_same_recordist": int(z["same_person"].sum()), "score_gate_max_abs_db": rnd(float(z["gate"]), 5),
            "clean_song_score_median": rnd(np.median(z["song_score"]), 1),
            "by_snr": {str(int(s)): {"still_song": rnd(float(still[:, c].mean()), 3),
                                     "still_song_weaker_half": rnd(float(still[lowhalf, c].mean()), 3),
                                     "median_score": rnd(np.median(z["mixed"][:, c]), 1),
                                     "noise_over_own_background_db_median": rnd(np.median(z["nbr"][:, c]), 1),
                                     "pooled_mix_abs_error_db_mean": rnd(z["err_mean"][:, c].mean(), 3),
                                     "pooled_mix_abs_error_db_p95": rnd(np.median(z["err_p95"][:, c]), 3),
                                     "pooled_mix_signed_error_db_mean": rnd(z["err_bias"][:, c].mean(), 3)}
                       for c, s in enumerate(z["snrs"])},
            "prominence": prom,
            "cache_checks": {"ultra_recordings_checked": int(z["env_checked"]),
                             "ultra_differs_from_rate_rule": int(z["env_differs"]),
                             "live_ultra_channels_by_rate": [str(x) for x in z["env_rates"]],
                             "channel1_minus_channel0_time_std_max_db": rnd(float(z["ch_diff_time_std_max"]), 4),
                             "channel1_minus_channel0_mean_abs_max_db": rnd(float(z["ch_diff_mean_abs_max"]), 4)}}


def part3(records, fold, eco, val):
    meta = training_sets(records)
    pools = load_pools(meta)
    out = {"rule": load_rule(), "thresholds": list(THRESHOLDS), "stationary_band": list(STATIONARY_BAND), "sets": {}}
    for source, name in (("fold1", "fold-1 train"), ("eco", "ECO-train")):
        cand, song = pools[source]
        ids = {k for k, m in meta.items() if m["source"] == source}
        stored = set(song) | {w["id"] for w in cand}
        out["sets"][name] = {"training_recordings": len(ids), "recordings_with_a_song_window": len(song),
                             "recordists_in_set": len({meta[k]["recordist"] for k in stored}),
                             "song_windows": sum(len(v) for v in song.values()),
                             "score": score_distribution(cand), "pool": pool_by_threshold(cand, song, meta)}
    both = pools["fold1"][0] + pools["eco"][0]
    song_both = {**pools["fold1"][1], **pools["eco"][1]}
    out["sets"]["combined"] = {"score": score_distribution(both), "pool": pool_by_threshold(both, song_both, meta)}
    out["storage"] = {"pool_windows": len(both), "full_resolution_gb": rnd(len(both) * 129 * 3442 * 2 / 1e9, 2),
                      "pooled_8x_gb": rnd(len(both) * 129 * 430 * 2 / 1e9, 2)}       # float16, one dB channel
    sig = {}
    for name, rows in (("combined", fold + eco), ("fold-1 train", fold), ("ECO-train", eco)):
        rates = [r["native_sr"] for r in rows]
        n_s = Counter(r["species"] for r in rows)
        sig[name] = {"recording-uniform draws": signature_shares(rates),
                     "tempered draws": signature_shares(rates, [n_s[r["species"]] ** -0.5 for r in rows]),
                     "low_rate_recording_share": rnd(float(np.mean([rate_class(x) == "low" for x in rates])), 4)}
    sig["fold-1 val (no augmentation)"] = {
        "recordings": signature_shares([int(records[k]["native_sr"]) for k in val["ids"]])["before"],
        "low_rate_recording_share": rnd(float((val["rate"] == "low").mean()), 4)}
    out["ultrasound_signature"] = sig
    if (CACHE / "noise_sim.npz").exists():
        out["mixing_simulation"] = sim_summary()
    return out


# ---------- tables ----------

def _ci(v, scale=100.0, digits=1):
    if v is None or v.get("value") is None:
        return "none"
    s = f"{v['value'] * scale:+.{digits}f}"
    if v.get("ci"):
        s += f" [{v['ci'][0] * scale:+.{digits}f}, {v['ci'][1] * scale:+.{digits}f}]"
    return s


def _level(v):
    return f"{v['value'] * 100:.1f} [{v['ci'][0] * 100:.1f}, {v['ci'][1] * 100:.1f}]"


def summary(res):
    """The headline numbers, pulled from the results (points or log-odds with 95% ranges, and labels)."""
    p1, p2, p3 = res["part1"], res["part2"]["combined"]["schemes"], res["part3"]
    c, lg, lab = p1["contrasts"], p1["logit"], p1["labels"]
    pick_ = lambda g, k: {"all": g["all"][f"{PRIMARY}|{k}"], "without_poveda": g["no_poveda"][f"{PRIMARY}|{k}"],
                          "second_network": g["all"][f"{SECOND}|{k}"], "label": lab[k]["label"],
                          "failed": lab[k]["failed"]}
    separated = lab["D|pooled"]["label"] == "finding" or lab["Q|pooled"]["label"] == "finding"
    keep = ("relative_median", "relative_p95", "relative_max", "expected_max", "drawn_over_5", "drawn_over_10",
            "distinct_share", "effective_recordings", "small_recordist_draw_share", "small_recordist_expected_mean",
            "recordists_per_batch", "effective_recordists", "within_val_species_eff_recordists_median")
    pool = p3["sets"]["combined"]["pool"]
    sig = p3["ultrasound_signature"]["combined"]["recording-uniform draws"]
    sig_val = p3["ultrasound_signature"]["fold-1 val (no augmentation)"]["recordings"]
    temp_max = p2["species n^0.5, recording uniform (stage 1 now)"]["expected_max"]
    hier = [n for n, a, b in SCHEMES if b < 1]
    out = {"part1": {"separated_by_a_stratified_finding": separated,
                     "verdict": "quantity and diversity are separated by a stratified finding" if separated else
                     "not separated: neither stratified contrast is a finding for the primary network",
                     "diversity_at_fixed_quantity_points": pick_(c, "D|pooled"),
                     "quantity_at_fixed_diversity_points": pick_(c, "Q|pooled"),
                     "logit_recordings_per_doubling": pick_(lg, "full|x_n"),
                     "logit_eff_recordists_per_doubling": pick_(lg, "full|x_eff"),
                     "logit_rate_common": pick_(lg, "full|common"),
                     "recordist_balanced_logit_recordings": pick_(lg, "full_balanced|x_n"),
                     "recordist_balanced_logit_eff_recordists": pick_(lg, "full_balanced|x_eff"),
                     "r_log_recordings_log_eff_recordists_over_val_species": {
                         net: p1["collinearity"][f"all|{net}"]["r_log_species"] for net in NETS}},
           "part2": {"schemes": {name: {k: s[k] for k in keep} for name, s in p2.items()},
                     "draws_per_pass": p2["recording-uniform (stages 2, 3 now)"]["draws_per_pass"],
                     "hierarchical_versions_within_the_tempered_stage_max_draws": [
                         n for n in hier if p2[n]["expected_max"] <= temp_max + 1e-9]},
           "part3": {"pool": {t: {k: q.get(k) for k in ("windows", "recordings", "recordists", "effective_recordists",
                                                         "low_rate_window_share", "recordists_by_rate_class",
                                                         "low_rate_effective_recordists")}
                              for t, q in pool.items()},
                     "ultrasound_signature_like_44k_share": {
                         "combined train, recording-uniform draws, before augmentation": sig["before"].get(SIG_44K),
                         "combined train, recording-uniform draws, after augmentation": sig["after"].get(SIG_44K),
                         "combined train, after augmentation, all three empty": sig["after"].get("all three empty"),
                         "fold-1 val": sig_val.get(SIG_44K)}}}
    out["part3"]["mixing_needs"] = [
        "an absolute level: the cache holds dB relative to each recording's background and level, neither stored",
        "the full-resolution shards, or each recording's background and level stored beside the cache",
        "a rule for the mixed recording's background and level, which rise with the noise",
        "the same noise in the eight envelope channels",
        "pool windows are in the shards only: the caches hold song windows"]
    if "mixing_simulation" in p3:
        ms = p3["mixing_simulation"]
        out["part3"]["still_song_by_snr_db"] = {k: v["still_song"] for k, v in ms["by_snr"].items()}
        out["part3"]["prominence_share_over_6_db"] = {k: v["share_over_6_db"] for k, v in ms["prominence"].items()}
    return out


def _row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _head(*cols):
    return [_row(*cols), "|" + "---|" * len(cols)]


def _label(lab):
    if lab is None:
        return "second network"
    return lab["label"] + (" (" + "; ".join(lab["failed"]) + ")" if lab["failed"] else "")


CONTRAST_NAMES = {"D|pooled": "D: more effective recordists at fixed recordings",
                  "Q|pooled": "Q: more recordings at fixed effective recordists",
                  "D_species|pooled": "D, eligible species, species-balanced",
                  "Q_species|pooled": "Q, eligible species, species-balanced",
                  "eff_raw": "top minus bottom tertile of effective recordists, unstratified",
                  "count_raw": "recordings 100+ minus <20, unstratified",
                  "rate_high_minus_low": "val recordings above 48 kHz minus those at 44.1/48 kHz"}


def tables_part1(res, val, profs, designs):
    p1 = res["part1"]
    c_all, c_nop = p1["contrasts"]["all"], p1["contrasts"]["no_poveda"]
    L = ["## Part 1: stratified contrasts", ""] + _head("contrast", "network", "all val", "without Poveda", "label")
    for k, nm in CONTRAST_NAMES.items():
        for net in NETS:
            L.append(_row(nm, net, _ci(c_all[f"{net}|{k}"]), _ci(c_nop[f"{net}|{k}"]),
                          _label(p1["labels"][k] if net == PRIMARY else None)))
    L += ["", "### Per band (all val; cells: species / val recordings / val recordists)", ""]
    for net, d in designs.items():
        cells = p1["cells"][f"all|{net}"]
        for key, what, labels in (("D", "bands of train recordings", [b[0] for b in COUNT_BANDS]),
                                  ("Q", "bands of effective recordists", [b[0] for b in d["eff_bands"]])):
            L += [f"{net}, contrast {key} ({what}):", ""] + _head("band", "above minus rest", "above", "rest")
            for b, lab in enumerate(labels):
                hi, lo = cells[f"{key}|{lab}|above"], cells[f"{key}|{lab}|rest"]
                L.append(_row(lab, _ci(c_all[f"{net}|{key}|band{b}"]),
                              f"{hi['species']} / {hi['val_recordings']} / {hi['val_recordists']}",
                              f"{lo['species']} / {lo['val_recordings']} / {lo['val_recordists']}"))
            L.append("")
    L += ["Balance of the stratified cells (mean over bands of above minus rest, in doublings; all val species):", ""]
    L += _head("network", "contrast", "gap in effective recordists", "gap in train recordings")
    for net in NETS:
        for key in ("D", "Q"):
            g = p1["balance"][f"all|{net}"][key]
            L.append(_row(net, key, f"{g['gap_log2_eff_recordists']:+.2f}", f"{g['gap_log2_recordings']:+.2f}"))
    L += ["", "Recordist-balanced top-1 by the val recording's native rate (all val):", ""]
    L += _head("network", "44.1/48 kHz", "above 48 kHz")
    for net in NETS:
        L.append(_row(net, _level(c_all[f"{net}|top1_low_rate"]), _level(c_all[f"{net}|top1_high_rate"])))
    L += ["", "## Part 1: logistic model (log-odds per doubling; rate_common per 0/1 step)", ""]
    L += _head("model", "term", "network", "all val", "without Poveda", "label")
    for k in LOGIT_KEYS:
        model, term = k.split("|")
        for net in NETS:
            a, b = p1["logit"]["all"][f"{net}|{k}"], p1["logit"]["no_poveda"][f"{net}|{k}"]
            L.append(_row(model, term, net, _ci(a, 1, 2), _ci(b, 1, 2),
                          _label(p1["labels"][k] if net == PRIMARY else None)))
    L += ["", "## Part 1: how far the predictors move together", ""]
    L += _head("population, network", "species", "r of logs over species", "r over val recordings",
               "variance inflation", "median split (both high / count only / effective only / both low)",
               "rate_common share", "r(rate_common, high-rate)")
    for k, c in p1["collinearity"].items():
        m = c["median_split_species"]
        L.append(_row(k.replace("|", ", "), c["species"], c["r_log_species"], c["r_log_recordings"],
                      c["vif_recordings"],
                      f"{m['both_high']} / {m['count_high_only']} / {m['eff_high_only']} / {m['both_low']}",
                      c["rate_common_share"], c["r_rate_common_vs_high_rate"]))
    L += ["", "## Part 1: per val species", "",
          "Train columns: combined (fold-1 train plus ECO-train), then fold-1 train alone in brackets. "
          "Top-1 only for species with 5 or more val recordings; * marks one val recordist.", ""]
    L += _head("species", "recordings", "recordists", "effective recordists", "top recordist share", "dates", "sites",
               "44.1/48 kHz share", "val n", "val recordists", *NETS)
    pc, pf = profs["combined"], profs["fold1"]
    for s in sorted(set(val["species"]), key=lambda s: -pc[s]["recordings"]):
        m = val["species"] == s
        a, f = pc[s], pf[s]
        nrec = len(set(val["units"][m]))
        both = lambda k, fmt="{}": f"{fmt.format(a[k])} ({fmt.format(f[k])})"
        L.append(_row(s, both("recordings"), both("recordists"), both("eff_recordists", "{:.2f}"),
                      both("top_recordist_share", "{:.2f}"), both("dates"), both("sites"),
                      both("low_rate_share", "{:.2f}"), int(m.sum()), f"{nrec}{'*' if nrec == 1 else ''}",
                      *[f"{val['ok'][n][m].mean() * 100:.1f}" if m.sum() >= MIN_N else "" for n in NETS]))
    return L + [""]


def tables_part2(res):
    L = ["## Part 2: draws per recording per pass", ""]
    for key in ("combined", "fold1"):
        p2 = res["part2"][key]
        L += [f"### {p2['train_set']}: {p2['recordings']} recordings, {p2['species']} species, "
              f"{p2['recordists']} recordists, {p2['species_recordist_pairs']} species-recordist pairs; "
              f"{p2['small_recordist_recordings']} recordings ({p2['small_recordist_recording_share'] * 100:.1f}%) "
              f"from a recordist with under {SMALL_RECORDIST} of that species", ""]
        L += _head("scheme", "relative to uniform: median / p95 / max", "expected draws: p95 / max",
                   "recordings drawn over 5 / over 10 (mean of simulated passes)", "expected over 5 / over 10",
                   "distinct recordings in a pass (share)", "effective recordings", "draw share to small recordists",
                   "mean draws of a small-recordist recording", "recordists per batch of 8", "effective recordists",
                   "top recordist's draw share", "effective recordists inside a val species (median)")
        for name, s in p2["schemes"].items():
            L.append(_row(name, f"{s['relative_median']:.2f} / {s['relative_p95']:.2f} / {s['relative_max']:.1f}",
                          f"{s['expected_p95']:.1f} / {s['expected_max']:.1f}",
                          f"{s['drawn_over_5']:.0f} / {s['drawn_over_10']:.0f}",
                          f"{s['expected_over_5']} / {s['expected_over_10']}",
                          f"{s['distinct_recordings']:.0f} ({s['distinct_share'] * 100:.1f}%)",
                          f"{s['effective_recordings']:.0f}", f"{s['small_recordist_draw_share'] * 100:.1f}%",
                          f"{s['small_recordist_expected_mean']:.2f}", f"{s['recordists_per_batch']:.2f}",
                          f"{s['effective_recordists']:.1f}", f"{s['top_recordist_draw_share'] * 100:.1f}%",
                          f"{s['within_val_species_eff_recordists_median']:.2f}"))
        L.append("")
    return L


def tables_part3(res):
    p3 = res["part3"]
    L = ["## Part 3: noise pool by score threshold", ""]
    L += _head("set", "windows kept", "windows", "recordings", "recordists", "effective recordists",
               "top recordist's window share", "44.1/48 kHz windows (share)",
               "44.1/48 kHz recordings / recordists (effective)", "windows from recordings with no song window",
               "species with own windows (2+ recordists)")
    for name, s in p3["sets"].items():
        for t, q in s["pool"].items():
            if not q["windows"]:
                L.append(_row(name, t, 0, 0, 0, "", "", "", "", "", ""))
                continue
            low = q["windows_by_rate_class"].get("low", 0)
            L.append(_row(name, t, q["windows"], q["recordings"], q["recordists"], q["effective_recordists"],
                          f"{q['top_recordist_window_share'] * 100:.0f}% ({q['top_recordists'][0][0]})",
                          f"{low} ({q['low_rate_window_share'] * 100:.0f}%)",
                          f"{q['recordings_by_rate_class'].get('low', 0)} / "
                          f"{q['recordists_by_rate_class'].get('low', 0)} ({q['low_rate_effective_recordists']})",
                          q["windows_from_recordings_without_song_window"],
                          f"{q['species_with_own_windows']} ({q['species_with_own_windows_2_recordists']})"))
    L += ["", "Score percentiles of the pool (dB):", ""] + _head("set", *[f"p{q}" for q in (1, 5, 25, 50, 75, 95, 99)])
    for name, s in p3["sets"].items():
        L.append(_row(name, *s["score"]["percentiles"].values()))
    L.append("")
    if "mixing_simulation" in p3:
        ms = p3["mixing_simulation"]
        L += ["## Part 3: mixing simulation", ""]
        L += _head("SNR (dB)", "still song", "still song, weaker half", "median score (dB)",
                   "noise over the recording's own background (dB, median)",
                   "pooled-mix error: mean abs / p95 abs / mean signed (dB)")
        for s, v in ms["by_snr"].items():
            L.append(_row(s, f"{v['still_song'] * 100:.1f}%", f"{v['still_song_weaker_half'] * 100:.1f}%",
                          v["median_score"], f"{v['noise_over_own_background_db_median']:+.1f}",
                          f"{v['pooled_mix_abs_error_db_mean']:.2f} / {v['pooled_mix_abs_error_db_p95']:.2f} / "
                          f"{v['pooled_mix_signed_error_db_mean']:+.2f}"))
        L += [""] + _head("windows", "n", "median prominence (dB)", "share at 6 dB or more", "share at 10 dB or more")
        for k, v in ms["prominence"].items():
            if v["windows"]:
                L.append(_row(k, v["windows"], v["median"], f"{v['share_over_6_db'] * 100:.0f}%",
                              f"{v['share_over_10_db'] * 100:.0f}%"))
        L.append("")
    L += ["## Part 3: ultrasound signature of draws (which of the 16-32k, 32-64k, 64-128k envelope channels are live)",
          ""] + _head("set, draws", "stage", "like 44.1/48 kHz", "like 96 kHz", "all three live", "all three empty")
    cols = (SIG_44K, "like 96 kHz (64-128k empty)", "all three live", "all three empty")
    for name, s in p3["ultrasound_signature"].items():
        for kind, v in s.items():
            if not isinstance(v, dict):
                continue
            for stage, c in (v.items() if "before" in v else (("as recorded", v),)):
                L.append(_row(f"{name}, {kind}", stage, *[f"{c.get(k, 0) * 100:.1f}%" for k in cols]))
    return L


def tables(res, val, profs, designs):
    L = ["# Diversity read: tables", "",
         "Ranges are 95% recordist-bootstrap ranges (2,000 draws). Contrasts in points.", ""]
    return "\n".join(L + tables_part1(res, val, profs, designs) + tables_part2(res) + tables_part3(res)) + "\n"


# ---------- commands ----------

def cmd_read(a):
    from model import baselines
    baselines.check_lock("val")
    records = baselines.load_rows()
    fold, eco = load_train(records)
    val = load_val(records)
    train_people = {r["recordist"] for r in fold + eco}
    if train_people & set(val["units"]):
        raise SystemExit("a val recordist is in train")
    profs = {"combined": profile(fold + eco), "fold1": profile(fold)}
    p1, designs = part1(val, profs, a.boot)
    res = {"rules": {"n_boot": a.boot, "seed": SEED, "min_val_recordings": MIN_N, "min_val_recordists": MIN_RECORDISTS,
                     "low_rate_max_hz": LOW_RATE_MAX, "site_decimals": SITE_DECIMALS, "common_share": COMMON_SHARE,
                     "networks": NETS},
           "train_sets": {k: {"recordings": len(v), "species": len({r["species"] for r in v}),
                              "recordists": len({r["recordist"] for r in v}), "windows": sum(r["windows"] for r in v),
                              "low_rate_share": rnd(sum(rate_class(r["native_sr"]) == "low" for r in v) / len(v), 4),
                              "recordings_per_recordist_top5": Counter(r["recordist"] for r in v).most_common(5)}
                          for k, v in (("combined", fold + eco), ("fold1", fold), ("eco_train", eco))},
           "val": {"recordings": len(val["ids"]), "low_rate_share": rnd(float((val["rate"] == "low").mean()), 4),
                   "top1": {n: rnd(float(val["ok"][n].mean())) for n in NETS}},
           "part1": p1, "part2": {"combined": part2(fold + eco, "fold-1 train plus ECO-train", val["species"]),
                                  "fold1": part2(fold, "fold-1 train", val["species"])},
           "part3": part3(records, fold, eco, val),
           "species_profiles": profs}
    res = {"summary": summary(res), **res}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    (out / "tables.md").write_text(tables(res, val, profs, designs))
    print(f"wrote {out / 'results.json'} and {out / 'tables.md'}")
    for k, v in p1["labels"].items():
        print(f"  {k}: {p1['contrasts']['all'].get(f'{PRIMARY}|{k}') or p1['logit']['all'].get(f'{PRIMARY}|{k}')} {v}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("noise-sim")
    s.add_argument("--songs", type=int, default=N_SONG)
    s.add_argument("--noises", type=int, default=N_NOISE)
    s.set_defaults(fn=cmd_noise_sim)
    r = sub.add_parser("read")
    r.add_argument("--out", default=str(OUT))
    r.add_argument("--boot", type=int, default=N_BOOT)
    r.set_defaults(fn=cmd_read)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
