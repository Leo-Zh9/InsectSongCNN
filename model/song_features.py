"""Which song characteristics carry air temperature within a species? CPU only, fold-1 TRAIN recordings only.

    uv run --offline python -m model.song_features            # features (cached) + evaluation + label audit

Val is never read: every number here comes from recordist-disjoint cross-validation inside fold-1 train, so no
choice is made on val. The test set is not in the v3 cache.

Measurements per stored 5 s window (up to 8 windows per recording, the v3 cache), then the median per recording:
- rhythm: pulse rate (autocorrelation peak inside the species' own band, as B2), chirp rate (0.4 to 8 Hz), and
  the strongest repetition rate and its strength in four bands (0.4-2, 2-10, 10-50, 50-250 Hz);
- timing, from sound events cut at halfway (in dB) between the envelope's p10 and p99, on the envelope channel
  with the most contrast: pulse duration, pulse period, chirp duration, pause between chirps, pulses per chirp,
  duty (share of time sounding), singing share (chirp / (chirp + pause));
- variability: spread of pulse periods (IQR / median), window-to-window spread of the pulse rate;
- spectrum, from the loudest quarter of frames: carrier (interpolated peak, 1 to 22 kHz), centroid, bandwidth
  (width at -10 dB around the peak), second harmonic level;
- amplitude: where in a pulse its peak falls (rise share), level change from a chirp's first to last pulse.

Models, all given the true species, all fitted only on the training folds (5 recordist-disjoint folds; persons
and leak groups kept whole; settings picked by 3 inner folds of the training part):
- M0 species mean (genus, family, overall when the species is unseen);
- M1 B2-style: species mean + per-family slope on the species-demeaned log pulse rate;
- M2 ridge on every species-demeaned feature, family-specific coefficients for families with 100+ recordings;
- M3 nearest neighbours inside the species, distance weighted by the ridge's coefficient sizes;
- M4 reference template: each species' template is its mean song; a family-shared shift per °C for every feature
  (forward model x = template + b T), inverted with the species' temperature spread as the prior;
- M5 as M4 with species-specific shifts per °C, shrunk toward the family's.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from model import baselines, flagship, metrics, thermal

ENV_SR = 2_000
SPEC_HZ = 44_100 / 256
PER_REC = 8
FAST_LAGS = 251                                  # lags 0..250 samples: 8 Hz and up
BANDS = ((0.4, 2.0), (2.0, 10.0), (10.0, 50.0), (50.0, 250.0))
OUT = flagship.CACHE / "song_features.npz"
REPORT = flagship.CACHE / "song_eval.json"
N_FOLDS, N_INNER = 5, 3
N_BOOT = 1_000
FAMILY_MIN = 100

GROUPS = {
    "rate": ["fast", "slow", "r1", "r2", "r3", "r4"],
    "timing": ["pulse_dur", "period", "chirp_dur", "pause", "ppc", "duty", "sing"],
    "variability": ["h1", "h2", "h3", "h4", "period_cv", "rate_var"],
    "spectrum": ["carrier", "centroid", "bandwidth", "harmonic"],
    "amplitude": ["rise", "amp_change"],
}
FEATURES = [f for g in GROUPS.values() for f in g]
LOGGED = {"fast", "slow", "r1", "r2", "r3", "r4", "pulse_dur", "period", "chirp_dur", "pause", "ppc", "period_cv",
          "carrier", "centroid", "bandwidth"}


# ---------- measurement ----------

def band_peak(ac, lo, hi):
    """(rate, strength) of the highest local autocorrelation peak with lag inside [1/hi, 1/lo] s."""
    a, b = max(int(ENV_SR / hi), 1), min(int(math.ceil(ENV_SR / lo)), len(ac) - 2)
    if b <= a:
        return None, 0.0
    k = np.arange(a, b + 1)
    k = k[(ac[k] > ac[k - 1]) & (ac[k] >= ac[k + 1])]
    if not len(k):
        return None, 0.0
    j = k[np.argmax(ac[k])]
    h = float(ac[j])
    return (ENV_SR / j if h >= baselines.R_MIN else None), h


def events(x):
    """Sound events of a dB envelope: (starts, ends, peak index per event), or None when contrast is too low."""
    x = np.convolve(x, np.ones(4) / 4, mode="same")
    p10, p99 = np.percentile(x, [10, 99])
    if p99 - p10 < 6:
        return None
    on = x > (p10 + p99) / 2
    d = np.diff(on.astype(np.int8), prepend=0, append=0)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(s) > 1:                                      # merge gaps under 1 ms
        keep = np.concatenate([[True], s[1:] - e[:-1] > 2])
        s, e = s[keep], np.concatenate([e[:-1][keep[1:]], e[-1:]])
    long = e - s >= 2
    s, e = s[long], e[long]
    if len(s) < 4:
        return None
    pk = np.array([a + int(np.argmax(x[a:b])) for a, b in zip(s, e)])
    return s, e, pk, x


def timing(x, n):
    out = {}
    ev = events(x)
    if ev is None:
        return out
    s, e, pk, xs = ev
    inner = (s > 0) & (e < n)
    dur = (e - s)[inner] / ENV_SR
    if len(dur) >= 3:
        out["pulse_dur"] = float(np.median(dur))
    ioi = np.diff(s) / ENV_SR
    out["period"] = float(np.median(ioi))
    q1, q3 = np.percentile(ioi, [25, 75])
    out["period_cv"] = float((q3 - q1) / np.median(ioi)) if np.median(ioi) > 0 else None
    out["duty"] = float(np.sum(e - s) / n)
    big = (e - s) >= 10
    if big.sum() >= 3:
        out["rise"] = float(np.median((pk - s)[big] / (e - s)[big]))
    gaps = s[1:] - e[:-1]
    cut = max(3 * np.median(gaps), 40)
    split = np.flatnonzero(gaps > cut)
    if len(split) >= 2 and len(split) < len(gaps):
        first = np.concatenate([[0], split + 1])
        last = np.concatenate([split, [len(s) - 1]])
        whole = slice(1, len(first) - 1)                # chirps cut by the window edges are dropped
        cd = (e[last] - s[first])[whole] / ENV_SR
        pc = (last - first + 1)[whole]
        if len(cd):
            out["chirp_dur"] = float(np.median(cd))
            out["ppc"] = float(np.median(pc))
            out["pause"] = float(np.median(gaps[split]) / ENV_SR)
            out["sing"] = out["chirp_dur"] / (out["chirp_dur"] + out["pause"])
            amp = [xs[pk[b]] - xs[pk[a]] for a, b in zip(first[whole], last[whole]) if b - a >= 2]
            if amp:
                out["amp_change"] = float(np.median(amp))
    return out


def spectrum(spec_db):
    p = 10 ** (spec_db.astype(np.float64) / 10)
    fe = p.mean(axis=0)
    loud = fe >= np.percentile(fe, 75)
    s = p[:, loud].mean(axis=1)
    lo = int(1_000 / SPEC_HZ) + 1
    k = lo + int(np.argmax(s[lo:-1]))
    a, b, c = np.log(s[k - 1:k + 2] + 1e-12)
    den = a - 2 * b + c
    delta = 0.5 * (a - c) / den if den < 0 else 0.0
    out = {"carrier": (k + float(np.clip(delta, -0.5, 0.5))) * SPEC_HZ}
    f = np.arange(len(s)) * SPEC_HZ
    out["centroid"] = float((f[lo:] * s[lo:]).sum() / s[lo:].sum())
    above = s >= s[k] / 10
    i, j = k, k
    while i > lo and above[i - 1]:
        i -= 1
    while j < len(s) - 1 and above[j + 1]:
        j += 1
    out["bandwidth"] = (j - i + 1) * SPEC_HZ
    if 2 * k + 1 < len(s):
        out["harmonic"] = float(10 * np.log10(s[2 * k - 1:2 * k + 2].max() / s[k]))
    return out


def recording(env, spec, rows):
    """Per-window measures for one recording (rows: cache rows). Returns (list of dicts, list of short ACFs)."""
    e = np.asarray(env[rows], dtype=np.float64)                  # (w, 8, T)
    contrast = (np.percentile(e, 99, axis=2) - np.percentile(e, 10, axis=2)).mean(axis=0)
    ch = int(np.argmax(contrast))
    wins, acs = [], []
    for i, row in enumerate(rows):
        x = e[i, ch]
        ac = thermal.acf(10 ** (x / 10))
        m = {}
        if ac is not None:
            acs.append(ac[:FAST_LAGS].astype(np.float32))
            m["slow"] = thermal.peak(ac, *thermal.SLOW)
            for j, (lo, hi) in enumerate(BANDS, 1):
                m[f"r{j}"], m[f"h{j}"] = band_peak(ac, lo, hi)
        m.update(timing(x, len(x)))
        m.update(spectrum(np.asarray(spec[row, 0])))
        wins.append(m)
    return wins, acs


def measure(cache, ids, rows_meta):
    spec, env = cache.spec, cache.env
    per, acs_all = {}, {}
    for n, k in enumerate(ids):
        rr = cache.rec_rows[k]
        pick = rr if len(rr) <= PER_REC else [rr[i] for i in np.linspace(0, len(rr) - 1, PER_REC).astype(int)]
        per[k], acs_all[k] = recording(env, spec, pick)
        if n % 1000 == 0:
            print(f"  measured {n}/{len(ids)}", flush=True)
    first = defaultdict(list)                                    # species pulse band, as B2 (no labels used)
    for k, a in acs_all.items():
        r = [p for p in (thermal.peak(x, *thermal.FAST) for x in a) if p is not None]
        if r:
            first[rows_meta[k]["species"]].append(float(np.median(r)))
    med = {s: float(np.median(v)) for s, v in first.items()}
    X = np.full((len(ids), len(FEATURES)), np.nan)
    for i, k in enumerate(ids):
        m = med.get(rows_meta[k]["species"])
        fast = [p for p in (thermal.peak(x, m / baselines.BAND, m * baselines.BAND) for x in acs_all[k])
                if p is not None] if m else []
        for j, f in enumerate(FEATURES):
            if f == "fast":
                v = [x for x in fast]
            elif f == "rate_var":
                v = [] if len(fast) < 3 else [float(np.median(np.abs(np.log(fast) - np.median(np.log(fast)))))]
            else:
                v = [w[f] for w in per[k] if w.get(f) is not None]
            if v:
                val = float(np.median(v))
                if f in LOGGED:
                    val = math.log(val) if val > 0 else np.nan
                X[i, j] = val
    return X


# ---------- evaluation ----------

def folds(rows, ids, n, seed):
    """Components of person + leak group, dealt into n folds of similar size."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in ids:
        a, b = find(("p", rows[k]["person"])), find(("g", rows[k]["group"]))
        parent[a] = b
    comp = defaultdict(list)
    for i, k in enumerate(ids):
        comp[find(("p", rows[k]["person"]))].append(i)
    rng = np.random.default_rng(seed)
    order = sorted(comp.values(), key=lambda v: (-len(v), rng.random()))
    size, out = np.zeros(n), np.zeros(len(ids), int)
    for v in order:
        f = int(np.argmin(size))
        out[v] = f
        size[f] += len(v)
    return out


class Fold:
    """Species means of temperature and of every feature from the training part; deviations for any rows."""

    def __init__(self, X, y, meta, tr):
        self.meta = meta
        self.mt = {}
        for key in ("species", "genus", "family"):
            g = defaultdict(list)
            for i in tr:
                g[meta[i][key]].append(y[i])
            self.mt[key] = {s: float(np.mean(v)) for s, v in g.items()}
        self.mt_all = float(np.mean(y[tr]))
        g = defaultdict(list)
        for i in tr:
            g[meta[i]["species"]].append(i)
        self.sp_rows = g
        self.mx = {}
        for s, ii in g.items():
            sub = X[ii]
            cnt = np.sum(~np.isnan(sub), axis=0)
            tot = np.nansum(sub, axis=0)
            self.mx[s] = np.where(cnt >= 2, tot / np.maximum(cnt, 1), np.nan)
        D = self.dev(X, tr)
        self.sd = np.nanstd(D, axis=0) + 1e-9
        self.X = X

    def base(self, i):
        m = self.meta[i]
        for key in ("species", "genus", "family"):
            if m[key] in self.mt[key]:
                return self.mt[key][m[key]]
        return self.mt_all

    def dev(self, X, idx):
        out = np.full((len(idx), X.shape[1]), np.nan)
        for n, i in enumerate(idx):
            mx = self.mx.get(self.meta[i]["species"])
            if mx is not None:
                out[n] = X[i] - mx
        return out

    def z(self, X, idx):
        """Standardised deviations, missing as 0 (no information), clipped at 5 sd."""
        D = self.dev(X, idx) / self.sd
        return np.clip(np.nan_to_num(D, nan=0.0), -5, 5)


def family_key(meta, i, big):
    return meta[i]["family"] if meta[i]["family"] in big else "other"


def ridge_design(Z, fams, big):
    cols = [Z] + [Z * (fams == f)[:, None] for f in big]
    return np.hstack(cols)


def fit_ridge(A, t, alpha):
    p = A.shape[1]
    return np.linalg.solve(A.T @ A + alpha * len(t) * np.eye(p), A.T @ t)


def template_fit(Z, t, fams, sp, kappa=None):
    """Forward model per family: z = b t + e. Returns family b, residual var, prior var, and (if kappa) species b."""
    fam = {}
    for f in set(fams):
        m = fams == f
        St = float(t[m] @ t[m]) + 1e-9
        b = (Z[m].T @ t[m]) / St
        r = Z[m] - np.outer(t[m], b)
        fam[f] = (b, r.var(axis=0) + 1e-3, float(np.mean(t[m] ** 2)))
    spb = {}
    if kappa is not None:
        for s in set(sp):
            m = sp == s
            f = fams[np.flatnonzero(m)[0]]
            spb[s] = (Z[m].T @ t[m] + kappa * fam[f][0]) / (float(t[m] @ t[m]) + kappa)
    return fam, spb


def template_predict(Z, fams, sp, fam, spb, gamma):
    default = fam.get("other", next(iter(fam.values())))
    rows = [fam.get(f, default) for f in fams]
    B = np.array([spb.get(s, r[0]) for s, r in zip(sp, rows)])
    V = np.array([r[1] for r in rows])
    tau2 = np.array([r[2] for r in rows])
    present = Z != 0
    num = np.sum(np.where(present, B * Z / V, 0.0), axis=1) / gamma
    den = 1 / tau2 + np.sum(np.where(present, B ** 2 / V, 0.0), axis=1) / gamma
    return num / den


def knn_predict(Zq, sp_q, Zt, tt, sp_t, w, k):
    by = defaultdict(list)
    for j, s in enumerate(sp_t):
        by[s].append(j)
    out = np.zeros(len(Zq))
    for n in range(len(Zq)):
        js = by.get(sp_q[n], [])
        if len(js) < 3:
            continue
        d = ((Zt[js] - Zq[n]) ** 2 * w).sum(axis=1)
        nb = np.argsort(d)[:k]
        out[n] = float(np.mean(tt[np.array(js)[nb]]))
    return out


def fit_all(X, y, meta, tr, te, feats, inner_seed=1):
    """Predictions for te from models fitted on tr. feats: column indices used by M2-M5."""
    F = Fold(X, y, meta, tr)
    base_tr = np.array([F.base(i) for i in tr])
    base_te = np.array([F.base(i) for i in te])
    t_tr = y[tr] - base_tr
    Ztr, Zte = F.z(X, tr)[:, feats], F.z(X, te)[:, feats]
    fam_count = defaultdict(int)
    for i in tr:
        fam_count[meta[i]["family"]] += 1
    big = sorted(f for f, c in fam_count.items() if c >= FAMILY_MIN)
    fam_tr = np.array([family_key(meta, i, big) for i in tr])
    fam_te = np.array([family_key(meta, i, big) for i in te])
    sp_tr = np.array([meta[i]["species"] for i in tr])
    sp_te = np.array([meta[i]["species"] for i in te])
    pred = {"M0": base_te}

    # M1: B2-style pulse-rate slope per family
    j = FEATURES.index("fast")
    dtr, dte = F.dev(X, tr)[:, j], F.dev(X, te)[:, j]
    ok = ~np.isnan(dtr)
    slope = {}
    allb = float(dtr[ok] @ t_tr[ok] / (dtr[ok] @ dtr[ok]))
    for f in set(fam_tr):
        m = ok & (fam_tr == f)
        slope[f] = float(dtr[m] @ t_tr[m] / (dtr[m] @ dtr[m])) if m.sum() >= 30 else allb
    pred["M1"] = base_te + np.array([slope.get(f, allb) * d if not np.isnan(d) else 0.0 for f, d in zip(fam_te, dte)])

    # inner folds for settings
    inner = folds({i: meta[i] for i in tr}, list(tr), N_INNER, inner_seed)
    grid_a = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    grid_g = (1, 2, 4, 8, 16, 32)
    grid_k = (100.0, 1000.0, 10000.0)
    grid_n = (10, 25, 50)
    err = defaultdict(float)
    for f in range(N_INNER):
        a_, b_ = np.flatnonzero(inner != f), np.flatnonzero(inner == f)
        Fi = Fold(X, y, meta, tr[a_])
        ba, bb = np.array([Fi.base(i) for i in tr[a_]]), np.array([Fi.base(i) for i in tr[b_]])
        ta, tb = y[tr[a_]] - ba, y[tr[b_]] - bb
        Za, Zb = Fi.z(X, tr[a_])[:, feats], Fi.z(X, tr[b_])[:, feats]
        Aa, Ab = ridge_design(Za, fam_tr[a_], big), ridge_design(Zb, fam_tr[b_], big)
        for al in grid_a:
            err[("a", al)] += np.abs(Ab @ fit_ridge(Aa, ta, al) - tb).sum()
        fam, _ = template_fit(Za, ta, fam_tr[a_], sp_tr[a_])
        for g in grid_g:
            err[("g", g)] += np.abs(template_predict(Zb, fam_tr[b_], sp_tr[b_], fam, {}, g) - tb).sum()
        for kp in grid_k:
            fam, spb = template_fit(Za, ta, fam_tr[a_], sp_tr[a_], kp)
            for g in grid_g:
                err[("k", kp, g)] += np.abs(template_predict(Zb, fam_tr[b_], sp_tr[b_], fam, spb, g) - tb).sum()
    alpha = min(grid_a, key=lambda a: err[("a", a)])
    gamma = min(grid_g, key=lambda g: err[("g", g)])
    kappa, gamma5 = min(((kp, g) for kp in grid_k for g in grid_g), key=lambda x: err[("k",) + x])

    beta = fit_ridge(ridge_design(Ztr, fam_tr, big), t_tr, alpha)
    pred["M2"] = base_te + ridge_design(Zte, fam_te, big) @ beta
    w = np.abs(beta[:len(feats)]) + 1e-6
    w = w / w.sum()
    knn_err = {}
    for f in range(N_INNER):                                  # k for M3, on the same inner folds
        a_, b_ = np.flatnonzero(inner != f), np.flatnonzero(inner == f)
        for kk in grid_n:
            p = knn_predict(Ztr[b_], sp_tr[b_], Ztr[a_], t_tr[a_], sp_tr[a_], w, kk)
            knn_err[kk] = knn_err.get(kk, 0.0) + np.abs(p - t_tr[b_]).sum()
    k_nn = min(grid_n, key=lambda kk: knn_err[kk])
    pred["M3"] = base_te + knn_predict(Zte, sp_te, Ztr, t_tr, sp_tr, w, k_nn)
    fam, _ = template_fit(Ztr, t_tr, fam_tr, sp_tr)
    pred["M4"] = base_te + template_predict(Zte, fam_te, sp_te, fam, {}, gamma)
    fam, spb = template_fit(Ztr, t_tr, fam_tr, sp_tr, kappa)
    pred["M5"] = base_te + template_predict(Zte, fam_te, sp_te, fam, spb, gamma5)
    return pred, {"alpha": alpha, "gamma": gamma, "kappa": kappa, "gamma5": gamma5, "k": k_nn}


def cross_validate(X, y, meta, feats, fold_of):
    idx = np.arange(len(y))
    P, settings = defaultdict(lambda: np.zeros(len(y))), []
    for f in range(N_FOLDS):
        tr, te = idx[fold_of != f], idx[fold_of == f]
        pred, s = fit_all(X, y, meta, tr, te, feats)
        settings.append(s)
        for m, p in pred.items():
            P[m][te] = p
    return dict(P), settings


def score(rows, models, pairs, n=N_BOOT, seed=0):
    fns = {"pooled_mae": metrics.mae, "recordist_mae": lambda r, m: metrics.balanced_mae(r, m, "person"),
           "species_mae": lambda r, m: metrics.balanced_mae(r, m, "species"),
           "within_species_slope": lambda r, m: metrics.within_species_slope(r, m) if "sp_fold" not in r[0]
           else slope_by(r, m, "sp_fold")}
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n):
        s = metrics.resample(rows, "person", rng)
        v = {(fn, m): f(s, m) for fn, f in fns.items() for m in models}
        for key, val in v.items():
            draws[key].append(val)
        for a, b in pairs:
            for fn in fns:
                draws[(fn, f"{b}-{a}")].append(v[(fn, b)] - v[(fn, a)])
    ci = lambda d: [round(float(np.nanpercentile(d, c)), 3) for c in metrics.CI]
    out = {m: {fn: {"value": round(f(rows, m), 3), "ci": ci(draws[(fn, m)])} for fn, f in fns.items()} for m in models}
    out["delta"] = {f"{b}-{a}": {fn: {"value": round(fns[fn](rows, b) - fns[fn](rows, a), 3),
                                      "ci": ci(draws[(fn, f'{b}-{a}')])} for fn in fns} for a, b in pairs}
    return out


def slope_by(rows, model, key, min_n=3):
    """within_species_slope with the grouping field `key` (species x outer fold under cross-validation)."""
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    ys, ps = [], []
    for v in by.values():
        if len(v) >= min_n:
            yy = np.array([r["y"] for r in v], dtype=float)
            pp = np.array([r[model] for r in v], dtype=float)
            ys.append(yy - yy.mean())
            ps.append(pp - pp.mean())
    yy, pp = np.concatenate(ys), np.concatenate(ps)
    return float(yy @ pp / (yy @ yy))


def recordist_signal(X, y, meta, ids, rec, min_n=100):
    """Per recordist with min_n+ recordings: label habits, and the pulse rate's correlation with the label inside
    species x recordist (all families, and crickets: Gryllidae, Trigonidiidae, Gryllotalpidae)."""
    j = FEATURES.index("fast")
    by = defaultdict(list)
    for i, m in enumerate(meta):
        by[m["person"]].append(i)
    out = {}
    for p, ii in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(ii) < min_n:
            continue
        yy = y[ii]
        row = {"n": len(ii), "species": len({meta[i]["species"] for i in ii}),
               "t_range": [float(yy.min()), float(yy.max())],
               "integer_share": round(float(np.mean(yy == np.round(yy))), 2),
               "multiple_of_5_share": round(float(np.mean(yy % 5 == 0)), 2),
               "countries": sorted({rec[ids[i]]["country"] for i in ii})[:6]}
        for name, fams in (("all", None), ("crickets", {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"})):
            g = defaultdict(list)
            for i in ii:
                if not np.isnan(X[i, j]) and (fams is None or meta[i]["family"] in fams):
                    g[meta[i]["species"]].append(i)
            xs, ts = [], []
            for v in g.values():
                if len(v) >= 5 and np.ptp(y[v]) >= 3:
                    xs.append(X[v, j] - X[v, j].mean())
                    ts.append(y[v] - y[v].mean())
            if xs and sum(len(x) for x in xs) >= 20:
                x, t = np.concatenate(xs), np.concatenate(ts)
                row[f"rate_r_{name}"] = round(float(np.corrcoef(x, t)[0, 1]), 3)
                row[f"rate_n_{name}"] = len(x)
        out[p] = row
    return out


def univariate(X, y, meta, n=N_BOOT, seed=0):
    """Per feature: correlation of the species-demeaned feature with species-demeaned temperature, and the same
    inside species x recordist (removes recorder, site and person), with recordist-bootstrap ranges."""
    rng = np.random.default_rng(seed)
    out = {}
    persons = np.array([m["person"] for m in meta])
    for j, f in enumerate(FEATURES):
        res = {}
        for name, key in (("species", lambda m: m["species"]), ("species_person", lambda m: (m["species"], m["person"]))):
            g = defaultdict(list)
            for i in range(len(y)):
                if not np.isnan(X[i, j]):
                    g[key(meta[i])].append(i)
            xs, ts, ps = [], [], []
            for ii in g.values():
                if len(ii) < 3 or np.ptp(y[ii]) < 2:
                    continue
                xs.append(X[ii, j] - X[ii, j].mean())
                ts.append(y[ii] - y[ii].mean())
                ps.append(persons[ii])
            if not xs:
                continue
            x, t, p = np.concatenate(xs), np.concatenate(ts), np.concatenate(ps)
            r = float(np.corrcoef(x, t)[0, 1])
            people = defaultdict(list)
            for i, q in enumerate(p):
                people[q].append(i)
            keys = list(people)
            bs = []
            for _ in range(n // 4):
                sel = np.concatenate([people[keys[q]] for q in rng.integers(0, len(keys), len(keys))])
                if np.std(x[sel]) > 0 and np.std(t[sel]) > 0:
                    bs.append(np.corrcoef(x[sel], t[sel])[0, 1])
            res[name] = {"r": round(r, 3), "ci": [round(float(np.percentile(bs, c)), 3) for c in metrics.CI],
                         "n": len(x), "recordists": len(keys)}
        res["coverage"] = int(np.sum(~np.isnan(X[:, j])))
        out[f] = res
    return out


# ---------- labels ----------

KEYWORDS = {
    "thermometer": re.compile(r"thermom|measured|gemessen|mesur|termómetro|termometro|°c measured", re.I),
    "approximate": re.compile(r"\bca\.?\s*\d|\bapprox|\babout\s+\d|~\s*\d|\bcirca\b|±|\best(imated)?\b", re.I),
    "captive": re.compile(r"captiv|\bcage|caged|terrarium|indoor|\broom\b|in the house|at home|laborat|\blab\b|"
                          r"kept|reared|bred|breeding|in a box|container|jar\b|studio", re.I),
    "weather_source": re.compile(r"weather|forecast|meteo|station|app\b|wetter|météo", re.I),
}


def label_audit(meta, y, ids):
    rec = {r["recording_id"]: r for r in csv.DictReader(open(baselines.DATA / "records.csv"))}
    allrec = list(rec.values())
    out = {"source": "xeno-canto field airTemperatureInCelsius, typed by the recordist; records whose remarks name "
                     "a weather service (Visual Crossing) were excluded at fetch",
           "excluded_weather_service": sum(r["weather_service_temp"] == "True" for r in allrec)}
    yt = np.array(y)
    out["integer_share"] = round(float(np.mean(yt == np.round(yt))), 3)
    out["half_share"] = round(float(np.mean((yt * 2 == np.round(yt * 2)) & (yt != np.round(yt)))), 3)
    out["multiple_of_5_share"] = round(float(np.mean(yt % 5 == 0)), 3)
    cls = {}
    for name, rx in KEYWORDS.items():
        hit = [i for i, k in enumerate(ids) if rx.search(rec[k]["remarks"] or "")]
        cls[name] = hit
        out[f"remarks_{name}"] = len(hit)
    # recordists who repeat one value
    byp = defaultdict(list)
    for i, m in enumerate(meta):
        byp[m["person"]].append(i)
    big = {p: v for p, v in byp.items() if len(v) >= 10}
    out["recordists_10plus"] = len(big)
    out["recordists_one_value_half"] = sum(1 for v in big.values()
                                          if max(np.unique(yt[v], return_counts=True)[1]) >= len(v) / 2)
    # same person, date and place within 1 h: how often the label differs
    near = defaultdict(list)
    for i, k in enumerate(ids):
        r = rec[k]
        if r["date"] and r["time"] and r["lat"] and r["lon"]:
            near[(meta[i]["person"], r["date"], round(float(r["lat"]), 2), round(float(r["lon"]), 2))].append(i)
    diffs, same = [], 0
    for v in near.values():
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                ta, tb = hour(rec[ids[v[a]]]["time"]), hour(rec[ids[v[b]]]["time"])
                if ta is not None and tb is not None and abs(ta - tb) <= 1.0:
                    d = abs(yt[v[a]] - yt[v[b]])
                    diffs.append(d)
                    same += d == 0
    out["same_hour_pairs"] = len(diffs)
    out["same_hour_identical_share"] = round(same / max(len(diffs), 1), 3)
    out["same_hour_mean_abs_diff"] = round(float(np.mean(diffs)), 2) if diffs else None
    return out, cls


def hour(t):
    m = re.match(r"(\d{1,2})[:h.](\d{2})", t or "")
    return int(m.group(1)) + int(m.group(2)) / 60 if m else None


def subset_signal(X, y, meta, P, idx):
    """Within-species correlation of the pulse rate with temperature, and M0 vs best-model MAE, on a subset."""
    j = FEATURES.index("fast")
    g = defaultdict(list)
    for i in idx:
        if not np.isnan(X[i, j]):
            g[meta[i]["species"]].append(i)
    xs, ts = [], []
    for ii in g.values():
        if len(ii) >= 3 and np.ptp(y[ii]) >= 2:
            xs.append(X[ii, j] - X[ii, j].mean())
            ts.append(y[ii] - y[ii].mean())
    r = float(np.corrcoef(np.concatenate(xs), np.concatenate(ts))[0, 1]) if xs else None
    return {"n": len(idx), "rate_r_within_species": None if r is None else round(r, 3),
            "n_rate": int(sum(len(x) for x in xs)),
            **{f"mae_{m}": round(float(np.mean(np.abs(P[m][idx] - y[idx]))), 3) for m in P}}


# ---------- main ----------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--remeasure", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    rows = baselines.load_rows()
    cache = flagship.Cache()
    ids = sorted(k for k, p in cache.part.items() if p == "train" and rows[k]["y"] is not None)
    if OUT.exists() and not a.remeasure:
        z = np.load(OUT, allow_pickle=False)
        assert list(z["ids"]) == ids and list(z["features"]) == FEATURES, "stale feature cache; use --remeasure"
        X = z["X"]
    else:
        X = measure(cache, ids, rows)
        np.savez(OUT, X=X, ids=np.array(ids), features=np.array(FEATURES))
    meta = [rows[k] for k in ids]
    y = np.array([rows[k]["y"] for k in ids], dtype=float)
    fold_of = folds({i: m for i, m in enumerate(meta)}, list(range(len(ids))), N_FOLDS, 0)
    print("coverage", {f: int(np.sum(~np.isnan(X[:, j]))) for j, f in enumerate(FEATURES)}, flush=True)

    all_f = list(range(len(FEATURES)))
    P, settings = cross_validate(X, y, meta, all_f, fold_of)
    models = list(P)
    rws = [m | {"y": float(y[i]), "sp_fold": (m["species"], int(fold_of[i])), **{mm: float(P[mm][i]) for mm in models}}
           for i, m in enumerate(meta)]
    np.savez(flagship.CACHE / "song_cv_pred.npz", ids=np.array(ids), fold=fold_of, y=y,
             **{m: P[m] for m in models})
    pairs = [("M0", m) for m in models if m != "M0"] + [("M1", m) for m in models if m not in ("M0", "M1")]
    report = {"n": len(ids), "recordists": len({m["person"] for m in meta}), "species": len({m["species"] for m in meta}),
              "fold_sizes": np.bincount(fold_of).tolist(), "settings": settings,
              "all": score(rws, models, pairs, a.boot)}
    print(json.dumps({m: {k: v["value"] for k, v in report["all"][m].items()} for m in models}), flush=True)

    best = min(("M2", "M3", "M4", "M5"), key=lambda m: report["all"][m]["pooled_mae"]["value"])
    report["best"] = best
    # feature groups: drop one, and only one, with the best model's family (ridge for M2/M3, template for M4/M5)
    abl = {}
    for g, fs in GROUPS.items():
        drop = [FEATURES.index(f) for f in FEATURES if f not in fs]
        only = [FEATURES.index(f) for f in fs]
        Pd, _ = cross_validate(X, y, meta, drop, fold_of)
        Po, _ = cross_validate(X, y, meta, only, fold_of)
        rd = [r | {"drop": float(Pd[best][i]), "only": float(Po[best][i])} for i, r in enumerate(rws)]
        sd = score(rd, [best, "drop", "only", "M0"], [(best, "drop"), ("M0", "only")], a.boot // 2)
        abl[g] = {"drop": sd["drop"]["pooled_mae"], "drop_minus_full": sd["delta"][f"drop-{best}"]["pooled_mae"],
                  "only": sd["only"]["pooled_mae"], "only_minus_M0": sd["delta"]["only-M0"]["pooled_mae"],
                  "only_slope": sd["only"]["within_species_slope"]}
        print("group", g, json.dumps(abl[g]), flush=True)
    report["groups"] = abl
    report["univariate"] = univariate(X, y, meta, a.boot)

    # families and species
    fam = defaultdict(list)
    for i, m in enumerate(meta):
        fam[m["family"]].append(i)
    report["family"] = {f: {"n": len(v), **{m: round(float(np.mean(np.abs(P[m][v] - y[v]))), 3) for m in models},
                            **{"slope_" + m: round(slope_by([rws[i] for i in v], m, "sp_fold"), 3) for m in models}}
                        for f, v in sorted(fam.items()) if len(v) >= 30}
    sp = defaultdict(list)
    for i, m in enumerate(meta):
        sp[m["species"]].append(i)
    table = []
    for s, v in sp.items():
        people = {meta[i]["person"] for i in v}
        if len(v) < 20 or len(people) < 3:
            continue
        e0 = float(np.mean(np.abs(P["M0"][v] - y[v])))
        eb = float(np.mean(np.abs(P[best][v] - y[v])))
        e1 = float(np.mean(np.abs(P["M1"][v] - y[v])))
        table.append({"species": s, "family": meta[v[0]]["family"], "n": len(v), "recordists": len(people),
                      "t_sd": round(float(np.std(y[v])), 2), "M0": round(e0, 2), "M1": round(e1, 2),
                      best: round(eb, 2), "gain": round(e0 - eb, 2)})
    table.sort(key=lambda r: -r["gain"])
    report["species"] = table
    bins = ((20, 40), (40, 80), (80, 160), (160, 10_000))
    report["gain_by_size"] = {f"{lo}-{hi}": {"species": len(t := [r for r in table if lo <= r["n"] < hi]),
                                             "mean_gain": round(float(np.mean([r["gain"] for r in t])), 2) if t else None,
                                             "share_gain_over_0.5": round(float(np.mean([r["gain"] > 0.5 for r in t])), 2) if t else None}
                              for lo, hi in bins}

    audit, cls = label_audit(meta, y, ids)
    report["labels"] = audit
    rec = {r["recording_id"]: r for r in csv.DictReader(open(baselines.DATA / "records.csv"))}
    report["recordists"] = recordist_signal(X, y, meta, ids, rec)
    print(json.dumps(report["recordists"], indent=1, ensure_ascii=False))
    dec = [i for i in range(len(y)) if y[i] != round(y[i])]
    integ = [i for i in range(len(y)) if y[i] == round(y[i])]
    captive = set(cls["captive"])
    report["label_subsets"] = {
        "all": subset_signal(X, y, meta, P, list(range(len(y)))),
        "decimal": subset_signal(X, y, meta, P, dec),
        "integer": subset_signal(X, y, meta, P, integ),
        "captive_words": subset_signal(X, y, meta, P, sorted(captive)),
        "no_captive_words": subset_signal(X, y, meta, P, [i for i in range(len(y)) if i not in captive]),
        "thermometer_words": subset_signal(X, y, meta, P, cls["thermometer"]),
        "approximate_words": subset_signal(X, y, meta, P, cls["approximate"]),
    }
    REPORT.write_text(json.dumps(report, indent=1))
    print("best", best, "written", REPORT)
    print(json.dumps(report["labels"], indent=1))
    print(json.dumps(report["label_subsets"], indent=1))


if __name__ == "__main__":
    main()
