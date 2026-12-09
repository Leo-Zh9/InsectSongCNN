"""Two CPU reads on saved fold-1 val predictions (no training, no inference, nothing here selects a model):

    nice -n 10 uv run --offline python -m model.cheap_reads [--out experiments/cheap_reads/results.json]

Read 1, strength of the species prior at decision time. Naming is argmax(logits + tau * log_prior); the trained
networks use tau = 1. For tau in TAUS: pooled, species-balanced and recordist-balanced top-1 on the full val,
with paired recordist-bootstrap ranges of each tau minus tau = 1. Then a cross-fitted read, as select_pass does:
SPLITS random halvings of val's recordists; tau is chosen on one half (by species-balanced, or separately by
recordist-balanced top-1; ties go to the tau nearest 1) and scored on the other half, then the halves swap. Per
split the two gains over tau = 1 are averaged; reported: the mean gain and the share of splits with a positive
gain. Networks: species_s0, naming_s0 and tm_S1's final pass (p17).
The temperature network cannot be re-read under another tau from the saved files: T = p @ A + ((p @ slope) * r)
per group of song windows, then averaged over the recording's groups, and the files hold neither r nor the
per-group logits (only T, T_true and the group-averaged logits). That part is skipped.

Read 2, native sample rate. Shares at 44.1 or 48 kHz among the recordings of the v3 cache's train and val parts
(data/.cache/v3/index.csv, checked against data/decoded.csv). On val: species_s0 naming (tau = 1) and v3_s0
temperature by rate group (low = 44.1/48 kHz, high = above 48 kHz), with recordist-bootstrap ranges; the contrast
high minus low on all val, without Poveda, and within species (species with recordings in both groups: per
species the high-group mean minus the low-group mean, then the unweighted mean over those species). A contrast
is a finding only if its range excludes zero, its sign holds without Poveda and its sign holds within species;
else description.

Rules: a recordist is a person, every name holding "Poveda" one recordist (train_flagship.recordist). Ranges are
95% from N_BOOT recordist draws (seed 0), one set of draws per population so differences are paired. The locked
test part is never read (index rows outside train and val are skipped; the saved files hold val only).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from model.train_flagship import POVEDA, recordist

ROOT = Path(__file__).resolve().parents[1]
NAMING = ROOT / "data" / ".cache" / "analysis" / "naming"
TEMP_FILE = ROOT / "data" / ".cache" / "analysis" / "temp" / "v3_s0_val.npz"
S1_FILE = ROOT / "data" / ".cache" / "flagship" / "tm_S1" / "passes" / "p17_val.npz"
INDEX = ROOT / "data" / ".cache" / "v3" / "index.csv"
DECODED = ROOT / "data" / "decoded.csv"
RESULTS = ROOT / "experiments" / "cheap_reads" / "results.json"

TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
SPLITS, N_BOOT, SEED = 200, 2_000, 0
LOW_RATES = (44100, 48000)
# reference numbers on fold-1 val (experiments/per_species, experiments/split_networks)
GATE = {"species_s0": {"top1": 0.704, "species_top1": 0.607, "recordist_top1": 0.705},
        "v3_s0": {"recordist_mae": 3.059}}
GATE_TOL = {"top1": 0.0005, "species_top1": 0.0005, "recordist_top1": 0.0005, "recordist_mae": 0.0005}
MEASURES = ("top1", "species_top1", "recordist_top1")


# ---------- basics ----------

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def units_of(persons):
    return np.array([recordist(p) for p in persons])


def correct_at(arr, tau):
    """Per recording: does argmax(logits + tau * log_prior) name the true species?"""
    lg = np.asarray(arr["logits"], np.float64) + tau * np.asarray(arr["log_prior"], np.float64)
    return np.asarray(arr["species_list"])[lg.argmax(1)] == np.asarray(arr["species"])


def balanced(v, keys):
    """Mean over keys of each key's mean of v (NaN with no rows)."""
    v, keys = np.asarray(v, float), np.asarray(keys)
    if not len(v):
        return float("nan")
    _, inv = np.unique(keys, return_inverse=True)
    return float(np.mean(np.bincount(inv, v) / np.bincount(inv)))


def top1_measures(ok, species, units):
    ok = np.asarray(ok, float)
    return {"top1": float(ok.mean()) if len(ok) else float("nan"), "species_top1": balanced(ok, species),
            "recordist_top1": balanced(ok, units)}


def draws(units, n=N_BOOT, seed=SEED):
    """n draws of the recordists with replacement: (row index, copy label) per draw; a recordist drawn twice is
    two recordists (two labels)."""
    units = np.asarray(units)
    keys = sorted(set(units.tolist()))
    rows = [np.flatnonzero(units == k) for k in keys]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        out.append((np.concatenate([rows[j] for j in pick]),
                    np.concatenate([np.full(len(rows[j]), i) for i, j in enumerate(pick)])))
    return out


def ci(vals):
    v = np.asarray(vals, float)
    if not np.isfinite(v).any():
        return None
    return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]


def rnd(x, k=4):
    return None if x is None or not np.isfinite(x) else round(float(x), k) + 0.0


def table(fn, units, n=N_BOOT, seed=SEED):
    """fn(idx, labels) -> {name: value}; point on all rows, 95% ranges from n shared recordist draws."""
    units = np.asarray(units)
    point = fn(np.arange(len(units)), units)
    acc = defaultdict(list)
    for idx, lab in draws(units, n, seed):
        for k, v in fn(idx, lab).items():
            acc[k].append(v)
    return {k: {"value": rnd(point[k]), "ci": ci(acc[k])} for k in point}


def excludes_zero(r):
    return r is not None and (r[0] > 0 or r[1] < 0)


# ---------- gate ----------

def gate(species_arr, temp_arr):
    """The reference numbers must reproduce; raises otherwise."""
    got = {"species_s0": top1_measures(correct_at(species_arr, 1.0), species_arr["species"],
                                       units_of(species_arr["person"])),
           "v3_s0": {"recordist_mae": balanced(np.abs(temp_arr["T"] - temp_arr["y"]), units_of(temp_arr["person"]))}}
    miss = {f"{r}.{k}": (round(got[r][k], 4), want) for r, ref in GATE.items() for k, want in ref.items()
            if abs(got[r][k] - want) > GATE_TOL[k]}
    return got, miss


# ---------- Read 1: tau ----------

def tau_curve(arr, taus=TAUS, n=N_BOOT):
    """Per tau: the three top-1 measures with ranges, and each minus tau = 1 (paired draws)."""
    sp, un = np.asarray(arr["species"]), units_of(arr["person"])
    oks = {t: correct_at(arr, t) for t in taus}

    def fn(idx, lab):
        out = {}
        base = top1_measures(oks[1.0][idx], sp[idx], lab)
        for t in taus:
            m = top1_measures(oks[t][idx], sp[idx], lab)
            for k in MEASURES:
                out[f"{t}|{k}"] = m[k]
                out[f"{t}|{k}|minus_tau1"] = m[k] - base[k]
        return out
    tab = table(fn, un, n)
    return {str(t): {k: {**tab[f"{t}|{k}"], "minus_tau1": tab[f"{t}|{k}|minus_tau1"]} for k in MEASURES}
            for t in taus}


def pick_tau(scores, taus):
    """Highest score; ties go to the tau nearest 1 (the trained default)."""
    best = max(scores)
    return max(t for t, s in zip(taus, scores) if s >= best - 1e-12)


def cross_fit(oks, species, units, criterion, taus=TAUS, splits=SPLITS, seed=SEED):
    """oks: tau -> per-recording correct. Choose tau on one half of the recordists by criterion (a MEASURES key),
    score on the other, swap. Gains are over tau = 1 on the judging half; per split the two gains are averaged."""
    species, units = np.asarray(species), np.asarray(units)
    names = np.unique(units)
    if len(names) < 2:
        raise ValueError("the cross-fit needs at least two recordists")
    rng = np.random.default_rng((seed, 1))
    per_split = {k: [] for k in MEASURES}
    chosen = []
    for _ in range(splits):
        perm = rng.permutation(len(names))
        halves = (names[perm[:len(names) // 2]], names[perm[len(names) // 2:]])
        gains = {k: [] for k in MEASURES}
        for choose, judge in (halves, halves[::-1]):
            mc, mj = np.isin(units, choose), np.isin(units, judge)
            sc = [top1_measures(oks[t][mc], species[mc], units[mc])[criterion] for t in taus]
            t = pick_tau(sc, taus)
            chosen.append(t)
            at = top1_measures(oks[t][mj], species[mj], units[mj])
            base = top1_measures(oks[1.0][mj], species[mj], units[mj])
            for k in MEASURES:
                gains[k].append(at[k] - base[k])
        for k in MEASURES:
            per_split[k].append(float(np.mean(gains[k])))
    c = Counter(chosen)
    out = {"criterion": criterion, "splits": splits,
           "chosen_tau_share": {str(t): round(c[t] / len(chosen), 4) for t in taus}}
    for k in MEASURES:
        g = np.array(per_split[k])
        out[k] = {"mean_gain_vs_tau1": rnd(g.mean(), 5), "share_splits_positive": rnd(np.mean(g > 0)),
                  "share_splits_negative": rnd(np.mean(g < 0)),
                  "gain_p5_p95": [rnd(np.percentile(g, 5), 5), rnd(np.percentile(g, 95), 5)]}
    return out


def read_tau(arr, splits=SPLITS, n=N_BOOT):
    sp, un = np.asarray(arr["species"]), units_of(arr["person"])
    oks = {t: correct_at(arr, t) for t in TAUS}
    return {"curve": tau_curve(arr, TAUS, n),
            "cross_fit": {c: cross_fit(oks, sp, un, c, TAUS, splits) for c in ("species_top1", "recordist_top1")}}


# ---------- Read 2: native rate ----------

def native_rates(index=INDEX, decoded=DECODED):
    """part -> recording_id -> native rate (Hz), train and val parts only, one value per recording; checked
    against decoded.csv."""
    out = {"train": {}, "val": {}}
    for r in csv.DictReader(open(index)):
        if r["part"] not in out:
            continue
        k, v = r["recording_id"], int(r["native_sr"])
        if out[r["part"]].setdefault(k, v) != v:
            raise SystemExit(f"{k}: two native rates in the index")
    dec = {d["recording_id"]: int(d["native_sr"]) for d in csv.DictReader(open(decoded))}
    bad = [k for p in out.values() for k, v in p.items() if dec.get(k) != v]
    if bad:
        raise SystemExit(f"{len(bad)} recordings differ between the index and decoded.csv, e.g. {bad[:3]}")
    return out


def rate_group(sr):
    return "low" if int(sr) in LOW_RATES else "high"


def rate_shares(rates):
    out = {}
    for part, d in rates.items():
        c = Counter(d.values())
        n = len(d)
        low = sum(c[r] for r in LOW_RATES)
        out[part] = {"recordings": n, "low_44k_48k": low, "share_low": rnd(low / n),
                     "below_44k": sum(v for r, v in c.items() if r < 44100),
                     "by_rate": {str(r): c[r] for r in sorted(c)}}
    return out


def within_species(v, species, group):
    """Unweighted mean over species with rows in both groups of (high-group mean - low-group mean)."""
    d = []
    for s in np.unique(species):
        m = species == s
        hi, lo = m & (group == "high"), m & (group == "low")
        if hi.any() and lo.any():
            d.append(v[hi].mean() - v[lo].mean())
    return float(np.mean(d)) if d else float("nan")


def rate_table(ok, err, species, units, group, n=N_BOOT):
    """Per group and the contrasts high - low, on the given rows."""
    ok, err = np.asarray(ok, float), np.asarray(err, float)
    species, units, group = np.asarray(species), np.asarray(units), np.asarray(group)

    def fn(idx, lab):
        o, e, s, g = ok[idx], err[idx], species[idx], group[idx]
        out = {}
        for gr in ("low", "high"):
            m = g == gr
            out[f"{gr}|recordist_top1"] = balanced(o[m], lab[m])
            out[f"{gr}|species_top1"] = balanced(o[m], s[m])
            out[f"{gr}|top1"] = float(o[m].mean()) if m.any() else float("nan")
            out[f"{gr}|recordist_mae"] = balanced(e[m], lab[m])
            out[f"{gr}|species_mae"] = balanced(e[m], s[m])
        for k in ("recordist_top1", "species_top1", "top1", "recordist_mae", "species_mae"):
            out[f"high_minus_low|{k}"] = out[f"high|{k}"] - out[f"low|{k}"]
        out["within_species|top1"] = within_species(o, s, g)
        out["within_species|mae"] = within_species(e, s, g)
        return out
    tab = table(fn, units, n)
    res = defaultdict(dict)
    for k, v in tab.items():
        a, b = k.split("|")
        res[a][b] = v
    for gr in ("low", "high"):
        m = group == gr
        res[gr]["counts"] = {"recordings": int(m.sum()), "recordists": len(set(units[m])),
                             "species": len(set(species[m])), "poveda_recordings": int((units[m] == POVEDA).sum())}
    both = sorted(set(species[group == "low"]) & set(species[group == "high"]))
    res["within_species"]["counts"] = {"species_in_both": len(both),
                                       "recordings": int(np.isin(species, both).sum())}
    return dict(res)


def label(all_val, no_poveda, key, within_key):
    """finding: range excludes zero, same sign without Poveda, same sign within species; else description."""
    c = all_val["high_minus_low"][key]
    v = c["value"]
    fails = []
    if not excludes_zero(c["ci"]):
        fails.append("range includes zero")
    if v is None or no_poveda["high_minus_low"][key]["value"] is None or \
            np.sign(no_poveda["high_minus_low"][key]["value"]) != np.sign(v):
        fails.append("sign differs without Poveda")
    w = all_val["within_species"][within_key]["value"]
    if v is None or w is None or np.sign(w) != np.sign(v):
        fails.append("sign differs within species")
    return {"label": "description" if fails else "finding", "failed": fails}


def read_rates(species_arr, temp_arr, rates, n=N_BOOT):
    if not np.array_equal(species_arr["ids"], temp_arr["ids"]):
        raise SystemExit("species_s0 and v3_s0 val files cover different recordings")
    ids = species_arr["ids"]
    group = np.array([rate_group(rates["val"][k]) for k in ids])
    ok = correct_at(species_arr, 1.0)
    err = np.abs(temp_arr["T"] - temp_arr["y"])
    sp, un = np.asarray(species_arr["species"]), units_of(species_arr["person"])
    keep = un != POVEDA
    all_val = rate_table(ok, err, sp, un, group, n)
    no_pov = rate_table(ok[keep], err[keep], sp[keep], un[keep], group[keep], n)
    return {"all_val": all_val, "without_poveda": no_pov,
            "labels": {"species_s0 recordist_top1": label(all_val, no_pov, "recordist_top1", "top1"),
                       "v3_s0 recordist_mae": label(all_val, no_pov, "recordist_mae", "mae")}}


# ---------- main ----------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--splits", type=int, default=SPLITS)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    arrs = {"species_s0": load(NAMING / "species_s0_val.npz"), "naming_s0": load(NAMING / "naming_s0_val.npz"),
            "S1_p17": load(S1_FILE)}
    temp = load(TEMP_FILE)
    for k, v in arrs.items():
        if not np.array_equal(v["ids"], temp["ids"]) or not np.array_equal(v["species"], temp["species"]):
            raise SystemExit(f"{k}: val recordings differ from v3_s0's")
    got, miss = gate(arrs["species_s0"], temp)
    print("gate:", json.dumps({r: {k: round(v, 4) for k, v in d.items()} for r, d in got.items()}), flush=True)
    if miss:
        raise SystemExit(f"reproduction gate missed: {miss}")
    un = units_of(temp["person"])
    res = {"population": {"recordings": int(len(temp["ids"])), "recordists": len(set(un)),
                          "species": len(set(temp["species"].tolist())), "poveda_recordings": int((un == POVEDA).sum())},
           "gate": {"reference": GATE, "got": {r: {k: rnd(v) for k, v in d.items()} for r, d in got.items()},
                    "passed": True},
           "settings": {"taus": TAUS, "splits": a.splits, "boot": a.boot, "seed": SEED, "low_rates": LOW_RATES}}
    res["read1_tau"] = {}
    for name, arr in arrs.items():
        res["read1_tau"][name] = read_tau(arr, a.splits, a.boot)
        print(f"read 1 {name} done", flush=True)
    res["read1_tau"]["v3_s0_temperature"] = {
        "skipped": "T = p @ A + ((p @ slope) * r) per group, averaged over groups; the saved file holds only T, "
                   "T_true and group-averaged logits, not r or per-group logits, so T cannot be recomputed at "
                   "another tau without inference"}
    rates = native_rates()
    res["read2_rate"] = {"shares": rate_shares(rates), **read_rates(arrs["species_s0"], temp, rates, a.boot)}
    print("read 2 done", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
