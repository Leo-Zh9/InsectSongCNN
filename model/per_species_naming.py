"""Per-species naming read of existing networks (no training, CPU) on fold-1 val and a capped fold-1 train subsample.
ECO-train is a second population, read for the networks that never trained on it.

    nice -n 10 uv run --offline python -m model.per_species_naming predict --device cpu      # val + reproduction gate
    nice -n 10 uv run --offline python -m model.per_species_naming train-side --device cpu   # capped train subsample
    uv run --offline python -m model.per_species_naming read --out experiments/per_species/naming/results.json

Networks: species_s0 (the species network), naming_s0 and v3_s0 beside it. Each is loaded as model.score_split
does (load_run: EMA weights, BatchNorm recomputed on its own train mix) and read with score_flagship.predict
(groups of 4 song windows, logits averaged over a recording's groups). Predictions are saved in the pass-file
format of train_flagship.val_arrays (logits without the prior, the log prior beside them) under
data/.cache/analysis/naming/ (git-ignored). Top-1 is the argmax of logits plus log prior, as the scorer ranks.

Rules (fixed before the read; see experiments/per_species/naming/README.md):
- A recordist is a person, every name holding "Poveda" counted as one (train_flagship.recordist).
- Ranges: 2,000 recordist-bootstrap draws (seed 0), one set of draws for every column (paired differences).
- A per-species value carries a range only with >= 5 val recordings and >= 2 recordists; one recordist: point,
  flagged; under 5 recordings: no per-species value (the species still counts inside bins).
- Every relationship is read on all val and on val without Poveda.
- A finding needs all four: a contrast named in the plan; its range excludes zero; the same sign without Poveda;
  the same sign in the second population where one exists (ECO-train for naming_s0 and v3_s0). Else description.
ECO rows are read only where eco_part == train (ECO-test is never read). Fold-1 test is never read.
"""
import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLAGSHIP = ROOT / "data" / ".cache" / "flagship"
OUT = ROOT / "data" / ".cache" / "analysis" / "naming"
DIAG = ROOT / "data" / ".cache" / "diag"
ECO_RECORDS = ROOT / "data" / ".cache" / "eco" / "records.csv"
RUNS = ("species_s0", "naming_s0", "v3_s0")
ECO_RUNS = {"naming_s0": "naming_eco.npz", "v3_s0": "v3_eco.npz"}      # never trained on ECO-train
TRAIN_SIDE = ("species_s0", "v3_s0")
GATE = {"v3_s0": (0.547, 0.444), "naming_s0": (0.652, 0.557), "species_s0": (0.704, 0.607)}
GATE_TOL = 0.001
ECO_ANCHOR = {"v3_s0": 0.478, "naming_s0": 0.540}       # probes.json own_clf top-1 on the same 2,887 recordings
N_BOOT = 2_000
SEED = 0
MIN_N, MIN_RECORDISTS = 5, 2
POVEDA = "Poveda"
RECORDIST_BINS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-7", 5, 7), ("8+", 8, math.inf))
RECORDING_BINS = (("<20", 0, 19), ("20-49", 20, 49), ("50-99", 50, 99), ("100+", 100, math.inf))
TRAIN_CAP, TRAIN_SEED, FIT_TRAIN = 10, 0, 0.90
REL_BINS, REL_MIN = 10, 20
COVER = (0.5, 0.75, 1.0)
CONFUSION_MIN = 3


def recordist(person):
    return POVEDA if POVEDA in person else person


# ---------- predictions ----------

def save_arrays(path, ids, records, scorer, pred):
    """pred: recording_id -> (T, logits incl. prior) -> train_flagship.val_arrays format (prior removed)."""
    from model import train_flagship as tf
    lp = scorer.net.log_prior.cpu().numpy().astype(np.float64)
    p = {k: {"T": t, "logits": np.asarray(lg, np.float64) - lp} for k, (t, lg) in pred.items()}
    arr = tf.val_arrays(p, ids, records, scorer.species, lp)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arr)
    return arr


def read_groups(part):
    from model import score_flagship as sf
    index = list(csv.DictReader(open(sf.CACHE / "index.csv")))
    return sf.recording_groups(index, part=part)


def run_predictions(name, groups, device):
    """recording_id -> (T, logits incl. prior) for one network over the given groups."""
    from model import flagship as fl
    from model import score_flagship as sf
    from model.score_split import load_run
    scorer = load_run(FLAGSHIP / name, device)
    _, spec, env = sf.read_cache(sf.CACHE)
    p = sf.predict(scorer, groups, spec, env, None, conditions={"F": {}}, device=device,
                   fetch=fl.Cache(sf.CACHE).raw_group)
    return scorer, p["F"]


def top1_pair(arr):
    """(top-1, species-balanced top-1), ranked as the scorer ranks."""
    names = np.asarray(arr["species_list"])
    ok = names[np.argmax(arr["logits"] + arr["log_prior"], axis=1)] == np.asarray(arr["species"])
    sp = np.asarray(arr["species"])
    return float(ok.mean()), float(np.mean([ok[sp == s].mean() for s in np.unique(sp)]))


def check_gate(results, gate=GATE, tol=GATE_TOL):
    """results: run -> (top-1, species-balanced top-1). Raises on any miss beyond tol (fractions)."""
    bad = {k: (v, gate[k]) for k, v in results.items()
           if abs(v[0] - gate[k][0]) > tol + 5e-4 or abs(v[1] - gate[k][1]) > tol + 5e-4}
    if bad:
        raise SystemExit(f"reproduction gate missed: {bad}")


def cmd_predict(a):
    import torch
    from model import baselines
    from model import score_flagship as sf
    torch.set_num_threads(a.threads)
    baselines.check_lock("val")
    records = baselines.load_rows()
    _, val_ids = sf.populations(records)
    groups = read_groups("val")
    if sorted(groups) != val_ids:
        raise SystemExit(f"the cache holds {len(groups)} val recordings, the population {len(val_ids)}")
    got = {}
    for name in a.runs:
        t0 = time.time()
        scorer, pred = run_predictions(name, groups, a.device)
        arr = save_arrays(OUT / f"{name}_val.npz", val_ids, records, scorer, pred)
        got[name] = top1_pair(arr)
        print(f"{name}: top-1 {got[name][0]:.4f}, species-balanced {got[name][1]:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    check_gate(got)
    print("reproduction gate passed", flush=True)


def train_subsample(ids, records, cap=TRAIN_CAP, seed=TRAIN_SEED):
    """Up to cap recordings per species, round-robin across its recordists (Poveda as one): recordists in a seeded
    order, each recordist's recordings in a seeded order, one per recordist per round."""
    rng = np.random.default_rng(seed)
    by = defaultdict(lambda: defaultdict(list))
    for k in sorted(ids):
        by[records[k]["species"]][recordist(records[k]["person"])].append(k)
    out = []
    for s in sorted(by):
        queues = [list(rng.permutation(by[s][p])) for p in rng.permutation(sorted(by[s]))]
        take = []
        while len(take) < cap and any(queues):
            for q in queues:
                if q and len(take) < cap:
                    take.append(str(q.pop(0)))
        out += take
    return sorted(out)


def cmd_train_side(a):
    """Capped train subsample; then every train recording of any species under FIT_TRAIN top-1 in it."""
    import torch
    from model import baselines
    torch.set_num_threads(a.threads)
    baselines.check_lock("val")
    records = baselines.load_rows()
    groups = read_groups("train")
    if any(records[k]["y"] is None for k in groups):
        raise SystemExit("a train temperature is hidden; the population touches locked test rows")
    sub = train_subsample(list(groups), records)
    print(f"subsample: {len(sub)} recordings, {sum(len(groups[k]) for k in sub)} groups", flush=True)
    for name in a.runs:
        t0 = time.time()
        scorer, pred = run_predictions(name, {k: groups[k] for k in sub}, a.device)
        arr = save_arrays(OUT / f"{name}_train_sub.npz", sub, records, scorer, pred)
        ok = correct(arr)
        sp = np.asarray(arr["species"])
        low = sorted(s for s in np.unique(sp) if ok[sp == s].mean() < FIT_TRAIN)
        rest = sorted(k for k in groups if records[k]["species"] in set(low) and k not in set(sub))
        print(f"{name}: subsample top-1 {ok.mean():.4f}; {len(low)} species under {FIT_TRAIN:.0%}, "
              f"{len(rest)} more recordings ({time.time() - t0:.0f} s)", flush=True)
        if rest:
            from model import score_flagship as sf
            from model import flagship as fl
            _, spec, env = sf.read_cache(sf.CACHE)
            p = sf.predict(scorer, {k: groups[k] for k in rest}, spec, env, None, conditions={"F": {}},
                           device=a.device, fetch=fl.Cache(sf.CACHE).raw_group)["F"]
            save_arrays(OUT / f"{name}_train_rest.npz", rest, records, scorer, p)
        print(f"{name}: done ({time.time() - t0:.0f} s)", flush=True)


# ---------- rows ----------

def correct(arr):
    names = np.asarray(arr["species_list"])
    return names[np.argmax(arr["logits"] + arr["log_prior"], axis=1)] == np.asarray(arr["species"])


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ranked(arr):
    """Per recording: top-1 correct, top-5 correct, top confidence, predicted species."""
    lg = np.asarray(arr["logits"], np.float64) + np.asarray(arr["log_prior"], np.float64)
    names = np.asarray(arr["species_list"])
    j = {s: i for i, s in enumerate(names)}
    true = np.array([lg[i, j[s]] if s in j else -np.inf for i, s in enumerate(arr["species"])])
    rank = (lg > true[:, None]).sum(1)
    return {"ok": rank == 0, "ok5": rank < 5, "conf": softmax(lg).max(1), "pred": names[lg.argmax(1)]}


def train_counts(records, ids):
    """species -> (recordings, recordists with Poveda as one)."""
    n, p = Counter(), defaultdict(set)
    for k in ids:
        n[records[k]["species"]] += 1
        p[records[k]["species"]].add(recordist(records[k]["person"]))
    return {s: (n[s], len(p[s])) for s in n}


def bin_of(v, bins):
    for label, lo, hi in bins:
        if lo <= v <= hi:
            return label
    raise ValueError(v)


def eco_train_records(path=ECO_RECORDS):
    """ECO-train rows only (eco_part == train); ECO-test rows are skipped as they are read."""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["eco_part"] != "train":
            continue
        out[r["recording_id"]] = {"recording_id": r["recording_id"], "species": r["species"], "genus": r["genus"],
                                  "family": r["family"], "person": r["recordist"]}
    return out


# ---------- the recordist bootstrap on arrays ----------

class Boot:
    """Recordist-bootstrap draws as index arrays: draw d holds rows of as many recordists as there are, drawn with
    replacement (keys in order of first appearance, rng.integers as metrics.resample draws), and a unit id per row
    so a recordist drawn twice counts as two recordists."""

    def __init__(self, units, n=N_BOOT, seed=SEED):
        units = list(units)
        keys = list(dict.fromkeys(units))
        rows_of = defaultdict(list)
        for i, u in enumerate(units):
            rows_of[u].append(i)
        rows_of = [np.array(rows_of[k]) for k in keys]
        rng = np.random.default_rng(seed)
        self.draws = []
        for _ in range(n):
            pick = rng.integers(0, len(keys), len(keys))
            idx = np.concatenate([rows_of[j] for j in pick])
            uid = np.concatenate([np.full(len(rows_of[j]), i) for i, j in enumerate(pick)])
            self.draws.append((idx, uid))


def unit_mean(v, uid):
    """Recordist-balanced mean: the mean over units of each unit's mean (NaN when empty)."""
    if len(v) == 0:
        return float("nan")
    s = np.bincount(uid, weights=v.astype(float))
    c = np.bincount(uid)
    return float(np.mean(s[c > 0] / c[c > 0]))


def ci(draws):
    d = np.asarray(draws, float)
    if not np.isfinite(d).any():
        return None
    return [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]


def excludes_zero(r):
    return r is not None and (r[0] > 0 or r[1] < 0)


def rnd(x, k=4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def sign(x):
    return 0 if x is None or not np.isfinite(x) else int(np.sign(x))


def label(named, point, rng_, nop_point, second=None, has_second=False, end_species=None):
    """'finding' only if all four hold, else 'description', with the conditions that failed. end_species: the
    fewest species in either end bin of a bin contrast; one species there makes it a single-species result."""
    fails = []
    if not named:
        fails.append("not a named contrast")
    if end_species is not None and end_species < 2:
        fails.append("an end bin holds one species")
    if not excludes_zero(rng_):
        fails.append("range includes zero")
    if sign(nop_point) != sign(point) or sign(point) == 0:
        fails.append("sign differs without Poveda")
    if has_second and (sign(second) != sign(point) or sign(point) == 0):
        fails.append("sign differs (or undefined) in the second population")
    return {"label": "description" if fails else "finding", "failed": fails,
            "second_population": "ECO-train" if has_second else None}


# ---------- populations for the read ----------

class Pop:
    """One population of scored recordings: species, units (recordists, Poveda as one), genus and family per row,
    and per run the ranked arrays (ok, ok5, conf, pred)."""

    def __init__(self, species, units, genus, family, runs, n_boot=N_BOOT):
        self.species, self.units = np.asarray(species), np.asarray(units)
        self.genus, self.family = np.asarray(genus), np.asarray(family)
        self.runs = runs
        self.boot = Boot(self.units, n_boot)
        self.sp_names = sorted(set(self.species))
        self.sp_code = np.array([self.sp_names.index(s) for s in self.species])

    def subset(self, keep):
        return Pop(self.species[keep], self.units[keep], self.genus[keep], self.family[keep],
                   {r: {k: v[keep] for k, v in d.items()} for r, d in self.runs.items()}, len(self.boot.draws))

    def table(self, fn):
        """fn(idx, uid) -> {key: value}; point on all rows (unit ids from the units), draws on the bootstrap.
        Returns {key: {"value", "ci"}}."""
        codes = {u: i for i, u in enumerate(dict.fromkeys(self.units))}
        uid0 = np.array([codes[u] for u in self.units])
        point = fn(np.arange(len(self.units)), uid0)
        draws = defaultdict(list)
        for idx, uid in self.boot.draws:
            for k, v in fn(idx, uid).items():
                draws[k].append(v)
        return {k: {"value": rnd(point[k]), "ci": ci(draws[k])} for k in point}


def load(name, part):
    return dict(np.load(OUT / f"{name}_{part}.npz", allow_pickle=False))


def val_pop(records, n_boot):
    arrs = {r: load(r, "val") for r in RUNS}
    ids = arrs[RUNS[0]]["ids"]
    for r in RUNS:
        if not np.array_equal(arrs[r]["ids"], ids):
            raise SystemExit("the saved val predictions cover different recordings")
    return ids, Pop([records[k]["species"] for k in ids], [recordist(records[k]["person"]) for k in ids],
                    [records[k]["genus"] for k in ids], [records[k]["family"] for k in ids],
                    {r: ranked(arrs[r]) for r in RUNS}, n_boot)


def eco_pop(n_boot):
    """ECO-train for naming_s0 and v3_s0 from data/.cache/diag/*_eco.npz (logits there include the prior): the
    recordings whose species the networks name and that have 2 or more ECO-train recordists (as diag_probes)."""
    eco = eco_train_records()
    arrs = {r: dict(np.load(DIAG / f, allow_pickle=False)) for r, f in ECO_RUNS.items()}
    ids = [str(k) for k in arrs["v3_s0"]["ids"]]
    if [str(k) for k in arrs["naming_s0"]["ids"]] != ids:
        raise SystemExit("the two ECO files cover different recordings")
    if any(k not in eco for k in ids):
        raise SystemExit("an ECO file holds a recording outside ECO-train")
    import torch
    ck = torch.load(FLAGSHIP / "v3_s0" / "last.pt", map_location="cpu", weights_only=False)
    names = list(ck["info"]["species"]["species"])
    persons = defaultdict(set)
    for k in ids:
        persons[eco[k]["species"]].add(eco[k]["person"])
    keep = np.array([eco[k]["species"] in names and len(persons[eco[k]["species"]]) >= 2 for k in ids])
    kid = [k for k, m in zip(ids, keep) if m]
    runs = {}
    for r, a in arrs.items():
        runs[r] = ranked({"logits": a["logits"][keep], "log_prior": np.zeros(len(names)),
                          "species_list": np.array(names), "species": np.array([eco[k]["species"] for k in kid])})
    return kid, eco, Pop([eco[k]["species"] for k in kid], [recordist(eco[k]["person"]) for k in kid],
                         [eco[k]["genus"] for k in kid], [eco[k]["family"] for k in kid], runs, n_boot)


def without_poveda(pop):
    return pop.subset(pop.units != POVEDA)


# ---------- A. per species ----------

def species_stats(pop, run, ok_key="ok"):
    """Per species: n, recordists, top-1 and top-5 point, and the top-1 range where the min-count rule allows."""
    ok = pop.runs[run][ok_key].astype(float)
    ok5 = pop.runs[run]["ok5"].astype(float)
    S = len(pop.sp_names)
    n = np.bincount(pop.sp_code, minlength=S)
    draws = []
    for idx, _ in pop.boot.draws:
        c = np.bincount(pop.sp_code[idx], minlength=S)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws.append(np.bincount(pop.sp_code[idx], weights=ok[idx], minlength=S) / c)
    draws = np.array(draws)
    out = {}
    for i, s in enumerate(pop.sp_names):
        m = pop.sp_code == i
        units = len(set(pop.units[m]))
        row = {"n": int(n[i]), "recordists": units, "one_recordist": units == 1}
        if n[i] >= MIN_N:
            row["top1"] = rnd(ok[m].mean())
            row["top5"] = rnd(ok5[m].mean())
            row["ci"] = ci(draws[:, i]) if units >= MIN_RECORDISTS else None
        out[s] = row
    return out


def train_fit(name, records):
    """species -> train top-1 over the subsample, or over every train recording where the subsample was under
    FIT_TRAIN (subsample plus the rest)."""
    sub = load(name, "train_sub")
    ok = correct(sub)
    sp = np.asarray(sub["species"])
    out = {s: (float(ok[sp == s].mean()), int((sp == s).sum()), "subsample") for s in np.unique(sp)}
    path = OUT / f"{name}_train_rest.npz"
    if path.exists():
        rest = dict(np.load(path, allow_pickle=False))
        ok2, sp2 = correct(rest), np.asarray(rest["species"])
        for s in np.unique(sp2):
            v = np.concatenate([ok[sp == s], ok2[sp2 == s]])
            out[s] = (float(v.mean()), len(v), "all train")
    return {s: {"train_top1": rnd(v), "train_n": n, "read": how} for s, (v, n, how) in out.items()}


def miss_share(pop, run, low):
    """Share of the run's val errors that fall in the given species, with its range."""
    lowm = np.isin(pop.species, sorted(low))
    err = ~pop.runs[run]["ok"]

    def fn(idx, uid):
        e = err[idx]
        return {"share": float((e & lowm[idx]).sum() / max(e.sum(), 1)),
                "share_of_val_recordings": float(lowm[idx].mean())}
    return pop.table(fn)


# ---------- B. accuracy against train coverage ----------

def bin_table(pop, run, bin_of_row, labels, top, bottom):
    """Recordist-balanced top-1 per bin, and top minus bottom bin, ranges from the shared draws."""
    ok = pop.runs[run]["ok"].astype(float)
    b = np.asarray(bin_of_row)

    def fn(idx, uid):
        out = {}
        for lab in labels:
            m = b[idx] == lab
            out[lab] = unit_mean(ok[idx][m], uid[m])
        out[f"{top} - {bottom}"] = out[top] - out[bottom]
        return out
    t = pop.table(fn)
    for lab in labels:
        m = b == lab
        t[lab].update(n=int(m.sum()), species=len(set(pop.species[m])), recordists=len(set(pop.units[m])))
    return t


def two_by_two(pop, run, rec_count, n_count):
    """Median split (over the population's species) on train recordists and on train recordings."""
    sp = sorted(set(pop.species))
    mr = float(np.median([rec_count[s] for s in sp]))
    mn = float(np.median([n_count[s] for s in sp]))
    cell = np.array([f"recordists {'>' if rec_count[s] > mr else '<='} {mr:g}, recordings "
                     f"{'>' if n_count[s] > mn else '<='} {mn:g}" for s in pop.species])
    labels = sorted(set(cell))
    ok = pop.runs[run]["ok"].astype(float)

    def fn(idx, uid):
        return {lab: unit_mean(ok[idx][cell[idx] == lab], uid[cell[idx] == lab]) for lab in labels}
    t = pop.table(fn)
    for lab in labels:
        m = cell == lab
        t[lab].update(n=int(m.sum()), species=len(set(pop.species[m])))
    return t


# ---------- C. confusion ----------

def confusion(pop, run, genus_of, family_of):
    pred = pop.runs[run]["pred"]
    ok = pop.runs[run]["ok"]
    pairs = defaultdict(list)
    for s, p, u, o in zip(pop.species, pred, pop.units, ok):
        if not o:
            pairs[(s, str(p))].append(u)
    top = sorted(((k, v) for k, v in pairs.items() if len(v) >= CONFUSION_MIN), key=lambda kv: (-len(kv[1]), kv[0]))
    pg = np.array([genus_of.get(str(p)) for p in pred])
    pf = np.array([family_of.get(str(p)) for p in pred])
    g_ok, f_ok = pg == pop.genus, pf == pop.family

    def fn(idx, uid):
        e = ~ok[idx]
        return {"top1": unit_mean(ok[idx], uid), "genus_top1": unit_mean(g_ok[idx], uid),
                "family_top1": unit_mean(f_ok[idx], uid),
                "pooled_genus_top1": float(g_ok[idx].mean()), "pooled_family_top1": float(f_ok[idx].mean()),
                "errors_within_genus": float((g_ok[idx] & e).sum() / max(e.sum(), 1)),
                "errors_within_family": float((f_ok[idx] & e).sum() / max(e.sum(), 1))}
    return {"pairs": [{"true": a, "predicted": b, "recordings": len(v), "recordists": len(set(v)),
                       "same_genus": genus_of.get(b) == genus_of.get(a)} for (a, b), v in top],
            "n_errors": int((~ok).sum()), "levels": pop.table(fn)}


# ---------- F. confidence against accuracy ----------

def reliability(conf, ok, bins=REL_BINS, min_n=REL_MIN):
    """Equal-width bins over [0, 1]; a bin under min_n recordings is merged into the next one up (the last into
    the one below)."""
    edges = list(np.linspace(0, 1, bins + 1))
    b = np.minimum((conf * bins).astype(int), bins - 1)
    groups, cur = [], []
    for i in range(bins):
        cur.append(i)
        if np.isin(b, cur).sum() >= min_n:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1] += cur
        else:
            groups.append(cur)
    out = []
    for g in groups:
        m = np.isin(b, g)
        if m.any():
            out.append({"from": round(edges[g[0]], 2), "to": round(edges[g[-1] + 1], 2), "n": int(m.sum()),
                        "mean_confidence": rnd(conf[m].mean()), "top1": rnd(ok[m].mean()),
                        "gap": rnd(ok[m].mean() - conf[m].mean())})
    return out


def ece(conf, ok, bins=15):
    from model import score_flagship as sf
    return sf.ece(np.asarray(conf), np.asarray(ok), bins)


def calibration(pop, runs, pairs):
    def fn(idx, uid):
        out = {}
        for r in runs:
            conf, ok = pop.runs[r]["conf"][idx], pop.runs[r]["ok"][idx]
            out[f"{r} ece"] = ece(conf, ok)
            out[f"{r} mean_confidence"] = float(conf.mean())
            out[f"{r} top1"] = float(ok.mean())
            order = np.argsort(-conf, kind="stable")
            for c in COVER:
                keep = order[:max(1, int(round(c * len(order))))]
                out[f"{r} recordist_top1 at {int(c * 100)}%"] = unit_mean(ok[keep], uid[keep])
        for a, b in pairs:
            out[f"{b} - {a} ece"] = out[f"{b} ece"] - out[f"{a} ece"]
        return out
    return {"table": pop.table(fn),
            "reliability": {r: reliability(pop.runs[r]["conf"], pop.runs[r]["ok"].astype(float)) for r in runs}}


# ---------- the read ----------

def cmd_read(a):
    from model import baselines
    baselines.check_lock("val")
    records = baselines.load_rows()
    ids, pop = val_pop(records, a.boot)
    nop = without_poveda(pop)
    train_ids = sorted(read_groups("train"))
    eco_index = list(csv.DictReader(open(ROOT / "data" / ".cache" / "eco" / "v3" / "index.csv")))
    eco_train_ids = sorted({r["recording_id"] for r in eco_index if r["part"] == "train"})
    eco_recs = eco_train_records()
    if any(k not in eco_recs for k in eco_train_ids):
        raise SystemExit("the ECO cache's train part holds a recording outside ECO-train")
    fold1 = train_counts(records, train_ids)
    combined = train_counts({**records, **eco_recs}, train_ids + eco_train_ids)
    counts = {"species_s0": combined, "naming_s0": fold1, "v3_s0": fold1}
    genus_of = {records[k]["species"]: records[k]["genus"] for k in train_ids}
    family_of = {records[k]["species"]: records[k]["family"] for k in train_ids}
    res = {"population": {"val": {"recordings": len(ids), "recordists": len(set(pop.units)),
                                  "species": len(pop.sp_names), "without_poveda": len(nop.units)}},
           "rules": {"boot": a.boot, "min_n": MIN_N, "min_recordists": MIN_RECORDISTS,
                     "recordist_bins": [b[0] for b in RECORDIST_BINS], "recording_bins": [b[0] for b in RECORDING_BINS],
                     "train_cap": TRAIN_CAP, "fit_train": FIT_TRAIN, "reliability_bins": REL_BINS,
                     "reliability_min": REL_MIN, "ece_bins": 15, "confusion_min": CONFUSION_MIN}}

    # reproduction
    res["reproduction"] = {r: {"top1": rnd(pop.runs[r]["ok"].mean()),
                               "species_top1": rnd(np.mean([pop.runs[r]["ok"][pop.species == s].mean()
                                                            for s in pop.sp_names]))} for r in RUNS}
    eco_ids, eco, epop = eco_pop(a.boot)
    enop = without_poveda(epop)
    res["population"]["eco_train"] = {"recordings": len(eco_ids), "recordists": len(set(epop.units)),
                                      "species": len(epop.sp_names), "poveda_rows": int((epop.units == POVEDA).sum())}
    res["reproduction"]["eco_top1"] = {r: rnd(epop.runs[r]["ok"].mean()) for r in ECO_RUNS}
    for r, v in ECO_ANCHOR.items():
        if abs(res["reproduction"]["eco_top1"][r] - v) > 0.0015:
            raise SystemExit(f"ECO-train top-1 for {r} does not match probes.json ({v})")

    # A
    A = {"species": {}, "train_fit": {}, "miss_train_share": {}}
    per = {r: {"all": species_stats(pop, r), "without_poveda": species_stats(nop, r)} for r in RUNS}
    fits = {r: train_fit(r, records) for r in TRAIN_SIDE if (OUT / f"{r}_train_sub.npz").exists()}
    for s in pop.sp_names:
        row = {"fold1_train": fold1.get(s, (0, 0)), "combined_train": combined.get(s, (0, 0)),
               "genus": genus_of.get(s), "family": family_of.get(s)}
        for r in RUNS:
            row[r] = per[r]["all"][s]
            if s in per[r]["without_poveda"]:
                row[f"{r} without Poveda"] = per[r]["without_poveda"][s]
            if r in fits:
                row[f"{r} train"] = fits[r].get(s)
        A["species"][s] = row
    for r, f in fits.items():
        low = sorted(s for s, v in f.items() if v["train_top1"] < FIT_TRAIN)
        A["train_fit"][r] = {"species_read": len(f), "recordings_read": sum(v["train_n"] for v in f.values()),
                             "misses_train_too": low,
                             "subsample_top1": rnd(np.mean(correct(load(r, "train_sub"))))}
        A["miss_train_share"][r] = {"all": miss_share(pop, r, low), "without_poveda": miss_share(nop, r, low),
                                    "status": "description (a share, not a contrast with a zero to exclude)"}
    elig = [s for s in pop.sp_names if per["species_s0"]["all"][s].get("top1") is not None]
    A["changes"] = {f"{b} vs {a}": {"species": len(elig),
                                    "higher": sum(per[b]["all"][s]["top1"] > per[a]["all"][s]["top1"] for s in elig),
                                    "equal": sum(per[b]["all"][s]["top1"] == per[a]["all"][s]["top1"] for s in elig),
                                    "lower": sum(per[b]["all"][s]["top1"] < per[a]["all"][s]["top1"] for s in elig)}
                    for a, b in (("v3_s0", "naming_s0"), ("naming_s0", "species_s0"), ("v3_s0", "species_s0"))}
    A["changes"]["status"] = "description"
    res["A"] = A

    # B
    B = {}
    for r in RUNS:
        rc = {s: counts[r].get(s, (0, 0))[1] for s in pop.sp_names}
        nc = {s: counts[r].get(s, (0, 0))[0] for s in pop.sp_names}
        out = {"counts": "fold-1 train + ECO-train" if r == "species_s0" else "fold-1 train"}
        for key, bins, cnt in (("recordists", RECORDIST_BINS, rc), ("recordings", RECORDING_BINS, nc)):
            labels = [b[0] for b in bins]
            top, bottom = labels[-1], labels[0]
            col = {}
            for pname, p in (("all", pop), ("without_poveda", nop)):
                col[pname] = bin_table(p, r, [bin_of(cnt[s], bins) for s in p.species], labels, top, bottom)
            has2 = r in ECO_RUNS
            if has2:
                ecnt = {s: counts[r].get(s, (0, 0))[0 if key == "recordings" else 1] for s in epop.sp_names}
                for pname, p in (("eco_train", epop), ("eco_train_without_poveda", enop)):
                    if len(p.units) and (pname == "eco_train" or (epop.units == POVEDA).any()):
                        col[pname] = bin_table(p, r, [bin_of(ecnt[s], bins) for s in p.species], labels, top, bottom)
            c = f"{top} - {bottom}"
            col["label"] = label(True, col["all"][c]["value"], col["all"][c]["ci"], col["without_poveda"][c]["value"],
                                 col.get("eco_train", {}).get(c, {}).get("value"), has2,
                                 min(col["all"][top]["species"], col["all"][bottom]["species"]))
            out[key] = col
        out["two_by_two"] = {"all": two_by_two(pop, r, rc, nc), "without_poveda": two_by_two(nop, r, rc, nc),
                             "status": "description (the two counts are collinear)"}
        B[r] = out
    res["B"] = B

    # C
    res["C"] = {r: {"all": confusion(pop, r, genus_of, family_of),
                    "without_poveda": confusion(nop, r, genus_of, family_of)} for r in ("species_s0", "naming_s0")}
    res["C"]["status"] = "description"

    # F
    pairs = [("naming_s0", "species_s0"), ("v3_s0", "species_s0"), ("v3_s0", "naming_s0")]
    res["F"] = {"all": calibration(pop, RUNS, pairs), "without_poveda": calibration(nop, RUNS, pairs),
                "status": "description (no named contrast for the naming half)"}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    Path(a.tables).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tables).write_text(tables(res))
    print(f"written {a.out} and {a.tables}")


# ---------- markdown tables ----------

def pct(v):
    return "" if v is None else f"{100 * v:.1f}"


def rng_s(c):
    return "" if c is None else f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def signed(v, c):
    return "" if v is None else f"{100 * v:+.1f} " + ("" if c is None else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]")


def tables(res):
    L = []
    rep = res["reproduction"]
    L += ["## Reproduction", "", "| network | top-1 | species-balanced top-1 | ECO-train top-1 |", "|---|---|---|---|"]
    for r in RUNS:
        L.append(f"| {r} | {pct(rep[r]['top1'])} | {pct(rep[r]['species_top1'])} | "
                 f"{pct(rep['eco_top1'].get(r))} |")
    A = res["A"]
    L += ["", "## A. Per species (species_s0, eligible species: >= 5 val recordings)", "",
          "| species | val n | val recordists | train n / recordists (fold-1 + ECO) | species_s0 top-1 [range] | "
          "naming_s0 | v3_s0 | species_s0 train top-1 (read) | v3_s0 train top-1 |", "|---|---|---|---|---|---|---|---|---|"]
    rows = [(s, v) for s, v in A["species"].items() if v["species_s0"].get("top1") is not None]
    rows.sort(key=lambda sv: (sv[1]["species_s0"]["top1"], -sv[1]["species_s0"]["n"]))
    for s, v in rows:
        sp = v["species_s0"]
        tr = v.get("species_s0 train") or {}
        tv = v.get("v3_s0 train") or {}
        flag = " (one recordist)" if sp["one_recordist"] else ""
        L.append(f"| {s} | {sp['n']} | {sp['recordists']}{flag} | {v['combined_train'][0]} / {v['combined_train'][1]} | "
                 f"{pct(sp['top1'])} {rng_s(sp['ci'])} | {pct(v['naming_s0']['top1'])} | {pct(v['v3_s0']['top1'])} | "
                 f"{pct(tr.get('train_top1'))} ({tr.get('train_n', '')}) | {pct(tv.get('train_top1'))} |")
    for r, f in A["train_fit"].items():
        sh = A["miss_train_share"][r]
        L += ["", f"{r}: train subsample top-1 {pct(f['subsample_top1'])}, {f['recordings_read']} train recordings "
                  f"read over {f['species_read']} species; under {FIT_TRAIN:.0%} on train: {len(f['misses_train_too'])} "
                  f"species ({', '.join(f['misses_train_too'])}). Share of val errors in them: "
                  f"{pct(sh['all']['share']['value'])} {rng_s(sh['all']['share']['ci'])} (without Poveda "
                  f"{pct(sh['without_poveda']['share']['value'])}); share of val recordings in them "
                  f"{pct(sh['all']['share_of_val_recordings']['value'])}."]
    L += ["", "Per-species changes over the eligible species (description): " + "; ".join(
        f"{k}: {v['higher']} higher, {v['equal']} equal, {v['lower']} lower" for k, v in A["changes"].items()
        if k != "status") + "."]
    L += ["", "## B. Recordist-balanced top-1 by train coverage", ""]
    for key in ("recordists", "recordings"):
        labels = res["rules"][f"{key[:-1]}_bins"]
        L += [f"### By train {key}", "", "| network | population | " + " | ".join(labels) +
              f" | {labels[-1]} - {labels[0]} | label |", "|---|---|" + "---|" * (len(labels) + 2)]
        for r in RUNS:
            col = res["B"][r][key]
            for pname in ("all", "without_poveda", "eco_train", "eco_train_without_poveda"):
                if pname not in col:
                    continue
                t = col[pname]
                c = f"{labels[-1]} - {labels[0]}"
                cells = [f"{pct(t[l]['value'])} {rng_s(t[l]['ci'])} (n {t[l]['n']}, {t[l]['species']} sp, "
                         f"{t[l]['recordists']} rec)" for l in labels]
                lab = col["label"]["label"] + (f" ({'; '.join(col['label']['failed'])})" if col['label']['failed'] else "")
                L.append(f"| {r} | {pname} | " + " | ".join(cells) + f" | {signed(t[c]['value'], t[c]['ci'])} | "
                         f"{lab if pname == 'all' else ''} |")
        L.append("")
    L += ["### 2x2 (median split over val species), description", "", "| network | cell | top-1 [range] | n | species |",
          "|---|---|---|---|---|"]
    for r in RUNS:
        for cell, v in res["B"][r]["two_by_two"]["all"].items():
            L.append(f"| {r} | {cell} | {pct(v['value'])} {rng_s(v['ci'])} | {v['n']} | {v['species']} |")
    L += ["", "## C. Confusion (description)", ""]
    for r in ("species_s0", "naming_s0"):
        c = res["C"][r]["all"]
        lv = c["levels"]
        L += [f"### {r}: {c['n_errors']} val errors", "",
              f"Recordist-balanced top-1 {pct(lv['top1']['value'])} {rng_s(lv['top1']['ci'])}, genus "
              f"{pct(lv['genus_top1']['value'])} {rng_s(lv['genus_top1']['ci'])}, family "
              f"{pct(lv['family_top1']['value'])} {rng_s(lv['family_top1']['ci'])}. Errors within the true genus: "
              f"{pct(lv['errors_within_genus']['value'])} {rng_s(lv['errors_within_genus']['ci'])}; within the family: "
              f"{pct(lv['errors_within_family']['value'])} {rng_s(lv['errors_within_family']['ci'])}.", "",
              "| true | predicted | recordings | recordists | same genus |", "|---|---|---|---|---|"]
        for p in c["pairs"]:
            L.append(f"| {p['true']} | {p['predicted']} | {p['recordings']} | {p['recordists']} | "
                     f"{'yes' if p['same_genus'] else 'no'} |")
        L.append("")
    L += ["## F. Confidence against accuracy (description)", "",
          "| network | population | ECE (15 bins) | mean confidence | top-1 | recordist top-1 at most confident 50% | 75% | 100% |",
          "|---|---|---|---|---|---|---|---|"]
    for pname in ("all", "without_poveda"):
        t = res["F"][pname]["table"]
        for r in RUNS:
            L.append(f"| {r} | {pname} | {pct(t[f'{r} ece']['value'])} {rng_s(t[f'{r} ece']['ci'])} | "
                     f"{pct(t[f'{r} mean_confidence']['value'])} | {pct(t[f'{r} top1']['value'])} | " +
                     " | ".join(f"{pct(t[f'{r} recordist_top1 at {int(c * 100)}%']['value'])} "
                                f"{rng_s(t[f'{r} recordist_top1 at {int(c * 100)}%']['ci'])}" for c in COVER) + " |")
    L += ["", "Paired ECE differences (points): " + "; ".join(
        f"{k[:-4]}: {signed(v['value'], v['ci'])}" for k, v in res["F"]["all"]["table"].items()
        if " - " in k), ""]
    for r in RUNS:
        L += [f"Reliability {r} (all val):", "", "| confidence | n | mean confidence | top-1 | top-1 minus confidence |",
              "|---|---|---|---|---|"]
        for b in res["F"]["all"]["reliability"][r]:
            L.append(f"| {b['from']:.1f} to {b['to']:.1f} | {b['n']} | {pct(b['mean_confidence'])} | {pct(b['top1'])} | "
                     f"{signed(b['gap'], None)} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------- command line ----------

def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="val predictions for every run, then the reproduction gate")
    p.add_argument("--runs", nargs="+", default=list(RUNS))
    t = sub.add_parser("train-side", help="capped fold-1 train subsample, eval mode as the scorer")
    t.add_argument("--runs", nargs="+", default=list(TRAIN_SIDE))
    for x in (p, t):
        x.add_argument("--device", default="cpu")
        x.add_argument("--threads", type=int, default=4)
    r = sub.add_parser("read", help="the analyses, from the saved predictions")
    r.add_argument("--out", default="experiments/per_species/naming/results.json")
    r.add_argument("--tables", default="experiments/per_species/naming/logs/tables.md")
    r.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    {"predict": cmd_predict, "train-side": cmd_train_side, "read": lambda a: cmd_read(a)}[a.cmd](a)


if __name__ == "__main__":
    main()
