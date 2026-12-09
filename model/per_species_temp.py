"""Per-species temperature read of fold-1 val: description of development data, nothing here selects or tunes.

    uv run --offline python -m model.per_species_temp predict [--run data/.cache/flagship/v3_s0]   # CPU inference
    uv run --offline python -m model.per_species_temp read [--out experiments/per_species/temperature/results.json]

predict: loads the run with score_split.load_run and reads every val group with score_flagship.predict (full
network and true species fed in), as the scorer does; writes the pass-file format (ids, species, person, y, T,
T_true, logits without the log prior, log_prior, species_list) to data/.cache/analysis/temp/<run>_val.npz.

read: the seed-0 network (v3_s0, from predict) and the seed-1 network (tm_T0's final pass, passes/p17_val.npz, no
inference) beside B1 (species mean of fold-1 train, data/.cache/baselines). Reproduction gate first.
- D, per species: MAE and MAE minus B1; within-species slope (prediction on truth, both centred on the species'
  val means) for species with at least SLOPE_MIN_N recordings, SLOPE_MIN_RECORDISTS recordists and a val
  temperature range of at least SLOPE_MIN_SPREAD; the overall within-species slope (metrics.within_species_slope).
- E, train coverage: per val recording, from its species' fold-1 train temperatures: outings (recordist plus
  date), recordings, spread (90th minus 10th percentile), inside the 10th-90th percentile or how far outside.
  Measure: |model - y| - |B1 - y|, recordist-balanced. Named contrast: outside minus inside. Within-species slope
  inside each tertile of train spread (tertiles over val species).
- Species-mean share: squared correlation of each prediction with the train mean of the species the network names.
Rules: recordist = person with every Poveda name as one (train_flagship.recordist); ranges from N_BOOT recordist
draws (one set per population, so differences are paired); per-species ranges only with at least RANGE_MIN_N
recordings and RANGE_MIN_RECORDISTS recordists, drawn over that species' recordists; every read with and without
Poveda. A finding needs a named contrast whose range excludes zero, the same sign without Poveda and the same
sign for the second seed; anything else, and every single-species number, is description.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from model import baselines, metrics
from model import score_flagship as sf
from model.train_flagship import POVEDA, recordist

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / ".cache" / "analysis" / "temp"
V3_RUN = ROOT / "data" / ".cache" / "flagship" / "v3_s0"
T0_PASS = ROOT / "data" / ".cache" / "flagship" / "tm_T0" / "passes" / "p17_val.npz"
RESULTS = ROOT / "experiments" / "per_species" / "temperature" / "results.json"

N_BOOT = metrics.N_BOOT
SLOPE_MIN_N, SLOPE_MIN_RECORDISTS, SLOPE_MIN_SPREAD = 8, 3, 2.0
RANGE_MIN_N, RANGE_MIN_RECORDISTS = 5, 2
PCT = (10, 90)
# the numbers this read must reproduce (experiments/split_networks, experiments/train_method), to 0.01 C
GATE = {("v3", "recordist_mae"): 3.06, ("v3", "pooled_mae"): 3.38, ("T0", "recordist_mae"): 3.26,
        ("B1", "recordist_mae"): 3.41}
GATE_TOL = 0.01
MODELS = ("v3", "T0")          # seed 0 then the second seed


# ---------- rules (tested on synthetic data) ----------

def without_poveda(persons):
    """Mask of rows whose recordist is not Poveda (every name holding it)."""
    return np.array([POVEDA not in p for p in persons], dtype=bool)


def slope_eligible(y, units, min_n=SLOPE_MIN_N, min_rec=SLOPE_MIN_RECORDISTS, min_spread=SLOPE_MIN_SPREAD):
    """One species' val rows: enough recordings, recordists and temperature range for its own slope."""
    y = np.asarray(y, dtype=float)
    return len(y) >= min_n and len(set(units)) >= min_rec and float(y.max() - y.min()) >= min_spread


def range_allowed(n, n_units, min_n=RANGE_MIN_N, min_rec=RANGE_MIN_RECORDISTS):
    return n >= min_n and n_units >= min_rec


def coverage(y, train_y, pct=PCT):
    """(inside, distance outside, low, high): y against the 10th-90th percentile of its species' train
    temperatures (linear interpolation); distance 0 inside."""
    lo, hi = (float(v) for v in np.percentile(np.asarray(train_y, dtype=float), pct))
    dist = max(lo - y, y - hi, 0.0)
    return dist == 0.0, float(dist), lo, hi


def centred_slope(y, p, species, min_n=3):
    """metrics.within_species_slope on arrays: truth and prediction centred on each species' own means (species
    with min_n or more rows), least-squares slope of prediction on truth."""
    y, p, species = np.asarray(y, float), np.asarray(p, float), np.asarray(species)
    codes, sp = np.unique(species, return_inverse=True)
    n = np.bincount(sp, minlength=len(codes))
    keep = n[sp] >= min_n
    if not keep.any():
        return float("nan")
    yc = y - (np.bincount(sp, y, len(codes)) / np.maximum(n, 1))[sp]
    pc = p - (np.bincount(sp, p, len(codes)) / np.maximum(n, 1))[sp]
    yc, pc = yc[keep], pc[keep]
    den = float(yc @ yc)
    return float(yc @ pc / den) if den > 0 else float("nan")


def balanced(v, labels, mask=None):
    """Mean over labels of each label's mean of v (rows in mask only; labels without rows drop out)."""
    v, labels = np.asarray(v, float), np.asarray(labels)
    if mask is not None:
        v, labels = v[mask], labels[mask]
    if not len(v):
        return float("nan")
    _, inv = np.unique(labels, return_inverse=True)
    return float(np.mean(np.bincount(inv, v) / np.bincount(inv)))


# ---------- recordist bootstrap ----------

def draws(units, n=N_BOOT, seed=0):
    """n draws of the recordists with replacement (as metrics.resample by person): (row index, copy label) per
    draw; a recordist drawn twice appears twice, under two labels."""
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
    return [round(float(np.nanpercentile(v, c)), 3) for c in metrics.CI] if np.isfinite(v).any() else None


def rnd(x):
    return round(float(x), 3) + 0.0 if np.isfinite(x) else None


def boot(fn, units, n=N_BOOT, seed=0):
    """fn(idx, labels) -> {name: value}; point on all rows, ranges from n recordist draws shared by every name."""
    units = np.asarray(units)
    point = fn(np.arange(len(units)), units)
    acc = defaultdict(list)
    for idx, lab in draws(units, n, seed):
        for k, v in fn(idx, lab).items():
            acc[k].append(v)
    return {k: {"value": rnd(v), "ci": ci(acc[k])} for k, v in point.items()}


def excludes_zero(c):
    return c is not None and (c[0] > 0 or c[1] < 0)


# ---------- predict ----------

def predict(run=V3_RUN, device="cpu", out_dir=OUT_DIR, threads=4):
    import torch
    from model import flagship as fl
    from model import score_split as ss
    from model.train_flagship import val_arrays
    torch.set_num_threads(threads)
    baselines.check_lock("val")
    records = baselines.load_rows()
    _, val_ids = sf.populations(records)
    if any(records[k]["y"] is None for k in val_ids):
        raise SystemExit("a val temperature is hidden; the population touches locked test rows")
    t0 = time.time()
    scorer = ss.load_run(run, device)
    print(f"loaded {run} ({time.time() - t0:.0f} s)", flush=True)
    index, spec, env = sf.read_cache(sf.CACHE)
    groups = sf.recording_groups(index)
    if sorted(groups) != val_ids:
        raise SystemExit(f"the cache holds {len(groups)} val recordings, the population {len(val_ids)}")
    sp_i = {s: i for i, s in enumerate(scorer.species)}
    true_sp = {k: sp_i.get(records[k]["species"]) for k in val_ids}
    conds = {"F": {}, "F_true_species": {"true_species": True}}
    p = sf.predict(scorer, groups, spec, env, true_sp, conditions=conds, device=device,
                   fetch=fl.Cache(sf.CACHE).raw_group)
    print(f"read {sum(len(g) for g in groups.values())} groups ({time.time() - t0:.0f} s)", flush=True)
    log_prior = scorer.net.log_prior.cpu().numpy()
    pred = {k: {"T": t, "logits": lg - log_prior} for k, (t, lg) in p["F"].items()}
    arr = val_arrays(pred, val_ids, records, scorer.species, log_prior)
    arr["T_true"] = np.array([p["F_true_species"][k][0] for k in val_ids])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{Path(run).name}_val.npz"
    np.savez(out, **arr)
    print(f"written {out}", flush=True)
    return out


# ---------- read ----------

def load_arrays(path, val_ids, records):
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    if list(a["ids"]) != list(val_ids):
        raise SystemExit(f"{path}: its recordings are not the scorer's val population")
    if np.max(np.abs(a["y"] - np.array([records[k]["y"] for k in val_ids]))) > 1e-6:
        raise SystemExit(f"{path}: its truth differs from the records")
    return a


def train_means(train):
    by = defaultdict(list)
    for r in train:
        by[r["species"]].append(r["y"])
    return {s: float(np.mean(v)) for s, v in by.items()}, by


def assemble(v3_path=None, t0_path=T0_PASS):
    baselines.check_lock("val")
    records = baselines.load_rows()
    train_ids, val_ids = sf.populations(records)
    if any(records[k]["y"] is None for k in train_ids + val_ids):
        raise SystemExit("a train or val temperature is hidden; the population touches locked test rows")
    train = [records[k] for k in train_ids]
    b1 = sf.read_references(val_ids, records, {"B1": (sf.BASE_PREDS, "B1")})["B1"]
    v3 = load_arrays(v3_path or OUT_DIR / f"{V3_RUN.name}_val.npz", val_ids, records)
    t0 = load_arrays(t0_path, val_ids, records)
    means, train_y = train_means(train)
    outings = defaultdict(set)
    for r in train:
        outings[r["species"]].add((recordist(r["person"]), r["date"]))
    d = {"ids": np.array(val_ids), "y": np.array([records[k]["y"] for k in val_ids]),
         "species": np.array([records[k]["species"] for k in val_ids]),
         "person": np.array([records[k]["person"] for k in val_ids]),
         "B1": np.array([b1[k] for k in val_ids]), "v3": v3["T"], "v3_true": v3["T_true"], "T0": t0["T"]}
    d["unit"] = np.array([recordist(p) for p in d["person"]])
    # B1 must be the species mean of this train population, or coverage reads another population than B1
    b1_check = [abs(b1[k] - means[records[k]["species"]]) for k in val_ids if records[k]["species"] in means]
    cov = [coverage(y, train_y[s]) if s in train_y else (False, np.nan, np.nan, np.nan)
           for y, s in zip(d["y"], d["species"])]
    d["inside"] = np.array([c[0] for c in cov])
    d["dist"] = np.array([c[1] for c in cov])
    d["train_spread"] = np.array([c[3] - c[2] for c in cov])
    d["train_n"] = np.array([len(train_y.get(s, ())) for s in d["species"]])
    d["train_outings"] = np.array([len(outings.get(s, ())) for s in d["species"]])
    for name, a in (("v3", v3), ("T0", t0)):
        names = np.asarray(a["species_list"])
        hat = names[np.argmax(a["logits"] + a["log_prior"], axis=1)]
        d[f"{name}_hat_mean"] = np.array([means.get(s, np.nan) for s in hat])
        d[f"{name}_correct"] = hat == d["species"]
    info = {"n_val": len(val_ids), "n_train": len(train_ids), "b1_is_train_species_mean_max_diff": float(max(b1_check)),
            "val_species_without_train": int(sum(s not in means for s in set(d["species"].tolist())))}
    return d, info


def species_table(d, mask, n=N_BOOT):
    """Per species: counts, MAE of B1 / v3 / T0, MAE minus B1 (ranges by the species' recordists when allowed),
    within-species slope when eligible."""
    out = {}
    for s in sorted(set(d["species"][mask].tolist())):
        m = mask & (d["species"] == s)
        y, units = d["y"][m], d["unit"][m]
        row = {"n": int(m.sum()), "recordists": len(set(units.tolist())),
               "poveda_share": rnd(np.mean([POVEDA in u for u in units])), "val_range": rnd(y.max() - y.min()),
               "train_n": int(d["train_n"][m][0]), "train_outings": int(d["train_outings"][m][0]),
               "train_spread": rnd(d["train_spread"][m][0])}
        e = {c: np.abs(d[c][m] - y) for c in ("B1",) + MODELS}
        eligible = slope_eligible(y, units)
        row["slope_eligible"] = eligible

        def fn(idx, lab):
            o = {f"{c} mae": float(e[c][idx].mean()) for c in e}
            for c in MODELS:
                o[f"{c} - B1"] = o[f"{c} mae"] - o["B1 mae"]
                if eligible:
                    yy, pp = y[idx], d[c][m][idx]
                    yc = yy - yy.mean()
                    den = float(yc @ yc)
                    o[f"{c} slope"] = float(yc @ (pp - pp.mean()) / den) if den > 0 else float("nan")
            return o
        if range_allowed(row["n"], row["recordists"]):
            row.update(boot(fn, units, n))
        else:
            row.update({k: {"value": rnd(v), "ci": None} for k, v in fn(np.arange(row["n"]), units).items()})
        out[s] = row
    return out


def slope_summary(table):
    elig = {s: r for s, r in table.items() if r["slope_eligible"]}
    signs = {s: (np.sign(r["v3 slope"]["value"] or 0), np.sign(r["T0 slope"]["value"] or 0)) for s, r in elig.items()}
    return {"eligible": len(elig), "sign_agrees_across_seeds": int(sum(a == b and a != 0 for a, b in signs.values())),
            "positive_both": int(sum(a > 0 and b > 0 for a, b in signs.values())),
            "range_above_zero": {c: int(sum(r[f"{c} slope"]["ci"] is not None and r[f"{c} slope"]["ci"][0] > 0
                                            for r in elig.values())) for c in MODELS},
            "range_below_zero": {c: int(sum(r[f"{c} slope"]["ci"] is not None and r[f"{c} slope"]["ci"][1] < 0
                                            for r in elig.values())) for c in MODELS}}


def skill_summary(table):
    ranged = {s: r for s, r in table.items() if r["v3 - B1"]["ci"] is not None}
    out = {"species_with_range": len(ranged)}
    for c in MODELS:
        out[f"{c} better than B1 (range below 0)"] = int(sum(r[f"{c} - B1"]["ci"][1] < 0 for r in ranged.values()))
        out[f"{c} worse than B1 (range above 0)"] = int(sum(r[f"{c} - B1"]["ci"][0] > 0 for r in ranged.values()))
    out["sign of (model - B1) agrees across seeds"] = int(sum(
        np.sign(r["v3 - B1"]["value"]) == np.sign(r["T0 - B1"]["value"]) for r in ranged.values()))
    return out


DIST_BINS = ((0.0, 0.0, "inside"), (0.0, 2.0, "outside by up to 2 C"), (2.0, 4.0, "outside by 2-4 C"),
             (4.0, np.inf, "outside by over 4 C"))


def spread_tertiles(d, mask):
    """Species-level tertile (0, 1, 2) of train spread over the val species in mask; per row."""
    sp = sorted(set(d["species"][mask].tolist()))
    spread = {s: float(d["train_spread"][d["species"] == s][0]) for s in sp}
    cuts = np.quantile(list(spread.values()), [1 / 3, 2 / 3])
    return np.array([int(np.searchsorted(cuts, spread[s], side="right")) if s in spread else -1
                     for s in d["species"]]), [round(float(c), 2) for c in cuts]


def coverage_read(d, mask, n=N_BOOT):
    sub = {k: v[mask] for k, v in d.items()}
    tert, cuts = spread_tertiles(sub, np.ones(len(sub["y"]), bool))
    outt, cutso = outing_tertiles(sub)
    diff = {c: np.abs(sub[c] - sub["y"]) - np.abs(sub["B1"] - sub["y"]) for c in MODELS + ("v3_true",)}
    # the same measure for a prediction that keeps each species' val predictions but ignores which recording
    # they belong to (exact mean over within-species shuffles), and the model's excess over it
    for c in MODELS + ("v3_true",):
        null = shuffle_null(sub[c], sub["y"], sub["species"]) - np.abs(sub["B1"] - sub["y"])
        diff[f"{c} shuffled"] = null
        diff[f"{c} excess"] = diff[c] - null

    def fn(idx, lab):
        o = {}
        ins = sub["inside"][idx]
        for c, v in diff.items():
            vi = v[idx]
            a, b = balanced(vi, lab, ins), balanced(vi, lab, ~ins)
            o[f"{c} inside"], o[f"{c} outside"], o[f"{c} outside - inside"] = a, b, b - a
            dist = sub["dist"][idx]
            for lo, hi, name in DIST_BINS[1:]:
                o[f"{c} {name}"] = balanced(vi, lab, (~ins) & (dist > lo) & (dist <= hi))
            for t in range(3):
                o[f"{c} outings tertile {t + 1}"] = balanced(vi, lab, outt[idx] == t)
        for c in MODELS + ("v3_true",):
            for t in range(3):
                k = tert[idx] == t
                o[f"{c} slope spread tertile {t + 1}"] = centred_slope(sub["y"][idx][k], sub[c][idx][k],
                                                                       sub["species"][idx][k])
            o[f"{c} slope spread top - bottom"] = o[f"{c} slope spread tertile 3"] - o[f"{c} slope spread tertile 1"]
        return o
    res = boot(fn, sub["unit"], n)
    counts = {"inside": int(sub["inside"].sum()), "outside": int((~sub["inside"]).sum()),
              "recordists inside": len(set(sub["unit"][sub["inside"]].tolist())),
              "recordists outside": len(set(sub["unit"][~sub["inside"]].tolist()))}
    for lo, hi, name in DIST_BINS[1:]:
        counts[name] = int(((~sub["inside"]) & (sub["dist"] > lo) & (sub["dist"] <= hi)).sum())
    for t in range(3):
        k = tert == t
        counts[f"spread tertile {t + 1}"] = {"recordings": int(k.sum()), "species": len(set(sub["species"][k].tolist()))}
        k = outt == t
        counts[f"outings tertile {t + 1}"] = {"recordings": int(k.sum()), "species": len(set(sub["species"][k].tolist()))}
    return {"counts": counts, "spread_tertile_cuts_c": cuts, "outing_tertile_cuts": cutso, "values": res}


def shuffle_null(p, y, species):
    """Per recording: mean over its species' val recordings j of |p_j - y_i| (its own included), the expected
    absolute error when the species' predictions are dealt out at random inside the species."""
    out = np.empty(len(y))
    for s in set(species.tolist()):
        k = np.flatnonzero(species == s)
        out[k] = np.abs(p[k][None, :] - y[k][:, None]).mean(1)
    return out


def outing_tertiles(sub):
    sp = sorted(set(sub["species"].tolist()))
    outs = {s: int(sub["train_outings"][sub["species"] == s][0]) for s in sp}
    cuts = np.quantile(list(outs.values()), [1 / 3, 2 / 3])
    return np.array([int(np.searchsorted(cuts, outs[s], side="right")) for s in sub["species"]]), \
        [round(float(c), 2) for c in cuts]


def mean_share(d, mask, n=N_BOOT):
    """How much of each prediction is the train mean of the species the network names (v3, T0) or of the true
    species (v3_true, B1's own mean)."""
    sub = {k: v[mask] for k, v in d.items()}
    pairs = {"v3": "v3_hat_mean", "T0": "T0_hat_mean", "v3_true": "B1"}

    def fn(idx, lab):
        o = {}
        for c, ref in pairs.items():
            p, r = sub[c][idx], sub[ref][idx]
            ok = np.isfinite(r)
            o[f"{c} r2 with species mean"] = float(np.corrcoef(p[ok], r[ok])[0, 1] ** 2)
            o[f"{c} sd prediction"] = float(np.std(p[ok]))
            o[f"{c} sd around species mean"] = float(np.std(p[ok] - r[ok]))
            o[f"{c} sd of species mean"] = float(np.std(r[ok]))
            o[f"{c} slope on species mean"] = float(np.polyfit(r[ok], p[ok], 1)[0])
        o["truth sd around B1"] = float(np.std(sub["y"][idx] - sub["B1"][idx]))
        return o
    res = boot(fn, sub["unit"], n)
    res["named correctly share"] = {c: rnd(np.mean(sub[f"{c}_correct"])) for c in MODELS}
    return res


def gate(ov):
    got = {f"{m} {k}": ov[f"{m} {k}"]["value"] for m, k in GATE}
    miss = {f"{m} {k}": (got[f"{m} {k}"], a) for (m, k), a in GATE.items() if abs(got[f"{m} {k}"] - a) > GATE_TOL}
    return {"anchors": {f"{m} {k}": a for (m, k), a in GATE.items()}, "got": got, "passed": not miss, "misses": miss}


def findings(cov_all, cov_np):
    """Each named contrast (coverage: outside minus inside, as planned and as excess over the within-species
    shuffle) under the four conditions, for the seed-0 network."""
    out = {}
    for name, key in (("coverage outside - inside", "v3 outside - inside"),
                      ("coverage outside - inside, excess over shuffle", "v3 excess outside - inside")):
        a, b = cov_all["values"][key], cov_np["values"][key]
        t = cov_all["values"][key.replace("v3", "T0", 1)]
        conds = {"range excludes zero": excludes_zero(a["ci"]),
                 "same sign without Poveda": np.sign(a["value"]) == np.sign(b["value"]),
                 "same sign for the second seed": np.sign(a["value"]) == np.sign(t["value"])}
        out[name] = {"conditions": {c: bool(v) for c, v in conds.items()},
                     "label": "finding" if all(conds.values()) else "description"}
    return out


def read(out=RESULTS, v3_path=None, n=N_BOOT):
    t0 = time.time()
    d, info = assemble(v3_path)
    allm = np.ones(len(d["y"]), bool)
    nop = without_poveda(d["person"])
    pops = {"all": allm, "without Poveda": nop}
    res = {"info": info | {"boot": n, "populations": {p: {"recordings": int(m.sum()),
                                                          "recordists": len(set(d["unit"][m].tolist())),
                                                          "species": len(set(d["species"][m].tolist()))}
                                                      for p, m in pops.items()}}}
    res["overall"] = {p: overall_read(d, m, n) for p, m in pops.items()}
    res["gate"] = gate(res["overall"]["all"])
    print(json.dumps(res["gate"]), flush=True)
    if not res["gate"]["passed"]:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
        raise SystemExit("reproduction gate missed; nothing else read")
    only_poveda = sorted(s for s in set(d["species"].tolist()) if not (nop & (d["species"] == s)).any())
    res["info"]["species_only_poveda"] = len(only_poveda)
    res["species"] = {p: species_table(d, m, n) for p, m in pops.items()}
    res["slopes"] = {p: slope_summary(t) for p, t in res["species"].items()}
    res["skill"] = {p: skill_summary(t) for p, t in res["species"].items()}
    res["coverage"] = {p: coverage_read(d, m, n) for p, m in pops.items()}
    res["species_mean_share"] = {p: mean_share(d, m, n) for p, m in pops.items()}
    res["labels"] = findings(res["coverage"]["all"], res["coverage"]["without Poveda"])
    res["info"]["seconds"] = round(time.time() - t0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    rows = [{"recording_id": i, "species": s, "unit": u, "y": float(y), "inside": bool(a), "dist": float(b),
             "train_n": int(c), "train_outings": int(o), "train_spread": float(sp)}
            for i, s, u, y, a, b, c, o, sp in zip(d["ids"], d["species"], d["unit"], d["y"], d["inside"], d["dist"],
                                                  d["train_n"], d["train_outings"], d["train_spread"])]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "coverage_rows.json").write_text(json.dumps(rows))
    print(f"written {out} ({res['info']['seconds']} s)", flush=True)
    return res


def overall_read(d, mask, n=N_BOOT):
    sub = {k: v[mask] for k, v in d.items()}
    cols = ("B1", "v3", "v3_true", "T0")

    def fn(idx, lab):
        y, sp = sub["y"][idx], sub["species"][idx]
        o = {}
        for m in cols:
            e = np.abs(sub[m][idx] - y)
            o[f"{m} pooled_mae"] = float(e.mean())
            o[f"{m} recordist_mae"] = balanced(e, lab)
            o[f"{m} species_mae"] = balanced(e, sp)
            o[f"{m} within_species_slope"] = centred_slope(y, sub[m][idx], sp)
        for m in ("v3", "T0"):
            o[f"{m} - B1 recordist_mae"] = o[f"{m} recordist_mae"] - o["B1 recordist_mae"]
        return o
    return boot(fn, sub["unit"], n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--run", default=str(V3_RUN))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    r = sub.add_parser("read")
    r.add_argument("--out", default=str(RESULTS))
    r.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        predict(Path(a.run), a.device, threads=a.threads)
    else:
        read(Path(a.out), n=a.boot)


if __name__ == "__main__":
    main()
