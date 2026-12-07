"""Scorer for the flagship v3 network on fold-1 val, beside matched references (BUILD_SPEC "Scorer").

    uv run --offline python -m model.score_flagship --run data/.cache/v3/runs/<name>   # last.pt + references
    uv run --offline python -m model.score_flagship --references                        # references only

Population: the fold-1 val recordings with a song window in the frozen clips snapshot (as model/data.py),
which must equal the cache's val recordings and the recordings in every reference file. Every column is
scored on exactly these recordings with the same metrics.

Flagship predictions: each val recording's song windows in consecutive groups of 4 (by position; the last
group may be shorter and is masked), and the recording's prediction is the mean over its groups of the
temperature and of the logits. Conditions: full; ultrasound off; rhythm off; true species fed in.

Metrics, each with a recordist-bootstrap 95% range (metrics.resample by person, one set of draws for every
column, so deltas are paired):
- temperature: MAE pooled, species-balanced, recordist-balanced; within-species slope (prediction change per
  true degree, species with 3 or more recordings); across-outing correlation and partial correlation given
  the kNN place / day / hour control (metrics.across_outing; the control is fitted on train labels only);
- naming (flagship only): top-1, species-balanced top-1, top-5 at recording level, and calibration of the
  species probabilities (softmax of the recording's mean logits): mean top-1 confidence beside top-1
  accuracy, and expected calibration error over 15 equal-width confidence bins.
Subsets: all val; without Poveda (val's largest recordist; a second development view, since a new
recordist-disjoint dev split would need its own training run); the well-represented species (fixed from
TRAIN before scoring: at least 4 independent outings, person plus date, and at least a 6 degC range);
full-band groups: the highest octave band the native rate (data/decoded.csv) holds entirely, by
prepare_data.band_top (a band cut by Nyquist counts as unavailable). Naming is reported with and
without ultrasound in every subset.

References (columns): v1 = model A last pass (A_last), probe = the periodic probe head (H), B1 = species
mean (baselines.py), B2 = the per-species rate formula (B2 is known-species: it is given the true name).

Interface the network module must provide (model/flagship.py):
- load_for_scoring(path, device) -> torch module in eval mode holding the EMA weights with BatchNorm
  statistics recomputed on train windows (stored that way in last.pt, or recomputed by this call);
- module.species: species names in logit order;
- module(spec, env, mask, rhythm=True, ultrasound=True, species=None) -> (temperature [B], logits [B, S],
  readings [B, K]); spec B x W x 2 x 129 x 430 and env B x W x 8 x 10000 are float32 cache values as
  stored (the module standardises and centre-crops itself), mask B x W bool (True = a real window),
  species a LongTensor [B] of indices into module.species or None (predicted). logits are the posterior
  logits (log prior included), so their ranking is the naming.
"""
import argparse
import csv
import functools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import baselines, metrics  # noqa: E402
from model import data as md  # noqa: E402

SPLIT = "exp1_fold1"
DATA = ROOT / "data"
CACHE = DATA / ".cache" / "v3"
CLIPS = DATA / ".cache" / "runs" / "exp1_fold1_A_s0" / "clips.csv"
V1_PREDS = DATA / ".cache" / "references" / "v1_val_preds.csv"
PROBE_PREDS = DATA / ".cache" / "dev_runs" / "v2_init" / "periodic_s0_val_preds.csv"
BASE_PREDS = baselines.OUT / f"{SPLIT}_val_predictions.csv"
REFERENCES = ("v1", "probe", "B1", "B2")
GROUP = 4
WELL_MIN_OUTINGS = 4
WELL_MIN_RANGE_C = 6.0
ECE_BINS = 15
POVEDA = "Poveda"
CONDITIONS = {"F": {}, "F_no_ultrasound": {"ultrasound": False}, "F_no_rhythm": {"rhythm": False},
              "F_true_species": {"true_species": True}}
NAMED = ("F", "F_no_ultrasound", "F_no_rhythm")


# ---------- populations ----------

def populations(records, clips=CLIPS):
    """(train ids, val ids), sorted: split-file train rows and scored-list val rows with a song window."""
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(md.SPLITS / f"{SPLIT}.csv"))}
    wins = md.clip_windows(clips)
    scored_val = set(md.scored_ids(SPLIT, "val"))
    ok = lambda k: k in records and wins.get(k, {}).get("song")  # noqa: E731
    train = sorted(k for k, s in split.items() if s == "train" and ok(k))
    val = sorted(k for k, s in split.items() if s == "val" and k in scored_val and ok(k))
    return train, val


def well_represented(train_rows, min_outings=WELL_MIN_OUTINGS, min_range=WELL_MIN_RANGE_C):
    """Species with at least min_outings independent outings (person plus date) and a temperature
    range of at least min_range in TRAIN."""
    outings, temps = defaultdict(set), defaultdict(list)
    for r in train_rows:
        outings[r["species"]].add((r["person"], r["date"]))
        temps[r["species"]].append(r["y"])
    return sorted(s for s in outings
                  if len(outings[s]) >= min_outings and max(temps[s]) - min(temps[s]) >= min_range)


@functools.lru_cache(maxsize=None)
def rate_group(native_sr):
    """The highest octave band (prepare_data.OCT_BANDS) the native rate holds entirely."""
    if not native_sr:
        return "unknown"
    sys.path.insert(0, str(DATA))
    import prepare_data as pd
    full = [hi for lo, hi in pd.OCT_BANDS if (t := pd.band_top(lo, hi, int(native_sr))) is not None and t[2] >= hi]
    return f"full band to {full[-1] // 1000} kHz" if full else "no full band"


# ---------- references ----------

def read_references(val_ids, records, paths=None):
    """column -> recording_id -> prediction, for exactly the val ids; each file's truth must
    match the records."""
    paths = paths or {"v1": (V1_PREDS, "A_last"), "probe": (PROBE_PREDS, "H"),
                      "B1": (BASE_PREDS, "B1"), "B2": (V1_PREDS, "B2")}
    want, out = set(val_ids), {}
    for name, (path, col) in paths.items():
        rows = list(csv.DictReader(open(path)))
        got = {r["recording_id"] for r in rows}
        if got != want:
            raise SystemExit(f"{name} ({path}) covers {len(got)} recordings, {len(got & want)} of the "
                             f"{len(want)} val; the population must match")
        for r in rows:
            if abs(float(r["y"]) - records[r["recording_id"]]["y"]) > 1e-6:
                raise SystemExit(f"{name}: truth for {r['recording_id']} differs from the records")
        out[name] = {r["recording_id"]: float(r[col]) for r in rows}
    return out


# ---------- the cache and the network ----------

def _array(path, shape_tail, n):
    try:
        return np.load(path, mmap_mode="r")
    except ValueError:
        return np.memmap(path, dtype=np.float16, mode="r", shape=(n,) + shape_tail)


def read_cache(cache=CACHE):
    index = list(csv.DictReader(open(cache / "index.csv")))
    n = len(index)
    return index, _array(cache / "spec.npy", (2, 129, 430), n), _array(cache / "env.npy", (8, 10000), n)


def recording_groups(index, part="val"):
    """recording_id -> list of groups, each a list of cache rows: the recording's windows in
    position order, cut into consecutive groups of GROUP."""
    by = defaultdict(list)
    for r in index:
        if r["part"] == part:
            by[r["recording_id"]].append((int(r["pos"]), int(r["row"])))
    return {k: [[row for _, row in v[i:i + GROUP]] for i in range(0, len(v), GROUP)]
            for k, v in ((k, sorted(v)) for k, v in by.items())}


def predict(model, groups, spec, env, true_species=None, conditions=CONDITIONS, batch=8, device="cpu", fetch=None):
    """condition -> recording_id -> (temperature, logits), each the mean over the recording's groups.
    true_species: recording_id -> index into model.species (or None if the species is not there).
    fetch(rows) -> (spec, env, mask, cont) for one group, padded to GROUP (flagship.Cache.raw_group: it blanks
    bands the native rate cannot hold and marks windows whose audio follows on); default reads spec and env
    as stored, with cont all False."""
    import torch
    jobs = [(k, g) for k in sorted(groups) for g in groups[k]]
    out = {}
    for cname, kw in conditions.items():
        kw = dict(kw)
        feed = kw.pop("true_species", False)
        acc = defaultdict(list)
        for b in range(0, len(jobs), batch):
            chunk = jobs[b:b + batch]
            if feed and any(true_species.get(k) is None for k, _ in chunk):
                raise SystemExit("a val species is not among the model's species; true species cannot be fed")
            s = np.zeros((len(chunk), GROUP) + spec.shape[1:], np.float32)
            e = np.zeros((len(chunk), GROUP) + env.shape[1:], np.float32)
            m = np.zeros((len(chunk), GROUP), bool)
            c = np.zeros((len(chunk), GROUP), bool)
            for i, (_, g) in enumerate(chunk):
                if fetch is None:
                    s[i, :len(g)], e[i, :len(g)], m[i, :len(g)] = spec[g], env[g], True
                else:
                    s[i], e[i], m[i], c[i] = fetch(g)
            sp = torch.tensor([true_species[k] for k, _ in chunk]) if feed else None
            with torch.no_grad():
                t, logits, _ = model(torch.from_numpy(s).to(device), torch.from_numpy(e).to(device),
                                     torch.from_numpy(m).to(device), torch.from_numpy(c).to(device),
                                     species=None if sp is None else sp.to(device),
                                     **kw)
            for (k, _), tv, lv in zip(chunk, t.float().cpu().numpy(), logits.float().cpu().numpy()):
                acc[k].append((float(tv), lv))
        out[cname] = {k: (float(np.mean([t for t, _ in v])), np.mean([lv for _, lv in v], axis=0))
                      for k, v in acc.items()}
    return out


def true_rank(logits, j):
    """0 when the true species has the highest logit; species the model lacks rank last."""
    return int(np.sum(logits > logits[j])) if j is not None else len(logits)


# ---------- metrics ----------

def temperature_metrics(rows, m):
    a = metrics.across_outing(rows, m, "KNN")
    return {"pooled_mae": metrics.mae(rows, m), "species_mae": metrics.balanced_mae(rows, m, "species"),
            "recordist_mae": metrics.balanced_mae(rows, m, "person"),
            "within_species_slope": metrics.within_species_slope(rows, m),
            "across_corr": a["corr"], "across_partial_knn": a["partial"]}


def naming_metrics(rows, m):
    rank = np.array([r[f"rank_{m}"] for r in rows])
    by = defaultdict(list)
    for r in rows:
        by[r["species"]].append(r[f"rank_{m}"] == 0)
    conf = np.array([r[f"conf_{m}"] for r in rows])
    return {"top1": float(np.mean(rank == 0)), "species_top1": float(np.mean([np.mean(v) for v in by.values()])),
            "top5": float(np.mean(rank < 5)), "mean_confidence": float(np.mean(conf)),
            "ece": ece(conf, rank == 0)}


def ece(conf, correct, bins=ECE_BINS):
    """Expected calibration error: over equal-width confidence bins, the share of recordings in the
    bin times |accuracy - mean confidence| there."""
    b = np.minimum((np.asarray(conf) * bins).astype(int), bins - 1)
    correct = np.asarray(correct, dtype=float)
    return float(sum(np.mean(b == i) * abs(correct[b == i].mean() - conf[b == i].mean())
                     for i in range(bins) if np.any(b == i)))


def top_confidence(logits):
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(z - z.max())
    return float(e.max() / e.sum())


def boot_table(rows, models, fn, n=metrics.N_BOOT, seed=0, pairs=()):
    """{model: {metric: {value, ci}}, "delta": {"b - a": {metric: {value, ci}}}}: fn(rows, model) ->
    {metric: value}, ranges from n recordist draws shared by every model (deltas paired)."""
    rng = np.random.default_rng(seed)
    point = {m: fn(rows, m) for m in models}
    draws = {m: defaultdict(list) for m in models}
    for _ in range(n):
        s = metrics.resample(rows, "person", rng)
        for m in models:
            for k, v in fn(s, m).items():
                draws[m][k].append(v)
    ci = lambda v: [round(float(np.nanpercentile(v, c)), 3) for c in metrics.CI] if np.isfinite(v).any() else None  # noqa: E731
    rnd = lambda x: round(x, 3) + 0.0 if math.isfinite(x) else None  # noqa: E731
    out = {m: {k: {"value": rnd(point[m][k]), "ci": ci(np.array(draws[m][k]))} for k in point[m]} for m in models}
    if pairs:
        out["delta"] = {f"{b} - {a}": {k: {"value": rnd(point[b][k] - point[a][k]),
                                           "ci": ci(np.array(draws[b][k]) - np.array(draws[a][k]))}
                                       for k in point[a]} for a, b in pairs}
    return out


# ---------- the scorecard ----------

def scored_rows(val_ids, records, columns, knn):
    rows = []
    for k, c in zip(val_ids, knn):
        r = records[k]
        row = {f: r[f] for f in ("recording_id", "y", "species", "genus", "family", "person", "group", "date",
                                 "native_sr")}
        row["KNN"] = float(c)
        for name, pred in columns.items():
            row[name] = pred[k]
        rows.append(row)
    return rows


def scorecard(rows, temp_models, named=(), pairs=(), well=(), n=metrics.N_BOOT, seed=0):
    subsets = {"all": rows, "without Poveda": [r for r in rows if POVEDA not in r["person"]],
               "well_represented": [r for r in rows if r["species"] in set(well)]}
    for g in sorted({rate_group(r["native_sr"]) for r in rows}):
        subsets[f"native {g}"] = [r for r in rows if rate_group(r["native_sr"]) == g]
    out = {}
    for name, sub in subsets.items():
        if not sub:
            continue
        out[name] = {"n_recordings": len(sub), "n_species": len({r["species"] for r in sub}),
                     "n_recordists": len({r["person"] for r in sub}),
                     "temperature": boot_table(sub, temp_models, temperature_metrics, n, seed, pairs)}
        if named:
            out[name]["naming"] = boot_table(sub, list(named), naming_metrics, n, seed)
    return out


def flagship_loader():
    from model import flagship
    return flagship.load_for_scoring


def score(run=None, cache=CACHE, n=metrics.N_BOOT, device="cpu", ref_paths=None, clips=CLIPS, load=None):
    baselines.check_lock("val")
    records = baselines.load_rows()
    train_ids, val_ids = populations(records, clips)
    train = [records[k] for k in train_ids]
    if any(records[k]["y"] is None for k in train_ids + val_ids):
        raise SystemExit("a train or val temperature is hidden; the population touches locked test rows")
    well = well_represented(train)
    knn = metrics.fit_knn(train)([records[k] for k in val_ids])
    columns = read_references(val_ids, records, ref_paths)
    named, pairs, info = (), (), {}
    if run is not None:
        if load is None:
            load = flagship_loader()
        model = load(Path(run) / "last.pt", device)
        index, spec, env = read_cache(cache)
        groups = recording_groups(index)
        if sorted(groups) != val_ids:
            raise SystemExit(f"the cache holds {len(groups)} val recordings, the population {len(val_ids)}")
        sp_index = {s: i for i, s in enumerate(model.species)}
        true_sp = {k: sp_index.get(records[k]["species"]) for k in val_ids}
        fetch = None
        if load is flagship_loader():
            from model import flagship
            fetch = flagship.Cache(cache).raw_group
        preds = predict(model, groups, spec, env, true_sp, device=device, fetch=fetch)
        for c, p in preds.items():
            columns[c] = {k: t for k, (t, _) in p.items()}
        info = {"run": str(run), "checkpoint": "last.pt", "groups": sum(len(g) for g in groups.values()),
                "val_species_not_in_model": sorted({records[k]["species"] for k in val_ids if true_sp[k] is None})}
        named = NAMED
        pairs = [(ref, "F") for ref in REFERENCES] + [("F", "F_true_species"), ("F", "F_no_rhythm"),
                                                      ("F", "F_no_ultrasound")]
    rows = scored_rows(val_ids, records, columns, knn)
    if named:
        for r in rows:
            for c in named:
                r[f"rank_{c}"] = true_rank(preds[c][r["recording_id"]][1], true_sp[r["recording_id"]])
                r[f"conf_{c}"] = top_confidence(preds[c][r["recording_id"]][1])
    temp_models = [c for c in columns if c in REFERENCES] + [c for c in CONDITIONS if c in columns]
    return {"split": SPLIT, "part": "val", "n_val": len(val_ids), "n_train": len(train_ids), "boot": n,
            "well_represented_species": well, "knn": {"k": metrics.KNN_K, "w_km_days_hours": metrics.KNN_W},
            **info, "subsets": scorecard(rows, temp_models, named, pairs, well, n)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run folder holding last.pt")
    g.add_argument("--references", action="store_true", help="score the references only")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = score(a.run, Path(a.cache), a.boot, a.device)
    out = Path(a.out) if a.out else (Path(a.run) / "score_val.json" if a.run else CACHE / "references_val.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["subsets"]["all"], indent=1))
    print(f"written {out}")


if __name__ == "__main__":
    main()
