"""The out-of-fold read (notes/DECISIONS.md R21) from the three folds' predictions; no network is loaded.

    uv run --offline python -m experiments.out_of_fold.report

Reads data/.cache/out_of_fold/preds_of0.npz to preds_of2.npz (experiments.out_of_fold.score). Stops unless the files
are folds 0, 1 and 2 with one species list, recipe and pinned set, and their recordings plus the pinned ones are
the recipe's training recordings, each once.

Correct: the true species is the argmax of logits + the scoring run's own log prior (score_dev.correct). A recording
whose network trained on a pinned recording of its unit and species (pair_heard) is left out of every measure.
The headline: pooled top-1, unit-balanced top-1 (the mean over units) and the floor over species with
MIN_RECORDINGS or more recordings from MIN_UNITS or more units (worst, 10th percentile, median, count and share at
TARGET or above), on three sets: every recording read; without those holding a chance fingerprint hit in another
fold (chance_hit); without those of a unit whose network heard it through a pinned recording (unit_heard).
On every recording read: both top-1s per fold; per species both, with its recordings, units and the scoring
networks' training recordings of it (the mean over its recordings); top-1 by the scoring network's training
recordings of the true species.
Writes report.json beside this file: species names and counts, no unit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.out_of_fold import folds
from experiments.out_of_fold.folds import MIN_RECORDINGS, MIN_UNITS
from model import finetune_eco as fe
from model import score_dev as sd

HERE = Path(__file__).resolve().parent
PREDS = [folds.OUT / f"preds_of{k}.npz" for k in range(folds.K)]
TARGET = 0.85
BINS = (("under 20", 0, 20), ("20 to 49", 20, 50), ("50 to 99", 50, 100), ("100 to 199", 100, 200),
        ("200 or more", 200, 10 ** 9))
SHARED = ("species_list", "pinned", "recipe_sha")
FLAGS = ("unit_heard", "pair_heard", "chance_hit")


def r3(x):
    return round(float(x), 3)


def load(parts):
    """The folds' arrays (experiments.out_of_fold.score) as one set per recording: ids, species, unit, fold, ok,
    train_n and FLAGS; and pinned (a count) and recipe_sha."""
    first = parts[0]
    if sorted(int(z["fold"]) for z in parts) != list(range(folds.K)):
        raise SystemExit(f"refused: the files are not folds 0 to {folds.K - 1}, each once")
    if any(not np.array_equal(z[k], first[k]) for z in parts for k in SHARED):
        raise SystemExit("refused: the folds differ in species list, pinned recordings or recipe")
    every = [x for z in parts for x in z["ids"].tolist()] + first["pinned"].tolist()
    if len(set(every)) != len(every) or fe.ids_sha(sorted(every)) != str(first["recipe_sha"]):
        raise SystemExit("refused: the folds and the pinned recordings do not hold each training recording once")
    sp_i = {s: i for i, s in enumerate(first["species_list"].tolist())}
    true = [np.array([sp_i[s] for s in z["species"].tolist()]) for z in parts]
    out = {k: np.concatenate([z[k] for z in parts]) for k in ("ids", "species", "unit", *FLAGS)}
    out["fold"] = np.concatenate([np.full(len(z["ids"]), int(z["fold"])) for z in parts])
    out["ok"] = np.concatenate([sd.correct(z["logits"], z["log_prior"], t) for z, t in zip(parts, true)])
    out["train_n"] = np.concatenate([z["train_count"][t] for z, t in zip(parts, true)])
    return {**out, "pinned": len(first["pinned"]), "recipe_sha": str(first["recipe_sha"])}


def balanced(ok, keys):
    """The mean over keys of each key's mean."""
    _, inv = np.unique(keys, return_inverse=True)
    return float((np.bincount(inv, weights=ok) / np.bincount(inv)).mean())


def floor(values):
    a = np.asarray(values, float)
    at = a >= TARGET - 1e-9
    return {"worst": r3(a.min()), "p10": r3(np.percentile(a, 10)), "median": r3(np.median(a)),
            "at_target": int(at.sum()), "share_at_target": r3(at.mean())}


def species_rows(ok, species, unit, train_n):
    rows = []
    for s in sorted(set(species.tolist())):
        m = species == s
        rows.append({"species": s, "recordings": int(m.sum()), "units": len(set(unit[m].tolist())),
                     "top1": float(ok[m].mean()), "unit_top1": balanced(ok[m], unit[m]),
                     "train_recordings": round(float(train_n[m].mean()), 1)})
    for r in rows:
        r["floor"] = r["recordings"] >= MIN_RECORDINGS and r["units"] >= MIN_UNITS
    return rows


def headline(ok, species, unit, train_n):
    low = [r for r in species_rows(ok, species, unit, train_n) if r["floor"]]
    return {"recordings": len(ok), "units": len(set(unit.tolist())), "species": len(set(species.tolist())),
            "top1": r3(ok.mean()), "unit_top1": r3(balanced(ok, unit)),
            "floor": {"species": len(low),
                      **({k: floor([r[k] for r in low]) for k in ("top1", "unit_top1")} if low else {})}}


def read(d):
    keep = d["pair_heard"] == 0
    species, unit, fold, train_n, heard, chance = (d[k][keep] for k in ("species", "unit", "fold", "train_n",
                                                                         "unit_heard", "chance_hit"))
    ok = d["ok"][keep].astype(float)
    sets = {"all": np.ones(len(ok), bool), "without_chance_hits": chance == 0, "without_pinned_units": heard == 0}
    bins = []
    for label, lo, hi in BINS:
        m = (train_n >= lo) & (train_n < hi)
        if m.any():
            bins.append({"train_recordings": label, "species": len(set(species[m].tolist())),
                         "recordings": int(m.sum()), "top1": r3(ok[m].mean()),
                         "species_top1": r3(balanced(ok[m], species[m]))})
    return {"recipe_sha": d["recipe_sha"], "target": TARGET, "min_recordings": MIN_RECORDINGS,
            "min_units": MIN_UNITS,
            "recordings": {"read": int(keep.sum()), "pinned": d["pinned"],
                           "left_out_unit_and_species_heard": int((~keep).sum()),
                           "chance_hit": int((chance > 0).sum()), "of_pinned_units": int((heard > 0).sum())},
            "headline": {name: headline(ok[m], species[m], unit[m], train_n[m]) for name, m in sets.items()},
            "folds": [{"fold": int(f), "recordings": int((fold == f).sum()),
                       "units": len(set(unit[fold == f].tolist())), "top1": r3(ok[fold == f].mean()),
                       "unit_top1": r3(balanced(ok[fold == f], unit[fold == f]))} for f in np.unique(fold)],
            "by_train_recordings": bins,
            "per_species": sorted(({**r, "top1": r3(r["top1"]), "unit_top1": r3(r["unit_top1"])}
                                   for r in species_rows(ok, species, unit, train_n)),
                                  key=lambda r: (r["top1"], r["species"]))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs=folds.K, default=[str(p) for p in PREDS])
    ap.add_argument("--out", default=str(HERE / "report.json"))
    a = ap.parse_args(argv)
    res = read(load([dict(np.load(p, allow_pickle=False)) for p in a.preds]))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_species"}, indent=1))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
