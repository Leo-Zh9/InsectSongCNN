"""The fixed place-and-season prior (prior.py) on the out-of-fold predictions (notes/DECISIONS.md N6, R21).

    uv run --offline python -m experiments.geo_prior.out_of_fold

Each fold's prior comes from the recordings its network trained on, the pinned ones included; a recording's place and
date come from its cache's metadata. Recordings whose network heard their unit and species through a pin stay out, as
in experiments.out_of_fold.report. d is species-balanced top-1 over the floor species, with the prior minus without,
under 2,000 paired unit draws (seed 0). Writes out_of_fold.json: counts and shares only. CPU, no network loaded.
"""
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.geo_prior import prior as gp
from experiments.out_of_fold import folds, report
from model import baselines
from model import finetune_eco as fe
from model import paths

HERE = Path(__file__).resolve().parent
N_BOOT, SEED, FAR_KM = 2000, 0, 500


def metadata(rows):
    """recording id -> (lat, lon, date), each from the cache that holds the recording."""
    with contextlib.redirect_stdout(io.StringIO()):
        records = baselines.load_rows()
    meta = {}
    with open(fe.ECO_RECORDS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["recording_id"]] = (r.get("lat"), r.get("lon"), r.get("date"))
    for name in ("inat", "xc", "bioacoustica"):
        with open(paths.CACHE / "expand" / name / "v3" / "meta_rows.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta[r["recording_id"]] = (r["lat"], r["lon"], r["date"])
    return {r["recording_id"]: tuple(records[r["recording_id"]][k] for k in ("lat", "lon", "date"))
            if r["cache"] == "v3" else meta[r["recording_id"]] for r in rows}


def r3(x):
    return round(float(x), 3)


def r4(x):
    return round(float(x), 4)


def main():
    rows = folds.read_table()
    place = metadata(rows)
    variant = gp.VARIANTS[gp.FIXED]
    sp, un, fo, plain, prior, near, pair = [], [], [], [], [], [], []
    for k, path in enumerate(report.PREDS):
        z = np.load(path, allow_pickle=False)
        names = z["species_list"].tolist()
        P = gp.Prior([(r["species"], *place[r["recording_id"]]) for r in rows if int(r["fold"]) != k], names)
        feats = P.features([place[i] for i in z["ids"].tolist()])
        p = gp.softmax(z["logits"].astype(np.float64) + z["log_prior"].astype(np.float64))
        t = np.array([names.index(s) for s in z["species"].tolist()])
        plain += (p.argmax(1) == t).tolist()
        prior += (P.apply(p, feats, variant).argmax(1) == t).tolist()
        near += feats[0][np.arange(len(t)), t].tolist()
        sp += z["species"].tolist()
        un += z["unit"].tolist()
        fo += [k] * len(t)
        pair += z["pair_heard"].tolist()
    keep = np.array(pair) == 0
    sp, un, fo, near = (np.array(x)[keep] for x in (sp, un, fo, near))
    plain, prior = (np.array(x, float)[keep] for x in (plain, prior))
    floor = [r["species"] for r in report.species_rows(plain, sp, un, np.zeros(len(sp))) if r["floor"]]
    m = np.isin(sp, floor)

    S, si = np.unique(sp[m], return_inverse=True)
    U, ui = np.unique(un[m], return_inverse=True)
    n, d, base = (np.zeros((len(S), len(U))) for _ in range(3))
    np.add.at(n, (si, ui), 1.0)
    np.add.at(d, (si, ui), (prior - plain)[m])
    np.add.at(base, (si, ui), plain[m])

    def gain(w):
        den = n @ w
        return float(((d @ w)[den > 0] / den[den > 0]).mean())

    rng = np.random.default_rng(SEED)
    draws = [gain(w) for w in rng.multinomial(len(U), np.full(len(U), 1 / len(U)), size=N_BOOT).astype(float)]
    before, after = base.sum(1) / n.sum(1), (base + d).sum(1) / n.sum(1)

    def pair_of(mask):
        return {"recordings": int(mask.sum()), "top1": r3(plain[mask].mean()), "with_prior": r3(prior[mask].mean())}

    out = {"decision": "N6", "variant": gp.FIXED, "boot": N_BOOT, "seed": SEED,
           "pooled": pair_of(np.ones(len(sp), bool)),
           "floor": {"species": len(floor), "species_top1": r3(before.mean()), "with_prior": r3(after.mean()),
                     "d": r4(gain(np.ones(len(U)))), "range": [r4(np.percentile(draws, c)) for c in (2.5, 97.5)],
                     "d_by_fold": [r4(report.balanced(prior[m & (fo == f)], sp[m & (fo == f)])
                                      - report.balanced(plain[m & (fo == f)], sp[m & (fo == f)]))
                                   for f in range(folds.K)],
                     "at_target": [int((before >= report.TARGET).sum()), int((after >= report.TARGET).sum())],
                     "up_5_points": int((after - before >= 0.05).sum()),
                     "down_5_points": int((before - after >= 0.05).sum())},
           "true_species_within_500_km": pair_of(near <= FAR_KM),
           "true_species_not_within_500_km": pair_of(near > FAR_KM),
           "no_coordinates": pair_of(np.isnan(near))}
    (HERE / "out_of_fold.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
