"""R23's clauses read on the out-of-fold predictions; no network is loaded.

    uv run --offline python -m experiments.out_of_fold.clauses

Reads the three folds' predictions as experiments.out_of_fold.report does (recordings whose network heard their unit
and species through a pin stay out). Writes clauses.json beside this file, counts and shares only:
- floor: species-balanced top-1 over the floor species, its range under 2,000 unit draws (seed 0), and per fold;
- one_unit: species with half or more of their scored recordings in one unit against the others, mean species
  top-1 within each bin of training recordings (species with 5 or more scored recordings) and over the floor species;
  matched: the one-unit term of a least-squares fit of species top-1 on log2 training recordings and the one-unit
  flag over those species, with its range under 2,000 species draws;
- congener: the share of errors that name another species of the true genus, over all errors and over the floor
  species under the target split by training recordings;
- pinned_units: recordings of the units a network heard through pins against the others, top-1 per bin, the mean
  within-species difference (species with 5 or more of each), and the share of their errors that name a species
  pinned from their own unit beside the share of other units' errors that name those species.
"""
import collections
import json
from pathlib import Path

import numpy as np

from experiments.out_of_fold import folds, report

HERE = Path(__file__).resolve().parent
N_BOOT, SEED, MIN_EACH, SHARE = 2000, 0, 5, 0.5


def r3(x):
    return round(float(x), 3)


def main():
    parts = [dict(np.load(p, allow_pickle=False)) for p in report.PREDS]
    d = report.load(parts)
    names = np.array(parts[0]["species_list"].tolist())
    pred = np.concatenate([names[(z["logits"].astype(np.float64) + z["log_prior"]).argmax(1)] for z in parts])
    keep = d["pair_heard"] == 0
    sp, un, fo, tn, ids = (d[k][keep] for k in ("species", "unit", "fold", "train_n", "ids"))
    heard, ok, pred = d["unit_heard"][keep] > 0, d["ok"][keep].astype(float), pred[keep]
    assert np.array_equal(ok, (pred == sp).astype(float))
    err = ok == 0
    rows = {r["species"]: r for r in report.species_rows(ok, sp, un, tn)}
    fl = [s for s, r in rows.items() if r["floor"]]

    units = sorted(set(un.tolist()))
    ui, m = np.array([units.index(u) for u in un]), np.isin(sp, fl)
    si = np.array([fl.index(s) for s in sp[m]])
    hit, cnt = np.zeros((len(units), len(fl))), np.zeros((len(units), len(fl)))
    np.add.at(hit, (ui[m], si), ok[m])
    np.add.at(cnt, (ui[m], si), 1)
    rng, draws = np.random.default_rng(SEED), []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)).astype(float)
        n = w @ cnt
        draws.append(np.nanmean(np.where(n > 0, (w @ hit) / np.where(n > 0, n, 1), np.nan)))
    floor = {"species": len(fl), "species_top1": r3(np.mean([rows[s]["top1"] for s in fl])),
             "range": [r3(np.percentile(draws, c)) for c in (2.5, 97.5)],
             "by_fold": [r3(np.mean([ok[m & (fo == f) & (sp == s)].mean() for s in fl
                                     if (m & (fo == f) & (sp == s)).any()])) for f in range(folds.K)]}

    share = {s: max(collections.Counter(un[sp == s].tolist()).values()) / (sp == s).sum() for s in rows}

    def split(group):
        one = [rows[s]["top1"] for s in group if share[s] >= SHARE]
        rest = [rows[s]["top1"] for s in group if share[s] < SHARE]
        return {"one_unit": {"species": len(one), "species_top1": r3(np.mean(one)) if one else None},
                "others": {"species": len(rest), "species_top1": r3(np.mean(rest)) if rest else None}}

    one_unit = {"floor_species": split(fl), "by_train_recordings": [
        {"train_recordings": label, **split([s for s, r in rows.items() if lo <= r["train_recordings"] < hi
                                              and r["recordings"] >= MIN_EACH])} for label, lo, hi in report.BINS]}

    fit = [s for s, r in rows.items() if r["recordings"] >= MIN_EACH]
    X = np.array([[1.0, np.log2(max(rows[s]["train_recordings"], 1.0)), float(share[s] >= SHARE)] for s in fit])
    y = np.array([rows[s]["top1"] for s in fit])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    boot = [np.linalg.lstsq(X[i], y[i], rcond=None)[0][2]
            for i in (rng.integers(0, len(fit), len(fit)) for _ in range(N_BOOT))]
    med = lambda g: float(np.median([rows[s]["train_recordings"] for s in g]))
    one_unit["matched"] = {"species": len(fit), "one_unit_term": r3(coef[2]),
                           "range": [r3(np.percentile(boot, c)) for c in (2.5, 97.5)],
                           "per_doubling_of_training_recordings": r3(coef[1]),
                           "floor_median_training_recordings": [med([s for s in fl if share[s] >= SHARE]),
                                                                med([s for s in fl if share[s] < SHARE])]}

    genus = lambda s: s.split()[0]
    cong = np.array([genus(a) == genus(b) for a, b in zip(sp, pred)])
    low = [s for s in fl if rows[s]["top1"] < report.TARGET]
    congener = {"errors": int(err.sum()), "to_congener": r3(cong[err].mean()), "floor_species_under_target": [
        {"train_recordings": label, "species": len(g), "species_top1": r3(np.mean([rows[s]["top1"] for s in g])),
         "errors": int((np.isin(sp, g) & err).sum()), "to_congener": r3(cong[np.isin(sp, g) & err].mean())}
        for label, g in ((label, [s for s in low if lo <= rows[s]["train_recordings"] < hi])
                         for label, lo, hi in (("under 50", 0, 50), ("50 to 99", 50, 100), ("100 or more", 100, 1e9)))]}

    table = folds.read_table()
    pin_ids = set(parts[0]["pinned"].tolist())
    pins = collections.defaultdict(set)
    for r in table:
        if r["recording_id"] in pin_ids:
            pins[r["unit"]].add(r["species"])
    own = np.array([p in pins.get(u, ()) for p, u in zip(pred, un)])
    within = [ok[(sp == s) & heard].mean() - ok[(sp == s) & ~heard].mean() for s in rows
              if ((sp == s) & heard).sum() >= MIN_EACH and ((sp == s) & ~heard).sum() >= MIN_EACH]
    pinned_units = {"units": len(set(un[heard].tolist())), "recordings": int(heard.sum()),
                    "sizes": sorted((int((un == u).sum()) for u in set(un[heard].tolist())), reverse=True),
                    "top1": r3(ok[heard].mean()), "others_top1": r3(ok[~heard].mean()),
                    "by_train_recordings": [
                        {"train_recordings": label, "recordings": int((b & heard).sum()),
                         "top1": r3(ok[b & heard].mean()), "others_recordings": int((b & ~heard).sum()),
                         "others_top1": r3(ok[b & ~heard].mean())}
                        for label, b in ((label, (tn >= lo) & (tn < hi)) for label, lo, hi in report.BINS)],
                    "within_species": {"species": len(within), "mean_difference": r3(np.mean(within))},
                    "errors_naming_own_pinned_species": r3(own[heard & err].mean()),
                    "other_units_errors_naming_those_species": r3(
                        sum(np.isin(pred[err & ~heard], list(pins[u])).mean() * (err & (un == u)).sum()
                            for u in pins) / (err & heard).sum())}

    cache = {r["recording_id"]: r["cache"] for r in table}
    src = np.array([cache[i] for i in ids.tolist()])
    by_cache = {c: {"recordings": int((src == c).sum()), "top1": r3(ok[src == c].mean())} for c in sorted(set(src))}

    out = {"decision": "R23", "boot": N_BOOT, "seed": SEED, "floor": floor, "one_unit": one_unit,
           "congener": congener, "pinned_units": pinned_units, "by_cache": by_cache}
    (HERE / "clauses.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
