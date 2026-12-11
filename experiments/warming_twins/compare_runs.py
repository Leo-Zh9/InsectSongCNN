"""Paired comparison of flagship runs on fold-1 val, each run read once from last.pt.

    uv run --offline python -m experiments.warming_twins.compare_runs v3=data/.cache/flagship/v3_s0 \
        ctrl=data/.cache/flagship/ctrl_s0 warm=data/.cache/flagship/warm_s0 --device mps

Written for the thermal experiment: v3, its matched control, warming twins. Same population, references, metrics
and recordist bootstrap as model.score_flagship (one set of draws for all columns, so deltas are paired). Per run:
the full network (column NAME) and with the true species fed in (NAME_true); naming for each run. Pairs: each run
against the next one given, the first against the last, and B2 against each run. Extra views:
- per family (families with at least 30 val recordings): temperature metrics per run;
- twin transfer: for every val recording's first group, a warm and a cool twin 3 °C apart (family coefficient
  from model.thermal, capped as in training) scored with the true species; the mean of
  (warm - cool) / (dt_w - dt_c). A run whose twin gap is near 1 while its val slope stays flat learned a
  response that only switches on for processed twins.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import baselines, metrics
from model import score_flagship as sf

FAMILY_MIN = 30
TWIN_DT = 3.0


def twin_transfer(scorer, cache, val_ids, records, warm_b, carrier, device, seed=0):
    from model import flagship as fl
    net = scorer.net
    sp_i = {s: i for i, s in enumerate(scorer.species)}
    ds = fl.Groups(cache)
    rng = np.random.default_rng(seed)
    items, keys = [], []
    for k in val_ids:
        if records[k]["species"] not in sp_i:
            continue
        rows = cache.rec_rows[k][:fl.W]
        (wf, dtw), (cf, dtc) = fl.warm_factors(warm_b[k], dt_range=(TWIN_DT, TWIN_DT), carrier=carrier, rng=rng)
        s = int(rng.integers(0, 2 ** 62))
        items += [(rows, s, True, wf), (rows, s, True, cf)]
        keys.append((k, dtw - dtc))
    gaps = []
    with torch.no_grad():
        for b in range(0, len(items), 8):
            batch = [ds[it] for it in items[b:b + 8]]
            spec, env, mask, cont, eo, off = (torch.stack(x).to(device) for x in zip(*batch))
            out = net(spec, env, mask, cont, eo)
            ks = keys[b // 2:b // 2 + len(batch) // 2]
            sp = torch.tensor([sp_i[records[k]["species"]] for k, _ in ks for _ in (0, 1)], device=device)
            t = net.temperature(F.one_hot(sp, len(scorer.species)).float(), out["r"]).cpu().numpy()
            gaps += [(k, (t[2 * j] - t[2 * j + 1]) / want) for j, (k, want) in enumerate(ks)]
    fam = defaultdict(list)
    for k, g in gaps:
        fam[records[k]["family"]].append(g)
    return {"all": round(float(np.mean([g for _, g in gaps])), 3), "n": len(gaps),
            "family": {f: round(float(np.mean(v)), 3) for f, v in sorted(fam.items()) if len(v) >= FAMILY_MIN}}


def compare(runs, device="cpu", n=metrics.N_BOOT, cache=sf.CACHE):
    from model import flagship as fl
    from model import thermal
    baselines.check_lock("val")
    records = baselines.load_rows()
    train_ids, val_ids = sf.populations(records)
    if any(records[k]["y"] is None for k in train_ids + val_ids):
        raise SystemExit("a train or val temperature is hidden; the population touches locked test rows")
    train = [records[k] for k in train_ids]
    well = sf.well_represented(train)
    knn = metrics.fit_knn(train)([records[k] for k in val_ids])
    columns = sf.read_references(val_ids, records)
    index, spec, env = sf.read_cache(cache)
    groups = sf.recording_groups(index)
    fcache = fl.Cache(cache)
    th = json.loads((Path(cache) / "thermal.json").read_text())
    warm_b, carrier, _ = thermal.warm_coefficients(th, records, val_ids)
    conds = {"F": {}, "F_true_species": {"true_species": True}}
    ranks, twins = {}, {}
    for name, path in runs:
        scorer = fl.load_for_scoring(Path(path) / "last.pt", device)
        sp_i = {s: i for i, s in enumerate(scorer.species)}
        true_sp = {k: sp_i.get(records[k]["species"]) for k in val_ids}
        p = sf.predict(scorer, groups, spec, env, true_sp, conditions=conds, device=device, fetch=fcache.raw_group)
        columns[name] = {k: t for k, (t, _) in p["F"].items()}
        columns[f"{name}_true"] = {k: t for k, (t, _) in p["F_true_species"].items()}
        ranks[name] = {k: (sf.true_rank(lg, true_sp[k]), sf.top_confidence(lg)) for k, (_, lg) in p["F"].items()}
        twins[name] = twin_transfer(scorer, fcache, val_ids, records, warm_b, carrier, device)
        print(name, "twin transfer", twins[name], flush=True)
    rows = sf.scored_rows(val_ids, records, columns, knn)
    names = [nm for nm, _ in runs]
    for r in rows:
        for nm in names:
            r[f"rank_{nm}"], r[f"conf_{nm}"] = ranks[nm][r["recording_id"]]
    pairs = [(a, b) for a, b in zip(names, names[1:])] + ([(names[0], names[-1])] if len(names) > 2 else []) + \
        [("B2", nm) for nm in names]
    temp_models = list(sf.REFERENCES) + names + [f"{nm}_true" for nm in names]
    card = sf.scorecard(rows, temp_models, names, pairs, well, n)
    fam = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
    by_family = {f: {"n_recordings": len(v),
                     "temperature": sf.boot_table(v, names + ["B2"], sf.temperature_metrics, n, 0, pairs[:-len(names)])}
                 for f, v in sorted(fam.items()) if len(v) >= FAMILY_MIN}
    return {"runs": dict(runs), "n_val": len(val_ids), "boot": n, "twin_transfer": twins, "subsets": card,
            "by_family": by_family}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=run_folder, in comparison order")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--out", default="data/.cache/flagship/compare_val.json")
    a = ap.parse_args(argv)
    runs = [tuple(x.split("=", 1)) for x in a.runs]
    res = compare(runs, a.device, a.boot)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
