"""Split-network experiment: one paired read of fold-1 val for v3 and the split runs.

    uv run --offline python -m model.score_split v3=data/.cache/flagship/v3_s0 \
        naming=data/.cache/flagship/naming_s0 frozen=data/.cache/flagship/frozen_s0 \
        [--combo naming+temp=data/.cache/flagship/temp_s0] --device mps

Same population, references, metrics and recordist bootstrap as model.score_flagship (one set of draws for all
columns, so every difference is paired). Per run: the full network (NAME) and with the true species fed in
(NAME_true); naming for each run, with a recordist-balanced top-1 added. --combo X+Y=FOLDER: the species
probabilities of run X with the temperature readout of the run in FOLDER (T = p_X @ A_Y + ((p_X @ slope_Y) * r_Y)
per group, then the recording mean, as the scorer does). Pairs: the first run against each other run (naming
and temperature), and each run's true-species column against the first run's. Writes --out.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model import baselines, metrics
from model import score_flagship as sf


def naming_metrics(rows, m):
    out = sf.naming_metrics(rows, m)
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["person"]].append(r[f"rank_{m}"] == 0)
    out["recordist_top1"] = float(np.mean([np.mean(v) for v in by_p.values()]))
    return out


@torch.no_grad()
def combo(namer, reader, groups, fetch, device, batch=8):
    """recording_id -> mean over its groups of reader's temperature with namer's species probabilities."""
    if namer.species != reader.species:
        raise SystemExit("the two runs name different species lists")
    jobs = [(k, g) for k in sorted(groups) for g in groups[k]]
    acc = defaultdict(list)
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        s, e, m, c = (torch.from_numpy(np.stack(x)).to(device) for x in zip(*[fetch(g) for _, g in chunk]))
        _, logits, _ = namer(s, e, m, c)
        _, _, r = reader(s, e, m, c)
        t = reader.net.temperature(logits.softmax(1), r).float().cpu().numpy()
        for (k, _), tv in zip(chunk, t):
            acc[k].append(float(tv))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def score(runs, combos=(), device="cpu", n=metrics.N_BOOT, cache=sf.CACHE):
    from model import flagship as fl
    baselines.check_lock("val")
    records = baselines.load_rows()
    train_ids, val_ids = sf.populations(records)
    if any(records[k]["y"] is None for k in train_ids + val_ids):
        raise SystemExit("a train or val temperature is hidden; the population touches locked test rows")
    knn = metrics.fit_knn([records[k] for k in train_ids])([records[k] for k in val_ids])
    columns = sf.read_references(val_ids, records)
    index, spec, env = sf.read_cache(cache)
    groups = sf.recording_groups(index)
    fcache = fl.Cache(cache)
    conds = {"F": {}, "F_true_species": {"true_species": True}}
    ranks, scorers = {}, {}
    for name, path in runs:
        scorer = fl.load_for_scoring(Path(path) / "last.pt", device)
        scorers[name] = scorer
        sp_i = {s: i for i, s in enumerate(scorer.species)}
        true_sp = {k: sp_i.get(records[k]["species"]) for k in val_ids}
        p = sf.predict(scorer, groups, spec, env, true_sp, conditions=conds, device=device, fetch=fcache.raw_group)
        columns[name] = {k: t for k, (t, _) in p["F"].items()}
        columns[f"{name}_true"] = {k: t for k, (t, _) in p["F_true_species"].items()}
        ranks[name] = {k: (sf.true_rank(lg, true_sp[k]), sf.top_confidence(lg)) for k, (_, lg) in p["F"].items()}
        print(name, "read", flush=True)
    combo_names = []
    for spec_ in combos:
        label, folder = spec_.split("=", 1)
        namer = label.split("+", 1)[0]
        reader = fl.load_for_scoring(Path(folder) / "last.pt", device)
        columns[label] = combo(scorers[namer], reader, groups, fcache.raw_group, device)
        combo_names.append(label)
        print(label, "read", flush=True)
    rows = sf.scored_rows(val_ids, records, columns, knn)
    names = [nm for nm, _ in runs]
    for r in rows:
        for nm in names:
            r[f"rank_{nm}"], r[f"conf_{nm}"] = ranks[nm][r["recording_id"]]
    first = names[0]
    naming_pairs = [(first, nm) for nm in names[1:]]
    temp_models = list(sf.REFERENCES) + names + [f"{nm}_true" for nm in names] + combo_names
    temp_pairs = [(first, nm) for nm in names[1:] + combo_names] + \
        [(f"{first}_true", f"{nm}_true") for nm in names[1:]]
    return {"runs": dict(runs), "combos": list(combos), "n_val": len(val_ids), "boot": n,
            "n_recordists": len({r["person"] for r in rows}), "n_species": len({r["species"] for r in rows}),
            "naming": sf.boot_table(rows, names, naming_metrics, n, 0, naming_pairs),
            "temperature": sf.boot_table(rows, temp_models, sf.temperature_metrics, n, 0, temp_pairs)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=run_folder; the first is the reference (v3)")
    ap.add_argument("--combo", action="append", default=[], help="NAMER+READER=reader_run_folder")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--out", default="experiments/split_networks/scores.json")
    a = ap.parse_args(argv)
    res = score([tuple(x.split("=", 1)) for x in a.runs], a.combo, a.device, a.boot)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
