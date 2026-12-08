"""Split-network experiment: one paired read of fold-1 val for v3 and the split runs.

    uv run --offline python -m model.score_split v3=data/.cache/flagship/v3_s0 \
        naming=data/.cache/flagship/naming_s0 frozen=data/.cache/flagship/frozen_s0 \
        [--combo naming+temp=data/.cache/flagship/temp_s0] [--combo naming+v3] [--pair A,B] --device mps

Same population, references, metrics and recordist bootstrap as model.score_flagship (one set of draws for all
columns, so every difference is paired). Per run: the full network (NAME) and with the true species fed in
(NAME_true); naming for each run, with a recordist-balanced top-1 added. --combo X+Y=FOLDER: the species
probabilities of run X with the temperature readout of the run in FOLDER (T = p_X @ A_Y + ((p_X @ slope_Y) * r_Y)
per group, then the recording mean, as the scorer does); X+Y with Y a run name reuses that run. ECOSoundSet runs
load as model.score_eco does (load_run). Pairs: the first run against each other run (naming
and temperature), each run's true-species column against the first run's, and any --pair. Writes --out.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model import baselines, metrics
from model import score_flagship as sf


# record fields copied into every scored row (sf.scored_rows); a run label equal to one would overwrite it
ROW_FIELDS = {"recording_id", "y", "species", "genus", "family", "person", "group", "date", "native_sr", "KNN"}


def check_labels(labels):
    clash = set(labels) & ROW_FIELDS
    if clash:
        raise SystemExit(f"run labels {sorted(clash)} would overwrite a record field; pick other labels")


def naming_metrics(rows, m):
    out = sf.naming_metrics(rows, m)
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["person"]].append(r[f"rank_{m}"] == 0)
    out["recordist_top1"] = float(np.mean([np.mean(v) for v in by_p.values()]))
    return out


def load_run(path, device):
    """Run folder -> Scorer. An ECOSoundSet run (run.json names an eco_cache) is loaded as model.score_eco does:
    its own species prior, BatchNorm recomputed on its own train mix (fold-1 train + ECO-train; the control:
    fold-1 train only), v3's cache standardisation."""
    from model import flagship as fl
    info = json.loads((Path(path) / "run.json").read_text())
    if "eco_cache" not in info:
        return fl.load_for_scoring(Path(path) / "last.pt", device)
    from model.finetune_eco import Joint, load_v3
    joint = Joint(info["cache"], info["eco_cache"])
    net, ck = load_v3(Path(path) / "last.pt", dev=device)
    s = info["settings"]
    train = joint._a.recordings("train") if s.get("control") else joint.recordings("train")
    fl.recompute_bn(net, joint, fl.bn_groups(joint, train, s["bn_windows"], s["seed"]), device)
    return fl.Scorer(net, ck["species"]["species"], joint.spec_mean, joint.spec_std, joint.env_mean,
                     joint.env_std).to(device).eval()


def parse_combo(spec_):
    """'NAMER+READER' (both run names) or 'NAMER+READER=FOLDER' -> (label, namer, reader, folder or None)."""
    label, _, folder = spec_.partition("=")
    namer, reader = label.split("+", 1)
    return label, namer, reader, folder or None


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


def score(runs, combos=(), device="cpu", n=metrics.N_BOOT, cache=sf.CACHE, extra_pairs=()):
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
        scorer = load_run(path, device)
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
        label, namer, reader_name, folder = parse_combo(spec_)
        reader = load_run(folder, device) if folder else scorers[reader_name]
        columns[label] = combo(scorers[namer], reader, groups, fcache.raw_group, device)
        combo_names.append(label)
        print(label, "read", flush=True)
    names = [nm for nm, _ in runs]
    check_labels(names + combo_names)
    rows = sf.scored_rows(val_ids, records, columns, knn)
    for r in rows:
        for nm in names:
            r[f"rank_{nm}"], r[f"conf_{nm}"] = ranks[nm][r["recording_id"]]
    first = names[0]
    naming_pairs = [(first, nm) for nm in names[1:]]
    temp_models = list(sf.REFERENCES) + names + [f"{nm}_true" for nm in names] + combo_names
    temp_pairs = [(first, nm) for nm in names[1:] + combo_names] + \
        [(f"{first}_true", f"{nm}_true") for nm in names[1:]] + [tuple(p) for p in extra_pairs]
    return {"runs": dict(runs), "combos": list(combos), "n_val": len(val_ids), "boot": n,
            "n_recordists": len({r["person"] for r in rows}), "n_species": len({r["species"] for r in rows}),
            "naming": sf.boot_table(rows, names, naming_metrics, n, 0, naming_pairs),
            "temperature": sf.boot_table(rows, temp_models, sf.temperature_metrics, n, 0, temp_pairs)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=run_folder; the first is the reference (v3)")
    ap.add_argument("--combo", action="append", default=[],
                    help="NAMER+READER (both run names) or NAMER+READER=reader_run_folder")
    ap.add_argument("--pair", action="append", default=[], help="A,B: an extra paired temperature comparison")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--out", default="experiments/split_networks/scores.json")
    a = ap.parse_args(argv)
    res = score([tuple(x.split("=", 1)) for x in a.runs], a.combo, a.device, a.boot,
                extra_pairs=[p.split(",", 1) for p in a.pair])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
