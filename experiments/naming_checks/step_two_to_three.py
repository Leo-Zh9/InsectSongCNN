"""R13's measurement: the step from two members to three in one condition.

The three-seed average minus the mean of the three two-seed averages, in species-balanced top-1 on fold-1 val
(saved final-pass predictions, each member under its own prior) and in unit-balanced top-1 on the iNaturalist dev
set (score_dev's predictions, under the prior named by --dev-prior, less the excluded ids). Averages are plain means
of the members' probability vectors, as experiments/ensembles does. Prints the count of further seeds R13's rule
gives. Reads val and dev rows only.

    uv run --offline python -I experiments/naming_checks/step_two_to_three.py --runs xd_N1,xd_N1b,xd_N1c \
        --dev-names n1,n1b,n1c --dev-preds experiments/expand_data/dev_scores3.npz --dev-prior species_s0 \
        --dev-exclude-ids experiments/expand_data/dev_exclude_ids.txt --out experiments/naming_checks/step_expanded.json
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model import baselines  # noqa: E402
from model import score_dev as sd  # noqa: E402

RUNS = ROOT / "data/.cache/flagship"
VAL_STEP, DEV_STEP = 0.5, 0.25  # R13: at or above both, three seeds; positive on both, one; otherwise none


def softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def correct(p, y):
    """1 where no class has a strictly higher probability than the true one."""
    return ((p > p[np.arange(len(y)), y][:, None]).sum(1) == 0).astype(float)


def balanced(c, keys, idx=None):
    d = defaultdict(list)
    for i in (range(len(c)) if idx is None else idx):
        d[keys[i]].append(c[i])
    return 100 * float(np.mean([np.mean(v) for v in d.values()]))


def recordist_draws(persons, n, seed):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for i, p in enumerate(persons):
        by[p].append(i)
    names = sorted(by)
    return [np.concatenate([by[names[j]] for j in rng.integers(0, len(names), len(names))]) for _ in range(n)]


def val_members(runs, final_pass):
    baselines.check_lock("val")
    ref, out = None, {}
    for r in runs:
        facts = json.loads((RUNS / r / "run.json").read_text()) if (RUNS / r / "run.json").is_file() else {}
        z = np.load(RUNS / r / "passes" / f"p{final_pass:02d}_val.npz", allow_pickle=True)
        if ref is None:
            ref = {k: z[k] for k in ("ids", "species", "person", "species_list")}
            order = np.arange(len(ref["ids"]))
        else:
            pos = {k: i for i, k in enumerate(z["ids"].tolist())}
            order = np.array([pos[k] for k in ref["ids"].tolist()])
            assert (z["species"][order] == ref["species"]).all() and (z["species_list"] == ref["species_list"]).all()
        logits = z["logits"][order].astype(np.float64)
        assert np.isfinite(logits).all(), r
        out[r] = {"p": softmax(logits + z["log_prior"]), "seed": facts.get("settings", {}).get("seed"), "log_prior": np.asarray(z["log_prior"], np.float64)}
    sl = ref["species_list"].tolist()
    return out, np.array([sl.index(s) for s in ref["species"].tolist()]), ref


def step(score, names):
    """(three-member score, mean of the two-member scores, mean of the single scores); score maps a tuple of
    member names to a number or an array over draws."""
    three = score(tuple(names))
    two = np.mean([score(s) for s in itertools.combinations(names, 2)], axis=0)
    one = np.mean([score((n,)) for n in names], axis=0)
    return three, two, one


def cell(v):
    v = np.asarray(v, float)
    return {"value": float(v[0]), "lo": float(np.percentile(v[1:], 2.5)), "hi": float(np.percentile(v[1:], 97.5))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dev-names", required=True)
    ap.add_argument("--dev-preds", required=True)
    ap.add_argument("--dev-prior", required=True)
    ap.add_argument("--dev-exclude-ids")
    ap.add_argument("--final-pass", type=int, default=17)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    runs, dev_names = a.runs.split(","), a.dev_names.split(",")
    assert len(runs) == 3 and len(dev_names) == 3 and len(set(runs)) == 3

    # fold-1 val, species-balanced
    mem, y, ref = val_members(runs, a.final_pass)
    species, person = ref["species"].tolist(), ref["person"].tolist()
    draws = recordist_draws(person, a.boot, 0)
    res = {"runs": runs, "seeds": [mem[r]["seed"] for r in runs], "val": {}, "dev": {}}
    for label, keep in (("all", np.ones(len(y), bool)), ("without Poveda", np.array(["oveda" not in p for p in person]))):
        def score(names, keep=keep):
            c = correct(np.mean([mem[n]["p"] for n in names], axis=0), y)
            pt = balanced(c[keep], np.asarray(species)[keep])
            if label != "all":
                return np.array([pt, pt, pt])  # point value only for the subset
            return np.array([pt] + [balanced(c, species, ix) for ix in draws])
        three, two, one = step(score, runs)
        res["val"][label] = {"members": {r: float(score((r,))[0]) for r in runs}, "three": float(three[0]),
                             "mean_of_two": float(two[0]), "mean_of_one": float(one[0]),
                             "step_two_to_three": cell(three - two) if label == "all" else {"value": float((three - two)[0])},
                             "step_one_to_two": float((two - one)[0])}

    # iNaturalist dev, unit-balanced, under the named prior
    baselines.check_lock("dev")
    preds = sd.load_preds(a.dev_preds)
    if a.dev_exclude_ids:
        preds, res["dev_excluded"] = sd.drop_ids(preds, a.dev_exclude_ids)
    sp, units = np.asarray(preds["species"]), np.asarray(preds["unit"])
    sp_i = {s: i for i, s in enumerate(np.asarray(preds["species_list"]).tolist())}
    true = np.array([sp_i[s] for s in sp.tolist()])
    unit_names = sorted(set(units.tolist()))
    unit_i = np.searchsorted(unit_names, units)
    scored = sd.scored_species(sp, units)
    si = np.array([scored.index(x) if x in scored else -1 for x in sp], int)
    w = sd.unit_draws(len(unit_names), a.boot, 0)
    # tie each dev member to its val member: species list, log prior, and the folder score_dev read it from
    beside = Path(a.dev_preds).with_suffix(".json")
    folders = json.loads(beside.read_text()).get("runs") if beside.is_file() else None
    if not folders:
        raise SystemExit(f"no run folders in {beside}: cannot tie the dev members to the val members")
    for r, n in zip(runs, dev_names):
        if n not in preds["logits"]:
            raise SystemExit(f"{n} is not a run of {a.dev_preds}")
        if not (np.array_equal(np.asarray(preds["species_list"]), ref["species_list"])
                and np.allclose(np.asarray(preds["log_prior"][n], np.float64), mem[r]["log_prior"], rtol=0, atol=1e-6)
                and Path(folders.get(n, "")).name == r):
            raise SystemExit(f"dev member {n} is not the network {r}")
    lp = np.asarray(preds["log_prior"][a.dev_prior], np.float64)
    dp = {n: softmax(np.asarray(preds["logits"][n], np.float64) + lp) for n in dev_names}

    def dscore(names):
        p = np.mean([dp[n] for n in names], axis=0)
        c = np.asarray(sd.correct(np.log(np.maximum(p, 1e-300)), np.zeros(p.shape[1]), true), float)
        return 100 * np.asarray(sd.measure(c, unit_i, len(unit_names), si, len(scored), w)["recordist_top1"])
    three, two, one = step(dscore, dev_names)
    res["dev"] = {"prior": a.dev_prior, "recordings": int(len(true)), "units": len(unit_names),
                  "members": {n: float(dscore((n,))[0]) for n in dev_names}, "three": float(three[0]),
                  "mean_of_two": float(two[0]), "mean_of_one": float(one[0]),
                  "step_two_to_three": cell(three - two), "step_one_to_two": float((two - one)[0])}

    sv, sdv = res["val"]["all"]["step_two_to_three"]["value"], res["dev"]["step_two_to_three"]["value"]
    count = 3 if (sv >= VAL_STEP and sdv >= DEV_STEP) else 1 if (sv > 0 and sdv > 0) else 0
    res["rule"] = {"val_threshold": VAL_STEP, "dev_threshold": DEV_STEP, "seeds_to_train": count}
    for k in ("all", "without Poveda"):
        v = res["val"][k]
        print(f"val, {k}: members {[round(x, 1) for x in v['members'].values()]}  mean of one {v['mean_of_one']:.2f}  "
              f"mean of two {v['mean_of_two']:.2f}  three {v['three']:.2f}  step {v['step_two_to_three']['value']:+.2f}")
    c = res["val"]["all"]["step_two_to_three"]
    print(f"val step range: {c['lo']:+.2f} to {c['hi']:+.2f}")
    d = res["dev"]
    print(f"dev ({d['recordings']} recordings, {d['units']} units, prior {d['prior']}): members "
          f"{[round(x, 1) for x in d['members'].values()]}  mean of one {d['mean_of_one']:.2f}  mean of two "
          f"{d['mean_of_two']:.2f}  three {d['three']:.2f}  step {d['step_two_to_three']['value']:+.2f} "
          f"({d['step_two_to_three']['lo']:+.2f} to {d['step_two_to_three']['hi']:+.2f})")
    print(f"R13: val step {sv:+.2f} (threshold {VAL_STEP}), dev step {sdv:+.2f} (threshold {DEV_STEP}) -> "
          f"{count} further seed(s)")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main()
