"""R22 codec guard: how far two temperature networks part on lossy against lossless dev recordings.

The statistic for runs A and B: over the iNaturalist dev species with both file kinds, the mean over species of
(the species' mean of T_A - T_B on its lossy recordings) minus (the same mean on its lossless recordings). Every
species counts once. The population is the dev set as drawn (D11: 452 recordings; D37's list is not applied, which
gives R22's 32 species). T is a recording's temperature through NZ4's posterior: the mean over xd_NZ0..3 of
softmax(logits + log prior), each member's own prior, from data/.cache/analysis/geo_prior/dev_nz4.npz. A run is read
as model.score_dev reads the dev part (score_split.load_net, then train_flagship.predict with that posterior), about
3 CPU-minutes, and its 452 readings stay in data/.cache/analysis/temp/dev_xd_<run>.npz. No temperature label is read.

With no argument: the statistic for the two same-recipe seed pairs (TW3 minus TW2, TC3 minus TC2) under 2,000 unit
draws shared by both (seed 0; in a draw a species counts when both of its kinds are drawn), and two bounds. The
per-seed bound is the 97.5th percentile of the absolute statistic over both pairs' draws together. The two-seed bound
is the same percentile of the absolute half sum and half difference of the two pairs' statistics, draw by draw: a
pair's order is arbitrary, so both signs count. Writes codec_guard.json and refuses to move a recorded bound; beside
it, with no rule, TW minus TC at each seed (R20's change, lossless station rows only). With two runs: their
statistic against the per-seed bound. With four (A2 B2 A3 B3): both statistics, their mean, and R22's verdict.
CPU, no training.

    uv run --offline python -I experiments/weather_labels/codec_guard.py
    uv run --offline python -I experiments/weather_labels/codec_guard.py TL2 TC2
    uv run --offline python -I experiments/weather_labels/codec_guard.py TL2 TC2 TL3 TC3
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
from model import baselines, score_dev as sd

RUNS = ROOT / "data/.cache/flagship"
INAT = ROOT / "data/.cache/expand/inat/v3"
NZ4 = ROOT / "data/.cache/analysis/geo_prior/dev_nz4.npz"
KEPT = ROOT / "data/.cache/analysis/temp"
OUT = HERE / "codec_guard.json"
REFERENCE = (("TW3", "TW2"), ("TC3", "TC2"))
BESIDE = (("TW2", "TC2"), ("TW3", "TC3"))
N_BOOT, SEED, PCT = 2000, 0, 97.5

baselines.check_lock("dev")
z = np.load(NZ4, allow_pickle=False)
assert z["runs"].tolist() == [f"xd_NZ{k}" for k in range(4)]
ids, species, unit, lossless = z["ids"], z["species"], z["unit"], z["lossless"].astype(bool)
nz_species = z["species_list"].tolist()


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


P_NZ4 = np.mean([softmax(z[f"logits__{n}"].astype(np.float64) + z[f"log_prior__{n}"].astype(np.float64))
                 for n in z["runs"]], axis=0)

both = sorted(s for s in set(species.tolist()) if len(set(lossless[species == s].tolist())) == 2)
keep = np.isin(species, both)
units = sorted(set(unit[keep].tolist()))
ui = np.array([units.index(u) for u in unit[keep]])
si = np.array([both.index(s) for s in species[keep]])
lossy = ~lossless[keep]
N = {"species": len(both), "recordings": int(keep.sum()), "lossy": int(lossy.sum()),
     "lossless": int((~lossy).sum()), "units": len(units), "dev_recordings": len(ids),
     "dev_species": len(set(species.tolist()))}


def reading(run):
    """The run's temperature for every dev recording through NZ4's posterior, read once and kept."""
    kept = KEPT / f"dev_xd_{run}.npz"
    if kept.exists():
        k = np.load(kept, allow_pickle=False)
        assert k["ids"].tolist() == ids.tolist(), kept
        return k["T"].astype(np.float64)
    import torch
    torch.set_num_threads(4)
    from model import finetune_eco as fe, score_split as ss, train_flagship as tf
    path = RUNS / f"xd_{run}"
    sd.check_finished(path)
    net, info, joint, train = ss.load_net(path, "cpu")
    view = sd.dev_view(info["cache"], INAT)
    recs = sd.dev_recordings(view)
    assert sorted(recs) == sorted(ids.tolist()), "the dev part is not the one NZ4 read"
    assert not set(train) & set(recs), f"{run} trained on dev recordings"
    assert all(np.array_equal(getattr(joint, k), getattr(view, k))
               for k in ("spec_mean", "spec_std", "env_mean", "env_std")), f"{run}: another standardisation"
    if sd.DEV in info.get("extra_caches", {}):
        here = fe.extra_fingerprints([(sd.DEV, INAT)])
        assert all(info["fingerprints"][k] == here[k] for k in (f"{sd.DEV}_meta_sha", f"{sd.DEV}_index_sha")), \
            f"{run} trained on another build of the inat spectrograms"
        own = fe.extra_records(info["extra_caches"][sd.DEV], sd.DEV)
        assert sorted(k for k, r in own.items() if r["part"] != "train") == sorted(recs), f"{run}: another dev part"
    names = list(info["species"]["species"])
    assert set(names) == set(nz_species), f"{run} names another species list"
    order = [nz_species.index(s) for s in names]
    p = {k: P_NZ4[i][order] for i, k in enumerate(ids.tolist())}
    pred = tf.predict(net, view, recs, torch.device("cpu"), p_of=p.__getitem__)
    T = np.array([pred[k]["T"] for k in ids.tolist()], np.float64)
    assert np.isfinite(T).all()
    KEPT.mkdir(parents=True, exist_ok=True)
    np.savez(kept, ids=ids, T=T)
    return T


def cell(x, kind):
    """units x species sums of x over the recordings of one file kind."""
    out = np.zeros((len(units), len(both)))
    np.add.at(out, (ui[kind], si[kind]), x[kind])
    return out


def statistic(a, b, w):
    """One value per row of w (units' weights): row 0 of sd.unit_draws is the statistic, the others the draws."""
    d = (reading(a) - reading(b))[keep]
    mean = {}
    for name, kind in (("lossy", lossy), ("lossless", ~lossy)):
        n = w @ cell(np.ones(len(d)), kind)
        mean[name] = np.where(n > 0, (w @ cell(d, kind)) / np.where(n > 0, n, 1), np.nan)
    return np.nanmean(mean["lossy"] - mean["lossless"], axis=1)


def value_range(v):
    return {"value": round(float(v[0]), 3), "ci": [round(float(np.percentile(v[1:], c)), 3) for c in (2.5, 97.5)]}


if __name__ == "__main__":
    w = sd.unit_draws(len(units), N_BOOT, SEED)
    if len(sys.argv) == 3:
        a, b = sys.argv[1:]
        rec = json.loads(OUT.read_text())
        assert rec["n"] == N, "the dev population is not the one the bound was computed on"
        s = float(statistic(a, b, w[:1])[0])
        print(f"{a} minus {b}: {s:+.3f} degC; bound {rec['bound']:.3f}; "
              f"{'inside' if abs(s) <= rec['bound'] else 'outside'}")
    elif len(sys.argv) == 5:
        rec = json.loads(OUT.read_text())
        assert rec["n"] == N, "the dev population is not the one the bounds were computed on"
        s = [float(statistic(a, b, w[:1])[0]) for a, b in (sys.argv[1:3], sys.argv[3:5])]
        m = float(np.mean(s))
        ok = all(abs(x) <= rec["bound"] for x in s) and abs(m) <= rec["bound_two_seeds"]
        for (a, b), x in zip((sys.argv[1:3], sys.argv[3:5]), s):
            print(f"{a} minus {b}: {x:+.3f} degC; bound {rec['bound']:.3f}; "
                  f"{'inside' if abs(x) <= rec['bound'] else 'outside'}")
        print(f"mean of the two: {m:+.3f} degC; bound {rec['bound_two_seeds']:.3f}; "
              f"{'inside' if abs(m) <= rec['bound_two_seeds'] else 'outside'}")
        print(f"codec guard: {'pass' if ok else 'fail'}")
    elif len(sys.argv) == 1:
        ref, beside = ({f"{a} minus {b}": statistic(a, b, w) for a, b in pairs} for pairs in (REFERENCE, BESIDE))
        bound = round(float(np.percentile(np.abs(np.concatenate([v[1:] for v in ref.values()])), PCT)), 3)
        x, y = (v[1:] for v in ref.values())
        two = round(float(np.percentile(np.abs(np.concatenate([(x + y) / 2, (x - y) / 2])), PCT)), 3)
        old = json.loads(OUT.read_text()) if OUT.exists() else {}
        if old.get("bound", bound) != bound or old.get("bound_two_seeds", two) != two:
            raise SystemExit(f"refused: {OUT.name} records other bounds than {bound} and {two}; R22 fixes them "
                             "before xd_TL2")
        out = {"decision": "R22, codec guard", "unit": "degC",
               "statistic": "mean over species of (mean of T_A - T_B on the species' lossy dev recordings minus the "
                            "mean on its lossless ones); T through NZ4's posterior",
               "population": "iNaturalist dev species with both file kinds, all 452 dev recordings (D37's list not "
                             "applied)",
               "n": N, "boot": N_BOOT, "boot_unit": "iNaturalist observer unit", "seed": SEED,
               "reference": {k: {**value_range(v), "abs_97.5": round(float(np.percentile(np.abs(v[1:]), PCT)), 3)}
                             for k, v in ref.items()},
               "bound": bound,
               "bound_reading": "one number for both signs: the 97.5th percentile of the absolute value of the "
                                "statistic over the 4,000 draws of the two reference pairs together",
               "bound_two_seeds": two,
               "bound_two_seeds_reading": "the 97.5th percentile of the absolute half sum and half difference of "
                                          "the two reference pairs' statistics, draw by draw, 8,000 values; a "
                                          "pair's order is arbitrary, so both signs count",
               "comparator": "xd_TC at the same seed: it trains on no station row, so it carries no file-kind "
                             "level from one",
               "rule": f"Pass if the absolute value of the statistic for xd_TL minus xd_TC is at most {bound:.3f} "
                       f"degC at seed 2 and at seed 3, and the absolute value of the mean of those two statistics "
                       f"is at most {two:.3f} degC; anything else fails.",
               "beside_no_rule": {k: value_range(v) for k, v in beside.items()}}
        OUT.write_text(json.dumps(out, indent=1) + "\n")
        for k, v in out["reference"].items():
            print(f"{k}: {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}), |.| 97.5th {v['abs_97.5']:.3f}")
        for k, v in out["beside_no_rule"].items():
            print(f"beside, no rule: {k}: {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")
        print(f"species {N['species']}, lossy {N['lossy']}, lossless {N['lossless']}, units {N['units']}; "
              f"bound {bound:.3f}; two-seed bound {two:.3f}; planner's half sum alone "
              f"{np.percentile(np.abs((x + y) / 2), PCT):.3f}")
    else:
        raise SystemExit("usage: codec_guard.py [A B [A3 B3]], run names without xd_, e.g. TL2 TC2 TL3 TC3")
