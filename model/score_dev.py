"""Score runs on the iNaturalist dev part: recordings of held-out observers that no run trains on.

    uv run --offline python -m model.score_dev species_s0=RUN_FOLDER n1=RUN_FOLDER c1=RUN_FOLDER n1b=RUN_FOLDER \\
        --dev-cache data/.cache/expand/inat/v3 --prior species_s0 --pair species_s0,n1 --pair c1,n1b \\
        --out experiments/expand_data/dev_scores.json
    uv run --offline python -m model.score_dev --preds experiments/expand_data/dev_scores.npz \\
        --prior species_s0 --pair species_s0,n1 --out experiments/expand_data/dev_scores_again.json

The dev part is the held part of the extra cache named inat (model.finetune_eco has the cache contract): the
recordings whose records.csv part is dev. Each run is loaded from its weights by score_split.load_net (EMA
weights, BatchNorm recomputed on the run's own train mix) and reads every dev recording once: all song windows
in groups of 4, mean logits, v3's standardisation. Each run must have finished: its last.pt must be the last
pass of the last stage its settings give (check_finished). A run that trained on the inat cache must have
trained on this very build of it, and no run's train list may hold a dev recording. The per-recording logits (without any
prior) go to the .npz beside --out; --preds recomputes every number from such a file without loading a network.

A recording is correct under a prior when the true species is the argmax of logits + log prior (the first
index on an exact tie, as train_flagship.correct); logits that are not finite stop the read. Every read is made under each run's own prior ("own") and, per --prior NAME, with run NAME's prior applied to every
run ("prior_of_NAME"), so two networks can be compared with the class counts of one of them.
Measures, on all dev recordings, on the lossless files alone and on the lossy files alone:
- recordist_top1: the mean over observer units of each unit's share of correct recordings;
- species_top1: the mean over species of each species' share correct, over the species with MIN_RECORDINGS or
  more recordings from MIN_OBSERVERS or more units in that subset (the list is fixed before any draw);
- top1: the pooled share correct.
Ranges: a recordist bootstrap, --boot draws of the observer units with replacement, the same draws for every
run, prior and subset, so each difference is paired. --pair A,B reports B - A; with two or more pairs, also the
mean of the pairs' differences. lossy_minus_lossless is a pair's difference on the lossy files minus its
difference on the lossless files.

This module reads the iNaturalist dev part and nothing else: it calls baselines.check_lock, its view holds v3's
cache (for the standardisation) and the inat cache only, a cache whose records carry an eco_part column is
refused, and predict_dev refuses any recording that is not an inat dev recording.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import baselines, metrics, paths
from model import finetune_eco as fe
from model import score_split as ss
from model import train_flagship as tf

DEV = "inat"
MIN_RECORDINGS, MIN_OBSERVERS = 5, 3
SUBSETS = ("all", "lossless", "lossy")
MEASURES = ("recordist_top1", "species_top1", "top1")


# ---------- the dev read ----------

def dev_view(v3_cache, dev_cache):
    """v3's cache with the inat cache as its only companion; no ECOSoundSet cache."""
    return fe.Joint(v3_cache, with_eco=False, extras=[(DEV, dev_cache)])


def dev_recordings(view):
    recs = view.recordings(f"{DEV}_dev")
    if not recs:
        raise SystemExit("the inat cache has no dev recordings")
    return recs


def predict_dev(net, view, recs, device="cpu", workers=0):
    """The only prediction call of this module: recording -> {"logits", "T"} for inat dev recordings, refusing
    any other recording and any view that holds more than v3's cache and the inat cache."""
    if view.eco is not None or set(view.offset) != {DEV}:
        raise SystemExit("refused: the dev view holds v3's cache and the inat cache only")
    bad = [k for k in recs if view.part.get(k) != f"{DEV}_dev" or view.cache_of.get(k) != DEV
           or view.extra_records.get(k, {}).get("part") != "dev"]
    if bad:
        raise SystemExit(f"refused: {bad[:3]} are not iNaturalist dev recordings")
    return tf.predict(net, view, list(recs), torch.device(device), workers=workers)


def final_pass(passes):
    """(stage, pass) that last.pt carries when a run with these passes has finished: the last pass of the last
    stage with any pass; (None, last pass) for a finetune_eco run, whose passes are one number."""
    if isinstance(passes, int):
        return None, passes - 1
    stage = max(i for i, p in enumerate(passes) if p > 0)
    return stage + 1, passes[stage] - 1


def check_finished(path):
    """Stop unless the run's last.pt was written at the end of its last pass. The trainer writes last.pt at every
    pass end, so a run that stopped early, diverged or is still training leaves an earlier one."""
    ck = torch.load(Path(path) / "last.pt", map_location="cpu", weights_only=False)
    want = final_pass(ck["info"]["settings"]["passes"])
    got = (ck.get("stage"), ck.get("pass"))
    if got != want:
        raise SystemExit(f"refused: {path} did not finish: last.pt is from stage {got[0]} pass {got[1]}, the run "
                         f"ends at stage {want[0]} pass {want[1]}")


def read_runs(runs, dev_cache, device="cpu", workers=0):
    """runs: [(name, run folder)]. Returns the predictions: ids, species, unit, lossless, source, species_list,
    and per run the logits (recordings x species, no prior) and the run's own log prior."""
    baselines.check_lock("dev")
    for _, path in runs:
        check_finished(path)
    first = json.loads((Path(runs[0][1]) / "run.json").read_text())
    view = dev_view(first["cache"], dev_cache)          # checked before any network is loaded
    recs, rec = dev_recordings(view), view.extra_records
    out = {"ids": np.array(recs), "species": np.array([rec[k]["species"] for k in recs]),
           "unit": np.array([rec[k]["person"] for k in recs]),
           "lossless": np.array([rec[k]["lossless"] for k in recs], bool),
           "source": np.array([rec[k]["source"] for k in recs]), "species_list": None, "logits": {},
           "log_prior": {}}
    for name, path in runs:
        net, info, joint, train = ss.load_net(path, device)
        if out["species_list"] is None:
            out["species_list"] = np.array(info["species"]["species"])
            unknown = sorted(set(out["species"]) - set(out["species_list"]))
            if unknown:
                raise SystemExit(f"dev species outside the runs' species list: {unknown[:5]}")
        if list(info["species"]["species"]) != list(out["species_list"]):
            raise SystemExit(f"{name} names a different species list")
        if any(not np.array_equal(getattr(joint, k), getattr(view, k))
               for k in ("spec_mean", "spec_std", "env_mean", "env_std")):
            raise SystemExit(f"{name} trained with another standardisation than the dev view's")
        if set(train) & set(recs):
            raise SystemExit(f"refused: {name} trained on {len(set(train) & set(recs))} dev recordings")
        if DEV in info.get("extra_caches", {}):
            for key, sha in fe.extra_fingerprints([(DEV, dev_cache)]).items():
                if info["fingerprints"][key] != sha:
                    raise SystemExit(f"refused: {name} trained on another build of the inat cache ({key})")
        pred = predict_dev(net, view, recs, device, workers)
        out["logits"][name] = np.stack([pred[k]["logits"] for k in recs]).astype(np.float32)
        out["log_prior"][name] = net.log_prior.detach().cpu().numpy().astype(np.float32)
        print(name, "read", len(recs), "dev recordings", flush=True)
    return out


def save_preds(preds, path):
    flat = {k: v for k, v in preds.items() if k not in ("logits", "log_prior")}
    flat["runs"] = np.array(list(preds["logits"]))
    for name in preds["logits"]:
        flat[f"logits__{name}"], flat[f"log_prior__{name}"] = preds["logits"][name], preds["log_prior"][name]
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **flat)
    tmp.replace(path)


def load_preds(path):
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in ("ids", "species", "unit", "lossless", "source", "species_list")}
    out["logits"] = {str(n): z[f"logits__{n}"] for n in z["runs"]}
    out["log_prior"] = {str(n): z[f"log_prior__{n}"] for n in z["runs"]}
    return out


# ---------- measures and the recordist bootstrap ----------

def drop_ids(preds, path):
    """The predictions without the recordings listed in `path` (one id per line, # comments). Returns (preds,
    {"file", "sha256", "listed", "removed"}); the saved .npz keeps every dev recording."""
    raw = Path(path).read_bytes()
    listed = {x.split("#", 1)[0].strip() for x in raw.decode("utf-8").splitlines()} - {""}
    keep = np.array([k not in listed for k in preds["ids"]], bool)
    if not keep.any():
        raise SystemExit("the exclusion list removes every dev recording")
    out = {k: (v[keep] if k in ("ids", "species", "unit", "lossless", "source") else v) for k, v in preds.items()}
    out["logits"] = {n: z[keep] for n, z in preds["logits"].items()}
    return out, {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "listed": len(listed),
                 "removed": int((~keep).sum())}


def correct(logits, log_prior, true):
    """Per recording: is the true species the argmax of logits + log prior? An exact tie goes to the first
    index, as in train_flagship.correct. Logits that are not finite, or a prior with a NaN, stop the read."""
    if not np.isfinite(logits).all() or np.isnan(log_prior).any():
        raise SystemExit("refused: the logits are not finite; a network that returns NaN scores nothing")
    z = logits.astype(np.float64) + np.asarray(log_prior, np.float64)
    return z.argmax(1) == np.asarray(true)


def scored_species(species, units, min_recordings=MIN_RECORDINGS, min_observers=MIN_OBSERVERS):
    """Species with min_recordings or more recordings from min_observers or more units, sorted."""
    return sorted(s for s in set(species) if (species == s).sum() >= min_recordings
                  and len(set(units[species == s])) >= min_observers)


def unit_draws(n_units, n, seed):
    """n bootstrap draws of the units with replacement, as a draws x units matrix of counts; row 0 of the
    returned matrix is the point estimate (every unit once)."""
    rng = np.random.default_rng(seed)
    w = np.ones((n + 1, n_units))
    for b in range(1, n + 1):
        w[b] = np.bincount(rng.integers(0, n_units, n_units), minlength=n_units)
    return w


def measure(ok, unit_i, n_units, species_i, n_scored, w):
    """{measure: values per row of w} for one correctness vector on one subset. unit_i, species_i: each
    recording's unit index and its index among the scored species (-1 if its species is not scored)."""
    rec_n = np.bincount(unit_i, minlength=n_units).astype(float)
    rec_ok = np.bincount(unit_i, weights=ok, minlength=n_units)
    present = rec_n > 0
    share = np.where(present, rec_ok / np.maximum(rec_n, 1), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"recordist_top1": (w @ share) / (w @ present), "top1": (w @ rec_ok) / (w @ rec_n)}
        keep = species_i >= 0
        sp_n, sp_ok = np.zeros((n_units, n_scored)), np.zeros((n_units, n_scored))
        np.add.at(sp_n, (unit_i[keep], species_i[keep]), 1.0)
        np.add.at(sp_ok, (unit_i[keep], species_i[keep]), ok[keep].astype(float))
        num, den = w @ sp_ok, w @ sp_n
        ratio = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        seen = (den > 0).sum(1)
        out["species_top1"] = np.where(seen > 0, np.nansum(ratio, 1) / np.maximum(seen, 1), np.nan)
    return out


def _cell(v):
    """Row 0 is the value, the other rows the draws."""
    rnd = lambda x: round(float(x), 4) if np.isfinite(x) else None  # noqa: E731
    d = v[1:]
    ci = [rnd(np.nanpercentile(d, c)) for c in metrics.CI] if len(d) and np.isfinite(d).any() else None
    return {"value": rnd(v[0]), "ci": ci}


def reads(preds, priors=(), pairs=(), n=metrics.N_BOOT, seed=0):
    """Every measure for every run, prior and subset, with paired ranges. priors: run names whose prior is also
    applied to every run; pairs: (a, b) run names, reported as b - a."""
    names = list(preds["logits"])
    for x in [*priors, *(p for pair in pairs for p in pair)]:
        if x not in names:
            raise SystemExit(f"{x} is not one of the runs {names}")
    species, units = np.asarray(preds["species"]), np.asarray(preds["unit"])
    lossless = np.asarray(preds["lossless"], bool)
    sp_i = {s: i for i, s in enumerate(preds["species_list"])}
    true = np.array([sp_i[s] for s in species])
    unit_names = sorted(set(units))
    unit_i = np.array([unit_names.index(u) for u in units])
    masks = {"all": np.ones(len(true), bool), "lossless": lossless, "lossy": ~lossless}
    scored = {s: scored_species(species[m], units[m]) for s, m in masks.items()}
    w = unit_draws(len(unit_names), n, seed)
    out = {}
    for label, prior_of in [("own", None)] + [(f"prior_of_{p}", p) for p in priors]:
        vals = {}
        for name in names:
            ok = correct(preds["logits"][name], preds["log_prior"][prior_of or name], true)
            for s, m in masks.items():
                si = np.array([scored[s].index(x) if x in scored[s] else -1 for x in species[m]], int)
                vals[name, s] = measure(ok[m], unit_i[m], len(unit_names), si, len(scored[s]), w)
        block = {}
        for s in SUBSETS:
            block[s] = {name: {k: _cell(vals[name, s][k]) for k in MEASURES} for name in names}
            if pairs:
                diff = {(a, b): {k: vals[b, s][k] - vals[a, s][k] for k in MEASURES} for a, b in pairs}
                block[s]["delta"] = {f"{b} - {a}": {k: _cell(v) for k, v in d.items()} for (a, b), d in diff.items()}
                if len(pairs) > 1:
                    block[s]["mean_delta"] = {k: _cell(np.mean([d[k] for d in diff.values()], axis=0))
                                              for k in MEASURES}
        if pairs:
            gap = {(a, b): {k: (vals[b, "lossy"][k] - vals[a, "lossy"][k])
                            - (vals[b, "lossless"][k] - vals[a, "lossless"][k]) for k in MEASURES}
                   for a, b in pairs}
            block["lossy_minus_lossless"] = {f"{b} - {a}": {k: _cell(v) for k, v in d.items()}
                                             for (a, b), d in gap.items()}
            if len(pairs) > 1:
                block["lossy_minus_lossless"]["mean_delta"] = {
                    k: _cell(np.mean([d[k] for d in gap.values()], axis=0)) for k in MEASURES}
        out[label] = block
    return {"n": {"recordings": int(len(true)), "units": len(unit_names), "species": len(set(species)),
                  **{f"{s}_recordings": int(m.sum()) for s, m in masks.items()},
                  **{f"{s}_units": len(set(units[m])) for s, m in masks.items()}},
            "species_scored": scored, "min_recordings": MIN_RECORDINGS, "min_observers": MIN_OBSERVERS,
            "boot": n, "seed": seed, "pairs": [list(p) for p in pairs], "reads": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="name=run_folder")
    ap.add_argument("--dev-cache", default=None, help="the inat cache folder")
    ap.add_argument("--preds", default=None, help="recompute from a saved .npz instead of reading the networks")
    ap.add_argument("--prior", action="append", default=[], help="also read every run under this run's prior")
    ap.add_argument("--pair", action="append", default=[], help="A,B: report B - A, paired")
    ap.add_argument("--boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--exclude-ids", default=None, help="a file of dev recording ids to leave out of the read")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    baselines.check_lock("dev")
    out = paths.refuse_foreign_output(a.out)
    if bool(a.preds) == bool(a.runs):
        ap.error("give runs with --dev-cache, or --preds alone")
    pairs = [tuple(p.split(",", 1)) for p in a.pair]
    if any(len(p) != 2 for p in pairs):
        ap.error("--pair takes A,B")
    if a.preds:
        preds, source = load_preds(a.preds), {"preds": str(a.preds)}
    else:
        runs = [tuple(x.split("=", 1)) for x in a.runs]
        if not a.dev_cache or any(len(r) != 2 for r in runs) or len({n for n, _ in runs}) != len(runs):
            ap.error("runs are name=run_folder with distinct names, and --dev-cache is needed")
        npz = out.with_suffix(".npz")
        if npz.exists():
            raise SystemExit(f"{npz} holds a dev read already; recompute from it with --preds")
        preds = read_runs(runs, a.dev_cache, a.device, a.workers)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_preds(preds, npz)
        source = {"runs": dict(runs), "dev_cache": str(Path(a.dev_cache).resolve()), "preds": str(npz),
                  "fingerprints": fe.extra_fingerprints([(DEV, a.dev_cache)])}
    if a.exclude_ids:
        preds, source["excluded"] = drop_ids(preds, a.exclude_ids)
    res = {**source, **reads(preds, a.prior, pairs, a.boot, a.seed)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"written {out}")
    return res


if __name__ == "__main__":
    main()
