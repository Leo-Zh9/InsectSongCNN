"""Intermediate feature probes (diagnostics item 3) and calibration of the whole species distribution (item 4a).

    uv run --offline python -m model.diag_probes --device mps --gradients experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/probes.json

Rules and reasons: experiments/diagnostics/README.md (items 3 and 4a). Estimated runtime: features about
16 minutes on MPS (two checkpoints, each: BatchNorm recompute, fold-1 val 794 recordings, ECO-train 2,913
recordings), then about 25 minutes of CPU (species probes 80 logistic fits, ridge probes, bootstraps). With
--reuse, saved features (data/.cache/diag/) are loaded and only the CPU part runs.

Checkpoints: v3_s0 and naming_s0, loaded with flagship.load_for_scoring (EMA weights, BatchNorm recomputed on
fold-1 train). Both trained on fold-1 train only. Guards (all refuse with SystemExit): an ECOSoundSet run; a
probe recording among the run's train recordings; a probe person among the train persons; a hidden (locked)
temperature in the val population; a fold that shares a recordist between fit and evaluation.

Probe points (POINTS, the depth chain; RHYTHM read on its own): S1-S4 = mean and std over time per (channel,
frequency row) of the ResNet stage map, parameter-free, captured by forward pre-hooks on keep[0], keep[1],
pools[0], pools[1] (for stages 1-2 exactly FreqKeepPool's input, before its learned projection); rhythm =
rhythm_norm output; projection = embed output; T0 = transformer layer 0 output; h. Each is averaged over the
group's real windows, then over the recording's groups (score_flagship.recording_groups), as the scorer does.

Species probes (ECO-train, species with 2+ ECO-train recordists): five folds by recordist; multinomial logistic
regression on fit-fold standardised features, L2 1e-3, LBFGS 200 steps. Metric: recordist-balanced top-1 of
the out-of-fold predictions; anchor: each network's own clf on the same recordings.
Temperature probes (fold-1 val, the scored population): five folds by recordist; target y minus B1 (the
baselines' species-mean prediction); ridge on fit-fold standardised features, alpha from ALPHAS by inner
recordist-grouped CV inside the fit folds. Metric: recordist-balanced MAE of B1 + probe. Fitted only at the
read points the rules name (the split range's first probe point, and h).
Ranges: score_flagship.boot_table, recordist draws shared by every column of a pool (paired).
Calibration (4a): ECO-train, p = softmax((logits + log_prior) / tau); NLL, Brier, recordist-balanced mean entropy;
the NLL-best tau cross-fitted by recordist; the tau matching naming's recordist-balanced mean entropy to v3's.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from model import baselines, metrics
from model import diag_gradients as dg
from model import flagship as fl
from model import score_flagship as sf

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"v3": ROOT / "data/.cache/flagship/v3_s0", "naming": ROOT / "data/.cache/flagship/naming_s0"}
ECO_CACHE = ROOT / "data/.cache/eco/v3"
FEATURES = ROOT / "data/.cache/diag"
POINTS = ("S1", "S2", "S3", "S4", "projection", "T0", "h")
RHYTHM = "rhythm"
POINT_COMPONENT = {"S1": "layer1", "S2": "layer2", "S3": "layer3", "S4": "layer4", "projection": "projection",
                   "T0": "transformer0", "h": "transformer1"}
FOLDS, INNER_FOLDS, FOLD_SEED = 5, 4, 0
L2, LBFGS_STEPS = 1e-3, 200
ALPHAS = tuple(10.0 ** e for e in range(-2, 5))
MARGIN = {"species": 0.02, "temperature": 0.10}
ENTROPY_REL = 0.10
GROUP_LOGITS, GROUP_REC = "group_logits", "group_rec"


# ---------- guards ----------

def check_run(folder):
    info = json.loads((Path(folder) / "run.json").read_text())
    if "eco_cache" in info or "eco" in info.get("model", ""):
        raise SystemExit(f"{folder}: an ECOSoundSet run saw ECO-train; it cannot be probed")
    return info


def guard_unseen(train_ids, probe_ids):
    seen = set(train_ids) & set(probe_ids)
    if seen:
        raise SystemExit(f"{len(seen)} probe recordings are train recordings of the checkpoint, "
                         f"e.g. {sorted(seen)[:3]}")


def guard_persons(train_persons, probe_persons, what):
    both = set(train_persons) & set(probe_persons)
    if both:
        raise SystemExit(f"{what}: {len(both)} recordists also recorded train recordings, e.g. {sorted(both)[:3]}")


def guard_no_hidden(records, ids):
    if any(records[k]["y"] is None for k in ids):
        raise SystemExit("a temperature is hidden; the population touches locked test rows")


def folds_by_person(persons, k=FOLDS, seed=FOLD_SEED):
    """Row -> fold, whole recordists per fold: recordists in a seeded order, largest first, each to the fold
    with the fewest rows so far."""
    count = defaultdict(int)
    for p in persons:
        count[p] += 1
    order = list(np.random.default_rng(seed).permutation(sorted(count)))
    order.sort(key=lambda p: -count[p])
    k = min(k, len(order))
    size, fold_of = [0] * k, {}
    for p in order:
        f = int(np.argmin(size))
        fold_of[p] = f
        size[f] += count[p]
    return np.array([fold_of[p] for p in persons])


def guard_folds(folds, persons):
    by = defaultdict(set)
    for f, p in zip(folds, persons):
        by[p].add(int(f))
    bad = [p for p, fs in by.items() if len(fs) > 1]
    if bad:
        raise SystemExit(f"recordists in more than one fold: {bad[:3]}")


# ---------- features ----------

class Capture:
    """Hooks on a Flagship that collect, per group of the last forward, every probe point averaged over the
    group's real windows."""

    def __init__(self, net):
        self.net, self.out, self.handles, self.mask = net, {}, [], None
        for name, mod in (("S1", net.keep[0]), ("S2", net.keep[1]), ("S3", net.pools[0]), ("S4", net.pools[1])):
            self.handles.append(mod.register_forward_pre_hook(
                lambda m, i, name=name: self._window(name, torch.cat(fl._time_stats(i[0]), dim=1).flatten(1))))
        self.handles.append(net.rhythm_norm.register_forward_hook(lambda m, i, o: self._window(RHYTHM, o)))
        self.handles.append(net.embed.register_forward_hook(lambda m, i, o: self._window("projection", o)))
        self.handles.append(net.seq.layers[0].register_forward_hook(lambda m, i, o: self._seq("T0", o)))
        self.handles.append(net.register_forward_hook(lambda m, i, o: self.out.__setitem__("h", o["h"].float())))

    def _window(self, name, x):
        """x: one row per real window (group-major) -> group means."""
        n = self.mask.sum(1)
        g = torch.repeat_interleave(torch.arange(len(n), device=x.device), n)
        s = torch.zeros(len(n), x.shape[1], device=x.device, dtype=torch.float32).index_add_(0, g, x.float())
        self.out[name] = s / n[:, None].float()

    def _seq(self, name, x):
        m = self.mask.to(torch.float32)[..., None]
        self.out[name] = (x.float() * m).sum(1) / m.sum(1)

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def extract(scorer, groups, fetch, dev, batch=8):
    """recording_id -> groups => (sorted ids, {point: [n, d] float32}, logits + log prior [n, S]), each the mean
    over the recording's groups of the group values. The dict also holds GROUP_LOGITS [n_groups, S] (logits +
    log prior of every group, the p the temperature reader applies per group) and GROUP_REC (each group's
    recording index into the ids)."""
    cap = Capture(scorer.net)
    keys = sorted(groups)
    pos = {k: i for i, k in enumerate(keys)}
    n_groups = np.array([len(groups[k]) for k in keys], np.float32)
    jobs = [(k, g) for k in keys for g in groups[k]]
    feats, logits = {}, np.zeros((len(keys), len(scorer.species)), np.float32)
    group_logits = []
    try:
        for b in range(0, len(jobs), batch):
            chunk = jobs[b:b + batch]
            s, e, m, c = (torch.from_numpy(np.stack(x)).to(dev) for x in zip(*[fetch(g) for _, g in chunk]))
            cap.mask = m.bool()
            _, lg, _ = scorer(s, e, m, c)
            rows = [pos[k] for k, _ in chunk]
            group_logits.append(lg.float().cpu().numpy())
            for name, v in list(cap.out.items()) + [("logits", lg.float())]:
                v = v.cpu().numpy()
                if name == "logits":
                    np.add.at(logits, rows, v)
                    continue
                if name not in feats:
                    feats[name] = np.zeros((len(keys), v.shape[1]), np.float32)
                np.add.at(feats[name], rows, v)
    finally:
        cap.remove()
    for v in list(feats.values()) + [logits]:
        v /= n_groups[:, None]
    feats[GROUP_LOGITS] = np.concatenate(group_logits)
    feats[GROUP_REC] = np.array([pos[k] for k, _ in jobs])
    return keys, feats, logits


def features(name, folder, pools, dev, reuse, cache):
    """pool name -> (ids, feats, logits) for one checkpoint; saved to (or, with reuse, read from) FEATURES."""
    FEATURES.mkdir(parents=True, exist_ok=True)
    out, scorer = {}, None
    for pool, (groups, fetch) in pools.items():
        path = FEATURES / f"{name}_{pool}.npz"
        if reuse and path.exists():
            z = np.load(path, allow_pickle=False)
            ids = [str(x) for x in z["ids"]]
            if ids != sorted(groups):
                raise SystemExit(f"{path} holds other recordings; run without --reuse")
            fe = {p: z[p] for p in POINTS + (RHYTHM,)}
            if GROUP_LOGITS in z.files:                 # absent in features saved before group logits were kept
                fe[GROUP_LOGITS], fe[GROUP_REC] = z[GROUP_LOGITS], z[GROUP_REC]
            out[pool] = (ids, fe, z["logits"])
            print(f"{name}: {pool} features read from {path}", flush=True)
            continue
        if scorer is None:
            scorer = fl.load_for_scoring(Path(folder) / "last.pt", dev, cache=cache)
        t0 = time.time()
        ids, feats, logits = extract(scorer, groups, fetch, dev)
        np.savez(path, ids=np.array(ids), logits=logits, **feats)
        out[pool] = (ids, feats, logits)
        print(f"{name}: {pool} features for {len(ids)} recordings ({time.time() - t0:.0f} s)", flush=True)
    species = scorer.species if scorer is not None else None
    return out, species


# ---------- probes ----------

def standardise(xf, xe):
    mu, sd = xf.mean(0), xf.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (xf - mu) / sd, (xe - mu) / sd


def ridge_fit_predict(x, y, xe, alpha):
    """Ridge with an unpenalised intercept (x and y centred on the fit rows); dual form when features outnumber
    rows."""
    x, xe, y = np.asarray(x, np.float64), np.asarray(xe, np.float64), np.asarray(y, np.float64)
    xm, ym = x.mean(0), y.mean()
    x, xe = x - xm, xe - xm
    if x.shape[1] > x.shape[0]:
        a = np.linalg.solve(x @ x.T + alpha * np.eye(len(x)), y - ym)
        return xe @ (x.T @ a) + ym
    w = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (y - ym))
    return xe @ w + ym


def balanced_mae(err, persons):
    by = defaultdict(list)
    for e, p in zip(err, persons):
        by[p].append(abs(e))
    return float(np.mean([np.mean(v) for v in by.values()]))


def ridge_cv(x, y, persons, xe, alphas=ALPHAS, inner=INNER_FOLDS):
    """Alpha by inner recordist-grouped CV (recordist-balanced MAE) inside the fit rows; refit; predict xe."""
    if len(set(persons)) < 2:
        raise SystemExit("a fit fold holds fewer than 2 recordists; inner CV needs 2")
    folds = folds_by_person(list(persons), inner, FOLD_SEED + 1)
    best, best_err = None, np.inf
    for a in alphas:
        pred = np.zeros(len(y))
        for f in np.unique(folds):
            fit, ev = folds != f, folds == f
            xf, xv = standardise(x[fit], x[ev])
            pred[ev] = ridge_fit_predict(xf, y[fit], xv, a)
        err = balanced_mae(pred - y, persons)
        if err < best_err:
            best, best_err = a, err
    xf, xv = standardise(x, xe)
    return ridge_fit_predict(xf, y, xv, best), best


def logistic_fit_predict(x, y, n_classes, xe, l2=L2, steps=LBFGS_STEPS):
    """Multinomial logistic regression, mean CE + l2 x |W|^2, LBFGS; returns predicted classes for xe."""
    X, Xe = torch.tensor(x, dtype=torch.float32), torch.tensor(xe, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.long)
    W = torch.zeros(X.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, Y) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (Xe @ W + b).argmax(1).numpy()


def out_of_fold(x, folds, fit_predict):
    pred = None
    for f in np.unique(folds):
        fit, ev = folds != f, folds == f
        xf, xv = standardise(x[fit], x[ev])
        p = fit_predict(xf, fit, xv)
        if pred is None:
            pred = np.zeros(len(x), dtype=np.asarray(p).dtype)
        pred[ev] = p
    return pred


# ---------- reading rules ----------

def gap_status(ci, margin):
    """One-sided, on a difference naming minus v3 oriented so that positive is a gap: species
    top-1(naming) - top-1(v3) > 0 means v3 lost information; temperature MAE(naming) - MAE(v3) > 0 means
    naming's features are worse. "no gap (reverse)" when the range lies wholly
    below 0; "no gap" when its upper end is at or below the margin (this includes v3 being worse); "gap" when its
    lower end is above 0; else unresolved. A range inside the margin that also excludes zero reads "no gap"."""
    if ci is None:
        return "unresolved"
    lo, hi = ci
    if hi < 0:
        return "no gap (reverse)"
    if hi <= margin:
        return "no gap"
    if lo > 0:
        return "gap"
    return "unresolved"


SPLIT_OUTCOME = {"no gap": "evidence for that split", "gap": "evidence against that split",
                 "unresolved": "unresolved"}


def no_gap(status):
    return status.startswith("no gap")


def read_species_chain(status):
    """status: point -> gap status along POINTS. Returns the outcome and, if named, the split range in probe
    points and in depth-chain components (last shared component in [lo, hi], -1 = nothing shared)."""
    st = [status[p] for p in POINTS]
    n = len(st)
    out = {"statuses": dict(zip(POINTS, st)), "split_range": None}
    gaps = [i for i, s in enumerate(st) if s == "gap"]
    if sum(s == "unresolved" for s in st) > n / 2:
        out["outcome"] = "probes uninformative"
    elif not gaps and all(no_gap(s) for s in st):
        out["outcome"] = "no split point indicated"
    elif not gaps:
        unresolved = [p for p, s in zip(POINTS, st) if s == "unresolved"]
        out["outcome"] = f"no confirmed split (unresolved: {', '.join(unresolved)})"
    elif gaps[0] == 0:
        out["outcome"] = "gap at stage 1: early sharing would cost naming"
    else:
        first = gaps[0]
        clean = [i for i in range(first) if no_gap(st[i])]
        lo = clean[-1] if clean else -1
        lo_c = dg.CHAIN.index(POINT_COMPONENT[POINTS[lo]]) if lo >= 0 else -1
        hi_c = dg.CHAIN.index(POINT_COMPONENT[POINTS[first]]) - 1
        out["outcome"] = "split range named"
        out["split_range"] = {"last_clean_point": POINTS[lo] if lo >= 0 else None, "first_gap_point": POINTS[first],
                              "lo": lo_c, "hi": hi_c, "last_shared_from": dg.CHAIN[lo_c] if lo_c >= 0 else None,
                              "last_shared_to": dg.CHAIN[hi_c]}
    return out


READ_POINT = {"stem": "S1", "layer1": "S1", "layer2": "S2", "layer3": "S3", "layer4": "S4",
              "sound_pools": "S4", "projection": "projection", "transformer0": "T0", "transformer1": "h"}


def read_point(lo_component):
    """The probe point read for a split range's lower end (a depth-chain index; -1 = nothing shared reads at
    S1). Components without a probe point of their own: the stem reads at S1; the sound pools, which pool the
    stage 3-4 maps, read at S4 (their parameter-free input); transformer layer 1 reads at h."""
    return "S1" if lo_component < 0 else READ_POINT[dg.CHAIN[lo_component]]


def ranges_overlap(a, b):
    return max(a["lo"], b["lo"]) <= min(a["hi"], b["hi"])


# ---------- calibration ----------

def softmax(z, tau=1.0):
    z = np.asarray(z, np.float64) / tau
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def calib_rows(z, y, tau=1.0):
    """Per recording: NLL of the true species, Brier, entropy."""
    p = softmax(z, tau)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None))
    return nll, ((p - onehot) ** 2).sum(1), -(p * np.log(np.clip(p, 1e-300, None))).sum(1)


def fit_tau(z, y):
    r = minimize_scalar(lambda lt: calib_rows(z, y, np.exp(lt))[0].mean(), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def crossfit_tau(z, y, folds):
    nll, taus = np.zeros(len(y)), {}
    for f in np.unique(folds):
        tau = fit_tau(z[folds != f], y[folds != f])
        nll[folds == f] = calib_rows(z[folds == f], y[folds == f], tau)[0]
        taus[int(f)] = tau
    return nll, taus


def balanced_entropy(z, persons, tau=1.0):
    return balanced_mae(calib_rows(z, np.zeros(len(z), int), tau)[2], persons)


def entropy_match_tau(z, persons, target, lo=-5.0, hi=5.0, iters=60):
    """The tau (bisection on log tau; entropy rises with tau) whose recordist-balanced mean entropy is target."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if balanced_entropy(z, persons, np.exp(mid)) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


# ---------- the run ----------

def _is_v3_cache(cache):
    return cache.root.resolve() == Path(fl.CACHE).resolve()


def val_population(records, cache):
    """The cache's val recordings; on the v3 cache they must equal the scored population (score_flagship)."""
    ids = cache.recordings("val")
    if _is_v3_cache(cache) and sorted(sf.populations(records)[1]) != ids:
        raise SystemExit("the scored val population differs from the cache's val recordings")
    return ids


def b1_predictions(val_ids, train_ids, records, cache):
    """B1 on val: the baselines' prediction file on the v3 cache (species mean, else genus, family, overall);
    on any other cache (tests) the train species mean, else the train mean."""
    if _is_v3_cache(cache):
        return sf.read_references(val_ids, records, {"B1": (sf.BASE_PREDS, "B1")})["B1"]
    by = defaultdict(list)
    for k in train_ids:
        by[records[k]["species"]].append(float(records[k]["y"]))
    overall = float(np.mean([v for vs in by.values() for v in vs]))
    return {k: float(np.mean(by[records[k]["species"]])) if records[k]["species"] in by else overall
            for k in val_ids}


def species_fn(rows, m):
    by = defaultdict(list)
    for r in rows:
        by[r["person"]].append(r[m])
    return {"recordist_top1": float(np.mean([np.mean(v) for v in by.values()])),
            "top1": float(np.mean([r[m] for r in rows]))}


def temperature_fn(rows, m):
    return {"recordist_mae": metrics.balanced_mae(rows, m, "person"), "pooled_mae": metrics.mae(rows, m)}


def group_entropy(glog, grec, n_rec, tau=1.0):
    """Per recording: the mean over its groups of the entropy of p = softmax(group logits / tau)."""
    ent = calib_rows(glog, np.zeros(len(glog), int), tau)[2]
    return np.bincount(grec, ent, n_rec) / np.bincount(grec, minlength=n_rec)


def balanced_group_entropy(glog, grec, persons, tau=1.0):
    return balanced_mae(group_entropy(glog, grec, len(persons), tau), persons)


def entropy_match_tau_groups(glog, grec, persons, target, lo=-5.0, hi=5.0, iters=60):
    """As entropy_match_tau, on per-group entropies (the p the reader applies per group)."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if balanced_group_entropy(glog, grec, persons, np.exp(mid)) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def calibration_fn(rows, m):
    by, byg = defaultdict(list), defaultdict(list)
    for r in rows:
        by[r["person"]].append(r[f"H_{m}"])
        if f"Hg_{m}" in r:
            byg[r["person"]].append(r[f"Hg_{m}"])
    group = {"entropy_group_recordist": float(np.mean([np.mean(v) for v in byg.values()]))} if byg else {}
    return {**group, "entropy_recordist": float(np.mean([np.mean(v) for v in by.values()])),
            "nll": float(np.mean([r[f"nll_{m}"] for r in rows])),
            "nll_crossfit_tau": float(np.mean([r[f"nllcf_{m}"] for r in rows])),
            "brier": float(np.mean([r[f"brier_{m}"] for r in rows]))}


def main(argv=None, records=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs=2, default=[f"{k}={v}" for k, v in RUNS.items()],
                    help="REF=FOLDER OTHER=FOLDER (differences are OTHER - REF: naming - v3)")
    ap.add_argument("--cache", default=str(fl.CACHE))
    ap.add_argument("--eco-cache", default=str(ECO_CACHE))
    ap.add_argument("--gradients", default=None, help="diag_gradients JSON (its combined split range is the fallback)")
    ap.add_argument("--reuse", action="store_true", help="read saved features instead of running the networks")
    ap.add_argument("--boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    baselines.check_lock("val")
    if records is None:
        from model.finetune_eco import all_records
        records = all_records(eco=True)
    runs = [tuple(s.split("=", 1)) for s in a.runs]
    ref, other = runs[0][0], runs[1][0]
    cache, eco = fl.Cache(a.cache), fl.Cache(a.eco_cache)
    train_ids = cache.recordings("train")
    train_persons = {records[k]["person"] for k in train_ids}

    # populations
    val_ids = val_population(records, cache)
    guard_no_hidden(records, val_ids)
    eco_index = list(csv.DictReader(open(eco.root / "index.csv")))
    eco_groups = sf.recording_groups(eco_index, part="train")
    val_groups = sf.recording_groups(list(csv.DictReader(open(cache.root / "index.csv"))), part="val")
    for ids in (val_ids, list(eco_groups)):
        guard_unseen(train_ids, ids)
    guard_persons(train_persons, {records[k]["person"] for k in val_ids}, "fold-1 val")
    guard_persons(train_persons, {records[k]["person"] for k in eco_groups}, "ECO-train")
    for i, (_, folder) in enumerate(runs):
        info = check_run(folder)
        if Path(info["cache"]).resolve() != cache.root.resolve():
            raise SystemExit(f"{folder} trained on another cache")
        task = info.get("settings", {}).get("task", "both")
        if task != ("both" if i == 0 else "naming"):
            raise SystemExit("--runs must be the joint run first and the naming-only run second: every rule reads "
                             "naming minus v3")
    print(f"populations: {len(val_ids)} val, {len(eco_groups)} ECO-train recordings", flush=True)

    # features
    dev = torch.device(a.device)
    pools = {"val": (val_groups, cache.raw_group), "eco": (eco_groups, eco.raw_group)}
    feats, species = {}, None
    for name, folder in runs:
        feats[name], sp = features(name, folder, pools, dev, a.reuse, cache)
        species = species or sp
    if species is None:
        ck = torch.load(Path(runs[0][1]) / "last.pt", map_location="cpu", weights_only=False)
        species = ck["info"]["species"]["species"]
    sp_i = {s: i for i, s in enumerate(species)}

    # species probes on ECO-train
    eco_ids = feats[ref]["eco"][0]
    persons_of = defaultdict(set)
    for k in eco_ids:
        persons_of[records[k]["species"]].add(records[k]["person"])
    keep = [i for i, k in enumerate(eco_ids)
            if records[k]["species"] in sp_i and len(persons_of[records[k]["species"]]) >= 2]
    sp_ids = [eco_ids[i] for i in keep]
    probe_species = sorted({records[k]["species"] for k in sp_ids})
    yi = np.array([probe_species.index(records[k]["species"]) for k in sp_ids])
    persons = [records[k]["person"] for k in sp_ids]
    folds = folds_by_person(persons)
    guard_folds(folds, persons)
    rows = [{"recording_id": k, "person": records[k]["person"], "species": records[k]["species"]} for k in sp_ids]
    models = []
    for name, _ in runs:
        ids, fe, logits = feats[name]["eco"]
        if ids != eco_ids:
            raise SystemExit("the two runs read different ECO-train recordings")
        own = logits[keep].argmax(1) == np.array([sp_i[records[k]["species"]] for k in sp_ids])
        for r, v in zip(rows, own):
            r[f"{name}|own_clf"] = float(v)
        models.append(f"{name}|own_clf")
        for p in POINTS + (RHYTHM,):
            t0 = time.time()
            pred = out_of_fold(fe[p][keep], folds,
                               lambda xf, fit, xv: logistic_fit_predict(xf, yi[fit], len(probe_species), xv))
            for r, v in zip(rows, pred == yi):
                r[f"{name}|{p}"] = float(v)
            models.append(f"{name}|{p}")
            print(f"species probe {name} {p}: {np.mean(pred == yi):.3f} ({time.time() - t0:.0f} s)", flush=True)
    pairs = [(f"{ref}|{p}", f"{other}|{p}") for p in POINTS + (RHYTHM, "own_clf")]
    sp_table = sf.boot_table(rows, models, species_fn, a.boot, 0, pairs)
    d = lambda p: sp_table["delta"][f"{other}|{p} - {ref}|{p}"]["recordist_top1"]  # noqa: E731
    sp_status = {p: gap_status(d(p)["ci"], MARGIN["species"]) for p in POINTS + (RHYTHM,)}
    species_read = read_species_chain(sp_status)
    species_read["rhythm"] = sp_status[RHYTHM]
    print(f"species probes: {species_read['outcome']}", flush=True)

    # the split range the temperature read uses: species first, then gradients
    grad_range = None
    if a.gradients:
        g = json.loads(Path(a.gradients).read_text())
        grad_range = g["combined"]["split_range"]
    source, rng_ = ("species probes", species_read["split_range"]) if species_read["split_range"] else \
        (("gradients", grad_range) if grad_range else (None, None))
    read_points = ([read_point(rng_["lo"])] if rng_ else []) + ["h"]
    read_points = list(dict.fromkeys(read_points))

    # temperature probes on val
    b1 = b1_predictions(val_ids, train_ids, records, cache)
    vids = feats[ref]["val"][0]
    vpersons = [records[k]["person"] for k in vids]
    y = np.array([float(records[k]["y"]) for k in vids])
    base = np.array([b1[k] for k in vids])
    vfolds = folds_by_person(vpersons)
    guard_folds(vfolds, vpersons)
    trows = [{"recording_id": k, "person": records[k]["person"], "species": records[k]["species"], "y": yy,
              "B1": bb} for k, yy, bb in zip(vids, y, base)]
    tmodels, alphas = ["B1"], {}
    for name, _ in runs:
        ids, fe, _ = feats[name]["val"]
        if ids != vids:
            raise SystemExit("the two runs read different val recordings")
        for p in read_points:
            x = fe[p]
            pred, al = np.zeros(len(y)), {}
            for f in np.unique(vfolds):
                fit, ev = vfolds != f, vfolds == f
                pred[ev], al[int(f)] = ridge_cv(x[fit], (y - base)[fit], [vpersons[i] for i in np.where(fit)[0]], x[ev])
            for r, v in zip(trows, base + pred):
                r[f"{name}|{p}"] = float(v)
            tmodels.append(f"{name}|{p}")
            alphas[f"{name}|{p}"] = al
            mae = metrics.balanced_mae(trows, f"{name}|{p}", "person")
            print(f"temperature probe {name} {p}: recordist MAE {mae:.3f}", flush=True)
    tpairs = [(f"{ref}|{p}", f"{other}|{p}") for p in read_points]
    t_table = sf.boot_table(trows, tmodels, temperature_fn, a.boot, 0, tpairs)
    td = lambda p: t_table["delta"][f"{other}|{p} - {ref}|{p}"]["recordist_mae"]  # noqa: E731
    temp_read = {"read_points": read_points, "split_source": source, "split_range": rng_}
    if rng_:
        s = gap_status(td(read_points[0])["ci"], MARGIN["temperature"])
        temp_read["at_split"] = {"point": read_points[0], "status": s,
                                 "outcome": SPLIT_OUTCOME["no gap" if no_gap(s) else s]}
    else:
        temp_read["at_split"] = {"point": None, "outcome": "no split range named; not read"}
    s = gap_status(td("h")["ci"], MARGIN["temperature"])
    temp_read["at_h"] = {"status": s, "outcome": "add candidate: naming trunk + readout fitted on held-out recordings "
                         "with that trunk's own probabilities" if no_gap(s) else "not added"}
    print(f"temperature probes: split {temp_read['at_split']['outcome']}; h {temp_read['at_h']['outcome']}", flush=True)

    # calibration on ECO-train (every ECO-train recording)
    cy = np.array([sp_i[records[k]["species"]] for k in eco_ids])
    cpersons = [records[k]["person"] for k in eco_ids]
    cfolds = folds_by_person(cpersons)
    guard_folds(cfolds, cpersons)
    crow = [{"recording_id": k, "person": p, "species": records[k]["species"]} for k, p in zip(eco_ids, cpersons)]
    cal = {"n": len(eco_ids)}
    has_groups = all(GROUP_LOGITS in feats[name]["eco"][1] for name, _ in runs)
    for name, _ in runs:
        z = feats[name]["eco"][2]
        nll, brier, ent = calib_rows(z, cy)
        nllcf, taus = crossfit_tau(z, cy, cfolds)
        for r, *v in zip(crow, nll, brier, ent, nllcf):
            r[f"nll_{name}"], r[f"brier_{name}"], r[f"H_{name}"], r[f"nllcf_{name}"] = v
        if has_groups:
            fe = feats[name]["eco"][1]
            for r, v in zip(crow, group_entropy(fe[GROUP_LOGITS], fe[GROUP_REC], len(eco_ids))):
                r[f"Hg_{name}"] = v
        cal[name] = {"tau_nll_best_by_fold": taus, "tau_nll_best_all": fit_tau(z, cy)}
    c_table = sf.boot_table(crow, [r for r, _ in runs], calibration_fn, a.boot, 0, [(ref, other)])
    delta = c_table["delta"][f"{other} - {ref}"]
    h_ref = balanced_entropy(feats[ref]["eco"][2], cpersons)
    h_oth = balanced_entropy(feats[other]["eco"][2], cpersons)
    levels = {"recording": {"entropy_v3": h_ref, "entropy_naming": h_oth,
                            "relative_difference": (h_oth - h_ref) / h_ref,
                            "ci_difference": delta["entropy_recordist"]["ci"],
                            "tau_entropy_match": entropy_match_tau(feats[other]["eco"][2], cpersons, h_ref)}}
    if has_groups:
        fr, fo = feats[ref]["eco"][1], feats[other]["eco"][1]
        g_ref = balanced_group_entropy(fr[GROUP_LOGITS], fr[GROUP_REC], cpersons)
        g_oth = balanced_group_entropy(fo[GROUP_LOGITS], fo[GROUP_REC], cpersons)
        levels["group"] = {"entropy_v3": g_ref, "entropy_naming": g_oth, "relative_difference": (g_oth - g_ref) / g_ref,
                           "ci_difference": delta["entropy_group_recordist"]["ci"],
                           "tau_entropy_match": entropy_match_tau_groups(fo[GROUP_LOGITS], fo[GROUP_REC], cpersons,
                                                                         g_ref)}
    used = "group" if has_groups else "recording"
    rel, dci = levels[used]["relative_difference"], levels[used]["ci_difference"]
    named = abs(rel) > ENTROPY_REL and dci is not None and (dci[0] > 0 or dci[1] < 0)
    cal.update(table=c_table, levels=levels, rule_level=used,
               rule_level_note="per-group p, as the reader applies it" if has_groups else
               "recording-level: the saved features hold no per-group logits (rerun without --reuse for group level)",
               entropy_relative_difference=rel, tau_entropy_match=levels[used]["tau_entropy_match"],
               outcome="candidate named: naming-only p, entropy-matched to v3 by one tau, into v3's reader "
                       "(read only in step 6's single read)" if named else
                       "a sharpness difference was not detected; the scalar candidate is not named")
    print(f"calibration: {cal['outcome']}", flush=True)

    comparison = None
    if species_read["split_range"] and grad_range:
        comparison = {"overlap": ranges_overlap(species_read["split_range"], grad_range),
                      "note": "both reported, neither wins"}
    out = {"runs": dict(runs), "reference": ref, "difference": f"{other} - {ref}",
           "settings": {"folds": FOLDS, "inner_folds": INNER_FOLDS, "l2": L2, "lbfgs_steps": LBFGS_STEPS,
                        "alphas": list(ALPHAS), "margin": MARGIN, "boot": a.boot, "points": list(POINTS),
                        "entropy_rel": ENTROPY_REL},
           "n": {"species_rows": len(sp_ids), "species": len(probe_species),
                 "species_recordists": len(set(persons)), "val": len(vids),
                 "val_recordists": len(set(vpersons)), "eco_train": len(eco_ids)},
           "species": {"table": sp_table, "read": species_read},
           "temperature": {"table": t_table, "alphas": alphas, "read": temp_read},
           "gradient_split_range": grad_range, "species_vs_gradients": comparison,
           "calibration": cal}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(f"written {a.out}", flush=True)
    return out


if __name__ == "__main__":
    main()
