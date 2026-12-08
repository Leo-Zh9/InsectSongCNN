"""Gradient conflict between the species loss and the temperature loss, per shared component (diagnostics item 2).

    uv run --offline python -m model.diag_gradients --device mps --out experiments/diagnostics/gradients.json

Rules and reasons: experiments/diagnostics/README.md (item 2). Estimated runtime on MPS: about 12 minutes for the
two checkpoints (64 batches each, three gradients per batch), plus about 2 GB of CPU memory for the block means.

Checkpoints (--runs NAME=FOLDER, read under the same rules): v3_s0 and frozen_s0, their "model" weights (the
weights gradients were taken at in training), in train mode as in training (batch BatchNorm statistics, dropout
on, the training augmentation). Batches: BATCHES fold-1 train batches from flagship.GroupBatches,
recording-uniform draws (v3's stage 2-3 mode), 8 groups, key (SEED, stage 3, pass 0), the same for every
checkpoint. Only fold-1 train recordings are read. Three gradients per batch from one forward pass
(torch.autograd.grad with retain_graph), terms as train_flagship.stage_loss (stage 3):
  s = label-smoothed CE (weight CE_W[3]); t = true-species L1 + 0.5 adj (stage 2's temperature part, weight 1);
  p = posterior temperature L1 (stage 3's path through clf into h, weight 1). The penalty has no trunk gradient.
Components: the depth chain (CHAIN) and rhythm; the ultrasound branch and the heads are left out.

Ranges: the batches form BLOCKS blocks; per component the 3 x BLOCKS block-mean gradients give a Gram matrix,
from which every number below follows, with a leave-one-block-out jackknife range (t with BLOCKS - 1 degrees of
freedom: 2.36 for 95%, 4.03 for 99.5% at 8 blocks):
- signal per gradient: the unbiased squared norm of its mean (mean of the off-diagonal block inner products);
- cosine of the mean s and t gradients (95% and 99.5% ranges), and of s and p (description);
- norms of the mean gradients, the weighted ratio w_t|t| / w_s|s|, stationarity
  R = |w_s s + w_t t + w_p p| / (w_s|s| + w_t|t| + w_p|p|) (description only);
- per-batch conflict share (cosine of s and t below 0), description only.
The reading rules are applied in code (read_component, read_chain, combine) and written with the numbers.
--rederive FILE re-applies the rules to a saved JSON on CPU in seconds (no network, no batches).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader

from model import baselines
from model import flagship as fl
from model import train_flagship as tf

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"v3": ROOT / "data/.cache/flagship/v3_s0", "frozen": ROOT / "data/.cache/flagship/frozen_s0"}
BATCHES, BLOCKS, SEED, STAGE, GROUPS = 64, 8, 1, 3, 8
LOSSES = ("s", "t", "p")
WEIGHTS = {"s": tf.CE_W[STAGE], "t": 1.0, "p": 1.0}

# Shared components, in depth order, then rhythm (a parallel branch joining at embed, read on its own).
COMPONENTS = {
    "stem": ("resnet.conv1.", "resnet.bn1."),
    "layer1": ("resnet.layer1.",), "layer2": ("resnet.layer2.",),
    "layer3": ("resnet.layer3.",), "layer4": ("resnet.layer4.",),
    "sound_pools": ("keep.", "pools.", "sound_norm."),
    "projection": ("embed.", "pos"),
    "transformer0": ("seq.layers.0.",),
    "transformer1": ("seq.layers.1.", "out_norm."),
    "rhythm": ("rhythm.", "rhythm_norm."),
}
CHAIN = ("stem", "layer1", "layer2", "layer3", "layer4", "sound_pools", "projection", "transformer0", "transformer1")
NOT_SHARED = ("ultra.", "clf.", "r.", "A", "Bfam", "Boff")     # ultrasound feeds clf only; the heads are per task


def _match(name, prefixes):
    return any(name == p or (p.endswith(".") and name.startswith(p)) for p in prefixes)


def component_of(name):
    """Parameter name -> its shared component, or None for the ultrasound branch and the heads."""
    hits = [c for c, pre in COMPONENTS.items() if _match(name, pre)]
    if _match(name, NOT_SHARED):
        if hits:
            raise ValueError(f"{name} is both shared and not")
        return None
    if len(hits) != 1:
        raise ValueError(f"{name} belongs to {hits or 'no component'}")
    return hits[0]


# ---------- losses ----------

def loss_terms(model, out, y, sp):
    """The three terms of train_flagship.stage_loss at stage 3 (penalty aside): s, t, p, unweighted."""
    ce = F.cross_entropy(out["logits"] + model.log_prior, sp, label_smoothing=tf.SMOOTH)
    onehot = F.one_hot(sp, model.A.shape[0]).to(out["r"].dtype)
    true_l1 = (model.temperature(onehot, out["r"]) - y).abs().mean()
    adj_l1 = (model.adjustment(sp, out["r"]) - (y - model.A0[sp])).abs().mean()
    post_l1 = (model.temperature(model.posterior(out["logits"]), out["r"]) - y).abs().mean()
    return {"s": ce, "t": true_l1 + tf.ADJ_W * adj_l1, "p": post_l1}


# ---------- statistics from the Gram matrix ----------

def t_mult(n_blocks, level):
    return float(stats.t.ppf(0.5 + level / 2, n_blocks - 1))


def gram(vectors):
    """vectors: [m, d] float32 (CPU) -> [m, m] float64 inner products, accumulated in float64 by chunks."""
    m, d = vectors.shape
    g = torch.zeros(m, m, dtype=torch.float64)
    for a in range(0, d, 1 << 20):
        v = vectors[:, a:a + (1 << 20)].double()
        g += v @ v.T
    return g.numpy()


def _idx(loss, keep, n):
    return [LOSSES.index(loss) * n + k for k in keep]


def mean_inner(G, a, b, keep, n):
    """<mean of a over the kept blocks, mean of b over the kept blocks>."""
    return float(G[np.ix_(_idx(a, keep, n), _idx(b, keep, n))].mean())


def unbiased_sq(G, a, keep, n):
    """Unbiased squared norm of the mean of a: mean of the off-diagonal block inner products."""
    sub = G[np.ix_(_idx(a, keep, n), _idx(a, keep, n))]
    m = len(keep)
    return float((sub.sum() - np.trace(sub)) / (m * (m - 1)))


def cosine(G, a, b, keep, n):
    den = np.sqrt(mean_inner(G, a, a, keep, n) * mean_inner(G, b, b, keep, n))
    return float(mean_inner(G, a, b, keep, n) / den) if den > 0 else float("nan")


def stationarity(G, keep, n, w=WEIGHTS):
    M = np.array([[mean_inner(G, a, b, keep, n) for b in LOSSES] for a in LOSSES])
    wv = np.array([w[x] for x in LOSSES])
    return float(np.sqrt(max(wv @ M @ wv, 0.0)) / (wv @ np.sqrt(np.clip(np.diag(M), 0, None))))


def jackknife(fn, n, levels=(0.95, 0.995)):
    """fn(keep) -> value. Point value on all blocks; leave-one-block-out jackknife standard error; ranges value
    +- t(n - 1) x se at each level."""
    full = fn(list(range(n)))
    loo = np.array([fn([j for j in range(n) if j != k]) for k in range(n)])
    se = float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
    out = {"value": full, "se": se}
    for lv in levels:
        h = t_mult(n, lv) * se
        out[f"ci{round(lv * 1000) / 10:g}"] = [full - h, full + h]
    return out


def component_stats(G, n):
    sig = {x: jackknife(lambda k, x=x: unbiased_sq(G, x, k, n), n) for x in LOSSES}
    norm = {x: float(np.sqrt(max(mean_inner(G, x, x, list(range(n)), n), 0.0))) for x in LOSSES}
    return {"signal": sig,
            "cos_st": jackknife(lambda k: cosine(G, "s", "t", k, n), n),
            "cos_sp": jackknife(lambda k: cosine(G, "s", "p", k, n), n),
            "norm": norm,
            "ratio_t_s": WEIGHTS["t"] * norm["t"] / (WEIGHTS["s"] * norm["s"]) if norm["s"] > 0 else float("nan"),
            "R": stationarity(G, list(range(n)), n)}


# ---------- reading rules ----------

def read_component(st):
    """Informative only if s and t both pass the signal check (95% range above zero). Informative: conflicts
    if the cosine's 95% range lies wholly below 0, cooperates if wholly above 0, else unresolved."""
    informative = all(st["signal"][x]["ci95"][0] > 0 for x in ("s", "t"))
    lo, hi = st["cos_st"]["ci95"]
    if not informative:
        status = "uninformative"
    elif hi < 0:
        status = "conflicts"
    elif lo > 0:
        status = "cooperates"
    else:
        status = "unresolved"
    return {"informative": informative, "status": status,
            "conflict_995": informative and st["cos_st"]["ci99.5"][1] < 0}


def read_chain(reads, chain=CHAIN):
    """reads: component -> read_component output. Outcome for one checkpoint along the depth chain.
    A split range needs two adjacent conflicting components, or one conflicting at the 99.5% range; a lone 95%
    conflict is "isolated, unconfirmed" and counts as unresolved. The range runs from after the last cooperating
    component before the first confirmed conflict (uninformative counts as unresolved) to just before that
    conflict: last_shared in [lo, hi], -1 meaning nothing shared."""
    st = [reads[c]["status"] for c in chain]
    n = len(chain)
    conf = [s == "conflicts" for s in st]
    confirmed = [i for i in range(n) if conf[i] and (reads[chain[i]]["conflict_995"]
                                                     or (i > 0 and conf[i - 1]) or (i + 1 < n and conf[i + 1]))]
    isolated = [chain[i] for i in range(n) if conf[i] and i not in confirmed]
    out = {"statuses": dict(zip(chain, st)), "confirmed_conflicts": [chain[i] for i in confirmed],
           "isolated_unconfirmed": isolated, "split_range": None}
    if sum(s in ("uninformative", "unresolved") for s in st) > n / 2:
        out["outcome"] = "gradients uninformative at this checkpoint"
    elif confirmed and confirmed[0] == 0:
        out["outcome"] = "no shared early part indicated"
        out["split_range"] = {"last_shared_from": None, "last_shared_to": None, "lo": -1, "hi": -1,
                              "first_conflict": chain[0]}
    elif confirmed:
        first = confirmed[0]
        coop = [i for i in range(first) if st[i] == "cooperates"]
        lo = coop[-1] if coop else -1
        out["outcome"] = "split range named"
        out["split_range"] = {"last_shared_from": chain[lo] if lo >= 0 else None, "last_shared_to": chain[first - 1],
                              "lo": lo, "hi": first - 1, "first_conflict": chain[first]}
    elif all(s in ("cooperates", "uninformative") for s in st) and not isolated:
        out["outcome"] = "no split point indicated"
    else:
        unresolved = [c for c, s in zip(chain, st) if s == "unresolved"]
        out["outcome"] = f"no confirmed split (unresolved: {', '.join(unresolved) or 'none'}; " \
                         f"isolated: {', '.join(isolated) or 'none'})"
    return out


def combine(chain_reads):
    """checkpoint -> read_chain output. A checkpoint names a range ("split range named", or "no shared early part
    indicated" as the range -1..-1) or vetoes ("no split point indicated"); "no confirmed split" and
    "uninformative" do neither. Gradients name a range only if at least one checkpoint names one, none vetoes,
    and all named ranges overlap (the overlap is carried); otherwise every checkpoint's read is reported and
    none is named."""
    per = {k: v["outcome"] for k, v in chain_reads.items()}
    named = {k: v["split_range"] for k, v in chain_reads.items() if v["split_range"] is not None}
    vetoes = sorted(k for k, o in per.items() if o == "no split point indicated")
    base = {"per_checkpoint": per, "named_by": sorted(named), "vetoed_by": vetoes, "split_range": None}
    if vetoes:
        return {**base, "outcome": "no split range named (a checkpoint indicates no split point)"}
    if not named:
        blind = all(o == "gradients uninformative at this checkpoint" for o in per.values())
        return {**base, "outcome": "gradients uninformative" if blind else "no confirmed split"}
    lo, hi = max(r["lo"] for r in named.values()), min(r["hi"] for r in named.values())
    if lo > hi:
        return {**base, "outcome": "ranges do not overlap: none named", "ranges": named}
    outcome = "no shared early part indicated" if hi == -1 else "split range named"
    return {**base, "outcome": outcome,
            "split_range": {"lo": lo, "hi": hi, "last_shared_from": CHAIN[lo] if lo >= 0 else None,
                            "last_shared_to": CHAIN[hi] if hi >= 0 else None}}


def reweighting(stats_by_comp, reads):
    """Components (chain and rhythm) not uninformative whose weighted ratio w_t|t| / w_s|s| exceeds 1."""
    return [c for c in stats_by_comp if reads[c]["status"] != "uninformative" and stats_by_comp[c]["ratio_t_s"] > 1]


# ---------- the run ----------

def check_cache(info, cache):
    for name, key in (("meta.json", "meta_sha"), ("index.csv", "index_sha")):
        if hashlib.sha256((cache.root / name).read_bytes()).hexdigest() != info["fingerprints"][key]:
            raise SystemExit(f"{cache.root / name} differs from the cache this run trained on")


def load_model(folder, cache, dev):
    ck = torch.load(Path(folder) / "last.pt", map_location="cpu", weights_only=False)
    info = ck["info"]
    if "eco_cache" in json.loads((Path(folder) / "run.json").read_text()):
        raise SystemExit(f"{folder}: an ECOSoundSet run; this diagnostic reads fold-1 runs only")
    check_cache(info, cache)
    t = info["species"]
    net = fl.Flagship(t["fam_of_species"], t["base"], info["prior"], pretrained=None)
    net.load_state_dict(ck["model"])
    return net.to(dev).train(), t["species"]


def shared_params(net):
    names, params, comp = [], [], []
    for name, p in net.named_parameters():
        c = component_of(name)
        if c is not None:
            names.append(name)
            params.append(p)
            comp.append(c)
    return names, params, comp


def batches(cache, train_recs, records, n_batches, seed=SEED, groups=GROUPS):
    sampler = fl.GroupBatches(cache.rec_rows, train_recs, {k: records[k]["species"] for k in train_recs},
                              n_batches, groups, "recording", seed, STAGE, 0)
    return DataLoader(fl.TrainGroups(cache), batch_sampler=sampler, num_workers=0)


def run_checkpoint(name, folder, cache, train_recs, records, dev, n_batches, n_blocks, seed=SEED):
    net, species = load_model(folder, cache, dev)
    sp_i = {s: i for i, s in enumerate(species)}
    rec_sp = torch.tensor([sp_i[records[k]["species"]] for k in train_recs])
    rec_y = torch.tensor([float(records[k]["y"]) for k in train_recs], dtype=torch.float32)
    names, params, comp = shared_params(net)
    comps = list(COMPONENTS)
    sizes = {c: sum(p.numel() for p, cc in zip(params, comp) if cc == c) for c in comps}
    store = {c: torch.zeros(len(LOSSES) * n_blocks, sizes[c]) for c in comps}
    per = n_batches // n_blocks
    acc = {x: [torch.zeros_like(p) for p in params] for x in LOSSES}
    batch_cos = {c: [] for c in comps}
    t0 = time.time()
    for b, (spec, env, mask, cont, eo, off, ri, _) in enumerate(batches(cache, train_recs, records, n_batches, seed)):
        torch.manual_seed(seed * 100_000 + b)
        spec, env, mask, cont, eo, off = (x.to(dev) for x in (spec, env, mask, cont, eo, off))
        out = net(spec, env, mask, cont, eo, rhythm_off=off)
        terms = loss_terms(net, out, rec_y[ri].to(dev), rec_sp[ri].to(dev))
        grads = {}
        for x in LOSSES:
            g = torch.autograd.grad(terms[x], params, retain_graph=x != LOSSES[-1], allow_unused=True)
            grads[x] = [torch.zeros_like(p) if gi is None else gi for gi, p in zip(g, params)]
            for a_, gi in zip(acc[x], grads[x]):
                a_ += gi
        dots = {c: torch.zeros(3, device=dev) for c in comps}
        for gs, gt, c in zip(grads["s"], grads["t"], comp):
            dots[c] += torch.stack([(gs * gt).sum(), (gs * gs).sum(), (gt * gt).sum()])
        for c in comps:
            d, ss, tt = dots[c].tolist()
            batch_cos[c].append(d / np.sqrt(ss * tt) if ss > 0 and tt > 0 else float("nan"))
        if (b + 1) % per == 0:
            k = b // per
            for x in LOSSES:
                flat = {c: [] for c in comps}
                for a_, c in zip(acc[x], comp):
                    flat[c].append((a_ / per).flatten().float().cpu())
                for c in comps:
                    store[c][LOSSES.index(x) * n_blocks + k] = torch.cat(flat[c])
                for a_ in acc[x]:
                    a_.zero_()
            print(f"{name}: block {k + 1}/{n_blocks} done ({time.time() - t0:.0f} s)", flush=True)
        if b + 1 == per * n_blocks:
            break
    res = {}
    for c in comps:
        G = gram(store[c])
        st = component_stats(G, n_blocks)
        bc = np.array(batch_cos[c], dtype=float)
        st["batch_conflict_share"] = float(np.mean(bc[np.isfinite(bc)] < 0))
        st["batch_cos_median"] = float(np.nanmedian(bc))
        st["n_params"] = sizes[c]
        res[c] = st
        del store[c]
    reads = {c: read_component(res[c]) for c in comps}
    for c in comps:
        res[c]["read"] = reads[c]
    return {"components": res, "chain": read_chain(reads), "rhythm": reads["rhythm"],
            "reweighting_components": reweighting(res, reads)}


def rederive(saved):
    """Re-apply the reading rules to a saved run (its per-component statistics), with no network: every read,
    chain outcome, rhythm read, reweighting list and the combined outcome are recomputed in place."""
    for ck in saved["checkpoints"].values():
        comp = ck["components"]
        reads = {c: read_component(comp[c]) for c in comp}
        for c in comp:
            comp[c]["read"] = reads[c]
        ck["chain"] = read_chain(reads)
        ck["rhythm"] = reads["rhythm"]
        ck["reweighting_components"] = reweighting(comp, reads)
    saved["combined"] = combine({k: v["chain"] for k, v in saved["checkpoints"].items()})
    return saved


def main(argv=None, records=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="*", default=[f"{k}={v}" for k, v in RUNS.items()], help="NAME=FOLDER")
    ap.add_argument("--cache", default=str(fl.CACHE))
    ap.add_argument("--batches", type=int, default=BATCHES)
    ap.add_argument("--blocks", type=int, default=BLOCKS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rederive", default=None,
                    help="a saved diag_gradients JSON: re-apply the reading rules to it (CPU, seconds), write --out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    baselines.check_lock("val")
    if a.rederive:
        saved = rederive(json.loads(Path(a.rederive).read_text()))
        saved["rederived_from"] = a.rederive
        Path(a.out).write_text(json.dumps(saved, indent=1))
        for k, v in saved["checkpoints"].items():
            print(f"{k}: {v['chain']['outcome']}", flush=True)
        print(f"combined: {saved['combined']['outcome']}; written {a.out}", flush=True)
        return saved
    if a.batches % a.blocks or a.blocks < 3:
        raise SystemExit("--batches must be a multiple of --blocks, and --blocks at least 3")
    if records is None:
        records = baselines.load_rows()
    cache = fl.Cache(a.cache)
    train_recs = cache.recordings("train")
    if any(records[k]["y"] is None for k in train_recs):
        raise SystemExit("a train temperature is hidden; the population touches locked test rows")
    dev = torch.device(a.device)
    out = {"settings": {"batches": a.batches, "blocks": a.blocks, "seed": a.seed, "stage_key": [a.seed, STAGE, 0],
                        "groups": GROUPS, "draws": "recording", "weights": WEIGHTS, "chain": list(CHAIN),
                        "t95": t_mult(a.blocks, 0.95), "t99.5": t_mult(a.blocks, 0.995)},
           "runs": {}, "checkpoints": {}}
    for spec in a.runs:
        name, folder = spec.split("=", 1)
        print(f"{name}: reading {a.batches} train batches from {folder}", flush=True)
        out["runs"][name] = folder
        out["checkpoints"][name] = run_checkpoint(name, folder, cache, train_recs, records, dev, a.batches,
                                                  a.blocks, a.seed)
        print(f"{name}: {out['checkpoints'][name]['chain']['outcome']}", flush=True)
    out["combined"] = combine({k: v["chain"] for k, v in out["checkpoints"].items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"combined: {out['combined']['outcome']}; written {a.out}", flush=True)
    return out


if __name__ == "__main__":
    main()
