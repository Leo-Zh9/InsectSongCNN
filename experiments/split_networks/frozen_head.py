"""Frozen listener: the naming-only network's trunk and naming head stay fixed; only the temperature readout is fitted.

The readout (r, A, Bfam, Boff) is fitted on features read once.

    uv run --offline python -m experiments.split_networks.frozen_head --run data/.cache/flagship/naming_s0 \
        --out data/.cache/flagship/frozen_s0

The trunk is read in eval mode with load_for_scoring's recomputed BatchNorm (the statistics the scorer will use),
on every train recording's consecutive groups of 4 (score_flagship.recording_groups), so each group's h is
computed once and no BatchNorm buffer can move. The readout is fitted full-batch with v3's stage-2 loss (true
species: L1(T(p_true)) + 0.5 L1(adj) + 1e-3 penalty), each recording weighted equally (as recording-uniform
draws weight it), Adam, STEPS steps at LR, both fixed before any result. Never reads val.

Writes to --out: last.pt (the naming run's weights with the fitted readout, in both model and ema; scored by
experiments.warming_twins.compare_runs like any run), run.json, fit.json (loss every 100 steps).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import flagship as fl
from model import score_flagship as sf
from model import train_flagship as tf

STEPS, LR = 3000, 1e-2
READOUT = ("r.weight", "r.bias", "A", "Bfam", "Boff")


@torch.no_grad()
def features(scorer, groups, fetch, dev, batch=16):
    """recording_id -> groups of cache rows  =>  (h [n_groups, D], recording id per group), in scorer mode."""
    cap = {}
    hook = scorer.net.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o["h"]))
    jobs = [(k, g) for k in sorted(groups) for g in groups[k]]
    hs, keys = [], []
    try:
        for b in range(0, len(jobs), batch):
            chunk = jobs[b:b + batch]
            s, e, m, c = (torch.from_numpy(np.stack(x)).to(dev) for x in zip(*[fetch(g) for _, g in chunk]))
            scorer(s, e, m, c)
            hs.append(cap["h"].float().cpu())
            keys += [k for k, _ in chunk]
    finally:
        hook.remove()
    return torch.cat(hs), keys


def readout_loss(net, h, y, sp, w):
    r = net.r(h)
    t = net.temperature(F.one_hot(sp, net.A.shape[0]).to(r.dtype), r)
    l1 = ((t - y).abs() * w).sum()
    adj = ((net.adjustment(sp, r) - (y - net.A0[sp])).abs() * w).sum()
    return l1 + tf.ADJ_W * adj + tf.PEN * net.penalty(), l1


def fit_readout(net, h, y, sp, w, steps=STEPS, lr=LR):
    for name, p in net.named_parameters():
        p.requires_grad_(name in READOUT)
    opt = torch.optim.Adam([p for n, p in net.named_parameters() if n in READOUT], lr=lr)
    log = []
    for step in range(steps + 1):
        loss, l1 = readout_loss(net, h, y, sp, w)
        if step % 100 == 0:
            log.append({"step": step, "loss": loss.item(), "temp_l1": l1.item()})
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return log


def main(argv=None, records=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the naming-only run folder (last.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="default: the cache the run trained on")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "last.pt").exists():
        raise SystemExit(f"{out} already has a run")
    dev = torch.device(a.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    ck = torch.load(Path(a.run) / "last.pt", map_location="cpu", weights_only=False)
    info = ck["info"]
    if info["settings"].get("task") != "naming":
        raise SystemExit("--run must be a naming-only run (settings.task == naming)")
    cache = fl.Cache(a.cache or info["cache"])
    scorer = fl.load_for_scoring(Path(a.run) / "last.pt", dev, cache=cache)
    if records is None:
        from model import baselines
        records = baselines.load_rows()
    index = list(__import__("csv").DictReader(open(cache.root / "index.csv")))
    groups = sf.recording_groups(index, part="train")
    h, keys = features(scorer, groups, cache.raw_group, dev)
    sp_i = {s: i for i, s in enumerate(scorer.species)}
    y = torch.tensor([float(records[k]["y"]) for k in keys])
    sp = torch.tensor([sp_i[records[k]["species"]] for k in keys])
    n_groups = {k: len(g) for k, g in groups.items()}
    w = torch.tensor([1.0 / n_groups[k] for k in keys])
    w = w / w.sum()
    if not torch.isfinite(y).all():
        raise SystemExit("a train temperature is missing")
    net = scorer.net.cpu()
    log = fit_readout(net, h, y, sp, w)
    fitted = {k: v.detach().clone() for k, v in net.state_dict().items() if k in READOUT}
    for part in ("model", "ema"):
        ck[part] = {k: fitted.get(k, v) for k, v in ck[part].items()}
    info = {**info, "model": "flagship_v3_frozen_listener",
            "frozen": {"from_run": str(Path(a.run)), "steps": STEPS, "lr": LR, "groups": len(keys),
                       "recordings": len(groups), "final_temp_l1": log[-1]["temp_l1"]}}
    ck["info"] = info
    out.mkdir(parents=True, exist_ok=True)
    tf.save_atomic(ck, out / "last.pt")
    (out / "run.json").write_text(json.dumps({k: v for k, v in info.items() if k not in ("species", "prior")},
                                             indent=1))
    (out / "fit.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({"groups": len(keys), "recordings": len(groups), "first": log[0], "last": log[-1]}), flush=True)


if __name__ == "__main__":
    main()
