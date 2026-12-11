"""Learning-rate range test on the species setup (train_flagship --task naming --eco-cache), train loss only.

    uv run --offline python -m experiments.train_method.lr_range --eco-cache data/.cache/eco/v3 \
        --out experiments/train_method/lr_range.json

The network, data and loss are train_flagship's for --task naming --eco-cache at its start: fold-1 train plus
ECO-train, v3's species list and the combined prior, the ImageNet ResNet start, stage 1's species-tempered draws
(seed, stage 1, pass 0) and the naming loss, AdamW as the trainer (wd on weights). Over BATCHES batches both
parameter groups' learning rates are m x (1e-4, 1e-3), m rising exponentially from START to END, so their 10x
ratio is kept. No warmup, no EMA, no val read.

Smoothed train loss: a bias-corrected exponential mean (BETA). The edge is the lowest learning rate at which the
smoothed loss exceeds RISE x its running minimum; reported for both groups, with the trainer's learning rate as
a fraction of the edge (1 / m at the edge). The test stops early once the smoothed loss passes STOP x its
running minimum or a loss is non-finite.

Writes only --out, a JSON file: it refuses an existing file and a folder holding a run (run.json or ckpt.pt).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import train_flagship as tf
from model.flagship import CACHE, PRETRAINED, Cache, Flagship, GroupBatches, TrainGroups
from model.train import species_table

BATCHES, START, END = 500, 1e-2, 1e2
BETA, RISE, STOP = 0.98, 1.5, 4.0
SKIP = 20                       # first steps not used for the running minimum: a noisy start is not an edge


def smoothed(losses, beta=BETA):
    """Bias-corrected exponential mean of the losses so far, at every step."""
    out, avg = [], 0.0
    for i, x in enumerate(losses):
        avg = beta * avg + (1 - beta) * x
        out.append(avg / (1 - beta ** (i + 1)))
    return out


def edge(lrs, smooth, rise=RISE, skip=SKIP):
    """Index of the first step whose smoothed loss exceeds rise x the running minimum before it, or None. The
    running minimum starts at step skip, so the first, noisiest steps can neither set it nor trip it."""
    lo = math.inf
    for i, s in enumerate(smooth):
        if i < skip:
            continue
        if s > rise * lo:
            return i
        lo = min(lo, s)
    return None


def multipliers(n=BATCHES, start=START, end=END):
    return [start * (end / start) ** (i / max(n - 1, 1)) for i in range(n)]


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="a new JSON file, outside any run folder")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--eco-cache", required=True)
    ap.add_argument("--batches", type=int, default=BATCHES)
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-groups", type=int, default=tf.BATCH_GROUPS)
    ap.add_argument("--pretrained", default=str(PRETRAINED), help="'none' for a random ResNet (tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default=None, help="default: mps if available, else cpu")
    return ap.parse_args(argv)


def main(argv=None, records=None):
    a = parse(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new file")
    if any((out.parent / f).exists() for f in ("run.json", "ckpt.pt")):
        raise SystemExit(f"{out.parent} holds a run; write the range test elsewhere")
    from model.finetune_eco import Joint
    if records is None:
        from model import baselines
        from model.finetune_eco import eco_records
        records = {**baselines.load_rows(), **eco_records()}
    v3 = Cache(a.cache)
    v3_train = v3.recordings("train")
    cache = Joint(v3, a.eco_cache)
    train_recs = cache.recordings("train")
    y = {k: float(records[k]["y"]) for k in v3_train}
    table = species_table([records[k] for k in v3_train], y)
    species = table["species"]
    sp_i = {s: i for i, s in enumerate(species)}
    counts = np.bincount([sp_i[records[k]["species"]] for k in train_recs], minlength=len(species))
    prior = (counts / counts.sum()).tolist()
    rec_sp = torch.tensor([sp_i[records[k]["species"]] for k in train_recs])

    dev = torch.device(a.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    pretrained = None if a.pretrained == "none" else a.pretrained
    model = Flagship(table["fam_of_species"], table["base"], prior, pretrained=pretrained).to(dev)
    opt = torch.optim.AdamW(model.param_groups(tf.LR_RESNET, tf.LR_REST, tf.WD))
    sampler = GroupBatches(cache.rec_rows, train_recs, {k: records[k]["species"] for k in train_recs}, a.batches,
                           a.batch_groups, "tempered", a.seed, 1, 0)
    dl = DataLoader(TrainGroups(cache), batch_sampler=sampler, num_workers=a.workers,
                    prefetch_factor=4 if a.workers else None, multiprocessing_context="spawn" if a.workers else None)
    mult = multipliers(a.batches, a.start, a.end)
    lrs, losses, smooth, stop = [], [], [], None
    model.train()
    for b, (spec, env, mask, cont, eo, off, ri, _) in enumerate(dl):
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult[b]
        spec, env, mask, cont, eo, off = (x.to(dev) for x in (spec, env, mask, cont, eo, off))
        loss, _ = tf.stage_loss(model, model(spec, env, mask, cont, eo, rhythm_off=off), 1, None,
                                rec_sp[ri].to(dev), "naming")
        lv = loss.item()
        if not math.isfinite(lv):
            stop = "non-finite loss"
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lrs.append(tf.LR_REST * mult[b])
        losses.append(lv)
        smooth = smoothed(losses)
        if smooth[-1] > STOP * min(smooth):
            stop = f"smoothed loss above {STOP} x its minimum"
            break
        if b % 50 == 0:
            print(f"batch {b} lr {lrs[-1]:.2e} loss {lv:.3f} smoothed {smooth[-1]:.3f}", flush=True)
    i = edge(lrs, smooth)
    res = {"settings": {"batches": a.batches, "start": a.start, "end": a.end, "beta": BETA, "rise": RISE,
                        "stop": STOP, "seed": a.seed, "batch_groups": a.batch_groups, "draws": "tempered",
                        "task": "naming", "lr": [tf.LR_RESNET, tf.LR_REST], "wd": tf.WD,
                        "pretrained": pretrained, "cache": str(Path(a.cache).resolve()),
                        "eco_cache": str(Path(a.eco_cache).resolve()), "device": str(dev)},
           "steps": len(losses), "stopped": stop,
           "edge": None if i is None else {"step": i, "multiplier": mult[i], "lr_rest": lrs[i],
                                           "lr_resnet": tf.LR_RESNET * mult[i],
                                           "current_fraction_of_edge": 1 / mult[i]},
           "lr_rest": lrs, "loss": losses, "smoothed": smooth}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("steps", "stopped", "edge")}), flush=True)
    return res


if __name__ == "__main__":
    main()
