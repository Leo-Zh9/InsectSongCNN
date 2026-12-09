"""Fine-tune flagship v3 on fold-1 train plus ECOSoundSet train recordings, or the matched control without them.

    uv run --offline python -m model.finetune_eco --out data/.cache/flagship/eco_s0            # with ECO
    uv run --offline python -m model.finetune_eco --out data/.cache/flagship/eco_ctrl_s0 --control

Both runs start from v3's EMA weights (data/.cache/flagship/v3_s0/last.pt, never written) and take exactly the
same optimiser steps: PASSES passes of NB batches, NB fixed from the combined train windows, stage 3's joint
loss, recording-level draws, learning rates LR_SCALE x v3's with v3's warm-up and cosine schedule, EMA as v3.
The only differences: the treatment draws from fold-1 train + ECO-train and uses the species prior of that
combined set; the control draws from fold-1 train only and keeps v3's prior.

Temperature terms use only recordings with an air temperature (ECO substrate values and unlabelled ECO
recordings train naming only). ECO windows are standardised with v3's statistics (Joint takes them from the
v3 cache). BatchNorm statistics are recomputed at scoring time on each run's own train mix.

Writes to --out: run.json, history.jsonl, last.pt (model, ema, info), as train_flagship does.
"""
import argparse
import copy
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import paths
from model import train_flagship as tf
from model.flagship import CACHE, W, Cache, Flagship, GroupBatches, TrainGroups, available, cosine_factor

ROOT = Path(__file__).resolve().parents[1]
V3 = paths.CACHE / "flagship" / "v3_s0" / "last.pt"
ECO = paths.CACHE / "eco"
ECO_CACHE = ECO / "v3"
ECO_RECORDS = ECO / "records.csv"
PASSES = 3
LR_SCALE = 0.3
STAGE = 3
SHARD_OFFSET = 1_000_000       # keeps ECO shard numbers apart from v3's in Joint.src


class Joint:
    """v3's cache and the ECO cache seen as one: global row = v3 row, or v3.n + ECO row. Parts: v3 train and
    val keep theirs; ECO "train" is "train", ECO "val" (ECO-test) becomes "eco_test". Standardisation comes from
    v3's cache for every window. Only the attributes Groups, GroupBatches, bn_groups and _loader use."""

    def __init__(self, v3=CACHE, eco=ECO_CACHE, with_eco=True):
        a = v3 if isinstance(v3, Cache) else Cache(v3)
        self.parts_of = [a]
        self.root = a.root
        self.spec_mean, self.spec_std, self.env_mean, self.env_std = a.spec_mean, a.spec_std, a.env_mean, a.env_std
        self.rec_rows, self.part, self.avail = dict(a.rec_rows), dict(a.part), dict(a.avail)
        self.src, self.row_rec, self.n = list(a.src), list(a.row_rec), a.n
        self.offset = {}
        self.eco = None
        if with_eco:
            b = eco if isinstance(eco, Cache) else Cache(eco)
            self.eco = b
            off = a.n
            for k, rows in b.rec_rows.items():
                if k in self.part:
                    raise SystemExit(f"{k} is in both caches")
                self.rec_rows[k] = [off + r for r in rows]
                self.part[k] = "train" if b.part[k] == "train" else "eco_test"
                self.avail[k] = b.avail[k]
            self.src += [(s + SHARD_OFFSET, i) for s, i in b.src]
            self.row_rec += b.row_rec
            self.n = a.n + b.n
            self.offset = {"eco": off}
        self._a = a

    def __getstate__(self):
        return self.__dict__

    def recordings(self, part):
        return sorted(k for k, p in self.part.items() if p == part)

    def windows(self, part):
        return sum(len(self.rec_rows[k]) for k in self.recordings(part))

    def raw_group(self, rows):
        rows = list(rows)
        off = self.offset.get("eco")
        if off is not None and rows[0] >= off:
            spec, env, mask, cont = self.eco.raw_group([r - off for r in rows])
            return spec, env, mask, cont
        return self._a.raw_group(rows)


def eco_records(path=ECO_RECORDS):
    """ECO recording id -> record (species, family, person, y = air temperature or NaN)."""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[r["recording_id"]] = {"recording_id": r["recording_id"], "species": r["species"], "genus": r["genus"],
                                  "family": r["family"], "person": r["recordist"],
                                  "y": float(r["air_c"]) if r["air_c"] != "" else float("nan"),
                                  "eco_part": r["eco_part"]}
    return out


def masked_stage_loss(model, out, y, sp):
    """train_flagship.stage_loss for stage 3, with the temperature terms over rows whose y is finite only."""
    ce = F.cross_entropy(out["logits"] + model.log_prior, sp, label_smoothing=tf.SMOOTH)
    lab = torch.isfinite(y)
    pen = model.penalty()
    parts = {"ce": ce, "penalty": pen}
    if lab.any():
        yl, spl, rl = y[lab], sp[lab], out["r"][lab]
        true_l1 = (model.temperature(F.one_hot(spl, model.A.shape[0]).to(rl.dtype), rl) - yl).abs().mean()
        adj_l1 = (model.adjustment(spl, rl) - (yl - model.A0[spl])).abs().mean()
        temp_l1 = (model.temperature(model.posterior(out["logits"][lab]), rl) - yl).abs().mean()
        temp = temp_l1 + true_l1 + tf.ADJ_W * adj_l1
        parts.update(temp_l1=temp_l1, temp_true_l1=true_l1, adj_l1=adj_l1)
    else:
        temp = ce.new_zeros(())
    loss = temp + tf.CE_W[STAGE] * ce + tf.PEN * pen
    parts["loss"] = loss
    return loss, parts


def combined_prior(species, train_recs, records):
    sp_i = {s: i for i, s in enumerate(species)}
    counts = np.bincount([sp_i[records[k]["species"]] for k in train_recs], minlength=len(species))
    return counts / counts.sum()


def set_prior(model, prior):
    with torch.no_grad():
        model.log_prior.copy_(torch.as_tensor(np.log(np.asarray(prior, np.float64)), dtype=torch.float32))


def load_v3(path, prior=None, dev="cpu"):
    """A Flagship holding v3's EMA weights, with its log_prior then set to `prior` (v3's own if None)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    info = ck["info"]
    t = info["species"]
    net = Flagship(t["fam_of_species"], t["base"], info["prior"], pretrained=None)
    net.load_state_dict(ck["ema"])
    set_prior(net, info["prior"] if prior is None else prior)   # load_state_dict overwrote it with v3's buffer
    return net.to(dev), info


def all_records(eco=True):
    from model import baselines
    rec = baselines.load_rows()
    if eco:
        rec.update(eco_records())
    return rec


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", action="store_true", help="fold-1 train only, v3's prior")
    ap.add_argument("--v3", default=str(V3))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--eco-cache", default=str(ECO_CACHE))
    ap.add_argument("--passes", type=int, default=PASSES)
    ap.add_argument("--pass-batches", type=int, default=0, help="tests: batches per pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


def wait_for_gpu(pattern="model[.](train_flagship|frozen_head|score_split)", poll_s=60):
    """Never two GPU jobs at once: wait while a split-network step (training, the frozen fit, its scoring) runs."""
    import subprocess
    while subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0:
        print(f"waiting: a {pattern} run is using the GPU", flush=True)
        time.sleep(poll_s)


def main(argv=None, records=None):
    a = parse(argv)
    if a.device != "cpu":
        wait_for_gpu()
    out = paths.refuse_foreign_output(a.out)
    if (out / "last.pt").exists():
        raise SystemExit(f"{out} already has a run")
    out.mkdir(parents=True, exist_ok=True)
    joint = Joint(a.cache, a.eco_cache, with_eco=True)        # always built: NB comes from the combined set
    records = records or all_records()
    combined_train = joint.recordings("train")
    v3_train = joint._a.recordings("train")
    nb = a.pass_batches or math.ceil(joint.windows("train") / (W * tf.BATCH_GROUPS))
    train_recs = v3_train if a.control else combined_train
    data = joint
    dev = torch.device(a.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    model, v3info = load_v3(a.v3, dev=dev)
    species = v3info["species"]["species"]
    prior = np.asarray(v3info["prior"]) if a.control else combined_prior(species, train_recs, records)
    set_prior(model, prior)
    sp_i = {s: i for i, s in enumerate(species)}
    missing = sorted({records[k]["species"] for k in train_recs} - set(sp_i))
    if missing:
        raise SystemExit(f"train species v3 does not name: {missing[:5]}")
    rec_sp = torch.tensor([sp_i[records[k]["species"]] for k in train_recs])
    rec_y = torch.tensor([float(records[k]["y"]) if records[k]["y"] is not None else float("nan")
                          for k in train_recs], dtype=torch.float32)
    model.train()
    ema = tf.EMA(model)
    opt = torch.optim.AdamW(model.param_groups(tf.LR_RESNET * LR_SCALE, tf.LR_REST * LR_SCALE, tf.WD))
    settings = {"control": a.control, "passes": a.passes, "pass_batches": nb, "batch_groups": tf.BATCH_GROUPS,
                "lr": [tf.LR_RESNET * LR_SCALE, tf.LR_REST * LR_SCALE], "wd": tf.WD, "stage": STAGE,
                "draws": "recording", "seed": a.seed, "ema": tf.EMA_DECAY, "warmup_pass": tf.WARMUP_PASS,
                "lr_floor": tf.LR_FLOOR, "bn_windows": tf.BN_WINDOWS}
    info = {**v3info, "model": "flagship_v3_eco_finetune", "settings": settings, "prior": list(map(float, prior)),
            "from": str(a.v3), "cache": str(Path(a.cache).resolve()), "eco_cache": str(Path(a.eco_cache).resolve()),
            "train_recordings": len(train_recs),
            "train_labelled": int(torch.isfinite(rec_y).sum()),
            "fingerprints": {**v3info["fingerprints"], "code_sha": tf._sha((ROOT / "model" / "finetune_eco.py")
                                                                            .read_bytes()),
                             "eco_meta_sha": tf._sha((Path(a.eco_cache) / "meta.json").read_bytes()),
                             "eco_index_sha": tf._sha((Path(a.eco_cache) / "index.csv").read_bytes())},
            "device": str(dev)}
    (out / "run.json").write_text(json.dumps({k: v for k, v in info.items() if k not in ("species", "prior")},
                                             indent=1))
    print(json.dumps(settings), f"train recordings {len(train_recs)}, labelled {info['train_labelled']}", flush=True)
    ds = TrainGroups(data)
    persons = {k: records[k]["person"] for k in train_recs}
    total, warm = a.passes * nb, max(1, round(tf.WARMUP_PASS * nb))
    for pas in range(a.passes):
        sampler = GroupBatches(data.rec_rows, train_recs, {k: records[k]["species"] for k in train_recs}, nb,
                               tf.BATCH_GROUPS, "recording", a.seed, STAGE, pas, persons=persons)
        dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, prefetch_factor=4 if a.workers else None,
                        multiprocessing_context="spawn" if a.workers else None)
        sums, n, t0 = {}, 0, time.perf_counter()
        for b, (spec, env, mask, cont, eo, off, ri, _) in enumerate(dl):
            f = cosine_factor(pas * nb + b, total, warm, tf.LR_FLOOR)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            spec, env, mask, cont, eo, off = (x.to(dev) for x in (spec, env, mask, cont, eo, off))
            o = model(spec, env, mask, cont, eo, rhythm_off=off)
            loss, parts = masked_stage_loss(model, o, rec_y[ri].to(dev), rec_sp[ri].to(dev))
            if not math.isfinite(loss.item()):
                raise SystemExit(f"pass {pas} batch {b}: non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema.update(model)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v.item())
            n += 1
        log = {"pass": pas, "batches": n, "lr_last": opt.param_groups[0]["lr"],
               **{k: v / max(n, 1) for k, v in sums.items()}, "seconds": time.perf_counter() - t0}
        with open(out / "history.jsonl", "a") as fh:
            fh.write(json.dumps(log) + "\n")
        print(json.dumps(log), flush=True)
    tf.save_atomic({"model": model.state_dict(), "ema": ema.model.state_dict(), "info": info, "pass": a.passes - 1},
                   out / "last.pt")
    print("done", flush=True)
    return "done"


if __name__ == "__main__":
    main()
