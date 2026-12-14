"""Train flagship CNN v3 (model/flagship.py) on the v3 cache. Train and val only; this script never scores test.

    uv run --offline python -m model.train_flagship --out data/.cache/flagship/v3_s0 [--resume | --smoke]

Three stages in one network, PASSES passes each:
1. species: CE(logits + log prior, label smoothing SMOOTH), DRAWS[1] draws;
2. known species: p = one-hot(true); L1(T) + ADJ_W L1(adj_true, y - A0[true]) + CE_W[2] CE + PEN penalty;
3. joint: L1(T(p_pred)) + L1(T(p_true)) + ADJ_W L1(adj_true, y - A0[true]) + CE_W[3] CE + PEN penalty.
A draw is a group of up to W consecutive song windows of one recording; a pass holds the cache's train window count.
Per stage a warmup of WARMUP_PASS pass, then cosine to LR_FLOOR; EMA weights; a stage with 0 passes is skipped.

Options, each off by default so a run without it trains as before:
--task naming: CE only in every stage; temperature: stage 2's true-species terms, no CE, in every stage. Nothing
  else changes (draws, schedule, restarts, EMA, seed).
--eco-cache, --extra-cache NAME=PATH (contract: model.finetune_eco): add the cache's "train" part only; a run that
  trains temperature draws only its rows with a temperature, lossy ones only under --temp-lossy. Species list,
  families and bases always come from fold-1 train.
--temp-lossy (notes/DECISIONS.md R22): a run that trains temperature also draws the lossy extra-cache rows that
  carry a temperature; rows without one stay out. A naming run draws the same rows with or without it.
--exclude-ids FILE: prior, pass length, BatchNorm windows and bases leave the listed recordings out; a list that
  would empty a species stops the run. The prior and pass length always cover exactly the recordings drawn.
--init-from PATH (notes/DECISIONS.md R16): copy the parameters, never the buffers, of another run's passes/pNN.pt
  ("ema"); that run must have this run's species table. Fresh AdamW, EMA from the loaded weights.
--schedule single: one warmup and one cosine over all passes; stages and draws unchanged.
--lr-plateau: in the final stage the rate holds after warmup and is cut by PLATEAU_CUT (at most PLATEAU_MAX_CUTS
  times) when the half-A measure's trailing mean gains under MIN_DELTA for PLATEAU_PATIENCE passes; state in ckpt.pt.
--pairs N: N warm/cool twin pairs per batch in stages 2 and 3 (flagship.warm_group, coefficients from --thermal),
  loss thermal_loss, from their own stream.
--group-readings FAMILIES (notes/DECISIONS.md R17): routing in flagship's module docstring; the families go in
  run.json's settings, from which load_for_scoring and finetune_eco.load_v3 rebuild the network.
--noise-mix PATH: model.noise_mix, from each item's own stream.
--cell-pairs N, --cell-labels NAME=DIR, --cell-w X: N pairs per batch in stages 2 and 3, each two recordings of one
  cell (cell_table) labelled by DIR's records.csv, from their own stream; adds X x --temp-w x cell_loss. A pair row
  takes no other loss term and no part in the prior, the pass length, the bases or the BatchNorm windows.

Per pass with the val read: passes/pNN.pt (EMA weights with the BatchNorm statistics evaluated; load as they are)
and passes/pNN_val.npz (ids, species, person, y, T, logits without the prior, log_prior, species_list), written
atomically with their sha256 in history.jsonl; --resume refuses a missing or changed file. A non-finite loss stops
the run ("diverged"), and so does a pass-mean temperature L1 over U2_RISE x the stage's lowest earlier one
("unstable"). ckpt.pt every CKPT_EVERY batches and at each pass end; draws come from (seed, stage, pass, batch), so
--resume repeats the run exactly, and refuses if the code, the cache or a setting changed. The val read only
monitors: nothing is chosen on it.

Writes to --out: run.json, history.jsonl, ckpt.pt, last.pt, and passes/ with the val read.
"""
import argparse
import copy
import hashlib
import io
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import metrics, paths
from model.flagship import (CACHE, PRETRAINED, W, Cache, Flagship, GroupBatches, TrainGroups, _loader, bn_groups,
                            cosine_factor, group_mask, recompute_bn,
                            eval_groups, group_rows, n_params)
from model.train import species_table

ROOT = Path(__file__).resolve().parents[1]
CODE = ("model/flagship.py", "model/train_flagship.py", "model/cnn.py", "model/thermal.py", "model/stretch.py",
        "model/finetune_eco.py", "model/paths.py")
PASSES = (4, 4, 10)
BATCH_GROUPS = 8
LR_RESNET, LR_REST, WD = 1e-4, 1e-3, 1e-4
WARMUP_PASS, LR_FLOOR = 0.25, 0.01
SMOOTH, ADJ_W, PEN = 0.1, 0.5, 1e-3
CE_W = {1: 1.0, 2: 0.3, 3: 1.0}
DRAWS = {1: "tempered", 2: "recording", 3: "recording"}
EMA_DECAY = 0.999
BN_WINDOWS = 2_000
CKPT_EVERY = 200
SMOKE_BATCHES, SMOKE_WARMUP = 200, 20
U2_RISE = 1.5
LOSS_KEYS = ("loss", "temp_l1", "temp_true_l1", "adj_l1", "ce", "penalty", "thermal", "thermal_gap", "ce_twin",
             "cell_l1")
THERMAL_W, TWIN_CE_W = 1.0, 0.0
THERMAL_BAND = (0.5, 1.5)               # x the implied warm - cool gap
CELL_ROWS, CELL_SPAN = 2, 2.0           # a cell: this many labelled recordings or more, spanning this many degC
TASKS = ("both", "naming", "temperature")
SCHEDULES = ("stages", "single")
POVEDA = "Poveda"                       # val's largest recordist: every name holding it counts as one recordist
HALF_SEED = 0                           # half A of val's recordists, the same for every run
PLATEAU_SMOOTH, PLATEAU_PATIENCE, PLATEAU_CUT, PLATEAU_MAX_CUTS = 3, 2, 0.3, 2
MIN_DELTA = {"temperature": 0.02, "naming": 0.005}     # °C; 0.5 point of top-1 as a fraction


def stage_loss(model, out, stage, y, sp, task="both", temp_w=1.0):
    """(loss, parts) of one stage; parts a stage does not use are absent. task and temp_w as --task and --temp-w."""
    ce = F.cross_entropy(out["logits"] + model.log_prior, sp, label_smoothing=SMOOTH)
    if task == "naming" or (stage == 1 and task == "both"):
        return ce, {"loss": ce, "ce": ce}
    true_l1 = (model.temperature(F.one_hot(sp, model.A.shape[0]).to(out["r"].dtype), out["r"]) - y).abs().mean()
    adj_l1 = (model.adjustment(sp, out["r"]) - (y - model.A0[sp])).abs().mean()
    pen = model.penalty()
    if task == "temperature":               # every stage; CE is logged, never trained on
        loss = temp_w * (true_l1 + ADJ_W * adj_l1) + PEN * pen
        return loss, {"loss": loss, "temp_l1": true_l1, "adj_l1": adj_l1, "ce": ce.detach(), "penalty": pen}
    if stage == 2:                          # true species fed in: the temperature L1 is the true-species one
        loss = temp_w * (true_l1 + ADJ_W * adj_l1) + CE_W[stage] * ce + PEN * pen
        return loss, {"loss": loss, "temp_l1": true_l1, "adj_l1": adj_l1, "ce": ce, "penalty": pen}
    temp_l1 = (model.temperature(model.posterior(out["logits"]), out["r"]) - y).abs().mean()
    loss = temp_w * (temp_l1 + true_l1 + ADJ_W * adj_l1) + CE_W[stage] * ce + PEN * pen
    return loss, {"loss": loss, "temp_l1": temp_l1, "temp_true_l1": true_l1, "adj_l1": adj_l1, "ce": ce,
                  "penalty": pen}


def thermal_loss(model, out, sp, dt, ce_w):
    """Twins in (warm, cool) order, dt_w > 0 > dt_c: a penalty outside THERMAL_BAND x (dt_w - dt_c) on their
    true-species temperature gap, plus ce_w x CE naming the twins."""
    t = model.temperature(F.one_hot(sp, model.A.shape[0]).to(out["r"].dtype), out["r"])
    gap, want = t[0::2] - t[1::2], dt[0::2] - dt[1::2]
    band = (F.relu(THERMAL_BAND[0] * want - gap) + F.relu(gap - THERMAL_BAND[1] * want)).mean()
    ce = F.cross_entropy(out["logits"] + model.log_prior, sp, label_smoothing=SMOOTH)
    loss = THERMAL_W * band + TWIN_CE_W * ce_w * ce
    return loss, {"thermal": band, "thermal_gap": (gap / want).mean(), "ce_twin": ce}


def cell_loss(model, out, sp, y):
    """Rows in (a, b) order, two recordings of one cell: L1 between the gap of their true-species adjustments and
    the gap of their labels. The species base cancels in the gap."""
    adj = model.adjustment(sp, out["r"])
    return ((adj[0::2] - adj[1::2]) - (y[0::2] - y[1::2])).abs().mean()


def cell_table(cache, records, train_recs, labels, exclude=()):
    """(cells, recording -> label) from the --cell-labels folders. A cell: one person (after link_units) and one
    species with CELL_ROWS or more labelled recordings spanning CELL_SPAN degC or more, one of them at least outside
    train_recs; cells and their recordings in sorted order. Stops on a labelled row that is not a train row of its
    cache with the run's own species and unit."""
    from model import finetune_eco as fe
    y, by = {}, {}
    for name, root in labels:
        for k, r in fe.extra_records(root, name).items():
            if not math.isfinite(r["y"]) or k in exclude:
                continue
            own = cache.extra_records.get(k, {})
            if r["part"] != "train" or cache.part.get(k) != "train" \
                    or any(r[f] != own.get(f) for f in ("cache", "part", "species", "person")):
                raise SystemExit(f"--cell-labels {name}: {k} is no train row of that cache with this species and unit")
            y[k] = r["y"]
            by.setdefault((records[k]["person"], r["species"]), []).append(k)
    drawn = set(train_recs)
    return [sorted(v) for _, v in sorted(by.items()) if len(v) >= CELL_ROWS and not set(v) <= drawn
            and max(y[k] for k in v) - min(y[k] for k in v) >= CELL_SPAN], y


class CellBatches(GroupBatches):
    """GroupBatches whose batches end with n_pairs pairs: a cell uniformly, then two distinct recordings of it, each
    an ordinary item (rows, seed, True, index past `recs`), from a stream of their own keyed (seed, stage, pass, 2).
    cells: lists of (recording, index)."""

    def __init__(self, *args, cells, n_pairs, **kw):
        super().__init__(*args, **kw)
        self.cells, self.n_pairs = cells, n_pairs

    def batches(self):
        rng = np.random.default_rng((*self.key, 2))
        for out in super().batches():
            for _ in range(self.n_pairs):
                cell = self.cells[int(rng.integers(0, len(self.cells)))]
                for j in rng.choice(len(cell), 2, replace=False):
                    k, i = cell[j]
                    out.append((tuple(group_rows(self.rec_rows[k], rng)), int(rng.integers(0, 2 ** 62)), True, i))
            yield out


class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(p.detach(), 1 - self.decay)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


@torch.no_grad()
def predict(model, cache, recs, dev, batch_groups=BATCH_GROUPS, workers=0, p_of=None):
    """Recording-level predictions in eval mode: logits and T averaged over eval_groups; T from the model's
    posterior, or p_of(recording) if given."""
    groups, owner = [], []
    for k in recs:
        for g in eval_groups(cache.rec_rows[k]):
            groups.append(g)
            owner.append(k)
    logits, temps, j = {}, {}, 0
    for spec, env, mask, cont, eo, _ in _loader(cache, groups, batch_groups, workers):
        out = model(spec.to(dev), env.to(dev), mask.to(dev), cont.to(dev), eo.to(dev))
        ks = owner[j:j + len(mask)]
        j += len(mask)
        if p_of is None:
            p = model.posterior(out["logits"])
        else:
            p = torch.stack([torch.as_tensor(p_of(k), dtype=torch.float32) for k in ks]).to(dev)
        t = model.temperature(p, out["r"]).cpu().numpy()
        for k, lg, tt in zip(ks, out["logits"].cpu().numpy(), t):
            logits.setdefault(k, []).append(lg)
            temps.setdefault(k, []).append(float(tt))
    return {k: {"logits": np.mean(logits[k], axis=0), "T": float(np.mean(temps[k]))} for k in recs}


def val_read(ema_model, cache, train_recs, val_recs, records, species, dev, workers, bn_windows, seed):
    m = copy.deepcopy(ema_model)
    recompute_bn(m, cache, bn_groups(cache, train_recs, bn_windows, seed), dev, workers=workers)
    pred = predict(m, cache, val_recs, dev, workers=workers)
    rows = [dict(records[k], pred=pred[k]["T"]) for k in val_recs]
    top1 = float(np.mean([species[int(np.argmax(pred[k]["logits"]))] == records[k]["species"] for k in val_recs]))
    return {"val_mae": metrics.mae(rows, "pred"), "val_species_mae": metrics.balanced_mae(rows, "pred", "species"),
            "val_top1": top1}, m, pred


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def code_sha():
    return _sha(b"".join((ROOT / p).read_bytes() for p in CODE))


def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_atomic(data, path):
    """Write bytes through a temporary file and os.replace; returns their sha256."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return _sha(data)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recordist(person):
    return POVEDA if POVEDA in person else person


def half_a(persons, seed=HALF_SEED):
    """A fixed, seeded half of the recordists among persons (Poveda as one): sorted, permuted, the first half."""
    units = sorted({recordist(p) for p in persons})
    perm = np.random.default_rng(seed).permutation(len(units))
    return sorted(units[i] for i in perm[:len(units) // 2])


def val_arrays(pred, val_recs, records, species, log_prior):
    """The per-recording val predictions saved at each pass (passes/pNN_val.npz)."""
    return {"ids": np.array(val_recs), "species": np.array([records[k]["species"] for k in val_recs]),
            "person": np.array([records[k]["person"] for k in val_recs]),
            "y": np.array([float(records[k]["y"]) for k in val_recs]),
            "T": np.array([pred[k]["T"] for k in val_recs]),
            "logits": np.stack([pred[k]["logits"] for k in val_recs]).astype(np.float32),
            "log_prior": np.asarray(log_prior, np.float32), "species_list": np.array(species)}


def correct(arr):
    """Per recording: does the argmax of logits + log prior (the scorer's ranking) name the true species?"""
    names = np.asarray(arr["species_list"])
    return names[np.argmax(arr["logits"] + arr["log_prior"], axis=1)] == np.asarray(arr["species"])


def _balanced(values, keys):
    keys = np.asarray(keys)
    return float(np.mean([values[keys == k].mean() for k in np.unique(keys)]))


def recordist_score(arr, kind, keep=None):
    """Recordist-balanced error (kind temperature) or top-1 (naming) over the recordists in keep (all if None)."""
    v = np.abs(arr["T"] - arr["y"]) if kind == "temperature" else correct(arr).astype(float)
    units = np.array([recordist(p) for p in arr["person"]])
    if keep is not None:
        m = np.isin(units, list(keep))
        v, units = v[m], units[m]
    return _balanced(v, units)


def save_pass(out, g, model, arrays, stage, pas):
    """Write passes/pNN.pt (evaluated weights, no run info) and passes/pNN_val.npz atomically; returns their
    history.jsonl fields."""
    d = out / "passes"
    d.mkdir(exist_ok=True)
    buf = io.BytesIO()
    torch.save({"ema": model.state_dict(), "stage": stage, "pass": pas, "bn": "recomputed"}, buf)
    log = {"pass_index": g, "pass_file": f"passes/p{g:02d}.pt"}
    log["pass_sha"] = write_atomic(buf.getvalue(), out / log["pass_file"])
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    log["val_file"] = f"passes/p{g:02d}_val.npz"
    log["val_sha"] = write_atomic(buf.getvalue(), out / log["val_file"])
    return log


def verify_passes(out, hist):
    """Every pass file named in history.jsonl must exist and match its recorded sha256."""
    for h in hist:
        for f, s in (("pass_file", "pass_sha"), ("val_file", "val_sha")):
            if f in h and (not (out / h[f]).exists() or file_sha(out / h[f]) != h[s]):
                raise SystemExit(f"{out / h[f]} is missing or does not match the sha256 in history.jsonl; "
                                 "refusing to resume")


def init_from(model, path, table):
    """Copy the parameters of a passes/pNN.pt into model, never a buffer; returns the file's sha256. Stops unless
    the file's run.json (two folders up) has this run's species table (species, families, fam_of_species, base) and
    the file holds every parameter but the group readings."""
    path = Path(path)
    run = path.parent.parent / "run.json"
    if not run.exists():
        raise SystemExit(f"--init-from: {run} is missing")
    theirs, ours = json.loads(run.read_text())["species"], json.loads(json.dumps(table))
    differ = [k for k in ("species", "families", "fam_of_species", "base") if theirs.get(k) != ours[k]]
    if differ:
        raise SystemExit(f"--init-from: {run} has another species table ({', '.join(differ)} differ)")
    sd = torch.load(path, map_location="cpu", weights_only=False)["ema"]
    own = dict(model.named_parameters())
    missing = [n for n in own if n not in sd and not n.startswith("r_group.")]
    unknown = [n for n in sd if n not in model.state_dict()]
    if missing or unknown:
        raise SystemExit(f"--init-from: {path} does not fit this network (missing {missing[:3]}, unknown {unknown[:3]})")
    with torch.no_grad():
        for n, p in own.items():
            if n in sd:
                p.copy_(sd[n])
    return file_sha(path)


def plateau_step(pl, value, kind):
    """One pass end of --lr-plateau; pl: {"hist", "best", "bad", "cuts"}, value: the half-A measure. Returns the
    trailing mean in value's units."""
    sign = 1.0 if kind == "temperature" else -1.0
    pl["hist"].append(sign * value)
    m = float(np.mean(pl["hist"][-PLATEAU_SMOOTH:]))
    if pl["best"] is None or m <= pl["best"] - MIN_DELTA[kind]:
        pl["best"], pl["bad"] = m, 0
    else:
        pl["bad"] += 1
        if pl["bad"] >= PLATEAU_PATIENCE and pl["cuts"] < PLATEAU_MAX_CUTS:
            pl["cuts"], pl["bad"] = pl["cuts"] + 1, 0
    return sign * m


def final_stage(passes):
    return max(s for s in (1, 2, 3) if passes[s - 1] > 0)


def lr_factor(schedule, passes, stage, pas, b, nb, plateau_cuts=None):
    """Learning-rate factor of batch b of pass pas of a stage under `schedule`; plateau_cuts (with --lr-plateau):
    PLATEAU_CUT ** cuts in the final stage after warmup."""
    warm = max(1, round(WARMUP_PASS * nb))
    if schedule == "single":
        return cosine_factor(sum(passes[:stage - 1]) * nb + pas * nb + b, sum(passes) * nb, warm, LR_FLOOR)
    if plateau_cuts is not None and stage == final_stage(passes) and pas * nb + b >= warm:
        return PLATEAU_CUT ** plateau_cuts
    return cosine_factor(pas * nb + b, passes[stage - 1] * nb, warm, LR_FLOOR)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run folder, e.g. data/.cache/flagship/v3_s0")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--passes", default=",".join(map(str, PASSES)), help="P1,P2,P3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-groups", type=int, default=BATCH_GROUPS)
    ap.add_argument("--pass-batches", type=int, default=0, help="tests: batches per pass (default from the cache)")
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    ap.add_argument("--bn-windows", type=int, default=BN_WINDOWS)
    ap.add_argument("--no-val", action="store_true", help="skip the per-pass val read")
    ap.add_argument("--pretrained", default=str(PRETRAINED), help="'none' for a random ResNet (tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default=None, help="default: mps if available, else cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_BATCHES} batches of stage 3; speed and memory")
    ap.add_argument("--stop-after", type=int, default=0, help="tests: stop (as a crash would) after n batches")
    ap.add_argument("--draws", choices=("recording", "recordist"), default="recording", help="stages 2 and 3")
    ap.add_argument("--wd", type=float, default=WD)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--group-readings", default=None, metavar="FAMILIES",
                    help="comma-separated families whose classes get their own readings (see the docstring)")
    ap.add_argument("--process-p", type=float, default=0.0, help="share of ordinary train items processed like a twin")
    ap.add_argument("--pairs", type=int, default=0, help="warm/cool twin pairs per batch in stages 2 and 3")
    ap.add_argument("--thermal", default=str(CACHE / "thermal.json"), help="model.thermal output (with --pairs)")
    ap.add_argument("--task", choices=TASKS, default="both", help="switch one task's loss off (see the docstring)")
    ap.add_argument("--eco-cache", default=None,
                    help="naming task only: also train on this ECOSoundSet cache's train part (finetune_eco.Joint)")
    ap.add_argument("--extra-cache", action="append", default=[], metavar="NAME=PATH",
                    help="also train on this extra cache's train part (repeatable; see the docstring)")
    ap.add_argument("--exclude-ids", default=None, help="file of recording ids left out of training, one per line")
    ap.add_argument("--temp-lossy", action="store_true",
                    help="a temperature run also draws lossy extra-cache rows that carry a temperature")
    ap.add_argument("--cell-pairs", type=int, default=0, help="pairs of one cell per batch in stages 2 and 3")
    ap.add_argument("--cell-labels", action="append", default=[], metavar="NAME=DIR",
                    help="folder whose records.csv labels the cell rows of extra cache NAME (repeatable)")
    ap.add_argument("--cell-w", type=float, default=0.0, help="weight of the cell-pair loss; 0 leaves it off")
    ap.add_argument("--schedule", choices=SCHEDULES, default="stages", help="see the docstring")
    ap.add_argument("--draws-all-tempered", action="store_true", help="species-tempered draws in every stage")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="both parameter groups' learning rates times X")
    ap.add_argument("--temp-w", type=float, default=1.0, help="the temperature loss terms times X")
    ap.add_argument("--lr-plateau", action="store_true", help="final stage: hold, cut on a half-A plateau")
    ap.add_argument("--noise-mix", default=None, metavar="PATH",
                    help="D9 noise mixing from this donor folder or donors.npz (model.noise_mix); off by default")
    ap.add_argument("--init-from", default=None, metavar="PATH",
                    help="start from the parameters of another run's passes/pNN.pt (see the docstring)")
    a = ap.parse_args(argv)
    if a.draws_all_tempered and a.draws != "recording":
        ap.error("--draws-all-tempered replaces --draws")
    if a.task != "both" and (a.pairs or a.process_p):
        ap.error("--task runs take no twins")
    if a.eco_cache and a.task != "naming":
        ap.error("--eco-cache is for --task naming only (most ECO recordings have no temperature)")
    if a.group_readings and a.task == "naming":
        ap.error("--group-readings needs a task that trains temperature")
    if any("=" not in x or not all(x.split("=", 1)) for x in a.extra_cache):
        ap.error("--extra-cache takes NAME=PATH")
    a.extra_cache = [tuple(x.split("=", 1)) for x in a.extra_cache]
    if any("=" not in x or not all(x.split("=", 1)) for x in a.cell_labels):
        ap.error("--cell-labels takes NAME=DIR")
    a.cell_labels = [tuple(x.split("=", 1)) for x in a.cell_labels]
    on, named = (a.cell_pairs > 0, bool(a.cell_labels), a.cell_w > 0), [name for name, _ in a.cell_labels]
    if any(on) != all(on) or a.cell_pairs < 0 or a.cell_w < 0:
        ap.error("--cell-pairs, --cell-labels and --cell-w go together")
    if a.cell_pairs and (a.task == "naming" or a.pairs or a.process_p):
        ap.error("--cell-pairs takes no naming run and no twins")
    if len(set(named)) != len(named) or set(named) - {name for name, _ in a.extra_cache}:
        ap.error("--cell-labels names extra caches of the run, each once")
    a.passes = tuple(int(x) for x in a.passes.split(","))
    if len(a.passes) != 3:
        ap.error("--passes takes three numbers")
    if a.smoke:
        a.passes, a.pass_batches, a.no_val = (0, 0, 1), a.pass_batches or SMOKE_BATCHES, True
    if a.lr_plateau and (a.no_val or a.schedule != "stages"):
        ap.error("--lr-plateau needs the val read and the stages schedule")
    return a


def main(argv=None, records=None):
    a = parse(argv)
    out = paths.refuse_foreign_output(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resuming = a.resume and (out / "ckpt.pt").exists()
    if (out / "ckpt.pt").exists() and not a.resume:
        raise SystemExit(f"{out} already has a run; pass --resume or remove it")
    cache = Cache(a.cache)
    if records is None:
        from model import baselines
        records = baselines.load_rows()
        if a.eco_cache:
            from model.finetune_eco import eco_records
            records.update(eco_records())
    from model import finetune_eco as fe    # imported here: finetune_eco imports this module
    v3_train, v3_val = cache.recordings("train"), cache.recordings("val")
    if a.eco_cache or a.extra_cache:        # one view; held parts ("eco_test", "inat_dev") are never drawn
        cache = fe.Joint(cache, a.eco_cache, with_eco=bool(a.eco_cache), extras=a.extra_cache)
        clash = sorted(set(records) & set(cache.extra_records))
        if clash:
            raise SystemExit(f"refused: the extra caches carry {len(clash)} recordings that already have a record, "
                             f"e.g. {clash[:3]}")
        if a.extra_cache:                   # no extra recording by a val, test or ECO-test recordist
            fe.check_held_units(cache, records)
        records = {**records, **cache.extra_records}
    linked = None
    if a.extra_cache:                       # no dev unit is a train recordist; one person is one draw unit
        records, linked = fe.link_units(cache, records)
        print(f"extra units that are fold-1 or ECO train recordists: {linked['units']} units, "
              f"{linked['recordings']} recordings drawn as those recordists", flush=True)
    excluded = fe.read_ids(a.exclude_ids) if a.exclude_ids else []
    train_recs, left = fe.train_recordings(cache, a.task, excluded, a.temp_lossy)
    val_recs = cache.recordings("val")
    for name, c in left["by_cache"].items():
        print(f"extra cache {name}: {c['used']} recordings used, {c['no_temperature']} left out for no "
              f"temperature, {c['lossy']} left out as lossy, {c['excluded']} excluded", flush=True)
    empty = [name for name, c in left["by_cache"].items() if not c["used"]]
    if empty and a.task in fe.TEMPERATURE_TASKS:
        raise SystemExit(f"extra cache {empty[0]} contributes no recording to a --task {a.task} run: it draws "
                         f"only {'' if a.temp_lossy else 'lossless '}recordings with a temperature")
    fe.check_train(cache, train_recs, records)
    if val_recs != v3_val:
        raise SystemExit("the val part must be fold-1 val alone")
    if excluded:
        print(f"exclusion list: {len(excluded)} ids, {len(left['excluded'])} left out of training, "
              f"{len(excluded) - len(left['excluded'])} ignored (not training recordings)", flush=True)
        if not left["excluded"]:
            raise SystemExit(f"{a.exclude_ids} names no training recording")
    y = {k: float(records[k]["y"]) for k in train_recs + val_recs}
    table = species_table([records[k] for k in v3_train], {k: float(records[k]["y"]) for k in v3_train})
    species = table["species"]
    if left["excluded"]:                    # bases without the excluded labels; the species list must survive
        kept = [k for k in v3_train if k not in set(left["excluded"])]
        table = species_table([records[k] for k in kept], {k: y[k] for k in kept})
        if table["species"] != species:
            raise SystemExit(f"the exclusion list empties {sorted(set(species) - set(table['species']))[:5]}")
    sp_i = {s: i for i, s in enumerate(species)}
    missing = sorted({r["species"] for r in getattr(cache, "extra_records", {}).values()} - set(sp_i))
    if missing:                             # train and dev rows alike, whether or not this run draws them
        raise SystemExit(f"extra cache rows name species outside fold-1 train's list: {missing[:5]}")
    missing = sorted({records[k]["species"] for k in train_recs} - set(sp_i))
    if missing:
        raise SystemExit(f"train species outside fold-1 train's list: {missing[:5]}")
    family = {s: table["families"][f] for s, f in zip(species, table["fam_of_species"])}
    for k in getattr(cache, "extra_records", {}):       # an extra cache's records carry no family column
        records[k].setdefault("family", family.get(records[k]["species"], ""))
    counts = np.bincount([sp_i[records[k]["species"]] for k in train_recs], minlength=len(species))
    prior = (counts / counts.sum()).tolist()
    rec_sp = torch.tensor([sp_i[records[k]["species"]] for k in train_recs])
    rec_y = torch.tensor([y[k] for k in train_recs], dtype=torch.float32)
    if a.task != "naming" and not torch.isfinite(rec_y).all():
        raise SystemExit("a training recording has no temperature; this task needs one for every draw")
    cells = None
    if a.cell_pairs:                        # pair rows sit past the train list in rec_sp and rec_y, nowhere else
        cells, cell_y = cell_table(cache, records, train_recs, a.cell_labels, set(excluded))
        if not cells:
            raise SystemExit("--cell-labels: no cell meets the rule")
        pair_recs = sorted({k for c in cells for k in c})
        at = {k: len(train_recs) + j for j, k in enumerate(pair_recs)}
        rec_sp = torch.cat([rec_sp, torch.tensor([sp_i[records[k]["species"]] for k in pair_recs])])
        rec_y = torch.cat([rec_y, torch.tensor([cell_y[k] for k in pair_recs], dtype=torch.float32)])
        cell_counts = {"cells": len(cells), "recordings": len(pair_recs),
                       "persons": len({records[c[0]]["person"] for c in cells}),
                       "in_train_list": len(set(pair_recs) & set(train_recs))}
        print(f"cell pairs: {json.dumps(cell_counts)}", flush=True)
        cells = [[(k, at[k]) for k in c] for c in cells]
    n_train_windows = sum(len(cache.rec_rows[k]) for k in train_recs)
    nb = a.pass_batches or math.ceil(n_train_windows / (W * a.batch_groups))

    dev = torch.device(a.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    pretrained = None if a.pretrained == "none" else a.pretrained
    families = a.group_readings and a.group_readings.split(",")
    group = group_mask(table, families) if families else None
    model = Flagship(table["fam_of_species"], table["base"], prior, pretrained=pretrained, dropout=a.dropout,
                     group=group).to(dev)
    ema = EMA(model)
    opt = torch.optim.AdamW(model.param_groups(LR_RESNET * a.lr_scale, LR_REST * a.lr_scale, a.wd))
    warm_b, carrier, warm_table = None, 0.0, None
    if a.pairs:
        from model import thermal
        warm_b, carrier, warm_table = thermal.warm_coefficients(json.loads(Path(a.thermal).read_text()), records,
                                                                 train_recs)
    init_sha = None
    if a.init_from:
        init_sha = init_from(model, a.init_from, table)
        ema = EMA(model)
    persons = {k: records[k]["person"] for k in train_recs}
    kind = "naming" if a.task == "naming" else "temperature"
    half = half_a([records[k]["person"] for k in val_recs])

    settings = {"passes": list(a.passes), "batch_groups": a.batch_groups, "pass_batches": nb, "seed": a.seed,
                "ckpt_every": a.ckpt_every, "bn_windows": a.bn_windows, "val": not a.no_val, "smoke": a.smoke,
                "pretrained": pretrained and _sha(Path(pretrained).read_bytes()),
                "lr": [LR_RESNET, LR_REST], "wd": a.wd, "dropout": a.dropout,
                "draws_23": a.draws, "pairs": a.pairs, "process_p": a.process_p, "warm_table": warm_table, "carrier": carrier,
                "thermal_w": THERMAL_W, "twin_ce_w": TWIN_CE_W, "thermal_band": THERMAL_BAND, "warmup_pass": WARMUP_PASS, "lr_floor": LR_FLOOR,
                "smooth": SMOOTH, "adj_w": ADJ_W, "ce_w": CE_W, "penalty": PEN, "ema": EMA_DECAY,
                "schedule": a.schedule, "draws_all_tempered": a.draws_all_tempered, "lr_scale": a.lr_scale,
                "temp_w": a.temp_w, "lr_plateau": a.lr_plateau and {
                    "smooth": PLATEAU_SMOOTH, "patience": PLATEAU_PATIENCE, "cut": PLATEAU_CUT,
                    "max_cuts": PLATEAU_MAX_CUTS, "min_delta": MIN_DELTA[kind], "measure": f"recordist_{kind}"},
                "half_seed": HALF_SEED, "half_a": half}
    if a.task != "both":                    # v3's settings stay byte-identical
        settings["task"] = a.task
    if group is not None:
        settings["group_readings"] = families
        print(f"group readings: {sum(group)} of {len(group)} classes ({', '.join(families)})", flush=True)
    if a.eco_cache:
        settings["eco"] = True
    if a.extra_cache:
        settings["extra"] = [name for name, _ in a.extra_cache]
    if a.exclude_ids:
        settings["exclude_sha"] = _sha("\n".join(sorted(excluded)).encode())
    if a.temp_lossy:                        # absent in a run without it: load_net reads a missing key as off
        settings["temp_lossy"] = True
    if a.init_from:
        settings["init_from"] = {"file": str(Path(a.init_from).resolve()), "sha256": init_sha}
    if cells:
        settings.update(cell_pairs=a.cell_pairs, cell_w=a.cell_w, cell_rule={"rows": CELL_ROWS, "span": CELL_SPAN})
    mixer = None
    if a.noise_mix:
        from model import noise_mix
        mixer = noise_mix.NoiseMix(a.noise_mix, train_recs, noise_mix.held_ids(cache), a.seed)
        settings["noise_mix"] = mixer.settings()
        print(f"noise mixing: p {mixer.p}, song level {mixer.level_db} dB, {mixer.n_donors} donor recordings of "
              f"{mixer.n_recordists} recordists", flush=True)
    fp = {"code_sha": code_sha(), "meta_sha": _sha((cache.root / "meta.json").read_bytes()),
          "index_sha": _sha((cache.root / "index.csv").read_bytes()),
          "labels_sha": _sha(json.dumps([[k, y[k], records[k]["species"], records[k]["family"]]
                                         for k in train_recs + val_recs]).encode())}
    if mixer is not None:
        fp["noise_code_sha"] = _sha(b"".join((ROOT / p).read_bytes() for p in noise_mix.CODE))
    info = {"model": "flagship_v3", "cache": str(cache.root.resolve()), "settings": settings, "fingerprints": fp,
            "species": table, "prior": prior, "train_recordings": len(train_recs), "val_recordings": len(val_recs),
            "train_windows": n_train_windows, "val_windows": cache.windows("val"), "params": n_params(model),
            "torch": torch.__version__, "device": str(dev)}
    if a.eco_cache:                         # score_split.load_run reads this key: BatchNorm on the combined train mix
        info["eco_cache"] = str(Path(a.eco_cache).resolve())
        fp["eco_meta_sha"] = _sha((Path(a.eco_cache) / "meta.json").read_bytes())
        fp["eco_index_sha"] = _sha((Path(a.eco_cache) / "index.csv").read_bytes())
    if a.extra_cache:                       # score_split.load_net rebuilds the view from these paths, in this order
        info["extra_caches"] = {name: str(Path(root).resolve()) for name, root in a.extra_cache}
        info["units_linked"] = linked
        info["extra_counts"] = left["by_cache"]
        fp.update(fe.extra_fingerprints(a.extra_cache))
    if cells:
        info["cell_labels"] = {name: str(Path(root).resolve()) for name, root in a.cell_labels}
        info["cell_counts"] = cell_counts
        fp["cell_labels_sha"] = _sha(b"".join(name.encode() + (Path(root) / fe.EXTRA_RECORDS).read_bytes()
                                              for name, root in a.cell_labels))
    if a.exclude_ids:
        info["excluded"] = {"file": str(Path(a.exclude_ids).resolve()), "listed": len(excluded),
                            "removed": left["excluded"]}
    if a.extra_cache or a.exclude_ids:      # load_net checks its rebuilt train list against this
        info["train_ids_sha"] = fe.ids_sha(train_recs)
        info["left_out"] = {k: left[k] for k in ("no_temperature", "lossy")}
    state = {"stage": 1, "pass": 0, "batch": 0, "acc": None, "stage_l1": {}, "status": None}
    if a.lr_plateau:
        state["plateau"] = {"hist": [], "best": None, "bad": 0, "cuts": 0}
    sched = {"stage": 1, "step": 0, "total": None, "warmup": None, "lr_factor": None}
    if resuming:
        old = json.loads((out / "run.json").read_text())
        for k in fp:
            if old["fingerprints"][k] != fp[k]:
                raise SystemExit(f"{k} changed since this run started; start a new run")
        if old["settings"] != json.loads(json.dumps(settings)):
            raise SystemExit("settings changed since this run started; resume with the same ones")
        ck = torch.load(out / "ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        state, sched = ck["state"], ck["sched"]
        # map_location moved the saved RNG states to dev; torch takes them as CPU tensors only
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        if dev.type == "mps" and ck["rng"]["mps"] is not None:
            torch.mps.set_rng_state(ck["rng"]["mps"].cpu())
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        hist = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines() if x.strip()] \
            if (out / "history.jsonl").exists() else []
        (out / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hist[:ck["n_history"]]))
        verify_passes(out, hist[:ck["n_history"]])
        info = old
        if state["status"]:
            raise SystemExit(f"this run is marked {state['status']}")
    else:
        (out / "history.jsonl").unlink(missing_ok=True)
        (out / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("species", "prior")}), flush=True)

    def n_history():
        p = out / "history.jsonl"
        return len(p.read_text().splitlines()) if p.exists() else 0

    def checkpoint(path=out / "ckpt.pt"):
        save_atomic({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                     "state": state, "sched": sched,
                     "rng": {"torch": torch.get_rng_state(),
                             "mps": torch.mps.get_rng_state() if dev.type == "mps" else None,
                             "numpy": np.random.get_state(), "python": random.getstate()},
                     "n_history": n_history()}, path)

    ds = TrainGroups(cache, process_p=a.process_p, noise=mixer)
    done_batches, peak = 0, 0
    smoke_t = None
    model.train()
    for stage in (1, 2, 3):
        P = a.passes[stage - 1]
        for pas in range(P):
            if (stage, pas) < (state["stage"], state["pass"]):
                continue
            start = state["batch"] if (stage, pas) == (state["stage"], state["pass"]) else 0
            state.update(stage=stage, **{"pass": pas}, batch=start)
            if start == 0 or state["acc"] is None:
                state["acc"] = {"sums": {k: 0.0 for k in LOSS_KEYS}, "n": 0, "groups": 0, "correct": 0,
                                "windows": 0, "seconds": 0.0}
            acc = state["acc"]
            mode = "tempered" if a.draws_all_tempered else DRAWS[stage] if stage == 1 else a.draws
            pairs = a.pairs if stage > 1 else 0
            batches, more = GroupBatches, {}
            if cells and stage > 1:
                batches, more = CellBatches, {"cells": cells, "n_pairs": a.cell_pairs}
            sampler = batches(cache.rec_rows, train_recs, {k: records[k]["species"] for k in train_recs},
                              nb, a.batch_groups, mode, a.seed, stage, pas, start=start, persons=persons,
                              pairs=pairs, warm_b=warm_b, carrier=carrier, **more)
            dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, prefetch_factor=4 if a.workers else None,
                            multiprocessing_context="spawn" if a.workers else None)
            t0 = time.perf_counter()
            win0 = acc["windows"]
            for b, (spec, env, mask, cont, eo, off, ri, dt) in enumerate(dl, start):
                f = lr_factor(a.schedule, a.passes, stage, pas, b, nb,
                              state["plateau"]["cuts"] if a.lr_plateau else None)
                sched.update(stage=stage, step=pas * nb + b + 1, total=P * nb, warmup=max(1, round(WARMUP_PASS * nb)),
                             lr_factor=f)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
                spec, env, mask, cont, eo, off = (x.to(dev) for x in (spec, env, mask, cont, eo, off))
                sp_all, y_all = rec_sp[ri].to(dev), rec_y[ri].to(dev)
                out_all = model(spec, env, mask, cont, eo, rhythm_off=off)
                G = a.batch_groups
                out_ = {k: v[:G] for k, v in out_all.items()}
                sp, yy, mask = sp_all[:G], y_all[:G], mask[:G]
                loss, parts = stage_loss(model, out_, stage, yy, sp, a.task, a.temp_w)
                if len(ri) > G and cells:      # pair rows: the cell loss and no other term
                    cl = cell_loss(model, {k: v[G:] for k, v in out_all.items()}, sp_all[G:], y_all[G:])
                    loss = loss + a.cell_w * a.temp_w * cl
                    parts = {**parts, "cell_l1": cl, "loss": loss}
                elif len(ri) > G:
                    tl, tparts = thermal_loss(model, {k: v[G:] for k, v in out_all.items()}, sp_all[G:],
                                              dt[G:].to(dev), CE_W[stage])
                    loss = loss + tl
                    parts = {**parts, **tparts, "loss": loss}
                lv = loss.item()
                if not math.isfinite(lv):
                    state["status"] = "diverged"
                    print(f"stage {stage} pass {pas} batch {b}: non-finite loss; stopping", flush=True)
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                ema.update(model)
                for k, v in parts.items():
                    acc["sums"][k] += float(v.item())
                acc["n"] += 1
                acc["groups"] += len(sp)
                acc["correct"] += int((model.posterior(out_["logits"].detach()).argmax(1) == sp).sum().item())
                acc["windows"] += int(mask.sum().item())
                if dev.type == "mps":
                    peak = max(peak, torch.mps.driver_allocated_memory())
                state["batch"] = b + 1
                done_batches += 1
                if a.smoke and done_batches == SMOKE_WARMUP:
                    torch.mps.synchronize() if dev.type == "mps" else None
                    smoke_t = (time.perf_counter(), acc["windows"])
                if (b + 1) % a.ckpt_every == 0 and b + 1 < nb:
                    acc["seconds"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    checkpoint()
                if a.stop_after and done_batches >= a.stop_after:
                    return "stopped"
            if state["status"]:
                break
            if dev.type == "mps":
                torch.mps.synchronize()
            now = time.perf_counter()
            acc["seconds"] += now - t0
            n = max(acc["n"], 1)
            log = {"stage": stage, "pass": pas, "batches": acc["n"], "lr_last": opt.param_groups[0]["lr"],
                   **{k: acc["sums"][k] / n for k in LOSS_KEYS if acc["sums"][k] or k in ("loss", "ce")},
                   "train_top1": acc["correct"] / max(acc["groups"], 1),
                   "ms_per_window": 1000 * acc["seconds"] / max(acc["windows"], 1)}
            if a.smoke:
                t, w0 = smoke_t or (t0, win0)
                log["ms_per_window_after_warmup"] = 1000 * (now - t) / max(acc["windows"] - w0, 1)
                log["peak_mps_gb"] = peak / 2 ** 30
                log["projected_hours"] = {"P=" + ",".join(map(str, PASSES)): sum(PASSES) * math.ceil(
                    n_train_windows / (W * a.batch_groups)) * W * a.batch_groups * log["ms_per_window_after_warmup"]
                    / 1000 / 3600}
            if stage > 1 and a.task != "naming":   # a naming-only run has no temperature L1 to watch
                hist_l1 = state["stage_l1"].setdefault(str(stage), [])
                hist_l1.append(log["temp_l1"])
                if len(hist_l1) > 1 and hist_l1[-1] > U2_RISE * min(hist_l1[:-1]):
                    state["status"] = "unstable"
                    print(f"stage {stage} pass {pas}: temperature L1 {hist_l1[-1]:.3f} is above {U2_RISE} x "
                          f"{min(hist_l1[:-1]):.3f}; stopping", flush=True)
            if not a.no_val and not state["status"]:
                tv = time.perf_counter()
                vlog, m, pred = val_read(ema.model, cache, train_recs, val_recs, records, species, dev, a.workers,
                                         a.bn_windows, a.seed)
                log.update(vlog)
                log["val_s"] = time.perf_counter() - tv
                arrays = val_arrays(pred, val_recs, records, species, m.log_prior.cpu().numpy())
                log.update(save_pass(out, sum(a.passes[:stage - 1]) + pas, m, arrays, stage, pas))
                if a.lr_plateau and stage == final_stage(a.passes):
                    pl = state["plateau"]
                    log["plateau_half_a"] = recordist_score(arrays, kind, half)
                    log["plateau_mean"] = plateau_step(pl, log["plateau_half_a"], kind)
                    log["lr_cuts"] = pl["cuts"]
                del m, pred
            with open(out / "history.jsonl", "a") as fh:
                fh.write(json.dumps(log) + "\n")
            print(json.dumps(log), flush=True)
            if state["status"]:
                break
            state.update(batch=0, acc=None, **({"pass": pas + 1} if pas + 1 < P else {"stage": stage + 1, "pass": 0}))
            save_atomic({"model": model.state_dict(), "ema": ema.model.state_dict(), "info": info,
                         "stage": stage, "pass": pas}, out / "last.pt")
            checkpoint()
            model.train()
        if state["status"]:
            break
    status = state["status"] or "done"
    if state["status"]:
        checkpoint()
    print(f"{status}", flush=True)
    return status


if __name__ == "__main__":
    main()
