"""Step 9: train one model on one split file. Train and val only; this script never scores test.

    uv run python model/train.py --split exp1_fold1 --model A --seed 0
    uv run python model/train.py --split exp1_fold1 --model A --seed 0 --shuffle-labels
    uv run python model/train.py --split exp1_fold1 --model A --seed 0 --rerun          # after a failed run
    uv run python model/train.py --split exp1_fold1 --model B --max-batches 50 --epochs 1 --out /tmp/smoke

Models (PLAN step 9 and "V1 additions"):
- A: ChirpCNN on spectrograms, L1 loss.
- B: ChirpCNN on spectrograms; each batch of 32 is 16 balanced draws plus 8 pairs from one
  (species, recordist) cell and different leak groups; loss = L1 on all 32 + lam x L1 of
  (predicted difference - true difference) over the pairs, lam = 1.
- C: EnvCNN on envelope traces, L1 loss.
- R: RhythmCNN (CNN v2) on spectrograms, L1 loss. --init-from loads a trained ChirpCNN's listener
  (its checkpoint's "model" weights) and --init-head a trained RhythmHead; --lr sets the peak rate.
- S: SpeciesRhythmCNN (species-aware CNN v2), same init options. Loss = L1 + CE_W x species cross-entropy +
  PEN x head penalty (species slope adjustments to zero, baselines to train means shrunk SHRINK recordings
  toward the family mean). Species and families are the sorted train ones, saved in run.json.
- Claim 2c controls (--control bg | matched, model A only): A trained on the recordings with
  both song and low-song windows, k matched windows each, low-song (bg) or song (matched);
  early stopping on the val recordings with both kinds, matched the same way.
All: Adam from lr 3e-4 with cosine decay to 1e-5 over the epoch cap (set once per epoch, from the
epoch number), batch 32, recording-balanced draws (an epoch = as many draws as there are train song
windows), every run trained to the config's epoch cap (patience 20), keeping the epoch with the best val
species-balanced recording-level MAE. A recording's prediction is the mean over its song
windows. --shuffle-labels permutes temperatures across train recordings (seed 0); val keeps
true labels.

Safeguards (step 10 plan, P1 and P2):
- A non-finite batch loss or val metric stops the run at once (status "diverged"); an
  epoch-mean train loss above 1.5 times the lowest earlier epoch mean stops it too
  ("unstable"). Single batches are never compared. The checkpoints keep the last good epoch;
  nothing from the failed epoch is saved.
- The one response is --rerun: a single fresh run named <run>_r1 with seed + 100, which
  replaces the original by rule. The failed run's folder and manifest line stay.
- Checkpoints are written atomically; last.pt carries the best weights too, best.pt is
  rewritten from it, and on resume history.jsonl is cut to the epochs last.pt holds.
- run.json holds fingerprints (code, consumed inputs, records, clips, split file with its scored
  list, config without its budget block) and settings. Resume refuses if code, inputs, config,
  split or any setting
  (--epochs, --patience, --max-batches, lr, lr_min, batch, lam) changed. A fresh start clears what a
  run that never saved left behind. A formal start refuses if records, clips or config differ
  from any other formal run in --out. Smoke settings are refused in the formal folder.
  No edits to the CODE files while formal runs are in flight.
- <out>/manifest.jsonl gets one line per finished run. "done" only for the fixed settings
  (the config's epoch cap, patience 20, lr 3e-4 to 1e-5, batch 32, no --max-batches); anything else is
  "smoke", which never blocks a run name. A name marked done, diverged or unstable cannot be
  started or resumed again.

Writes to <out>/<split>_<model>_s<seed>[_shuffled][_bg|_matched][_r1]/: clips.csv (the frozen snapshot),
norm.npz, run.json, history.jsonl, best.pt and last.pt.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import baselines, metrics  # noqa: E402
from model import data as md  # noqa: E402
from model.cnn import ChirpCNN, EnvCNN, RhythmCNN, SpeciesRhythmCNN, raise_open_files  # noqa: E402

CONFIG = ROOT / "config.json"
OUT = ROOT / "data" / ".cache" / "runs"
LR, LR_MIN, BATCH, PATIENCE, LAM, N_PAIRS = 3e-4, 1e-5, 32, 20, 1.0, 8
U2_RISE = 1.5
RERUN_SEED = 100
KIND = {"A": "spec", "B": "spec", "C": "env", "R": "spec", "S": "spec"}
CE_W, PEN, SHRINK, K_READINGS = 1.0, 1e-3, 5, 4
CODE = ("model/train.py", "model/data.py", "model/cnn.py", "model/metrics.py", "data/song_rule.py")
BLOCKING = ("done", "diverged", "unstable")
RECORD_KEYS = ("recording_id", "y", "species", "genus", "family", "person", "group",
               "month", "country", "time", "native_sr")


# ---------- fingerprints ----------

def _sha(b):
    return hashlib.sha256(b).hexdigest()


def code_sha():
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def config_sha(path=CONFIG):
    cfg = json.loads(Path(path).read_text())
    cfg.pop("budget", None)
    return _sha(json.dumps(cfg, sort_keys=True).encode())


def epoch_cap(path=CONFIG):
    return json.loads(Path(path).read_text())["budget"]["epoch_cap"]


def records_sha(records):
    rows = [[str(records[k][f]) for f in RECORD_KEYS] for k in sorted(records)]
    return _sha(json.dumps(rows).encode())


def inputs_sha(index, y):
    """What training consumes: train and val ids with label, species, person and group, and
    each recording's window items."""
    rows = [[part, r["recording_id"], y[r["recording_id"]], r["species"], r["person"], r["group"],
             [list(index.items[i]) for i in index.rec_items[r["recording_id"]]]]
            for part in ("train", "val") for r in index.records[part]]
    return _sha(json.dumps(rows).encode())


def file_sha(path):
    return _sha(Path(path).read_bytes())


def split_sha(name):
    """The split file and its scored list together (training reads its val rows; evaluation its
    val and test rows). baselines.py records the same value."""
    return _sha((file_sha(md.SPLITS / f"{name}.csv") + file_sha(md.SPLITS / "scored" / f"{name}.csv")).encode())


# ---------- manifest ----------

def read_manifest(out):
    p = Path(out) / "manifest.jsonl"
    m = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                m[e["run"]] = e
    return m


def write_manifest(out, entry):
    with open(Path(out) / "manifest.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def check_start(out, name, rerun):
    """Refuse names that are finished or failed; allow <run>_r1 only after a failed run."""
    m = read_manifest(out)
    if name in m and m[name]["status"] in BLOCKING:
        raise SystemExit(f"{name} is marked {m[name]['status']} in the manifest; it cannot run again")
    if rerun:
        base = name[:-len("_r1")]
        if base not in m or m[base]["status"] not in ("diverged", "unstable"):
            raise SystemExit(f"--rerun needs {base} marked diverged or unstable in the manifest")


SHARED_FPS = ("records_sha", "clips_sha", "config_sha")


def check_formal(out, run, fp, split):
    """A formal run must start on the same data snapshot as every other formal run in `out`
    (finished or still running), or evaluate would refuse it after hours of training."""
    for p in sorted(Path(out).glob("*/run.json")):
        if p.parent == run:
            continue
        other = json.loads(p.read_text())
        if not other.get("formal"):
            continue
        for k in SHARED_FPS:
            if other["fingerprints"][k] != fp[k]:
                raise SystemExit(f"{k} differs from formal run {other['run']}; refusing to start")
        if other["split"] == split and other["fingerprints"]["split_sha"] != fp["split_sha"]:
            raise SystemExit(f"split file {split} differs from formal run {other['run']}; refusing to start")


# ---------- instability ----------

def u2(train_losses):
    """The last epoch-mean train loss is above U2_RISE times the lowest earlier epoch mean."""
    return len(train_losses) > 1 and train_losses[-1] > U2_RISE * min(train_losses[:-1])


def flags(history):
    """Reported for every run: best epoch, val swing (median |val(e) - val(e-1)| over the
    best val), and whether the best epoch came at 2 or earlier."""
    v = [h["val_species_mae"] for h in history]
    if not v:
        return {"best_epoch": None, "val_swing": None, "early_best": None}
    best = int(np.argmin(v))
    swing = float(np.median(np.abs(np.diff(v))) / v[best]) if len(v) > 1 else 0.0
    return {"best_epoch": best, "val_swing": swing, "early_best": best <= 2}


# ---------- pieces ----------

def lr_at(e, cap, peak=LR):
    """Cosine from the peak at epoch 0 to LR_MIN at the last epoch (cap - 1); e is 0-based."""
    return LR_MIN + (peak - LR_MIN) * (1 + math.cos(math.pi * e / max(cap - 1, 1))) / 2


def run_name(a):
    return (f"{a.split}_{a.model}_s{a.seed}" + ("_shuffled" if a.shuffle_labels else "")
            + (f"_{a.control}" if a.control else "") + ("_r1" if a.rerun else ""))


def labels(index, records, shuffle):
    """recording_id -> training label. Shuffled: train temperatures permuted across train
    recordings (seed 0), val untouched."""
    y = {r["recording_id"]: r["y"] for part in ("train", "val") for r in index.records[part]}
    if shuffle:
        ids = [r["recording_id"] for r in index.records["train"]]
        perm = np.random.default_rng(0).permutation(len(ids))
        vals = [y[k] for k in ids]
        for k, j in zip(ids, perm):
            y[k] = vals[j]
    return y


def species_table(train_rows, y):
    """Sorted train species and families; each species' baseline is its train mean temperature shrunk
    toward its family's mean as if the family added SHRINK recordings (rare species lean on the family)."""
    species = sorted({r["species"] for r in train_rows})
    families = sorted({r["family"] for r in train_rows})
    fam = {r["species"]: r["family"] for r in train_rows}
    by_s, by_f = {}, {}
    for r in train_rows:
        by_s.setdefault(r["species"], []).append(y[r["recording_id"]])
        by_f.setdefault(r["family"], []).append(y[r["recording_id"]])
    base = [(sum(by_s[s]) + SHRINK * float(np.mean(by_f[fam[s]]))) / (len(by_s[s]) + SHRINK) for s in species]
    return {"species": species, "families": families, "fam_of_species": [families.index(fam[s]) for s in species],
            "base": base}


def b_loss(pred, y, n_pairs, lam):
    absolute = (pred - y).abs().mean()
    p = pred[-2 * n_pairs:].view(n_pairs, 2)
    t = y[-2 * n_pairs:].view(n_pairs, 2)
    relative = ((p[:, 0] - p[:, 1]) - (t[:, 0] - t[:, 1])).abs().mean()
    return absolute + lam * relative, absolute.item(), relative.item()


def evaluate(model, loader, index, y_true, dev):
    """Val species-balanced and pooled recording-level MAE; per-recording predictions."""
    model.eval()
    by_rec = {}
    with torch.no_grad():
        for x, i in loader:
            p = model(x.to(dev, non_blocking=True)).float().cpu().numpy()
            for item, v in zip(i.tolist(), p):
                by_rec.setdefault(index.item_rec[item], []).append(float(v))
    rows = [dict(r, pred=float(np.mean(by_rec[r["recording_id"]]))) for r in index.records["val"]]
    for r in rows:
        r["y"] = y_true[r["recording_id"]]
    model.train()
    return metrics.balanced_mae(rows, "pred", "species"), metrics.mae(rows, "pred"), rows


def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_best(run, ck, mean, std, info):
    save_atomic({"model": ck["best_model"], "mean": mean, "std": std, "epoch": ck["state"]["best_epoch"],
                 "val_species_mae": ck["state"]["best"], "info": info}, run / "best.pt")


def read_history(run):
    p = run / "history.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True, choices=("A", "B", "C", "R", "S"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--rerun", action="store_true", help="the one rerun after a diverged or unstable run")
    ap.add_argument("--control", choices=("bg", "matched"), default=None,
                    help="claim 2c: train on matched low-song (bg) or song (matched) windows; model A only")
    ap.add_argument("--clips", default=str(ROOT / "data" / "clips.csv"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--epochs", type=int, default=None, help="default: the config's epoch cap")
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--max-batches", type=int, default=0, help="smoke runs: cap batches per epoch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None, help="default: mps if available, else cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lr", type=float, default=LR, help="peak learning rate")
    ap.add_argument("--init-from", default=None, help="model R: a ChirpCNN checkpoint whose listener to load")
    ap.add_argument("--init-head", default=None, help="model R: a RhythmHead state dict to start the head from")
    a = ap.parse_args(argv)
    if (a.init_from or a.init_head) and a.model not in ("R", "S"):
        ap.error("--init-from and --init-head are for models R and S")
    if a.epochs is None:
        a.epochs = epoch_cap()
    if a.control and (a.model != "A" or a.shuffle_labels):
        ap.error("--control is for model A with true labels")
    return a


def main(argv=None):
    a = parse(argv)
    raise_open_files()
    out = Path(a.out)
    name = run_name(a)
    run = out / name
    check_start(out, name, a.rerun)
    formal = (not a.max_batches and a.epochs == epoch_cap() and a.patience == PATIENCE and a.lr == LR
              and not a.init_from and not a.init_head)
    if not formal and out.resolve() == OUT.resolve():
        raise SystemExit(f"smoke settings (--max-batches, --epochs or --patience) are refused in {OUT}; "
                         "pass another --out")
    if run.exists() and not a.resume and (run / "last.pt").exists():
        raise SystemExit(f"{run} already has a run; pass --resume or remove it")
    resuming = a.resume and (run / "last.pt").exists()
    if not resuming:                                    # nothing left by a run that never saved
        for f in ("clips.csv", "norm.npz", "run.json", "history.jsonl", "best.pt"):
            (run / f).unlink(missing_ok=True)
    seed = a.seed + (RERUN_SEED if a.rerun else 0)
    spectro = md.SPECTRO
    clips = md.snapshot_clips(Path(a.clips), run / "clips.csv")
    records = baselines.load_rows()
    index = md.Index(a.split, clips, records, spectro, control=a.control)
    kind = KIND[a.model]
    train_items = [index.items[i] for i in index.windows("train")]
    if (run / "norm.npz").exists():
        z = np.load(run / "norm.npz")
        mean, std = z["mean"], z["std"]
    else:
        mean, std = md.norm_stats(train_items, kind, spectro)
        np.savez(run / "norm.npz", mean=mean, std=std)

    y_train = labels(index, records, a.shuffle_labels)
    y_true = labels(index, records, False)
    item_y = torch.tensor([y_train[k] for k in index.item_rec], dtype=torch.float32)
    rec_windows = [index.rec_items[r["recording_id"]] for r in index.records["train"]]
    n_draws = len(train_items)
    if a.model == "B":
        sampler = md.PairBatches(rec_windows, index.records["train"], n_draws, BATCH, N_PAIRS, seed)
    else:
        sampler = md.BalancedBatches(rec_windows, n_draws, BATCH, seed)
    if a.max_batches:
        sampler.n_batches = min(sampler.n_batches, a.max_batches)

    ds = md.Windows(index.items, kind, mean, std, spectro)
    common = dict(num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=False,
                  multiprocessing_context="spawn" if a.workers else None)
    train_dl = DataLoader(ds, batch_sampler=sampler, prefetch_factor=4 if a.workers else None, **common)
    val_dl = DataLoader(ds, sampler=index.windows("val"), batch_size=64, **common)

    dev = torch.device(a.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(seed)
    species_info = None
    if a.model == "S":
        species_info = species_table(index.records["train"], y_train)
        model = SpeciesRhythmCNN(species_info["fam_of_species"], species_info["base"], K_READINGS).to(dev)
        sp_i = {s: i for i, s in enumerate(species_info["species"])}
        item_sp = torch.tensor([sp_i.get(records[k]["species"], -100) for k in index.item_rec], dtype=torch.long)
    else:
        model = {"C": EnvCNN, "R": RhythmCNN}.get(a.model, ChirpCNN)().to(dev)
        out_layer = model.head.out if a.model == "R" else model.head
        with torch.no_grad():
            out_layer.bias.fill_(float(np.mean([y_train[r["recording_id"]] for r in index.records["train"]])))
    if a.init_from:
        listener = {k: v for k, v in torch.load(a.init_from, map_location="cpu", weights_only=False)["model"].items()
                    if k.startswith("features.")}
        missing, unexpected = model.load_state_dict(listener, strict=False)
        if unexpected or any(not k.startswith("head.") for k in missing):
            raise SystemExit(f"--init-from does not match the listener: missing {missing}, unexpected {unexpected}")
    if a.init_head:
        missing, unexpected = model.head.load_state_dict(torch.load(a.init_head, map_location="cpu"), strict=False)
        if unexpected or set(missing) - {"fam", "A0"}:
            raise SystemExit(f"--init-head does not match the head: missing {missing}, unexpected {unexpected}")
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    settings = {"epochs_cap": a.epochs, "patience": a.patience, "lr": a.lr, "lr_min": LR_MIN, "batch": BATCH,
                "lam": LAM if a.model == "B" else None, "max_batches": a.max_batches,
                "init_from": a.init_from and file_sha(a.init_from), "init_head": a.init_head and file_sha(a.init_head)}
    fp = {"code_sha": code_sha(), "inputs_sha": inputs_sha(index, y_train), "records_sha": records_sha(records),
          "clips_sha": file_sha(clips), "split_sha": split_sha(a.split),
          "config_sha": config_sha()}
    info = {"run": name, "split": a.split, "model": a.model, "seed": a.seed, "train_seed": seed,
            "shuffled": a.shuffle_labels, "control": a.control, "rerun": a.rerun, "formal": formal, "settings": settings,
            "fingerprints": fp, "train_recordings": len(index.records["train"]),
            "val_recordings": len(index.records["val"]), "train_windows": n_draws,
            "val_windows": len(index.windows("val")), "batches_per_epoch": len(sampler),
            "torch": torch.__version__, "device": str(dev)}
    if species_info:
        info["species"] = {k: species_info[k] for k in ("species", "families", "fam_of_species")}
        info["species_loss"] = {"ce_weight": CE_W, "penalty": PEN, "shrink_recordings": SHRINK, "readings": K_READINGS}

    state = {"epoch": 0, "best": None, "best_epoch": None, "bad": 0, "train_losses": []}
    best_model = None
    if not resuming and formal:
        check_formal(out, run, fp, a.split)
    if resuming:
        old = json.loads((run / "run.json").read_text())
        for k in ("code_sha", "inputs_sha", "config_sha", "split_sha"):
            if old["fingerprints"][k] != fp[k]:
                raise SystemExit(f"{k} changed since this run started; start a new run")
        for k in settings:
            if old["settings"].get(k) != settings[k]:
                raise SystemExit(f"{k} was {old['settings'].get(k)} when this run started, now {settings[k]}; "
                                 "resume with the same value")
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state, best_model = ck["state"], ck["best_model"]
        history = read_history(run)[:state["epoch"]]
        (run / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
        write_best(run, ck, mean, std, old)
        info, fp, formal, settings = old, old["fingerprints"], old["formal"], old["settings"]
    else:
        (run / "history.jsonl").unlink(missing_ok=True)
        if a.init_from or a.init_head:              # the starting point, before any training
            info["start_val_species_mae"], info["start_val_pooled_mae"], _ = evaluate(model, val_dl, index, y_true, dev)
        (run / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)

    t_start = time.time()
    status = None
    model.train()
    while state["epoch"] < a.epochs and state["bad"] < a.patience:
        e = state["epoch"]
        sampler.set_epoch(e)
        for g in opt.param_groups:                      # from the epoch number, so resume gets the same rate
            g["lr"] = lr_at(e, a.epochs, a.lr)
        t0, n, losses = time.perf_counter(), 0, []
        for x, i in train_dl:
            x, y = x.to(dev, non_blocking=True), item_y[i].to(dev)
            opt.zero_grad()
            pred = None if a.model == "S" else model(x)
            if a.model == "B":
                loss, ab, rel = b_loss(pred, y, N_PAIRS, LAM)
                losses.append((loss.item(), ab, rel))
            elif a.model == "S":
                pred, logits, _ = model(x, parts=True)
                l1 = (pred - y).abs().mean()
                ce = torch.nn.functional.cross_entropy(logits, item_sp[i].to(dev), ignore_index=-100)
                loss = l1 + CE_W * ce + PEN * model.head.penalty()
                losses.append((loss.item(), l1.item(), ce.item()))
            else:
                loss = (pred - y).abs().mean()
                losses.append((loss.item(),))
            if not np.isfinite(losses[-1][0]):
                status = "diverged"
                break
            loss.backward()
            opt.step()
            n += len(i)
        if status:
            print(f"epoch {e}: non-finite train loss; stopping", flush=True)
            break
        if dev.type == "mps":
            torch.mps.synchronize()
        train_s = time.perf_counter() - t0
        train_loss = float(np.mean([l[0] for l in losses]))
        if u2(state["train_losses"] + [train_loss]):
            status = "unstable"
            print(f"epoch {e}: mean train loss {train_loss:.3f} is above {U2_RISE} x "
                  f"{min(state['train_losses']):.3f}; stopping", flush=True)
            break
        t1 = time.perf_counter()
        val_species, val_pooled, _ = evaluate(model, val_dl, index, y_true, dev)
        if not (np.isfinite(val_species) and np.isfinite(val_pooled)):
            status = "diverged"
            print(f"epoch {e}: non-finite val metric; stopping", flush=True)
            break
        log = {"epoch": e, "lr": opt.param_groups[0]["lr"], "train_loss": train_loss,
               "val_species_mae": val_species, "val_pooled_mae": val_pooled,
               "ms_per_sample": 1000 * train_s / max(n, 1), "train_s": train_s, "val_s": time.perf_counter() - t1}
        if a.model == "B":
            log["abs_loss"] = float(np.mean([l[1] for l in losses]))
            log["rel_loss"] = float(np.mean([l[2] for l in losses]))
        if a.model == "S":
            log["temp_l1"] = float(np.mean([l[1] for l in losses]))
            log["species_ce"] = float(np.mean([l[2] for l in losses]))
        state["epoch"] = e + 1
        state["train_losses"].append(train_loss)
        if state["best"] is None or val_species < state["best"]:
            state["best"], state["best_epoch"], state["bad"] = val_species, e, 0
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        with open(run / "history.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "state": state, "best_model": best_model,
              "code_sha": fp["code_sha"]}
        save_atomic(ck, run / "last.pt")
        write_best(run, ck, mean, std, info)
        print(json.dumps(log), flush=True)

    if not formal:
        status = "smoke"
    status = status or "done"
    write_manifest(out, {"run": name, "status": status, "epochs": state["epoch"], "best": state["best"],
                         "best_epoch": state["best_epoch"], "flags": flags(read_history(run)),
                         "formal": formal, "settings": settings, "fingerprints": fp,
                         "wall_s": round(time.time() - t_start, 1),
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    best = "none" if state["best"] is None else f"{state['best']:.3f}"
    print(f"{status}: best val species-balanced MAE {best} after {state['epoch']} epochs", flush=True)
    return status


if __name__ == "__main__":
    main()
