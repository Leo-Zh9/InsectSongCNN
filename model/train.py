"""Step 9: train one model on one split file. Train and val only; this script never scores test.

    uv run python model/train.py --split exp1_fold1 --model A --seed 0
    uv run python model/train.py --split exp1_fold1 --model A --seed 0 --shuffle-labels
    uv run python model/train.py --split exp1_fold1 --model B --max-batches 50 --epochs 1   # smoke

Models (PLAN step 9 and "V1 additions"):
- A: ChirpCNN on spectrograms, L1 loss.
- B: ChirpCNN on spectrograms; each batch of 32 is 16 balanced draws plus 8 pairs from one
  (species, recordist) cell and different leak groups; loss = L1 on all 32 + lam x L1 of
  (predicted difference - true difference) over the pairs, lam = 1.
- C: EnvCNN on envelope traces, L1 loss.
All: Adam lr 1e-3, batch 32, recording-balanced draws (an epoch = as many draws as there are
train song windows), at most the config's epoch cap, early stopping on val species-balanced
recording-level MAE with patience 5. A recording's prediction is the mean over its song
windows. --shuffle-labels permutes temperatures across train recordings (seed 0); val keeps
true labels.

Writes to <out>/<split>_<model>_s<seed>[_shuffled]/: clips.csv (the frozen snapshot), norm.npz,
run.json, history.jsonl, best.pt and last.pt. --resume continues from last.pt.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import baselines, metrics  # noqa: E402
from model.cnn import ChirpCNN, EnvCNN, raise_open_files  # noqa: E402
from model.data import SPECTRO, BalancedBatches, Index, PairBatches, Windows, norm_stats, snapshot_clips  # noqa: E402

CONFIG = ROOT / "config.json"
OUT = ROOT / "data" / ".cache" / "runs"
LR, BATCH, PATIENCE, LAM, N_PAIRS = 1e-3, 32, 5, 1.0, 8
KIND = {"A": "spec", "B": "spec", "C": "env"}
CODE = ("model/train.py", "model/data.py", "model/cnn.py")


def code_sha():
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def run_name(a):
    return f"{a.split}_{a.model}_s{a.seed}" + ("_shuffled" if a.shuffle_labels else "")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True, choices=("A", "B", "C"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--clips", default=str(ROOT / "data" / "clips.csv"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--epochs", type=int, default=json.loads(CONFIG.read_text())["budget"]["epoch_cap"])
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--max-batches", type=int, default=0, help="smoke runs: cap batches per epoch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    raise_open_files()
    run = Path(a.out) / run_name(a)
    if run.exists() and not a.resume and (run / "last.pt").exists():
        raise SystemExit(f"{run} already has a run; pass --resume or remove it")
    clips = snapshot_clips(Path(a.clips), run / "clips.csv")
    records = baselines.load_rows()
    index = Index(a.split, clips, records)
    kind = KIND[a.model]
    train_items = [index.items[i] for i in index.windows("train")]
    if (run / "norm.npz").exists():
        z = np.load(run / "norm.npz")
        mean, std = z["mean"], z["std"]
    else:
        mean, std = norm_stats(train_items, kind)
        np.savez(run / "norm.npz", mean=mean, std=std)

    y_train = labels(index, records, a.shuffle_labels)
    y_true = labels(index, records, False)
    item_y = torch.tensor([y_train[k] for k in index.item_rec], dtype=torch.float32)
    rec_windows = [index.rec_items[r["recording_id"]] for r in index.records["train"]]
    n_draws = len(train_items)
    if a.model == "B":
        sampler = PairBatches(rec_windows, index.records["train"], n_draws, BATCH, N_PAIRS, a.seed)
    else:
        sampler = BalancedBatches(rec_windows, n_draws, BATCH, a.seed)
    if a.max_batches:
        sampler.n_batches = min(sampler.n_batches, a.max_batches)

    ds = Windows(index.items, kind, mean, std, SPECTRO)
    common = dict(num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=False,
                  multiprocessing_context="spawn" if a.workers else None)
    train_dl = DataLoader(ds, batch_sampler=sampler, prefetch_factor=4 if a.workers else None, **common)
    val_dl = DataLoader(ds, sampler=index.windows("val"), batch_size=64, **common)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    model = (EnvCNN() if a.model == "C" else ChirpCNN()).to(dev)
    with torch.no_grad():
        model.head.bias.fill_(float(np.mean([y_train[r["recording_id"]] for r in index.records["train"]])))
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    state = {"epoch": 0, "best": None, "bad": 0}
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        if ck["code_sha"] != code_sha():
            raise SystemExit("training code changed since this run started; start a new run")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
    info = {"split": a.split, "model": a.model, "seed": a.seed, "shuffled": a.shuffle_labels,
            "epochs_cap": a.epochs, "patience": a.patience, "max_batches": a.max_batches,
            "train_recordings": len(index.records["train"]), "val_recordings": len(index.records["val"]),
            "train_windows": n_draws, "val_windows": len(index.windows("val")),
            "batches_per_epoch": len(sampler), "code_sha": code_sha(), "torch": torch.__version__,
            "device": str(dev), "lam": LAM if a.model == "B" else None}
    (run / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)

    model.train()
    while state["epoch"] < a.epochs and state["bad"] < a.patience:
        e = state["epoch"]
        sampler.set_epoch(e)
        t0, n, losses = time.perf_counter(), 0, []
        for x, i in train_dl:
            x, y = x.to(dev, non_blocking=True), item_y[i].to(dev)
            opt.zero_grad()
            pred = model(x)
            if a.model == "B":
                loss, ab, rel = b_loss(pred, y, N_PAIRS, LAM)
                losses.append((loss.item(), ab, rel))
            else:
                loss = (pred - y).abs().mean()
                losses.append((loss.item(),))
            loss.backward()
            opt.step()
            n += len(i)
        if dev.type == "mps":
            torch.mps.synchronize()
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        val_species, val_pooled, _ = evaluate(model, val_dl, index, y_true, dev)
        log = {"epoch": e, "train_loss": float(np.mean([l[0] for l in losses])),
               "val_species_mae": val_species, "val_pooled_mae": val_pooled,
               "ms_per_sample": 1000 * train_s / max(n, 1), "train_s": train_s,
               "val_s": time.perf_counter() - t1}
        if a.model == "B":
            log["abs_loss"] = float(np.mean([l[1] for l in losses]))
            log["rel_loss"] = float(np.mean([l[2] for l in losses]))
        state["epoch"] = e + 1
        if state["best"] is None or val_species < state["best"]:
            state["best"], state["bad"] = val_species, 0
            torch.save({"model": model.state_dict(), "mean": mean, "std": std, "epoch": e,
                        "val_species_mae": val_species, "info": info}, run / "best.pt")
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                    "code_sha": code_sha()}, run / "last.pt")
        with open(run / "history.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        print(json.dumps(log), flush=True)
    print(f"done: best val species-balanced MAE {state['best']:.3f} after {state['epoch']} epochs", flush=True)


if __name__ == "__main__":
    main()
