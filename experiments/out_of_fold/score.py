"""Score one fold of the out-of-fold pass (notes/DECISIONS.md R21): the run trained without fold K reads fold K.

    nice -n 10 uv run --offline python -m experiments.out_of_fold.score --fold 0 [--device mps] [--workers 4]

Loads data/.cache/flagship/xd_OFK by model.score_split.load_net (final pass, EMA weights, its own species prior,
BatchNorm recomputed on its own train mix) and reads each recording of fold K as model.score_dev reads a dev
recording (train_flagship.predict: all song windows in groups of 4, mean logits, v3's standardisation).

Stops unless the run finished, it trained with the exclusion list of fold K that is on disk beside the fold
table (run.json's exclude_sha), the fold table (experiments.out_of_fold.folds) holds each training recording of the
run's caches once, the run's train list is every recording outside fold K, and it trained on none it reads.

Writes data/.cache/out_of_fold/preds_ofK.npz: ids, species, unit, fold, logits (no prior), log_prior,
species_list, train_count (the run's training recordings per species), unit_heard and pair_heard (the run's
training recordings of each read recording's unit, and of its unit and species: the pinned ones), chance_hit (the
table's column), pinned (ids) and recipe_sha (finetune_eco.ids_sha of the table's sorted ids).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.out_of_fold import folds
from model import baselines, paths
from model import finetune_eco as fe
from model import score_dev as sd
from model import score_split as ss
from model import train_flagship as tf

RUNS = paths.CACHE / "flagship"


def held_out(rows, fold, train):
    """Fold `fold`'s recordings, sorted. Stops when the run trained on one of them, or when its train list is not
    every other recording of the table."""
    held = sorted(r["recording_id"] for r in rows if r["fold"] == fold)
    if not held:
        raise SystemExit(f"refused: the fold table has no fold {fold}")
    seen = sorted(set(held) & set(train))
    if seen:
        raise SystemExit(f"refused: the run trained on {len(seen)} recordings of fold {fold}, e.g. {seen[:3]}")
    if sorted(train) != sorted(r["recording_id"] for r in rows if r["fold"] != fold):
        raise SystemExit(f"refused: the run's train list is not every recording outside fold {fold}")
    return held


def score(run, fold, table=folds.TABLE, device="cpu", workers=0):
    """The arrays of preds_ofK.npz for the run trained without `fold`."""
    baselines.check_lock("out_of_fold")
    sd.check_finished(run)
    listed = fe.read_ids(Path(table).with_name(f"exclude_of{fold}.txt"))
    saved = json.loads((Path(run) / "run.json").read_text())["settings"].get("exclude_sha")
    if saved != tf._sha("\n".join(sorted(listed)).encode()):
        raise SystemExit(f"refused: {run} did not train with the exclusion list of fold {fold} on disk")
    rows = folds.read_table(table)
    by = {r["recording_id"]: r for r in rows}
    net, info, view, train = ss.load_net(run, device)
    if len(by) != len(rows) or sorted(by) != view.recordings("train"):
        raise SystemExit("refused: the fold table does not hold each training recording of the run's caches once")
    held = held_out(rows, fold, train)
    species = list(info["species"]["species"])
    sp_i = {s: i for i, s in enumerate(species)}
    count = np.bincount([sp_i[by[k]["species"]] for k in train], minlength=len(species))
    if not np.allclose(count / count.sum(), info["prior"]):
        raise SystemExit("refused: the fold table's species do not give the run's prior")
    units = Counter(by[k]["unit"] for k in train)
    pairs = Counter((by[k]["unit"], by[k]["species"]) for k in train)
    pred = tf.predict(net, view, held, torch.device(device), workers=workers)
    return {"ids": np.array(held), "species": np.array([by[k]["species"] for k in held]),
            "unit": np.array([by[k]["unit"] for k in held]), "fold": np.int64(fold),
            "logits": np.stack([pred[k]["logits"] for k in held]).astype(np.float32),
            "log_prior": net.log_prior.detach().cpu().numpy().astype(np.float32),
            "species_list": np.array(species), "train_count": count,
            "unit_heard": np.array([units[by[k]["unit"]] for k in held]),
            "pair_heard": np.array([pairs[(by[k]["unit"], by[k]["species"])] for k in held]),
            "chance_hit": np.array([by[k]["chance_hit"] for k in held]),
            "pinned": np.array(sorted(k for k in by if by[k]["fold"] == folds.PIN), dtype=str),
            "recipe_sha": np.array(fe.ids_sha(sorted(by)))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=range(folds.K))
    ap.add_argument("--run", default=None, help="default: data/.cache/flagship/xd_OF<fold>")
    ap.add_argument("--table", default=str(folds.TABLE))
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: data/.cache/out_of_fold/preds_of<fold>.npz")
    a = ap.parse_args(argv)
    out = paths.refuse_foreign_output(a.out or folds.OUT / f"preds_of{a.fold}.npz")
    arrays = score(Path(a.run or RUNS / f"xd_OF{a.fold}"), a.fold, a.table, a.device, a.workers)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(out)
    print(f"fold {a.fold}: {len(arrays['ids'])} recordings read, written {out}")


if __name__ == "__main__":
    main()
