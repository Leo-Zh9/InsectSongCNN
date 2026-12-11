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

Extra caches (Joint's `extras`, train_flagship --extra-cache NAME=PATH): more recordings of fold-1 train's
species from other sources, each source in its own cache folder. The contract of such a folder:
- index.csv, meta.json, spec.npy, env.npy: the v3 cache layout (model.cache_v3.build, as model.cache_eco writes
  for ECOSoundSet), song windows only. index.csv's part column is "train" for a training recording and "val"
  for a held one. Recording ids are unique across every cache of a run. The folder's own standardisation in
  meta.json is not used: every window is scaled with v3's statistics. The arrays must hold exactly the rows
  of index.csv (check_arrays, for every cache of a view, when the view is built).
- records.csv, one row per recording of index.csv and no others, with the columns
    recording_id   as in index.csv
    species        a species of fold-1 train's list (the trainer stops on any other, in a train or a dev row)
    unit           the recordist key, or the linked unit when accounts were linked; it is the recordist of
                   recordist draws, of the recordist-balanced measures and of the recordist bootstrap, so one
                   string must mean one person or linked unit across caches. Extra-cache units are compared
                   with each other as written (logins that differ by a digit are different people): a dev
                   unit may not be a train unit of any extra cache (the view stops). Against the recordists
                   of fold-1 and ECOSoundSet they are compared by unit_key (create_splits.name_key: case,
                   accents, spaces, digits and punctuation dropped). There the trainer stops on any
                   recording, train or dev, whose unit is a held recordist (check_held_units) and on a dev
                   unit that is a fold-1 train or ECO-train recordist; a train unit that is such a recordist
                   is drawn as that recordist (link_units)
    part           train or dev; must agree with index.csv (train with "train", dev with "val")
    source         where the recording came from (free text, kept for reports)
    lossless       1 for a lossless file (wav, flac), 0 for a lossy one (mp3, m4a)
    temperature_c  optional column; the air temperature in degrees C, from 0 to 50, or blank (any other value
                   stops the run)
  A records file with an eco_part column is refused: an ECOSoundSet cache is never an extra cache.
- No recording id of the fold-1 split file (train, val, test or dropped) and no ECOSoundSet recording id may
  appear in an extra cache: such a folder is refused whole (reserved_ids).
- NAME is lower case ([a-z][a-z0-9_]*), not "v3" or "eco". Only the cache named "inat" may hold a dev part; it
  becomes the part "inat_dev" of the joint view. A dev row in any other cache stops the run.
Only the part "train" is ever drawn (train_recordings, check_train). Naming runs draw every train recording of
an extra cache; runs that train the temperature head (task both or temperature) draw only its lossless
recordings with a temperature, and stop when an extra cache has none. The trainer prints each extra cache's
counts (used, left out for no temperature, left out as lossy, excluded) and saves them in run.json.
"""
import argparse
import copy
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import paths
from model import train_flagship as tf
from model.flagship import (CACHE, ENV_T, N_BINS, SPEC_T, W, Cache, Flagship, GroupBatches, TrainGroups, available,
                            cosine_factor, readings_group)

ROOT = Path(__file__).resolve().parents[1]
V3 = paths.CACHE / "flagship" / "v3_s0" / "last.pt"
ECO = paths.CACHE / "eco"
ECO_CACHE = ECO / "v3"
ECO_RECORDS = ECO / "records.csv"
SPLIT = ROOT / "data" / "splits" / "exp1_fold1.csv"
PASSES = 3
LR_SCALE = 0.3
STAGE = 3
SHARD_OFFSET = 1_000_000       # keeps each added cache's shard numbers apart from v3's in Joint.src
EXTRA_RECORDS = "records.csv"
EXTRA_COLUMNS = ("recording_id", "species", "unit", "part", "source", "lossless")
EXTRA_NAME = re.compile(r"[a-z][a-z0-9_]*$")
RESERVED_NAMES = ("v3", "eco")
DEV_CACHES = ("inat",)         # the only extra cache that may hold a dev part
TEMPERATURE_TASKS = ("both", "temperature")
TEMPERATURE_C = (0.0, 50.0)    # an extra cache's air temperature outside this range is refused as implausible


def extra_records(root, name):
    """An extra cache's records.csv -> recording_id -> record (species, person = the unit, y = temperature or NaN,
    part, source, lossless, cache = name). Stops on a missing column, an eco_part column or a malformed row."""
    path = Path(root) / EXTRA_RECORDS
    if not path.exists():
        raise SystemExit(f"extra cache {name}: {path} is missing")
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "eco_part" in cols:
            raise SystemExit(f"refused: {path} carries an eco_part column; an ECOSoundSet cache is not an extra cache")
        missing = [c for c in EXTRA_COLUMNS if c not in cols]
        if missing:
            raise SystemExit(f"extra cache {name}: {path} lacks the columns {missing}")
        for r in reader:
            k = r["recording_id"]
            t = (r.get("temperature_c") or "").strip()
            try:
                y = float(t) if t else float("nan")
            except ValueError:
                y = None
            if y is None or (t and not TEMPERATURE_C[0] <= y <= TEMPERATURE_C[1]):
                raise SystemExit(f"extra cache {name}: {k} has the temperature {t!r}; an air temperature is a "
                                 f"number from {TEMPERATURE_C[0]:g} to {TEMPERATURE_C[1]:g} C, or blank")
            if k in out or not k or not r["species"] or not r["unit"] or r["part"] not in ("train", "dev") \
                    or r["lossless"] not in ("0", "1"):
                raise SystemExit(f"extra cache {name}: the records row of {k!r} is repeated or malformed")
            out[k] = {"recording_id": k, "species": r["species"], "person": r["unit"], "y": y, "part": r["part"],
                      "source": r["source"], "lossless": r["lossless"] == "1", "cache": name}
    return out


def unit_key(name):
    """The key under which two spellings name one recordist: create_splits.name_key (lower case, accents,
    spaces, digits and punctuation dropped; a name with no Latin letter is kept as written)."""
    if str(ROOT / "data") not in sys.path:
        sys.path.insert(0, str(ROOT / "data"))
    import create_splits
    return create_splits.name_key(name)


def check_arrays(name, cache):
    """Stop unless the cache's arrays hold exactly the windows its index lists: index rows 0..n-1 each once,
    spec.npy n x 2 x N_BINS x SPEC_T and env.npy n x 8 x ENV_T. Only the array headers are read."""
    rows = sorted(r for rr in cache.rec_rows.values() for r in rr)
    if rows != list(range(cache.n)):
        raise SystemExit(f"cache {name}: index.csv does not list the rows 0..{cache.n - 1} each once")
    for file, shape in (("spec.npy", (cache.n, 2, N_BINS, SPEC_T)), ("env.npy", (cache.n, 8, ENV_T))):
        got = np.load(cache.root / file, mmap_mode="r").shape
        if got != shape:
            raise SystemExit(f"cache {name}: {file} has the shape {got}, index.csv needs {shape}")


def reserved_ids():
    """Recording ids no extra cache may carry: every id of the fold-1 split file, whatever its split (train, val,
    test, dropped), and every id of the ECOSoundSet records, whatever its part. Only the id column is used. The
    ECOSoundSet records are skipped when the data root holds none."""
    with open(SPLIT, newline="", encoding="utf-8") as f:
        ids = {r["recording_id"] for r in csv.DictReader(f)}
    if Path(ECO_RECORDS).exists():
        with open(ECO_RECORDS, newline="", encoding="utf-8") as f:
            ids |= {r["recording_id"] for r in csv.DictReader(f)}
    return ids


class Joint:
    """v3's cache, the ECO cache and any extra caches seen as one: global row = v3 row, then each added cache's
    rows after the ones before it (ECO first, then the extras in the order given). Parts: v3 train and val keep
    theirs; ECO "train" is "train", ECO "val" (ECO-test) becomes "eco_test"; an extra cache NAME's "train" is
    "train" and its held part becomes "NAME_dev" (only "inat" may have one; the module docstring has the
    contract). cache_of names each recording's cache ("v3", "eco" or NAME); extra_records holds the extras'
    records. Standardisation comes from v3's cache for every window. Only the attributes Groups, GroupBatches,
    bn_groups and _loader use."""

    def __init__(self, v3=CACHE, eco=ECO_CACHE, with_eco=True, extras=()):
        a = v3 if isinstance(v3, Cache) else Cache(v3)
        check_arrays("v3", a)
        self.parts_of = [a]
        self.root = a.root
        self.spec_mean, self.spec_std, self.env_mean, self.env_std = a.spec_mean, a.spec_std, a.env_mean, a.env_std
        self.rec_rows, self.part, self.avail = dict(a.rec_rows), dict(a.part), dict(a.avail)
        self.src, self.row_rec, self.n = list(a.src), list(a.row_rec), a.n
        self.offset, self.blocks = {}, []
        self.cache_of = {k: "v3" for k in a.part}
        self.extra_records, self.extra_roots = {}, {}
        self.eco = None
        if with_eco:
            self.eco = eco if isinstance(eco, Cache) else Cache(eco)
            check_arrays("eco", self.eco)
            self._add("eco", self.eco, "eco_test")
        reserved = reserved_ids() if extras else set()
        for name, root in extras:
            if not EXTRA_NAME.match(name) or name in RESERVED_NAMES or name in self.offset:
                raise SystemExit(f"extra cache name {name!r}: lower case, unique, and not one of {RESERVED_NAMES}")
            b = root if isinstance(root, Cache) else Cache(root)
            check_arrays(name, b)
            recs = extra_records(b.root, name)
            taken = sorted(set(recs) & reserved)
            if taken:
                raise SystemExit(f"refused: extra cache {name} carries {len(taken)} recording ids of the fold-1 "
                                 f"split file or of ECOSoundSet, e.g. {taken[:3]}")
            if set(recs) != set(b.part):
                raise SystemExit(f"extra cache {name}: records.csv and index.csv list different recordings")
            wrong = sorted(k for k, r in recs.items() if (r["part"] == "train") != (b.part[k] == "train"))
            if wrong:
                raise SystemExit(f"extra cache {name}: records.csv and index.csv disagree on the part of {wrong[:3]}")
            held = sorted(k for k, r in recs.items() if r["part"] != "train")
            if held and name not in DEV_CACHES:
                raise SystemExit(f"extra cache {name}: {len(held)} dev recordings, but only {DEV_CACHES} may hold "
                                 "a dev part")
            self._add(name, b, f"{name}_dev")
            self.extra_records.update(recs)
            self.extra_roots[name] = b.root
        train_units = {r["person"] for r in self.extra_records.values() if r["part"] == "train"}
        both = sorted({r["person"] for r in self.extra_records.values()
                       if r["part"] == "dev" and r["person"] in train_units})    # units as written, no key
        if both:
            raise SystemExit(f"refused: {len(both)} dev units are also train units of an extra cache, "
                             f"e.g. {both[:3]}")
        self._a = a

    def _add(self, name, b, held):
        """Append cache b: its train part joins "train", every other recording gets the part `held`."""
        off = self.n
        for k, rows in b.rec_rows.items():
            if k in self.part:
                raise SystemExit(f"{k} is in both caches")
            self.rec_rows[k] = [off + r for r in rows]
            self.part[k] = "train" if b.part[k] == "train" else held
            self.avail[k] = b.avail[k]
            self.cache_of[k] = name
        self.src += [(s + (len(self.blocks) + 1) * SHARD_OFFSET, i) for s, i in b.src]
        self.row_rec += b.row_rec
        self.n = off + b.n
        self.offset[name] = off
        self.blocks.append((off, b))

    def __getstate__(self):
        return self.__dict__

    def recordings(self, part):
        return sorted(k for k, p in self.part.items() if p == part)

    def windows(self, part):
        return sum(len(self.rec_rows[k]) for k in self.recordings(part))

    def raw_group(self, rows):
        rows = list(rows)
        for off, b in reversed(self.blocks):
            if rows[0] >= off:
                spec, env, mask, cont = b.raw_group([r - off for r in rows])
                return spec, env, mask, cont
        return self._a.raw_group(rows)


def read_ids(path):
    """Recording ids of an exclusion list: one per line; blank lines and lines starting with # are skipped."""
    lines = (x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines())
    ids = [x for x in lines if x and not x.startswith("#")]
    if len(set(ids)) != len(ids) or any(len(x.split()) != 1 or "," in x for x in ids):
        raise SystemExit(f"{path}: one recording id per line, each once")
    return ids


def train_recordings(cache, task="naming", exclude=()):
    """(the recordings a run draws from, sorted; what was left out of the train part). Left out: the ids in
    `exclude`, and, when the task trains the temperature head, an extra cache's recordings without a temperature
    ("no_temperature", a count) or from a lossy file ("lossy", a count). "by_cache" gives, per extra cache, its
    train recordings used and left out for each reason. cache: a Cache or a Joint."""
    extra, exclude = getattr(cache, "extra_records", {}), set(exclude)
    out, left = [], {"excluded": [], "no_temperature": 0, "lossy": 0}
    by = {name: {"used": 0, "no_temperature": 0, "lossy": 0, "excluded": 0}
          for name in getattr(cache, "extra_roots", {})}
    for k in cache.recordings("train"):
        r = extra.get(k)
        if k in exclude:
            left["excluded"].append(k)
            why = "excluded"
        elif r is not None and task in TEMPERATURE_TASKS and not math.isfinite(r["y"]):
            left["no_temperature"] += 1
            why = "no_temperature"
        elif r is not None and task in TEMPERATURE_TASKS and not r["lossless"]:
            left["lossy"] += 1
            why = "lossy"
        else:
            out.append(k)
            why = "used"
        if r is not None:
            by[r["cache"]][why] += 1
    left["by_cache"] = by
    return out, left


def held_recordists(view, records):
    """unit_key -> name of every held recordist: the person of each fold-1 val or test row (the view's val part
    and the val and test ids of the split file that `records` covers) and the recordist of each ECOSoundSet row
    outside ECO-train (in `records`, and in the ECOSoundSet records file when the data root holds one). Names
    only. A person with rows on a held side and on the train side would count as held, as create_splits keeps
    such a person on the highest side (test, then val) and drops the other rows; fold-1 and ECOSoundSet have no
    such person."""
    names = {records[k]["person"] for k in view.recordings("val")}
    with open(SPLIT, newline="", encoding="utf-8") as f:
        names |= {records[r["recording_id"]]["person"] for r in csv.DictReader(f)
                  if r["split"] in ("val", "test") and r["recording_id"] in records}
    names |= {r["person"] for r in records.values() if r.get("eco_part", "train") != "train"}
    if Path(ECO_RECORDS).exists():
        with open(ECO_RECORDS, newline="", encoding="utf-8") as f:
            names |= {r.get("recordist") or "" for r in csv.DictReader(f) if r.get("eco_part") != "train"}
    return {unit_key(n): n for n in sorted(names) if n and n.strip()}


def check_held_units(view, records):
    """Stop when an extra-cache recording, train or dev, has a unit whose unit_key is a held recordist's
    (held_recordists). `records` are the trainer's records before the extra caches' own are merged in."""
    held = held_recordists(view, records)
    bad = sorted(k for k, r in view.extra_records.items() if unit_key(r["person"]) in held)
    if bad:
        units = sorted({view.extra_records[k]["person"] for k in bad})
        raise SystemExit(f"refused: {len(bad)} extra-cache recordings are by held recordists (fold-1 val or test, "
                         f"ECOSoundSet outside ECO-train), e.g. {bad[:3]} of the units {units[:3]}")


def link_units(view, records):
    """The extra caches' units against the recordists of the view's other train recordings (fold-1 train and
    ECO-train), compared by unit_key. Stops when a dev unit is such a recordist. Returns (records in which every
    extra train recording of such a unit has that recordist as its person, so recordist draws see one person;
    {"units": the units linked, "recordings": their train recordings}). With several recordists under one key,
    the first in sorted order is taken."""
    extra, people = view.extra_records, {}
    for k in view.recordings("train"):
        if k not in extra:
            people.setdefault(unit_key(records[k]["person"]), set()).add(records[k]["person"])
    dev = sorted({r["person"] for r in extra.values() if r["part"] == "dev" and unit_key(r["person"]) in people})
    if dev:
        raise SystemExit(f"refused: {len(dev)} dev units are recordists of fold-1 train or ECO-train, "
                         f"e.g. {dev[:3]}")
    out, units, n = dict(records), set(), 0
    for k, r in extra.items():
        same = people.get(unit_key(r["person"]))
        if r["part"] == "train" and same:
            out[k] = {**records[k], "person": min(same)}
            units.add(r["person"])
            n += 1
    return out, {"units": len(units), "recordings": n}


def ids_sha(recs):
    """Fingerprint of a recording list, in order."""
    return tf._sha("\n".join(recs).encode())


def extra_fingerprints(extras):
    """{NAME_meta_sha, NAME_index_sha, NAME_records_sha} of each (name, folder)."""
    return {f"{name}_{key}_sha": tf._sha((Path(root) / file).read_bytes()) for name, root in extras
            for key, file in (("meta", "meta.json"), ("index", "index.csv"), ("records", EXTRA_RECORDS))}


def check_train(cache, recs, records):
    """Stop unless every recording of recs may be drawn: part "train" in the view, and "train" again in its own
    records (eco_part for an ECO recording, part for an extra cache's)."""
    cache_of, extra = getattr(cache, "cache_of", {}), getattr(cache, "extra_records", {})
    for k in recs:
        src = cache_of.get(k, "v3")
        if cache.part.get(k) != "train" or (src == "eco" and records[k].get("eco_part") != "train") \
                or (k in extra and extra[k]["part"] != "train"):
            raise SystemExit(f"refused: {k} ({src}) is not a training recording")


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
    net = Flagship(t["fam_of_species"], t["base"], info["prior"], pretrained=None, group=readings_group(info))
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
    if v3info["settings"].get("group_readings"):     # load_v3 rebuilds the group head from this key
        settings["group_readings"] = v3info["settings"]["group_readings"]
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
