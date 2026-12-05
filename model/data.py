"""Step 9 data: a frozen window index, memory-mapped datasets, recording-balanced sampling.

The index is built from a snapshot of clips.csv taken when a run starts, so windows the
running download adds later never enter it, and every shard it references is checked
first. Train recordings are the split file's train rows that have at least one song window;
val recordings are the val rows of the split's scored list (splits/scored/<name>.csv, the
approved step 7.8 population) that have one. Baselines and evaluation use the same populations.

Inputs (PLAN step 9 and "V1 additions"):
- spectrogram models (A, B): the window's dB spectrogram minus its recording's background,
  standardised per frequency bin with train statistics;
- envelope model (C): env in dB plus octave bands 2-4, 4-8 and 8-16 kHz, standardised per
  channel with train statistics.
Statistics come from a fixed random sample of train windows (seed 0), kept with the model.

Claim 2c controls (step 10 plan, P3): the population is the recordings with both song windows
and low-song windows (below the song threshold and not mostly digital silence; not verified
song-free). Each gets k = min(song, low-song) windows of each kind, drawn per recording with a
fixed seed, so the background ("bg") and matched song ("matched") models see the same
recordings with the same number of windows each.
"""
import csv
import shutil
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPECTRO = DATA / "spectrograms"
SPLITS = DATA / "splits"
ENV_FLOOR_DB = -100.0
OCT_BANDS_USED = (1, 2, 3)          # 2-4, 4-8, 8-16 kHz: present at every native rate seen
NORM_SAMPLE = 1_000


def snapshot_clips(src, dst):
    """Copy clips.csv as it is now; the copy is the run's frozen window list."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    return dst


def _song_rule():
    import sys
    sys.path.insert(0, str(DATA))
    import song_rule
    return song_rule


def song_rows(clips_path):
    song_rule = _song_rule()
    rows = list(csv.DictReader(open(clips_path)))
    return [r for r, k in zip(rows, song_rule.kinds(rows)) if k == "song"]


def clip_windows(clips_path):
    """recording_id -> {"song": items, "low_song": items}, in clips.csv order. Low-song windows
    fail the song rule and are not mostly digital silence."""
    song_rule = _song_rule()
    rule = song_rule.load_rule()
    rows = list(csv.DictReader(open(clips_path)))
    out = defaultdict(lambda: {"song": [], "low_song": []})
    for r, k in zip(rows, song_rule.kinds(rows, rule)):
        item = (int(r["shard"]), int(r["index"]), int(r["bg_index"]))
        if k == "song":
            out[r["recording_id"]]["song"].append(item)
        elif float(r["digital_silence_frac"]) < rule["silence_max"]:
            out[r["recording_id"]]["low_song"].append(item)
    return dict(out)


def matched(wins, seed=0):
    """Recordings with both kinds -> k = min(song, low-song) windows of each kind, drawn without
    replacement from a generator seeded by (seed, recording id), kept in clips order."""
    out = {}
    for k, w in wins.items():
        s, b = w["song"], w["low_song"]
        if s and b:
            n = min(len(s), len(b))
            rng = np.random.default_rng((seed, zlib.crc32(k.encode())))
            out[k] = {"song": [s[i] for i in sorted(rng.choice(len(s), n, replace=False))],
                      "low_song": [b[i] for i in sorted(rng.choice(len(b), n, replace=False))]}
    return out


def check_shards(items, spectro, kinds):
    """Every referenced shard file exists and holds the referenced row."""
    need = defaultdict(int)
    for shard, idx, bgi in items:
        need[(shard, "w")] = max(need[(shard, "w")], idx + 1)
        need[(shard, "r")] = max(need[(shard, "r")], bgi + 1)
    for (shard, what), n in need.items():
        for kind in kinds[what]:
            a = np.load(spectro / f"{kind}_{shard:05d}.npy", mmap_mode="r")
            if a.shape[0] < n:
                raise SystemExit(f"{kind}_{shard:05d}.npy has {a.shape[0]} rows, clips.csv needs {n}")


CONTROLS = (None, "bg", "matched")


def scored_ids(split_name, part):
    """The ids of one part ("val" or "test") of a split's scored list, in list order."""
    path = SPLITS / "scored" / f"{split_name}.csv"
    return [r["recording_id"] for r in csv.DictReader(open(path)) if r["split"] == part]


class Index:
    """Train and val recordings of one split file and their song windows; with control "bg"
    or "matched", the recordings with both kinds and their k matched low-song or song windows."""

    def __init__(self, split_name, clips_path, records, spectro=SPECTRO, kinds=None, control=None):
        if control not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}")
        split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(SPLITS / f"{split_name}.csv"))}
        scored_val = scored_ids(split_name, "val")
        cw = clip_windows(clips_path)
        if control is None:
            wins = {k: w["song"] for k, w in cw.items()}
        else:
            wins = {k: w["low_song" if control == "bg" else "song"] for k, w in matched(cw).items()}
        self.control = control
        self.records, self.items, self.rec_items = {}, [], {}
        for part in ("train", "val"):
            ids = sorted(k for k, s in split.items() if s == part and k in records and wins.get(k)
                         and (part == "train" or k in scored_val))
            self.records[part] = [records[k] for k in ids]
            for k in ids:
                start = len(self.items)
                self.items.extend(wins[k])
                self.rec_items[k] = list(range(start, len(self.items)))
        self.item_rec = [None] * len(self.items)
        for k, idxs in self.rec_items.items():
            for i in idxs:
                self.item_rec[i] = k
        check_shards(self.items, spectro, kinds or {"w": ("spec", "env", "oenv"), "r": ("bg",)})

    def windows(self, part):
        return [i for r in self.records[part] for i in self.rec_items[r["recording_id"]]]


# ---------- datasets ----------

class _Maps:
    def __init__(self, spectro):
        self.spectro, self.maps = str(spectro), {}

    def get(self, kind, shard):
        key = (kind, shard)
        if key not in self.maps:
            self.maps[key] = np.load(f"{self.spectro}/{kind}_{shard:05d}.npy", mmap_mode="r")
        return self.maps[key]


def spec_input(maps, item):
    shard, idx, bgi = item
    return maps.get("spec", shard)[idx].astype(np.float32) - \
        maps.get("bg", shard)[bgi].astype(np.float32)[:, None]


def env_input(maps, item):
    shard, idx, _ = item
    env = maps.get("env", shard)[idx].astype(np.float32)
    env_db = np.maximum(20 * np.log10(np.maximum(env, 1e-30)), ENV_FLOOR_DB)
    bands = maps.get("oenv", shard)[idx][list(OCT_BANDS_USED)].astype(np.float32)
    # A band the native rate cannot hold is stored as NaN; it is an empty band, so it reads
    # as the floor (no signal), the same cue the spectrogram shows as floor-level bins.
    bands = np.nan_to_num(bands, nan=ENV_FLOOR_DB, posinf=ENV_FLOOR_DB, neginf=ENV_FLOOR_DB)
    return np.concatenate([env_db[None], bands], axis=0)


INPUTS = {"spec": spec_input, "env": env_input}


def norm_stats(items, kind, spectro=SPECTRO, n=NORM_SAMPLE, seed=0):
    """Per-row (frequency bin or channel) mean and std over a seeded sample of windows."""
    maps = _Maps(spectro)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(items), min(n, len(items)), replace=False)
    s = ss = None
    count = 0
    for i in pick:
        x = INPUTS[kind](maps, items[i]).astype(np.float64)
        if s is None:
            s, ss = np.zeros(x.shape[0]), np.zeros(x.shape[0])
        s += x.sum(axis=1)
        ss += (x * x).sum(axis=1)
        count += x.shape[1]
    mean = s / count
    std = np.sqrt(np.maximum(ss / count - mean ** 2, 0)) + 1e-6
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise SystemExit(f"{kind} normalisation is not finite: an input holds NaN or inf")
    return mean.astype(np.float32), std.astype(np.float32)


class Windows(Dataset):
    """Item i -> (input tensor, i). Labels stay in the main process, keyed by item."""

    def __init__(self, items, kind, mean, std, spectro=SPECTRO):
        self.items, self.kind, self.spectro = items, kind, spectro
        self.mean, self.std = mean[:, None], std[:, None]
        self.maps = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.maps is None:
            self.maps = _Maps(self.spectro)
        x = (INPUTS[self.kind](self.maps, self.items[i]) - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        return (x[None] if self.kind == "spec" else x), i


# ---------- sampling ----------

class BalancedBatches(Sampler):
    """Each draw picks a train recording uniformly, then one of its windows uniformly, so a
    recording with 12 windows weighs as much as one with 1. An epoch is n_draws draws."""

    def __init__(self, rec_windows, n_draws, batch_size=32, seed=0):
        self.rec_windows = [list(w) for w in rec_windows]
        self.n_batches = n_draws // batch_size
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def draw(self, rng, n):
        recs = rng.integers(0, len(self.rec_windows), n)
        return [self.rec_windows[r][rng.integers(0, len(self.rec_windows[r]))] for r in recs]

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        for _ in range(self.n_batches):
            yield self.draw(rng, self.batch_size)


class PairBatches(BalancedBatches):
    """Model B: each batch is n_single balanced draws, then n_pairs pairs as consecutive
    items. A pair is two train recordings of one (species, recordist) cell from different
    leak groups; the cell is drawn uniformly among cells that have 2 or more groups."""

    def __init__(self, rec_windows, records, n_draws, batch_size=32, n_pairs=8, seed=0):
        super().__init__(rec_windows, n_draws, batch_size, seed)
        self.n_pairs, self.n_single = n_pairs, batch_size - 2 * n_pairs
        by = defaultdict(lambda: defaultdict(list))
        for j, r in enumerate(records):
            by[(r["species"], r["person"])][r["group"]].append(j)
        self.cells = [list(g.values()) for g in by.values() if len(g) >= 2]
        if not self.cells:
            raise SystemExit("no (species, recordist) cell has train recordings from 2 leak groups")

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        for _ in range(self.n_batches):
            batch = self.draw(rng, self.n_single)
            for _ in range(self.n_pairs):
                groups = self.cells[rng.integers(0, len(self.cells))]
                a, b = rng.choice(len(groups), 2, replace=False)
                for g in (groups[a], groups[b]):
                    rec = g[rng.integers(0, len(g))]
                    w = self.rec_windows[rec]
                    batch.append(w[rng.integers(0, len(w))])
            yield batch
