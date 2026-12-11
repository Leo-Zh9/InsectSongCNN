"""Build an extra cache (the v3 cache layout plus records.csv) from one source's spectrogram shards and the
selection file.

    uv run --offline python -I model/cache_ext.py --name inat --source inaturalist --train-cap 200 --dev-limit 30

Input: a prepare folder (--shards, default data/.cache/expand/<name>/) holding spectrograms/, clips.csv and
prepare_failures.csv as data/prepare_data.py wrote them, and the selection file (--selection) with one row per
selected recording and the columns recording_id, source, part (train or dev), priority (an integer, lowest
first), species, unit, licence, lossless (1 or 0), and optionally a temperature column named by
--temperature-column. Only the rows whose source equals --source are read. With --temperature-column the
file must also have the column temp_parsed, and a row of the source that has a temperature must have
temp_parsed 1 and a value from 0 to 50 (degrees Celsius), or the build stops. --selection defaults to the
frozen file, experiments/expand_data/frozen/selection.csv.

clips.csv must list each recording once: its rows together, in one shard, each start once. A recording that
comes back after another one, sits in two shards or repeats a start stops the build.

What is taken, per species and part, in priority order (ties by recording id): a recording that has at least one
song window (the song rule of data/song_rule.py, as v3), until --train-cap train recordings or --dev-limit dev
recordings of the species are in. A recording with no song window or a decode failure does not count toward the
cap or the limit. Only the cache named "inat" may hold dev recordings; any other name stops on a dev row. A
selected id that is listed in the fold-1 split file, or a species outside fold-1 train's list, stops the build.

--cap-used FILE [FILE ...] names the used.csv of caches built earlier from the same source: their used train
recordings count toward --train-cap per species before any of this selection's, so a cache of late rows keeps the
cap of the source as a whole (DECISIONS D10: a late row comes after the frozen rows of its species, which the earlier
cache already took). A species whose earlier count reaches the cap takes nothing here.

--drop-windows FILE names a csv with the columns recording_id, start_s, flag (data/speech_flag.py writes one
per source as speech_windows.csv). A stored window whose recording and start are listed with flag 1 is a
flagged window. With a list:
- a flagged song window is left out before anything is counted, so it is never cached;
- a recording's backgrounds (the 10th percentiles the cache subtracts) come from its stored windows that are
  not flagged. Only a recording whose every stored window is flagged would fall back to all of them, and
  such a recording has no window to cache;
- in a recording with a flagged window, a song window stays only if it still passes the song rule against the
  background of the windows that are not flagged: the rule's statistic was measured by prepare_data.py
  against a background over all windows, and a spoken announcement has a lower noise level than the field
  recording after it, so steady field noise can pass. The background (each bin's median over the live
  frames) and the statistic (prepare_data.excess_p99) are recomputed from the stored float16 windows;
  prepare took the median before rounding to float16, so the recomputed statistic can differ from
  prepare's by the rounding of the background (see check_recompute);
- a recording left with no song window counts as "no usable window", not toward the cap or the limit;
- every row of the list (flag 1 or 0) that names a recording of clips.csv must name one of its stored
  windows. A row that does not is unmatched, which is what a list on another clock looks like (the tape's
  time where clips.csv counts from the span's start), and the build stops unless --allow-unmatched-drops.
  Rows of recordings that are not in clips.csv are ignored.
Without a list nothing of this applies and the files are as before.

Writes --out (default <shards>/v3):
- index.csv, spec.npy, env.npy, meta.json: as model.cache_v3.build writes them, song windows only, every
  window minus backgrounds taken over all of the recording's stored windows (with a drop list: over those
  that are not flagged). index.csv's part is "train" for a
  train recording and "val" for a dev recording; train recordings come first, each part sorted by id.
  meta.json's standardisation is replaced by v3's (the cache's own is kept under "norm_own"). meta.json
  also holds selection_sha256 (the source's selection rows as read) and options (the temperature column,
  the lossless-only switch, the drop list's name and hash, and whether unmatched rows were allowed).
- records.csv: one row per recording of index.csv, in index order, with the columns recording_id, species,
  unit, part (train or dev), source, lossless, temperature_c. temperature_c is blank unless
  --temperature-column is given; with --temperature-lossless-only it is also blank on lossy rows.
- used.csv: every selected recording of the source with used (1 or 0), song_windows (after the drop list
  and the song rule against the unflagged background), dropped_windows (song windows the drop list left out)
  and the reason: used, no song window, no usable window (song windows, none of them left), over the cap,
  over the dev limit, decode failure (detail: the failure's name), or not prepared. detail is
  "rule_failed=N" for a recording with N song windows that fail the rule against the unflagged background.

--dedup-pass FILE: every selected row of the source that --out does not already hold must be in the pass file
data/dedup.py check wrote, with verdict pass; without it the build stops before anything is read. Only a rebuild
whose selected ids are exactly the ids --out holds needs none.

The same inputs give the same index.csv, records.csv and used.csv, byte for byte. A recording that is neither
in clips.csv nor in prepare_failures.csv was not prepared; the build stops on one unless --allow-unprepared.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import song_rule  # noqa: E402
from model import cache_v3  # noqa: E402

EXPAND = ROOT / "data" / ".cache" / "expand"
SELECTION = ROOT / "experiments" / "expand_data" / "frozen" / "selection.csv"
SPLIT = ROOT / "data" / "splits" / "exp1_fold1.csv"
PROJECT_RECORDS = ROOT / "data" / "records.csv"
V3_META = cache_v3.OUT / "meta.json"
NAME = re.compile(r"[a-z][a-z0-9_]*$")
RESERVED = ("v3", "eco")
DEV_CACHES = ("inat",)
SPEC_SHAPE, ENV_SHAPE = (2, 129, 430), (8, 10000)
SELECTION_COLUMNS = ["recording_id", "source", "part", "priority", "species", "unit", "licence", "lossless"]
RECORD_COLUMNS = ["recording_id", "species", "unit", "part", "source", "lossless", "temperature_c"]
USED_COLUMNS = ["recording_id", "source", "part", "species", "priority", "song_windows", "dropped_windows",
                "used", "reason", "detail"]
DROP_COLUMNS = ["recording_id", "start_s", "flag"]
USED, NO_SONG, NO_USABLE, OVER_CAP, OVER_LIMIT, FAILED, NOT_PREPARED = (
    "used", "no song window", "no usable window", "over the cap", "over the dev limit", "decode failure",
    "not prepared")
LOSSLESS = {"1": "1", "0": "0", "true": "1", "false": "0"}
TEMPERATURE_RANGE = (0.0, 50.0)
TEMPERATURE_PARSED = "temp_parsed"
INDEX_PART = {"train": "train", "dev": "val"}


# ---------- inputs ----------

def class_species(records=PROJECT_RECORDS, split=SPLIT):
    """The species of fold-1 train rows. Only recording_id and species are read."""
    with open(split, newline="") as f:
        train = {r["recording_id"] for r in csv.DictReader(f) if r["split"] == "train"}
    with open(records, newline="", encoding="utf-8") as f:
        return {r["species"] for r in csv.DictReader(f) if r["recording_id"] in train}


def _is_number(text):
    try:
        return bool(np.isfinite(float(text)))
    except ValueError:
        return False


def split_ids(split=SPLIT):
    with open(split, newline="") as f:
        return {r["recording_id"] for r in csv.DictReader(f)}


def read_selection(path, source, temperature_column=None):
    """The selection rows of one source, checked and normalised: priority an int, lossless "1" or "0",
    temperature "" or a number as text, within TEMPERATURE_RANGE and marked as parsed."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        need = SELECTION_COLUMNS + ([temperature_column, TEMPERATURE_PARSED] if temperature_column else [])
        missing = [c for c in need if c not in cols]
        if missing:
            raise SystemExit(f"{path} lacks the columns {missing}")
        every = list(reader)
    rows, seen = [], set()
    every = [{c: (r.get(c) or "") for c in need} for r in every]
    for r in every:
        if r["source"] != source:
            continue
        k = r["recording_id"]
        lossless = LOSSLESS.get(r["lossless"].strip().lower())
        try:
            priority = int(r["priority"])
        except ValueError:
            raise SystemExit(f"{path}: {k} has the priority {r['priority']!r}")
        if not k or k in seen or r["part"] not in INDEX_PART or not r["species"] or not r["unit"] \
                or lossless is None:
            raise SystemExit(f"{path}: the row of {k!r} is repeated or malformed")
        seen.add(k)
        t = r[temperature_column].strip() if temperature_column else ""
        if t and not _is_number(t):
            raise SystemExit(f"{path}: {k} has the temperature {t!r}")
        if t and not TEMPERATURE_RANGE[0] <= float(t) <= TEMPERATURE_RANGE[1]:
            raise SystemExit(f"{path}: {k} has the temperature {t}, outside {TEMPERATURE_RANGE}")
        if t and r[TEMPERATURE_PARSED].strip() != "1":
            raise SystemExit(f"{path}: {k} has a temperature but {TEMPERATURE_PARSED} is "
                             f"{r[TEMPERATURE_PARSED]!r}, not 1")
        rows.append({"recording_id": k, "source": r["source"], "part": r["part"], "priority": priority,
                     "species": r["species"], "unit": r["unit"], "licence": r["licence"], "lossless": lossless,
                     "temperature": t})
    if not rows:
        raise SystemExit(f"{path} has no row with source {source!r}; it has "
                         f"{sorted({r['source'] for r in every})}")
    return rows


def read_drops(path):
    """A drop list: (recording_id, start in ms) -> 1 for a flagged window, 0 for a listed one that is not.
    A window listed twice stops."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in DROP_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} lacks the columns {missing}")
        drops = {}
        for r in reader:
            if r["flag"] not in ("0", "1") or not _is_number(r["start_s"]):
                raise SystemExit(f"{path}: the row of {r['recording_id']!r} at {r['start_s']!r} is malformed")
            at = (r["recording_id"], round(float(r["start_s"]) * 1000))
            if at in drops:
                raise SystemExit(f"{path}: {r['recording_id']!r} at {r['start_s']!r} is listed twice")
            drops[at] = int(r["flag"])
    return drops


def flagged_pairs(drops):
    return sorted(at for at, flag in drops.items() if flag)


def background_windows(stored, flagged):
    """The stored windows a recording's backgrounds are taken over: those that are not flagged, or all of
    them when every one is flagged. -> (windows, whether it fell back)."""
    flagged = set(flagged)
    clean = [x for x in stored if x not in flagged]
    return (clean, False) if clean else (list(stored), True)


def read_shards(folder, drops=None):
    """What prepare_data.py left in a prepare folder: recording_id -> its stored windows, its song windows
    (both as (shard, index), in clips.csv order; song windows in `drops` left out), the number of song windows
    left out, and its native rate; and recording_id -> failure name for the recordings that never decoded.
    `drops` is what read_drops gives. `unmatched` counts its rows (flag 1 or 0) that name a recording of
    clips.csv but none of its stored windows. `flagged`: recording_id -> its stored windows with flag 1 in
    `drops`, of any kind; `background`: recording_id -> the windows its
    backgrounds are taken over (background_windows); `fallback`: the recordings whose every stored window is
    flagged; `song_rows`: recording_id -> the clips.csv rows of its song windows, in the same order."""
    folder, drops = Path(folder), drops or {}
    with open(folder / "clips.csv", newline="") as f:
        clips = list(csv.DictReader(f))
    stored, song, native, dropped, seen = {}, {}, {}, Counter(), set()
    flagged, song_rows, items, last = {}, {}, set(), None
    for r, kind in zip(clips, song_rule.kinds(clips)):
        k, item = r["recording_id"], (int(r["shard"]), int(r["index"]))
        at = (k, round(float(r["start_s"]) * 1000))
        if k != last and k in stored:
            raise SystemExit(f"{folder / 'clips.csv'}: {k} is listed twice (its rows are not together)")
        if k in stored and stored[k][0][0] != item[0]:
            raise SystemExit(f"{folder / 'clips.csv'}: {k} is in the shards {stored[k][0][0]} and {item[0]}")
        if at in seen or item in items:
            raise SystemExit(f"{folder / 'clips.csv'}: {k} repeats the start {r['start_s']} or the window "
                             f"{item}")
        last = k
        items.add(item)
        seen.add(at)
        stored.setdefault(k, []).append(item)
        song.setdefault(k, [])
        song_rows.setdefault(k, [])
        is_flagged = drops.get(at) == 1
        if is_flagged:
            flagged.setdefault(k, []).append(item)
        if kind == "song" and is_flagged:
            dropped[k] += 1
        elif kind == "song":
            song[k].append(item)
            song_rows[k].append(r)
        native.setdefault(k, set()).add(int(r["native_sr"]))
    bad = sorted(k for k, v in native.items() if len(v) != 1)
    if bad:
        raise SystemExit(f"{bad[0]} has native rates {sorted(native[bad[0]])}")
    failed = {}
    path = folder / "prepare_failures.csv"
    if path.exists():
        with open(path, newline="") as f:
            failed = {r["recording_id"]: r["reason"] for r in csv.DictReader(f) if r["recording_id"] not in stored}
    background, fallback = {}, []
    for k, v in stored.items():
        background[k], fell = background_windows(v, flagged.get(k, ()))
        if fell:
            fallback.append(k)
    return {"stored": stored, "song": song, "native": {k: v.pop() for k, v in native.items()}, "failed": failed,
            "dropped": dict(dropped), "unmatched": sum(d not in seen and d[0] in stored for d in drops),
            "flagged": flagged, "background": background, "fallback": sorted(fallback), "song_rows": song_rows}


# ---------- the song rule against the unflagged background ----------

def rule_background(specs):
    """Each bin's median over the live frames of the given windows (m x F x T, as stored), as
    prepare_data.features takes it over all of a recording's windows, rounded to float16 as prepare stores
    it."""
    import prepare_data as pd
    frames = np.concatenate([np.asarray(x, dtype=np.float32) for x in specs], axis=1)
    live = frames.max(axis=0) > pd.FLOOR_DB
    bg = np.median(frames[:, live], axis=1) if live.any() else np.full(frames.shape[0], pd.FLOOR_DB)
    return bg.astype(np.float16)


def rule_statistics(spectro, background, windows):
    """The song rule's statistic of each of `windows`, against the rule's background taken over the windows
    `background` (both lists of (shard, index)): what prepare_data.py would have written had it stored only
    the background windows."""
    import prepare_data as pd
    sh = cache_v3.Shards(spectro)
    bg = rule_background([sh.get("spec", s)[i] for s, i in background])
    band = np.fft.rfftfreq(2 * (len(bg) - 1), 1 / pd.SR) >= pd.BAND_HZ
    return [pd.excess_p99(np.asarray(sh.get("spec", s)[i]), bg, band) for s, i in windows]


def recheck_song(folder, sh, rule=None, ids=None):
    """The song windows that still pass the song rule against the unflagged background, for the recordings
    with a flagged stored window (the others are returned as they are). -> (recording_id -> song windows,
    recording_id -> number of song windows that fail). ids: the recordings to look at (default all)."""
    rule = rule or song_rule.load_rule()
    if rule["stat"] != "excess_p99_db":
        raise SystemExit(f"the song rule's statistic is {rule['stat']!r}; only excess_p99_db can be recomputed "
                         f"from the shards")
    song, failed = dict(sh["song"]), {}
    for k in sorted(sh["flagged"]):
        if (ids is not None and k not in ids) or not sh["song"][k]:
            continue
        stats = rule_statistics(Path(folder) / "spectrograms", sh["background"][k], sh["song"][k])
        keep = [song_rule.is_song({**row, rule["stat"]: f"{v:.4f}"}, rule)
                for row, v in zip(sh["song_rows"][k], stats)]
        song[k] = [x for x, ok in zip(sh["song"][k], keep) if ok]
        if not all(keep):
            failed[k] = len(keep) - sum(keep)
    return song, failed


def check_recompute(folder, ids, rule=None):
    """How far the recomputed statistic is from the one in clips.csv when the background is taken over all
    stored windows, for the given recordings: the largest absolute difference in dB, and the number of
    windows whose song rule result differs. It measures what the float16 rounding costs."""
    rule = rule or song_rule.load_rule()
    folder = Path(folder)
    with open(folder / "clips.csv", newline="") as f:
        by = {}
        for r in csv.DictReader(f):
            if r["recording_id"] in ids:
                by.setdefault(r["recording_id"], []).append(r)
    worst, flips, n = 0.0, 0, 0
    for k in sorted(by):
        items = [(int(r["shard"]), int(r["index"])) for r in by[k]]
        for r, v in zip(by[k], rule_statistics(folder / "spectrograms", items, items)):
            worst = max(worst, abs(v - float(r[rule["stat"]])))
            flips += song_rule.is_song(r, rule) != song_rule.is_song({**r, rule["stat"]: f"{v:.4f}"}, rule)
            n += 1
    return {"recordings": len(by), "windows": n, "max_abs_diff_db": worst, "rule_flips": flips}


# ---------- the choice ----------

def read_cap_used(paths):
    """species -> train recordings used, over the used.csv files of earlier caches (used 1, part train)."""
    n = Counter()
    for path in paths or ():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in ("species", "part", "used") if c not in (reader.fieldnames or [])]
            if missing:
                raise SystemExit(f"{path} lacks the columns {missing}")
            n.update(r["species"] for r in reader if r["used"] == "1" and r["part"] == "train")
    return n


def choose(selection, song_count, failed, train_cap=None, dev_limit=None, dropped=None, rule_failed=None,
           taken_before=None):
    """One used.csv row per selected recording. song_count: recording_id -> song windows (after the drop
    list), for every recording in clips.csv; failed: recording_id -> failure name; dropped: recording_id ->
    song windows the drop list left out; rule_failed: recording_id -> song windows that fail the rule against
    the unflagged background. The cap and the limit are counted per species over the recordings taken, in
    priority order (ties by id), so a recording without a song window uses none of them. taken_before: species
    -> train recordings an earlier cache of the source used, counted toward the cap first (--cap-used)."""
    dropped, rule_failed = dropped or {}, rule_failed or {}
    limit = {"train": train_cap, "dev": dev_limit}
    full = {"train": OVER_CAP, "dev": OVER_LIMIT}
    taken, out = Counter({("train", s): n for s, n in (taken_before or {}).items()}), []
    for r in sorted(selection, key=lambda r: (r["part"], r["species"], r["priority"], r["recording_id"])):
        k, group = r["recording_id"], (r["part"], r["species"])
        detail = f"rule_failed={rule_failed[k]}" if rule_failed.get(k) else ""
        if k in song_count:
            if song_count[k] == 0:
                reason = NO_USABLE if dropped.get(k) or rule_failed.get(k) else NO_SONG
            elif limit[r["part"]] is not None and taken[group] >= limit[r["part"]]:
                reason = full[r["part"]]
            else:
                reason = USED
                taken[group] += 1
        elif k in failed:
            reason, detail = FAILED, failed[k]
        else:
            reason = NOT_PREPARED
        out.append({"recording_id": k, "source": r["source"], "part": r["part"], "species": r["species"],
                    "priority": r["priority"], "song_windows": song_count.get(k, ""),
                    "dropped_windows": dropped.get(k, 0) if k in song_count else "",
                    "used": int(reason == USED), "reason": reason, "detail": detail})
    return sorted(out, key=lambda r: r["recording_id"])


def make_plan(used, shards):
    """The plan model.cache_v3.build takes: train recordings, then dev recordings (index part "val"), each
    sorted by id. A plan row's "stored" is what cache_v3 takes the backgrounds over: the recording's stored
    windows, without the flagged ones when there is a drop list."""
    plan = []
    for part in ("train", "dev"):
        for r in used:
            if r["used"] and r["part"] == part:
                k = r["recording_id"]
                plan.append({"recording_id": k, "part": INDEX_PART[part], "stored": shards["background"][k],
                             "song": shards["song"][k], "native_sr": shards["native"][k]})
    return plan


def record_rows(plan, selection, temperature_lossless_only=False):
    by_id = {r["recording_id"]: r for r in selection}
    rows = []
    for p in plan:
        r = by_id[p["recording_id"]]
        t = "" if temperature_lossless_only and r["lossless"] != "1" else r["temperature"]
        rows.append({"recording_id": r["recording_id"], "species": r["species"], "unit": r["unit"],
                     "part": r["part"], "source": r["source"], "lossless": r["lossless"], "temperature_c": t})
    return rows


def csv_text(columns, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- the contract ----------

def check(out, name, species=None, spec_shape=SPEC_SHAPE, env_shape=ENV_SHAPE, v3_meta=V3_META):
    """Stop unless the folder is an extra cache as model.finetune_eco reads one. Returns its counts."""
    out = Path(out)
    if not NAME.match(name) or name in RESERVED:
        raise SystemExit(f"cache name {name!r}: lower case, and not one of {RESERVED}")
    with open(out / "index.csv", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != cache_v3.INDEX_COLUMNS:
            raise SystemExit(f"{out}: index.csv has the columns {reader.fieldnames}")
        index = list(reader)
    n = len(index)
    if [int(r["row"]) for r in index] != list(range(n)) or {r["part"] for r in index} - {"train", "val"}:
        raise SystemExit(f"{out}: index.csv rows are out of order or hold a part other than train and val")
    part, wins = {}, Counter()
    for r in index:
        if part.setdefault(r["recording_id"], r["part"]) != r["part"] or int(r["pos"]) != wins[r["recording_id"]]:
            raise SystemExit(f"{out}: index.csv rows of {r['recording_id']} disagree")
        wins[r["recording_id"]] += 1
    if any(int(r["n_win"]) != wins[r["recording_id"]] for r in index):
        raise SystemExit(f"{out}: index.csv n_win does not match the rows")
    for file, shape in (("spec.npy", spec_shape), ("env.npy", env_shape)):
        a = np.load(out / file, mmap_mode="r")
        if a.shape != (n, *shape) or a.dtype != np.float16:
            raise SystemExit(f"{out}: {file} is {a.dtype} {a.shape}, not float16 {(n, *shape)}")
    with open(out / "records.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != RECORD_COLUMNS:
            raise SystemExit(f"{out}: records.csv has the columns {reader.fieldnames}")
        records = list(reader)
    ids = [r["recording_id"] for r in records]
    if len(set(ids)) != len(ids) or set(ids) != set(part):
        raise SystemExit(f"{out}: records.csv and index.csv list different recordings, or one twice")
    for r in records:
        k = r["recording_id"]
        if r["part"] not in INDEX_PART or INDEX_PART[r["part"]] != part[k]:
            raise SystemExit(f"{out}: records.csv and index.csv disagree on the part of {k}")
        if not r["species"] or not r["unit"] or r["lossless"] not in ("0", "1"):
            raise SystemExit(f"{out}: the records row of {k} is malformed")
        if species is not None and r["species"] not in species:
            raise SystemExit(f"{out}: {k} has the species {r['species']!r}, which is not in the class list")
        if r["temperature_c"] and not _is_number(r["temperature_c"]):
            raise SystemExit(f"{out}: {k} has the temperature {r['temperature_c']!r}")
    dev = sum(r["part"] == "dev" for r in records)
    if dev and name not in DEV_CACHES:
        raise SystemExit(f"{out}: {dev} dev recordings, but only {DEV_CACHES} may hold a dev part")
    meta = json.loads((out / "meta.json").read_text())
    if meta["norm"] != json.loads(Path(v3_meta).read_text())["norm"]:
        raise SystemExit(f"{out}: meta.json does not carry v3's standardisation")
    return {"recordings": len(records), "train_recordings": len(records) - dev, "dev_recordings": dev,
            "windows": n, "train_windows": sum(r["part"] == "train" for r in index),
            "species": len({r["species"] for r in records}),
            "lossless": sum(r["lossless"] == "1" for r in records),
            "with_temperature": sum(bool(r["temperature_c"]) for r in records)}


# ---------- the build ----------

def build(name, shards, selection, out, source, train_cap=None, dev_limit=None, temperature_column=None,
          temperature_lossless_only=False, allow_unprepared=False, species=None, held_ids=(),
          v3_meta=V3_META, drop_windows=None, allow_unmatched_drops=False, cap_used=None, **build_kw):
    """Write the extra cache `name` into `out`. Returns check()'s counts plus the used.csv reason counts and,
    with a drop list, what it did: over the used recordings, the song windows it left out (dropped_windows),
    the flagged stored windows left out of the backgrounds, and the recordings whose backgrounds fell back to
    all stored windows; over the selected recordings, the song windows that fail the rule against the
    unflagged background, the recordings they are in, and how many of those lost every song window."""
    shards, out = Path(shards), Path(out)
    if not NAME.match(name) or name in RESERVED:
        raise SystemExit(f"cache name {name!r}: lower case, and not one of {RESERVED}")
    sel = read_selection(selection, source, temperature_column)
    dev = [r["recording_id"] for r in sel if r["part"] == "dev"]
    if dev and name not in DEV_CACHES:
        raise SystemExit(f"{len(dev)} dev rows for the cache {name!r}, but only {DEV_CACHES} may hold a dev part")
    held = sorted({r["recording_id"] for r in sel} & set(held_ids))
    if held:
        raise SystemExit(f"{len(held)} selected ids are in the split file, e.g. {held[:3]}")
    if species is not None:
        other = sorted({r["species"] for r in sel} - set(species))
        if other:
            raise SystemExit(f"{len(other)} selected species are not in the class list, e.g. {other[:3]}")
    drops = read_drops(drop_windows) if drop_windows else {}
    sh = read_shards(shards, drops)
    if sh["unmatched"] and not allow_unmatched_drops:
        raise SystemExit(f"{sh['unmatched']} rows of {drop_windows} name a recording of clips.csv but none of "
                         f"its stored windows; the list may be on another clock. Pass --allow-unmatched-drops "
                         f"to go on")
    rule_failed = {}
    if drop_windows:
        sh["song"], rule_failed = recheck_song(shards, sh, ids={r["recording_id"] for r in sel})
    if cap_used and train_cap is None:
        raise SystemExit("--cap-used counts toward --train-cap; give the cap")
    before = read_cap_used(cap_used)
    used = choose(sel, {k: len(v) for k, v in sh["song"].items()}, sh["failed"], train_cap, dev_limit,
                  sh["dropped"], rule_failed, before)
    reasons = Counter(r["reason"] for r in used)
    if reasons[NOT_PREPARED] and not allow_unprepared:
        ids = [r["recording_id"] for r in used if r["reason"] == NOT_PREPARED]
        raise SystemExit(f"{len(ids)} selected recordings are neither in clips.csv nor in prepare_failures.csv, "
                         f"e.g. {ids[:3]}; prepare them, or pass --allow-unprepared")
    plan = make_plan(used, sh)
    if not any(p["part"] == "train" for p in plan):
        raise SystemExit("no train recording with a song window")
    records_text = csv_text(RECORD_COLUMNS, record_rows(plan, sel, temperature_lossless_only))
    used_text = csv_text(USED_COLUMNS, used)
    about = {"name": name, "source": source, "train_cap": train_cap, "dev_limit": dev_limit,
             "plan_sha256": _sha(json.dumps(plan, sort_keys=True))}
    if cap_used:
        about["cap_used"] = [{"file": str(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                             for p in cap_used]
        about["cap_used_species"] = dict(sorted(before.items()))
    drop_counts = {}
    if drop_windows:
        about["drop_windows_sha256"] = _sha(json.dumps(flagged_pairs(drops)))
        about["backgrounds"] = "stored windows that are not flagged"
        about["song_rule"] = "re-applied against the unflagged background where a window is flagged"
        in_cache = [r["recording_id"] for r in used if r["used"]]
        drop_counts = {"dropped_windows": sum(r["dropped_windows"] or 0 for r in used if r["used"]),
                       "drop_rows_unmatched": sh["unmatched"],
                       "flagged_windows_out_of_backgrounds": sum(
                           len(sh["flagged"].get(k, ())) for k in in_cache if k not in sh["fallback"]),
                       "recordings_with_a_flagged_window": sum(k in sh["flagged"] for k in in_cache),
                       "background_fallback_recordings": sum(k in sh["fallback"] for k in in_cache),
                       "rule_failed_windows": sum(rule_failed.values()),
                       "rule_failed_recordings": len(rule_failed),
                       "rule_failed_lost_every_window": sum(not sh["song"][k] for k in rule_failed)}
    cache_v3.build(out, shards / "spectrograms", plan, about, **build_kw)
    meta = json.loads((out / "meta.json").read_text())
    meta.setdefault("norm_own", meta["norm"])
    meta["norm"] = json.loads(Path(v3_meta).read_text())["norm"]
    meta["records_sha256"], meta["used_sha256"] = _sha(records_text), _sha(used_text)
    meta["selection_sha256"] = _sha(csv_text(list(sel[0]), sel))
    meta["options"] = {"temperature_column": temperature_column,
                       "temperature_lossless_only": bool(temperature_lossless_only),
                       "drop_windows": Path(drop_windows).name if drop_windows else None,
                       "drop_windows_sha256": about.get("drop_windows_sha256"),
                       "allow_unmatched_drops": bool(allow_unmatched_drops)}
    cache_v3._write_atomic(out / "meta.json", json.dumps(meta, indent=1))
    cache_v3._write_atomic(out / "records.csv", records_text)
    cache_v3._write_atomic(out / "used.csv", used_text)
    return {**check(out, name, species, v3_meta=v3_meta, **_shapes(out)), "reasons": dict(sorted(reasons.items())),
            **drop_counts}


def _shapes(out):
    """The window shapes the cache was built with (the real ones unless the shards were small test shards)."""
    meta = json.loads((Path(out) / "meta.json").read_text())
    return {"spec_shape": tuple(meta["spec_shape"][1:]), "env_shape": tuple(meta["env_shape"][1:])}


def require_dedup(out, selection, source, pass_file):
    """Every selected row of the source that --out does not already hold must have passed the duplicate filter
    (data/dedup.py check). The check is skipped only when the selected ids are exactly the ids --out's records.csv
    holds: those rows were audited with the held caches (data/dedup.py audit). A selection that adds even one row
    to an existing cache needs the pass file for the rows it adds."""
    with open(selection, newline="", encoding="utf-8") as f:
        ids = [r["recording_id"] for r in csv.DictReader(f) if r.get("source") == source]
    held = set()
    rec = Path(out) / "records.csv"
    if rec.exists():
        with open(rec, newline="", encoding="utf-8") as f:
            held = {r["recording_id"] for r in csv.DictReader(f)}
        if set(ids) == held:
            return
    import dedup
    dedup.require_pass([i for i in ids if i not in held], pass_file)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="the cache's name in the trainer (inat, bioacoustica, xc)")
    ap.add_argument("--source", help="the selection file's source value for this cache (default: the name)")
    ap.add_argument("--shards", type=Path, help="the prepare folder (default data/.cache/expand/<name>)")
    ap.add_argument("--selection", type=Path, default=SELECTION,
                    help="default experiments/expand_data/frozen/selection.csv")
    ap.add_argument("--out", type=Path, help="default <shards>/v3")
    ap.add_argument("--train-cap", type=int, help="train recordings per species at most")
    ap.add_argument("--dev-limit", type=int, help="dev recordings per species at most")
    ap.add_argument("--temperature-column", help="selection column written as temperature_c (default: none)")
    ap.add_argument("--temperature-lossless-only", action="store_true",
                    help="leave temperature_c blank on lossy rows")
    ap.add_argument("--allow-unprepared", action="store_true",
                    help="list selected recordings that were never prepared in used.csv and go on")
    ap.add_argument("--cap-used", type=Path, nargs="+",
                    help="used.csv of earlier caches of the source: their used train recordings count toward the cap")
    ap.add_argument("--drop-windows", type=Path,
                    help="csv of recording_id, start_s, flag: song windows flagged 1 are left out")
    ap.add_argument("--allow-unmatched-drops", action="store_true",
                    help="go on when rows of the drop list name no stored window of their recording")
    ap.add_argument("--workers", type=int, default=cache_v3.WORKERS)
    ap.add_argument("--dedup-pass", type=Path,
                    help="data/dedup.py's pass file; required unless the selected ids are exactly those --out holds")
    a = ap.parse_args(argv)
    shards = a.shards or EXPAND / a.name
    out = a.out or shards / "v3"
    require_dedup(out, a.selection, a.source or a.name, a.dedup_pass)
    species = class_species()
    res = build(a.name, shards, a.selection, out, a.source or a.name, a.train_cap, a.dev_limit,
                a.temperature_column, a.temperature_lossless_only, a.allow_unprepared,
                species=species, held_ids=split_ids(), drop_windows=a.drop_windows,
                allow_unmatched_drops=a.allow_unmatched_drops, cap_used=a.cap_used, workers=a.workers)
    check(out, a.name, species)        # with the real window shapes
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
