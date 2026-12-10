"""The noise pool pass of notes/DECISIONS.md D9 (10 Dec lines): one pass over the fold-1, iNaturalist and
xeno-canto shards, written beside the caches before the shards go (D34).

    nice -n 10 uv run --offline python data/noise_pool.py            # writes data/.cache/noise_d9/

Nothing here chooses a rule: the stratum, the prominence cut, the cap and the donor lists are D9's.

Donor recordings (donor_kind). A recording is a donor only through the line the cache build has for it:
- fold-1: a recording of the v3 cache's index with part train, which the split file must also call train;
- iNaturalist: a used.csv row with part train and the reason "used" (cached), "over the cap" or "no song window";
- the added xeno-canto rows: a used.csv row with part train and the reason "used" (cached).
Never a val, test or dev row, a row without a build line, a BioAcoustica tape or an ECOSoundSet recording. D9
names the uncached iNaturalist rows and no uncached xeno-canto row, and its own count for xeno-canto (883
windows) is of the cached rows, so the xeno-canto train rows that have a build line and no song window are not
donors; the pass counts their stratum windows and prints the count.

(a) The pool of stored windows. Candidates: every stored window of a donor that scores STRATUM[0] to under
STRATUM[1] dB by the song rule's statistic (clips.csv) and is not mostly digital silence (the rule's
silence_max). For every candidate the narrow-band prominence of experiments/diversity is computed from the
shard (model.diversity_read.prominence: the window's time-median spectrum minus its own running median over
+-PROM_HALF bins, largest value above 2 kHz); a window at PROM_MAX dB or more is out. Of what is left at most
CAP windows a recordist stay, the least prominent first (ties: source, recording id, start). A recordist is the
trainer's: a fold-1 person as written, every name holding "Poveda" one recordist (train_flagship.recordist);
an extra cache's unit as written, or the fold-1 train person it links to by create_splits.name_key
(finetune_eco.link_units, against fold-1 train only).

(b) Backgrounds for the second kind of noise, for every cached donor (fold-1 train, iNaturalist train, the added
xeno-canto rows): bg, the shard's background spectrum (each bin's median over the recording's live frames, dB
relative to full scale, as prepare_data wrote it); song_level, the recording's song level as the record
defines it (the 99th percentile of the cache's channel 0, median over the recording's first four cached
windows), recomputed from the shards; p10 and level, the two values the cache subtracted (each bin's 10th
percentile over the live frames of all stored windows, and its mean over bins, cache_v3's spec_background), so
a cached window plus level is on the absolute scale again; env_p10, the envelope backgrounds the cache
subtracted; env_median, the median band levels (per envelope channel, the median over the live samples of all
stored windows, dB relative to full scale; channel 0 is 20 log10 of the broadband envelope, channels 1-7 the
octave bands); prominence, the prominence of bg. A background at PROM_MAX dB or more is marked not eligible.

Checks made on the way, each stopping the pass: fold-1's clips.csv is the one the v3 cache was built from; every
candidate's score recomputed from the shard equals clips.csv's (SCORE_ATOL); p10 minus level equals channel 1
minus channel 0 of the recording's first cached window (CACHE_ATOL).

Files (OUT, git-ignored, a new folder beside the caches that this pass alone writes; recordists appear only as
numbers, in the sorted order of their keys):
- candidates.csv: every candidate with its score, prominence and fate (kept, prominence, cap);
- pool.csv, pool_spec.npy, pool_env.npy, pool_oenv.npy, pool_bg.npy: the kept windows as the shards hold them
  (float16: 129 x 3442 dB spectrogram, 10000 envelope samples, 8 x 10000 octave-band dB) and their recordings'
  background spectra, rows in pool.csv's order;
- donors.npz: the arrays of (b), one row per cached donor, sorted by source and recording id;
- meta.json: the counts printed, the rule's numbers and the hashes of the inputs. Present only when complete.
- parts/: one file per source, so a rerun does not read a finished source again.
The same inputs give the same files. Only counts are printed. Nothing is read from the network and nothing is
written outside OUT.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import prepare_data  # noqa: E402
import song_rule  # noqa: E402
from model import cache_v3, paths  # noqa: E402

EXPAND = paths.CACHE / "expand"
OWN_CACHE = paths.OWN / ".cache"
OUT = OWN_CACHE / "noise_d9"
MARK = ".noise_pool_d9"        # written first into OUT; a folder without it is never written into
SPLIT = ROOT / "data" / "splits" / "exp1_fold1.csv"
SELECTION = ROOT / "experiments" / "expand_data" / "frozen" / "selection.csv"
SOURCES = {
    "fold1": {"label": "fold-1 train", "clips": ROOT / "data" / "clips.csv", "shards": paths.SPECTRO,
              "cache": paths.CACHE / "v3"},
    "inat": {"label": "iNaturalist", "clips": EXPAND / "inat" / "clips.csv",
             "shards": EXPAND / "inat" / "spectrograms", "cache": EXPAND / "inat" / "v3",
             "selection_source": "inaturalist"},
    "xc": {"label": "added xeno-canto rows", "clips": EXPAND / "xc" / "clips.csv",
           "shards": EXPAND / "xc" / "spectrograms", "cache": EXPAND / "xc" / "v3"},
}
STRATUM = (9.5, 12.0)          # dB by the song rule's statistic: at or above the first, under the second
PROM_MAX = 6.0                 # a window or a background at this prominence or more is out
PROM_HALF = 12                 # running-median half width in bins, about 2 kHz (model.diversity_read.PROM_HALF)
CAP = 30                       # windows a recordist
LEVEL_WINDOWS = 4              # song level: median over a recording's first four cached windows
BAND = np.fft.rfftfreq(256, 1 / 44_100) >= 2_000     # the bins above 2 kHz, as the song rule reads them
CACHED, UNCACHED = "cached", "uncached"
UNCACHED_REASONS = {"inat": ("over the cap", "no song window")}
SCORE_ATOL, CACHE_ATOL = 0.01, 0.07
WORKERS = 4
POVEDA = "Poveda"
D9_COUNTS = {"fold1": 5438, "xc": 883, "inat": 131, "kept_before_cut": 290, "cut_share": 0.16}
POOL_COLUMNS = ["recording_id", "source", "line", "start_s", "shard", "index", "native_sr", "score", "prominence",
                "recordist"]
CAND_COLUMNS = POOL_COLUMNS + ["fate"]


def rel(path):
    """A path as printed: relative to the checkout when it lies inside it."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


# ---------- the rule ----------

def recordist(person):
    """train_flagship.recordist: every name holding "Poveda" is one recordist; others as written."""
    return POVEDA if POVEDA in person else person


def unit_key(name):
    """finetune_eco.unit_key: create_splits.name_key."""
    import create_splits
    return create_splits.name_key(name)


def recordists(fold1_people, extra_units):
    """recording -> recordist, as the trainer counts them. fold1_people: every fold-1 train recording -> person;
    extra_units: every extra-cache donor -> unit. An extra unit whose unit_key is a fold-1 train person's is that
    person (the first in sorted order on a tie, as finetune_eco.link_units); otherwise the unit as written."""
    keyed = {}
    for p in fold1_people.values():
        keyed.setdefault(unit_key(p), set()).add(p)
    out = {k: recordist(p) for k, p in fold1_people.items()}
    for k, u in extra_units.items():
        same = keyed.get(unit_key(u))
        out[k] = recordist(min(same) if same else u)
    return out


def donor_kind(source, line):
    """CACHED, UNCACHED or None for a recording, from the line the cache build has for it ({"part", "reason"},
    or None when it has none). None: not a donor."""
    if source not in SOURCES or line is None or line.get("part") != "train":
        return None
    if line.get("reason") == "used":
        return CACHED
    if line.get("reason") in UNCACHED_REASONS.get(source, ()):
        return UNCACHED
    return None


def in_stratum(score, silence, rule):
    return STRATUM[0] <= float(score) < STRATUM[1] and float(silence) < rule["silence_max"]


def prominence_of(spectrum, half=PROM_HALF, band=BAND):
    """Narrow-band prominence of a dB spectrum: the spectrum minus its running median over +-half bins, largest
    value over the band bins."""
    from scipy.ndimage import median_filter
    med = np.asarray(spectrum, np.float64)
    return float((med - median_filter(med, size=2 * half + 1, mode="nearest"))[band].max())


def prominence(spec_db, half=PROM_HALF, band=BAND):
    """Narrow-band prominence of a window (F x T dB), as model.diversity_read.prominence (float64 input)."""
    return prominence_of(np.median(np.asarray(spec_db, np.float64), axis=1), half, band)


def select(cands):
    """cands: dicts with recordist, prominence, source, recording_id, start_s. Returns the fate of each, in
    order: "prominence" (PROM_MAX or more), "kept" (among its recordist's CAP least prominent), else "cap"."""
    order = sorted((i for i, c in enumerate(cands) if c["prominence"] < PROM_MAX),
                   key=lambda i: (cands[i]["prominence"], cands[i]["source"], cands[i]["recording_id"],
                                  float(cands[i]["start_s"])))
    fate, taken = ["prominence"] * len(cands), Counter()
    for i in order:
        r = cands[i]["recordist"]
        fate[i] = "kept" if taken[r] < CAP else "cap"
        taken[r] += 1
    return fate


def env_median(raw):
    """raw: m x C x L envelope dB of all stored windows -> per channel the median over live samples (finite and
    above the floor); NaN for a channel with none."""
    out = np.full(raw.shape[1], np.nan, np.float32)
    for c in range(raw.shape[1]):
        v = raw[:, c].ravel()
        v = v[np.isfinite(v) & (v > cache_v3.FLOOR_DB)]
        if v.size:
            out[c] = np.median(v)
    return out


def song_level(specs, p10, song):
    """The record's song level from full-resolution windows: per window in `song` (positions among specs, the
    first LEVEL_WINDOWS cached windows) the 99th percentile of channel 0 as the cache stores it (pooled, minus
    p10, float16), then the median."""
    vals = []
    for j in song[:LEVEL_WINDOWS]:
        ch0 = (cache_v3.pool_time(np.asarray(specs[j], np.float32)) - p10[:, None]).astype(np.float16)
        vals.append(np.percentile(ch0.astype(np.float32), 99))
    return float(np.median(vals))


def background_stats(specs, env, oenv, song):
    """All stored windows of one recording (m x F x T dB, m x L envelope, m x 8 x L octave dB) and the positions
    of its cached windows -> the values of (b) the windows give: p10, level, song_level, env_p10, env_median."""
    p10, level = cache_v3.spec_background(specs)
    raw = cache_v3.env_raw(env, oenv)
    return {"p10": p10, "level": np.float32(level), "song_level": np.float32(song_level(specs, p10, song)),
            "env_p10": cache_v3.env_background(raw), "env_median": env_median(raw)}


# ---------- inputs ----------

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fold1_lines(cache, split=SPLIT):
    """recording -> build line of the v3 cache: its index part. A train row the split file does not call train
    stops the pass."""
    part_of = {r["recording_id"]: r["split"] for r in _rows(split)}
    lines = {}
    for r in _rows(Path(cache) / "index.csv"):
        lines[r["recording_id"]] = {"part": r["part"], "reason": "used"}
    wrong = sorted(k for k, v in lines.items() if v["part"] == "train" and part_of.get(k) != "train")
    if wrong:
        raise SystemExit(f"refused: {len(wrong)} train rows of the v3 cache are not train rows of the split file")
    return lines


def extra_lines(cache):
    """recording -> build line of an extra cache: its used.csv row (part, reason). A row marked used that the
    cache's records do not list as that part stops the pass."""
    rows = _rows(Path(cache) / "used.csv")
    if any((r["used"] == "1") != (r["reason"] == "used") for r in rows):
        raise SystemExit(f"refused: used.csv of {rel(cache)} marks a row used without the reason used, or the reverse")
    lines = {r["recording_id"]: {"part": r["part"], "reason": r["reason"]} for r in rows}
    recs = {r["recording_id"]: r["part"] for r in _rows(Path(cache) / "records.csv")}
    used = {k for k, v in lines.items() if v["reason"] == "used"}
    if used != set(recs) or any(recs[k] != lines[k]["part"] for k in used):
        raise SystemExit(f"refused: used.csv and records.csv of {rel(cache)} list different recordings or parts")
    return lines


def fold1_people(cache):
    """Every train recording of the v3 cache -> its person (baselines.load_rows, which hides locked test
    temperatures; nothing but the person column is used). Names are never printed."""
    from model import baselines
    with contextlib.redirect_stdout(io.StringIO()):       # the loader prints linked names
        rec = baselines.load_rows()
    ids = {r["recording_id"] for r in _rows(Path(cache) / "index.csv") if r["part"] == "train"}
    missing = ids - set(rec)
    if missing:
        raise SystemExit(f"fold-1: {len(missing)} train recordings have no record")
    return {k: rec[k]["person"] for k in ids}


def extra_units(source, ids, selection=SELECTION):
    """recording -> unit, for the donors `ids` of one extra source: the cache's records.csv, else the frozen
    selection (uncached iNaturalist train rows). Names are never printed."""
    cfg = SOURCES[source]
    out = {r["recording_id"]: r["unit"] for r in _rows(cfg["cache"] / "records.csv") if r["recording_id"] in ids}
    rest = set(ids) - set(out)
    if rest:
        for r in _rows(selection):
            if r["recording_id"] in rest:
                if r["source"] != cfg["selection_source"] or r["part"] != "train":
                    raise SystemExit(f"refused: the selection does not hold a donor of {source} as a train row")
                out[r["recording_id"]] = r["unit"]
    missing = set(ids) - set(out)
    if missing or not all(out.values()):
        raise SystemExit(f"{source}: {len(missing)} donors have no recordist")
    return out


def stored_windows(clips_rows):
    """clips.csv rows -> recording -> its stored windows in file order."""
    by = {}
    for r in clips_rows:
        by.setdefault(r["recording_id"], []).append(
            {"shard": int(r["shard"]), "index": int(r["index"]), "start_s": r["start_s"],
             "bg_index": int(r["bg_index"]), "native_sr": int(float(r["native_sr"])),
             "score": float(r["excess_p99_db"]), "silence": float(r["digital_silence_frac"])})
    return by


def cache_windows(cache):
    """recording -> {"row": its first cache row, "song": (shard, idx) of its cached windows in position order}."""
    by = {}
    for r in _rows(Path(cache) / "index.csv"):
        by.setdefault(r["recording_id"], []).append((int(r["pos"]), int(r["row"]), int(r["shard"]), int(r["idx"])))
    out = {}
    for k, v in by.items():
        v.sort()
        if [p for p, *_ in v] != list(range(len(v))):
            raise SystemExit(f"{rel(cache)}: the positions of a recording are not 0..n-1")
        out[k] = {"row": v[0][1], "song": [(s, i) for _, _, s, i in v]}
    return out


def source_plan(source, clips_rows, lines, rule, cache_rows=None):
    """One task per donor recording of a source: {"source", "id", "kind", "line", "windows" (all stored),
    "cand" (positions of the candidates among them), "cache_row" (first cached row), "song" (positions of the
    cached windows among the stored ones, cached donors)}; and the count of stratum windows in train rows with a
    build line that are not donors."""
    tasks, outside = [], Counter()
    for rid, wins in sorted(stored_windows(clips_rows).items()):
        line = lines.get(rid)
        kind = donor_kind(source, line)
        cand = [j for j, w in enumerate(wins) if in_stratum(w["score"], w["silence"], rule)]
        if kind is None:
            if line is not None and line.get("part") == "train" and cand:
                outside[line["reason"]] += len(cand)
            continue
        if len({(w["shard"], w["bg_index"]) for w in wins}) != 1:
            raise SystemExit(f"{source}: a donor is spread over shards or backgrounds")
        task = {"source": source, "id": rid, "kind": kind, "line": line["reason"], "windows": wins, "cand": cand,
                "cache_row": None, "song": []}
        if kind == CACHED and cache_rows is not None:
            c = cache_rows.get(rid)
            if c is None:
                raise SystemExit(f"{source}: a cached donor has no row in the cache index")
            where = {(w["shard"], w["index"]): j for j, w in enumerate(wins)}
            if any(x not in where for x in c["song"]):
                raise SystemExit(f"{source}: a cached window of a donor is not among its stored windows")
            task["cache_row"], task["song"] = c["row"], [where[x] for x in c["song"]]
        tasks.append(task)
    return tasks, dict(outside)


# ---------- the pass ----------

_MAPS = {}


def _cache_spec(cache):
    if cache not in _MAPS:
        _MAPS[cache] = np.load(Path(cache) / "spec.npy", mmap_mode="r")
    return _MAPS[cache]


def measure(task, shards, cache=None):
    """Everything the pass reads from the shards for one donor: its candidates' prominence, the largest
    difference between a candidate's recomputed score and clips.csv's, and for a cached donor the values of (b)
    with the difference between p10 minus level and the cache's channel 1 minus channel 0."""
    sh = cache_v3.Shards(shards)
    wins = task["windows"]
    bg = np.asarray(sh.get("bg", wins[0]["shard"])[wins[0]["bg_index"]])
    out = {"id": task["id"], "prominence": [], "score_gap": 0.0}
    for j in task["cand"]:
        x = np.asarray(sh.get("spec", wins[j]["shard"])[wins[j]["index"]])
        out["prominence"].append(prominence(x))
        out["score_gap"] = max(out["score_gap"], abs(prepare_data.excess_p99(x, bg, BAND) - wins[j]["score"]))
    if task["kind"] == CACHED:
        items = [(w["shard"], w["index"]) for w in wins]
        st = background_stats(sh.rows("spec", items), sh.rows("env", items), sh.rows("oenv", items), task["song"])
        out.update(st, bg=bg.astype(np.float16), bg_prominence=prominence_of(bg))
        if cache is not None and task["cache_row"] is not None:
            row = np.asarray(_cache_spec(str(cache))[task["cache_row"]], np.float32)
            out["cache_gap"] = float(np.abs((row[1] - row[0]).mean(axis=1) - (st["p10"] - st["level"])).max())
    return out


def _work(args):
    task, shards, cache = args
    return measure(task, shards, cache)


def _save_npz(path, **arrays):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _save_npy(path, arr):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_csv(path, columns, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    cache_v3._write_atomic(path, buf.getvalue())


def check_out(out, cache_root=OWN_CACHE):
    """OUT must be a folder directly under this checkout's data/.cache that is new or was made by this pass
    (it holds MARK). Every other folder, the caches and an earlier pass's folder without the mark among them,
    is refused, so the pass cannot write into a cache."""
    out, root = Path(out).resolve(), Path(cache_root).resolve()
    paths.refuse_foreign_output(out)
    if out.parent != root:
        raise SystemExit(f"refused: {rel(out)} is not a folder directly under {rel(root)}")
    if out.exists() and not (out / MARK).exists():
        raise SystemExit(f"refused: {rel(out)} exists and was not made by this pass")
    out.mkdir(exist_ok=True)
    (out / MARK).touch()
    return out


def run_source(source, tasks, out, workers, key, every=500):
    """Measure every task of a source, or load the part file a finished run left for the same tasks."""
    part = Path(out) / "parts" / f"{source}.npz"
    if part.exists():
        z = np.load(part, allow_pickle=False)
        if str(z["key"]) == key:
            print(f"{SOURCES[source]['label']}: read the part file of a finished run", flush=True)
            return {k: z[k] for k in z.files}
    cfg = SOURCES[source]
    args = [(t, str(cfg["shards"]), str(cfg["cache"])) for t in tasks]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"                      # one thread a worker: at most `workers` threads in all
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(_work, args, chunksize=8)):
            res.append(r)
            if (i + 1) % every == 0 or i + 1 == len(args):
                print(f"{cfg['label']}: {i + 1}/{len(args)} recordings", flush=True)
    cached = [(t, r) for t, r in zip(tasks, res) if t["kind"] == CACHED]
    arrays = {
        "key": np.array(key),
        "cand_prominence": np.array([p for r in res for p in r["prominence"]], np.float32),
        "score_gap": np.array(max([r["score_gap"] for r in res], default=0.0)),
        "cache_gap": np.array(max([r.get("cache_gap", 0.0) for r in res], default=0.0)),
        "ids": np.array([t["id"] for t, _ in cached]),
        "bg": np.stack([r["bg"] for _, r in cached]).astype(np.float16),
        "p10": np.stack([r["p10"] for _, r in cached]).astype(np.float32),
        "level": np.array([r["level"] for _, r in cached], np.float32),
        "song_level": np.array([r["song_level"] for _, r in cached], np.float32),
        "env_p10": np.stack([r["env_p10"] for _, r in cached]).astype(np.float32),
        "env_median": np.stack([r["env_median"] for _, r in cached]).astype(np.float32),
        "prominence": np.array([r["bg_prominence"] for _, r in cached], np.float32),
        "native_sr": np.array([t["windows"][0]["native_sr"] for t, _ in cached], np.int64),
        "n_stored": np.array([len(t["windows"]) for t, _ in cached], np.int64),
    }
    part.parent.mkdir(parents=True, exist_ok=True)
    _save_npz(part, **arrays)
    return arrays


def _share_top2(counter):
    n = sum(counter.values())
    return 100 * sum(v for _, v in counter.most_common(2)) / n if n else 0.0


def run(out=OUT, workers=WORKERS, limit=0, cache_root=OWN_CACHE):
    out = check_out(out, cache_root)
    rule = song_rule.load_rule()
    v3_meta = json.loads((SOURCES["fold1"]["cache"] / "meta.json").read_text())
    if _sha(SOURCES["fold1"]["clips"]) != v3_meta["source"]["clips_sha256"]:
        raise SystemExit("refused: data/clips.csv is not the file the v3 cache was built from")
    code = _sha(__file__)
    plans, inputs, outside = {}, {}, {}
    for source, cfg in SOURCES.items():
        lines = fold1_lines(cfg["cache"]) if source == "fold1" else extra_lines(cfg["cache"])
        tasks, outside[source] = source_plan(source, _rows(cfg["clips"]), lines, rule, cache_windows(cfg["cache"]))
        cached = {t["id"] for t in tasks if t["kind"] == CACHED}
        want = {k for k, v in lines.items() if donor_kind(source, v) == CACHED}
        if cached != want:
            raise SystemExit(f"{source}: {len(want - cached)} cached train recordings have no stored window")
        if limit:
            tasks = tasks[:limit]
        plans[source] = tasks
        inputs[source] = {"clips_sha256": _sha(cfg["clips"]), "index_sha256": _sha(cfg["cache"] / "index.csv"),
                          **({} if source == "fold1" else {"used_sha256": _sha(cfg["cache"] / "used.csv")})}
    units = {}
    for source in ("inat", "xc"):
        units.update(extra_units(source, {t["id"] for t in plans[source]}))
    who = recordists(fold1_people(SOURCES["fold1"]["cache"]), units)
    number = {k: i for i, k in enumerate(sorted(set(who[t["id"]] for ts in plans.values() for t in ts)))}
    num = {t["id"]: number[who[t["id"]]] for ts in plans.values() for t in ts}

    cands, donors = [], {k: [] for k in ("ids", "source", "recordist", "native_sr", "n_stored", "bg", "p10", "level",
                                         "song_level", "env_p10", "env_median", "prominence")}
    gaps = {}
    for source, tasks in plans.items():
        key = hashlib.sha256(json.dumps([code, limit, [(t["id"], t["kind"], t["cand"], t["song"], len(t["windows"]))
                                                       for t in tasks]]).encode()).hexdigest()
        part = run_source(source, tasks, out, workers, key)
        gaps[source] = {"score": float(part["score_gap"]), "cache": float(part["cache_gap"])}
        if gaps[source]["score"] > SCORE_ATOL:
            raise SystemExit(f"{source}: a candidate's score recomputed from the shard is off by "
                             f"{gaps[source]['score']:.4f} dB")
        if gaps[source]["cache"] > CACHE_ATOL:
            raise SystemExit(f"{source}: p10 minus level differs from the cache by {gaps[source]['cache']:.4f} dB")
        proms = iter(part["cand_prominence"].tolist())
        for t in tasks:
            for j in t["cand"]:
                w = t["windows"][j]
                cands.append({"recording_id": t["id"], "source": source, "line": t["line"], "start_s": w["start_s"],
                              "shard": w["shard"], "index": w["index"], "native_sr": w["native_sr"],
                              "score": w["score"], "prominence": next(proms), "recordist": num[t["id"]]})
        if list(part["ids"]) != [t["id"] for t in tasks if t["kind"] == CACHED]:
            raise SystemExit(f"{source}: the part file lists other recordings than the plan")
        donors["ids"] += list(part["ids"])
        donors["source"] += [source] * len(part["ids"])
        donors["recordist"] += [num[k] for k in part["ids"]]
        for k in ("native_sr", "n_stored", "bg", "p10", "level", "song_level", "env_p10", "env_median", "prominence"):
            donors[k].append(part[k])

    fate = select(cands)
    for c, f in zip(cands, fate):
        c["fate"] = f
    kept = [c for c in cands if c["fate"] == "kept"]
    fmt = lambda c: {**c, "score": f"{c['score']:.4f}", "prominence": f"{c['prominence']:.4f}"}  # noqa: E731
    _write_csv(out / "candidates.csv", CAND_COLUMNS, [fmt(c) for c in cands])
    shards = {s: cache_v3.Shards(SOURCES[s]["shards"]) for s in SOURCES}
    bg_of = {t["id"]: t["windows"][0]["bg_index"] for tasks in plans.values() for t in tasks}
    for kind, dtype in (("spec", np.float16), ("env", np.float16), ("oenv", np.float16)):
        rows = [np.asarray(shards[c["source"]].get(kind, c["shard"])[c["index"]]) for c in kept]
        _save_npy(out / f"pool_{kind}.npy", np.stack(rows).astype(dtype) if rows else np.zeros((0,), dtype))
    _save_npy(out / "pool_bg.npy", np.stack([np.asarray(shards[c["source"]].get("bg", c["shard"])
                                                        [bg_of[c["recording_id"]]]) for c in kept])
              .astype(np.float16) if kept else np.zeros((0,), np.float16))
    _write_csv(out / "pool.csv", POOL_COLUMNS, [{k: v for k, v in fmt(c).items() if k in POOL_COLUMNS}
                                                for c in kept])
    stacked = {k: (np.concatenate(v) if k not in ("ids", "source", "recordist") else np.array(v))
               for k, v in donors.items()}
    stacked["eligible"] = stacked["prominence"] < PROM_MAX
    _save_npz(out / "donors.npz", **stacked)

    counts = report(cands, kept, stacked, outside, gaps)
    meta = {"rule": {"stratum_db": list(STRATUM), "silence_max": rule["silence_max"], "prominence_max_db": PROM_MAX,
                     "prominence_half_bins": PROM_HALF, "cap": CAP, "song_rule": rule},
            "counts": counts, "inputs": inputs, "code_sha256": code, "limit": limit,
            "files": {f: _sha(out / f) for f in ("candidates.csv", "pool.csv", "pool_spec.npy", "pool_env.npy",
                                                 "pool_oenv.npy", "pool_bg.npy", "donors.npz")}}
    cache_v3._write_atomic(out / "meta.json", json.dumps(meta, indent=1))
    print(f"written {rel(out)}")
    return meta


def report(cands, kept, donors, outside, gaps):
    """Print the counts D9 quotes beside D9's own, and return them. Counts only."""
    counts = {"stratum": {}, "outside": outside, "gaps_db": gaps}
    print("stratum: stored windows of donors scoring 9.5 to under 12 dB, not mostly silent, before the "
          "prominence cut")
    for source, cfg in SOURCES.items():
        sel = [c for c in cands if c["source"] == source]
        per = Counter(c["recordist"] for c in sel)
        by_line = Counter(c["line"] for c in sel)
        counts["stratum"][source] = {"windows": len(sel), "recordings": len({c["recording_id"] for c in sel}),
                                     "recordists": len(per), "two_largest_pct": round(_share_top2(per), 1),
                                     "by_line": dict(by_line), "d9_windows": D9_COUNTS[source]}
        print(f"  {cfg['label']:24s} {len(sel):5d} windows (D9: {D9_COUNTS[source]}) of "
              f"{len({c['recording_id'] for c in sel})} recordings, {len(per)} recordists, two largest "
              f"{_share_top2(per):.1f}%; by build line {dict(by_line)}")
    per = Counter(c["recordist"] for c in cands)
    capped = sum(min(v, CAP) for v in per.values())
    cut = [c for c in cands if c["fate"] == "prominence"]
    share = len(cut) / max(len(cands), 1)
    print(f"  all three                {len(cands):5d} windows, {len(per)} recordists; with the cap of {CAP} and "
          f"no cut {capped} (D9: about {D9_COUNTS['kept_before_cut']})")
    print(f"prominence of {PROM_MAX:g} dB or more: {len(cut)} windows out, {100 * share:.1f}% of the stratum "
          f"(D9: about {100 * D9_COUNTS['cut_share']:.0f}%)")
    kper = Counter(c["recordist"] for c in kept)
    ksrc = Counter(c["source"] for c in kept)
    print(f"kept after the cut and the cap of {CAP}: {len(kept)} windows of {len(kper)} recordists and "
          f"{len({c['recording_id'] for c in kept})} recordings; "
          + ", ".join(f"{SOURCES[s]['label']} {ksrc.get(s, 0)}" for s in SOURCES)
          + f"; two largest recordists {_share_top2(kper):.1f}%")
    for s, o in outside.items():
        if o:
            print(f"not donors, {SOURCES[s]['label']}: stratum windows in train rows with a build line: {o}")
    counts.update(all_windows=len(cands), all_recordists=len(per), capped_before_cut=capped,
                  cut_windows=len(cut), cut_share=round(share, 4), kept_windows=len(kept),
                  kept_recordists=len(kper), kept_by_source=dict(ksrc),
                  kept_two_largest_pct=round(_share_top2(kper), 1), donors={})
    print("backgrounds for the second kind (cached train recordings)")
    for source, cfg in SOURCES.items():
        m = donors["source"] == source
        ok = m & donors["eligible"]
        counts["donors"][source] = {"recordings": int(m.sum()), "recordists": len(set(donors["recordist"][m])),
                                    "eligible": int(ok.sum()),
                                    "eligible_recordists": len(set(donors["recordist"][ok]))}
        print(f"  {cfg['label']:24s} {int(m.sum()):5d} recordings of {len(set(donors['recordist'][m]))} recordists; "
              f"prominence under {PROM_MAX:g} dB: {int(ok.sum())} of {len(set(donors['recordist'][ok]))} "
              f"recordists")
    print(f"checks: largest score difference {max(g['score'] for g in gaps.values()):.5f} dB, largest difference "
          f"from the caches {max(g['cache'] for g in gaps.values()):.4f} dB")
    return counts


# ---------- readers ----------

def load_pool(out=OUT):
    """(pool.csv rows, {"spec", "env", "oenv", "bg"} memory maps in the rows' order, meta). Stops unless the pass
    finished and its files are the ones it wrote."""
    out = Path(out)
    if not (out / "meta.json").exists():
        raise SystemExit(f"{rel(out)} holds no finished pool pass")
    meta = json.loads((out / "meta.json").read_text())
    if meta.get("limit"):
        raise SystemExit(f"{rel(out)} holds a pass limited to {meta['limit']} donors a source")
    for f, sha in meta["files"].items():
        if _sha(out / f) != sha:
            raise SystemExit(f"{rel(out / f)} is not the file the pass wrote")
    rows = _rows(out / "pool.csv")
    arrays = {k: np.load(out / f"pool_{k}.npy", mmap_mode="r") for k in ("spec", "env", "oenv", "bg")}
    if any(len(a) != len(rows) for a in arrays.values()):
        raise SystemExit(f"{rel(out)}: the pool arrays and pool.csv differ in length")
    return rows, arrays, meta


def load_donors(out=OUT):
    z = np.load(Path(out) / "donors.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--limit", type=int, default=0, help="tests: the first N donors of each source")
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= WORKERS:
        ap.error(f"1 to {WORKERS} workers")
    run(a.out, a.workers, a.limit)


if __name__ == "__main__":
    main()
