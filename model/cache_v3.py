"""Flagship v3 data cache: fold-1 train and val song windows, background-adjusted and pooled.

    uv run --offline python -m model.cache_v3            # build or resume data/.cache/v3/

Writes data/.cache/v3/ (gitignored):
- index.csv: row, recording_id, part (train|val), pos, shard, idx, n_win, native_sr (Hz, from
  the clips snapshot); rows grouped by recording in position order (train recordings, then
  val, each sorted by id).
- spec.npy: float16, N x 2 x F x 430. Channel 0 is the window minus the recording's p10
  background (per bin, 10th percentile over the live frames of ALL its stored windows, song
  and low-song; a frame is live if its max over bins exceeds the floor). Channel 1 is the raw
  window minus the recording's level scalar (the mean of that background over bins). Both are
  mean-pooled 8x in time (3442 -> 430 frames, the last 2 dropped).
- env.npy: float16, N x 8 x 10000. Channel 0 is the broadband envelope in dB (floor -100),
  channels 1-7 the octave bands 1-2 ... 64-128 kHz (oenv rows 0..6). Each channel minus the
  recording's p10 over its live samples (above the floor) in all its stored windows; a band
  the native rate cannot hold (NaN) or a dead channel is 0.
- meta.json: counts, shapes, source sha, time taken, sanity check, per-channel train
  mean and std (a seeded 1,000-window train sample). Present only once the build is complete.
- state.json, done.txt, build.log: the build's inputs, finished recordings and log.

The windows are what md.Index("exp1_fold1", clips snapshot, records) gives for train and val;
test recordings are never read. A crash loses only unfinished recordings: a worker writes and
flushes a recording's rows, then the main process appends its id to done.txt.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPECTRO = DATA / "spectrograms"
OUT = DATA / ".cache" / "v3"
CLIPS = DATA / ".cache" / "runs" / "exp1_fold1_A_s0" / "clips.csv"
SPLIT = "exp1_fold1"
FLOOR_DB = -100.0
POOL = 8
N_ENV = 8                    # broadband + oenv rows 0..6 (1-2 ... 64-128 kHz)
ENV_NAMES = ["broadband", "1-2k", "2-4k", "4-8k", "8-16k", "16-32k", "32-64k", "64-128k"]
WORKERS = 6
NORM_SAMPLE = 1_000
N_CHECK = 20
CHECK_ATOL = 0.07            # float16 holds |x| < 128 to within 0.031
INDEX_COLUMNS = ["row", "recording_id", "part", "pos", "shard", "idx", "n_win", "native_sr"]


# ---------- per-recording transforms ----------

def spec_background(specs):
    """specs: m x F x T dB windows (all of a recording's stored windows) -> (p10 per bin over
    live frames, level scalar). With no live frame the background is the floor."""
    s = np.asarray(specs, dtype=np.float32)
    frames = s.transpose(1, 0, 2).reshape(s.shape[1], -1)
    live = frames.max(axis=0) > FLOOR_DB
    if not live.any():
        p10 = np.full(s.shape[1], FLOOR_DB, dtype=np.float32)
    else:
        p10 = np.percentile(frames[:, live], 10, axis=1).astype(np.float32)
    return p10, float(p10.mean())


def pool_time(x):
    """Mean over consecutive groups of POOL frames on the last axis; leftover frames dropped."""
    t = x.shape[-1] // POOL * POOL
    return x[..., :t].reshape(*x.shape[:-1], t // POOL, POOL).mean(axis=-1)


def spec_window(spec, p10, level):
    """One F x T window -> 2 x F x T/8: minus the p10 background, and minus the level scalar."""
    pooled = pool_time(np.asarray(spec, dtype=np.float32))
    return np.stack([pooled - p10[:, None], pooled - np.float32(level)])


def env_raw(env, oenv):
    """m windows of env (m x L) and oenv (m x 8 x L) -> m x 8 x L float32: broadband envelope
    in dB, then oenv rows 0..6."""
    e = np.asarray(env, dtype=np.float32)
    env_db = np.maximum(20 * np.log10(np.maximum(e, np.float32(1e-30))), FLOOR_DB)
    return np.concatenate([env_db[:, None], np.asarray(oenv, dtype=np.float32)[:, :N_ENV - 1]], axis=1)


def env_background(raw):
    """raw: m x C x L (all stored windows) -> per-channel p10 over live samples (finite and
    above the floor); NaN for a channel with none (a missing band or a dead channel)."""
    p10 = np.full(raw.shape[1], np.nan, dtype=np.float32)
    for c in range(raw.shape[1]):
        v = raw[:, c].ravel()
        v = v[np.isfinite(v) & (v > FLOOR_DB)]
        if v.size:
            p10[c] = np.percentile(v, 10)
    return p10


def env_window(raw_win, p10):
    """One C x L window minus its channel backgrounds; missing or dead channels are 0."""
    out = raw_win - p10[:, None]
    out[~np.isfinite(p10)] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class Shards:
    def __init__(self, spectro):
        self.spectro, self.maps = Path(spectro), {}

    def get(self, kind, shard):
        if (kind, shard) not in self.maps:
            self.maps[(kind, shard)] = np.load(self.spectro / f"{kind}_{shard:05d}.npy", mmap_mode="r")
        return self.maps[(kind, shard)]

    def rows(self, kind, items):
        return np.stack([self.get(kind, s)[i] for s, i in items])


def recording_arrays(spectro, stored, song):
    """stored: (shard, idx) of every stored window of one recording; song: the windows to
    cache, in order (a subset of stored). -> (n x 2 x F x T/8, n x 8 x L) float16."""
    stored = [tuple(x) for x in stored]
    where = {x: j for j, x in enumerate(stored)}
    pick = [where[tuple(x)] for x in song]
    sh = Shards(spectro)
    specs = sh.rows("spec", stored)
    p10, level = spec_background(specs)
    spec_out = np.stack([spec_window(specs[j], p10, level) for j in pick]).astype(np.float16)
    del specs
    raw = env_raw(sh.rows("env", stored), sh.rows("oenv", stored))
    ep10 = env_background(raw)
    env_out = np.stack([env_window(raw[j], ep10) for j in pick]).astype(np.float16)
    return spec_out, env_out


# ---------- writing ----------

_OFFSETS = {}


def write_rows(path, row0, arr):
    """Write arr into rows row0.. of a preallocated .npy and flush just that range."""
    path = str(path)
    if path not in _OFFSETS:
        _OFFSETS[path] = np.load(path, mmap_mode="r").offset
    row_bytes = arr[0].nbytes
    mm = np.memmap(path, dtype=arr.dtype, mode="r+", offset=_OFFSETS[path] + row0 * row_bytes, shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm


def _work(task):
    rid, row0, stored, song, spectro, out = task
    s, e = recording_arrays(spectro, stored, song)
    write_rows(Path(out) / "spec.npy", row0, s)
    write_rows(Path(out) / "env.npy", row0, e)
    return rid


# ---------- the build ----------

def index_rows(plan):
    rows = []
    for p in plan:
        for pos, (shard, idx) in enumerate(p["song"]):
            rows.append({"row": len(rows), "recording_id": p["recording_id"], "part": p["part"], "pos": pos,
                         "shard": shard, "idx": idx, "n_win": len(p["song"]), "native_sr": p["native_sr"]})
    return rows


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _write_atomic(path, text):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_done(path):
    if not path.exists():
        return set()
    lines = path.read_text().split("\n")
    return set(lines[:-1])          # the last piece is "" or a line cut by a crash


class Log:
    def __init__(self, path, quiet=False):
        self.path, self.quiet = path, quiet

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        with open(self.path, "a") as f:
            f.write(line + "\n")
        if not self.quiet:
            print(line, flush=True)


def build(out, spectro, plan, source, workers=WORKERS, n_check=N_CHECK, norm_n=NORM_SAMPLE, seed=0,
          quiet=False, every=100):
    """Build or resume the cache in `out` from `plan` (dicts with recording_id, part, stored,
    song). `source` describes the inputs (kept in state.json and meta.json). Returns the number
    of recordings processed in this call."""
    out, spectro = Path(out), Path(spectro)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "build.log", quiet)
    rows = index_rows(plan)
    n = len(rows)
    s0 = np.load(spectro / f"spec_{plan[0]['stored'][0][0]:05d}.npy", mmap_mode="r")
    e0 = np.load(spectro / f"env_{plan[0]['stored'][0][0]:05d}.npy", mmap_mode="r")
    f, t, length = s0.shape[1], s0.shape[2], e0.shape[1]
    spec_shape, env_shape = (n, 2, f, t // POOL), (n, N_ENV, length)
    index_text = ",".join(INDEX_COLUMNS) + "\n" + "".join(
        ",".join(str(r[c]) for c in INDEX_COLUMNS) + "\n" for r in rows)
    state = {"source": source, "index_sha": _sha(index_text.encode()),
             "spec_shape": list(spec_shape), "env_shape": list(env_shape)}
    state_path, done_path = out / "state.json", out / "done.txt"
    if state_path.exists():
        old = json.loads(state_path.read_text())
        if {k: old.get(k) for k in state} != state:
            raise SystemExit(f"{out} holds a cache built from other inputs; delete it to rebuild")
        state["started"] = old["started"]
    else:
        for p in (out / "meta.json", done_path):
            p.unlink(missing_ok=True)
        _write_atomic(out / "index.csv", index_text)
        np.lib.format.open_memmap(out / "spec.npy", mode="w+", dtype=np.float16, shape=spec_shape).flush()
        np.lib.format.open_memmap(out / "env.npy", mode="w+", dtype=np.float16, shape=env_shape).flush()
        state["started"] = time.time()
        _write_atomic(state_path, json.dumps(state, indent=1))
        log(f"new cache: {n} windows, {len(plan)} recordings, spec {spec_shape}, env {env_shape}")
    if (out / "meta.json").exists():
        log("cache already complete")
        return 0

    done = _read_done(done_path)
    # Rewrite without a line a crash cut short, so new ids are not appended onto it.
    _write_atomic(done_path, "".join(f"{rid}\n" for rid in sorted(done)))
    row0 = {}
    for r in rows:
        row0.setdefault(r["recording_id"], r["row"])
    todo = sorted((p for p in plan if p["recording_id"] not in done), key=lambda p: tuple(p["stored"][0]))
    total_win = sum(len(p["song"]) for p in todo)
    log(f"start: {len(done)} recordings done, {len(todo)} to do ({total_win} windows), {workers} workers")
    t0, k, k_win = time.time(), 0, 0
    nwin = {p["recording_id"]: len(p["song"]) for p in plan}
    if todo:
        with ProcessPoolExecutor(workers) as ex, open(done_path, "a") as dl:
            futs = {ex.submit(_work, (p["recording_id"], row0[p["recording_id"]], p["stored"], p["song"],
                                      str(spectro), str(out))): p["recording_id"] for p in todo}
            for fut in as_completed(futs):
                try:
                    rid = fut.result()
                except Exception:
                    log(f"FAILED on {futs[fut]}:\n{traceback.format_exc()}")
                    for other in futs:
                        other.cancel()
                    raise
                dl.write(rid + "\n")
                dl.flush()
                os.fsync(dl.fileno())
                k += 1
                k_win += nwin[rid]
                if k % every == 0 or k == len(todo):
                    dt = time.time() - t0
                    rate = k / dt
                    eta = (len(todo) - k) / rate
                    log(f"{k}/{len(todo)} recordings, {k_win}/{total_win} windows, {rate:.2f} rec/s, "
                        f"{k_win / dt:.1f} win/s, eta {eta / 60:.1f} min "
                        f"(finish ~{time.strftime('%H:%M', time.localtime(time.time() + eta))})")
    done = _read_done(done_path)
    missing = [p["recording_id"] for p in plan if p["recording_id"] not in done]
    if missing:
        raise SystemExit(f"{len(missing)} recordings not done, e.g. {missing[:3]}")

    check = sanity_check(out, spectro, plan, rows, n_check, seed)
    log(f"sanity check on {check['windows']} windows: max |diff| spec ch0 {check['max_abs_diff_spec0']:.4f}, "
        f"env ch0 {check['max_abs_diff_env0']:.4f}")
    if max(check["max_abs_diff_spec0"], check["max_abs_diff_env0"]) > CHECK_ATOL:
        raise SystemExit(f"sanity check failed: {check}")
    norm = norm_stats(out, rows, norm_n, seed)
    parts = {p: [r for r in rows if r["part"] == p] for p in ("train", "val")}
    meta = {
        "windows": n,
        "train_windows": len(parts["train"]), "val_windows": len(parts["val"]),
        "train_recordings": sum(p["part"] == "train" for p in plan),
        "val_recordings": sum(p["part"] == "val" for p in plan),
        "spec_shape": list(spec_shape), "env_shape": list(env_shape), "dtype": "float16",
        "pool": POOL, "floor_db": FLOOR_DB, "env_channels": ENV_NAMES,
        "source": source, "index_sha": state["index_sha"],
        "seconds": round(time.time() - state["started"], 1),
        "sanity": check, "norm": norm,
    }
    _write_atomic(out / "meta.json", json.dumps(meta, indent=1))
    log(f"done: {n} windows in {meta['seconds'] / 60:.1f} min")
    return k


def sanity_check(out, spectro, plan, rows, n_check, seed):
    """Recompute channel 0 of spec and env for random rows straight from the shards, by a
    second route (NaN-masked percentiles, background subtracted before pooling)."""
    spec = np.load(out / "spec.npy", mmap_mode="r")
    env = np.load(out / "env.npy", mmap_mode="r")
    by_id = {p["recording_id"]: p for p in plan}
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(rows), min(n_check, len(rows)), replace=False))
    d_spec = d_env = 0.0
    for i in pick:
        r = rows[i]
        p = by_id[r["recording_id"]]
        sh = Shards(spectro)
        win = (int(r["shard"]), int(r["idx"]))
        allspec = np.concatenate([sh.get("spec", s)[j].astype(np.float32) for s, j in p["stored"]], axis=1)
        masked = np.where(allspec.max(axis=0, keepdims=True) > FLOOR_DB, allspec, np.nan)
        bg = np.nanpercentile(masked, 10, axis=1) if np.isfinite(masked).any() else np.full(allspec.shape[0], FLOOR_DB)
        x = sh.get("spec", win[0])[win[1]].astype(np.float32) - bg[:, None]
        t = x.shape[1] // POOL * POOL
        want = np.stack([x[:, j:j + POOL].mean(axis=1) for j in range(0, t, POOL)], axis=1)
        d_spec = max(d_spec, float(np.abs(spec[i, 0].astype(np.float32) - want).max()))
        alle = np.concatenate([sh.get("env", s)[j].astype(np.float32) for s, j in p["stored"]])
        alle = np.maximum(20 * np.log10(np.maximum(alle, 1e-30)), FLOOR_DB)
        live = alle[alle > FLOOR_DB]
        ew = np.maximum(20 * np.log10(np.maximum(sh.get("env", win[0])[win[1]].astype(np.float32), 1e-30)), FLOOR_DB)
        ewant = ew - np.percentile(live, 10) if live.size else np.zeros_like(ew)
        d_env = max(d_env, float(np.abs(env[i, 0].astype(np.float32) - ewant).max()))
    return {"windows": len(pick), "max_abs_diff_spec0": d_spec, "max_abs_diff_env0": d_env, "atol": CHECK_ATOL}


def norm_stats(out, rows, n, seed):
    """Per-channel mean and std of both arrays over a seeded sample of train rows."""
    spec = np.load(out / "spec.npy", mmap_mode="r")
    env = np.load(out / "env.npy", mmap_mode="r")
    train = [r["row"] for r in rows if r["part"] == "train"]
    rng = np.random.default_rng(seed)
    pick = sorted(np.asarray(train)[rng.choice(len(train), min(n, len(train)), replace=False)])
    res = {"sample": len(pick), "seed": seed}
    for name, arr in (("spec", spec), ("env", env)):
        s = ss = 0.0
        count = 0
        for j in range(0, len(pick), 100):
            x = arr[pick[j:j + 100]].astype(np.float64)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            s = s + x.sum(axis=(0, 2))
            ss = ss + (x * x).sum(axis=(0, 2))
            count += x.shape[0] * x.shape[2]
        mean = s / count
        std = np.sqrt(np.maximum(ss / count - mean ** 2, 0)) + 1e-6
        res[f"{name}_mean"], res[f"{name}_std"] = mean.tolist(), std.tolist()
    return res


# ---------- fold-1 plan ----------

def fold1_plan(clips=CLIPS, split=SPLIT):
    """Train and val recordings of the split with their song windows (md.Index) and every
    stored window (all clips rows of the recording, any kind). Test rows are never taken."""
    sys.path.insert(0, str(ROOT))
    from model import baselines
    from model import data as md
    part_of = {r["recording_id"]: r["split"] for r in csv.DictReader(open(md.SPLITS / f"{split}.csv"))}
    # Only train and val records enter the index, and without their temperatures.
    records = {k: {f: v for f, v in r.items() if f != "y"} for k, r in baselines.load_rows().items()
               if part_of.get(k) in ("train", "val")}
    ix = md.Index(split, clips, records)
    wanted = {r["recording_id"] for part in ("train", "val") for r in ix.records[part]}
    stored, native = {}, {}
    for r in csv.DictReader(open(clips)):
        if r["recording_id"] in wanted:
            stored.setdefault(r["recording_id"], []).append((int(r["shard"]), int(r["index"])))
            native.setdefault(r["recording_id"], set()).add(int(r["native_sr"]))
    plan = []
    for part in ("train", "val"):
        for rec in ix.records[part]:
            rid = rec["recording_id"]
            if part_of[rid] != part:
                raise SystemExit(f"{rid} is {part_of[rid]} in the split but {part} in the index")
            song = [(s, i) for s, i, _ in (ix.items[j] for j in ix.rec_items[rid])]
            if len(native[rid]) != 1:
                raise SystemExit(f"{rid} has native rates {sorted(native[rid])} in the clips snapshot")
            plan.append({"recording_id": rid, "part": part, "stored": stored[rid], "song": song,
                         "native_sr": native[rid].pop()})
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args(argv)
    plan = fold1_plan()
    source = {"split": SPLIT, "clips": str(CLIPS.relative_to(ROOT)), "clips_sha256": _sha(CLIPS.read_bytes())}
    build(a.out, SPECTRO, plan, source, workers=a.workers)


if __name__ == "__main__":
    main()
