"""Parity of chirp_thermometer with the reads on record, stage by stage.

    nice -n 10 uv run --offline python -I tools/release_parity.py val
    nice -n 10 uv run --offline python -I tools/release_parity.py dev
    nice -n 10 uv run --offline python -I tools/release_parity.py windows

val: the package's networks (data/.cache/release/v1, tools/export_release.py) on fold-1 val's cache rows, grouped
as model.flagship.Cache.raw_group gives them. Each naming member's logits against its saved val read
(passes/p17_val.npz: ids, logits, log_prior and species_list only), the species probabilities against the mean
over those four saved reads, each temperature seed's logits and readings against its groups file
(experiments/temp_posterior), the temperature against data/.cache/analysis/temp/TW23_val.npz. Then, from the
package's own outputs, top-1, species-balanced top-1 and the recordist-balanced temperature error, which have to
read 78.8, 72.6 and 2.801. This shows the network and the read, not the front end: val's audio is not on disk.

dev: the 452 iNaturalist dev recordings from their audio files, through the package's front end and networks:
decode against decoded.csv's hashes; windows against the shards; the song rule's two statistics, at 4
decimals, and its verdicts against the clip table; song windows against the cache rows; groups against
Cache.raw_group; member logits against data/.cache/analysis/geo_prior/dev_nz4.npz (ids and logits only);
temperatures against dev_xd_TW2/3.npz. Reads no label and prints no accuracy.

windows: the iNaturalist recordings above 96 kHz and those that decode to 60 s, through decode, windows, the song
rule and, for a recording in the cache, its cache rows. Train rows; reads no label. (The iNaturalist cache holds
every song window: its build took no speech drop list.)

The caches and saved reads come from the data root model/paths.py names (CHIRP_DATA_ROOT, or this checkout's
data folder); the release from this checkout's data folder when it holds one, else from that root.

Tolerances: decode, the song statistics and the song rule exact, windows and cache rows equal at float16, logits,
readings and probabilities within 1e-4, temperature within 2e-4 degC. Each line: stage, items compared, items
equal within tolerance, largest difference. Any item outside its tolerance ends the run with exit code 1. CPU, no
training.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
import contextlib, csv, hashlib, io, json, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
os.chdir(ROOT)
from chirp_thermometer import frontend as fe, network as nw  # noqa: E402
from model import paths  # noqa: E402

RELEASE = next((p for p in (paths.OWN / ".cache/release/v1", paths.CACHE / "release/v1")
                if (p / "manifest.json").exists()), paths.OWN / ".cache/release/v1")
RUNS = paths.CACHE / "flagship"
GROUPS = ROOT / "experiments/temp_posterior"
TW23 = paths.CACHE / "analysis/temp/TW23_val.npz"
INAT = paths.CACHE / "expand/inat"
DEV_NZ4 = paths.CACHE / "analysis/geo_prior/dev_nz4.npz"
DEV_T = paths.CACHE / "analysis/temp"
TOL_LOGIT, TOL_T = 1e-4, 2e-4
RECORD = ("78.8", "72.6", "2.801")


class Table:
    """Stage lines: items compared, items equal within tolerance, the largest difference."""

    def __init__(self):
        self.rows = {}

    def add(self, stage, diff, tol=0.0):
        """One item's largest difference (True or False for an exact comparison)."""
        d = float(diff) if not isinstance(diff, (bool, np.bool_)) else (0.0 if diff else np.inf)
        n, ok, worst = self.rows.get(stage, (0, 0, 0.0))
        self.rows[stage] = (n + 1, ok + (d <= tol), max(worst, d))

    def show(self):
        w = max(len(s) for s in ["stage", *self.rows])
        print(f"{'stage':{w}s} {'items':>6s} {'equal':>6s}  largest difference")
        for stage, (n, ok, worst) in self.rows.items():
            print(f"{stage:{w}s} {n:6d} {ok:6d}  {worst:.2e}")

    def end(self, show=True):
        if show:
            self.show()
        bad = [s for s, (n, ok, _) in self.rows.items() if ok != n] or ([] if self.rows else ["no item compared"])
        if bad:
            raise SystemExit(f"MISMATCH in: {', '.join(bad)}")


def gap(a, b):
    """Largest absolute difference; infinite when the shapes or the NaN places differ."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(np.nanmax(d)) if d.size and not np.isnan(d).all() else 0.0


def release():
    return nw.Release(RELEASE)


# ---------- val, from the cache ----------

def val(limit=None):
    from model import baselines, flagship as fl, metrics, score_flagship as sf
    baselines.check_lock("val")
    with contextlib.redirect_stdout(io.StringIO()):
        records = baselines.load_rows()
    _, ids = sf.populations(records)
    index, _, _ = sf.read_cache(sf.CACHE)
    groups = sf.recording_groups(index)
    assert sorted(groups) == ids
    cache = fl.Cache(sf.CACHE)
    rel, t = release(), Table()
    use = ids[:limit] if limit else ids
    out = {}
    for k in use:
        s, e, m, c = (np.stack(x) for x in zip(*[cache.raw_group(g) for g in groups[k]]))
        out[k] = rel.read(s, e, m, c)

    saved = []
    for name in rel.naming:
        z = np.load(RUNS / rel.manifest["networks"][name]["run"] / "passes/p17_val.npz", allow_pickle=False)
        assert z["ids"].tolist() == ids and z["species_list"].tolist() == rel.species
        pos = {k: i for i, k in enumerate(ids)}
        t.add(f"{name} log prior", gap(rel.nets[name].log_prior.numpy(), z["log_prior"]), 1e-6)
        for k in use:
            t.add(f"{name} logits, by recording", gap(out[k]["logits"][name].mean(0), z["logits"][pos[k]]), TOL_LOGIT)
        saved.append(nw.softmax(z["logits"].astype(np.float64) + z["log_prior"].astype(np.float64)))
    p_saved = np.mean(saved, axis=0)
    for k in use:
        t.add("species probabilities, by recording", gap(out[k]["probabilities"], p_saved[pos[k]]), TOL_LOGIT)

    for name in rel.seeds:
        g = np.load(GROUPS / f"groups_{rel.manifest['networks'][name]['run']}.npz", allow_pickle=False)
        assert g["species"].tolist() == rel.species
        owner, net = g["owner"].tolist(), rel.nets[name]
        t.add(f"{name} A and slope", max(gap(net.A.numpy(), g["A"]), gap(net.slope().numpy(), g["slope"])), 1e-6)
        row = 0
        for k in ids:
            n = len(groups[k])
            assert owner[row:row + n] == [k] * n
            if k in out:
                lg = out[k]["logits"][name] + net.log_prior.numpy()
                t.add(f"{name} logits of every group, by recording", gap(lg, g["logits"][row:row + n]), TOL_LOGIT)
                t.add(f"{name} readings of every group, by recording",
                      gap(out[k]["r"][name], g["r"][row:row + n]), TOL_LOGIT)
            row += n
        assert row == len(owner)
    z = np.load(TW23, allow_pickle=False)
    assert z["ids"].tolist() == ids
    for k in use:
        t.add("temperature, by recording", gap(out[k]["temperature"], z["T"][pos[k]]), TOL_T)
    if limit:
        return t
    t.show()
    true = np.array([rel.species.index(records[k]["species"]) for k in ids])
    ok = np.array([int(np.argmax(out[k]["probabilities"])) for k in ids]) == true
    by_species = np.mean([ok[true == s].mean() for s in sorted(set(true.tolist()))])
    rows = [{"y": records[k]["y"], "person": records[k]["person"], "T": out[k]["temperature"]} for k in ids]
    got = (f"{100 * ok.mean():.1f}", f"{100 * by_species:.1f}", f"{metrics.balanced_mae(rows, 'T', 'person'):.3f}")
    print(f"from the package's outputs on {len(ids)} val recordings: top-1 {got[0]}, species-balanced top-1 {got[1]}, "
          f"recordist-balanced temperature error {got[2]} degC")
    if got != RECORD:
        raise SystemExit(f"MISMATCH: the numbers of record are {' / '.join(RECORD)}")
    t.end(show=False)
    return t


# ---------- from audio ----------

class Prepared:
    """What data/prepare_data.py and model/cache_ext.py left for the iNaturalist recordings: decode rows, clip
    rows, shards, cache rows. No selection or record file: nothing here holds a label."""

    def __init__(self):
        import song_rule
        self.decoded = {r["recording_id"]: r for r in csv.DictReader(open(INAT / "decoded.csv"))}
        self.clips = {}
        rows = list(csv.DictReader(open(INAT / "clips.csv")))
        for r, kind in zip(rows, song_rule.kinds(rows)):
            self.clips.setdefault(r["recording_id"], []).append(
                (int(r["shard"]), int(r["index"]), kind == "song", r["excess_p99_db"], r["digital_silence_frac"]))
        self.rows, self.part = {}, {}
        for r in csv.DictReader(open(INAT / "v3/index.csv")):
            self.rows.setdefault(r["recording_id"], []).append((int(r["pos"]), int(r["row"])))
            self.part[r["recording_id"]] = r["part"]
        self.spec = np.load(INAT / "v3/spec.npy", mmap_mode="r")
        self.env = np.load(INAT / "v3/env.npy", mmap_mode="r")
        self._maps = {}

    def shard(self, kind, k):
        if (kind, k) not in self._maps:
            self._maps[(kind, k)] = np.load(INAT / f"spectrograms/{kind}_{k:05d}.npy", mmap_mode="r")
        return self._maps[(kind, k)]

    def stored(self, rid, kind):
        return np.stack([self.shard(kind, c[0])[c[1]] for c in self.clips[rid]])


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def front_end(rid, pre, t, cache_rows):
    """One recording from its audio file through the front end, each stage against what is on disk. Returns the
    package's groups, or None when a stage before them differs or the recording has no song window."""
    d = pre.decoded[rid]
    audio, native, info = fe.decode(d["audio_url"])
    native_sr = info["native_sr"]
    same = (sha(audio) == d["sha256_44k"] and sha(native) == d["sha256_native"] and native_sr == int(d["native_sr"]))
    t.add("decode: both hashes and the native rate", same)
    win = fe.windows(audio, native, native_sr)
    clips = pre.clips[rid]
    shard = max(gap(win[kind], pre.stored(rid, kind)) for kind in ("spec", "env", "oenv")) \
        if len(clips) == len(win["song"]) else np.inf
    bg = pre.shard("bg", clips[0][0])[int(d["bg_index"])]
    t.add("windows: spec, env, oenv and bg at float16", max(shard, gap(win["bg"], bg)))
    stats = [(f"{e:.4f}", f"{q:.4f}") for e, q in zip(win["excess"], win["silence"])] == [c[3:5] for c in clips]
    t.add("song statistics: excess and silence share as the clip table writes them", stats)
    song = win["song"].tolist() == [c[2] for c in clips]
    t.add("song rule: every window's verdict", song)
    if not (same and shard == 0 and stats and song) or not win["song"].any():
        return None
    spec, env = fe.song_arrays(win)
    if cache_rows:
        rows = [row for _, row in sorted(pre.rows[rid])]
        t.add("cache rows: spec and env at float16", max(gap(spec, pre.spec[rows]), gap(env, pre.env[rows])))
    return fe.groups(spec, env, np.flatnonzero(win["song"]), native_sr), native_sr


def dev(limit=None):
    from model import baselines, flagship as fl
    baselines.check_lock("dev")
    z = np.load(DEV_NZ4, allow_pickle=False)
    ids = z["ids"].tolist()
    rel, pre, t = release(), Prepared(), Table()
    assert z["species_list"].tolist() == rel.species
    assert sorted(k for k, p in pre.part.items() if p == "val") == sorted(ids)
    cache = fl.Cache(INAT / "v3")
    saved_t = {}
    for name in rel.seeds:
        k = np.load(DEV_T / f"dev_{rel.manifest['networks'][name]['run']}.npz", allow_pickle=False)
        assert k["ids"].tolist() == ids
        saved_t[name] = k["T"]
    for i, rid in enumerate(ids[:limit] if limit else ids):
        got = front_end(rid, pre, t, True)
        if got is None:
            continue
        (s, e, m, c), _ = got
        rows = [row for _, row in sorted(pre.rows[rid])]
        ref = [np.stack(x) for x in zip(*[cache.raw_group(g) for g in fl.eval_groups(rows)])]
        t.add("groups: spec, env, mask and cont", max(gap(a, b) for a, b in zip((s, e, m, c), ref)))
        out = rel.read(s, e, m, c)
        for name in rel.naming:
            run = rel.manifest["networks"][name]["run"]
            t.add(f"{name} logits, by recording", gap(out["logits"][name].mean(0), z[f"logits__{run}"][i]), TOL_LOGIT)
        for name in rel.seeds:
            t.add(f"{name} temperature, by recording", gap(out["seed_temperature"][name], saved_t[name][i]), TOL_T)
    if not limit:
        t.end()
    return t


def dev_saved(i, rel):
    """Dev recording i from the saved reads: (audio path, species probabilities, temperature). Reads no label."""
    z = np.load(DEV_NZ4, allow_pickle=False)
    rid = z["ids"].tolist()[i]
    p = np.mean([nw.softmax(z[f"logits__{rel.manifest['networks'][n]['run']}"][i].astype(np.float64)
                            + rel.nets[n].log_prior.numpy().astype(np.float64)) for n in rel.naming], axis=0)
    seeds = []
    for n in rel.seeds:
        k = np.load(DEV_T / f"dev_{rel.manifest['networks'][n]['run']}.npz", allow_pickle=False)
        assert k["ids"].tolist()[i] == rid
        seeds.append(float(k["T"][i]))
    with open(INAT / "decoded.csv") as f:
        path = next(r["audio_url"] for r in csv.DictReader(f) if r["recording_id"] == rid)
    return path, p, float(np.mean(seeds))


def windows(limit=None, seed=0):
    pre, t = Prepared(), Table()
    have = [k for k, d in pre.decoded.items() if Path(d["audio_url"]).is_file()]
    sets = {"above 96 kHz": [k for k in have if int(pre.decoded[k]["native_sr"]) > 96_000],
            "60 s": [k for k in have if float(pre.decoded[k]["decoded_s"]) >= 59.99]}
    for tag, ids in sets.items():
        ids = sorted(ids)
        if limit:
            ids = [ids[i] for i in sorted(np.random.default_rng(seed).choice(len(ids), limit, replace=False))]
        part, t0 = Table(), time.perf_counter()
        for rid in ids:
            front_end(rid, pre, part, rid in pre.rows)
        for stage, row in part.rows.items():
            t.rows[f"{tag}: {stage}"] = row
        print(f"{tag}: {len(ids)} recordings in {time.perf_counter() - t0:.0f} s", flush=True)
    if not limit:
        t.end()
    return t


if __name__ == "__main__":
    {"val": val, "dev": dev, "windows": windows}[sys.argv[1]]()
