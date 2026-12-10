"""The noise probe at scoring of notes/DECISIONS.md D9 (10 Dec lines): does added noise make loud dev recordings
read like faint ones?

    OMP_NUM_THREADS=4 nice -n 10 uv run --offline python -m model.noise_probe --device cpu --choices FILE

What D9 fixes, and nothing else is chosen here:
- two kinds of noise: "stored", a window of the pool of stored windows (data/noise_pool.py, (a)); "stationary",
  stationary noise with the spectrum of a donor recording's background, and the envelope channels at the donor's
  median band levels (data/noise_pool.py, (b)). Donors are iNaturalist train rows only: the kept pool windows of
  that source, uniformly; the cached iNaturalist train recordings whose background prominence is under 6 dB, a
  recordist with weight proportional to the square root of their recordings, then one of their recordings
  uniformly;
- noise is added to the loud third of the dev recordings (the thirds as they stand on record:
  experiments/next_runs/z_snr.py, cuts printed as 23 and 29 dB) so that each recording's song level (the 99th
  percentile of the cache's channel 0, median over its first four windows) falls to the faint third's median;
- five draws from a fixed seed; the loud third's top-1 (species_s0's prior, D37's exclude list) averaged over
  the draws, in xd_N1 and xd_N1b; a kind passes when it falls to 83.7 or lower in xd_N1 and 81.2 or lower in
  xd_N1b; what follows each outcome is D9's.

Gates, before any noisy read, each stopping the probe: each network's dev read, recomputed from its weights as
model.score_dev reads it (EMA weights, BatchNorm on the run's own train mix), equals what
experiments/expand_data/dev_scores.json holds (every measure, subset and prior, value and range); the faint,
middle and loud thirds' top-1 equal the record's (80.1, 87.1, 87.2 for xd_N1; 75.2, 88.6, 87.2 for xd_N1b); every
loud recording rebuilt from its shards without noise equals its cache rows (cache_v3's tolerance) and has the
cache's song level. The probe also refuses to start without the choices file (--choices), whose hash it records.

How noise enters (the choices file has the reasons): every stored window of a loud dev recording is read from the
shards and mixed with noise in power at full resolution (dB spectrogram, envelope, octave bands), rounded to
float16 as the shards store windows, and the recording is then rebuilt exactly as cache_v3 builds a cache
(backgrounds over all its stored windows); its cached windows are the ones scored. One noise gain per recording
and draw is solved so that the rebuilt song level equals the target.

Writes --out (default experiments/next_runs/noise_probe.json): counts and rates only, no recording id, no
recordist. The per-recording detail (ids, gains, levels, correctness) goes to probe_detail.npz in the pool
folder, which is git-ignored. Reads nothing else from the network and no test row: baselines.check_lock and
score_dev's dev-only prediction call.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import noise_pool as npool  # noqa: E402
import prepare_data  # noqa: E402
from model import baselines, cache_v3, paths  # noqa: E402

FLAGSHIP = paths.CACHE / "flagship"
V3 = paths.CACHE / "v3"
INAT = paths.CACHE / "expand" / "inat"
DEV_CACHE = INAT / "v3"
EXPAND_DATA = ROOT / "experiments" / "expand_data"
DEV_SCORES = EXPAND_DATA / "dev_scores.json"
DEV_PREDS = EXPAND_DATA / "dev_scores.npz"
EXCLUDE = EXPAND_DATA / "dev_exclude_ids.txt"
OUT = ROOT / "experiments" / "next_runs" / "noise_probe.json"
RUNS = (("xd_N1", "n1"), ("xd_N1b", "n1b"))      # run folder, its name in dev_scores
PRIOR = "species_s0"
RECORD_THIRDS = {"n1": (80.1, 87.1, 87.2), "n1b": (75.2, 88.6, 87.2)}   # faint, middle, loud (evidence.md 8)
RECORD_CUTS = (23.0, 29.0)
MARKS = {"n1": 83.7, "n1b": 81.2}
KINDS = ("stationary", "stored")
KIND_CODE = {"stationary": 1, "stored": 2}
DRAWS = 5
SEED = 0
GAIN_DB = (-100.0, 100.0)       # the search range of the noise gain
LEVEL_ATOL = 0.05               # dB: a solved song level must be this close to the target
FLOOR = cache_v3.FLOOR_DB
OCT_FLOOR = prepare_data.OCT_FLOOR_DB
POOL_SOURCE = "inat"
INAT_DONOR_REASONS = ("used", "over the cap", "no song window")
THREADS = 4


# ---------- mixing ----------

def db_mix(a_db, b_db, g_db, floor=FLOOR):
    """Power sum of two dB arrays, the second raised by g_db: 10 log10(10^(a/10) + 10^((b+g)/10)), floored. A NaN
    in a (a band the recording cannot hold) stays NaN; a NaN in b adds nothing."""
    a = np.asarray(a_db, np.float64)
    b = np.asarray(b_db, np.float64)
    pb = np.where(np.isfinite(b), 10.0 ** ((np.where(np.isfinite(b), b, 0.0) + g_db) / 10), 0.0)
    with np.errstate(invalid="ignore"):
        return np.maximum(10 * np.log10(10.0 ** (a / 10) + pb), floor)


def amp_mix(a, b, g_db):
    """Amplitude envelopes of two independent signals, the second's power raised by g_db: sqrt(a^2 + G b^2)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.sqrt(a * a + 10.0 ** (g_db / 10) * b * b)


def to16(x):
    """As the shards and caches store values: float16, read back as float32."""
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def mix(rec, noise, g_db):
    """rec, noise: {"spec" m x F x T dB, "env" m x L amplitude, "oenv" m x 8 x L dB} -> the mixed windows,
    rounded as the shards store them."""
    return {"spec": to16(db_mix(rec["spec"], noise["spec"], g_db)),
            "env": to16(amp_mix(rec["env"], noise["env"], g_db)),
            "oenv": to16(db_mix(rec["oenv"], noise["oenv"], g_db, OCT_FLOOR))}


def cache_arrays(rec, song):
    """A recording's stored windows -> its cache rows for the windows at positions `song`, as cache_v3 builds
    them: (n x 2 x F x T/8, n x 8 x L) float32 of float16 values."""
    p10, level = cache_v3.spec_background(rec["spec"])
    spec = np.stack([cache_v3.spec_window(rec["spec"][j], p10, level) for j in song])
    raw = cache_v3.env_raw(rec["env"], rec["oenv"])
    ep10 = cache_v3.env_background(raw)
    env = np.stack([cache_v3.env_window(raw[j], ep10) for j in song])
    return to16(spec), to16(env)


def song_level(spec, song):
    """The record's song level of a recording from its stored dB windows (data/noise_pool.song_level)."""
    p10, _ = cache_v3.spec_background(spec)
    return npool.song_level(spec, p10, song)


def solve_gain(rec, noise, song, target, lo=GAIN_DB[0], hi=GAIN_DB[1]):
    """The noise gain (dB) at which the mixed recording's song level equals target, and that level. Stops when
    the range cannot reach the target."""
    from scipy.optimize import brentq
    ps = 10.0 ** (np.asarray(rec["spec"], np.float64) / 10)
    pn = 10.0 ** (np.asarray(noise["spec"], np.float64) / 10)

    def level(g):
        return song_level(to16(np.maximum(10 * np.log10(ps + 10.0 ** (g / 10) * pn), FLOOR)), song)

    f_lo, f_hi = level(lo) - target, level(hi) - target
    if not (f_lo > 0 > f_hi):
        raise SystemExit(f"refused: the noise cannot bring a song level to {target:.2f} dB within {lo:g} to "
                         f"{hi:g} dB of gain (levels {f_lo + target:.2f} and {f_hi + target:.2f})")
    g = brentq(lambda x: level(x) - target, lo, hi, xtol=1e-4, maxiter=200)
    got = level(g)
    if abs(got - target) > LEVEL_ATOL:
        raise SystemExit(f"refused: the solved song level is {got:.3f} dB against the target {target:.3f}")
    return float(g), float(got)


# ---------- the two kinds ----------

SPEC = prepare_data.Spec(256, 64)


def stationary_noise(bg, env_median, m, rng, spec=SPEC, n_samples=prepare_data.WINDOW):
    """m windows of stationary noise shaped to a donor's background: white Gaussian noise through prepare_data's
    STFT (Spec.power, Spec.db), each bin then shifted in dB so that its median over all the frames of the m
    windows equals bg (the donor's per-bin median over live frames), floored and rounded as stored. The envelope
    channels are the donor's median band levels, constant: broadband amplitude 10^(env_median[0]/20), octave rows
    0..6 at env_median[1..7] dB (NaN where the donor has no band), row 7 NaN."""
    db = np.stack([spec.db(spec.power(rng.standard_normal(n_samples))) for _ in range(m)])
    med = np.median(db.transpose(1, 0, 2).reshape(db.shape[1], -1), axis=1)
    db = to16(np.maximum(db + (np.asarray(bg, np.float64) - med)[None, :, None], FLOOR))
    em = np.asarray(env_median, np.float64)
    length = n_samples * prepare_data.ENV_SR // prepare_data.SR
    env = np.full((m, length), 10 ** (em[0] / 20) if np.isfinite(em[0]) else 0.0)
    oenv = np.full((m, 8, length), np.nan)
    oenv[:, :7] = em[1:8, None]
    return {"spec": db, "env": to16(env), "oenv": oenv.astype(np.float32)}


def stored_noise(pool, i, m):
    """Pool window i as the noise of every one of a recording's m stored windows."""
    return {"spec": np.repeat(np.asarray(pool["spec"][i], np.float32)[None], m, 0),
            "env": np.repeat(np.asarray(pool["env"][i], np.float32)[None], m, 0),
            "oenv": np.repeat(np.asarray(pool["oenv"][i], np.float32)[None], m, 0)}


def recordist_draw(rng, recordists):
    """An index into recordists: a recordist with weight proportional to the square root of their entries, then
    one of their entries uniformly."""
    recordists = np.asarray(recordists)
    units, counts = np.unique(recordists, return_counts=True)
    w = np.sqrt(counts.astype(np.float64))
    u = units[rng.choice(len(units), p=w / w.sum())]
    idx = np.flatnonzero(recordists == u)
    return int(idx[rng.integers(0, len(idx))])


def draw_rng(kind, draw, pos, seed=SEED):
    """The generator of one recording's noise in one draw of one kind."""
    return np.random.default_rng([seed, KIND_CODE[kind], draw, pos])


# ---------- donors ----------

def check_donors(ids, inat_lines, reserved, dev_ids, locked, cached_only=False):
    """Stop unless every donor is an iNaturalist train row with a build line (cached, over the cap or without a
    song window; cached only for backgrounds), and none is a fold-1 split row of any split, an ECOSoundSet
    recording, a dev recording or a locked test row."""
    reasons = ("used",) if cached_only else INAT_DONOR_REASONS
    bad = [k for k in ids
           if (inat_lines.get(k) or {}).get("part") != "train" or inat_lines[k].get("reason") not in reasons
           or k in reserved or k in dev_ids or k in locked]
    if bad:
        raise SystemExit(f"refused: {len(bad)} probe donors are not iNaturalist train rows")
    return list(ids)


def probe_donors(pool_rows, donors, inat_lines, reserved, dev_ids, locked):
    """(pool rows of the stored kind, rows of donors.npz for the stationary kind), iNaturalist train rows only."""
    stored = [i for i, r in enumerate(pool_rows) if r["source"] == POOL_SOURCE]
    check_donors([pool_rows[i]["recording_id"] for i in stored], inat_lines, reserved, dev_ids, locked)
    bgs = np.flatnonzero((donors["source"] == POOL_SOURCE) & donors["eligible"])
    check_donors([str(donors["ids"][i]) for i in bgs], inat_lines, reserved, dev_ids, locked, cached_only=True)
    if not len(stored) or not len(bgs):
        raise SystemExit("refused: a kind has no iNaturalist donor")
    return stored, bgs


# ---------- reads ----------

def thirds(levels):
    """The record's thirds (z_snr.py): cuts at the 1/3 and 2/3 quantiles; 0 faint, 1 middle, 2 loud."""
    q = np.quantile(levels, [1 / 3, 2 / 3])
    return q, np.digitize(levels, q)


def passes(mean_top1, mark):
    """A network meets a kind's mark when its mean top-1, in points to one decimal as the record gives it, is at
    or under the mark."""
    return round(mean_top1, 1) <= mark


def verdict(kind_passes):
    """D9's outcome from {"stationary": bool, "stored": bool} (a kind passes only in both networks)."""
    if kind_passes["stationary"]:
        return ("the stationary kind passes", "the input code is written for it, the mixing probability and "
                "level range are fixed from the measured backgrounds before any run, and the arm runs under R14")
    if kind_passes["stored"]:
        return ("only the stored-window kind passes", "nothing is built; the line reopens when the kept pool holds "
                "2,100 windows from 70 or more recordists, which needs noise from outside the training sources "
                "and an entry of its own")
    return ("neither passes", "nothing is built, and noise is recorded as not the lever at this level")


def dev_levels(view, recs):
    """Song level of each recording from the cache (z_snr.py): channel 0 of its first four windows."""
    out = []
    for k in recs:
        rows = view.rec_rows[k][:npool.LEVEL_WINDOWS]
        spec = view.raw_group(list(rows))[0][:len(rows), 0]
        out.append(float(np.median([np.percentile(w, 99) for w in spec])))
    return np.array(out)


def shard_recording(k, clips_by, song_items, sh):
    """A dev recording's stored windows from the shards, float32 of the stored values, and the positions of its
    cached windows among them."""
    wins = clips_by[k]
    items = [(w["shard"], w["index"]) for w in wins]
    where = {x: j for j, x in enumerate(items)}
    song = [where[x] for x in song_items[k]]
    rec = {"spec": sh.rows("spec", items).astype(np.float32), "env": sh.rows("env", items).astype(np.float32),
           "oenv": sh.rows("oenv", items).astype(np.float32)}
    return rec, song


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_reads(got, want, names):
    """Every value and range of the named runs, under every prior and subset of want; the largest difference."""
    worst = 0.0
    for label, block in want.items():
        for subset in ("all", "lossless", "lossy"):
            for name in names:
                for measure, cell in block[subset][name].items():
                    g = got[label][subset][name][measure]
                    for a, b in [(g["value"], cell["value"])] + list(zip(g["ci"] or [], cell["ci"] or [])):
                        worst = max(worst, abs(a - b))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pool", type=Path, default=npool.OUT)
    ap.add_argument("--choices", type=Path, required=True, help="the choices fixed before the read")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--kinds", default=",".join(KINDS), help="the kinds to read, of " + ",".join(KINDS))
    a = ap.parse_args(argv)
    kinds = tuple(k for k in KINDS if k in a.kinds.split(","))
    if not kinds or set(a.kinds.split(",")) - set(KINDS):
        ap.error(f"--kinds takes some of {','.join(KINDS)}")
    if a.device != "cpu":
        ap.error("the probe runs on the CPU")
    import torch
    from model import finetune_eco as fe
    from model import score_dev as sd
    from model import score_split as ss
    torch.set_num_threads(THREADS)
    baselines.check_lock("dev")
    out = paths.refuse_foreign_output(a.out)
    if not a.choices.is_file() or not a.choices.read_text().strip():
        raise SystemExit("refused: the choices file is missing or empty")
    choices_sha = _sha(a.choices)

    # the pool and the donors
    pool_rows, pool, pool_meta = npool.load_pool(a.pool)
    donors = npool.load_donors(a.pool)
    inat_lines = npool.extra_lines(DEV_CACHE)
    view = sd.dev_view(V3, DEV_CACHE)
    recs = sd.dev_recordings(view)
    dev_ids = set(recs) | {k for k, v in inat_lines.items() if v["part"] == "dev"}
    stored_i, bg_i = probe_donors(pool_rows, donors, inat_lines, fe.reserved_ids(), dev_ids,
                                  baselines.locked_test_ids())
    print(f"donors: stored kind {len(stored_i)} pool windows of "
          f"{len({pool_rows[i]['recording_id'] for i in stored_i})} recordings and "
          f"{len({pool_rows[i]['recordist'] for i in stored_i})} recordists; stationary kind {len(bg_i)} "
          f"backgrounds of {len(set(donors['recordist'][bg_i]))} recordists", flush=True)

    # the record: dev read, exclusions, thirds
    want = json.loads(DEV_SCORES.read_text())
    rec_preds = sd.load_preds(DEV_PREDS)
    if list(rec_preds["ids"]) != list(recs):
        raise SystemExit("refused: the dev view's recordings are not the recorded read's")
    excl_sha = _sha(EXCLUDE)
    if excl_sha != want["excluded"]["sha256"]:
        raise SystemExit("refused: the exclude list is not the one the recorded read used")
    listed = set(EXCLUDE.read_text().split())
    keep = [k for k in recs if k not in listed]
    sp_i = {s: i for i, s in enumerate(rec_preds["species_list"])}
    true = np.array([sp_i[view.extra_records[k]["species"]] for k in keep])
    lp0 = rec_preds["log_prior"][PRIOR]
    levels = dev_levels(view, keep)
    cuts, third = thirds(levels)
    if tuple(np.round(cuts, 1)) != RECORD_CUTS:
        raise SystemExit(f"refused: the thirds' cuts are {cuts.round(2)}, not the record's {RECORD_CUTS}")
    target = float(np.median(levels[third == 0]))
    literal = np.digitize(levels, RECORD_CUTS)
    loud = [k for k, b in zip(keep, third) if b == 2]
    pos_of = {k: i for i, k in enumerate(keep)}
    print(f"thirds: cuts {cuts[0]:.3f} and {cuts[1]:.3f} dB, {np.bincount(third).tolist()} recordings; faint "
          f"median {target:.3f} dB; cuts of exactly 23 and 29 dB would place {int((literal != third).sum())} "
          "recordings in another third", flush=True)

    # gate: loud recordings rebuilt from the shards
    clips_by = npool.stored_windows([r for r in npool._rows(INAT / "clips.csv") if r["recording_id"] in set(loud)])
    song_items = {k: v["song"] for k, v in npool.cache_windows(DEV_CACHE).items() if k in set(loud)}
    sh = cache_v3.Shards(INAT / "spectrograms")
    gap = {"spec": 0.0, "env": 0.0, "level": 0.0}
    for k in loud:
        rec, song = shard_recording(k, clips_by, song_items, sh)
        s, e = cache_arrays(rec, song)
        rows = view.rec_rows[k]
        for j in range(0, len(rows), 4):
            cs, ce, _, _ = view.raw_group(rows[j:j + 4])
            n = len(rows[j:j + 4])
            gap["spec"] = max(gap["spec"], float(np.abs(cs[:n] - s[j:j + n]).max()))
            env = e[j:j + n].copy()
            env[:, ~view.avail[k]] = 0.0
            gap["env"] = max(gap["env"], float(np.abs(ce[:n] - env).max()))
        gap["level"] = max(gap["level"], abs(song_level(rec["spec"], song) - levels[pos_of[k]]))
    print(f"gate, shards against the cache: spec {gap['spec']:.4f}, env {gap['env']:.4f}, song level "
          f"{gap['level']:.4f} dB", flush=True)
    if max(gap["spec"], gap["env"]) > cache_v3.CHECK_ATOL or gap["level"] > LEVEL_ATOL:
        raise SystemExit("refused: a loud recording rebuilt from its shards is not its cache rows")

    # gate: each network's dev read and the thirds
    nets, clean = {}, {}
    logits = {PRIOR: rec_preds["logits"][PRIOR]}
    log_prior = {PRIOR: lp0}
    for run, name in RUNS:
        path = FLAGSHIP / run
        sd.check_finished(path)
        net, info, joint, train = ss.load_net(path, "cpu")
        if list(info["species"]["species"]) != list(rec_preds["species_list"]):
            raise SystemExit(f"{run} names a different species list")
        if any(not np.array_equal(getattr(joint, x), getattr(view, x))
               for x in ("spec_mean", "spec_std", "env_mean", "env_std")):
            raise SystemExit(f"{run} trained with another standardisation than the dev view's")
        if set(train) & set(recs):
            raise SystemExit(f"refused: {run} trained on dev recordings")
        for key, sha in fe.extra_fingerprints([(sd.DEV, DEV_CACHE)]).items():
            if info["fingerprints"][key] != sha:
                raise SystemExit(f"refused: {run} trained on another build of the inat cache")
        with torch.no_grad():
            pred = sd.predict_dev(net, view, recs, "cpu")
        logits[name] = np.stack([pred[k]["logits"] for k in recs]).astype(np.float32)
        log_prior[name] = net.log_prior.detach().cpu().numpy().astype(np.float32)
        nets[name] = net
        print(f"{run}: dev read, largest logit difference from the record "
              f"{float(np.abs(logits[name] - rec_preds['logits'][name]).max()):.2e}", flush=True)
    preds = {k: rec_preds[k] for k in ("ids", "species", "unit", "lossless", "source", "species_list")}
    preds.update(logits=logits, log_prior=log_prior)
    preds, _ = sd.drop_ids(preds, EXCLUDE)
    got = sd.reads(preds, [PRIOR], (), want["boot"], want["seed"])["reads"]
    worst = compare_reads(got, want["reads"], [n for _, n in RUNS])
    print(f"gate, dev reads against dev_scores.json: largest difference {worst:.6f}", flush=True)
    if worst > 0:
        raise SystemExit("refused: a network's dev read is not the recorded one")
    gate_thirds = {}
    for _, name in RUNS:
        ok = sd.correct(preds["logits"][name], lp0, true)
        clean[name] = ok
        got3 = tuple(round(100 * float(ok[third == b].mean()), 1) for b in range(3))
        gate_thirds[name] = got3
        print(f"gate, {name} top-1 by third (faint, middle, loud): {got3}; record {RECORD_THIRDS[name]}", flush=True)
        if got3 != RECORD_THIRDS[name]:
            raise SystemExit("refused: the thirds' top-1 is not the record's")

    # the noisy reads
    loud_i = np.array([pos_of[k] for k in loud])
    rows_of = {k: view.rec_rows[k] for k in loud}
    orig = view.raw_group
    res, detail = {}, {"ids": np.array(loud)}
    for kind in kinds:
        top = {name: [] for _, name in RUNS}
        gains, lev = np.zeros((DRAWS, len(loud))), np.zeros((DRAWS, len(loud)))
        donor = np.zeros((DRAWS, len(loud)), np.int64)
        oks = {name: np.zeros((DRAWS, len(loud)), bool) for _, name in RUNS}
        for d in range(DRAWS):
            noisy = {}
            for p, k in enumerate(loud):
                rec, song = shard_recording(k, clips_by, song_items, sh)
                rng = draw_rng(kind, d, p)
                m = len(rec["spec"])
                if kind == "stored":
                    i = stored_i[int(rng.integers(0, len(stored_i)))]
                    noise = stored_noise(pool, i, m)
                else:
                    i = int(bg_i[recordist_draw(rng, donors["recordist"][bg_i])])
                    noise = stationary_noise(np.asarray(donors["bg"][i], np.float32), donors["env_median"][i], m,
                                             rng)
                g, got_level = solve_gain(rec, noise, song, target)
                s, e = cache_arrays(mix(rec, noise, g), song)
                e[:, ~view.avail[k]] = 0.0
                for j, r in enumerate(rows_of[k]):
                    noisy[r] = (s[j], e[j])
                gains[d, p], lev[d, p], donor[d, p] = g, got_level, i

            def patched(rows, noisy=noisy):
                spec, env, mask, cont = orig(rows)
                for j, r in enumerate(rows):
                    if r in noisy:
                        spec[j], env[j] = noisy[r]
                return spec, env, mask, cont

            view.raw_group = patched
            try:
                for _, name in RUNS:
                    with torch.no_grad():
                        pred = sd.predict_dev(nets[name], view, loud, "cpu")
                    lg = np.stack([pred[k]["logits"] for k in loud])
                    ok = sd.correct(lg, lp0, true[loud_i])
                    oks[name][d] = ok
                    top[name].append(100 * float(ok.mean()))
            finally:
                view.raw_group = orig
            print(f"{kind}, draw {d + 1}/{DRAWS} done", flush=True)
        res[kind] = {"gain_db": {"median": float(np.median(gains)), "min": float(gains.min()),
                                 "max": float(gains.max())},
                     "level_error_max_db": float(np.abs(lev - target).max()),
                     "networks": {}}
        for run, name in RUNS:
            mean = float(np.mean(top[name]))
            res[kind]["networks"][run] = {"draws_top1": [round(x, 2) for x in top[name]], "mean_top1": round(mean, 2),
                                          "clean_top1": round(100 * float(clean[name][loud_i].mean()), 1),
                                          "mark": MARKS[name], "passes": passes(mean, MARKS[name]),
                                          "right_to_wrong_mean": round(float((clean[name][loud_i][None]
                                                                              & ~oks[name]).sum(1).mean()), 1)}
        res[kind]["passes"] = all(v["passes"] for v in res[kind]["networks"].values())
        detail.update({f"{kind}_gain_db": gains, f"{kind}_level": lev, f"{kind}_donor": donor,
                       **{f"{kind}_ok_{n}": oks[n] for _, n in RUNS}})

    if len(kinds) == len(KINDS) or res.get("stationary", {}).get("passes"):
        what, follows = verdict({k: res.get(k, {}).get("passes", False) for k in KINDS})
    else:
        what, follows = ("not decided: only " + ", ".join(kinds) + " read, and it does not pass",
                         "D9's outcome needs the kinds not read")
    result = {
        "decision": "notes/DECISIONS.md D9, 10 Dec lines",
        "choices_sha256": choices_sha,
        "pool": {"meta_sha256": _sha(Path(a.pool) / "meta.json"), "kept_windows": pool_meta["counts"]["kept_windows"]},
        "donors": {"stored": {"windows": len(stored_i),
                              "recordings": len({pool_rows[i]["recording_id"] for i in stored_i}),
                              "recordists": len({pool_rows[i]["recordist"] for i in stored_i})},
                   "stationary": {"recordings": int(len(bg_i)),
                                  "recordists": int(len(set(donors["recordist"][bg_i])))}},
        "gates": {"dev_read_largest_difference": worst, "thirds_top1": {n: list(v) for n, v in gate_thirds.items()},
                  "shards_against_cache": gap},
        "thirds": {"cuts_db": [round(float(c), 3) for c in cuts], "recordings": np.bincount(third).tolist(),
                   "faint_median_db": round(target, 3),
                   "moved_by_cuts_of_exactly_23_and_29": int((literal != third).sum())},
        "draws": DRAWS, "seed": SEED, "loud_recordings": len(loud), "kinds_read": list(kinds),
        "kinds_not_read": [k for k in KINDS if k not in kinds],
        "kinds": res, "verdict": what, "what_follows": follows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    npool._save_npz(Path(a.pool) / "probe_detail.npz", **detail)
    for kind in kinds:
        for run, v in res[kind]["networks"].items():
            print(f"{kind} kind, {run}: loud third top-1 {v['clean_top1']:.1f} without noise, {v['mean_top1']:.2f} "
                  f"with noise (mean of {DRAWS} draws), mark {v['mark']}: {'passes' if v['passes'] else 'fails'}")
        print(f"{kind} kind: {'passes' if res[kind]['passes'] else 'does not pass'}")
    print(f"verdict by D9: {what}; {follows}")
    print(f"written {npool.rel(out)}")
    return result


if __name__ == "__main__":
    main()
