"""D9 noise mixing at training time (model.noise_mix, train_flagship --noise-mix): off by default, the level
arithmetic, donors never from held rows, determinism, the recordist square-root weighting, and the ultrasound
blanking of mixed groups. Synthetic caches and donors with invented ids; one check on the real donors file, skipped
without the caches."""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import flagship as fl  # noqa: E402
from model import noise_mix as nm  # noqa: E402
from model import train_flagship as tf  # noqa: E402

F, T = fl.N_BINS, fl.SPEC_T
# recording -> (part, song windows, species, native rate)
RECS = {"QA01": ("train", 5, "a", 44100), "QA02": ("train", 3, "a", 96000), "QA03": ("train", 4, "b", 48000),
        "QA04": ("train", 2, "c", 44100), "QV01": ("val", 2, "a", 44100), "QV02": ("val", 3, "c", 96000)}
P_SHAPE = -6.0 + 0.03 * np.arange(F)        # p10 - level per bin of every synthetic recording


def synthetic_window(rng):
    """A cached window: channel 0 a background around 0 to 8 dB with a 40 dB song in bins 40-45, channel 1 = channel
    0 + P_SHAPE; envelopes a few dB above their p10."""
    ch0 = rng.uniform(0.0, 8.0, (F, T))
    ch0[40:46, ::3] += 40.0
    spec = np.stack([ch0, ch0 + P_SHAPE[:, None]])
    env = rng.uniform(0.0, 6.0, (8, fl.ENV_T))
    return spec.astype(np.float16), env.astype(np.float16)


def make_cache(root):
    root.mkdir(parents=True, exist_ok=True)
    n = sum(v[1] for v in RECS.values())
    rng = np.random.default_rng(0)
    spec = np.lib.format.open_memmap(root / "spec.npy", "w+", np.float16, (n, 2, F, T))
    env = np.lib.format.open_memmap(root / "env.npy", "w+", np.float16, (n, 8, fl.ENV_T))
    rows, i = [], 0
    for k, (part, nw, _, sr) in RECS.items():
        for pos in range(nw):
            spec[i], env[i] = synthetic_window(rng)
            rows.append((i, k, part, pos, 0, i, nw, sr))
            i += 1
    spec.flush()
    env.flush()
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "recording_id", "part", "pos", "shard", "idx", "n_win", "native_sr"])
        w.writerows(rows)
    (root / "meta.json").write_text(json.dumps({"n": n, "norm": {
        "spec_mean": [5.0, 5.0], "spec_std": [6.0, 6.0], "env_mean": [3.0] * 8, "env_std": [4.0] * 8}}))
    return root


def records():
    return {k: {"recording_id": k, "y": 20.0 + j, "species": v[2], "family": "F1", "genus": "G",
                "person": "inventor-" + str(j % 2), "group": k} for j, (k, v) in enumerate(RECS.items())}


def write_donors(path, ids, sources=None, recordists=None, eligible=None, seed=1):
    """A donors.npz with the noise pool pass's fields, invented values."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    level = rng.uniform(-95, -70, n).astype(np.float32)
    p10 = (level[:, None] + P_SHAPE[None]).astype(np.float32)
    np.savez(path, ids=np.array(ids), source=np.array(sources or ["inat"] * n),
             recordist=np.array(recordists if recordists is not None else range(n)),
             native_sr=np.full(n, 44100), n_stored=np.full(n, 3),
             bg=(p10 + 8.0 + rng.normal(0, 2, (n, F))).astype(np.float16), p10=p10, level=level,
             song_level=np.full(n, 30.0, np.float32), env_p10=(level[:, None] + rng.uniform(5, 15, (n, 8))).astype(
                 np.float32), env_median=(level[:, None] + 20.0 + np.zeros((n, 8))).astype(np.float32),
             prominence=np.zeros(n, np.float32), eligible=np.array(eligible if eligible is not None else [True] * n))
    return path


TRAIN = [k for k, v in RECS.items() if v[0] == "train"]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return fl.Cache(make_cache(tmp_path_factory.mktemp("v3")))


@pytest.fixture(scope="module")
def donors(tmp_path_factory):
    return write_donors(tmp_path_factory.mktemp("noise") / "donors.npz", TRAIN, recordists=[0, 0, 1, 2])


@pytest.fixture(scope="module")
def mixer(donors):
    return nm.NoiseMix(donors, TRAIN, {"QV01", "QV02"}, seed=0, p=1.0)


def items(cache, k, seeds):
    rows = tuple(cache.rec_rows[k][:4])
    return [(rows, s, True, 0) for s in seeds]


# ---------- off by default ----------

def capture(argv, cache_root, out):
    """Run the trainer on the synthetic cache to its first DataLoader; (dataset, run.json)."""
    seen = {}

    class Stop(Exception):
        pass

    def loader(ds, batch_sampler=None, **kw):
        seen["ds"] = ds
        raise Stop

    real, tf.DataLoader = tf.DataLoader, loader
    try:
        tf.main(["--cache", str(cache_root), "--passes", "1,0,0", "--pass-batches", "2", "--batch-groups", "2",
                 "--workers", "0", "--device", "cpu", "--pretrained", "none", "--no-val", "--out", str(out), *argv],
                records=records())
    except Stop:
        pass
    finally:
        tf.DataLoader = real
    return seen["ds"], json.loads((Path(out) / "run.json").read_text())


def test_option_absent_builds_no_mixer_and_records_nothing(tmp_path, cache, donors):
    assert tf.parse(["--out", "x"]).noise_mix is None
    ds, info = capture([], cache.root, tmp_path / "off")
    assert ds.noise is None
    assert "noise_mix" not in info["settings"] and "noise_code_sha" not in info["fingerprints"]
    ds_on, info_on = capture(["--noise-mix", str(donors)], cache.root, tmp_path / "on")
    assert isinstance(ds_on.noise, nm.NoiseMix)
    assert info_on["settings"]["noise_mix"]["p"] == nm.P_MIX
    assert info_on["settings"]["noise_mix"]["level_db"] == list(nm.LEVEL_DB)
    assert "noise_code_sha" in info_on["fingerprints"]
    rest = {k: v for k, v in info_on["settings"].items() if k != "noise_mix"}
    assert rest == info["settings"]


def test_without_noise_items_are_bit_identical_and_other_draws_never_move(cache, mixer):
    plain, none = fl.TrainGroups(cache), fl.TrainGroups(cache, noise=None)
    never = fl.TrainGroups(cache, noise=nm.NoiseMix(mixer.path, TRAIN, set(), seed=0, p=0.0))
    always = fl.TrainGroups(cache, noise=mixer)
    for it in items(cache, "QA01", range(6)) + items(cache, "QA02", range(6, 9)):
        a, b, c, d = plain[it], none[it], never[it], always[it]
        assert all(torch.equal(x, y) for x, y in zip(a, b))
        assert all(torch.equal(x, y) for x, y in zip(a, c))
        assert all(torch.equal(x, y) for x, y in zip(a[2:], d[2:]))      # mask, cont, crop, rhythm-off, index
        assert not torch.equal(a[0], d[0])
    ev = (tuple(cache.rec_rows["QA01"][:4]), 3, False)
    assert all(torch.equal(x, y) for x, y in zip(fl.Groups(cache)[ev], fl.Groups(cache, noise=mixer)[ev]))


def test_a_tiny_run_with_mixing_finishes(tmp_path, cache, donors):
    common = ["--cache", str(cache.root), "--passes", "1,0,0", "--pass-batches", "2", "--batch-groups", "2",
              "--workers", "0", "--device", "cpu", "--pretrained", "none", "--no-val"]
    assert tf.main(common + ["--out", str(tmp_path / "r"), "--noise-mix", str(donors)], records=records()) == "done"


# ---------- the arithmetic ----------

def test_power_sums_and_the_mixed_background_model():
    assert np.isclose(nm.dbsum(0.0, 0.0), 10 * np.log10(2))
    assert np.isclose(nm.dbsum(10.0, -200.0), 10.0)
    assert np.isclose(nm.p10_of_sum(3.0, -100.0), 3.0) and np.isclose(nm.p10_of_sum(-100.0, 3.0), 3.0)
    rng = np.random.default_rng(0)
    for ratio_db in (-10.0, 0.0, 6.0, 20.0):
        s, n = rng.exponential(1.0, 400_000), rng.exponential(10 ** (ratio_db / 10), 400_000)
        own = [10 * np.log10(np.percentile(x, 10)) for x in (s, n)]
        assert abs(nm.p10_of_sum(*own) - 10 * np.log10(np.percentile(s + n, 10))) < 0.1


def test_gain_arithmetic_by_hand():
    """One window, a flat background and noise of known level: channel 0, channel 1 and the envelope by hand."""
    n = 1
    raw_s = np.zeros((4, 2, F, T), np.float32)
    raw_s[0, 0] = 2.0
    raw_s[0, 1] = 2.0 + P_SHAPE[:, None]
    env = np.zeros((4, 8, fl.ENV_T), np.float32)
    env[0, 0], env[0, 1] = 10.0, 0.0                    # channel 1 at its p10; channels 2.. dead (0)
    z = np.full((4, F, T), -80.0, np.float32)              # the noise at -80 dB in every pooled frame
    grp = nm.Group(raw_s, n, z, np.full(F, -88.0))         # its p10 8 dB lower
    g = 75.0
    d = np.array([-5.0, -5.0] + [np.nan] * 6)
    noise_env = np.full((4, 8, fl.ENV_T), np.nan, np.float32)
    noise_env[:, 0] = np.where(np.arange(fl.ENV_T) % 2, -70.0, -76.0)   # alternating, p10 -76
    noise_env[:, 1] = -70.0
    avail = np.array([True, True, False, True, True, True, False, False])
    nm.apply_gain(raw_s, env, n, grp, g, noise_env, d, avail)
    noise = -80.0 + g                                     # -5 dB in channel 1's frame
    m = nm.dbsum(2.0 + P_SHAPE, noise)
    p10 = nm.p10_of_sum(P_SHAPE, -8.0 + noise)
    assert np.allclose(raw_s[0, 0, :, 0], m - p10, atol=0.04)
    assert np.allclose(raw_s[0, 1, :, 0], m - p10.mean(), atol=0.04)
    assert np.allclose(raw_s[0, 1] - raw_s[0, 0], (p10 - p10.mean())[:, None], atol=0.07)
    hi, lo, q = -70.0 + g + 5.0, -76.0 + g + 5.0, -76.0 + g + 5.0   # in the recording's env-p10 frame
    assert np.allclose(env[0, 0, 1::2], nm.dbsum(10.0, hi) - nm.dbsum(0.0, q), atol=0.02)
    assert np.allclose(env[0, 0, 0::2], nm.dbsum(10.0, lo) - nm.dbsum(0.0, q), atol=0.02)
    assert np.allclose(env[0, 1], 0.0, atol=0.01)        # at its p10 before, at its p10 after
    assert not env[0, 2:].any() and not raw_s[1:].any() and not env[1:].any()


def test_solved_gain_brings_the_group_to_tau(cache, mixer):
    raw_s, env, _, _ = cache.raw_group(cache.rec_rows["QA03"][:4])
    assert nm.song_level(raw_s[:4, 0]) > nm.LEVEL_DB[1]
    spec, p10, noise_env = mixer.noise(0, 4, np.random.default_rng(0))
    for tau in (nm.LEVEL_DB[0], 19.0, nm.LEVEL_DB[1]):
        grp = nm.Group(raw_s, 4, spec, p10)
        g, status = grp.solve(tau)
        assert status == "mixed"
        s, e = raw_s.copy(), env.copy()
        nm.apply_gain(s, e, 4, grp, g, noise_env, mixer.offsets_of("QA03", grp.P), cache.avail["QA03"])
        assert abs(nm.song_level(s[:4, 0]) - tau) < 0.1
    quiet = raw_s.copy()
    quiet[:, 0] = np.minimum(quiet[:, 0], 10.0)
    _, _, info = mixer.apply(quiet, env.copy(), 4, "QA03", cache.avail["QA03"], 5)
    assert info["status"] == "at or under"


def test_offsets_are_exact_when_known_and_estimated_otherwise(mixer):
    d, _, _ = nm.load_donors(mixer.path)
    j = list(d["ids"]).index("QA02")
    assert np.allclose(mixer.offsets_of("QA02", P_SHAPE), d["env_p10"][j] - d["level"][j])
    est = mixer.offsets_of("QB99", P_SHAPE)
    assert np.allclose(est[:6], nm.band_power(P_SHAPE) + mixer.kappa)
    assert np.allclose(est[6:], est[4] + mixer.omega)


# ---------- donors ----------

def test_held_rows_never_donate(tmp_path, cache, monkeypatch):
    from model import baselines
    split = tmp_path / "split.csv"
    split.write_text("recording_id,split,drop_reason\nQA01,train,\nQT01,test,\nQV09,val,\n")
    monkeypatch.setattr(baselines, "locked_test_ids", lambda: {"QL01"})
    held = nm.held_ids(cache, split)
    assert {"QV01", "QV02", "QT01", "QV09", "QL01"} <= held and not held & set(TRAIN)
    for bad in ("QV01", "QT01", "QL01"):
        path = write_donors(tmp_path / f"{bad}.npz", TRAIN + [bad])
        with pytest.raises(SystemExit, match="val, test, dev or locked"):
            nm.NoiseMix(path, TRAIN + [bad], held, seed=0)
    with pytest.raises(SystemExit, match="not training recordings"):
        nm.NoiseMix(write_donors(tmp_path / "out.npz", TRAIN + ["QX01"]), TRAIN, held, seed=0)
    with pytest.raises(SystemExit, match="D9 names"):
        nm.NoiseMix(write_donors(tmp_path / "bio.npz", TRAIN, sources=["inat", "inat", "bioacoustica", "xc"]),
                    TRAIN, held, seed=0)
    ok = nm.NoiseMix(write_donors(tmp_path / "ok.npz", TRAIN + ["QV01"], eligible=[True] * 4 + [False]),
                     TRAIN + ["QV01"], held, seed=0)          # a held row that is not eligible stays out
    assert ok.n_donors == 4


def test_the_trainer_refuses_a_val_donor(tmp_path, cache):
    path = write_donors(tmp_path / "donors.npz", TRAIN + ["QV02"])
    with pytest.raises(SystemExit, match="val, test, dev or locked"):
        capture(["--noise-mix", str(path)], cache.root, tmp_path / "run")


def test_real_donors_are_train_rows_of_the_arm_view():
    from model import finetune_eco as fe
    e = fl.CACHE.parent / "expand"
    extras = [("inat", e / "inat" / "v3"), ("bioacoustica", e / "bioacoustica" / "v3"), ("xc", e / "xc" / "v3")]
    need = [nm.DONORS / nm.DONORS_FILE, fl.CACHE / "index.csv", fe.ECO_CACHE / "index.csv"] + \
        [p / "index.csv" for _, p in extras]
    if not all(p.exists() for p in need):
        pytest.skip("the caches or the donors file are absent")
    view = fe.Joint(fl.Cache(fl.CACHE), fe.ECO_CACHE, with_eco=True, extras=extras)
    train = view.recordings("train")
    mix = nm.NoiseMix(nm.DONORS, train, nm.held_ids(view), seed=0)
    d, _, _ = nm.load_donors(nm.DONORS)
    eligible = set(d["ids"][d["eligible"]])
    assert mix.n_donors == len(eligible) and eligible <= set(train)
    assert all(view.part[k] == "train" for k in eligible)


# ---------- determinism ----------

def test_same_seeds_same_noise_and_pickling_keeps_it(cache, donors, mixer):
    it = items(cache, "QA01", [11])[0]
    a = fl.TrainGroups(cache, noise=mixer)[it]
    b = fl.TrainGroups(cache, noise=nm.NoiseMix(donors, TRAIN, set(), seed=0, p=1.0))[it]
    c = fl.TrainGroups(cache, noise=pickle.loads(pickle.dumps(mixer)))[it]
    assert all(torch.equal(x, y) for x, y in zip(a, b)) and all(torch.equal(x, y) for x, y in zip(a, c))
    other_item = fl.TrainGroups(cache, noise=mixer)[items(cache, "QA01", [12])[0]]
    assert not torch.equal(a[0], other_item[0])


def test_mixing_rate_is_p(cache, donors):
    mix = nm.NoiseMix(donors, TRAIN, set(), seed=0)
    assert mix.p == nm.P_MIX
    u = np.array([mix.draws(s)[0] for s in range(4000)])
    assert abs((u < nm.P_MIX).mean() - nm.P_MIX) < 0.025
    taus = np.array([mix.draws(s)[2] for s in range(4000)])
    assert taus.min() >= nm.LEVEL_DB[0] and taus.max() <= nm.LEVEL_DB[1]


# ---------- the synthesised noise ----------

def test_noise_signal_has_the_donor_spectrum_and_its_own_envelopes():
    """Spectrogram medians are bg; the envelopes come from the same signal: a 10 dB louder background raises every
    envelope channel by 10 dB, a brighter one raises the high bands; channels 6 and 7 are absent at 44.1 kHz."""
    bg = -70.0 - 0.1 * np.arange(F)
    spec, raw = nm.synthesise(bg, 2, np.random.default_rng(0))
    med = np.median(spec.transpose(1, 0, 2).reshape(F, -1), axis=1)
    assert np.abs(med - bg).max() < 0.1
    spec2, raw2 = nm.synthesise(bg + 10.0, 2, np.random.default_rng(0))
    assert np.allclose(np.nanmedian(raw2[:, :6], axis=(0, 2)) - np.nanmedian(raw[:, :6], axis=(0, 2)), 10.0, atol=0.1)
    _, bright = nm.synthesise(-80.0 + 0.1 * np.arange(F), 2, np.random.default_rng(0))
    up = np.nanmedian(bright[:, 1:6], axis=(0, 2)) - np.nanmedian(raw[:, 1:6], axis=(0, 2))
    assert np.all(np.diff(up) > 0)
    assert np.isnan(raw[:, 6:]).all() and np.isfinite(raw[:, :6]).all()


def test_mixed_envelopes_fluctuate_like_a_background(cache, mixer):
    """Under heavy noise the envelope channels are the noise's envelopes: they move (std over time of several dB in
    the octave bands), hold no run of exact zeros, and keep their song level above 0 (the probe's constant noise
    left them flat at 0)."""
    raw_s, env, _, _ = cache.raw_group(cache.rec_rows["QA01"][:4])
    spec, p10, noise_env = mixer.noise(1, 4, np.random.default_rng(3))
    grp = nm.Group(raw_s, 4, spec, p10)
    g, status = grp.solve(nm.LEVEL_DB[0])
    nm.apply_gain(raw_s, env, 4, grp, g + 30.0, noise_env, mixer.offsets_of("QA01", grp.P), cache.avail["QA01"])
    for c in range(5):
        x = env[:4, c]
        assert np.std(x, axis=1).mean() > 1.0, c
        assert (x == 0).mean() < 0.01, c
        assert np.median([np.percentile(w, 99) for w in x]) > 3.0, c


def test_mixed_groups_lose_ultrasound_as_the_32_khz_cut_does(cache, donors, mixer):
    """A mixed group's env channels 6 and 7 equal what the trainer's 32 kHz ultrasound cut-off makes of them (the
    noise has no band there, so the loud song would stay in them); an unmixed group keeps them as they were."""
    assert nm.BLANKED == list(fl.ULTRA_EDGES[32])
    raw_s, env, _, _ = cache.raw_group(cache.rec_rows["QA01"][:4])
    env[:4, 6:8] = np.random.default_rng(7).uniform(5.0, 30.0, (4, 2, env.shape[-1])).astype(np.float16)
    live = np.ones(8, bool)                                 # as if the recording had both ultrasound bands
    cut = env.copy()
    cut[:4, list(fl.ULTRA_EDGES[32])] = 0.0                 # flagship.Groups' cut-off line
    seen = set()
    for seed in range(4):
        s, e, info = mixer.apply(raw_s.copy(), env.copy(), 4, "QA01", live, seed)
        seen.add(info["status"])
        assert info["status"] in ("mixed", "floor")
        assert np.array_equal(e[:, 6:8], cut[:, 6:8])
        assert not np.array_equal(e[:4, :6], env[:4, :6])
    assert "mixed" in seen
    never = nm.NoiseMix(donors, TRAIN, set(), seed=0, p=0.0)
    s, e, info = never.apply(raw_s.copy(), env.copy(), 4, "QA01", live, 0)
    assert info["status"] == "skip" and np.array_equal(e, env) and np.array_equal(s, raw_s)
    quiet = raw_s.copy()
    quiet[:, 0] = np.minimum(quiet[:, 0], 10.0)
    _, e, info = mixer.apply(quiet, env.copy(), 4, "QA01", live, 5)
    assert info["status"] == "at or under" and np.array_equal(e, env)


def test_no_noise_window_repeats_within_a_pass(cache, mixer):
    """Fresh signals per draw: the noise of distinct items never coincides (well under D9's 14 repeats of one item
    a pass), and the same item always gets the same noise."""
    seen = set()
    for seed in range(60):
        _, donor, _, rng = mixer.draws(seed)
        spec, _, _ = mixer.noise(donor, 4, rng)
        for w in spec:
            h = hash(np.ascontiguousarray(w[:, :8]).tobytes())
            assert h not in seen
            seen.add(h)
    _, donor, _, rng = mixer.draws(7)
    a = mixer.noise(donor, 2, rng)
    _, donor, _, rng = mixer.draws(7)
    b = mixer.noise(donor, 2, rng)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))


# ---------- recordist weighting ----------

def test_recordists_drawn_by_square_root_of_their_recordings():
    recordists = np.array([7] * 1 + [3] * 4 + [5] * 9)       # 1, 4 and 9 recordings
    prob, members = nm.recordist_tables(recordists)
    assert np.allclose(prob, np.array([2.0, 3.0, 1.0]) / 6.0)   # units sorted: 3, 5, 7
    rng = np.random.default_rng(0)
    got = np.bincount([nm.draw_donor(rng, prob, members) for _ in range(60_000)], minlength=14) / 60_000
    by = {u: got[recordists == u] for u in (3, 5, 7)}
    assert np.isclose(by[7].sum(), 1 / 6, atol=0.01) and np.isclose(by[3].sum(), 2 / 6, atol=0.01)
    assert np.allclose(by[3], by[3].mean(), atol=0.01) and np.allclose(by[5], by[5].mean(), atol=0.01)
