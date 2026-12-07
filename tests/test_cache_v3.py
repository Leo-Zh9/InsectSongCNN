"""Checks model/cache_v3.py on small synthetic shards: the p10 background over live frames,
time pooling, missing bands, the level scalar, the envelope background, and a small build
with its resume.

    uv run --offline --with pytest pytest tests/test_cache_v3.py
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import cache_v3 as cv  # noqa: E402

FLOOR = cv.FLOOR_DB
rng = np.random.default_rng(0)


def test_p10_uses_live_frames_only():
    m, f, t = 3, 6, 40
    specs = rng.uniform(-80, -20, (m, f, t)).astype(np.float32)
    specs[1, :, :25] = FLOOR                     # silent frames: every bin at the floor
    specs[2, :, 3] = FLOOR
    specs[2, 4, 3] = -50                         # one bin above the floor keeps a frame live
    p10, level = cv.spec_background(specs)
    frames = specs.transpose(1, 0, 2).reshape(f, -1)
    live = np.ones(frames.shape[1], bool)
    live[t:t + 25] = False
    assert np.allclose(p10, np.percentile(frames[:, live], 10, axis=1))
    assert not np.allclose(p10, np.percentile(frames, 10, axis=1))
    assert np.isclose(level, p10.mean())
    p10s, _ = cv.spec_background(np.full((2, f, t), FLOOR))
    assert (p10s == FLOOR).all()                 # no live frame: the background is the floor


def test_time_pooling_shape_and_values():
    x = np.tile(np.arange(3442, dtype=np.float32), (129, 1))
    y = cv.pool_time(x)
    assert y.shape == (129, 430)
    assert np.allclose(y[:, 0], np.arange(8).mean()) and np.allclose(y[:, 429], np.arange(3432, 3440).mean())
    x[:, 3440:] = 1e6                            # the last 2 frames are dropped
    assert np.array_equal(cv.pool_time(x), y)
    w = cv.spec_window(x, np.zeros(129, np.float32), 0.0)
    assert w.shape == (2, 129, 430)


def test_nan_bands_and_dead_channels_are_zero():
    m, length = 2, 50
    env = rng.uniform(0.01, 0.5, (m, length)).astype(np.float16)
    oenv = rng.uniform(-80, -30, (m, 8, length)).astype(np.float16)
    oenv[:, 5:] = np.nan                         # 32-64 and above missing at a low native rate
    oenv[:, 2] = FLOOR                           # a dead band: never above the floor
    raw = cv.env_raw(env, oenv)
    p10 = cv.env_background(raw)
    out = np.stack([cv.env_window(raw[j], p10) for j in range(m)])
    assert np.isfinite(out).all()
    assert (out[:, 6:] == 0).all() and (out[:, 3] == 0).all()
    assert (out[:, [0, 1, 2, 4, 5]] != 0).any(axis=(0, 2)).all()


def test_level_scalar_cancels_whole_recording_gain():
    specs = rng.uniform(-80, -20, (4, 10, 64)).astype(np.float32)
    specs[:, 7] -= 15                            # spectral shape that channel 1 must keep
    a = np.stack([cv.spec_window(s, *cv.spec_background(specs)) for s in specs])
    louder = specs + 9.0
    b = np.stack([cv.spec_window(s, *cv.spec_background(louder)) for s in louder])
    assert np.allclose(a, b, atol=1e-4)          # both channels cancel the gain
    assert not np.allclose(a[:, 0], a[:, 1])
    shape = a[:, 1].mean(axis=(0, 2))
    assert shape[7] < shape[6] - 10              # channel 1 keeps the dip in bin 7


def test_envelope_p10_subtraction_over_all_windows():
    m, length = 3, 200
    env = np.full((m, length), 0.1, np.float32)
    env[2] = 0.001                               # a quiet stored window pulls the p10 down
    env[0, :10] = 0.0                            # floor samples are not live
    oenv = rng.uniform(-70, -40, (m, 8, length)).astype(np.float32)
    raw = cv.env_raw(env, oenv)
    p10 = cv.env_background(raw)
    db = 20 * np.log10(np.maximum(env, 1e-30)).clip(FLOOR)
    assert np.isclose(p10[0], np.percentile(db[db > FLOOR], 10))
    assert np.isclose(p10[0], -60, atol=1e-3)
    out = cv.env_window(raw[1], p10)
    assert np.allclose(out[0], -20 - p10[0])
    assert np.allclose(out[3], raw[1, 3] - np.percentile(raw[:, 3], 10))


def write_shards(folder):
    """Two shards: four recordings with 2-4 stored windows; one has missing bands."""
    f, t, length = 9, 70, 40
    rows = []
    for shard, recs in ((0, [("XA", 3), ("XB", 2)]), (1, [("XC", 4), ("XD", 2)])):
        n = sum(k for _, k in recs)
        spec = rng.uniform(-90, -10, (n, f, t)).astype(np.float16)
        spec[0, :, :5] = FLOOR
        env = rng.uniform(0, 0.3, (n, length)).astype(np.float16)
        oenv = rng.uniform(-90, -20, (n, 8, length)).astype(np.float16)
        i = 0
        for rid, k in recs:
            if rid == "XC":
                oenv[i:i + k, 4:] = np.nan
            for _ in range(k):
                rows.append({"recording_id": rid, "shard": shard, "index": i})
                i += 1
        for kind, a in (("spec", spec), ("env", env), ("oenv", oenv)):
            np.save(folder / f"{kind}_{shard:05d}.npy", a)
    return rows


def make_plan(rows):
    stored = {}
    for r in rows:
        stored.setdefault(r["recording_id"], []).append((r["shard"], r["index"]))
    song = {"XA": [0, 2], "XB": [1], "XC": [0, 1, 3], "XD": [0]}
    parts = {"XA": "train", "XB": "train", "XC": "train", "XD": "val"}
    return [{"recording_id": k, "part": parts[k], "stored": stored[k], "song": [stored[k][j] for j in song[k]],
             "native_sr": 44100 if k == "XC" else 96000}
            for k in ("XA", "XB", "XC", "XD")]


def test_build_and_resume():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        spectro, out = d / "sp", d / "v3"
        spectro.mkdir()
        plan = make_plan(write_shards(spectro))
        kw = dict(workers=2, n_check=7, norm_n=5, quiet=True)
        assert cv.build(out, spectro, plan, {"test": 1}, **kw) == 4
        idx = list(csv.DictReader(open(out / "index.csv")))
        assert [(r["recording_id"], r["pos"], r["n_win"], r["native_sr"]) for r in idx] == [
            ("XA", "0", "2", "96000"), ("XA", "1", "2", "96000"), ("XB", "0", "1", "96000"),
            ("XC", "0", "3", "44100"), ("XC", "1", "3", "44100"), ("XC", "2", "3", "44100"),
            ("XD", "0", "1", "96000")]
        spec, env = np.load(out / "spec.npy"), np.load(out / "env.npy")
        assert spec.shape == (7, 2, 9, 8) and env.shape == (7, 8, 40) and spec.dtype == np.float16
        row = 0
        for p in plan:
            s, e = cv.recording_arrays(spectro, p["stored"], p["song"])
            assert np.array_equal(spec[row:row + len(s)], s) and np.array_equal(env[row:row + len(e)], e)
            row += len(s)
        assert (env[3:6, 5:] == 0).all()                 # XC's missing bands
        meta = json.loads((out / "meta.json").read_text())
        assert meta["train_windows"] == 6 and meta["val_windows"] == 1
        assert meta["sanity"]["max_abs_diff_spec0"] < cv.CHECK_ATOL
        assert len(meta["norm"]["spec_mean"]) == 2 and len(meta["norm"]["env_mean"]) == 8

        # A crash after XA was logged: XC's rows were lost and only it and the rest are redone.
        (out / "meta.json").unlink()
        (out / "done.txt").write_text("XA\nXB\nXD\nX")   # a cut last line counts as not done
        mm = np.load(out / "spec.npy", mmap_mode="r+")
        mm[3:6] = 0
        mm.flush()
        del mm
        assert cv.build(out, spectro, plan, {"test": 1}, **kw) == 1
        assert np.array_equal(np.load(out / "spec.npy"), spec)
        assert cv.build(out, spectro, plan, {"test": 1}, **kw) == 0   # complete: nothing to do
        try:
            cv.build(out, spectro, plan, {"test": 2}, **kw)
            raise AssertionError("a cache from other inputs must be refused")
        except SystemExit:
            pass
