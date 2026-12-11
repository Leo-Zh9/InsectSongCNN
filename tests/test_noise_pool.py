"""Checks data/noise_pool.py (D9's pool of stored windows and the donors' backgrounds) on small synthetic inputs:
the stratum's bounds and the silence rule, which rows may be donors, the prominence measure and its cut, the cap
of 30 a recordist with the least prominent first, recordist linking, the background statistics and determinism.

    uv run --offline --with pytest pytest tests/test_noise_pool.py
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import noise_pool as npool  # noqa: E402
from model import cache_v3  # noqa: E402

RULE = {"rule": "R3", "stat": "excess_p99_db", "theta_db": 13.0, "silence_max": 0.5}
F, T = 129, 344


def test_stratum_bounds_and_silence():
    assert npool.in_stratum(9.5, 0.0, RULE)
    assert npool.in_stratum(11.999, 0.49, RULE)
    assert not npool.in_stratum(9.499, 0.0, RULE)
    assert not npool.in_stratum(12.0, 0.0, RULE)
    assert not npool.in_stratum(13.5, 0.0, RULE)
    assert not npool.in_stratum(10.0, 0.5, RULE)          # mostly digital silence
    assert not npool.in_stratum(10.0, 0.9, RULE)


@pytest.mark.parametrize("source,line,kind", [
    ("fold1", {"part": "train", "reason": "used"}, npool.CACHED),
    ("fold1", {"part": "val", "reason": "used"}, None),
    ("fold1", None, None),                                  # a row the build has no line for (test, no song)
    ("inat", {"part": "train", "reason": "used"}, npool.CACHED),
    ("inat", {"part": "train", "reason": "over the cap"}, npool.UNCACHED),
    ("inat", {"part": "train", "reason": "no song window"}, npool.UNCACHED),
    ("inat", {"part": "train", "reason": "decode failure"}, None),
    ("inat", {"part": "dev", "reason": "used"}, None),
    ("inat", {"part": "dev", "reason": "over the dev limit"}, None),
    ("inat", {"part": "dev", "reason": "no song window"}, None),
    ("inat", None, None),
    ("xc", {"part": "train", "reason": "used"}, npool.CACHED),
    ("xc", {"part": "train", "reason": "no song window"}, None),
    ("bioacoustica", {"part": "train", "reason": "used"}, None),
    ("eco", {"part": "train", "reason": "used"}, None),
])
def test_donor_kind(source, line, kind):
    assert npool.donor_kind(source, line) == kind


def _window(rng, tone_db=None, tone_bin=40):
    x = rng.normal(-70, 4, (F, T))
    if tone_db is not None:
        x[tone_bin] = -70 + tone_db                        # a steady carrier through the window
    return x.astype(np.float16)


def test_prominence_is_diversity_reads_and_sees_a_carrier():
    from experiments.diversity import diversity_read as dr
    rng = np.random.default_rng(1)
    for x in (_window(rng), _window(rng, 15.0), _window(rng, 5.0, 90)):
        assert npool.prominence(x) == pytest.approx(dr.prominence(np.asarray(x, np.float64), dr.band_mask()),
                                                    abs=1e-9)
    assert npool.prominence(_window(rng)) < npool.PROM_MAX
    assert npool.prominence(_window(rng, 15.0)) >= npool.PROM_MAX
    assert npool.prominence(_window(rng, 15.0, 5)) < npool.PROM_MAX      # under 2 kHz is not read
    assert npool.PROM_HALF == dr.PROM_HALF


def _cands(spec):
    """spec: (recordist, recording, start, prominence, source) tuples -> candidate dicts."""
    return [{"recordist": r, "recording_id": k, "start_s": s, "prominence": p, "source": src}
            for r, k, s, p, src in spec]


def test_select_cut_cap_and_order():
    spec = [(0, f"A{i:02d}", "0.0", 0.1 * ((i * 7) % 35), "fold1") for i in range(35)]   # 35 under the cut
    spec += [(0, "A90", "0.0", 6.0, "fold1"), (0, "A91", "5.0", 9.0, "fold1")]           # at and over 6 dB
    spec += [(1, "B1", "0.0", 5.99, "xc"), (1, "B2", "0.0", 0.5, "xc")]
    c = _cands(spec)
    fate = dict(zip([(x["recording_id"], x["start_s"]) for x in c], npool.select(c)))
    a = sorted((x for x in c if x["recordist"] == 0 and x["prominence"] < 6), key=lambda x: x["prominence"])
    assert all(fate[(x["recording_id"], x["start_s"])] == "kept" for x in a[:30])
    assert all(fate[(x["recording_id"], x["start_s"])] == "cap" for x in a[30:])
    assert fate[("A90", "0.0")] == fate[("A91", "5.0")] == "prominence"
    assert fate[("B1", "0.0")] == fate[("B2", "0.0")] == "kept"
    assert sum(f == "kept" for f in fate.values()) == 32


def test_select_is_deterministic_and_breaks_ties_by_source_recording_start():
    spec = [(0, f"R{i:02d}", f"{5 * (i % 3)}.0", 1.0, "inat" if i % 2 else "fold1") for i in range(40)]
    c = _cands(spec)
    base = dict(zip([(x["recording_id"], x["start_s"]) for x in c], npool.select(c)))
    order = sorted(c, key=lambda x: (x["source"], x["recording_id"], float(x["start_s"])))
    assert [base[(x["recording_id"], x["start_s"])] for x in order] == ["kept"] * 30 + ["cap"] * 10
    for seed in range(3):
        d = list(c)
        random.Random(seed).shuffle(d)
        assert dict(zip([(x["recording_id"], x["start_s"]) for x in d], npool.select(d))) == base


def test_recordists_follow_the_trainer():
    from model import train_flagship as tf
    fold1 = {"XC10": "Ana Quill", "XC11": "Teo Varga", "XC12": "Lina Poveda & Ola Brisk"}
    extra = {"IN1": "ana_quill", "IN2": "mirto77", "IN3": "mirto78", "XA1": "Teo  Varga", "XA2": "Poveda L."}
    who = npool.recordists(fold1, extra)
    assert who["IN1"] == "Ana Quill"                        # linked to the fold-1 person by name_key
    assert who["XA1"] == "Teo Varga"
    assert who["IN2"] == "mirto77" and who["IN3"] == "mirto78"      # logins as written: two people
    assert who["XC12"] == who["XA2"] == "Poveda"
    for name in fold1.values():
        assert npool.recordist(name) == tf.recordist(name)


def _clips(rid, shard, starts, scores, silence=None, bg_index=0, sr=48000, index0=0):
    silence = silence or [0.0] * len(starts)
    return [{"recording_id": rid, "shard": str(shard), "index": str(index0 + j), "start_s": f"{s:.1f}",
             "bg_index": str(bg_index), "native_sr": str(sr), "excess_p99_db": f"{sc:.4f}",
             "digital_silence_frac": f"{si:.4f}"} for j, (s, sc, si) in enumerate(zip(starts, scores, silence))]


def test_source_plan_takes_donors_only():
    rows = (_clips("IN1", 0, [0, 5, 10], [10.0, 30.0, 11.9], index0=0)            # cached train
            + _clips("IN2", 0, [0, 5], [9.6, 9.4], bg_index=1, index0=3)          # over the cap
            + _clips("IN3", 0, [0], [10.0], bg_index=2, index0=5)                 # dev
            + _clips("IN4", 0, [0], [10.0], bg_index=3, index0=6)                 # no build line
            + _clips("IN5", 0, [0, 5], [10.0, 10.5], [0.0, 0.7], bg_index=4, index0=7))   # no song window
    lines = {"IN1": {"part": "train", "reason": "used"}, "IN2": {"part": "train", "reason": "over the cap"},
             "IN3": {"part": "dev", "reason": "used"}, "IN5": {"part": "train", "reason": "no song window"}}
    cache = {"IN1": {"row": 0, "song": [(0, 1)]}, "IN3": {"row": 1, "song": [(0, 5)]}}
    tasks, outside = npool.source_plan("inat", rows, lines, RULE, cache)
    assert [t["id"] for t in tasks] == ["IN1", "IN2", "IN5"]
    assert [t["cand"] for t in tasks] == [[0, 2], [0], [0]]
    assert [t["kind"] for t in tasks] == [npool.CACHED, npool.UNCACHED, npool.UNCACHED]
    assert tasks[0]["song"] == [1] and tasks[0]["cache_row"] == 0
    assert outside == {}
    xc_tasks, xc_outside = npool.source_plan("xc", rows, lines | {"IN5": {"part": "train", "reason": "no song window"}},
                                             RULE, cache)
    assert [t["id"] for t in xc_tasks] == ["IN1"]
    assert xc_outside == {"over the cap": 1, "no song window": 1}


def test_background_stats_and_song_level():
    rng = np.random.default_rng(2)
    m = 3
    specs = rng.normal(-60, 6, (m, F, T)).astype(np.float16)
    specs[1, :, :50] = cache_v3.FLOOR_DB                     # silent frames are not live
    env = rng.uniform(0, 0.01, (m, 1000)).astype(np.float16)
    oenv = rng.normal(-50, 5, (m, 8, 1000)).astype(np.float16)
    oenv[:, 6:] = np.nan                                     # bands the rate cannot hold
    st = npool.background_stats(specs, env, oenv, [2, 0])
    p10, level = cache_v3.spec_background(specs)
    assert np.allclose(st["p10"], p10) and st["level"] == pytest.approx(level)
    want = [np.percentile(cache_v3.spec_window(specs[j], p10, level)[0].astype(np.float16).astype(np.float32), 99)
            for j in (2, 0)]
    assert st["song_level"] == pytest.approx(np.median(want), abs=1e-6)
    raw = cache_v3.env_raw(env, oenv)
    live = raw[:, 0][raw[:, 0] > cache_v3.FLOOR_DB]            # samples at the floor are not live
    assert live.size < raw[:, 0].size
    assert st["env_median"][0] == pytest.approx(np.median(live), abs=1e-4)
    assert np.isnan(st["env_median"][7]) and np.isnan(st["env_p10"][7])
    assert np.isfinite(st["env_median"][:7]).all()


def test_measure_reads_the_shards_and_is_deterministic(tmp_path):
    rng = np.random.default_rng(3)
    specs = np.stack([_window(rng), _window(rng, 15.0), _window(rng)])
    np.save(tmp_path / "spec_00000.npy", specs)
    np.save(tmp_path / "env_00000.npy", rng.uniform(0, 0.01, (3, 1000)).astype(np.float16))
    np.save(tmp_path / "oenv_00000.npy", rng.normal(-50, 5, (3, 8, 1000)).astype(np.float16))
    bg = np.median(specs.astype(np.float32).transpose(1, 0, 2).reshape(F, -1), axis=1).astype(np.float16)
    np.save(tmp_path / "bg_00000.npy", bg[None])
    score = [__import__("prepare_data").excess_p99(specs[j], bg, npool.BAND) for j in range(3)]
    rows = _clips("IN1", 0, [0, 5, 10], score)
    task = {"source": "inat", "id": "IN1", "kind": npool.CACHED, "line": "used",
            "windows": npool.stored_windows(rows)["IN1"], "cand": [0, 1], "cache_row": None, "song": [2]}
    a, b = npool.measure(task, tmp_path), npool.measure(task, tmp_path)
    assert a["score_gap"] < 1e-4                          # clips.csv keeps four decimals
    assert a["prominence"] == [npool.prominence(specs[0]), npool.prominence(specs[1])]
    assert a["prominence"][1] >= npool.PROM_MAX > a["prominence"][0]
    assert a["bg_prominence"] == npool.prominence_of(bg)
    for k in ("p10", "env_p10", "env_median", "bg"):
        assert np.array_equal(a[k], b[k], equal_nan=True)
    assert a["song_level"] == b["song_level"]


def test_output_folder_guard(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    (root / "v3").mkdir()
    with pytest.raises(SystemExit):
        npool.check_out(root / "v3", root)                  # an existing folder this pass did not make
    with pytest.raises(SystemExit):
        npool.check_out(root / "expand" / "noise", root)    # not directly under the cache folder
    with pytest.raises(SystemExit):
        npool.check_out(tmp_path / "elsewhere", root)
    out = npool.check_out(root / "noise_new", root)
    assert (out / npool.MARK).exists()
    assert npool.check_out(root / "noise_new", root) == out  # its own folder again
