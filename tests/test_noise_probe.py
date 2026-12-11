"""Checks experiments/naming_checks/noise_probe.py (D9's probe at scoring) on small synthetic inputs: the power
arithmetic of mixing, that a mixed recording's song level lands on the target, the stationary kind's shape, determinism
of the draws, the recordist-weighted draw, and that no val, test, dev, locked or non-iNaturalist row can be a donor.

    uv run --offline --with pytest pytest tests/test_noise_probe.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import prepare_data  # noqa: E402
from model import cache_v3  # noqa: E402
from experiments.naming_checks import noise_probe as nprobe  # noqa: E402

F, T, L = 129, 344, 200


def test_db_mix_is_a_power_sum():
    assert nprobe.db_mix(-20.0, -20.0, 0.0) == pytest.approx(-20 + 10 * np.log10(2))
    assert nprobe.db_mix(-20.0, -30.0, 10.0) == pytest.approx(-20 + 10 * np.log10(2))
    assert nprobe.db_mix(-20.0, -300.0, 0.0) == pytest.approx(-20.0)
    assert np.isnan(nprobe.db_mix(np.nan, -20.0, 0.0))               # a band the recording cannot hold
    assert nprobe.db_mix(-20.0, np.nan, 0.0) == pytest.approx(-20.0)  # a band the donor has not
    assert nprobe.db_mix(-150.0, -150.0, 0.0) == cache_v3.FLOOR_DB
    assert nprobe.amp_mix(3.0, 4.0, 0.0) == pytest.approx(5.0)
    assert nprobe.amp_mix(3.0, 2.0, 10 * np.log10(4)) == pytest.approx(5.0)


def _recording(rng, m=3, song_db=35.0):
    """A synthetic recording: a background around -75 dB with a song (bursts above 2 kHz) in some frames."""
    spec = rng.normal(-75, 3, (m, F, T))
    for j in range(m):
        spec[j, 50:90, 40 * j + 20:40 * j + 140] = -75 + song_db
    env = rng.uniform(1e-4, 2e-3, (m, L))
    oenv = rng.normal(-70, 3, (m, 8, L))
    oenv[:, 6:] = np.nan                                     # 64-128 kHz (env channel 7) and up: missing
    return {"spec": nprobe.to16(spec), "env": nprobe.to16(env), "oenv": nprobe.to16(oenv)}


def _noise(rng, m=3):
    return {"spec": nprobe.to16(rng.normal(-80, 5, (m, F, T)) + np.linspace(0, 10, F)[None, :, None]),
            "env": nprobe.to16(rng.uniform(1e-4, 1e-3, (m, L))),
            "oenv": nprobe.to16(rng.normal(-75, 3, (m, 8, L)))}


def test_mixed_song_level_lands_on_the_target():
    rng = np.random.default_rng(0)
    rec, noise = _recording(rng), _noise(rng)
    song = [0, 2]
    before = nprobe.song_level(rec["spec"], song)
    assert before > 30
    target = before - 12.0
    g, got = nprobe.solve_gain(rec, noise, song, target)
    assert got == pytest.approx(target, abs=nprobe.LEVEL_ATOL)
    mixed = nprobe.mix(rec, noise, g)
    spec, env = nprobe.cache_arrays(mixed, song)
    # the level as the probe's thirds read it from cache rows: channel 0's 99th percentile, median over windows
    assert np.median([np.percentile(w, 99) for w in spec[:, 0]]) == pytest.approx(target, abs=nprobe.LEVEL_ATOL)
    assert spec.shape == (2, 2, F, T // cache_v3.POOL) and env.shape == (2, 8, L)
    assert np.all(env[:, 7] == 0) and np.all(env[:, 6] != 0)   # the missing band stays empty
    assert nprobe.song_level(nprobe.mix(rec, noise, -100.0)["spec"], song) == pytest.approx(before, abs=0.02)


def test_unreachable_target_is_refused():
    rng = np.random.default_rng(1)
    rec, noise = _recording(rng), _noise(rng)
    with pytest.raises(SystemExit):
        nprobe.solve_gain(rec, noise, [0], nprobe.song_level(rec["spec"], [0]) + 5)   # noise cannot raise it


def test_cache_arrays_are_cache_v3s():
    rng = np.random.default_rng(2)
    rec = _recording(rng)
    spec, env = nprobe.cache_arrays(rec, [1, 2])
    p10, level = cache_v3.spec_background(rec["spec"])
    assert np.allclose(spec[0], cache_v3.spec_window(rec["spec"][1], p10, level), atol=0.04)
    raw = cache_v3.env_raw(rec["env"], rec["oenv"])
    assert np.allclose(env[1], cache_v3.env_window(raw[2], cache_v3.env_background(raw)), atol=0.04)


def test_stationary_noise_has_the_donor_background_and_band_levels():
    rng = np.random.default_rng(3)
    spec = prepare_data.Spec(256, 64)
    spec.t = 400                                              # a short window: 400 frames
    n = 256 + 64 * 399
    bg = np.linspace(-90, -60, F)
    em = np.array([-50.0, -60, -61, -62, -63, -64, np.nan, np.nan])
    z = nprobe.stationary_noise(bg, em, 2, rng, spec, n)
    assert z["spec"].shape == (2, F, 400)
    med = np.median(z["spec"].transpose(1, 0, 2).reshape(F, -1), axis=1)
    assert np.abs(med - bg).max() < 0.05
    spread = np.percentile(z["spec"], 90, axis=(0, 2)) - np.percentile(z["spec"], 10, axis=(0, 2))
    assert 8 < np.median(spread) < 14                          # exponential power: about 11 dB from 10th to 90th
    assert np.allclose(z["env"], 10 ** (-50 / 20), rtol=1e-3)
    assert np.allclose(z["oenv"][:, :5], em[1:6, None], atol=0.01)
    assert np.isnan(z["oenv"][:, 5:]).all()
    again = nprobe.stationary_noise(bg, em, 2, np.random.default_rng(3), spec, n)
    assert np.array_equal(z["spec"], again["spec"])


def test_draws_are_fixed_by_kind_draw_and_recording():
    a = nprobe.draw_rng("stored", 0, 5).integers(0, 1 << 30, 4)
    assert np.array_equal(a, nprobe.draw_rng("stored", 0, 5).integers(0, 1 << 30, 4))
    for other in (nprobe.draw_rng("stored", 1, 5), nprobe.draw_rng("stored", 0, 6),
                  nprobe.draw_rng("stationary", 0, 5)):
        assert not np.array_equal(a, other.integers(0, 1 << 30, 4))


def test_recordist_draw_is_square_root_weighted():
    rng = np.random.default_rng(4)
    who = np.array([7] * 16 + [9] * 4 + [11])                  # sqrt weights 4 : 2 : 1
    picks = np.array([who[nprobe.recordist_draw(rng, who)] for _ in range(7000)])
    share = [np.mean(picks == u) for u in (7, 9, 11)]
    assert share == pytest.approx([4 / 7, 2 / 7, 1 / 7], abs=0.02)


LINES = {"inx1": {"part": "train", "reason": "used"}, "inx2": {"part": "train", "reason": "over the cap"},
         "inx3": {"part": "train", "reason": "no song window"}, "inx4": {"part": "dev", "reason": "used"},
         "inx5": {"part": "dev", "reason": "over the dev limit"}, "inx6": {"part": "train", "reason": "used"},
         "inx7": {"part": "train", "reason": "used"}}
RESERVED = {"XC501", "XC502", "inx6"}        # fold-1 split rows (any split) and ECOSoundSet ids
LOCKED = {"XC502", "inx7"}


@pytest.mark.parametrize("ids,cached_only,ok", [
    (["inx1", "inx2", "inx3"], False, True),
    (["inx1"], True, True),
    (["inx2"], True, False),                    # backgrounds come from cached rows only
    (["inx4"], False, False),                   # a dev row
    (["inx5"], False, False),
    (["XC501"], False, False),                  # a fold-1 val or test row: no iNaturalist line
    (["XC502"], False, False),                  # a locked test row
    (["inx6"], False, False),                   # an id the split file or ECOSoundSet holds
    (["inx7"], False, False),                   # locked
    (["inx1", "inx9"], False, False),           # no build line
])
def test_no_val_test_dev_or_locked_donor(ids, cached_only, ok):
    dev = {"inx4", "inx5"}
    if ok:
        assert nprobe.check_donors(ids, LINES, RESERVED, dev, LOCKED, cached_only) == ids
    else:
        with pytest.raises(SystemExit):
            nprobe.check_donors(ids, LINES, RESERVED, dev, LOCKED, cached_only)


def test_probe_donors_take_inaturalist_only():
    pool = [{"recording_id": "inx1", "source": "inat"}, {"recording_id": "XC600", "source": "fold1"},
            {"recording_id": "XC601", "source": "xc"}, {"recording_id": "inx3", "source": "inat"}]
    donors = {"ids": np.array(["inx1", "XC600", "XC601", "inx2"]), "source": np.array(["inat", "fold1", "xc", "inat"]),
              "eligible": np.array([True, True, True, True])}
    with pytest.raises(SystemExit):                             # an uncached row has no background
        nprobe.probe_donors(pool, donors, LINES, RESERVED, set(), LOCKED)
    donors["ids"][3] = "inx1"
    stored, bgs = nprobe.probe_donors(pool, donors, LINES, RESERVED, set(), LOCKED)
    assert stored == [0, 3] and list(bgs) == [0, 3]
    donors["eligible"][0] = False                               # a background at 6 dB or more is out
    assert list(nprobe.probe_donors(pool, donors, LINES, RESERVED, set(), LOCKED)[1]) == [3]
    pool[0]["recording_id"] = "inx4"                            # a dev row in the pool stops the probe
    with pytest.raises(SystemExit):
        nprobe.probe_donors(pool, donors, LINES, RESERVED, {"inx4"}, LOCKED)


def test_thirds_marks_and_verdict():
    cuts, b = nprobe.thirds(np.arange(9.0))
    assert list(b) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert nprobe.passes(83.7, 83.7) and nprobe.passes(83.66, 83.7) and nprobe.passes(70.0, 83.7)
    assert not nprobe.passes(83.76, 83.7)
    assert nprobe.verdict({"stationary": True, "stored": True})[0] == "the stationary kind passes"
    assert nprobe.verdict({"stationary": True, "stored": False})[0] == "the stationary kind passes"
    assert nprobe.verdict({"stationary": False, "stored": True})[0] == "only the stored-window kind passes"
    assert nprobe.verdict({"stationary": False, "stored": False})[0] == "neither passes"
    assert nprobe.MARKS == {"n1": 83.7, "n1b": 81.2} and nprobe.DRAWS == 5
