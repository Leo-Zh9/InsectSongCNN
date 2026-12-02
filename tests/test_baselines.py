"""Step 8: baselines, metrics and the test lock, on synthetic records."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import baselines as bl  # noqa: E402
from model import metrics  # noqa: E402

SR = bl.ENV_SR


def rec(i, y, species="Sp a", genus="Sp", family="F1", person="p1", group=None, month="7",
        country="IT", time="22:00", native_sr="44100"):
    return {"recording_id": f"XC{i}", "y": float(y), "species": species, "genus": genus,
            "family": family, "person": person, "group": group or f"g{i}", "month": month,
            "country": country, "time": time, "native_sr": native_sr}


def pulses(rate_hz, n=10_000, seed=0, noise=0.05, jitter=0.05):
    """A 5 s envelope at 2 kHz: pulses at rate_hz, 30% duty, each period jittered by
    `jitter` (real songs are never exactly periodic), plus a little noise."""
    rng = np.random.default_rng(seed)
    env = np.zeros(n)
    t = 0.0
    while t < n:
        period = SR / rate_hz * (1 + jitter * rng.standard_normal())
        a = int(round(t))
        env[a:a + max(1, int(round(0.3 * period)))] = 1.0
        t += period
    return env + noise * rng.standard_normal(n)


# ---------- rates ----------

def test_peak_rate_finds_the_pulse_rate():
    for rate in (20.0, 24.0, 50.0, 125.0):
        for seed in range(3):
            got = bl.peak_rate(bl.autocorr(pulses(rate, seed=seed)), *bl.FIRST_PASS_HZ)
            assert got == pytest.approx(rate, rel=0.05)


def test_known_limit_on_perfectly_periodic_pulses():
    # With no jitter every multiple of the period peaks almost as high, and noise decides:
    # the rule can return the rate divided by a whole number. Documented in peak_rate; the
    # pilot hand check on real songs (17/20) decides the rule, not this signal.
    for rate in (24.0, 50.0):
        got = bl.peak_rate(bl.autocorr(pulses(rate, jitter=0.0)), *bl.FIRST_PASS_HZ)
        assert any(got == pytest.approx(rate / k, rel=0.05) for k in range(1, 7))


def test_no_rhythm_gives_no_rate():
    noise = np.random.default_rng(1).standard_normal(10_000)
    assert bl.peak_rate(bl.autocorr(noise), *bl.FIRST_PASS_HZ) is None
    single = np.zeros(10_000)
    single[4000:4600] = 1.0                       # one syllable, nothing repeats
    assert bl.peak_rate(bl.autocorr(single), *bl.FIRST_PASS_HZ) is None
    assert bl.peak_rate(bl.autocorr(np.zeros(10_000)), *bl.FIRST_PASS_HZ) is None


def test_band_keeps_the_rate_inside_it():
    ac = bl.autocorr(pulses(40.0))
    assert bl.peak_rate(ac, 40 / 1.5, 40 * 1.5) == pytest.approx(40, rel=0.05)
    assert bl.peak_rate(ac, 200, 300) is None or bl.peak_rate(ac, 200, 300) >= 200


# ---------- B0, B1 ----------

def test_b1_falls_back_species_genus_family_b0():
    train = [rec(1, 10, "A a", "A", "F1"), rec(2, 20, "A a", "A", "F1"),
             rec(3, 30, "A b", "A", "F1"), rec(4, 40, "B c", "B", "F2")]
    b1 = bl.fit_b1(train)
    assert bl.fit_b0(train) == 25
    assert b1(rec(9, 0, "A a", "A", "F1")) == 15
    assert b1(rec(9, 0, "A z", "A", "F1")) == 20          # unseen species, genus A
    assert b1(rec(9, 0, "C z", "C", "F1")) == 20          # unseen genus, family F1
    assert b1(rec(9, 0, "D z", "D", "F9")) == 25          # unseen family


# ---------- B2 ----------

def b2_world(slope=12.0, sp_offsets=(10.0, 14.0)):
    """Two species in one family; temperature = offset + slope * log(rate)."""
    train, acs = [], {}
    i = 0
    for s, off in zip(("A a", "A b"), sp_offsets):
        for rate in (20, 24, 28, 32, 36):
            i += 1
            r = rec(i, off + slope * math.log(rate), species=s)
            train.append(r)
            acs[r["recording_id"]] = [bl.autocorr(pulses(rate, seed=i))]
    return train, acs


def test_b2_recovers_slope_and_predicts():
    train, acs = b2_world()
    b2 = bl.fit_b2(train, acs, "species", bl.fit_b1(train))
    assert b2.slopes["F1"] == pytest.approx(12.0, rel=0.05)
    new = rec(99, 0, species="A b")
    acs["XC99"] = [bl.autocorr(pulses(30, seed=99))]
    pred, fb = b2(new)
    assert not fb and pred == pytest.approx(14 + 12 * math.log(30), abs=0.5)


def test_b2_fallbacks():
    train, acs = b2_world()
    b1 = bl.fit_b1(train)
    b2 = bl.fit_b2(train, acs, "species", b1)
    flat = rec(98, 0, species="A a")
    acs["XC98"] = [bl.autocorr(np.random.default_rng(3).standard_normal(10_000))]
    assert b2(flat) == (b1(flat), True)                    # no usable rate
    unseen = rec(97, 0, species="Z z", genus="Z")
    acs["XC97"] = [bl.autocorr(pulses(30))]
    assert b2(unseen) == (b1(unseen), True)                # group never seen in train
    assert b2(rec(96, 0, species="A a")) == (b1(rec(96, 0, species="A a")), True)  # no windows


def test_b2_zero_rate_variance_falls_back():
    train, acs = [], {}
    for i, y in enumerate((20, 22, 24)):
        r = rec(i, y)
        train.append(r)
        acs[r["recording_id"]] = [bl.autocorr(pulses(40, jitter=0.0, noise=0.0))]   # one rate for all
    b1 = bl.fit_b1(train)
    b2 = bl.fit_b2(train, acs, "species", b1)
    assert "F1" not in b2.slopes
    acs["XC50"] = [bl.autocorr(pulses(30, seed=50))]
    assert b2(rec(50, 0)) == (b1(rec(50, 0)), True)


# ---------- B3 ----------

def test_b3_uses_most_specific_cell_with_three_rows():
    train = [rec(i, 30, person="p1", month="7", group=f"a{i}") for i in range(3)] + \
            [rec(10 + i, 10, person=f"q{i}", month="7", country="FR", group=f"b{i}") for i in range(3)]
    b3 = bl.fit_b3(train)
    assert b3(rec(90, 0, person="p1", month="7")) == pytest.approx(30, abs=1e-6)
    assert b3(rec(91, 0, person="new", month="7", country="FR")) == pytest.approx(10, abs=1e-6)
    assert b3(rec(92, 0, person="new", month="7", country="ES")) == pytest.approx(20, abs=1e-6)
    assert b3(rec(93, 0, person="new", month="", country="ES")) == pytest.approx(20, abs=1e-6)


def test_b3_residuals_leave_the_whole_group_out():
    # one group of three in cell p1x7 shares a temperature: with leave-one-recording-out the
    # cell mean would still see its own group; leaving the group out drops to the month level
    train = [rec(i, 30, person="p1", group="same") for i in range(3)] + \
            [rec(10 + i, 10, person=f"q{i}", group=f"b{i}") for i in range(3)]
    b3 = bl.fit_b3(train)
    r = train[0]
    assert b3.cell_mean(r) == pytest.approx(30)            # person x month cell, own group in it
    assert b3.cell_mean(r, "same") == pytest.approx(10)    # own group left out: country x month
    assert np.all(np.isfinite(b3.beta))


def test_b3_hour_and_rare_rates():
    assert bl.hour_features(rec(1, 0, time="")) == [0.0, 0.0, 1.0]
    s, c, miss = bl.hour_features(rec(1, 0, time="06:00"))
    assert s == pytest.approx(1) and c == pytest.approx(0, abs=1e-9) and miss == 0
    train = [rec(i, 20, native_sr="44100") for i in range(25)] + [rec(100 + i, 20, native_sr="96000") for i in range(5)]
    b3 = bl.fit_b3(train)
    assert b3.categories == ["44100"]
    assert math.isfinite(b3(rec(200, 0, native_sr="384000")))


def test_constant_temperatures_are_finite():
    train = [rec(i, 21, person=f"p{i % 3}", group=f"g{i}") for i in range(30)]
    for f in (bl.fit_b1(train), bl.fit_b3(train)):
        assert f(rec(99, 0)) == pytest.approx(21)


# ---------- metrics ----------

def scored_rows():
    rows = []
    # cell (A, p1): two groups, truth 10 and 20, prediction 12 and 16
    rows.append(dict(rec(1, 10, "A", person="p1", group="g1"), M=12.0))
    rows.append(dict(rec(2, 20, "A", person="p1", group="g2"), M=16.0))
    # singleton cell (B, p2): one group only, so not a cell for within-cell skill
    rows.append(dict(rec(3, 30, "B", person="p2", group="g3"), M=27.0))
    rows.append(dict(rec(4, 31, "B", person="p2", group="g3"), M=27.0))
    return rows


def test_metrics_by_hand():
    rows = scored_rows()
    assert metrics.mae(rows, "M") == pytest.approx((2 + 4 + 3 + 4) / 4)
    assert metrics.balanced_mae(rows, "M", "species") == pytest.approx((3 + 3.5) / 2)
    assert list(metrics.cells(rows)) == [("A", "p1")]
    # centred truth -5, +5; centred prediction -2, +2
    assert metrics.within_cell_mae(rows, "M") == pytest.approx(3)
    assert metrics.within_cell_slope(rows, "M") == pytest.approx(0.4)


def test_within_cell_ignores_absolute_offset():
    rows = scored_rows()
    for r in rows:
        r["N"] = r["M"] + 100                             # far off in absolute terms
    assert metrics.within_cell_mae(rows, "N") == metrics.within_cell_mae(rows, "M")
    assert metrics.mae(rows, "N") > 90


def test_bootstrap_paired_and_deterministic():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        y = rng.normal(20, 4)
        rows.append(dict(rec(i, y, person=f"p{i % 12}", group=f"g{i % 30}"),
                         good=y + rng.normal(0, 1), bad=y + rng.normal(0, 3)))
    a = metrics.bootstrap(rows, "pooled_mae", ["bad", "good"], "person", n=300)
    b = metrics.bootstrap(rows, "pooled_mae", ["bad", "good"], "person", n=300)
    assert a == b
    assert a["delta"]["ci"][1] < 0                         # good beats bad, paired
    for unit in ("group", "cell"):
        r = metrics.bootstrap(rows, "within_cell_mae", ["good"], unit, n=100)
        assert all(math.isfinite(x) for x in r["good"]["ci"])


def test_resampled_copies_of_a_recordist_are_separate_cells():
    rows = scored_rows()
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = metrics.resample(rows, "person", rng)
        n_a = sum(r["species"] == "A" for r in s)
        assert len(metrics.cells(s)) == n_a // 2


# ---------- test lock ----------

def test_lock_refuses_test_but_not_val(tmp_path, monkeypatch):
    lock = tmp_path / "TEST_LOCK"
    lock.write_text("locked")
    monkeypatch.setattr(bl, "LOCK", lock)
    monkeypatch.setattr(bl, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="refused"):
        bl.check_lock("test")
    bl.check_lock("val")
    lock.unlink()
    bl.check_lock("test")


def test_repo_lock_is_in_place():
    if not (ROOT / "data" / "TEST_LOCK").exists():
        pytest.skip("lock removed at unlock")
    assert (ROOT / "data" / "TEST_LOCK").read_text().strip()
