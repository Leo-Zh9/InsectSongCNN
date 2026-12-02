"""Step 10: stretches, populations, run resolution, fingerprints and claim logic."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT))
import prepare_data as pd  # noqa: E402
from model import stretch as st  # noqa: E402


def pulse_spec(rate, seed=0, duty=0.3):
    """A 5 s pulse train (8 kHz carrier) through the real features() path, background
    subtracted, as the models see it before standardisation."""
    rng = np.random.default_rng(seed)
    n = pd.WINDOW
    t = np.arange(n) / pd.SR
    gate = np.zeros(n)
    pos = 0.0
    while pos < n:
        period = pd.SR / rate
        a = int(pos)
        gate[a:a + max(1, int(duty * period))] = 1.0
        pos += period
    sig = (0.1 * gate * np.sin(2 * np.pi * 8000 * t) + 0.001 * rng.standard_normal(n)).astype(np.float32)
    specs, _, bg, _ = pd.features(sig, pd.Spec(256, 64))
    return (specs[0] - bg[:, None]).astype(np.float32)


@pytest.mark.parametrize("rate", [50, 150])
def test_time_stretch_speeds_pulses_by_f_and_shortens_the_input(rate):
    x = pulse_spec(rate)
    ref = st.time(x, 1.0)
    assert ref.shape == x.shape
    r0 = st.band_rate(ref, 0.5 * rate, 1.6 * rate)
    for f in st.GATE + st.EXTRA:
        y = st.time(x, f)
        assert y.shape == (x.shape[0], round(x.shape[1] / f))   # 1.1 is shorter, 0.9 longer
        r = st.band_rate(y, 0.5 * rate, 1.6 * rate)
        assert r / r0 == pytest.approx(f, rel=0.01)                  # faster pulses for f > 1
        assert np.abs(y.mean(axis=1) - x.mean(axis=1)).max() < 0.5   # per-bin level kept
    assert np.abs(ref - x).mean() > 0                                 # the processing is real


def test_band_rate_reads_the_pulse_rate():
    assert st.band_rate(pulse_spec(80), 40, 130) == pytest.approx(80, rel=0.01)


def test_frequency_stretch_moves_a_tone_and_fills_with_zero():
    x = np.full((129, 50), -30.0, np.float32)
    x[40] = 20.0
    y = st.freq(x, 1.1)
    assert y.shape == x.shape
    assert abs(int(np.argmax(y[:, 25])) - 44) <= 1
    z = st.freq(x, 0.9)
    assert np.all(z[-10:] == 0) and abs(int(np.argmax(z[:100, 25])) - 36) <= 1


def test_envelope_stretch_and_crop():
    x = np.random.default_rng(0).normal(size=(4, 10_000)).astype(np.float32)
    assert st.time(x, 1.1).shape == (4, round(10_000 / 1.1))
    c = st.crop(st.time(x, 0.8), round(10_000 / st.CROP_TO))
    assert c.shape == (4, round(10_000 / 1.2))


# ---------- evaluate.py ----------

from model import evaluate as ev  # noqa: E402
from model import metrics  # noqa: E402


def entry(status, best=3.0):
    return {"status": status, "best": best}


def test_resolve_replaces_by_rule_and_keeps_failures_visible():
    m = {"x": entry("done")}
    assert ev.resolve(m, "x") == {"run": "x", "replaced": False, "unstable": False}
    m = {"x": entry("diverged"), "x_r1": entry("done")}
    assert ev.resolve(m, "x") == {"run": "x_r1", "replaced": True, "unstable": False}
    m = {"x": entry("unstable"), "x_r1": entry("unstable", best=3.1)}
    assert ev.resolve(m, "x")["unstable"]
    m = {"x": entry("diverged"), "x_r1": entry("diverged", best=None)}
    assert ev.resolve(m, "x") is None                       # no usable checkpoint: not established
    assert ev.resolve({"x": entry("smoke")}, "x") is None
    assert ev.resolve({"x": entry("smoke")}, "x", smoke=True)["run"] == "x"
    assert ev.resolve({}, "x") is None


def info(model="A", split="f", lam=None, **fp):
    base = {"records_sha": "r", "clips_sha": "c", "config_sha": "k", "split_sha": split}
    base.update(fp)
    return {"run": model, "model": model, "split": split, "fingerprints": base,
            "settings": {"epochs_cap": 20, "patience": 5, "lr": 1e-3, "batch": 32, "lam": lam}}


def test_fingerprint_checks():
    ok = {("f", "A_s0"): info(), ("f", "B_s0"): info("B", lam=1.0), ("g", "A_s0"): info(split="g")}
    ev.check_fingerprints(ok, {"f": {"records_sha": "r", "clips_sha": "c", "config_sha": "k", "split_sha": "f"}})
    with pytest.raises(SystemExit, match="clips_sha"):
        ev.check_fingerprints({**ok, ("f", "C_s0"): info("C", clips_sha="other")}, {})
    with pytest.raises(SystemExit, match="lam"):
        ev.check_fingerprints({("f", "A_s0"): info(lam=1.0)}, {})
    bad = info()
    bad["settings"]["epochs_cap"] = 30
    with pytest.raises(SystemExit, match="epochs_cap"):
        ev.check_fingerprints({**ok, ("f", "C_s0"): bad}, {})
    with pytest.raises(SystemExit, match="split file f"):
        ev.check_fingerprints(ok, {"f": {"records_sha": "r", "clips_sha": "c", "config_sha": "k", "split_sha": "x"}})


def test_judge_2b():
    shift = {0.9: -0.5, 0.95: -0.25, 1.0: 0.0, 1.05: 0.25, 1.1: 0.5}
    assert ev.judge_2b(shift, 0.5)["pass"]
    assert not ev.judge_2b(shift, 2.0)["pass"]               # ratio 0.25
    assert not ev.judge_2b({**shift, 1.05: 0.6}, 0.5)["pass"]   # not monotone
    neg = {f: -v for f, v in shift.items()}
    assert ev.judge_2b(neg, -0.5)["pass"]                    # oriented by the expected sign
    assert not ev.judge_2b(shift, 0.0)["pass"]
    assert not ev.judge_2b(shift, float("nan"))["pass"]


def test_verdict_2c_and_combine():
    assert ev.verdict_2c([-1, -0.1], [-0.5, -0.1]) == "pass"
    assert ev.verdict_2c([-1, -0.1], [-0.5, 0.2]) == "fail"
    assert ev.verdict_2c([-1, 0.3], [-0.5, -0.1]) == "inconclusive, control too small"
    assert ev.combine(["pass", "pass"]) == "pass"
    assert ev.combine(["pass", "inconclusive, control too small"]) == "not established"
    assert ev.combine(["pass", "fail", "not established"]) == "fail"
    assert ev.combine([]) == "not established"


def test_draws_metric_averages_the_draw_columns():
    rows = []
    for g, (y, p0, p1) in enumerate([(10, 11, 10), (20, 19, 20), (14, 14, 16), (16, 16, 14)]):
        r = {"species": "S" if g < 2 else "T", "person": "p", "group": f"g{g}", "y": y}
        for s in range(ev.N_DRAWS):
            r[f"M{s}"] = p0 if s % 2 == 0 else p1
        rows.append(r)
    a = metrics.within_cell_mae(rows, "M0")
    b = metrics.within_cell_mae(rows, "M1")
    assert ev.draws_metric(rows, "M*") == pytest.approx((a + b) / 2)


def test_2b_end_to_end_with_stand_in_models():
    """A stand-in that reads pulse rate (prediction = 10 + 8 ln rate) passes with a ratio near
    1; one that reads only the carrier frequency shifts by about 0 and fails."""
    rate_model = lambda x: 10 + 8 * math.log(st.band_rate(x, 20, 300))      # noqa: E731
    pitch_model = lambda x: float(np.argmax(x.mean(axis=1)))                # noqa: E731
    xs = [pulse_spec(r, seed=i) for i, r in enumerate((40, 60, 90))]
    for model, should_pass in ((rate_model, True), (pitch_model, False)):
        ref = np.mean([model(st.time(x, 1.0)) for x in xs])
        shift = {1.0: 0.0}
        for f in st.GATE:
            shift[f] = float(np.mean([model(st.time(x, f)) for x in xs]) - ref)
        expected_11 = 1.0 * 8 * math.log(1.1)              # CNN within-cell slope 1 x B2 slope 8
        v = ev.judge_2b(shift, expected_11)
        assert v["pass"] == should_pass
        if should_pass:
            assert v["ratio"] == pytest.approx(1, abs=0.05)


def test_conditions():
    names = [c for c, _ in ev.conditions("A", "full")]
    assert names[0] == "raw" and "time_1.0" in names and "crop_0.8" in names and "freq_1.1" in names
    assert [c for c, _ in ev.conditions("C", "gate")] == ["raw", "time_1.0"] + [f"time_{f}" for f in st.GATE]
    with pytest.raises(SystemExit):
        ev.conditions("C", "full")
    x = np.zeros((129, 3442), np.float32)
    for name, fn in ev.conditions("A", "full"):
        if name.startswith("crop"):
            assert fn(x).shape[1] == round(3442 / 1.2)


def test_test_scoring_is_locked():
    if not (ROOT / "data" / "TEST_LOCK").exists():
        pytest.skip("lock removed")
    with pytest.raises(SystemExit, match="TEST_LOCK"):
        ev.report("test", ROOT / "nowhere")
    with pytest.raises(SystemExit, match="TEST_LOCK"):
        ev.predict(ROOT / "nowhere", "test")


def test_one_unit_of_cells_decides_nothing():
    """All cells from one recordist: a person bootstrap cannot vary, so the CI is a point."""
    rows = [{"species": "S", "person": "p0", "group": f"g{i}", "y": float(i), "M": i + 0.1 * (i % 3),
             "B1": 5.0} for i in range(6)]
    rows += [{"species": f"T{i}", "person": f"p{i + 1}", "group": f"h{i}", "y": 3.0, "M": 3.0, "B1": 3.0}
             for i in range(5)]
    assert metrics.cell_units(rows, "person") == 1
    d = metrics.bootstrap(rows, "within_cell_mae", ["B1", "M"], "person", n=200)["delta"]
    assert d["ci"][0] == d["ci"][1]                           # the collapse the guard exists for
    assert d["nan_draws"] > 0
    assert ev.verdict_2c(d["ci"], [-1, -0.5], cell_units=1) == "inconclusive, control too small"
    t = {"cell_units": 1, "models": {"A": {"within_vs_B1": {"ci": [-1, -0.5]}, "within_vs_B3": {"ci": [-1, -0.5]}}}}
    assert ev.claim2a(t, "A") == "not established"
