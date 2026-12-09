"""Evaluation: stretches, populations, run resolution, fingerprints and claim logic."""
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


def test_reference_gets_the_same_smoothing_as_every_factor():
    """Regression check: f = 1.0 must not be smoothed less than a one-frame change."""
    x = np.random.default_rng(1).normal(size=(129, 3442)).astype(np.float32)
    rough = lambda y: float(np.abs(np.diff(y, axis=1)).mean())   # noqa: E731
    ref, near = st.time(x, 1.0), st.time(x, 3442 / 3441)
    assert rough(near) == pytest.approx(rough(ref), rel=1e-3)
    assert near.std() == pytest.approx(ref.std(), rel=1e-3)
    for f in st.GATE + st.EXTRA:                                   # nothing aliases or is lost
        assert st.time(x, f).std() == pytest.approx(ref.std(), rel=5e-3)


def test_reference_sits_on_the_curve_of_a_blur_sensitive_stand_in():
    """A rate-blind model that reads peak level (so it feels smoothing) must see f = 1.0 in
    line with 0.95 and 1.05: within 10% of the expected 2b shift (the old resize: 18%)."""
    peak = lambda x: float(x.max(axis=1).mean())                   # noqa: E731
    xs = [pulse_spec(r, seed=i) for i, r in enumerate((40, 60, 90))]
    v = {f: np.mean([peak(st.time(x, f)) for x in xs]) for f in (0.95, 1.0, 1.05)}
    assert abs(v[1.0] - (v[0.95] + v[1.05]) / 2) < 0.1 * 8 * math.log(1.1)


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


# ---------- regression checks from the 2 Dec review ----------

def test_report_refuses_live_data_that_differ_from_the_runs(monkeypatch):
    """A7."""
    monkeypatch.setattr(ev.train, "records_sha", lambda records: "live")
    monkeypatch.setattr(ev.train, "file_sha", lambda path: "clips")
    same = {"records_sha": "live", "clips_sha": "clips"}
    ev.check_live({}, {"x": {"fingerprints": same}}, {"f": same})
    with pytest.raises(SystemExit, match="records_sha"):
        ev.check_live({}, {"x": {"fingerprints": dict(same, records_sha="made")}}, {})
    with pytest.raises(SystemExit, match="clips_sha"):
        ev.check_live({}, {}, {"f": dict(same, clips_sha="made")})


def test_val_row_is_never_read_as_test(tmp_path, monkeypatch):
    """Scored lists hold val and test rows; every reader picks rows by the split column."""
    from model import baselines as bl
    splits = tmp_path / "splits"
    (splits / "scored").mkdir(parents=True)
    (splits / "f.csv").write_text("recording_id,split,drop_reason\nT1,train,\nV1,val,\nV2,val,\nX1,test,\n")
    (splits / "scored" / "f.csv").write_text("recording_id,split\nV1,val\nX1,test\n")   # V2 left out
    monkeypatch.setattr(ev, "SCORED", splits / "scored")
    monkeypatch.setattr(bl, "SCORED", splits / "scored")
    monkeypatch.setattr(bl, "SPLITS", splits)
    records = {k: {"recording_id": k} for k in ("T1", "V1", "V2", "X1")}
    wins = {k: {"song": [(0, 0, 0)], "low_song": []} for k in records}
    assert ev.population("f", "test", records, wins) == ["X1"]
    assert ev.population("f", "val", records, wins) == ["V1"]
    windows = {k: [(0, 0)] for k in records}
    for part, want in (("test", ["X1"]), ("val", ["V1"])):
        train, held = bl.populations("f", records, windows, part)
        assert [r["recording_id"] for r in train] == ["T1"]
        assert [r["recording_id"] for r in held] == want


def test_shuffled_gate_reports_the_median_beside_b0_and_decides_on_b0():
    rng = np.random.default_rng(0)
    rows = [{"recording_id": f"r{i}", "y": float(y), "person": f"p{i % 30}", "species": "s", "group": f"g{i}"}
            for i, y in enumerate(rng.exponential(5.0, 300) + 10)]                # skewed: median < mean
    mean, med = float(np.mean([r["y"] for r in rows])), float(np.median([r["y"] for r in rows]))
    for r in rows:
        r["B0"], r["A_shuffled"] = mean, med
    g = ev.shuffled_gate(rows, "person", n=200)
    assert g["report_only_vs_median"]["median"] == pytest.approx(med)
    assert g["report_only_vs_median"]["delta"]["value"] == pytest.approx(0.0)
    assert g["report_only_vs_median"]["delta"]["ci"] == pytest.approx([0.0, 0.0])
    assert ev.below_zero(g["delta_vs_B0"]["ci"])            # setup: shuffled reliably beats B0 ...
    assert g["pass"] is False                               # ... so the gate fails, although it ties the median


def test_shuffled_gate_decides():
    """A8: a failed gate blocks every claim; a missing gate leaves none passed."""
    out = {"exp1": {"claim1": "pass", "claim2a_pooled": "fail"}, "exp3": {"x": {"claim2": "n/a", "weak_evidence": True}}}
    assert ev.gate_claims(out, {"pass": True})["exp1"] == out["exp1"]
    blocked = ev.gate_claims(out, {"pass": False})
    assert blocked["exp1"] == {"claim1": "blocked: label leak", "claim2a_pooled": "blocked: label leak"}
    assert blocked["exp3"]["x"] == {"claim2": "n/a", "weak_evidence": True} and blocked["shuffled_gate"] == "fail"
    missing = ev.gate_claims(out, None)
    assert missing["exp1"] == {"claim1": "not established", "claim2a_pooled": "fail"}


def test_claim2_follows_plan_step_0():
    """A9: an inconclusive 2c or no judged family is "not established", even when 2a fails."""
    assert ev.claim2("fail", "pass", "inconclusive, control too small", ["Gryllidae"]) == "not established"
    assert ev.claim2("fail", "not established", "pass", []) == "not established"
    assert ev.claim2("fail", "pass", "pass", ["Gryllidae"]) == "fail"
    assert ev.claim2("pass", "pass", "pass", ["Gryllidae"]) == "pass"


def test_exp2_without_draw_0_is_not_established():
    """A10."""
    tables = {"exp2_draw0": {"models": {}}, "exp2_draw1": {"models": {"A_s0": {"pooled_vs_B3": {"value": -1}}}}}
    claims = {"exp2_draw0": {"claim1": {}, "claim2": {}}}
    out = ev.experiment_claims(tables, claims)
    assert out["exp2"]["claim1"] == "not established" and out["exp2"]["claim2"] == "not established"


def test_native_rate_bins_by_value():
    """A11."""
    got = [ev.rate_bin(x) for x in ("15625", "44100", "48000", "64000", "96000", "125000", "192000", "384000", "")]
    assert got == ["under 44.1", "44.1/48", "44.1/48", "above 48, under 96", "96", "above 96, under 192",
                   "192 and up", "192 and up", "unknown"]


def test_main_table_cis_and_practical_size():
    """A12: CIs on species MAE, recordist MAE and slope; Δ as % of the comparator."""
    rng = np.random.default_rng(0)
    rows = []
    for p in range(8):
        for i in range(6):
            y = 15 + 2 * i + rng.normal()
            rows.append({"recording_id": f"r{p}_{i}", "species": f"S{p % 2}", "person": f"p{p}", "group": f"g{p}_{i}",
                         "y": y, "A_s0": y + rng.normal(0, 0.5), "B1": 20.0, "B3": 20.0 + rng.normal()})
    t = ev.main_table(rows, ["B1", "B3", "A_s0"], "exp1_fold1", n=200)
    e = t["models"]["A_s0"]
    for k in ("pooled_mae", "species_mae", "recordist_mae", "within_cell_mae", "within_cell_slope"):
        assert len(e[k]["ci"]) == 2 and e[k]["ci"][0] <= e[k]["value"] <= e[k]["ci"][1]
    d = e["within_vs_B1"]
    assert d["pct_of_comparator"] == pytest.approx(100 * d["value"] / metrics.within_cell_mae(rows, "B1"))
    assert d["size_note"] == "detectable"
    assert ev.size({"value": -0.1, "ci": [-0.2, -0.05]}, 4.0)["size_note"] == "detectable, below label resolution"
    assert ev.size({"value": -0.1, "ci": [-0.2, 0.05]}, 4.0)["size_note"] == "not detectable"


# ---------- few-unit decisions ----------

def cell_rows(n_units, skill, seed):
    """n_units recordists, one 6-session cell each; M tracks truth by `skill`, B1 does not."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        for i in range(6):
            y = 20 + rng.normal(0, 3)
            rows.append({"recording_id": f"u{u}_{i}", "species": "S", "person": f"p{u}", "group": f"g{u}_{i}",
                         "y": y, "M": 20 + skill * (y - 20) + rng.normal(0, 3), "B1": 20.0,
                         "N": 20 + rng.normal(0, 3)})               # no skill, as noisy as M
    return rows


def test_sign_flip_holds_its_level_with_six_units():
    """No-skill model, 6 units: an exact test passes at most 1/64 of the time (all 6 agree)."""
    rng = np.random.default_rng(0)
    passes = [metrics.sign_flip(rng.normal(size=6))["below_zero"] for _ in range(4000)]
    assert np.mean(passes) <= metrics.SIGN_FLIP_ALPHA
    assert metrics.sign_flip([-1.0] * 6)["p"] == pytest.approx(1 / 64)
    assert not metrics.sign_flip([-1.0] * 5)["below_zero"]           # 1/32 > 0.025: cannot decide


def test_decide_uses_the_sign_flip_under_20_units_and_its_statistic_is_the_delta():
    rows = cell_rows(6, skill=1.0, seed=1)
    d = ev.decide(rows, "B1", "M", "person", {"value": -1.0, "ci": [-2.0, 1.0]})
    assert d["decided_by"] == "sign flip" and d["sign_flip"]["units"] == 6
    em, ec = metrics.centred_errors(rows, "M"), metrics.centred_errors(rows, "B1")
    total = sum(em[k] - ec[k] for k in em)
    assert total / len(em) == pytest.approx(metrics.within_cell_mae(rows, "M") - metrics.within_cell_mae(rows, "B1"))
    big = cell_rows(25, skill=1.0, seed=2)
    d = ev.decide(big, "B1", "M", "person", {"value": -1.0, "ci": [-2.0, -0.5]})
    assert d["decided_by"] == "bootstrap CI" and d["below_zero"]
    assert ev.claim2a({"cell_units": 25, "models": {"M": {"within_vs_B1": d, "within_vs_B3": d}}}, "M") == "pass"


def test_no_skill_model_rarely_beats_an_equal_one_on_six_units():
    """The bug: a 6-unit bootstrap CI passed under the null about 7% of the time. Here M and
    N are exchangeable (both no skill, same noise), so "M beats N" should pass at most ~1/64."""
    passes = 0
    for seed in range(400):
        rows = cell_rows(6, skill=0.0, seed=seed)
        passes += ev.decide(rows, "N", "M", "person", {"value": 0.0, "ci": [-1.0, 1.0]})["below_zero"]
    assert passes / 400 <= 0.03


def test_predict_loads_the_last_pass_unless_best_is_asked(tmp_path):
    import torch
    from model import evaluate as ev
    torch.save({"model": {"w": torch.tensor([1.0])}, "opt": {}}, tmp_path / "last.pt")
    torch.save({"model": {"w": torch.tensor([2.0])}, "mean": np.zeros(3), "std": np.ones(3)}, tmp_path / "best.pt")
    np.savez(tmp_path / "norm.npz", mean=np.full(3, 5.0), std=np.full(3, 6.0))
    w, mean, std = ev.load_weights(tmp_path)
    assert float(w["w"]) == 1.0 and mean[0] == 5.0 and std[0] == 6.0
    assert float(ev.load_weights(tmp_path, "best")[0]["w"]) == 2.0
    import inspect
    assert inspect.signature(ev.predict).parameters["checkpoint"].default == "last"
