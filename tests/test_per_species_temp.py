"""per_species_temp on synthetic data: the slope eligibility rule, the coverage percentile logic, the Poveda merge,
the within-species slope and the paired recordist draws."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import metrics  # noqa: E402
from model import per_species_temp as pst  # noqa: E402
from model.train_flagship import recordist  # noqa: E402


def test_slope_eligibility_needs_all_three():
    y = np.linspace(10, 14, 8)
    units = ["a", "b", "c"] * 2 + ["a", "b"]
    assert pst.slope_eligible(y, units)
    assert not pst.slope_eligible(y[:7], units[:7])                      # 7 recordings
    assert not pst.slope_eligible(y, ["a", "b"] * 4)                     # 2 recordists
    assert not pst.slope_eligible(np.linspace(10, 11.9, 8), units)       # range 1.9 C
    assert pst.slope_eligible(np.r_[10.0, [11.0] * 6, 12.0], units)      # range exactly 2 C counts


def test_range_rule():
    assert pst.range_allowed(5, 2)
    assert not pst.range_allowed(4, 2) and not pst.range_allowed(9, 1)


def test_coverage_percentiles():
    train = np.arange(11, dtype=float)                                   # 10th pct 1.0, 90th pct 9.0
    assert pst.coverage(5.0, train) == (True, 0.0, 1.0, 9.0)
    assert pst.coverage(1.0, train)[:2] == (True, 0.0)                   # the edges are inside
    inside, dist, lo, hi = pst.coverage(12.5, train)
    assert not inside and dist == 3.5
    assert pst.coverage(-1.0, train)[:2] == (False, 2.0)
    inside, dist, lo, hi = pst.coverage(20.0, [20.0])                    # one train recording: a point interval
    assert inside and lo == hi == 20.0
    assert not pst.coverage(20.5, [20.0])[0]


def test_poveda_merged_and_dropped():
    persons = ["Esperanza Poveda", "Poveda, E.", "Ana Ruiz", "J. Poveda Garcia"]
    assert {recordist(p) for p in persons} == {"Poveda", "Ana Ruiz"}
    assert pst.without_poveda(persons).tolist() == [False, False, True, False]
    # merged, the two Poveda names are one bootstrap unit: every draw takes both or neither
    units = np.array([recordist(p) for p in persons])
    for idx, lab in pst.draws(units, n=50, seed=1):
        took = np.bincount(idx, minlength=4)
        assert took[0] == took[1] == took[3]


def test_centred_slope_matches_metrics():
    rng = np.random.default_rng(0)
    sp = np.repeat(["a", "b", "c", "d"], [5, 4, 2, 6])
    y = rng.normal(20, 4, len(sp))
    p = 0.3 * y + rng.normal(0, 1, len(sp))
    rows = [{"species": s, "y": a, "m": b} for s, a, b in zip(sp, y, p)]
    assert abs(pst.centred_slope(y, p, sp) - metrics.within_species_slope(rows, "m")) < 1e-12
    # a species-constant prediction has no within-species slope
    assert pst.centred_slope(y, np.array([{"a": 1, "b": 2, "c": 3, "d": 4}[s] for s in sp], float), sp) == 0


def test_balanced_weights_units_and_mask():
    v = np.array([1.0, 1.0, 1.0, 5.0])
    lab = np.array(["a", "a", "a", "b"])
    assert pst.balanced(v, lab) == 3.0
    assert pst.balanced(v, lab, np.array([True, False, False, False])) == 1.0
    assert np.isnan(pst.balanced(v, lab, np.zeros(4, bool)))


def test_boot_is_paired_and_copies_count_twice():
    units = np.array(["a", "a", "b", "c"])
    x = np.array([1.0, 3.0, 4.0, 10.0])

    def fn(idx, lab):
        return {"m": pst.balanced(x[idx], lab), "m2": pst.balanced(x[idx], lab) * 2}
    res = pst.boot(fn, units, n=200)
    assert res["m"]["value"] == round((2 + 4 + 10) / 3, 3)
    assert res["m2"]["ci"] == [round(2 * c, 3) for c in res["m"]["ci"]] or \
        all(abs(a - 2 * b) < 0.002 for a, b in zip(res["m2"]["ci"], res["m"]["ci"]))
    _, lab = pst.draws(units, n=1, seed=3)[0]
    assert len(set(lab.tolist())) == 3                                   # three draws, each its own label


def test_shuffle_null():
    sp = np.array(["a", "a", "a", "b"])
    y = np.array([10.0, 12.0, 14.0, 20.0])
    # constant prediction inside a species: the shuffle changes nothing
    p = np.array([12.0, 12.0, 12.0, 18.0])
    assert np.allclose(pst.shuffle_null(p, y, sp), np.abs(p - y))
    # a perfect prediction loses its skill when dealt out at random
    null = pst.shuffle_null(y.copy(), y, sp)
    assert np.allclose(null, [2.0, 4 / 3, 2.0, 0.0])
