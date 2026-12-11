"""cheap_reads on synthetic data: the tau decision, the balanced measures, the cross-fit's tie rule and gains, the
rate groups, the within-species contrast and the finding label."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.cheap_reads import cheap_reads as cr  # noqa: E402


def arr(logits, log_prior, species, names=("a", "b")):
    return {"logits": np.asarray(logits, float), "log_prior": np.asarray(log_prior, float),
            "species": np.asarray(species), "species_list": np.asarray(names)}


def test_tau_scales_the_prior():
    a = arr([[1.0, 0.0]], np.log([0.1, 0.9]), ["a"])        # logits favour a by 1, prior favours b by ~2.2
    assert cr.correct_at(a, 0.0)[0]
    assert cr.correct_at(a, 0.25)[0]                        # 1 - 0.25 * 2.197 > 0
    assert not cr.correct_at(a, 0.5)[0]
    assert not cr.correct_at(a, 1.0)[0]


def test_balanced_measures():
    ok = np.array([1, 1, 1, 0], float)
    m = cr.top1_measures(ok, ["s", "s", "s", "t"], ["p", "p", "q", "q"])
    assert m["top1"] == 0.75
    assert m["species_top1"] == 0.5                         # s 1.0, t 0.0
    assert m["recordist_top1"] == 0.75                      # p 1.0, q 0.5


def test_poveda_is_one_recordist():
    u = cr.units_of(["J. Poveda", "Javier Poveda", "X"])
    assert u[0] == u[1] == cr.POVEDA and u[2] == "X"


def test_pick_tau_ties_go_nearest_one():
    assert cr.pick_tau([0.5, 0.6, 0.6, 0.6, 0.6], cr.TAUS) == 1.0
    assert cr.pick_tau([0.5, 0.7, 0.7, 0.6, 0.6], cr.TAUS) == 0.5


def test_cross_fit_no_gain_when_tau_does_not_matter():
    rng = np.random.default_rng(0)
    n = 60
    ok = rng.random(n) < 0.6
    oks = {t: ok for t in cr.TAUS}
    units = np.repeat([f"r{i}" for i in range(12)], 5)
    sp = np.tile(["a", "b", "c"], 20)
    out = cr.cross_fit(oks, sp, units, "species_top1", splits=20)
    assert out["chosen_tau_share"]["1.0"] == 1.0
    for k in cr.MEASURES:
        assert out[k]["mean_gain_vs_tau1"] == 0.0 and out[k]["share_splits_positive"] == 0.0


def test_cross_fit_finds_a_uniformly_better_tau():
    n = 60
    units = np.repeat([f"r{i}" for i in range(12)], 5)
    sp = np.tile(["a", "b", "c"], 20)
    base = np.zeros(n, bool)
    base[::2] = True
    better = np.ones(n, bool)                               # tau 0.5 right everywhere
    oks = {t: (better if t == 0.5 else base) for t in cr.TAUS}
    out = cr.cross_fit(oks, sp, units, "recordist_top1", splits=20)
    assert out["chosen_tau_share"]["0.5"] == 1.0
    assert out["recordist_top1"]["share_splits_positive"] == 1.0
    assert out["recordist_top1"]["mean_gain_vs_tau1"] > 0.4


def test_rate_groups():
    assert cr.rate_group(44100) == "low" and cr.rate_group("48000") == "low"
    assert cr.rate_group(96000) == "high" and cr.rate_group(384000) == "high"


def test_within_species_contrast():
    v = np.array([1.0, 0.0, 1.0, 1.0, 5.0])
    sp = np.array(["s", "s", "t", "t", "u"])
    g = np.array(["high", "low", "high", "low", "high"])     # u only in one group: left out
    assert cr.within_species(v, sp, g) == 0.5                 # s: +1, t: 0
    assert np.isnan(cr.within_species(v[4:], sp[4:], g[4:]))


def test_label_needs_all_three():
    def tab(c, lo, hi, w):
        return {"high_minus_low": {"k": {"value": c, "ci": [lo, hi]}}, "within_species": {"w": {"value": w}}}
    assert cr.label(tab(1, 0.2, 2, 0.5), tab(0.8, -1, 2, 0), "k", "w")["label"] == "finding"
    assert cr.label(tab(1, -0.2, 2, 0.5), tab(0.8, -1, 2, 0), "k", "w")["failed"] == ["range includes zero"]
    assert cr.label(tab(1, 0.2, 2, 0.5), tab(-0.8, -1, 2, 0), "k", "w")["failed"] == ["sign differs without Poveda"]
    assert cr.label(tab(1, 0.2, 2, -0.5), tab(0.8, -1, 2, 0), "k", "w")["failed"] == ["sign differs within species"]


def test_draws_resample_recordists_as_units():
    units = np.array(["a", "a", "b", "c", "c", "c"])
    for idx, lab in cr.draws(units, n=50):
        assert len(set(lab.tolist())) == 3                  # three recordists drawn each time
        for copy in set(lab.tolist()):
            assert len(set(units[idx[lab == copy]])) == 1   # a copy holds one recordist's rows only
