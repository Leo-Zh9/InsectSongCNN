"""Synthetic checks for model/per_species_naming.py: the min-count rule, the Poveda merge, bins, the bootstrap, the
train subsample, reliability merging and the finding label."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import metrics  # noqa: E402
from model import per_species_naming as ps  # noqa: E402


def make_pop(species, persons, ok, n_boot=50):
    species = np.asarray(species)
    ok = np.asarray(ok, bool)
    runs = {"r": {"ok": ok, "ok5": ok, "conf": np.full(len(ok), 0.5), "pred": species}}
    return ps.Pop(species, [ps.recordist(p) for p in persons], species, species, runs, n_boot)


def test_poveda_names_merge_to_one_recordist():
    assert ps.recordist("Jose Poveda") == ps.recordist("Poveda J.") == "Poveda"
    assert ps.recordist("Someone Else") == "Someone Else"
    pop = make_pop(["a"] * 4, ["Jose Poveda", "Poveda J.", "X", "Y"], [1, 1, 0, 0])
    assert len(set(pop.units)) == 3
    nop = ps.without_poveda(pop)
    assert list(nop.units) == ["X", "Y"]


def test_min_count_rule():
    species = ["a"] * 5 + ["b"] * 5 + ["c"] * 4
    persons = ["p1", "p2", "p1", "p2", "p1"] + ["q"] * 5 + ["p1", "p2", "p3", "p4"]
    pop = make_pop(species, persons, [1, 0, 1, 1, 0] + [1] * 5 + [0, 1, 0, 1])
    st = ps.species_stats(pop, "r")
    assert st["a"]["top1"] == 0.6 and st["a"]["ci"] is not None and not st["a"]["one_recordist"]
    assert st["b"]["top1"] == 1.0 and st["b"]["ci"] is None and st["b"]["one_recordist"]
    assert "top1" not in st["c"] and st["c"]["n"] == 4


def test_bins_edges():
    assert [ps.bin_of(v, ps.RECORDIST_BINS) for v in (1, 2, 3, 4, 5, 7, 8, 40)] == \
        ["1", "2", "3-4", "3-4", "5-7", "5-7", "8+", "8+"]
    assert [ps.bin_of(v, ps.RECORDING_BINS) for v in (0, 19, 20, 49, 50, 99, 100, 900)] == \
        ["<20", "<20", "20-49", "20-49", "50-99", "50-99", "100+", "100+"]


def test_boot_matches_metrics_resample():
    rows = [{"person": p, "i": i} for i, p in enumerate(["a", "b", "a", "c", "b", "d"])]
    b = ps.Boot([r["person"] for r in rows], n=20, seed=3)
    rng = np.random.default_rng(3)
    for idx, uid in b.draws:
        s = metrics.resample(rows, "person", rng)
        assert [r["i"] for r in s] == list(idx)
        assert len({r["person"] for r in s}) == len(set(uid))


def test_unit_mean_is_recordist_balanced():
    v = np.array([1, 1, 1, 0], float)
    uid = np.array([0, 0, 0, 1])
    assert ps.unit_mean(v, uid) == 0.5
    assert np.isnan(ps.unit_mean(np.array([]), np.array([], int)))


def test_bin_table_contrast_and_counts():
    species = ["a", "a", "b", "b"]
    pop = make_pop(species, ["p", "q", "r", "s"], [1, 1, 0, 1], n_boot=30)
    t = ps.bin_table(pop, "r", ["8+", "8+", "1", "1"], ["1", "8+"], "8+", "1")
    assert t["8+ - 1"]["value"] == 0.5 and t["1"]["n"] == 2 and t["8+"]["recordists"] == 2


def test_train_subsample_round_robin():
    records = {f"k{i}": {"species": "s", "person": p} for i, p in enumerate(["A"] * 12 + ["B"] * 2 + ["Jo Poveda"]
                                                                               + ["Poveda X"])}
    records["z"] = {"species": "t", "person": "A"}
    sub = ps.train_subsample(list(records), records, cap=10)
    persons = [ps.recordist(records[k]["person"]) for k in sub if records[k]["species"] == "s"]
    assert len(persons) == 10 and persons.count("B") == 2 and persons.count("Poveda") == 2
    assert "z" in sub
    assert sub == ps.train_subsample(list(records), records, cap=10)


def test_reliability_merges_small_bins():
    conf = np.array([0.05] * 5 + [0.55] * 30 + [0.95] * 3)
    ok = np.ones(len(conf))
    r = ps.reliability(conf, ok, bins=10, min_n=20)
    assert sum(b["n"] for b in r) == len(conf)
    assert all(b["n"] >= 20 for b in r)


def test_label_needs_all_four():
    assert ps.label(True, 0.2, [0.1, 0.3], 0.1, 0.05, True)["label"] == "finding"
    assert ps.label(True, 0.2, [-0.1, 0.3], 0.1, 0.05, True)["label"] == "description"
    assert ps.label(True, 0.2, [0.1, 0.3], -0.1, 0.05, True)["label"] == "description"
    assert ps.label(True, 0.2, [0.1, 0.3], 0.1, -0.05, True)["label"] == "description"
    assert ps.label(True, 0.2, [0.1, 0.3], 0.1, None, True)["label"] == "description"
    assert ps.label(True, 0.2, [0.1, 0.3], 0.1, None, False)["label"] == "finding"
    assert ps.label(False, 0.2, [0.1, 0.3], 0.1, 0.05, True)["label"] == "description"


def test_gate_refuses_a_miss():
    ps.check_gate({"v3_s0": (0.5471, 0.4439)})
    with pytest.raises(SystemExit):
        ps.check_gate({"v3_s0": (0.545, 0.444)})


def test_single_species_end_bin_is_never_a_finding():
    out = ps.label(True, 0.2, [0.1, 0.3], 0.1, 0.05, True, end_species=1)
    assert out["label"] == "description" and "an end bin holds one species" in out["failed"]
    assert ps.label(True, 0.2, [0.1, 0.3], 0.1, 0.05, True, end_species=2)["label"] == "finding"
