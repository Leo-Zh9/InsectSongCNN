"""Gradient-conflict diagnostic: the component split, the loss terms, the Gram-matrix statistics and their
jackknife ranges, the reading rules, and one end-to-end read of a tiny run on CPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import diag_gradients as dg  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import BASE, FAM, PRIOR, make_cache, records  # noqa: E402


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return fl.Flagship(FAM, BASE, PRIOR, pretrained=None)


# ---------- components ----------

def test_every_shared_parameter_in_exactly_one_component(net):
    seen = {c: 0 for c in dg.COMPONENTS}
    left_out = set()
    for name, p in net.named_parameters():
        c = dg.component_of(name)
        if c is None:
            left_out.add(name.split(".")[0])
        else:
            seen[c] += p.numel()
    assert left_out == {"ultra", "clf", "r", "A", "Bfam", "Boff"}          # ultrasound and heads only
    assert all(v > 0 for v in seen.values()), seen
    assert "rhythm" in dg.COMPONENTS and "rhythm" not in dg.CHAIN          # read on its own
    assert set(dg.CHAIN) == set(dg.COMPONENTS) - {"rhythm"}
    assert dg.CHAIN[0] == "stem" and dg.CHAIN[-1] == "transformer1"
    names, params, comp = dg.shared_params(net)
    assert not any(n.startswith("ultra.") for n in names)
    assert sum(p.numel() for p in params) == sum(seen.values())


def test_an_unknown_parameter_is_refused():
    with pytest.raises(ValueError):
        dg.component_of("new_branch.weight")


def test_loss_terms_add_up_to_the_stage3_loss(net, tmp_path):
    cache = fl.Cache(make_cache(tmp_path / "v3"))
    rows = cache.rec_rows
    ds = fl.Groups(cache)
    spec, env, mask, cont, eo, off = [torch.stack(x) for x in zip(*(ds[(g, j, True)] for j, g in
                                                                     enumerate([rows["XC1"][:4], rows["XC4"][:4]])))]
    net.train()
    out = net(spec, env, mask, cont, eo, rhythm_off=off)
    y, sp = torch.tensor([20.0, 28.0]), torch.tensor([0, 2])
    terms = dg.loss_terms(net, out, y, sp)
    loss, _ = tf.stage_loss(net, out, 3, y, sp)
    want = tf.CE_W[3] * terms["s"] + terms["t"] + terms["p"] + tf.PEN * net.penalty()
    assert torch.allclose(loss, want, atol=1e-5)


# ---------- statistics ----------

def blocks(mean_s, mean_t, mean_p, noise, n=8, seed=0):
    rng = np.random.default_rng(seed)
    v = [m + noise * rng.normal(size=(n, len(m))) for m in (mean_s, mean_t, mean_p)]
    return np.concatenate(v).astype(np.float32)


def test_t_multipliers():
    assert dg.t_mult(8, 0.95) == pytest.approx(2.365, abs=1e-3)
    assert dg.t_mult(8, 0.995) == pytest.approx(4.029, abs=1e-3)


def test_gram_statistics_match_direct_computation():
    rng = np.random.default_rng(1)
    d, n = 3000, 8
    V = blocks(rng.normal(size=d), rng.normal(size=d), rng.normal(size=d), 0.5, n)
    G = dg.gram(torch.from_numpy(V))
    assert np.allclose(G, V.astype(np.float64) @ V.T.astype(np.float64), rtol=1e-6)
    keep = [0, 2, 3, 5, 7]
    S, T = V[[k for k in keep]].mean(0), V[[n + k for k in keep]].mean(0)
    direct = float(S @ T / np.sqrt((S @ S) * (T @ T)))
    assert dg.cosine(G, "s", "t", keep, n) == pytest.approx(direct, rel=1e-5)
    off = [V[i] @ V[j] for i in keep for j in keep if i != j]
    assert dg.unbiased_sq(G, "s", keep, n) == pytest.approx(np.mean(off), rel=1e-5)
    jk = dg.jackknife(lambda k: dg.cosine(G, "s", "t", k, n), n)
    loo = np.array([dg.cosine(G, "s", "t", [j for j in range(n) if j != k], n) for k in range(n)])
    se = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
    assert jk["se"] == pytest.approx(se) and jk["ci95"][1] - jk["value"] == pytest.approx(dg.t_mult(n, 0.95) * se)
    assert jk["ci99.5"][1] - jk["value"] == pytest.approx(dg.t_mult(n, 0.995) * se)


def test_signal_check_separates_noise_from_a_real_mean():
    d, n = 4000, 8
    rng = np.random.default_rng(2)
    zero = np.zeros(d)
    G = dg.gram(torch.from_numpy(blocks(zero, zero, zero, 1.0, n, seed=3)))
    sig = dg.jackknife(lambda k: dg.unbiased_sq(G, "s", k, n), n)
    assert sig["ci95"][0] < 0 < sig["ci95"][1]                         # pure noise: no signal
    m = rng.normal(size=d) * 0.3
    G = dg.gram(torch.from_numpy(blocks(m, m, m, 1.0, n, seed=4)))
    sig = dg.jackknife(lambda k: dg.unbiased_sq(G, "s", k, n), n)
    assert sig["ci95"][0] > 0


def test_conflicting_means_read_as_conflict_and_stationarity():
    d, n = 4000, 8
    rng = np.random.default_rng(5)
    s = rng.normal(size=d)
    t = -0.7 * s + np.sqrt(1 - 0.49) * rng.normal(size=d)
    st = dg.component_stats(dg.gram(torch.from_numpy(blocks(s, t, np.zeros(d), 0.5, n, seed=6))), n)
    assert st["cos_st"]["value"] == pytest.approx(-0.7, abs=0.05)
    r = dg.read_component(st)
    assert r == {"informative": True, "status": "conflicts", "conflict_995": True}
    assert 0 <= st["R"] <= 1
    st = dg.component_stats(dg.gram(torch.from_numpy(blocks(s, -s, np.zeros(d), 0.0, n))), n)
    assert st["R"] == pytest.approx(0.0, abs=1e-6)                       # exact cancellation


# ---------- reading rules ----------

def reads(statuses, strong=()):
    return {c: {"status": s, "informative": s != "uninformative", "conflict_995": c in strong}
            for c, s in zip(dg.CHAIN, statuses)}


C, K, U, N = "cooperates", "conflicts", "unresolved", "uninformative"


def test_two_adjacent_conflicts_name_a_range_from_the_last_cooperating_component():
    out = dg.read_chain(reads([C, C, U, K, K, C, C, C, C]))
    assert out["outcome"] == "split range named"
    assert out["split_range"]["lo"] == 1 and out["split_range"]["hi"] == 2       # after layer1 .. after layer2
    assert out["split_range"]["first_conflict"] == "layer3"


def test_uninformative_counts_as_unresolved_and_widens_the_range():
    out = dg.read_chain(reads([C, N, C, N, C, K, K, C, C]))
    assert out["split_range"]["lo"] == 4 and out["split_range"]["hi"] == 4
    out = dg.read_chain(reads([C, C, N, N, K, K, C, C, C]))
    assert out["split_range"]["lo"] == 1 and out["split_range"]["hi"] == 3


def test_a_lone_95_conflict_is_isolated_and_a_995_one_counts():
    out = dg.read_chain(reads([C, C, C, K, C, C, C, C, C]))
    assert out["outcome"].startswith("no confirmed split") and out["isolated_unconfirmed"] == ["layer3"]
    assert out["split_range"] is None
    out = dg.read_chain(reads([C, C, C, K, C, C, C, C, C], strong=("layer3",)))
    assert out["outcome"] == "split range named" and out["split_range"]["hi"] == 2


def test_mixed_cooperate_and_unresolved_reads_no_confirmed_split():
    out = dg.read_chain(reads([C, U, C, U, C, C, U, C, C]))
    assert out["outcome"] == "no confirmed split (unresolved: layer1, layer3, projection; isolated: none)"
    assert dg.read_chain(reads([C, N, C, N, C, C, N, C, C]))["outcome"] == "no split point indicated"


def test_a_no_confirmed_split_checkpoint_does_not_veto():
    a = dg.read_chain(reads([C, C, U, K, K, C, C, C, C]))                  # names lo 1, hi 2
    mixed = dg.read_chain(reads([C, U, C, U, C, C, U, C, C]))
    out = dg.combine({"v3": a, "frozen": mixed})
    assert out["outcome"] == "split range named" and (out["split_range"]["lo"], out["split_range"]["hi"]) == (1, 2)
    assert dg.combine({"v3": mixed, "frozen": mixed})["outcome"] == "no confirmed split"
    stem = dg.read_chain(reads([K, K, C, C, C, C, C, C, C]))
    assert dg.combine({"v3": stem, "frozen": mixed})["outcome"] == "no shared early part indicated"
    assert dg.combine({"v3": stem, "frozen": a})["split_range"] is None     # -1..-1 vs 1..2: no overlap


def test_stem_conflict_mostly_unresolved_and_all_cooperate():
    assert dg.read_chain(reads([K, K, C, C, C, C, C, C, C]))["outcome"] == "no shared early part indicated"
    assert dg.read_chain(reads([C, N, U, N, U, N, C, C, C]))["outcome"] == "gradients uninformative at this checkpoint"
    assert dg.read_chain(reads([C] * 9))["outcome"] == "no split point indicated"


def test_combine_needs_every_informative_checkpoint_and_an_overlap():
    a = dg.read_chain(reads([C, C, U, K, K, C, C, C, C]))                  # lo 1, hi 2
    b = dg.read_chain(reads([C, C, C, U, K, K, C, C, C]))                  # lo 2, hi 3
    far = dg.read_chain(reads([C, C, C, C, C, C, K, K, C]))                # lo 5, hi 5
    blind = dg.read_chain(reads([N] * 9))
    out = dg.combine({"v3": a, "frozen": b})
    assert out["outcome"] == "split range named" and (out["split_range"]["lo"], out["split_range"]["hi"]) == (2, 2)
    assert dg.combine({"v3": a, "frozen": far})["split_range"] is None
    assert dg.combine({"v3": a, "frozen": blind})["split_range"]["lo"] == 1    # an uninformative checkpoint is ignored
    assert dg.combine({"v3": blind, "frozen": blind})["outcome"] == "gradients uninformative"
    none = dg.read_chain(reads([C] * 9))
    assert dg.combine({"v3": a, "frozen": none})["split_range"] is None


# ---------- end to end on a tiny run ----------

def test_end_to_end_on_a_tiny_run(tmp_path):
    cache = make_cache(tmp_path / "v3")
    common = ["--cache", str(cache), "--passes", "1,0,0", "--pass-batches", "1", "--batch-groups", "2",
              "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--no-val"]
    assert tf.main(common + ["--out", str(tmp_path / "run")], records=records()) == "done"
    out = dg.main(["--runs", f"tiny={tmp_path / 'run'}", "--cache", str(cache), "--batches", "3", "--blocks", "3",
                   "--device", "cpu", "--out", str(tmp_path / "g.json")], records=records())
    saved = json.loads((tmp_path / "g.json").read_text())
    comp = saved["checkpoints"]["tiny"]["components"]
    assert set(comp) == set(dg.COMPONENTS)
    for c in comp.values():
        assert c["read"]["status"] in ("cooperates", "conflicts", "unresolved", "uninformative")
        assert set(c["signal"]) == {"s", "t", "p"} and "ci99.5" in c["cos_st"]
    assert saved["combined"]["outcome"] and out["settings"]["t95"] == pytest.approx(dg.t_mult(3, 0.95))
    re = dg.main(["--rederive", str(tmp_path / "g.json"), "--out", str(tmp_path / "r.json")])
    assert re["combined"] == saved["combined"]
    assert re["checkpoints"]["tiny"]["chain"] == saved["checkpoints"]["tiny"]["chain"]
    with pytest.raises(SystemExit):
        dg.main(["--runs", f"tiny={tmp_path / 'run'}", "--cache", str(cache), "--batches", "4", "--blocks", "3",
                 "--out", str(tmp_path / "x.json")], records=records())
