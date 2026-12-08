"""Feature probes and calibration: the guards (unseen recordings, disjoint recordists, no ECOSoundSet run, no
hidden temperature), recordist folds, ridge and logistic probes on synthetic data, the reading rules, the
feature hooks, the calibration helpers, and one end-to-end read on tiny caches on CPU."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import diag_probes as dp  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import score_flagship as sf  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import BASE, FAM, PRIOR, make_cache  # noqa: E402


# ---------- guards and folds ----------

def test_folds_keep_each_recordist_whole_and_balance_counts():
    persons = ["a"] * 9 + ["b"] * 5 + ["c"] * 4 + ["d"] * 4 + ["e"] * 3 + ["f"] * 2 + ["g"]
    folds = dp.folds_by_person(persons, 5)
    dp.guard_folds(folds, persons)
    assert sorted(set(folds)) == [0, 1, 2, 3, 4]
    for p in set(persons):
        assert len({f for f, q in zip(folds, persons) if q == p}) == 1
    sizes = np.bincount(folds)
    assert sizes.max() == 9 and sizes.min() >= 4                     # the largest recordist sits alone
    assert list(folds) == list(dp.folds_by_person(persons, 5))         # seeded
    with pytest.raises(SystemExit):
        dp.guard_folds(np.array([0, 1]), ["a", "a"])


def test_guards_refuse_seen_recordings_shared_recordists_and_hidden_temperatures():
    with pytest.raises(SystemExit, match="train recordings"):
        dp.guard_unseen(["XC1", "XC2"], ["XC2", "XC9"])
    dp.guard_unseen(["XC1"], ["XC9"])
    with pytest.raises(SystemExit, match="recordists"):
        dp.guard_persons({"Ann", "Bo"}, {"Bo"}, "val")
    with pytest.raises(SystemExit, match="hidden"):
        dp.guard_no_hidden({"XC1": {"y": None}}, ["XC1"])


def test_eco_runs_are_refused(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"model": "flagship_v3", "eco_cache": "x"}))
    with pytest.raises(SystemExit, match="ECOSoundSet"):
        dp.check_run(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"model": "flagship_v3_eco_finetune"}))
    with pytest.raises(SystemExit, match="ECOSoundSet"):
        dp.check_run(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"model": "flagship_v3", "cache": "c"}))
    assert dp.check_run(tmp_path)["cache"] == "c"


# ---------- probes ----------

def test_ridge_dual_equals_primal_and_recovers_a_linear_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 10))
    w = rng.normal(size=10)
    y = x @ w + 3.0 + 0.01 * rng.normal(size=40)
    xe = rng.normal(size=(15, 10))
    pred = dp.ridge_fit_predict(x, y, xe, 1e-3)
    assert np.allclose(pred, xe @ w + 3.0, atol=0.05)
    wide = rng.normal(size=(20, 60))                                   # dual form
    yw = wide @ rng.normal(size=60)
    p_dual = dp.ridge_fit_predict(wide, yw, wide[:5], 2.0)
    yc, xc = yw - yw.mean(), wide - wide.mean(0)
    w_primal = np.linalg.solve(xc.T @ xc + 2.0 * np.eye(60), xc.T @ yc)
    assert np.allclose(p_dual, xc[:5] @ w_primal + yw.mean(), atol=1e-8)


def test_ridge_cv_picks_from_the_grid_inside_the_fit_rows():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 30))
    y = x[:, 0] * 2 + rng.normal(size=60) * 0.1
    persons = [f"p{i % 6}" for i in range(60)]
    pred, alpha = dp.ridge_cv(x, y, persons, x[:5])
    assert alpha in dp.ALPHAS and alpha <= 10.0
    assert np.corrcoef(pred, y[:5])[0, 1] > 0.9
    with pytest.raises(SystemExit):
        dp.ridge_cv(x, y, ["one"] * 60, x[:5])


def test_logistic_probe_separates_blobs():
    rng = np.random.default_rng(2)
    centres = rng.normal(size=(4, 20)) * 3
    y = np.repeat(np.arange(4), 30)
    x = centres[y] + rng.normal(size=(120, 20))
    pred = dp.logistic_fit_predict(x[::2], y[::2], 4, x[1::2], steps=100)
    assert np.mean(pred == y[1::2]) > 0.9


# ---------- reading rules ----------

def test_gap_status():
    assert dp.gap_status([-0.01, 0.015], 0.02) == "no gap"
    assert dp.gap_status([0.005, 0.015], 0.02) == "no gap"            # within the margin wins
    assert dp.gap_status([0.01, 0.08], 0.02) == "gap"
    assert dp.gap_status([-0.05, 0.3], 0.10) == "unresolved"          # includes zero but also the margin
    assert dp.gap_status([-0.4, 0.05], 0.10) == "no gap"              # one-sided: a large v3 advantage is no gap
    assert dp.gap_status(None, 0.1) == "unresolved"


def test_a_reverse_range_reads_no_gap():
    # naming minus v3 wholly below zero: v3 better (species) or naming's features better (temperature)
    assert dp.gap_status([-0.3, -0.12], 0.10) == "no gap (reverse)"
    assert dp.no_gap(dp.gap_status([-0.3, -0.12], 0.10))
    out = dp.read_species_chain(dict(zip(dp.POINTS, ["no gap (reverse)", "no gap", "no gap (reverse)", "gap",
                                                     "gap", "gap", "gap"])))
    assert out["split_range"]["last_clean_point"] == "S3"               # reverse counts as clean


G, NG, UN = "gap", "no gap", "unresolved"


def chain(*s):
    return dict(zip(dp.POINTS, s))


def test_species_chain_rules():
    out = dp.read_species_chain(chain(NG, NG, UN, G, G, G, G))
    assert out["outcome"] == "split range named"
    r = out["split_range"]
    assert r["last_clean_point"] == "S2" and r["first_gap_point"] == "S4"
    assert (r["last_shared_from"], r["last_shared_to"]) == ("layer2", "layer3")
    out = dp.read_species_chain(chain(NG, NG, NG, NG, G, G, G))       # gap at projection: pools may still be shared
    assert out["split_range"]["last_shared_to"] == "sound_pools"
    assert dp.read_species_chain(chain(G, G, G, G, G, G, G))["outcome"].startswith("gap at stage 1")
    assert dp.read_species_chain(chain(NG, NG, NG, NG, NG, NG, NG))["outcome"] == "no split point indicated"
    assert dp.read_species_chain(chain(UN, UN, UN, UN, NG, NG, G))["outcome"] == "probes uninformative"
    r = dp.read_species_chain(chain(UN, G, G, G, G, G, G))["split_range"]
    assert r["lo"] == -1 and r["last_shared_to"] == "layer1"


def test_unresolved_points_without_a_gap_read_no_confirmed_split():
    out = dp.read_species_chain(chain(NG, UN, UN, NG, NG, UN, NG))
    assert out["outcome"].startswith("no confirmed split") and out["split_range"] is None
    assert "S2" in out["outcome"] and "T0" in out["outcome"]


def test_sound_pools_lower_end_reads_at_s4():
    assert dp.read_point(dp.dg.CHAIN.index("sound_pools")) == "S4"


def test_read_point_is_the_first_probe_point_at_or_after_the_lower_end():
    idx = dp.dg.CHAIN.index
    assert dp.read_point(-1) == "S1"
    assert dp.read_point(idx("stem")) == "S1"
    assert dp.read_point(idx("layer2")) == "S2"
    assert dp.read_point(idx("projection")) == "projection"
    assert dp.read_point(idx("transformer1")) == "h"


# ---------- calibration ----------

def test_tau_fit_recovers_overconfidence_and_entropy_matching_hits_its_target():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(3000, 8)) * 1.5
    y = np.array([rng.choice(8, p=p) for p in dp.softmax(z)])
    assert dp.fit_tau(2.0 * z, y) == pytest.approx(2.0, rel=0.1)
    persons = [f"p{i % 7}" for i in range(3000)]
    nll, taus = dp.crossfit_tau(2.0 * z, y, dp.folds_by_person(persons))
    assert len(taus) == 5 and all(t == pytest.approx(2.0, rel=0.15) for t in taus.values())
    assert nll.mean() < dp.calib_rows(2.0 * z, y)[0].mean()
    target = dp.balanced_entropy(z, persons)
    tau = dp.entropy_match_tau(2.0 * z, persons, target)
    assert tau == pytest.approx(2.0, rel=1e-3)
    nll, brier, ent = dp.calib_rows(np.array([[10.0, 0.0]]), np.array([0]))
    assert nll[0] < 1e-3 and brier[0] < 1e-6 and ent[0] < 1e-2


# ---------- feature hooks ----------

def test_capture_gives_every_point_at_the_planned_width_and_h_matches_the_network(tmp_path):
    cache = fl.Cache(make_cache(tmp_path / "v3"))
    torch.manual_seed(0)
    net = fl.Flagship(FAM, BASE, PRIOR, pretrained=None).eval()
    scorer = fl.Scorer(net, ["a", "b", "c"], cache.spec_mean, cache.spec_std, cache.env_mean, cache.env_std).eval()
    index = list(csv.DictReader(open(cache.root / "index.csv")))
    groups = sf.recording_groups(index, "train")                       # XC1 has 6 windows: groups of 4 and 2
    keys, feats, logits = dp.extract(scorer, groups, cache.raw_group, "cpu", batch=3)
    assert keys == sorted(groups)
    want = {"S1": 4224, "S2": 4352, "S3": 4608, "S4": 5120, "rhythm": 16 * 140 + 140 + 16,
            "projection": 512, "T0": 512, "h": 512}
    glog, grec = feats.pop(dp.GROUP_LOGITS), feats.pop(dp.GROUP_REC)
    assert {k: v.shape[1] for k, v in feats.items()} == want
    assert len(glog) == sum(len(g) for g in groups.values()) == len(grec)
    for i in range(len(keys)):                                         # recording logits = mean of its groups'
        assert np.allclose(glog[grec == i].mean(0), logits[i], atol=1e-5)
    i = keys.index("XC1")
    hs, ls, s1 = [], [], []
    with torch.no_grad():
        for g in groups["XC1"]:
            s, e, m, c = (torch.from_numpy(x)[None] for x in cache.raw_group(g))
            cap = {}
            hook = net.register_forward_hook(lambda mod, inp, o: cap.__setitem__("h", o["h"]))
            pre = net.keep[0].register_forward_pre_hook(lambda mod, inp: cap.__setitem__("s1", inp[0]))
            _, lg, _ = scorer(s, e, m, c)
            hook.remove()
            pre.remove()
            hs.append(cap["h"][0])
            ls.append(lg[0])
            s1.append(torch.cat(fl._time_stats(cap["s1"]), dim=1).flatten(1).mean(0))
    assert np.allclose(feats["h"][i], torch.stack(hs).mean(0).numpy(), atol=1e-5)
    assert np.allclose(logits[i], torch.stack(ls).mean(0).numpy(), atol=1e-4)
    assert np.allclose(feats["S1"][i], torch.stack(s1).mean(0).numpy(), atol=1e-4)
    assert not net._forward_hooks and not net.keep[0]._forward_pre_hooks    # hooks removed


# ---------- end to end on tiny caches ----------

V3_RECS = {  # id: part, windows, species, family, y, person
    "XC1": ("train", 2, "a", "F1", 20.0, "t1"), "XC2": ("train", 1, "a", "F1", 22.0, "t2"),
    "XC3": ("train", 1, "b", "F1", 16.0, "t1"), "XC4": ("train", 2, "c", "F2", 28.0, "t3"),
    **{f"XV{i}": ("val", 1, "abc"[i % 3], "F2" if i % 3 == 2 else "F1", 18.0 + i, f"v{i % 6}") for i in range(12)}}
ECO_RECS = {f"ECO{i}": ("train" if i < 15 else "val", 1, "abc"[i % 3], "F2" if i % 3 == 2 else "F1", float("nan"),
                        f"e{i % 5}") for i in range(17)}


def build_cache(root, recs):
    root.mkdir(parents=True, exist_ok=True)
    n = sum(v[1] for v in recs.values())
    rng = np.random.default_rng(0)
    spec = np.lib.format.open_memmap(root / "spec.npy", "w+", np.float16, (n, 2, fl.N_BINS, fl.SPEC_T))
    env = np.lib.format.open_memmap(root / "env.npy", "w+", np.float16, (n, 8, fl.ENV_T))
    rows, i, idx = [], 0, 0
    for k, (part, nw, sp, *_rest) in recs.items():
        shift = {"a": 0.0, "b": 3.0, "c": -3.0}[sp]
        for pos in range(nw):
            spec[i] = rng.normal(5 + shift, 6, (2, fl.N_BINS, fl.SPEC_T)).astype(np.float16)
            env[i] = rng.normal(3, 4, (8, fl.ENV_T)).astype(np.float16)
            rows.append((i, k, part, pos, 0, idx, nw, 44100))
            idx += 1
            i += 1
        idx += 1
    spec.flush()
    env.flush()
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "recording_id", "part", "pos", "shard", "idx", "n_win", "native_sr"])
        w.writerows(rows)
    (root / "meta.json").write_text(json.dumps({"n": n, "norm": {"spec_mean": [5.0, 5.0], "spec_std": [6.0, 6.0],
                                                                 "env_mean": [3.0] * 8, "env_std": [4.0] * 8}}))
    return root


def all_records():
    return {k: {"recording_id": k, "species": v[2], "family": v[3], "genus": "G", "y": v[4], "person": v[5],
                "group": k} for k, v in {**V3_RECS, **ECO_RECS}.items()}


def test_end_to_end_on_tiny_caches(tmp_path, monkeypatch):
    cache = build_cache(tmp_path / "v3", V3_RECS)
    eco = build_cache(tmp_path / "eco", ECO_RECS)
    monkeypatch.setattr(dp, "FEATURES", tmp_path / "diag")
    common = ["--cache", str(cache), "--passes", "1,0,0", "--pass-batches", "1", "--batch-groups", "2",
              "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "4", "--no-val"]
    recs = all_records()
    assert tf.main(common + ["--out", str(tmp_path / "v3run")], records=recs) == "done"
    assert tf.main(common + ["--out", str(tmp_path / "nrun"), "--task", "naming"], records=recs) == "done"
    grad = {"combined": {"split_range": {"lo": 2, "hi": 3, "last_shared_from": "layer2", "last_shared_to": "layer3"}}}
    (tmp_path / "g.json").write_text(json.dumps(grad))
    argv = ["--runs", f"v3={tmp_path / 'v3run'}", f"naming={tmp_path / 'nrun'}", "--cache", str(cache),
            "--eco-cache", str(eco), "--gradients", str(tmp_path / "g.json"), "--boot", "20", "--device", "cpu",
            "--out", str(tmp_path / "p.json")]
    out = dp.main(argv, records=recs)
    saved = json.loads((tmp_path / "p.json").read_text())
    assert saved["n"]["eco_train"] == 15 and saved["n"]["val"] == 12 and saved["n"]["species_recordists"] == 5
    assert set(saved["species"]["read"]["statuses"]) == set(dp.POINTS)
    t = saved["temperature"]["read"]
    assert t["read_points"][-1] == "h" and t["split_source"] in ("species probes", "gradients")
    if t["split_source"] == "gradients":
        assert t["read_points"][0] == "S2"                              # lower end layer2 -> S2
    cal = saved["calibration"]
    assert cal["v3"]["tau_nll_best_by_fold"] and cal["rule_level"] == "group"
    assert set(cal["levels"]) == {"recording", "group"}
    assert "entropy_group_recordist" in cal["table"]["v3"]
    assert (tmp_path / "diag" / "v3_eco.npz").exists()
    again = dp.main(argv + ["--reuse"], records=recs)                    # CPU part from saved features
    assert again["species"]["read"] == out["species"]["read"] and again["calibration"]["rule_level"] == "group"
    for name in ("v3", "naming"):                                        # features saved before group logits were kept
        path = tmp_path / "diag" / f"{name}_eco.npz"
        z = dict(np.load(path))
        np.savez(path, **{k: v for k, v in z.items() if k not in (dp.GROUP_LOGITS, dp.GROUP_REC)})
    old = dp.main(argv + ["--reuse"], records=recs)
    assert old["calibration"]["rule_level"] == "recording" and "group" not in old["calibration"]["levels"]
    with pytest.raises(SystemExit, match="joint run first"):
        dp.main(["--runs", f"naming={tmp_path / 'nrun'}", f"v3={tmp_path / 'v3run'}"] + argv[3:], records=recs)
    leaky = dict(recs)
    leaky["XV0"] = dict(leaky["XV0"], person="t1")                       # a val recordist who also recorded train
    with pytest.raises(SystemExit, match="recordists"):
        dp.main(argv, records=leaky)
    (tmp_path / "erun").mkdir()
    (tmp_path / "erun" / "run.json").write_text(json.dumps({"model": "flagship_v3_eco_finetune", "eco_cache": "x"}))
    with pytest.raises(SystemExit, match="ECOSoundSet"):
        dp.main(["--runs", f"v3={tmp_path / 'v3run'}", f"eco={tmp_path / 'erun'}"] + argv[3:], records=recs)
