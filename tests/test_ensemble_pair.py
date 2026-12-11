"""Synthetic checks for experiments/ensembles/ensemble_pair.py: alignment by recording id, the plain probability mean,
the checks on members and seeds, the gate, every difference and its range against a plain recomputation, the table
without Poveda, the per-source table and the dev read. No real data is read."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.ensembles import ensemble_pair as ep  # noqa: E402
from experiments.ensembles import ensemble_read as er  # noqa: E402
from model import metrics  # noqa: E402
from model import score_dev as sd  # noqa: E402
from model.train_flagship import correct  # noqa: E402

N, S, BOOT = 60, 6, 40
NAMES = np.array([f"sp{i}" for i in range(S)])
PERSONS = ["Ana Poveda", "Ana Poveda", "Ana Poveda", "p1", "p2", "p3", "p4", "p5"]
PRIOR = {c: np.log(w / w.sum()).astype(np.float32)
         for c, w in (("A", 1 + 0.1 * np.arange(S)), ("B", 1 + 0.3 * np.arange(S)[::-1]))}
DELTAS = {"B - A", "b0 - a0", "b1 - a1", "mean_B - mean_A", "A - a0", "A - a1", "B - b0", "B - b1", "A - mean_A",
          "B - mean_B"}
ZERO = {"value": 0.0, "ci": [0.0, 0.0]}


def truth():
    lab = np.random.default_rng(99)
    return {"ids": np.array([f"XC{i:03d}" for i in range(N)]), "species": NAMES[lab.integers(0, S, N)],
            "person": np.array([PERSONS[i % len(PERSONS)] for i in range(N)]), "y": lab.normal(22, 4, N)}


def member(seed, skill=0.0, cond="A"):
    """Val predictions in the pass-file format; skill is added to the true species' logit."""
    rng = np.random.default_rng(seed)
    t = truth()
    logits = rng.normal(0, 2, (N, S))
    logits[np.arange(N), np.searchsorted(NAMES, t["species"])] += skill
    return {**t, "T": rng.normal(22, 4, N), "logits": logits.astype(np.float32), "log_prior": PRIOR[cond],
            "species_list": NAMES}


def shuffled(arr, seed=7):
    order = np.random.default_rng(seed).permutation(len(arr["ids"]))
    return {k: (v[order] if k not in ("species_list", "log_prior") else v) for k, v in arr.items()}


def loaded(arr, seed=0, **over):
    return {"arr": arr, "input": "synthetic", "seed": seed, "train_recordings": 100,
            "history_top1": ep.raw_top1(arr), "passes": [18, 18], **over}


def records(source=None):
    t = truth()
    out = {k: {"recording_id": k, "y": float(y), "species": s, "genus": s, "family": "f", "person": p, "group": k,
               "date": "", "native_sr": ""} for k, s, p, y in zip(t["ids"], t["species"], t["person"], t["y"])}
    for i, k in enumerate(t["ids"]):
        if source:
            out[k]["source"] = source[i]
    return out


@pytest.fixture
def world(monkeypatch):
    """a0, a1 weak and b0, b1 stronger members behind load_member, with synthetic records behind val_rows."""
    members = {"a0": loaded(member(1, 0.5)), "a1": loaded(shuffled(member(2, 0.5)), 1),
               "b0": loaded(member(3, 3.0, "B")), "b1": loaded(shuffled(member(4, 1.5, "B"), 8), 1)}
    state = {"members": members, "records": records(), "val_reads": 0}

    def val_rows(ids):
        state["val_reads"] += 1
        return state["records"], {k: 0.0 for k in state["records"]}
    monkeypatch.setattr(ep, "load_member", lambda name: state["members"][name])
    monkeypatch.setattr(er, "val_rows", val_rows)
    return state


def run(tmp_path, **kw):
    return ep.read(["a0", "a1"], ["b0", "b1"], BOOT, tmp_path / "pair.json", log=lambda s: None, **kw)


def columns_correct(world):
    """Per column: is each recording named correctly, in a0's recording order (a plain recomputation)."""
    m = {k: v["arr"] for k, v in world["members"].items()}
    ids = m["a0"]["ids"]
    ok = {c: correct(er.align(a, ids)) for c, a in m.items()}
    ok["A"] = correct(er.ensemble([m["a0"], m["a1"]], ids))
    ok["B"] = correct(er.ensemble([m["b0"], m["b1"]], ids))
    return ok


# ---------- the ensemble and its columns ----------

def test_ensemble_is_the_plain_mean_of_probabilities_aligned_by_id():
    a, b = member(1), member(2)
    e = er.ensemble([a, shuffled(b)], a["ids"])
    assert np.allclose(np.exp(e["logits"]), (er.posterior(a) + er.posterior(b)) / 2)
    assert np.array_equal(e["ids"], a["ids"]) and np.array_equal(e["species"], a["species"])


def test_shuffled_members_give_the_same_read(world, tmp_path):
    res = run(tmp_path)["subsets"]
    world["members"]["a1"] = loaded(member(2, 0.5), 1)
    world["members"]["b1"] = loaded(member(4, 1.5, "B"), 1)
    assert run(tmp_path)["subsets"] == res


def test_columns_and_difference_signs(world, tmp_path):
    res = run(tmp_path)
    assert res["gate"]["passed"] and res["primary"] == {"contrast": "B - A", "measure": "species_top1"}
    t = res["subsets"]["all"]["naming"]
    assert set(t) == {"a0", "a1", "b0", "b1", "A", "B", "mean_A", "mean_B", "delta"}
    assert set(t["delta"]) == DELTAS
    for k in ep.MEASURES:
        v = {c: t[c][k]["value"] for c in t if c != "delta"}
        assert v["mean_A"] == pytest.approx((v["a0"] + v["a1"]) / 2, abs=1.1e-3)
        assert v["mean_B"] == pytest.approx((v["b0"] + v["b1"]) / 2, abs=1.1e-3)
        for name in DELTAS:
            y, x = name.split(" - ")
            assert t["delta"][name][k]["value"] == pytest.approx(v[y] - v[x], abs=1.6e-3)
            assert t["delta"][name][k]["ci"][0] <= t["delta"][name][k]["ci"][1]
    assert abs(t["b0"]["top1"]["value"] - t["b1"]["top1"]["value"]) > 0.02      # so mean_B needs both members
    # the strong side wins: B - A and each matched pair are positive, with a range clear of zero for B - A
    for c in ("B - A", "b0 - a0", "b1 - a1", "mean_B - mean_A"):
        assert t["delta"][c]["top1"]["value"] > 0 and t["delta"][c]["species_top1"]["value"] > 0
    assert t["delta"]["B - A"]["species_top1"]["ci"][0] > 0
    assert res["labels"]["B - A"]["species_top1"] == "finding"
    assert json.loads((tmp_path / "pair.json").read_text()) == res
    out = ep.render(res)
    assert all(name in out for name in DELTAS) and "seeds matched" in out


def test_point_values_match_a_plain_recomputation(world, tmp_path):
    t = run(tmp_path)["subsets"]["all"]["naming"]
    ok = columns_correct(world)
    for c, v in ok.items():
        assert t[c]["top1"]["value"] == pytest.approx(v.mean(), abs=5e-4)
    a = world["members"]["a0"]["arr"]
    z = a["logits"].astype(np.float64) + a["log_prior"]
    true = np.searchsorted(NAMES, a["species"])
    top5 = np.mean((z > z[np.arange(N), true][:, None]).sum(1) < 5)
    assert t["a0"]["top5"]["value"] == pytest.approx(top5, abs=5e-4)
    assert t["a0"]["top5"]["value"] > t["a0"]["top1"]["value"] + 0.1


def test_ranges_are_percentiles_of_per_draw_values_on_one_set_of_draws(world, tmp_path):
    t = run(tmp_path)["subsets"]["all"]["naming"]
    ok, tr = columns_correct(world), truth()
    rows = [{"person": p, "group": k, **{c: bool(v[i]) for c, v in ok.items()}}
            for i, (k, p) in enumerate(zip(tr["ids"], tr["person"]))]
    rng, draws = np.random.default_rng(0), {c: [] for c in ok}
    for _ in range(BOOT):
        s = metrics.resample(rows, "person", rng)
        for c in ok:
            draws[c].append(float(np.mean([r[c] for r in s])))
    draws = {c: np.array(v) for c, v in draws.items()}
    draws["mean_A"], draws["mean_B"] = (draws["a0"] + draws["a1"]) / 2, (draws["b0"] + draws["b1"]) / 2

    def pct(v):
        return [round(float(np.nanpercentile(v, q)), 3) for q in metrics.CI]
    for c, v in draws.items():
        assert t[c]["top1"]["ci"] == pytest.approx(pct(v), abs=1e-9)
        assert t[c]["top1"]["ci"][0] < t[c]["top1"]["ci"][1]
    for name in DELTAS:
        y, x = name.split(" - ")
        assert t["delta"][name]["top1"]["ci"] == pytest.approx(pct(draws[y] - draws[x]), abs=1e-9)
    # a paired range is not the difference of the two columns' ranges
    ci = t["delta"]["B - A"]["top1"]["ci"]
    assert all(abs(ci[i] - (t["B"]["top1"]["ci"][i] - t["A"]["top1"]["ci"][i])) > 2e-3 for i in (0, 1))


def test_identical_members_get_identical_ranges_and_a_zero_difference(world, tmp_path):
    world["members"]["b0"] = loaded(member(1, 0.5))             # a0's predictions under another name
    t = run(tmp_path)["subsets"]["all"]["naming"]
    assert t["b0"] == t["a0"]
    assert all(t["delta"]["b0 - a0"][k] == ZERO for k in ep.MEASURES)


def test_table_without_poveda(world, tmp_path):
    res = run(tmp_path)
    t = truth()
    keep = np.array(["Poveda" not in p for p in t["person"]])
    sub = res["subsets"]["without Poveda"]
    assert res["subsets"]["all"]["n_recordings"] == N and res["subsets"]["all"]["n_recordists"] == 6
    assert sub["n_recordings"] == int(keep.sum()) < N and sub["n_recordists"] == 5
    for c, ok in columns_correct(world).items():
        assert sub["naming"][c]["top1"]["value"] == pytest.approx(ok[keep].mean(), abs=5e-4)
    assert set(sub["naming"]["delta"]) == DELTAS


# ---------- checks on members, seeds and the gate ----------

def test_gate_failure_stops_and_leaves_the_results_file(world, tmp_path):
    good = run(tmp_path)
    world["members"]["b1"]["history_top1"] += 0.01
    res = run(tmp_path)
    assert not res["gate"]["passed"] and "subsets" not in res and "stopped" in res
    assert any("b1" in f for f in res["gate"]["failures"])
    assert json.loads((tmp_path / "pair.json").read_text()) == good
    assert json.loads((tmp_path / "pair.failed.json").read_text()) == res


def test_gate_refuses_an_unfinished_run_and_a_missed_reference(world, tmp_path):
    world["members"]["b0"]["passes"] = [10, 18]
    res = run(tmp_path)
    assert not res["gate"]["passed"] and any("10 of 18" in f for f in res["gate"]["failures"])
    assert not (tmp_path / "pair.json").exists()
    world["members"]["b0"]["passes"] = [18, 18]
    world["members"]["a0"] = {"arr": member(1, 0.5), "input": "synthetic", "seed": 0, "train_recordings": 100,
                              "reference": (70.4, 60.7, 70.5)}
    res = run(tmp_path)
    assert not res["gate"]["passed"] and any(f.startswith("a0 naming") for f in res["gate"]["failures"])


def test_main_returns_one_on_a_failed_gate(world, tmp_path, capsys):
    world["members"]["a0"]["history_top1"] = 0.0
    argv = ["--a", "a0,a1", "--b", "b0,b1", "--boot", "5", "--out", str(tmp_path / "o.json")]
    assert ep.main(argv) == 1
    assert "FAILED" in capsys.readouterr().out and not (tmp_path / "o.json").exists()
    world["members"]["a0"] = loaded(member(1, 0.5))
    assert ep.main(argv) == 0 and "gate passed" in capsys.readouterr().out


def test_members_with_other_recordings_or_species_stop(world, tmp_path):
    good = world["members"]["b1"]
    short = {k: (v[1:] if k not in ("species_list", "log_prior") else v) for k, v in member(4, 3.0, "B").items()}
    world["members"]["b1"] = loaded(short, 1)
    with pytest.raises(SystemExit, match="b1 and a0 do not hold the same val recordings"):
        run(tmp_path)
    renamed = dict(member(4, 3.0, "B"), ids=np.array([f"YC{i:03d}" for i in range(N)]))
    world["members"]["b1"] = loaded(renamed, 1)
    with pytest.raises(SystemExit, match="same val recordings"):
        run(tmp_path)
    other = dict(member(4, 3.0, "B"), species_list=np.array([f"zz{i}" for i in range(S)]))
    world["members"]["b1"] = loaded(other, 1, history_top1=0.0)
    with pytest.raises(SystemExit, match="b1 and a0 name different species lists"):
        run(tmp_path)
    world["members"]["b1"] = loaded(dict(member(4, 3.0, "B"), y=truth()["y"] + 1), 1)
    with pytest.raises(SystemExit, match="different labels"):
        run(tmp_path)
    world["members"]["b1"] = good
    assert run(tmp_path)["gate"]["passed"]


def test_a_repeated_recording_is_blamed_on_the_member_that_holds_it(world, tmp_path):
    arr = member(1, 0.5)
    arr["ids"] = arr["ids"].copy()
    arr["ids"][1] = arr["ids"][0]
    world["members"]["a0"] = loaded(arr)
    with pytest.raises(SystemExit, match="a0 holds a val recording more than once"):
        run(tmp_path)


def test_logits_that_are_not_finite_are_refused(world, tmp_path):
    arr = member(3, 3.0, "B")
    arr["logits"][0] = np.nan           # an all-NaN row would rank the true species first
    world["members"]["b0"] = loaded(arr)
    with pytest.raises(SystemExit, match="b0's logits are not finite"):
        run(tmp_path)
    assert world["val_reads"] == 0 and not list(tmp_path.glob("pair*"))


def test_matched_members_must_share_a_seed(world, tmp_path):
    res = run(tmp_path)
    assert res["seed_check"] == {"matched": True, "pairs": [{"a": "a0", "b": "b0", "seed_a": 0, "seed_b": 0},
                                                           {"a": "a1", "b": "b1", "seed_a": 1, "seed_b": 1}]}
    assert res["members"]["b1"] == {"input": "synthetic", "seed": 1, "train_recordings": 100}
    with pytest.raises(SystemExit, match="a0 .seed 0. and b1 .seed 1."):       # the b members in the wrong order
        ep.read(["a0", "a1"], ["b1", "b0"], 5, tmp_path / "swap.json", log=lambda s: None)
    world["members"]["b1"]["seed"] = None
    with pytest.raises(SystemExit, match="do not share a seed"):
        run(tmp_path)
    world["members"]["b1"]["seed"] = 0
    with pytest.raises(SystemExit, match="a1 .seed 1. and b1 .seed 0."):
        run(tmp_path)
    res = run(tmp_path, allow_seed_mismatch=True)
    assert res["gate"]["passed"] and not res["seed_check"]["matched"] and "NOT MATCHED" in ep.render(res)


def test_member_lists_are_checked():
    assert ep.parse_members("x, y", "u,v") == (["x", "y"], ["u", "v"])
    for a, b in (("x,y", "u"), ("x", "u"), ("x,y", "x,v"), ("x,A", "u,v"), ("x,delta", "u,v"), ("x,y", "u,mean_B")):
        with pytest.raises(SystemExit):
            ep.parse_members(a, b)


def test_main_refuses_the_recorded_results_file():
    with pytest.raises(SystemExit):
        ep.main(["--a", "a0,a1", "--b", "b0,b1", "--out", str(er.RESULTS)])


def test_per_source_is_skipped_without_a_column_and_read_with_one(world, tmp_path):
    res = run(tmp_path)
    assert res["per_source"] == {"read": False, "why": "the val records carry no source or origin column"}
    assert "per source: not read" in ep.render(res)
    world["records"] = records(source=["big" if i < 40 else "small" for i in range(N)])
    p = run(tmp_path)["per_source"]
    assert p["read"] and p["field"] == "source" and set(p["sources"]) == {"big", "small"}
    big, small = p["sources"]["big"], p["sources"]["small"]
    assert (big["n_recordings"], small["n_recordings"]) == (40, 20)
    assert big["naming"]["B"]["top1"]["ci"] is not None and big["naming"]["delta"]["B - A"]["top1"]["ci"] is not None
    assert small["naming"]["B"]["top1"]["ci"] is None and small["naming"]["B"]["top1"]["value"] is not None
    assert small["naming"]["delta"]["B - A"]["top1"]["value"] > 0


# ---------- the dev read ----------

DEV = {"s0": ("a0", 0.5), "c1": ("a1", 0.5), "n1": ("b0", 3.0), "n1b": ("b1", 1.5)}      # dev name: val member, skill


def dev_preds(same=False):
    """Dev predictions in score_dev's format; each member carries its val member's prior. same: the two members
    of each ensemble are copies of one another."""
    rng = np.random.default_rng(5)
    n = 80
    species = NAMES[rng.integers(0, S, n)]
    true = np.searchsorted(NAMES, species)
    logits = {}
    for name, (_, skill) in DEV.items():
        z = rng.normal(0, 2, (n, S))
        z[np.arange(n), true] += skill
        logits[name] = z.astype(np.float32)
    if same:
        logits["c1"], logits["n1b"] = logits["s0"].copy(), logits["n1"].copy()
    return {"ids": np.array([f"INAT{i}" for i in range(n)]), "species": species,
            "unit": np.array([f"inat:u{i % 16}" for i in range(n)]), "lossless": np.arange(n) % 3 == 0,
            "source": np.array(["inaturalist"] * n), "species_list": NAMES, "logits": logits,
            "log_prior": {name: PRIOR["A" if val[0] == "a" else "B"] for name, (val, _) in DEV.items()}}


def dev_args(tmp_path, preds=None, **over):
    sd.save_preds(preds or dev_preds(), tmp_path / "dev.npz")
    return {"path": tmp_path / "dev.npz", "a": ["s0", "c1"], "b": ["n1", "n1b"], "priors": ["s0"], **over}


def test_dev_read_matches_score_dev_and_scores_the_mean_probabilities():
    preds = dev_preds()
    out = ep.dev_read(preds, ["s0", "c1"], ["n1", "n1b"], priors=["s0"], n=60)
    ref = sd.reads(preds, priors=["s0"], pairs=[("s0", "n1"), ("c1", "n1b")], n=60)
    want = {"B - A", "n1 - s0", "n1b - c1", "mean_B - mean_A", "A - s0", "A - c1", "B - n1", "B - n1b", "A - mean_A",
            "B - mean_B"}
    for label in ("own", "prior_of_s0"):
        for s in sd.SUBSETS:
            mine, theirs = out["reads"][label][s], ref["reads"][label][s]
            for name in ("s0", "c1", "n1", "n1b"):
                assert mine[name] == theirs[name]
            assert mine["delta"]["n1 - s0"] == theirs["delta"]["n1 - s0"]
            assert mine["delta"]["n1b - c1"] == theirs["delta"]["n1b - c1"]
            assert set(mine["delta"]) == want
    for k in sd.MEASURES:
        got, ref_cell = out["reads"]["own"]["all"]["delta"]["mean_B - mean_A"][k], ref["reads"]["own"]["all"]
        assert got["value"] == pytest.approx(ref_cell["mean_delta"][k]["value"], abs=2e-4)
        assert got["ci"] == pytest.approx(ref_cell["mean_delta"][k]["ci"], abs=2e-4)
    assert out["n"] == ref["n"] and out["species_scored"] == ref["species_scored"]
    true = np.searchsorted(NAMES, preds["species"])
    p = np.mean([er.posterior({"logits": preds["logits"][m], "log_prior": preds["log_prior"][m]})
                 for m in ("n1", "n1b")], axis=0)
    cells = out["reads"]["own"]["all"]
    assert cells["B"]["top1"]["value"] == pytest.approx((p.argmax(1) == true).mean(), abs=1e-4)
    for k in sd.MEASURES:
        for name in want:
            y, x = name.split(" - ")
            assert cells["delta"][name][k]["value"] == pytest.approx(cells[y][k]["value"] - cells[x][k]["value"],
                                                                     abs=2.1e-4)
        assert cells["delta"]["B - A"][k]["value"] > 0
        assert cells["mean_A"][k]["value"] == pytest.approx((cells["s0"][k]["value"] + cells["c1"][k]["value"]) / 2,
                                                            abs=1.1e-4)
        assert cells["mean_B"][k]["value"] == pytest.approx((cells["n1"][k]["value"] + cells["n1b"][k]["value"]) / 2,
                                                            abs=1.1e-4)
    assert abs(cells["n1"]["top1"]["value"] - cells["n1b"]["top1"]["value"]) > 0.02    # so mean_B needs both members
    # with one prior on every member, the ensemble differs from the read under the members' own priors
    q = np.mean([er.posterior({"logits": preds["logits"][m], "log_prior": preds["log_prior"]["s0"]})
                 for m in ("n1", "n1b")], axis=0)
    assert out["reads"]["prior_of_s0"]["all"]["B"]["top1"]["value"] == pytest.approx((q.argmax(1) == true).mean(),
                                                                                     abs=1e-4)


def test_dev_ensembles_and_singles_share_their_draws():
    out = ep.dev_read(dev_preds(same=True), ["s0", "c1"], ["n1", "n1b"], n=60)
    for s in sd.SUBSETS:
        cells = out["reads"]["own"][s]
        assert cells["A"] == cells["s0"] and cells["B"] == cells["n1"]       # a mean of two copies is the copy
        assert cells["A"]["top1"]["ci"][0] < cells["A"]["top1"]["ci"][1]
        for name in ("A - s0", "A - c1", "B - n1", "B - n1b", "A - mean_A", "B - mean_B"):
            assert cells["delta"][name]["top1"] == ZERO and cells["delta"][name]["recordist_top1"] == ZERO


def test_dev_read_through_the_file_drops_ids_and_names_its_members(tmp_path, world):
    (tmp_path / "drop.txt").write_text("# left out\nINAT0\nINAT1\n")
    res = run(tmp_path, dev=dev_args(tmp_path, exclude=tmp_path / "drop.txt"))
    dev = res["dev"]
    assert dev["n"]["recordings"] == 78 and dev["excluded"]["removed"] == 2
    assert dev["members"] == {"s0": "a0", "c1": "a1", "n1": "b0", "n1b": "b1"}
    assert dev["tied_by"] == ["species list", "log prior"]
    assert dev["reads"]["prior_of_s0"]["lossless"]["delta"]["B - A"]["top1"]["value"] > 0
    assert "iNaturalist dev, lossless, prior own" in ep.render(res)


def test_dev_members_must_be_the_val_members(tmp_path, world):
    args = dev_args(tmp_path)
    with pytest.raises(SystemExit, match="dev member n1 does not carry the species list and log prior of val member"):
        run(tmp_path, dev=dict(args, a=["n1", "n1b"], b=["s0", "c1"]))         # the two sides swapped
    assert world["val_reads"] == 0
    # a swap inside one side keeps the prior; the folders score_dev wrote beside the predictions catch it
    folders = {"s0": "/runs/a0", "c1": "/runs/a1", "n1": "/runs/b0", "n1b": "/runs/b1/"}
    (tmp_path / "dev.json").write_text(json.dumps({"runs": folders}))
    with pytest.raises(SystemExit, match="dev member c1 was read from /runs/a1, not from the run a0"):
        run(tmp_path, dev=dict(args, a=["c1", "s0"]))
    assert world["val_reads"] == 0
    assert run(tmp_path, dev=args)["dev"]["tied_by"] == ["species list", "log prior", "run folder"]


def test_bad_dev_inputs_stop_before_the_val_read(tmp_path, world):
    args = dev_args(tmp_path)
    bad = dev_preds()
    bad["logits"]["n1"][3, 2] = np.inf
    for dev, why in ((dict(args, path=tmp_path / "none.npz"), "no file at"),
                     (dict(args, exclude=tmp_path / "none.txt"), "no file at"),
                     (dict(args, a=["s0", "xx"]), "xx is not one of the runs"),
                     (dict(args, priors=["yy"]), "yy is not one of the runs"),
                     (dev_args(tmp_path, bad), "dev member n1's logits are not finite")):
        with pytest.raises(SystemExit, match=why):
            run(tmp_path, dev=dev)
    assert world["val_reads"] == 0 and not list(tmp_path.glob("pair*"))


def test_main_needs_a_dev_prior_with_dev_predictions(tmp_path, world, capsys):
    args = dev_args(tmp_path)
    argv = ["--a", "a0,a1", "--b", "b0,b1", "--boot", "5", "--out", str(tmp_path / "o.json"),
            "--dev-preds", str(args["path"]), "--dev-a", "s0,c1", "--dev-b", "n1,n1b"]
    with pytest.raises(SystemExit):
        ep.main(argv)
    assert "--dev-prior" in capsys.readouterr().err and world["val_reads"] == 0
    assert ep.main([*argv, "--dev-prior", "s0"]) == 0
    assert "prior_of_s0" in json.loads((tmp_path / "o.json").read_text())["dev"]["reads"]
