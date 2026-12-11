"""Training-method investigation: the trainer's new flags (defaults unchanged, single schedule, tempered draws,
lr and temperature-loss scales, the plateau and its resume), the atomic per-pass saves and their hash check,
the fixed val halves, model.select_pass (segment-bound smoothing, live stopping, the cross-fit, the half
reports) and experiments.train_method.lr_range (edge detection, a tiny run), on the small synthetic caches of
test_flagship and test_finetune_eco."""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import flagship as fl  # noqa: E402
from experiments.train_method import lr_range as lr  # noqa: E402
from model import select_pass as sel  # noqa: E402
from model import train_flagship as tf  # noqa: E402
import test_finetune_eco as eco  # noqa: E402
from test_flagship import BASE, FAM, PRIOR, make_cache, records  # noqa: E402

TIMING = ("ms_per_window", "val_s")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_cache(tmp_path_factory.mktemp("v3"))


def recs2():
    """test_flagship's records with two val recordists (one of them Poveda)."""
    r = records()
    r["XC5"]["person"], r["XC6"]["person"] = "Ana", "Esperanza Poveda"
    return r


def argv(root, out, passes="1,1,2", nb=3, val=False, extra=()):
    a = ["--cache", str(root), "--passes", passes, "--pass-batches", str(nb), "--batch-groups", "2",
         "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--out", str(out)]
    return a + ([] if val else ["--no-val"]) + list(extra)


@pytest.fixture
def lrs(monkeypatch):
    """Every optimiser step's (resnet lr, rest lr)."""
    seen = []
    step = torch.optim.AdamW.step

    def rec(self, *a, **k):
        by = {g["base_lr"]: g["lr"] for g in self.param_groups}
        seen.append((min(by.items())[1], max(by.items())[1]))
        return step(self, *a, **k)
    monkeypatch.setattr(torch.optim.AdamW, "step", rec)
    return seen


def old_factor(s, total, warm, floor=0.01):
    """v3's per-stage schedule, written out: linear warmup, then cosine to floor at the last step."""
    if s < warm:
        return (s + 1) / warm
    t = min((s - warm) / max(total - warm - 1, 1), 1.0)
    return floor + (1 - floor) * (1 + math.cos(math.pi * t)) / 2


def hist(out):
    return [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]


# ---------- the schedule and draws ----------

def test_defaults_reproduce_the_old_schedule_step_for_step(tmp_path, root, lrs):
    assert tf.main(argv(root, tmp_path / "d"), records=records()) == "done"
    want = [old_factor(pas * 3 + b, P * 3, 1) for P in (1, 1, 2) for pas in range(P) for b in range(3)]
    assert len(lrs) == len(want) == 12
    for (r, o), f in zip(lrs, want):
        assert r == pytest.approx(1e-4 * f, rel=1e-12) and o == pytest.approx(1e-3 * f, rel=1e-12)
    s = json.loads((tmp_path / "d" / "run.json").read_text())["settings"]
    assert (s["schedule"], s["draws_all_tempered"], s["lr_scale"], s["temp_w"], s["lr_plateau"]) == \
        ("stages", False, 1.0, 1.0, False)


def test_single_schedule_is_one_warmup_and_one_cosine(tmp_path, root, lrs):
    assert tf.main(argv(root, tmp_path / "s", nb=4, extra=["--schedule", "single"]), records=records()) == "done"
    f = [o / 1e-3 for _, o in lrs]
    assert len(f) == 16 and f[0] == pytest.approx(1.0)                    # warmup: a quarter pass = 1 step
    assert all(b < a for a, b in zip(f[1:], f[2:]))                       # no restart at the stage boundaries
    assert f[-1] == pytest.approx(tf.LR_FLOOR)
    assert f == pytest.approx([old_factor(s, 16, 1) for s in range(16)])
    with pytest.raises(SystemExit):                                       # the plateau is for stages only
        tf.main(argv(root, tmp_path / "x", val=True, extra=["--schedule", "single", "--lr-plateau"]),
                records=records())


def test_draws_all_tempered(tmp_path, root, monkeypatch):
    seen = []

    class Rec(fl.GroupBatches):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.mode)
    monkeypatch.setattr(tf, "GroupBatches", Rec)
    assert tf.main(argv(root, tmp_path / "d", passes="1,1,1", nb=1), records=records()) == "done"
    assert seen == ["tempered", "recording", "recording"]
    seen.clear()
    assert tf.main(argv(root, tmp_path / "t", passes="1,1,1", nb=1, extra=["--draws-all-tempered"]),
                   records=records()) == "done"
    assert seen == ["tempered"] * 3
    with pytest.raises(SystemExit):
        tf.main(argv(root, tmp_path / "x", extra=["--draws-all-tempered", "--draws", "recordist"]),
                records=records())


def test_lr_scale_multiplies_both_groups(tmp_path, root, lrs):
    assert tf.main(argv(root, tmp_path / "a", passes="1,0,1", nb=2), records=records()) == "done"
    base = list(lrs)
    lrs.clear()
    assert tf.main(argv(root, tmp_path / "b", passes="1,0,1", nb=2, extra=["--lr-scale", "0.5"]),
                   records=records()) == "done"
    assert np.allclose(np.array(lrs), 0.5 * np.array(base), rtol=1e-12, atol=0)
    assert json.loads((tmp_path / "b" / "run.json").read_text())["settings"]["lr_scale"] == 0.5


def test_temp_w_scales_the_temperature_terms_only():
    torch.manual_seed(0)
    m = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    out = {"logits": torch.randn(3, 3), "r": torch.randn(3, fl.K_READINGS)}
    sp, y = torch.tensor([0, 2, 1]), torch.tensor([22.0, 30.0, 14.0])
    for task in ("both", "naming", "temperature"):
        for stage in (1, 2, 3):
            one, p = tf.stage_loss(m, out, stage, y, sp, task)
            half, _ = tf.stage_loss(m, out, stage, y, sp, task, temp_w=0.5)
            temp = sum(p.get(k, 0.0) for k in ("temp_l1", "temp_true_l1")) + tf.ADJ_W * p.get("adj_l1", 0.0)
            assert torch.allclose(one - half, 0.5 * torch.as_tensor(temp), atol=1e-5), (task, stage)
    _, p1 = tf.stage_loss(m, out, 3, y, sp)                               # CE weight untouched
    l0, _ = tf.stage_loss(m, out, 3, y, sp, temp_w=0.0)
    assert torch.allclose(l0, tf.CE_W[3] * p1["ce"] + tf.PEN * p1["penalty"])


# ---------- the plateau ----------

def test_plateau_cuts_after_two_flat_passes_at_most_twice():
    pl = {"hist": [], "best": None, "bad": 0, "cuts": 0}
    cuts = []
    for v in (3.0, 2.9, 2.9, 2.9, 2.9, 2.9, 2.9, 2.9, 2.9, 2.9):
        tf.plateau_step(pl, v, "temperature")
        cuts.append(pl["cuts"])
    # means 3.0, 2.95 (better by 0.05), 2.933 (by 0.017: not enough), 2.9 (by 0.05), then flat
    assert cuts == [0, 0, 0, 0, 0, 1, 1, 2, 2, 2]
    pl = {"hist": [], "best": None, "bad": 0, "cuts": 0}
    for v in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60):                       # naming: rising top-1 is better
        assert tf.plateau_step(pl, v, "naming") <= v
    assert pl["cuts"] == 0 and pl["bad"] == 0
    for v in (0.50, 0.40, 0.30):
        tf.plateau_step(pl, v, "naming")
    assert pl["cuts"] == 1


def test_plateau_lr_holds_then_cuts_in_the_final_stage_only():
    P, nb = (2, 0, 3), 8
    assert tf.final_stage(P) == 3 and tf.final_stage((4, 0, 0)) == 1
    assert tf.lr_factor("stages", P, 3, 0, 0, nb, 0) == pytest.approx(1 / 2)            # warmup, 2 steps
    assert tf.lr_factor("stages", P, 3, 1, 5, nb, 0) == 1.0
    assert tf.lr_factor("stages", P, 3, 2, 7, nb, 2) == pytest.approx(0.09)
    for b in range(2 * nb):                                                             # stage 1: cosine
        assert tf.lr_factor("stages", P, 1, b // nb, b % nb, nb, 2) == old_factor(b, 2 * nb, 2)


def test_plateau_run_cuts_and_its_state_survives_resume(tmp_path, root, lrs, monkeypatch):
    monkeypatch.setitem(tf.MIN_DELTA, "temperature", 1e9)                # nothing counts as a gain
    monkeypatch.setattr(tf, "U2_RISE", 1e9)                              # held at peak on 4 recordings: no stop
    common = ["--lr-plateau"]
    a = argv(root, tmp_path / "a", passes="1,0,4", nb=2, val=True, extra=common)
    assert tf.main(a, records=recs2()) == "done"
    ha = hist(tmp_path / "a")
    assert [h.get("lr_cuts") for h in ha] == [None, 0, 0, 1, 1]          # best, flat, flat -> cut after pass 2
    f = [o / 1e-3 for _, o in lrs]
    assert f[2:8] == pytest.approx([1.0] * 6) and f[8:] == pytest.approx([0.3, 0.3])   # held at peak, then cut
    run = json.loads((tmp_path / "a" / "run.json").read_text())["settings"]
    assert run["lr_plateau"]["cut"] == 0.3 and run["half_a"] == tf.half_a(["Ana", "Esperanza Poveda"])
    assert ha[1]["plateau_half_a"] == pytest.approx(
        tf.recordist_score(dict(np.load(tmp_path / "a" / ha[1]["val_file"])), "temperature", run["half_a"]))
    b = argv(root, tmp_path / "b", passes="1,0,4", nb=2, val=True, extra=common)
    # stop inside stage 3's last pass; the checkpoint is the end of the pass before, after the cut (a mid-pass
    # checkpoint is not bit-exact: the DataLoader draws from torch's RNG after it is restored)
    assert tf.main(b + ["--stop-after", "9"], records=recs2()) == "stopped"
    ck = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    assert ck["state"]["plateau"]["cuts"] == 1 and len(ck["state"]["plateau"]["hist"]) == 3
    assert tf.main(b + ["--resume"], records=recs2()) == "done"
    hb = hist(tmp_path / "b")
    strip = lambda hs: [{k: v for k, v in h.items() if k not in TIMING} for h in hs]  # noqa: E731
    assert strip(ha) == strip(hb)                                        # pass files' hashes included
    for f in ("last.pt", ha[-1]["pass_file"]):
        la, lb = (torch.load(tmp_path / d / f, weights_only=False) for d in "ab")
        assert all(torch.equal(la["ema"][k], lb["ema"][k]) for k in la["ema"])


# ---------- per-pass saves ----------

def test_pass_saves_are_the_evaluated_weights_hashed_and_checked_on_resume(tmp_path, root, monkeypatch):
    out = tmp_path / "r"
    assert tf.main(argv(root, out, passes="1,0,1", nb=2, val=True), records=recs2()) == "done"
    h = hist(out)
    assert [x["pass_file"] for x in h] == ["passes/p00.pt", "passes/p01.pt"]
    assert not list((out / "passes").glob("*.tmp"))
    for x in h:
        assert tf.file_sha(out / x["pass_file"]) == x["pass_sha"] and tf.file_sha(out / x["val_file"]) == x["val_sha"]
    p1 = torch.load(out / "passes" / "p01.pt", weights_only=False)
    last = torch.load(out / "last.pt", weights_only=False)
    ref = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    ref.load_state_dict(last["ema"])
    cache = fl.Cache(root)
    fl.recompute_bn(ref, cache, fl.bn_groups(cache, cache.recordings("train"), 8, 0), "cpu")
    bn = "resnet.bn1.running_mean"
    assert torch.allclose(p1["ema"][bn], ref.state_dict()[bn], atol=1e-5)
    assert not torch.allclose(p1["ema"][bn], last["ema"][bn])
    assert torch.equal(p1["ema"]["embed.weight"], last["ema"]["embed.weight"])
    z = np.load(out / "passes" / "p01_val.npz", allow_pickle=False)
    assert list(z["ids"]) == ["XC5", "XC6"] and list(z["person"]) == ["Ana", "Esperanza Poveda"]
    assert z["logits"].shape == (2, 3) and np.allclose(z["y"], [22.0, 26.0])
    assert np.isclose(np.mean(np.abs(z["T"] - z["y"])), h[1]["val_mae"])
    torch.save({**p1, "info": last["info"]}, tmp_path / "p01_info.pt")
    assert fl.load_for_scoring(tmp_path / "p01_info.pt", "cpu").species == ["a", "b", "c"]

    # a run stopped after its first pass: resume checks the saved pass against history.jsonl
    stop = tmp_path / "s"
    assert tf.main(argv(root, stop, passes="1,0,1", nb=2, val=True) + ["--stop-after", "3"],
                   records=recs2()) == "stopped"
    for damage in ("corrupt", "delete"):
        bad = tmp_path / damage
        shutil.copytree(stop, bad)
        f = bad / "passes" / "p00_val.npz"
        if damage == "corrupt":
            data = bytearray(f.read_bytes())
            data[len(data) // 2] ^= 0xFF
            f.write_bytes(bytes(data))
        else:
            f.unlink()
        with pytest.raises(SystemExit, match="sha256"):
            tf.main(argv(root, bad, passes="1,0,1", nb=2, val=True) + ["--resume"], records=recs2())
    assert tf.main(argv(root, stop, passes="1,0,1", nb=2, val=True) + ["--resume"], records=recs2()) == "done"


def test_write_atomic_never_leaves_a_partial_file(tmp_path, monkeypatch):
    f = tmp_path / "p00.pt"
    assert tf.write_atomic(b"old", f) == tf._sha(b"old")

    def boom(*a):
        raise OSError("crash")
    monkeypatch.setattr(tf.os, "replace", boom)
    with pytest.raises(OSError):
        tf.write_atomic(b"new", f)
    assert f.read_bytes() == b"old"


# ---------- val halves ----------

def test_halves_are_disjoint_cover_val_and_repeat_across_runs(tmp_path, root):
    persons = ["Ana", "Ben", "Esperanza Poveda", "E. Poveda", "Cy", "Di", "Ed", "Fay", "Gus"]
    a = tf.half_a(persons)
    units = {tf.recordist(p) for p in persons}
    assert len(units) == 8 and "Poveda" in units                        # Poveda once
    b = sorted(units - set(a))
    assert len(a) == 4 and not set(a) & set(b) and set(a) | set(b) == units
    assert tf.half_a(list(reversed(persons))) == a                       # order-free, seeded
    for seed, out in ((0, "s0"), (1, "s1")):
        assert tf.main(argv(root, tmp_path / out, passes="1,0,0", nb=1, val=True, extra=["--seed", str(seed)]),
                       records=recs2()) == "done"
    h0, h1 = (json.loads((tmp_path / d / "run.json").read_text())["settings"] for d in ("s0", "s1"))
    assert h0["half_a"] == h1["half_a"] == tf.half_a(["Ana", "Esperanza Poveda"]) and h0["half_seed"] == 0
    info = json.loads((tmp_path / "s0" / "run.json").read_text())
    arrs = [dict(np.load(tmp_path / "s0" / "passes" / "p00_val.npz"))]
    ha, hb = sel.halves(info, arrs, half_from=tmp_path / "s1")
    assert ha == h1["half_a"] and set(ha) | set(hb) == {"Ana", "Poveda"} and not set(ha) & set(hb)
    other = {"settings": {"half_a": ["Zed"]}}
    with pytest.raises(SystemExit, match="outside"):
        sel.halves(other, arrs)


# ---------- select_pass ----------

def test_smoothing_never_crosses_a_stage_boundary():
    sm = sel.smooth(np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0]), [1, 1, 1, 3, 3, 3, 3])
    assert sm.tolist() == [1.0, 1.5, 2.0, 10.0, 15.0, 20.0, 30.0]
    assert sel.smooth(np.array([5.0, 1.0]), [2, 3]).tolist() == [5.0, 1.0]


def test_live_stop_and_armed_start():
    sm = np.array([5.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    assert sel.live_stop(sm, 0, 0.02) == (6, 2)                          # 4 passes without a 0.02 gain
    assert sel.live_stop(sm[:6], 0, 0.02) == (None, 2)
    assert sel.live_stop(np.array([1.0, 5.0, 4.0, 4.5]), 1, 0.02) == (None, 2)   # stage 1's pass is not armed
    assert sel.armed_start([1, 1, 2, 3, 3, 3], "stages") == 3 and sel.armed_start([1, 1, 3, 3], "single") == 0


def synthetic(n_units=8, curve=(3.6, 3.0, 3.0, 3.0, 3.6), seed=0):
    """passes x recordists of temperature error: a common curve plus small recordist noise."""
    rng = np.random.default_rng(seed)
    return np.array(curve)[:, None] + rng.normal(0, 0.05, (len(curve), n_units)) + rng.normal(0, 0.5, n_units)


def test_cross_fit_finds_the_early_optimum_on_a_synthetic_curve():
    U = synthetic()
    r = sel.cross_fit(U, [1] * 5, 0, "temperature", splits=50)
    assert r["final"]["gain_vs_final"] == 0.0
    assert r["retrospective"]["gain_vs_final"] == pytest.approx(0.6, abs=0.1)
    assert r["retrospective"]["share_gain_positive"] > 0.95
    assert r["live"]["gain_vs_final"] == pytest.approx(r["retrospective"]["gain_vs_final"], abs=0.05)
    # naming: higher is better; a top-1 curve peaking at pass 1
    Un = 1 - U / 10
    rn = sel.cross_fit(Un, [1] * 5, 0, "naming", splits=50)
    assert rn["retrospective"]["gain_vs_final"] == pytest.approx(0.06, abs=0.01)
    # a flat curve that improves to the end: every rule keeps the final pass
    Uf = synthetic(curve=(3.6, 3.4, 3.2, 3.0, 2.8))
    rf = sel.cross_fit(Uf, [1] * 5, 0, "temperature", splits=50)
    assert rf["retrospective"]["gain_vs_final"] == pytest.approx(0.0, abs=0.02)


def write_run(path, curve, stages, task="both", schedule="stages"):
    """A run folder of synthetic per-pass val predictions (8 recordists x 3 recordings, 3 species)."""
    (path / "passes").mkdir(parents=True)
    rng = np.random.default_rng(1)
    persons = [p for p in ("Ana", "Ben", "Cy", "Di", "Ed", "Fay", "Gus", "Esperanza Poveda") for _ in range(3)]
    n = len(persons)
    species = np.array(["a", "b", "c"] * (n // 3))
    y = rng.normal(20, 4, n)
    hist = []
    for i, (c, st) in enumerate(zip(curve, stages)):
        T = y + rng.choice([-1, 1], n) * c
        logits = rng.normal(0, 1, (n, 3)).astype(np.float32)
        arr = {"ids": np.array([f"XC{k}" for k in range(n)]), "species": species, "person": np.array(persons),
               "y": y, "T": T, "logits": logits, "log_prior": np.zeros(3, np.float32),
               "species_list": np.array(["a", "b", "c"])}
        import io
        buf = io.BytesIO()
        np.savez(buf, **arr)
        f = f"passes/p{i:02d}_val.npz"
        hist.append({"stage": st, "pass": i, "val_file": f, "val_sha": tf.write_atomic(buf.getvalue(), path / f)})
    settings = {"task": task, "schedule": schedule, "half_a": tf.half_a(persons)}
    (path / "run.json").write_text(json.dumps({"settings": settings}))
    (path / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hist))
    return path


def test_select_reports_rules_cross_fit_and_halves(tmp_path):
    run = write_run(tmp_path / "r", (2.0, 1.0, 3.0, 2.5, 2.4, 2.3, 2.2), [1, 1, 3, 3, 3, 3, 3])
    r = sel.select(run, splits=20)
    assert r["primary"] == "recordist_mae" and r["n_recordists"] == 8
    assert r["retrospective"]["pass_index"] == 1                         # stage 1's pass, any stage counts
    assert r["live"]["armed_from"] == 2 and r["live"]["restored"]["stage"] == 3
    assert r["live"]["cost_vs_retrospective"] == pytest.approx(1.2)      # live restores 2.2, retrospective 1.0
    assert r["passes"][2]["smoothed"] == pytest.approx(3.0)              # stage 3 starts fresh
    ha, hb = r["halves"]["A"]["recordists"], r["halves"]["B"]["recordists"]
    assert not set(ha) & set(hb) and len(ha) + len(hb) == 8
    assert r["halves"]["B"]["n_val"] + r["halves"]["A"]["n_val"] == r["n_val"]
    assert set(r["cross_fit"]) >= {"final", "retrospective", "live", "live_cost_vs_retrospective"}
    json.dumps(r)
    bad = tmp_path / "r" / "passes" / "p03_val.npz"
    bad.write_bytes(bad.read_bytes()[:-10])
    with pytest.raises(SystemExit, match="sha256"):
        sel.select(run, splits=2)


# ---------- lr_range ----------

def test_lr_range_edge_on_a_synthetic_curve():
    n = 400
    m = lr.multipliers(n, 1e-2, 1e2)
    assert m[0] == pytest.approx(1e-2) and m[-1] == pytest.approx(1e2)
    loss = [4.0 - 3.0 * i / 300 if i < 300 else 1.0 + 0.2 * (i - 300) for i in range(n)]
    s = lr.smoothed(loss)
    i = lr.edge(m, s)
    assert i is not None and 300 < i < 330
    assert s[i] > 1.5 * min(s[lr.SKIP:i]) and all(s[j] <= 1.5 * min(s[lr.SKIP:j]) for j in range(lr.SKIP + 1, i))
    assert lr.edge(m, lr.smoothed([2.0] * 50)) is None
    # a noisy start (batch 1 twice batch 0) is not an edge
    assert lr.edge(m, lr.smoothed([2.0, 4.0] + [2.0] * 100)) is None


def test_recordist_score_balances_unequal_recordists():
    # Ana: one recording, error 2; Ben: three recordings, error 0 -> recordist-balanced 1.0, pooled 0.5
    arr = {"T": np.array([22.0, 20.0, 20.0, 20.0]), "y": np.array([20.0] * 4),
           "person": np.array(["Ana", "Ben", "Ben", "Ben"])}
    assert tf.recordist_score(arr, "temperature") == pytest.approx(1.0)
    assert tf.recordist_score(arr, "temperature", keep=["Ben"]) == pytest.approx(0.0)


def test_lr_range_runs_and_never_writes_into_a_run_folder(tmp_path):
    v3 = eco.make_cache(tmp_path / "v3", eco.V3, (5.0, 6.0), 0)
    ec = eco.make_cache(tmp_path / "eco", eco.ECO, (5.0, 6.0), 1)
    common = ["--cache", str(v3), "--eco-cache", str(ec), "--batches", "6", "--batch-groups", "2",
              "--pretrained", "none", "--workers", "0", "--device", "cpu"]
    res = lr.main(common + ["--out", str(tmp_path / "lr" / "range.json")], records=eco.records())
    assert res["steps"] == 6 or res["stopped"]
    assert json.loads((tmp_path / "lr" / "range.json").read_text())["lr_rest"][0] == pytest.approx(1e-5)
    with pytest.raises(SystemExit, match="exists"):
        lr.main(common + ["--out", str(tmp_path / "lr" / "range.json")], records=eco.records())
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "run.json").write_text("{}")
    with pytest.raises(SystemExit, match="holds a run"):
        lr.main(common + ["--out", str(tmp_path / "run" / "range.json")], records=eco.records())
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["run.json"]
