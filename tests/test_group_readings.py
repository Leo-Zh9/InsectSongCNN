"""--group-readings (notes/DECISIONS.md R17): the group head leaves the flag-off network unchanged at a seed, routes
every temperature term by class, is rebuilt from run.json by load_for_scoring, finetune_eco.load_v3 and
score_split, and the in-group val rows can be read from a pass file. All on test_flagship's synthetic cache
(species a, b in F1, c in F2; the group is F2)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import finetune_eco as fe  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import score_flagship as sf  # noqa: E402
from model import score_split as ss  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import BASE, FAM, PRIOR, batch, make_cache, records  # noqa: E402

GROUP = [False, False, True]


def built(group, seed=0):
    torch.manual_seed(seed)
    return fl.Flagship(FAM, BASE, PRIOR, pretrained=None, group=group)


def test_flag_off_state_dict_is_unchanged_at_a_seed():
    off, on = built(None).state_dict(), built(GROUP).state_dict()
    assert list(on) == list(off) + ["r_group.weight", "r_group.bias"]
    for k in off:
        assert torch.equal(on[k], off[k]), k
    assert "grp" not in on and not hasattr(built(None), "grp")


def test_every_term_is_routed_by_class():
    m = built(GROUP)
    with torch.no_grad():
        m.A.add_(torch.randn(3))
        m.Boff.normal_()
    K = m.r.out_features
    r, r_g = torch.randn(5, K), torch.randn(5, K)
    rr = torch.cat([r, r_g], 1)
    p = torch.randn(5, 3).softmax(1)
    s = m.slope().detach()
    want = torch.stack([sum(p[i, c] * (m.A[c] + s[c] @ (r_g[i] if GROUP[c] else r[i])) for c in range(3))
                        for i in range(5)])
    assert torch.allclose(m.temperature(p, rr), want, atol=1e-5)
    sp = torch.tensor([0, 1, 2, 2, 0])
    adj = m.adjustment(sp, rr)
    assert torch.allclose(adj, torch.stack([s[c] @ (r_g[i] if GROUP[c] else r[i]) for i, c in enumerate(sp)]))
    assert torch.allclose(m.temperature(F.one_hot(sp, 3).float(), rr), m.A[sp] + adj, atol=1e-5)
    # an out-group class never sees r_g, an in-group one never sees r
    rr2 = torch.cat([r, r_g + 5.0], 1)
    t1, t2 = (m.temperature(F.one_hot(sp, 3).float(), x) for x in (rr, rr2))
    out = sp != 2
    assert torch.allclose(t1[out], t2[out]) and not torch.allclose(t1[~out], t2[~out])
    rr3 = torch.cat([r + 5.0, r_g], 1)
    assert torch.allclose(m.temperature(F.one_hot(sp, 3).float(), rr3)[~out], t1[~out])
    with pytest.raises(ValueError, match="group readings"):
        m.temperature(p, r)


def test_forward_returns_both_readings(run):
    _, cache = run
    m = built(GROUP).eval()
    fc = fl.Cache(cache)
    spec, env, mask, cont, eo, _ = batch(fc, [fc.rec_rows["XC1"][:4], fc.rec_rows["XC6"]])
    with torch.no_grad():
        out = m(spec, env, mask, cont, eo)
        K = fl.K_READINGS
        assert out["r"].shape == (2, 2 * K)
        assert torch.equal(out["r"][:, :K], m.r(out["h"])) and torch.equal(out["r"][:, K:], m.r_group(out["h"]))


def test_group_mask_and_the_flag():
    table = {"families": ["F1", "F2"], "fam_of_species": [0, 0, 1]}
    assert fl.group_mask(table, ["F2"]) == GROUP
    three = {"families": ["F1", "F2", "F3"], "fam_of_species": [0, 1, 2, 2, 1]}
    assert fl.group_mask(three, ["F3", "F1"]) == [True, False, True, True, False]
    assert fl.group_mask(three, ["F1", "F2", "F3"]) == [True] * 5
    with pytest.raises(SystemExit, match="no family"):
        fl.group_mask(table, ["F2", "F3"])
    with pytest.raises(SystemExit):
        tf.parse(["--out", "x", "--task", "naming", "--group-readings", "F2"])


CRICKETS = ["Gryllidae", "Trigonidiidae", "Gryllotalpidae"]       # xd_CK1's launch value


def test_the_launch_value_names_the_30_cricket_classes():
    """On the real species table (fold-1 train's, as tm_T0's run.json holds it): 21 + 6 + 3 classes."""
    from model import paths
    run_json = paths.CACHE / "flagship" / "tm_T0" / "run.json"
    if not run_json.exists():
        pytest.skip(f"{run_json} absent; set CHIRP_DATA_ROOT")
    table = json.loads(run_json.read_text())["species"]
    mask = fl.group_mask(table, CRICKETS)
    assert len(mask) == 203 and sum(mask) == 30
    for fam, n in zip(CRICKETS, (21, 6, 3)):
        assert sum(fl.group_mask(table, [fam])) == n


def test_a_finetuned_group_run_keeps_the_flag(tmp_path):
    import test_finetune_eco as tfe
    tfe.make_cache(tmp_path / "v3", tfe.V3, (5.0, 6.0), 0)
    tfe.make_cache(tmp_path / "eco", tfe.ECO, (5.0, 6.0), 1)
    torch.manual_seed(0)
    net = fl.Flagship(tfe.FAM, tfe.BASE, tfe.PRIOR, pretrained=None, group=[False, False, True])
    info = {"species": {"species": tfe.SPECIES, "fam_of_species": tfe.FAM, "base": tfe.BASE, "families": ["F", "G"]},
            "prior": tfe.PRIOR, "fingerprints": {"meta_sha": "x", "index_sha": "y"},
            "settings": {"group_readings": ["G"]}}
    torch.save({"model": net.state_dict(), "ema": net.state_dict(), "info": info}, tmp_path / "v3.pt")
    fe.main(["--v3", str(tmp_path / "v3.pt"), "--cache", str(tmp_path / "v3"), "--eco-cache", str(tmp_path / "eco"),
             "--passes", "1", "--workers", "0", "--device", "cpu", "--out", str(tmp_path / "ft")],
            records=tfe.records())
    saved = torch.load(tmp_path / "ft" / "last.pt", weights_only=False)
    assert saved["info"]["settings"]["group_readings"] == ["G"]
    back, _ = fe.load_v3(tmp_path / "ft" / "last.pt")
    assert back.grp.tolist() == [0.0, 0.0, 1.0]
    assert torch.equal(back.r_group.weight, saved["ema"]["r_group.weight"])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("group")
    cache = make_cache(root / "v3")
    argv = ["--cache", str(cache), "--passes", "1,1,1", "--pass-batches", "2", "--batch-groups", "2",
            "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8",
            "--group-readings", "F2", "--out", str(root / "r")]
    assert tf.main(argv, records=records()) == "done"
    return root, cache


def test_a_saved_run_reloads_and_scores(run):
    root, cache = run
    info = json.loads((root / "r" / "run.json").read_text())
    assert info["settings"]["group_readings"] == ["F2"]
    last = torch.load(root / "r" / "last.pt", weights_only=False)
    assert not torch.equal(last["ema"]["r_group.weight"], built(GROUP, seed=0).state_dict()["r_group.weight"])
    scorer = ss.load_run(root / "r", "cpu")                  # score_split -> load_for_scoring
    assert scorer.net.grp.tolist() == [0.0, 0.0, 1.0]
    assert torch.equal(scorer.net.r_group.weight, last["ema"]["r_group.weight"])
    net, _ = fe.load_v3(root / "r" / "last.pt")              # score_split.load_net's path
    assert torch.equal(net.r_group.weight, last["ema"]["r_group.weight"]) and net.grp.tolist() == [0.0, 0.0, 1.0]
    with pytest.raises(RuntimeError, match="r_group"):     # a loader that ignored the flag could not load it
        fl.Flagship(FAM, BASE, PRIOR, pretrained=None).load_state_dict(last["ema"])
    fc = fl.Cache(cache)
    index, spec, env = sf.read_cache(cache)
    groups = sf.recording_groups(index)
    own = sf.predict(scorer, groups, spec, env, conditions={"F": {}}, fetch=fc.raw_group)["F"]
    mixed = ss.combo(scorer, scorer, groups, fc.raw_group, "cpu")
    assert set(own) == set(mixed) and all(abs(own[k][0] - mixed[k]) < 1e-4 for k in own)
    raw = [torch.from_numpy(np.stack(x)) for x in zip(*(fc.raw_group(r) for r in [fc.rec_rows["XC6"][:4]]))]
    with torch.no_grad():
        T, logits, r = scorer(raw[0], raw[1], raw[2], raw[3])
    assert r.shape == (1, 2 * fl.K_READINGS)


def test_in_group_val_rows_from_a_pass_file(run):
    root, _ = run
    info = json.loads((root / "r" / "run.json").read_text())
    arr = np.load(root / "r" / "passes" / "p02_val.npz")
    mask = np.array(fl.group_mask(info["species"], info["settings"]["group_readings"]))
    names = list(arr["species_list"])
    assert names == info["species"]["species"]
    rows = mask[[names.index(s) for s in arr["species"]]]
    assert arr["ids"][rows].tolist() == ["XC6"]               # the one val recording of species c (F2)
