"""ECO fine-tune: the masked loss, the two-cache view (rows, parts, v3 standardisation), the species prior
surviving the v3 load and a checkpoint round-trip, and matched steps between treatment and control."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import finetune_eco as fe  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import train_flagship as tf  # noqa: E402

FAM, BASE, PRIOR = [0, 0, 1], [21.0, 17.0, 27.0], [0.5, 0.25, 0.25]
SPECIES = ["a", "b", "c"]
V3 = {"XC1": ("train", 5, "a"), "XC2": ("train", 3, "b"), "XC3": ("train", 4, "c"), "XC4": ("val", 2, "a")}
ECO = {"ECO1": ("train", 4, "c"), "ECO2": ("train", 2, "c"), "ECO3": ("val", 3, "b")}


def make_cache(root, recs, norm, seed):
    root.mkdir(parents=True, exist_ok=True)
    n = sum(v[1] for v in recs.values())
    rng = np.random.default_rng(seed)
    spec = np.lib.format.open_memmap(root / "spec.npy", "w+", np.float16, (n, 2, fl.N_BINS, fl.SPEC_T))
    env = np.lib.format.open_memmap(root / "env.npy", "w+", np.float16, (n, 8, fl.ENV_T))
    rows, i = [], 0
    for k, (part, nw, _) in recs.items():
        for pos in range(nw):
            spec[i] = rng.normal(5, 6, (2, fl.N_BINS, fl.SPEC_T)).astype(np.float16)
            env[i] = rng.normal(3, 4, (8, fl.ENV_T)).astype(np.float16)
            rows.append((i, k, part, pos, 0, i, nw, 96000))
            i += 1
    spec.flush()
    env.flush()
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "recording_id", "part", "pos", "shard", "idx", "n_win", "native_sr"])
        w.writerows(rows)
    m, s = norm
    (root / "meta.json").write_text(json.dumps({"n": n, "norm": {"spec_mean": [m, m], "spec_std": [s, s],
                                                                 "env_mean": [m] * 8, "env_std": [s] * 8}}))
    return root


def records():
    out = {}
    for k, (part, _, sp) in {**V3, **ECO}.items():
        y = float("nan") if k == "ECO1" else 20.0 + len(k)
        out[k] = {"recording_id": k, "species": sp, "family": "F", "person": "p" + k, "y": y}
        if k in ECO:
            out[k]["eco_part"] = "train" if part == "train" else "test"
    return out


def fake_v3(path):
    torch.manual_seed(0)
    net = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    info = {"species": {"species": SPECIES, "fam_of_species": FAM, "base": BASE, "families": ["F", "G"]},
            "prior": PRIOR, "fingerprints": {"meta_sha": "x", "index_sha": "y"}, "settings": {}}
    torch.save({"model": net.state_dict(), "ema": net.state_dict(), "info": info}, path)
    return path


def test_masked_loss_equals_stage_loss_when_all_labelled_and_ignores_missing():
    torch.manual_seed(0)
    m = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    out = {"logits": torch.randn(4, 3), "r": torch.randn(4, fl.K_READINGS)}
    sp = torch.tensor([0, 1, 2, 0])
    y = torch.tensor([20.0, 18.0, 30.0, 22.0])
    full, _ = tf.stage_loss(m, out, 3, y, sp)
    mine, _ = fe.masked_stage_loss(m, out, y, sp)
    assert torch.allclose(full, mine)
    y2 = y.clone()
    y2[[1, 3]] = float("nan")
    lab = torch.tensor([True, False, True, False])
    part, parts = fe.masked_stage_loss(m, out, y2, sp)
    ce = torch.nn.functional.cross_entropy(out["logits"] + m.log_prior, sp, label_smoothing=tf.SMOOTH)
    sub = {"logits": out["logits"][lab], "r": out["r"][lab]}
    sub_loss, sub_parts = tf.stage_loss(m, sub, 3, y[lab], sp[lab])
    want = sub_parts["temp_l1"] + sub_parts["temp_true_l1"] + tf.ADJ_W * sub_parts["adj_l1"] + ce + tf.PEN * m.penalty()
    assert torch.isfinite(part) and torch.allclose(part, want)
    none, nparts = fe.masked_stage_loss(m, out, torch.full((4,), float("nan")), sp)
    assert torch.allclose(none, tf.CE_W[3] * ce + tf.PEN * m.penalty()) and "temp_l1" not in nparts


def test_joint_rows_parts_and_v3_standardisation(tmp_path):
    a = fl.Cache(make_cache(tmp_path / "v3", V3, (5.0, 6.0), 0))
    b = fl.Cache(make_cache(tmp_path / "eco", ECO, (50.0, 60.0), 1))
    j = fe.Joint(a, b)
    assert j.n == a.n + b.n
    assert j.recordings("train") == sorted(["XC1", "XC2", "XC3", "ECO1", "ECO2"])
    assert j.recordings("val") == ["XC4"] and j.recordings("eco_test") == ["ECO3"]
    rows = j.rec_rows["ECO1"]
    assert rows[0] == a.n + b.rec_rows["ECO1"][0]
    got, want = j.raw_group(rows), b.raw_group(b.rec_rows["ECO1"])
    assert all(np.array_equal(x, y) for x, y in zip(got, want))
    spec = fl.Groups(j)[(rows, 0, False)][0]
    raw = want[0][:len(rows), :, :, fl.CENTRE:fl.CENTRE + fl.SPEC_CROP]
    assert np.allclose(spec[:len(rows)].numpy(), (raw - 5.0) / 6.0, atol=1e-4)   # v3's statistics, not ECO's
    assert fe.Joint(a, b, with_eco=False).recordings("train") == ["XC1", "XC2", "XC3"]


def test_prior_survives_load_and_round_trip_and_steps_match(tmp_path):
    make_cache(tmp_path / "v3", V3, (5.0, 6.0), 0)
    make_cache(tmp_path / "eco", ECO, (5.0, 6.0), 1)
    ck = fake_v3(tmp_path / "v3.pt")
    want = np.log(np.array([1, 1, 3]) / 5.0)        # combined train: a, b, c, c, c
    net, _ = fe.load_v3(ck, prior=np.exp(want))
    assert np.allclose(net.log_prior.numpy(), want, atol=1e-6)
    common = ["--v3", str(ck), "--cache", str(tmp_path / "v3"), "--eco-cache", str(tmp_path / "eco"),
              "--passes", "1", "--workers", "0", "--device", "cpu"]
    fe.main(["--out", str(tmp_path / "eco_run"), *common], records=records())
    fe.main(["--out", str(tmp_path / "ctrl_run"), "--control", *common], records=records())
    saved = torch.load(tmp_path / "eco_run" / "last.pt", weights_only=False)
    assert np.allclose(saved["ema"]["log_prior"].numpy(), want, atol=1e-6)
    assert np.allclose(saved["model"]["log_prior"].numpy(), want, atol=1e-6)
    back, _ = fe.load_v3(tmp_path / "eco_run" / "last.pt")
    assert np.allclose(back.log_prior.numpy(), want, atol=1e-6)
    ctrl = torch.load(tmp_path / "ctrl_run" / "last.pt", weights_only=False)
    assert np.allclose(ctrl["ema"]["log_prior"].numpy(), np.log(PRIOR), atol=1e-6)
    hist = {r: [json.loads(x) for x in (tmp_path / r / "history.jsonl").read_text().splitlines()]
            for r in ("eco_run", "ctrl_run")}
    assert hist["eco_run"][0]["batches"] == hist["ctrl_run"][0]["batches"] == math.ceil(18 / (fl.W * tf.BATCH_GROUPS))
    assert saved["info"]["train_labelled"] == 4 and ctrl["info"]["train_labelled"] == 3
