"""The trainer's --task switch: the default loss is v3's, naming-only and temperature-only switch one task's loss
off in every stage, and a run of each goes through all three stages (the instability watch reads its L1 at every
stage 2-3 pass end) on the small synthetic cache of test_flagship."""
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import flagship as fl  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import BASE, FAM, PRIOR, make_cache, records  # noqa: E402

TIMING = ("ms_per_window", "val_s")


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory):
    return make_cache(tmp_path_factory.mktemp("v3"))


def test_losses_per_task():
    torch.manual_seed(0)
    m = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    out = {"logits": torch.randn(3, 3, requires_grad=True), "r": torch.randn(3, fl.K_READINGS, requires_grad=True)}
    sp, y = torch.tensor([0, 2, 1]), torch.tensor([22.0, 30.0, 14.0])
    ce = F.cross_entropy(out["logits"] + m.log_prior, sp, label_smoothing=tf.SMOOTH)
    t_true = m.temperature(F.one_hot(sp, 3).float(), out["r"])
    adj = (m.adjustment(sp, out["r"]) - (y - m.A0[sp])).abs().mean()
    for stage in (1, 2, 3):
        a, pa = tf.stage_loss(m, out, stage, y, sp)
        b, pb = tf.stage_loss(m, out, stage, y, sp, "both")
        assert torch.equal(a, b) and set(pa) == set(pb)               # default = v3
        n, pn = tf.stage_loss(m, out, stage, y, sp, "naming")
        assert torch.allclose(n, ce) and set(pn) == {"loss", "ce"}
        t, pt = tf.stage_loss(m, out, stage, y, sp, "temperature")
        assert torch.allclose(t, (t_true - y).abs().mean() + tf.ADJ_W * adj + tf.PEN * m.penalty())
        logits_grad, = torch.autograd.grad(t, out["logits"], allow_unused=True)
        assert logits_grad is None                                    # naming gets no gradient
        assert "temp_l1" in pt and not pt["ce"].requires_grad


def run(cache_root, out, task, records_=None):
    argv = ["--cache", str(cache_root), "--passes", "1,1,1", "--pass-batches", "2", "--batch-groups", "2",
            "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--out", str(out)]
    if task:
        argv += ["--task", task]
    status = tf.main(argv, records=records_ or records())
    hist = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]
    return status, hist, json.loads((out / "run.json").read_text())


def strip(h):
    return {k: v for k, v in h.items() if k not in TIMING}


def test_each_task_runs_all_three_stages(tmp_path, cache_root):
    s0, h0, r0 = run(cache_root, tmp_path / "both", None)
    sn, hn, rn = run(cache_root, tmp_path / "naming", "naming")
    st, ht, rt = run(cache_root, tmp_path / "temp", "temperature")
    assert s0 == sn == st == "done"
    assert [(h["stage"], h["pass"]) for h in hn] == [(h["stage"], h["pass"]) for h in h0] == \
        [(h["stage"], h["pass"]) for h in ht] == [(1, 0), (2, 0), (3, 0)]
    assert "task" not in r0["settings"] and rn["settings"]["task"] == "naming"
    assert rt["settings"]["task"] == "temperature"
    assert all("temp_l1" not in h for h in hn) and all("temp_l1" in h for h in ht)
    # stage 1 is the same computation for v3 and naming-only: same seed, same draws, same loss
    assert strip(hn[0]) == strip(h0[0])
    assert strip(ht[0]) != strip(h0[0])


def test_task_refuses_twins(tmp_path, cache_root):
    with pytest.raises(SystemExit):
        tf.main(["--cache", str(cache_root), "--out", str(tmp_path / "x"), "--task", "naming", "--pairs", "1",
                 "--device", "cpu"], records=records())
