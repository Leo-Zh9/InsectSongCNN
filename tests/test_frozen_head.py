"""Frozen listener: only the temperature readout changes (every other weight and every BatchNorm buffer is
bit-identical to the naming run), the fit lowers the loss, only train recordings are read, and the result loads
through the scorer like any run."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import flagship as fl  # noqa: E402
from experiments.split_networks import frozen_head as fh  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import RECS, make_cache, records  # noqa: E402


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("frozen")
    cache = make_cache(root / "v3")
    common = ["--cache", str(cache), "--passes", "1,0,0", "--pass-batches", "2", "--batch-groups", "2",
              "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--no-val"]
    assert tf.main(common + ["--out", str(root / "naming"), "--task", "naming"], records=records()) == "done"
    assert tf.main(common + ["--out", str(root / "both")], records=records()) == "done"
    return root, cache


def test_only_the_readout_moves_and_the_fit_helps(runs, monkeypatch):
    root, cache = runs
    monkeypatch.setattr(fh, "STEPS", 300)
    fh.main(["--run", str(root / "naming"), "--out", str(root / "frozen"), "--cache", str(cache),
             "--device", "cpu"], records=records())
    a = torch.load(root / "naming" / "last.pt", weights_only=False)
    b = torch.load(root / "frozen" / "last.pt", weights_only=False)
    for part in ("model", "ema"):
        assert set(a[part]) == set(b[part])
        moved = {k for k in a[part] if not torch.equal(a[part][k], b[part][k])}
        assert moved <= set(fh.READOUT), (part, moved - set(fh.READOUT))   # trunk, naming head, BN buffers fixed
        assert not torch.equal(a[part]["r.weight"], b[part]["r.weight"])
    log = json.loads((root / "frozen" / "fit.json").read_text())
    assert log[-1]["loss"] < log[0]["loss"]
    run = json.loads((root / "frozen" / "run.json").read_text())
    n_train = sum(v[0] == "train" for v in RECS.values())
    assert run["frozen"]["recordings"] == n_train                 # val is never read
    scorer = fl.load_for_scoring(root / "frozen" / "last.pt", "cpu", cache=cache)
    assert torch.equal(scorer.net.r.weight.detach(), b["ema"]["r.weight"])


def test_refuses_a_run_that_trained_temperature(runs):
    root, cache = runs
    with pytest.raises(SystemExit, match="naming-only"):
        fh.main(["--run", str(root / "both"), "--out", str(root / "x"), "--cache", str(cache), "--device", "cpu"],
                records=records())
