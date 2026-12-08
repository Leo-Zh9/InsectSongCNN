"""Naming-only training on v3's cache plus ECO-train (train_flagship --task naming --eco-cache): v3's species list
from fold-1 train only, the prior over the combined train, ECO-test kept out, refused for other tasks and for
species outside the list, and loadable by score_split.load_run."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import score_split as ss  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_finetune_eco import ECO, V3, make_cache, records  # noqa: E402


def caches(tmp_path):
    return (make_cache(tmp_path / "v3", V3, (5.0, 6.0), 0), make_cache(tmp_path / "eco", ECO, (5.0, 6.0), 1))


def argv(tmp_path, v3, eco, out="run", task="naming"):
    return ["--cache", str(v3), "--eco-cache", str(eco), "--task", task, "--passes", "1,1,1", "--pass-batches", "2",
            "--batch-groups", "2", "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8",
            "--no-val", "--out", str(tmp_path / out)]


def test_naming_run_on_combined_train(tmp_path):
    v3, eco = caches(tmp_path)
    assert tf.main(argv(tmp_path, v3, eco), records=records()) == "done"
    info = json.loads((tmp_path / "run" / "run.json").read_text())
    assert info["species"]["species"] == ["a", "b", "c"]            # fold-1 train's list
    assert info["train_recordings"] == 5                            # XC1-3 + ECO1-2; ECO3 (ECO-test) and XC4 out
    assert np.allclose(info["prior"], np.array([1, 1, 3]) / 5)      # combined train: a, b, c, c, c
    assert info["settings"]["task"] == "naming" and info["settings"]["eco"] is True
    assert info["eco_cache"] == str(Path(eco).resolve()) and "eco_index_sha" in info["fingerprints"]
    saved = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    assert np.allclose(saved["ema"]["log_prior"].numpy(), np.log(np.array([1, 1, 3]) / 5), atol=1e-6)
    scorer = ss.load_run(tmp_path / "run", "cpu")                    # BatchNorm on the combined train mix
    assert scorer.species == ["a", "b", "c"]


def test_eco_cache_refused_outside_naming(tmp_path):
    v3, eco = caches(tmp_path)
    for task in ("both", "temperature"):
        with pytest.raises(SystemExit):
            tf.main(argv(tmp_path, v3, eco, out=task, task=task), records=records())


def test_eco_species_outside_the_list_refused(tmp_path):
    v3, eco = caches(tmp_path)
    recs = records()
    recs["ECO1"]["species"] = "d"
    with pytest.raises(SystemExit, match="outside fold-1 train"):
        tf.main(argv(tmp_path, v3, eco), records=recs)
