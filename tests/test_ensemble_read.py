"""Synthetic checks for experiments/ensembles/ensemble_read.py: an ensemble of one member equals that member, alignment
by recording id survives a shuffled row order, and members that disagree on recordings or labels are refused."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.ensembles import ensemble_read as er  # noqa: E402
from model.train_flagship import correct  # noqa: E402


def member(seed, n=12, s=5):
    rng = np.random.default_rng(seed)
    names = np.array([f"sp{i}" for i in range(s)])
    lab = np.random.default_rng(99)
    return {"ids": np.array([f"XC{i:03d}" for i in range(n)]), "species": names[lab.integers(0, s, n)],
            "person": np.array([f"p{i % 3}" for i in range(n)]), "y": lab.normal(22, 4, n),
            "T": rng.normal(22, 4, n), "logits": rng.normal(0, 2, (n, s)).astype(np.float32),
            "log_prior": np.log(np.full(s, 1 / s) * (1 + 0.1 * np.arange(s)) / np.mean(1 + 0.1 * np.arange(s))),
            "species_list": names}


def shuffled(arr, seed=7):
    order = np.random.default_rng(seed).permutation(len(arr["ids"]))
    return {k: (v[order] if k not in ("species_list", "log_prior") else v) for k, v in arr.items()}


def test_one_member_equals_member():
    a = member(1)
    e = er.ensemble([a])
    assert np.allclose(e["T"], a["T"])
    assert np.allclose(er.posterior(e), er.posterior(a))
    assert np.array_equal(correct(e), correct(a))
    assert np.array_equal(e["ids"], a["ids"]) and np.array_equal(e["species"], a["species"])


def test_alignment_survives_shuffled_rows():
    a, b = member(1), member(2)
    e = er.ensemble([a, b])
    e_shuf = er.ensemble([a, shuffled(b)])
    assert np.allclose(e["T"], e_shuf["T"])
    assert np.allclose(e["logits"], e_shuf["logits"])
    assert np.allclose(e["T"], (a["T"] + b["T"]) / 2)
    assert np.allclose(np.exp(e["logits"]), (er.posterior(a) + er.posterior(b)) / 2)
    # a shuffled first member sets the order; realigned to a's ids it is the same ensemble
    e_first = er.align(er.ensemble([shuffled(a, 3), b]), a["ids"])
    assert np.allclose(e_first["T"], e["T"]) and np.array_equal(e_first["species"], e["species"])


def test_members_must_agree():
    a, b = member(1), member(2)
    missing = {k: (v[1:] if k not in ("species_list", "log_prior") else v) for k, v in b.items()}
    with pytest.raises(ValueError):
        er.ensemble([a, missing])
    wrong = dict(b, y=b["y"] + 1)
    with pytest.raises(ValueError):
        er.ensemble([a, wrong])
