"""chirp_thermometer.network: the network of release v1 away from the training code.

Every parameter and buffer holds seeded random values (attention scores, BatchNorm statistics and the prior
included), and the groups vary in mask, cont and length, so a wrong axis or stitch changes the output. One window
sits at the train mean, nearly constant in time: there the floors under the time std and the autocorrelation
carry the output, so a wrong floor moves it past the tolerance.
Two anchors: the outputs recorded in package_reference.json, always; model.flagship on the same state and inputs,
while model/flagship.py is the file chirp_thermometer/sources.json names (skipped with a message once it differs:
the released weights fit the recorded file, and the package does not follow later edits).

    uv run --offline python -I tests/test_package_network.py --record     # rewrites the "network" reference
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chirp_thermometer import frontend as fe, network as nw  # noqa: E402

PACKAGE = ROOT / "chirp_thermometer"
REFERENCE = Path(__file__).with_name("package_reference.json")
S, FAMILIES, GROUPS = 7, 3, 3
MASK = [[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]
CONT = [[0, 1, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]]


def random_state(seed=0):
    """A state dict of the package's network with every tensor random: weights scaled by fan-in, norm weights and
    running variances in 0.5 to 1.5, a prior that sums to 1, families drawn per species."""
    rng = np.random.default_rng(seed)
    state = {}
    for name, t in nw.Flagship(S, FAMILIES).state_dict().items():
        shape = tuple(t.shape)
        if name.endswith("num_batches_tracked"):
            v = np.asarray(rng.integers(1, 100))
        elif name == "fam":
            v = rng.integers(0, FAMILIES, shape)
            v[:FAMILIES] = np.arange(FAMILIES)
        elif name == "log_prior":
            v = np.log(rng.dirichlet(np.ones(S)))
        elif name in ("A", "A0"):
            v = 20 + 3 * rng.standard_normal(shape)
        elif len(shape) >= 2:
            v = rng.standard_normal(shape) / np.sqrt(np.prod(shape[1:]))
        elif name.endswith(("running_var", ".weight")):
            v = rng.uniform(0.5, 1.5, shape)
        else:
            v = 0.1 * rng.standard_normal(shape)
        state[name] = torch.as_tensor(v, dtype=t.dtype).reshape(shape)
    return state


def inputs(seed=1):
    """Raw windows as a cache row holds them, GROUPS groups: one full, one of two windows, one of one. The last
    group's window is the train mean plus faint noise."""
    rng = np.random.default_rng(seed)
    spec = (10 * rng.standard_normal((GROUPS, nw.W, 2, nw.N_BINS, nw.SPEC_T))).astype(np.float32)
    env = (10 * rng.standard_normal((GROUPS, nw.W, 8, nw.ENV_T))).astype(np.float32)
    mask, cont = np.array(MASK, bool), np.array(CONT, bool)
    spec[~mask], env[~mask] = 0.0, 0.0
    norm = {"spec_mean": [1.5, -20.0], "spec_std": [9.0, 11.0], "env_mean": rng.standard_normal(8).tolist(),
            "env_std": rng.uniform(5, 15, 8).tolist()}
    flat = np.random.default_rng(seed + 100)
    spec[2, 0] = np.array(norm["spec_mean"], np.float32)[:, None, None] + 0.01 * flat.standard_normal(spec[2, 0].shape)
    env[2, 0] = np.array(norm["env_mean"], np.float32)[:, None] + 0.01 * flat.standard_normal(env[2, 0].shape)
    return spec, env, mask, cont, norm


def outputs():
    spec, env, mask, cont, norm = inputs()
    net = nw.Flagship.from_state(random_state())
    logits, r = nw.read_groups(net, norm, spec, env, mask, cont)
    p = nw.softmax(logits.mean(0) + net.log_prior.numpy())
    return logits, r, nw.temperature(p, net.A.numpy(), net.slope().numpy(), r)


def source_unchanged(path):
    recorded = json.loads((PACKAGE / "sources.json").read_text())[path]
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == recorded


def test_package_imports_no_training_code():
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not [n for n in names if n.split(".")[0] in ("model", "data", "experiments", "tools")], path.name


def test_outputs_match_the_recorded_reference():
    ref = json.loads(REFERENCE.read_text())["network"]
    logits, r, t = outputs()
    np.testing.assert_allclose(logits, np.array(ref["logits"]), rtol=0, atol=1e-4)
    np.testing.assert_allclose(r, np.array(ref["r"]), rtol=0, atol=1e-4)
    np.testing.assert_allclose(t, np.array(ref["temperature"]), rtol=0, atol=2e-4)


def test_floors_under_the_time_std_and_the_autocorrelation():
    mean, std = nw._time_stats(torch.full((1, 2, 9), 0.25))
    assert torch.equal(mean, torch.full((1, 2), 0.25))
    np.testing.assert_allclose(std.numpy(), np.sqrt(1e-5), rtol=1e-6)
    h = 1e-3 * torch.tensor([1.0, -1.0] * 8).reshape(1, 1, 16)       # power 1e-6 a step: the floor halves the ratio
    ac = nw.run_autocorr(h, torch.tensor([16]), lags=2)[0, 0].numpy()
    np.testing.assert_allclose(ac, [-0.5, 0.5], atol=1e-3)


def test_outputs_depend_on_mask_cont_and_the_random_statistics():
    spec, env, mask, cont, norm = inputs()
    net = nw.Flagship.from_state(random_state())
    base, _ = nw.read_groups(net, norm, spec, env, mask, cont)
    no_cont, _ = nw.read_groups(net, norm, spec, env, mask, np.zeros_like(cont))
    assert np.abs(base - no_cont)[0].max() > 1e-3 and np.abs(base - no_cont)[2].max() < 1e-5
    state = random_state()
    for key in ("pools.0.score.weight", "resnet.bn1.running_mean", "rhythm.net.1.running_var"):
        changed = dict(state, **{key: state[key] * 1.5 + 0.1})
        other, _ = nw.read_groups(nw.Flagship.from_state(changed), norm, spec, env, mask, cont)
        assert np.abs(base - other).max() > 1e-4, key


def test_groups_read_alone_or_together_agree():
    spec, env, mask, cont, norm = inputs()
    net = nw.Flagship.from_state(random_state())
    whole = nw.read_groups(net, norm, spec, env, mask, cont)
    for g in range(GROUPS):
        one = nw.read_groups(net, norm, spec[g:g + 1], env[g:g + 1], mask[g:g + 1], cont[g:g + 1])
        for a, b in zip(whole, one):
            np.testing.assert_allclose(a[g:g + 1], b, rtol=1e-5, atol=1e-5)


def test_padded_windows_do_not_reach_the_output():
    spec, env, mask, cont, norm = inputs()
    net = nw.Flagship.from_state(random_state())
    base = nw.read_groups(net, norm, spec, env, mask, cont)
    spec2, env2 = spec.copy(), env.copy()
    spec2[~mask], env2[~mask] = 7.0, -3.0
    for a, b in zip(base, nw.read_groups(net, norm, spec2, env2, mask, cont)):
        assert np.array_equal(a, b)


def test_nnpack_is_off_inside_a_read_and_back_after_it():
    spec, env, mask, cont, norm = inputs()
    net = nw.Flagship.from_state(random_state())
    during = []
    net.register_forward_pre_hook(lambda *_: during.append(torch._C._get_nnpack_enabled()))
    for before in (True, False):
        with torch.backends.nnpack.flags(enabled=before):
            nw.read_groups(net, norm, spec[2:], env[2:], mask[2:], cont[2:])
            assert torch._C._get_nnpack_enabled() is before
    assert during == [False, False]


def test_standardise_centres_scales_and_zeroes_padded_windows():
    spec, env, mask, cont, norm = inputs()
    s, e = nw.standardise(*(torch.from_numpy(x) for x in (spec, env, mask)), norm)
    assert s.shape[-1] == nw.SPEC_CROP and not s[~torch.from_numpy(mask)].any()
    assert not e[~torch.from_numpy(mask)].any()
    mean, std = np.asarray(norm["spec_mean"], np.float32), np.asarray(norm["spec_std"], np.float32)
    crop = spec[0, 0, :, :, nw.CENTRE:nw.CENTRE + nw.SPEC_CROP]
    assert np.allclose(s[0, 0].numpy(), (crop - mean[:, None, None]) / std[:, None, None], atol=1e-6)
    mean, std = np.asarray(norm["env_mean"], np.float32), np.asarray(norm["env_std"], np.float32)
    assert np.allclose(e[0, 0].numpy(), (env[0, 0] - mean[:, None]) / std[:, None], atol=1e-6)


def test_from_state_refuses_a_missing_or_extra_key():
    state = random_state()
    with pytest.raises(RuntimeError):
        nw.Flagship.from_state({k: v for k, v in state.items() if k != "r.bias"})
    with pytest.raises(RuntimeError):
        nw.Flagship.from_state(dict(state, extra=torch.zeros(1)))
    assert not any(p.requires_grad for p in nw.Flagship.from_state(state).parameters())


def tiny_release(folder):
    """A release folder of two naming members and two temperature seeds with random states."""
    names = {"n0": 10, "n1": 11, "t0": 12, "t1": 13}
    for name, seed in names.items():
        state = random_state(seed)
        state["fam"] = random_state(0)["fam"]
        torch.save(state, folder / f"{name}.pt")
    (folder / "species.json").write_text(json.dumps({"species": [f"s{i}" for i in range(S)],
                                                     "family": ["f"] * S}))
    (folder / "norm.json").write_text(json.dumps(inputs()[4]))
    (folder / "frontend.json").write_text(json.dumps(fe.settings()))
    write_manifest(folder)


def write_manifest(folder, leave_out=(), **more):
    files = {p.name: nw.sha256_file(p) for p in sorted(folder.iterdir())
             if p.name != "manifest.json" and p.name not in leave_out}
    (folder / "manifest.json").write_text(json.dumps({"naming": ["n0", "n1"], "temperature": ["t0", "t1"],
                                                      "files": files, **more}))


def test_release_read_is_the_read_on_record(tmp_path):
    """Member logits averaged over groups, each member's own prior, the mean of the members' probabilities; each
    seed's temperature per group with those probabilities, averaged over groups, then over seeds."""
    tiny_release(tmp_path)
    rel = nw.Release(tmp_path)
    spec, env, mask, cont, norm = inputs()
    out = rel.read(spec, env, mask, cont)
    p = []
    for name in ("n0", "n1"):
        net = rel.nets[name]
        logits, _ = nw.read_groups(net, norm, spec, env, mask, cont)
        z = logits.astype(np.float64).mean(0) + net.log_prior.numpy()
        p.append(np.exp(z) / np.exp(z).sum())
    p = np.mean(p, axis=0)
    np.testing.assert_allclose(out["probabilities"], p, rtol=1e-12)
    assert abs(out["probabilities"].sum() - 1) < 1e-12
    by_group = [np.mean([nw.softmax(out["logits"][n][g] + rel.nets[n].log_prior.numpy()) for n in ("n0", "n1")], 0)
                for g in range(GROUPS)]
    assert np.abs(np.mean(by_group, 0) - p).max() > 1e-5          # the recording's posterior, not the groups'
    seeds = []
    for name in ("t0", "t1"):
        net = rel.nets[name]
        _, r = nw.read_groups(net, norm, spec, env, mask, cont)
        slope = net.Bfam.numpy()[net.fam.numpy()] + net.Boff.numpy()
        seeds.append(np.mean([p @ net.A.numpy() + ((p @ slope) * r[g]).sum() for g in range(GROUPS)]))
        assert abs(out["seed_temperature"][name] - seeds[-1]) < 1e-9
    assert abs(out["temperature"] - np.mean(seeds)) < 1e-9 and abs(seeds[0] - seeds[1]) > 1e-3


def test_release_refuses_a_file_the_manifest_does_not_name(tmp_path):
    tiny_release(tmp_path)
    norm = json.loads((tmp_path / "norm.json").read_text())
    norm["spec_std"][0] += 0.5
    (tmp_path / "norm.json").write_text(json.dumps(norm))
    with pytest.raises(ValueError, match="norm.json differs"):
        nw.Release(tmp_path)
    nw.Release(tmp_path, verify=False)
    for name in ("norm.json", "species.json", "frontend.json", "n1.pt", "t0.pt"):
        write_manifest(tmp_path, leave_out=(name,))
        with pytest.raises(ValueError, match=f"does not list {name}"):
            nw.Release(tmp_path)
    write_manifest(tmp_path)
    nw.Release(tmp_path)


def test_release_refuses_other_front_end_settings(tmp_path):
    tiny_release(tmp_path)
    (tmp_path / "frontend.json").write_text(json.dumps(dict(fe.settings(), H=128)))
    write_manifest(tmp_path)
    for verify in (True, False):
        with pytest.raises(ValueError, match="front-end settings"):
            nw.Release(tmp_path, verify=verify)


def test_same_keys_and_outputs_as_the_training_network():
    if not source_unchanged("model/flagship.py"):
        pytest.skip("model/flagship.py differs from the file the package repeats; the recorded reference holds")
    from model import flagship as fl
    state = random_state()
    live = fl.Flagship(state["fam"].tolist(), state["A0"].tolist(), np.exp(state["log_prior"].numpy()).tolist(),
                       pretrained=None)
    assert list(live.state_dict()) == list(state)
    assert {k: tuple(v.shape) for k, v in live.state_dict().items()} == {k: tuple(v.shape) for k, v in state.items()}
    live.load_state_dict(state)
    spec, env, mask, cont, norm = inputs()
    scorer = fl.Scorer(live, [f"s{i}" for i in range(S)], *(norm[k] for k in ("spec_mean", "spec_std", "env_mean",
                                                                            "env_std"))).eval()
    with torch.no_grad(), torch.backends.nnpack.flags(enabled=False):
        t_live, with_prior, r_live = scorer(*(torch.from_numpy(x) for x in (spec, env, mask, cont)))
    net = nw.Flagship.from_state(state)
    logits, r = nw.read_groups(net, norm, spec, env, mask, cont)
    assert np.abs(logits + state["log_prior"].numpy() - with_prior.numpy()).max() <= 1e-6
    assert np.array_equal(r, r_live.numpy())
    own = np.array([nw.temperature(nw.softmax(lg + state["log_prior"].numpy()), net.A.numpy(), net.slope().numpy(),
                                   rr[None])[0] for lg, rr in zip(logits, r)])
    assert np.abs(own - t_live.numpy()).max() <= 1e-4
    for name in ("W", "N_BINS", "SPEC_T", "ENV_T", "SPEC_CROP", "ENV_CROP", "CENTRE", "RHYTHM_CH", "ULTRA_CH",
                 "K_READINGS", "SOUND_D", "RHYTHM_D"):
        assert getattr(nw, name) == getattr(fl, name), name
    assert nw.env_offset(nw.CENTRE) == fl.env_offset(fl.CENTRE)


if __name__ == "__main__" and "--record" in sys.argv:
    logits, r, t = outputs()
    ref = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
    ref["network"] = {"logits": logits.tolist(), "r": r.tolist(), "temperature": t.tolist()}
    REFERENCE.write_text(json.dumps(ref, indent=1) + "\n")
    print("recorded", REFERENCE.name)
