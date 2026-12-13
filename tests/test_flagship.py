"""Flagship CNN v3: branches, the ImageNet load, rhythm autocorrelation and stitching, aligned crops, band
availability, the temperature formula, the ultrasound wall, per-stage losses, a tiny overfit, checkpoint-resume
and the scoring loader, all on a small synthetic cache."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import flagship as fl  # noqa: E402
from model import train_flagship as tf  # noqa: E402

# recording -> (part, song windows, species, family, temperature, native rate, stored-window gap after pos)
RECS = {"XC1": ("train", 6, "a", "F1", 20.0, 44100, 2), "XC2": ("train", 3, "a", "F1", 24.0, 96000, None),
        "XC3": ("train", 1, "b", "F1", 15.0, 192000, None), "XC4": ("train", 5, "c", "F2", 28.0, 48000, 0),
        "XC5": ("val", 2, "a", "F1", 22.0, 44100, None), "XC6": ("val", 4, "c", "F2", 26.0, 96000, None)}
FAM, BASE, PRIOR = [0, 0, 1], [21.0, 17.0, 27.0], [0.5, 0.25, 0.25]


def records():
    return {k: {"recording_id": k, "y": v[4], "species": v[2], "family": v[3], "genus": "G", "person": "p",
                "group": k} for k, v in RECS.items()}


def make_cache(root):
    root.mkdir(parents=True, exist_ok=True)
    n = sum(v[1] for v in RECS.values())
    rng = np.random.default_rng(0)
    spec = np.lib.format.open_memmap(root / "spec.npy", "w+", np.float16, (n, 2, fl.N_BINS, fl.SPEC_T))
    env = np.lib.format.open_memmap(root / "env.npy", "w+", np.float16, (n, 8, fl.ENV_T))
    rows, i, idx = [], 0, 0
    for k, (part, nw, _, _, _, sr, gap) in RECS.items():
        for pos in range(nw):
            spec[i] = rng.normal(5, 6, (2, fl.N_BINS, fl.SPEC_T)).astype(np.float16)
            env[i] = rng.normal(3, 4, (8, fl.ENV_T)).astype(np.float16)
            rows.append((i, k, part, pos, 0, idx, nw, sr))
            idx += 1 + (gap == pos)                 # a low-song window between pos and pos + 1
            i += 1
        idx += 1
    spec.flush()
    env.flush()
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "recording_id", "part", "pos", "shard", "idx", "n_win", "native_sr"])
        w.writerows(rows)
    meta = {"n": n, "norm": {"spec_mean": [5.0, 5.0], "spec_std": [6.0, 6.0],
                             "env_mean": [3.0] * 8, "env_std": [4.0] * 8}}
    (root / "meta.json").write_text(json.dumps(meta))
    return root


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return fl.Cache(make_cache(tmp_path_factory.mktemp("v3")))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return fl.Flagship(FAM, BASE, PRIOR, pretrained=None)


def batch(cache, groups, train=False, seed=0):
    ds = fl.Groups(cache)
    return [torch.stack(x) for x in zip(*(ds[(g, seed + j, train)] for j, g in enumerate(groups)))]


# ---------- shapes and masking ----------

def test_shapes_group_of_4_and_of_1(model, cache):
    rows = cache.rec_rows
    spec, env, mask, cont, eo, off = batch(cache, [rows["XC1"][:4], rows["XC3"]])
    assert spec.shape == (2, 4, 2, 129, 410) and env.shape == (2, 4, 8, 10_000)
    assert mask.tolist() == [[True] * 4, [True, False, False, False]]
    assert cont.tolist() == [[False, True, True, False], [False] * 4]       # XC1 has a gap after pos 2
    model.eval()
    with torch.no_grad():
        flat = mask.reshape(-1)
        sv, ev = spec.flatten(0, 1)[flat], env.flatten(0, 1)[flat]
        assert model.sound(sv).shape == (5, 2048)
        traces = model.rhythm.net(ev[:, list(fl.RHYTHM_CH)])
        assert traces.shape == (5, 16, 5000)                                 # 1 ms steps
        rhythm = model.rhythm(ev[:, list(fl.RHYTHM_CH)], mask, cont, eo)
        assert rhythm.shape == (5, 16 * 140 + 140 + 16)
        # windows 0-2 of XC1 share one run's features; window 3 starts a new run
        assert torch.equal(rhythm[0, :fl.RUN_D], rhythm[2, :fl.RUN_D])
        assert not torch.allclose(rhythm[2, :fl.RUN_D], rhythm[3, :fl.RUN_D])
        out = model(spec, env, mask, cont, eo)
        assert out["logits"].shape == (2, 3) and out["r"].shape == (2, 16) and out["h"].shape == (2, 512)
        assert model.Bfam.shape == (2, 16) and model.Boff.shape == (3, 16)
        spec2, env2 = spec.clone(), env.clone()                              # junk in padded windows
        spec2[1, 1:] = torch.randn_like(spec2[1, 1:]) * 50
        env2[1, 1:] = torch.randn_like(env2[1, 1:]) * 50
        out2 = model(spec2, env2, mask, cont, eo)
        alone = model(spec[1:], env[1:], mask[1:], cont[1:], eo[1:])
    for k in ("logits", "r", "h"):
        assert torch.allclose(out[k], out2[k], atol=1e-5)
        assert torch.allclose(out[k][1:], alone[k], atol=1e-4)
    model.train()


# ---------- ImageNet weights ----------

def test_resnet_loads_imagenet_with_every_key():
    if not fl.PRETRAINED.exists():
        pytest.skip("pretrained weights not downloaded")
    sd = torch.load(fl.PRETRAINED, map_location="cpu", weights_only=True)
    net = fl.ResNet18(2)
    dropped = fl.load_imagenet(net)
    assert dropped == ["fc.bias", "fc.weight"]
    mine = {k for k in net.state_dict() if not k.endswith("num_batches_tracked")}
    assert mine == set(sd) - set(dropped)
    w = net.conv1.weight.detach()
    assert w.shape == (64, 2, 7, 7)
    assert torch.allclose(w[:, 0], 0.5 * sd["conv1.weight"].sum(1)) and torch.equal(w[:, 0], w[:, 1])
    for k in mine - {"conv1.weight"}:
        assert torch.equal(net.state_dict()[k], sd[k]), k


# ---------- rhythm ----------

def test_unbiased_autocorr_by_hand():
    # centred 0.5, 1.5, -0.5, -1.5: lag sums 5, 0.75, -2.5, -0.75 over 4, 3, 2, 1 overlaps
    want = torch.tensor([0.25 / 1.25, -1.25 / 1.25, -0.75 / 1.25, 0.0, 0.0])
    h = torch.zeros(2, 1, 9)
    h[0, 0, :4] = torch.tensor([1.0, 2.0, 0.0, -1.0])
    h[1, 0] = torch.arange(9.0)
    h[0, 0, 4:] = 99.0                                   # beyond its length: ignored
    ac = fl.run_autocorr(h, torch.tensor([4, 9]), 5)
    assert torch.allclose(ac[0, 0], want, atol=1e-5)
    rel = fl.reliability(torch.tensor([1000]), fl.coarse_matrix())
    assert rel.shape == (1, 140) and math.isclose(rel[0, 9].item(), math.log1p(990 / 10), rel_tol=1e-6)


def pulses(rate_hz, n=4760, sigma=1.5):
    t = np.arange(n, dtype=np.float64)
    centres = np.arange(0, n, 1000.0 / rate_hz)
    x = np.exp(-0.5 * ((t[:, None] - centres[None]) / sigma) ** 2).sum(1)
    return torch.tensor(x, dtype=torch.float32)[None, None]


def first_peak(a):
    """Lag of the first peak: after the curve first falls below 0, the first point above 0.5, climbed to its top."""
    a = np.asarray(a)
    i = int(np.argmax(a < 0))
    i += int(np.argmax(a[i:] > 0.5))
    while i + 1 < len(a) and a[i + 1] > a[i]:
        i += 1
    return i + 1


@pytest.mark.parametrize("rate,lags", [(40, {25}), (80, {12, 13})])
def test_pulse_train_read_at_its_period(rate, lags):
    x = pulses(rate)
    feats = fl.run_features(x, torch.tensor([x.shape[2]]), fl.coarse_matrix())[0]
    assert first_peak(feats[:fl.FINE_LAGS]) in lags


def test_slow_pulse_train_lands_in_its_coarse_bin():
    x = pulses(1.6, n=19_760, sigma=8)                   # 625 ms period, a stitched 4-window run
    feats = fl.run_features(x, torch.tensor([x.shape[2]]), fl.coarse_matrix())[0]
    coarse = feats[fl.FINE_LAGS:fl.FINE_LAGS + fl.COARSE_BINS].numpy()
    edges = np.logspace(2, np.log10(2500), 41)
    below_1s = edges[1:] < 1000
    assert int(np.argmax(np.where(below_1s, coarse, -np.inf))) == int(np.searchsorted(edges, 625) - 1)


def test_stitching_joins_contiguous_windows_and_gaps_break_runs():
    T = 5000
    traces = torch.arange(3 * T, dtype=torch.float32).view(3, 1, T)        # one continuous ramp over 3 windows
    mask = torch.tensor([[True, True, True, False]])
    eo = torch.tensor([fl.env_offset(7)])
    s, n1 = int(eo) // 2, fl.ENV_CROP // 2
    runs, lengths, run_of = fl.stitch_runs(traces, mask, torch.tensor([[False, True, True, False]]), eo)
    assert lengths.tolist() == [2 * T + n1] and run_of.tolist() == [0, 0, 0]
    assert torch.equal(runs[0, 0], torch.arange(s, s + 2 * T + n1, dtype=torch.float32))
    runs, lengths, run_of = fl.stitch_runs(traces, mask, torch.tensor([[False, True, False, False]]), eo)
    assert lengths.tolist() == [T + n1, n1] and run_of.tolist() == [0, 0, 1]
    assert torch.equal(runs[1, 0, :n1], torch.arange(2 * T + s, 2 * T + s + n1, dtype=torch.float32))
    # a pulse train cut into contiguous windows reads exactly as the one long trace
    x = pulses(40, n=3 * T)
    runs, lengths, _ = fl.stitch_runs(x.view(1, 3, T).transpose(0, 1).contiguous(), mask,
                                      torch.tensor([[False, True, True, False]]), eo)
    long = x[..., s:s + 2 * T + n1]
    assert torch.allclose(fl.run_features(runs, lengths, fl.coarse_matrix()),
                          fl.run_features(long, torch.tensor([long.shape[2]]), fl.coarse_matrix()), atol=1e-5)


# ---------- aligned crops and band availability ----------

def test_crop_offsets_align_spectrogram_and_envelope():
    cfg = ROOT / "data" / "spectrograms" / "run_config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        assert (c["SR"], c["W"], c["H"], c["env_sr"]) == (fl.SR, fl.NFFT, fl.HOP, fl.ENV_RATE)
        assert fl.SPEC_T * fl.POOL <= c["T"] < (fl.SPEC_T + 1) * fl.POOL
    centre = lambda i: i * fl.HOP + fl.NFFT / 2                           # noqa: E731  STFT frame i, samples
    for j in (0, 5, 429):                                                 # pooled frame j owns +-256 samples
        assert np.mean([centre(8 * j + k) for k in range(8)]) - fl.FRAME_SAMPLES / 2 == \
            fl.FRAME0_START + j * fl.FRAME_SAMPLES
    half_sample_ms = 0.5 / 2 + 1e-9
    for o in range(fl.SPEC_T - fl.SPEC_CROP + 1):
        start_ms = (o * fl.FRAME_SAMPLES + fl.FRAME0_START) / fl.SR * 1000
        end_ms = ((o + fl.SPEC_CROP) * fl.FRAME_SAMPLES + fl.FRAME0_START) / fl.SR * 1000
        e0 = fl.env_offset(o)
        assert abs(e0 * 0.5 - start_ms) <= half_sample_ms                 # within one envelope sample
        assert abs((e0 + fl.ENV_CROP) * 0.5 - end_ms) <= 2 * half_sample_ms
        assert e0 + fl.ENV_CROP <= fl.ENV_T


def test_band_availability_and_blanking(cache):
    a = fl.available
    assert a(44100).tolist() == [True] * 5 + [False] * 3                  # 16-32 kHz cut by Nyquist
    assert a(96000).tolist() == [True] * 6 + [False] * 2
    assert a(192000).tolist() == [True] * 7 + [False]
    assert a(8000).tolist() == [True, True] + [False] * 6                  # 2-4 kHz cut at 3.92 kHz
    spec, env, mask, cont = cache.raw_group(cache.rec_rows["XC1"][:2])    # 44.1 kHz
    assert (env[:2, 5:] == 0).all() and (env[:2, :5] != 0).any()
    _, env, _, _ = cache.raw_group(cache.rec_rows["XC3"])                 # 192 kHz
    assert (env[:1, 7] == 0).all() and (env[:1, 6] != 0).any()


# ---------- temperature ----------

def test_temperature_formula_by_hand(model):
    K = model.r.out_features
    with torch.no_grad():
        model.A.copy_(torch.tensor([20.0, 15.0, 28.0]))
        model.Bfam.zero_()
        model.Bfam[:, :4] = torch.tensor([[1.0, 2.0, 0.0, -1.0], [0.5, 0.0, 1.0, 1.0]])
        model.Boff.zero_()
        model.Boff[:, :4] = torch.tensor([[0.1, 0, 0, 0], [0, 0.2, 0, 0], [0, 0, 0, 0.3]])
        p = torch.tensor([[0.5, 0.25, 0.25], [0.0, 0.0, 1.0]])
        r = torch.zeros(2, K)
        r[:, :4] = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 0.0]])
        r[:, 4:] = 7.0                                    # slopes there are 0: no effect
        T = model.temperature(p, r)
        adj = model.adjustment(torch.tensor([1, 2]), r)
    slope = np.array([[1.1, 2, 0, -1], [1, 2.2, 0, -1], [0.5, 0, 1, 1.3]])
    A = np.array([20.0, 15.0, 28.0])
    pn, rn = p.numpy(), r.numpy()
    want = [sum(pn[i, s] * A[s] for s in range(3)) +
            sum(sum(pn[i, s] * slope[s, k] for s in range(3)) * rn[i, k] for k in range(4)) for i in range(2)]
    assert np.allclose(T.numpy(), want, atol=1e-5)
    # sample 0: species 1 -> 1*1 + 2.2*2 + 0*3 - 1*4 = 1.4; sample 1: species 2 -> 0.25 + 0 + 2 + 0 = 2.25
    assert np.allclose(adj.numpy(), [1.4, 2.25], atol=1e-5)
    with torch.no_grad():                                   # back to the start values for later tests
        model.A.copy_(model.A0)
        model.Bfam.fill_(1.0)
        model.Boff.zero_()


def test_ultrasound_reaches_only_the_logits(model, cache):
    spec, env, mask, cont, eo, _ = batch(cache, [cache.rec_rows["XC6"], cache.rec_rows["XC2"]])
    env.requires_grad_(True)
    model.train()
    out = model(spec, env, mask, cont, eo)
    T = model.temperature(F.one_hot(torch.tensor([2, 0]), 3).float(), out["r"])
    g_T, = torch.autograd.grad(T.sum(), env, retain_graph=True)
    assert g_T[:, :, list(fl.ULTRA_CH)].abs().max() == 0
    assert g_T[:, :, list(fl.RHYTHM_CH)].abs().max() > 0
    g_r, = torch.autograd.grad(out["r"].sum(), env, retain_graph=True)
    assert g_r[:, :, list(fl.ULTRA_CH)].abs().max() == 0
    g_l, = torch.autograd.grad(out["logits"].sum(), env)
    assert g_l[:, :, list(fl.ULTRA_CH)].abs().max() > 0


# ---------- losses ----------

def test_stage_losses_match_the_spec(model):
    torch.manual_seed(1)
    logits, r = torch.randn(3, 3), torch.randn(3, model.r.out_features)
    out = {"logits": logits, "r": r}
    sp, y = torch.tensor([0, 2, 1]), torch.tensor([22.0, 30.0, 14.0])
    q = (logits + torch.log(torch.tensor(PRIOR))).log_softmax(1)
    ce = (0.9 * -q[range(3), sp] + 0.1 * -q.mean(1)).mean()
    pen = (model.Boff ** 2).sum() + ((model.A - model.A0) ** 2).sum()
    adj = (model.adjustment(sp, r) - (y - torch.tensor(BASE)[sp])).abs().mean()
    t_true = model.temperature(F.one_hot(sp, 3).float(), r)
    t_pred = model.temperature(q.exp(), r)

    l1_, parts = tf.stage_loss(model, out, 1, y, sp)
    assert torch.allclose(l1_, ce, atol=1e-6) and set(parts) == {"loss", "ce"}
    l2, _ = tf.stage_loss(model, out, 2, y, sp)
    assert torch.allclose(l2, (t_true - y).abs().mean() + 0.5 * adj + 0.3 * ce + 1e-3 * pen, atol=1e-5)
    l3, parts = tf.stage_loss(model, out, 3, y, sp)
    want = (t_pred - y).abs().mean() + (t_true - y).abs().mean() + 0.5 * adj + 1.0 * ce + 1e-3 * pen
    assert torch.allclose(l3, want, atol=1e-5)
    assert torch.allclose(parts["temp_l1"], (t_pred - y).abs().mean(), atol=1e-6)     # the watched L1


def test_overfit_a_few_groups(cache):
    torch.manual_seed(0)
    m = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    rows = cache.rec_rows
    recs = ["XC1", "XC3", "XC4", "XC2"]
    spec, env, mask, cont, eo, _ = batch(cache, [rows["XC1"][:2], rows["XC3"], rows["XC4"][:2], rows["XC2"][:1]])
    sp = torch.tensor([{"a": 0, "b": 1, "c": 2}[RECS[k][2]] for k in recs])
    y = torch.tensor([RECS[k][4] for k in recs])
    opt = torch.optim.AdamW(m.param_groups(1e-3, 1e-3, 0.0))
    m.train()
    losses = []
    for s in range(30):                                       # the trainer's warmup, shortened
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * fl.cosine_factor(s, 30, 10)
        loss, _ = tf.stage_loss(m, m(spec, env, mask, cont, eo), 3, y, sp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-3:]) < 0.5 * losses[0], losses


# ---------- data ----------

def test_groups_are_consecutive_and_tempered_draws(cache):
    recs = cache.recordings("train")
    sp = {k: RECS[k][2] for k in recs}
    s = fl.GroupBatches(cache.rec_rows, recs, sp, 400, 8, "tempered", 0, 1, 0)
    counts = {"a": 0, "b": 0, "c": 0}
    for b in s:
        for rows, seed, train, i in b:
            assert list(rows) == list(range(rows[0], rows[0] + len(rows)))
            assert len(rows) == min(4, len(cache.rec_rows[recs[i]]))
            assert set(rows) <= set(cache.rec_rows[recs[i]])
            counts[sp[recs[i]]] += 1
    w = np.array([2, 1, 1]) ** 0.5
    assert np.allclose(np.array(list(counts.values())) / 3200, w / w.sum(), atol=0.03)


def test_augmentation(cache):
    x = np.array([-3.0, 0.0, 10.0])
    assert np.allclose(fl.gain(x, 2.0), [-3.0, 0.0, 10 * np.log10(1 + 2 * 9)])
    ds = fl.Groups(cache)
    cut_seen = off_seen = False
    eos = set()
    for seed in range(60):                                    # XC2 is 96 kHz: 16-32 kHz is real, 32+ blanked
        spec, env, mask, cont, eo, off = ds[(cache.rec_rows["XC2"], seed, True)]
        assert spec.shape == (4, 2, 129, 410)
        dead = [(env[:3, c] == (0 - 3.0) / 4.0).all().item() for c in range(8)]
        assert not any(dead[:5]) and dead[6] and dead[7]
        cut_seen |= dead[5]
        off_seen |= bool(off)
        eos.add(int(eo))
    assert cut_seen and off_seen and len(eos) > 5
    a = ds[(cache.rec_rows["XC1"][:4], 5, True)]
    b = ds[(cache.rec_rows["XC1"][:4], 5, True)]
    assert all(torch.equal(u, v) for u, v in zip(a, b))


# ---------- checkpoint and resume ----------

def test_resume_reproduces_the_next_batch_and_weights(tmp_path, cache):
    root = str(cache.root)
    common = ["--cache", root, "--passes", "1,1,1", "--pass-batches", "3", "--batch-groups", "2",
              "--ckpt-every", "2", "--workers", "0", "--device", "cpu", "--pretrained", "none", "--no-val"]
    assert tf.main(common + ["--out", str(tmp_path / "a")], records=records()) == "done"
    # stop after 4 batches, as a crash would: the last checkpoint is the end of stage 1, so stage 2's
    # first batch is redone on resume
    assert tf.main(common + ["--out", str(tmp_path / "b"), "--stop-after", "4"], records=records()) == "stopped"
    ck = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    assert (ck["state"]["stage"], ck["state"]["pass"], ck["state"]["batch"]) == (2, 0, 0)
    assert set(ck) >= {"model", "ema", "opt", "sched", "state", "rng"}
    assert set(ck["rng"]) == {"torch", "mps", "numpy", "python"} and ck["sched"]["step"] == 3
    assert tf.main(common + ["--out", str(tmp_path / "b"), "--resume"], records=records()) == "done"
    a, b = (torch.load(tmp_path / x / "last.pt", weights_only=False) for x in ("a", "b"))
    for k in ("model", "ema"):
        for n in a[k]:
            assert torch.equal(a[k][n], b[k][n]), (k, n)
    ha, hb = ([json.loads(x) for x in (tmp_path / d / "history.jsonl").read_text().splitlines()] for d in "ab")
    drop = ("ms_per_window",)
    assert [{k: v for k, v in h.items() if k not in drop} for h in ha] == \
        [{k: v for k, v in h.items() if k not in drop} for h in hb]
    # the sampler resumed mid-pass yields exactly the batches left, and their tensors match
    recs = cache.recordings("train")
    sp = {k: RECS[k][2] for k in recs}
    full = list(fl.GroupBatches(cache.rec_rows, recs, sp, 5, 2, "recording", 0, 2, 0))
    rest = list(fl.GroupBatches(cache.rec_rows, recs, sp, 5, 2, "recording", 0, 2, 0, start=2))
    assert rest == full[2:]
    ds = fl.TrainGroups(cache)
    assert all(torch.equal(u, v) for u, v in zip(ds[full[2][0]], ds[rest[0][0]]))


def test_resume_moves_the_saved_torch_rng_state_to_the_cpu(tmp_path, cache, monkeypatch):
    """On mps the checkpoint loads onto the device, RNG states included, and torch.set_rng_state takes a CPU
    tensor only."""
    class OffCpu:                               # stands in for the loaded state: of no use until .cpu()
        def __init__(self, state):
            self.state = state

        def cpu(self):
            return self.state

    args = ["--cache", str(cache.root), "--passes", "1,0,0", "--pass-batches", "3", "--batch-groups", "2",
            "--ckpt-every", "2", "--workers", "0", "--device", "cpu", "--pretrained", "none", "--no-val",
            "--out", str(tmp_path / "r")]
    assert tf.main(args + ["--stop-after", "2"], records=records()) == "stopped"
    load, set_state, seen = torch.load, torch.set_rng_state, []
    saved = load(tmp_path / "r" / "ckpt.pt", weights_only=False)["rng"]["torch"]

    def off_cpu(path, *a, **kw):
        ck = load(path, *a, **kw)
        if Path(path).name == "ckpt.pt":
            ck["rng"]["torch"] = OffCpu(ck["rng"]["torch"])
        return ck

    monkeypatch.setattr(torch, "load", off_cpu)
    monkeypatch.setattr(torch, "set_rng_state", lambda state: (seen.append(state), set_state(state)))
    assert tf.main(args + ["--resume"], records=records()) == "done"
    assert len(seen) == 1 and torch.equal(seen[0], saved)


def test_resume_refuses_changed_settings(tmp_path, cache):
    common = ["--cache", str(cache.root), "--pass-batches", "1", "--batch-groups", "1", "--workers", "0",
              "--device", "cpu", "--pretrained", "none", "--no-val", "--out", str(tmp_path / "r")]
    assert tf.main(common + ["--passes", "1,0,0"], records=records()) == "done"
    with pytest.raises(SystemExit, match="already has a run"):
        tf.main(common + ["--passes", "1,0,0"], records=records())
    with pytest.raises(SystemExit, match="settings changed"):
        tf.main(common + ["--passes", "2,0,0", "--resume"], records=records())


def test_cache_refuses_a_test_part(tmp_path):
    root = make_cache(tmp_path / "c")
    rows = list(csv.reader(open(root / "index.csv")))
    rows[1][2] = "test"
    with open(root / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(SystemExit, match="only train and val"):
        fl.Cache(root)


# ---------- the scorer's interface ----------

def test_load_for_scoring_uses_ema_and_recomputed_bn(tmp_path, cache):
    out = tmp_path / "s"
    assert tf.main(["--cache", str(cache.root), "--passes", "1,1,0", "--pass-batches", "2", "--batch-groups", "2",
                    "--workers", "0", "--device", "cpu", "--pretrained", "none", "--no-val", "--out", str(out)],
                   records=records()) == "done"
    last = torch.load(out / "last.pt", weights_only=False)
    sc = fl.load_for_scoring(out / "last.pt", "cpu")
    assert sc.species == ["a", "b", "c"] and not sc.training
    sd = sc.net.state_dict()
    w = "embed.weight"
    assert torch.equal(sd[w], last["ema"][w]) and not torch.equal(sd[w], last["model"][w])
    bn = "resnet.bn1.running_mean"
    assert not torch.allclose(sd[bn], last["ema"][bn]) and not torch.allclose(sd[bn], last["model"][bn])
    ref = fl.Flagship(FAM, BASE, PRIOR, pretrained=None)
    ref.load_state_dict(last["ema"])
    groups = fl.bn_groups(cache, cache.recordings("train"), 2000, 0)
    fl.recompute_bn(ref, cache, groups, "cpu")
    assert torch.allclose(sd[bn], ref.state_dict()[bn], atol=1e-5)

    rows = [cache.rec_rows["XC1"][:4], cache.rec_rows["XC3"]]
    raw = [torch.from_numpy(np.stack(x)) for x in zip(*(cache.raw_group(r) for r in rows))]
    spec, env, mask, cont, eo, _ = batch(cache, rows)
    with torch.no_grad():
        T, logits, r = sc(raw[0].half(), raw[1].half(), raw[2], raw[3])
        out_ = sc.net(spec, env, mask, cont, eo)
        assert torch.allclose(logits, out_["logits"] + sc.net.log_prior, atol=1e-4)
        assert torch.allclose(r, out_["r"], atol=1e-4)
        assert torch.allclose(T, sc.net.temperature(logits.softmax(1), r), atol=1e-4)
        Tt, _, _ = sc(raw[0], raw[1], raw[2], raw[3], species=torch.tensor([0, 1]))
        assert torch.allclose(Tt, sc.net.temperature(torch.eye(3)[[0, 1]], r), atol=1e-4)
        _, lu, ru = sc(raw[0], raw[1], raw[2], raw[3], ultrasound=False)
        assert torch.allclose(ru, r, atol=1e-5)
        _, _, rr = sc(raw[0], raw[1], raw[2], raw[3], rhythm=False)
        assert not torch.allclose(rr, r)
        with pytest.raises(ValueError, match="cont"):
            sc(raw[0], raw[1], raw[2])


# ---------- warming twins (thermal consistency experiment) ----------

def _pulse_window(rate_hz, n=1):
    """Raw group: envelope channel 0 and spectrogram rows 40-50 carry a pulse train at rate_hz."""
    t_env = np.arange(fl.ENV_T) / fl.ENV_RATE
    t_spec = (np.arange(fl.SPEC_T) * fl.FRAME_SAMPLES + fl.FRAME0_START) / fl.SR
    env = np.zeros((fl.W, 8, fl.ENV_T), np.float32)
    spec = np.zeros((fl.W, 2, fl.N_BINS, fl.SPEC_T), np.float32)
    env[:n, 0] = 20 * (np.sin(2 * np.pi * rate_hz * t_env) > 0.5)
    spec[:n, :, 40:50] = 20 * (np.sin(2 * np.pi * (rate_hz / 10) * t_spec) > 0.5)
    return spec, env


def _rate(x, sr, lo, hi):
    x = x - x.mean()
    s = np.abs(np.fft.rfft(x, 16 * len(x)))
    hz = np.fft.rfftfreq(16 * len(x), 1 / sr)
    m = (hz >= lo) & (hz <= hi)
    return hz[m][np.argmax(s[m])]


def _pair(b=0.02, carrier=0.0035, seed=0):
    return fl.warm_factors(b, carrier=carrier, rng=np.random.default_rng(seed))


def test_warming_speeds_the_song_by_the_applied_factor():
    spec, env = _pulse_window(40.0)
    (wf, dtw), _ = _pair()
    f = wf[0]
    s2, e2, lcut = fl.warm_group(spec, env, 1, f, 1.0, 0.4, f, 1.0)
    assert s2.shape == (fl.W, 2, fl.N_BINS, round(fl.SPEC_T / f)) and e2.shape == env.shape
    assert abs(math.log(f) / 0.02 - dtw) < 1e-9
    r0 = _rate(env[0, 0], fl.ENV_RATE, 20, 60)
    r1 = _rate(e2[0, 0, :lcut], fl.ENV_RATE, 20, 60)
    assert abs(r1 / r0 - f) < 0.005
    frame_hz = fl.SR / fl.FRAME_SAMPLES
    assert abs(_rate(s2[0, 0, 45], frame_hz, 2, 6) / _rate(spec[0, 0, 45], frame_hz, 2, 6) - f) < 0.01
    assert (e2[0, 0, lcut:] == 0).all() and (s2[1:] == 0).all()


def test_twins_share_padding_and_top_fill():
    """Two shortcuts: the zero tail of the envelopes and the copied top rows must be identical in
    extent for the warm and the cool twin of a pair."""
    rng = np.random.default_rng(3)
    spec = rng.normal(5, 6, (fl.W, 2, fl.N_BINS, fl.SPEC_T)).astype(np.float32)
    env = rng.normal(3, 4, (fl.W, 8, fl.ENV_T)).astype(np.float32)
    (wf, _), (cf, _) = _pair(b=0.0215, carrier=0.0035, seed=5)
    sw, ew, lw = fl.warm_group(spec, env, 2, *wf[:2], 0.35, *wf[2:])
    sc, ec, lc = fl.warm_group(spec, env, 2, *cf[:2], 0.35, *cf[2:])
    assert lw == lc
    zw = (ew[:2] == 0).all(axis=(0, 1))
    zc = (ec[:2] == 0).all(axis=(0, 1))
    assert np.array_equal(np.flatnonzero(zw), np.flatnonzero(zc)) and zw[lw:].all() and not zw[:lw].any()
    flat_w = [np.allclose(sw[:2, :, r], sw[:2, :, r - 1]) for r in range(100, fl.N_BINS)]
    flat_c = [np.allclose(sc[:2, :, r], sc[:2, :, r - 1]) for r in range(100, fl.N_BINS)]
    assert flat_w == flat_c and any(flat_w)


def test_pitch_shift_moves_bins():
    spec = np.zeros((fl.W, 2, fl.N_BINS, fl.SPEC_T), np.float32)
    spec[0, :, 60] = 30.0
    env = np.zeros((fl.W, 8, fl.ENV_T), np.float32)
    up, _, _ = fl.warm_group(spec, env, 1, 1.0, 1.03, 0.4, 1.0, 1.03)
    down, _, _ = fl.warm_group(spec, env, 1, 1.0, 1 / 1.03, 0.4, 1.0, 1.03)
    assert np.argmax(up[0, 0, :, 200]) > 60 > np.argmax(down[0, 0, :, 200])


def test_noise_does_not_reveal_which_twin_is_warm():
    """White-noise windows have no song: whatever separates the warm twin from the cool one is an artefact.
    With each twin low-passed at its own random cut, the best single threshold on level spread or frame-to-frame
    roughness must guess the warm twin no better than 70% of the time (with one fixed cut it is 98-100%)."""
    rng = np.random.default_rng(1)
    f = math.exp(fl.WARM_MAX_LOG)
    feats = {1: [], 0: []}
    for k in range(60):
        spec = rng.normal(5, 6, (fl.W, 2, fl.N_BINS, fl.SPEC_T)).astype(np.float32)
        env = rng.normal(3, 4, (fl.W, 8, fl.ENV_T)).astype(np.float32)
        for warm, ff in ((1, f), (0, 1 / f)):
            cut = np.random.default_rng((k, warm)).uniform(*fl.WARM_CUT)
            s, e, _ = fl.warm_group(spec, env, 1, ff, 1.0, cut, f, 1.0)
            x, y = s[0, 0, :, 10:400], e[0, 0, 100:9000]
            feats[warm].append([x.std(), np.abs(np.diff(x, axis=-1)).mean(), y.std(), np.abs(np.diff(y)).mean()])
    w, c = np.array(feats[1]), np.array(feats[0])
    for j in range(4):
        v = np.concatenate([w[:, j], c[:, j]])
        lab = np.r_[np.ones(len(w)), np.zeros(len(c))]
        best = max(max(np.mean((v > t) == lab), np.mean((v <= t) == lab)) for t in v)
        assert best <= 0.70, (j, best)


def test_warm_offset_keeps_the_rhythm_reach_inside_real_samples():
    for f in (math.exp(fl.WARM_MAX_LOG), 1.02, 1.0, 0.96):
        T2, lcut = round(fl.SPEC_T / f), min(round(fl.ENV_T / max(f, 1 / f)), fl.ENV_T)
        for u in (0.0, 0.5, 0.999):
            o = fl.warm_offset(T2, lcut, u)
            assert 0 <= o <= T2 - fl.SPEC_CROP
            assert fl.env_offset(o) + fl.ENV_CROP + fl.WARM_RF <= lcut


def test_warm_factors_respect_the_cap_and_round_to_frames():
    rng = np.random.default_rng(0)
    for b in (0.0215, 0.0041, 0.007):
        for _ in range(200):
            ((fw, cw, fr, cr), dtw), ((fc, cc, fr2, cr2), dtc) = fl.warm_factors(b, carrier=0.0035, rng=rng)
            assert dtw > 0 > dtc and (fr, cr) == (fr2, cr2)
            assert abs(fl.SPEC_T / fw - round(fl.SPEC_T / fw)) < 1e-9
            assert math.log(fw) <= fl.WARM_MAX_LOG + 1e-3 and fl.SPEC_T / fw >= fl.SPEC_CROP
            assert abs(math.log(fw) / b - dtw) < 1e-9 and abs(math.log(fc) / b - dtc) < 1e-9


def test_twin_items_share_draws_and_blanked_bands_stay_zero(cache):
    ds = fl.TrainGroups(cache)
    rows = tuple(cache.rec_rows["XC2"])               # 96 kHz: bands 32+ kHz blanked
    (wf, dtw), (cf, dtc) = _pair()
    w = ds[(rows, 9, True, 1, wf, dtw)]
    c = ds[(rows, 9, True, 1, cf, dtc)]
    assert float(w[-1]) > 0 > float(c[-1])
    assert not w[3].any() and not c[3].any()          # twins never stitch
    assert not bool(w[5]) and not bool(c[5])          # rhythm never off for twins
    blank = (0 - 3.0) / 4.0
    for x in (w, c):
        assert (x[1][:3, 6:] == blank).all()


def test_processed_ordinary_items_carry_the_twin_marks(cache):
    ds = fl.TrainGroups(cache, process_p=1.0)
    plain = fl.TrainGroups(cache)
    rows = tuple(cache.rec_rows["XC1"][:4])
    a, b = ds[(rows, 4, True, 0)], plain[(rows, 4, True, 0)]
    assert not a[3].any()                             # no stitching, like twins
    env = a[1].numpy() * 4.0 + 3.0                     # back to raw
    assert (env[:, 0, -50:] == 0).all() and (b[1].numpy()[:, 0, -50:] != (0 - 3.0) / 4.0).any()
    assert a[0].shape == b[0].shape


def test_pairs_leave_main_draws_unchanged_and_recordist_draws(cache):
    recs = cache.recordings("train")
    sp = {k: RECS[k][2] for k in recs}
    wb = {k: 0.01 for k in recs}
    plain = list(fl.GroupBatches(cache.rec_rows, recs, sp, 5, 2, "recording", 0, 2, 0))
    paired = list(fl.GroupBatches(cache.rec_rows, recs, sp, 5, 2, "recording", 0, 2, 0, pairs=2, warm_b=wb))
    for p, q in zip(plain, paired):
        assert q[:2] == p and len(q) == 6
        for warm, cool in zip(q[2::2], q[3::2]):
            assert warm[:4] == cool[:4] and warm[5] > 0 > cool[5] and warm[4][0] > 1 > cool[4][0]
    persons = {k: ("big" if k in ("XC1", "XC2", "XC3") else "small") for k in recs}
    s = fl.GroupBatches(cache.rec_rows, recs, sp, 400, 8, "recordist", 0, 2, 0, persons=persons)
    small = sum(persons[recs[it[3]]] == "small" for b in s for it in b) / 3200
    w = np.array([3, 1]) ** 0.5
    assert abs(small - w[1] / w.sum()) < 0.03


def test_training_with_twins_runs_and_logs_the_thermal_loss(tmp_path, cache):
    th = {"within_species": {"fast": {"per_degC": 0.007, "ci": [0.004, 0.009], "n": 100},
                             "carrier": {"per_degC": 0.0035, "pct_per_degC": 0.35, "ci": [0.0002, 0.01]}},
          "family": {"fast": {"F1": {"per_degC": 0.02, "ci": [0.01, 0.03], "n": 50}}}}
    (tmp_path / "thermal.json").write_text(json.dumps(th))
    args = ["--cache", str(cache.root), "--passes", "1,1,1", "--pass-batches", "2", "--batch-groups", "2",
            "--workers", "0", "--device", "cpu", "--pretrained", "none", "--no-val", "--out", str(tmp_path / "t"),
            "--pairs", "1", "--thermal", str(tmp_path / "thermal.json"), "--draws", "recordist",
            "--dropout", "0.2", "--wd", "0.05", "--process-p", "0.5"]
    assert tf.main(args, records=records()) == "done"
    hist = [json.loads(x) for x in (tmp_path / "t" / "history.jsonl").read_text().splitlines()]
    assert "thermal" not in hist[0] and all("thermal" in h for h in hist[1:])
    run = json.loads((tmp_path / "t" / "run.json").read_text())
    assert run["settings"]["warm_table"] == {"overall": 0.007, "F1": 0.02}
    assert run["settings"]["carrier"] == 0.0035 and run["settings"]["process_p"] == 0.5
