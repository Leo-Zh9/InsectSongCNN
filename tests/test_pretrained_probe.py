"""Frozen-feature probe: the Cnn14 port (shapes, key names, frontend), the approximated log-mel against a real
STFT on synthetic sound (level, frequency and time placement), segments, the population guards (no locked-test
or ECO-test row), the classifiers, the bootstrap table and the label rule. The released weights are used only
when the converted file is present."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import prepare_data as prep  # noqa: E402
from experiments.pretrained_probe import pretrained_probe as pp  # noqa: E402

N_FREQ = pp.P_NFFT // 2 + 1


def synthetic_frontend(net):
    """A Hann STFT and a triangular filterbank (64 bands, 50 Hz to 14 kHz, log-spaced) in the checkpoint's layout."""
    n = torch.arange(pp.P_NFFT, dtype=torch.float64)
    k = torch.arange(N_FREQ, dtype=torch.float64)[:, None]
    window = 0.5 - 0.5 * torch.cos(2 * np.pi * n / pp.P_NFFT)
    ang = 2 * np.pi * k * n[None] / pp.P_NFFT
    edges = np.geomspace(pp.P_FMIN, pp.P_FMAX, pp.P_MELS + 2)
    freqs = np.arange(N_FREQ) * pp.P_SR / pp.P_NFFT
    mel = np.zeros((N_FREQ, pp.P_MELS), np.float32)
    for m in range(pp.P_MELS):
        lo, mid, hi = edges[m:m + 3]
        mel[:, m] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    with torch.no_grad():
        net.spectrogram_extractor.stft.conv_real.weight.copy_((window * torch.cos(ang))[:, None].float())
        net.spectrogram_extractor.stft.conv_imag.weight.copy_((-window * torch.sin(ang))[:, None].float())
        net.logmel_extractor.melW.copy_(torch.from_numpy(mel))
    return net


def our_db(x44):
    """Our pipeline's dB spectrogram windows (prepare_data.Spec) of a 44.1 kHz signal: n x 129 x 3442."""
    spec = prep.Spec(pp.NFFT, pp.HOP)
    n = len(x44) // prep.WINDOW
    return np.stack([spec.db(spec.power(x44[i * prep.WINDOW:(i + 1) * prep.WINDOW].astype(np.float64)))
                     for i in range(n)]).astype(np.float16)


# ---------- Cnn14 ----------

def test_cnn14_shapes_and_checkpoint_key_names():
    net = pp.Cnn14().eval()
    keys = set(net.state_dict())
    assert len(keys) == 84
    for k in ("spectrogram_extractor.stft.conv_real.weight", "logmel_extractor.melW", "bn0.running_mean",
              "conv_block6.conv2.weight", "conv_block1.bn2.num_batches_tracked", "fc1.bias", "fc_audioset.weight"):
        assert k in keys
    assert net.state_dict()["conv_block6.conv2.weight"].shape == (2048, 2048, 3, 3)
    with torch.no_grad():
        for t in (501, 1001):
            emb, logits = net(torch.randn(2, t, 64))
            assert emb.shape == (2, 2048) and logits.shape == (2, 527)
            assert (emb >= 0).all()


def test_frontend_is_a_centred_power_stft_then_log_mel():
    net = synthetic_frontend(pp.Cnn14()).eval()
    x = 0.1 * torch.randn(1, pp.P_SR, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        got = net.logmel(x)[0]
    assert got.shape == (pp.P_SR // pp.P_HOP + 1, 64)
    window = net.spectrogram_extractor.stft.conv_real.weight[0, 0]
    ref = torch.stft(x, pp.P_NFFT, pp.P_HOP, window=window, center=True, pad_mode="reflect",
                     return_complex=True).abs() ** 2
    want = 10 * torch.log10(torch.clamp(ref[0].T @ net.logmel_extractor.melW, min=pp.AMIN))
    assert torch.allclose(got, want, atol=1e-2)
    with torch.no_grad():
        assert torch.allclose(net.logmel(torch.zeros(1, 3200)), torch.tensor(-100.0))


def test_random_cnn14_is_seeded_and_keeps_the_frontend():
    front = synthetic_frontend(pp.Cnn14())
    a, b, c = pp.random_cnn14(front, 0), pp.random_cnn14(front, 0), pp.random_cnn14(front, 1)
    assert torch.equal(a.fc1.weight, b.fc1.weight) and not torch.equal(a.fc1.weight, c.fc1.weight)
    assert torch.equal(a.logmel_extractor.melW, front.logmel_extractor.melW)
    assert float(a.fc1.bias.abs().max()) == 0.0 and not a.training


@pytest.mark.skipif(not pp.PANNS_NPZ.exists(), reason="the converted PANNs weights are not on disk")
def test_released_weights_load_strictly_and_the_frontend_is_a_hann_stft():
    net = pp.load_panns()
    state, meta = pp.load_state()
    assert meta["bytes"] == 327_428_481 and len(state) == 84
    ref = synthetic_frontend(pp.Cnn14())
    for name in ("conv_real", "conv_imag"):
        got = getattr(net.spectrogram_extractor.stft, name).weight
        assert torch.allclose(got, getattr(ref.spectrogram_extractor.stft, name).weight, atol=1e-5)
    melW = net.logmel_extractor.melW.numpy()
    freqs = np.arange(N_FREQ) * pp.P_SR / pp.P_NFFT
    live = freqs[(melW > 0).any(axis=1)]
    assert melW.shape == (N_FREQ, 64) and live.min() >= pp.P_FMIN and live.max() <= pp.P_FMAX


# ---------- the approximated input ----------

def test_interp_matrix_reads_a_linear_function_exactly():
    src, dst = np.arange(5) * 10.0, np.array([0.0, 2.5, 17.0, 40.0, 55.0])
    m = pp.interp_matrix(src, dst)
    assert np.allclose(m.sum(axis=1), 1.0)
    assert np.allclose(m @ (3 * src + 1), [1.0, 8.5, 52.0, 121.0, 121.0])    # beyond the end: the end value


def test_mel_from_linear_keeps_each_filters_weight_on_a_flat_spectrum():
    melW = synthetic_frontend(pp.Cnn14()).logmel_extractor.melW.numpy()
    m = pp.mel_from_linear(melW)
    assert m.shape == (64, 129)
    assert np.allclose(m.sum(axis=1), melW.sum(axis=0), rtol=1e-5)
    assert m[:, 82:].sum() < 1e-3 * m.sum()         # almost nothing above 14 kHz (bin 82 is 14.1 kHz)


def test_time_matrix_rows_average_the_frames_around_their_centre():
    for n in (1, 2):
        w = pp.time_matrix(n)
        assert w.shape == (500 * n + 1, 3442 * n)
        assert np.allclose(w.sum(axis=1), 1.0, atol=1e-5)
    t_in = np.concatenate([c * 5 + (64 * np.arange(3442) + 128) / 44_100 for c in range(2)])
    centre = (w * t_in[None]).sum(axis=1)
    k = np.arange(2, 999)
    assert np.abs(centre[k] - k * 0.01).max() < 1e-3
    assert (w[600] > 0).sum() <= 24 and w[600][t_in < 5.9].sum() == 0


def test_approx_of_a_flat_spectrogram_and_the_floor():
    melW = synthetic_frontend(pp.Cnn14()).logmel_extractor.melW.numpy()
    ap = pp.Approx(melW, offset_db=7.0)
    out = ap(torch.full((2, 2, 129, 3442), -30.0))
    assert out.shape == (2, 1001, 64)
    total = melW.sum(axis=0)                     # the narrowest low filters hold no bin and read the floor
    want = np.where(total > 0, -30.0 + 7.0 + 10 * np.log10(np.maximum(total, 1e-30)), -100.0)
    assert (total > 0).sum() > 40 and np.allclose(out[0].numpy(), want[None], atol=1e-3)
    assert torch.allclose(pp.Approx(melW, -60.0)(torch.full((1, 1, 129, 3442), -100.0)), torch.tensor(-100.0))


def test_approx_matches_a_real_log_mel_in_level_frequency_and_time():
    """Band-limited noise (2 to 6 kHz) that is 20 dB louder in its second half: after the expected band-energy
    offset the approximated log-mel agrees with the STFT one within about 1 dB in the wide filters, the band
    edges fall in the same filters and the step sits at the same frame."""
    rng = np.random.default_rng(0)
    n = 10 * pp.SR
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / pp.SR)
    spec[(f < 2000) | (f > 6000)] = 0
    x = np.fft.irfft(spec, n)
    x = 0.02 * x / x.std()
    x[n // 2:] *= 10.0
    net = synthetic_frontend(pp.Cnn14()).eval()
    ap = pp.Approx(net.logmel_extractor.melW.numpy(), pp.theory_offset_db())
    with torch.no_grad():
        a = ap(torch.from_numpy(our_db(x.astype(np.float32))[None]))[0].numpy()
        b = net.logmel(torch.from_numpy(resample_poly(x, 320, 441).astype(np.float32)[None]))[0].numpy()
    assert a.shape == b.shape == (1001, 64)
    edges = np.geomspace(pp.P_FMIN, pp.P_FMAX, 66)
    inside = (edges[:-2] > 2400) & (edges[2:] < 5200)
    d = (a - b)[:, inside]
    quiet, loud = slice(20, 480), slice(520, 980)
    assert abs(np.median(d[quiet])) < 0.5 and abs(np.median(d[loud])) < 0.5
    assert np.abs(a[loud][:, inside].mean(0) - b[loud][:, inside].mean(0)).max() < 1.0
    step_a = a[:, inside].mean(1)
    step_b = b[:, inside].mean(1)
    assert abs((step_a[loud].mean() - step_a[quiet].mean()) - 20) < 0.5
    mid = lambda s: int(np.argmax(s > (s[quiet].mean() + s[loud].mean()) / 2))   # noqa: E731  first loud frame
    assert abs(mid(step_a) - 500) <= 1 and abs(mid(step_b) - 500) <= 1
    outside = edges[:-2] > 8000
    assert a[loud][:, outside].mean() < a[loud][:, inside].mean() - 30


def test_theory_offset_is_the_band_energy_ratio():
    assert abs(pp.theory_offset_db() - 40.75) < 0.01


# ---------- segments and populations ----------

def test_segments_pair_adjacent_windows_and_keep_singles():
    src = [(3, 0), (3, 1), (3, 2), (3, 5), (3, 6), (4, 7), (4, 9)]
    assert pp.segments(src) == [[(3, 0), (3, 1)], [(3, 2)], [(3, 5), (3, 6)], [(4, 7)], [(4, 9)]]
    assert pp.segments([(0, i) for i in range(12)]) == [[(0, 2 * i), (0, 2 * i + 1)] for i in range(6)]
    assert len(pp.segments([(0, 2 * i) for i in range(12)])) == pp.MAX_SEGMENTS
    assert pp.segments([(0, 4)], 1) == [[(0, 4)]]


def test_cut_takes_the_window_and_refuses_missing_audio():
    wave = np.arange(12 * pp.P_SR, dtype=np.float32)
    seg = pp.cut(wave, 5, 1)
    assert len(seg) == 5 * pp.P_SR and seg[0] == 5 * pp.P_SR
    short = pp.cut(wave[:10 * pp.P_SR - 100], 5, 1)
    assert len(short) == 5 * pp.P_SR and (short[-100:] == 0).all()
    with pytest.raises(RuntimeError):
        pp.cut(wave[:9 * pp.P_SR], 5, 1)


def test_fold1_guard_refuses_test_and_unknown_recordings(tmp_path, monkeypatch):
    path = tmp_path / "split.csv"
    path.write_text("recording_id,split,drop_reason\nA,train,\nB,val,\nC,test,\n")
    monkeypatch.setattr(pp, "SPLIT_FILE", path)
    pp.guard_fold1(["A", "B"])
    for bad in (["A", "C"], ["A", "Z"]):
        with pytest.raises(SystemExit):
            pp.guard_fold1(bad)


def make_eco(root, cache_part_of_e2="train"):
    (root / "v3").mkdir(parents=True)
    cols = ["recording_id", "species", "recordist", "eco_part", "file_name", "native_sr"]
    recs = [["E1", "Gryllus a", "Ann", "train", "e1.wav", 48000], ["E2", "Gryllus b", "Bob Poveda", "train", "e2.wav", 96000],
            ["E3", "Gryllus a", "Cy", "test", "e3.wav", 48000]]
    with open(root / "records.csv", "w", newline="") as f:
        csv.writer(f).writerows([cols] + recs)
    index = [["row", "recording_id", "part", "pos", "shard", "idx", "n_win", "native_sr"],
             [0, "E1", "train", 0, 0, 0, 2, 48000], [1, "E1", "train", 1, 0, 1, 2, 48000],
             [2, "E2", cache_part_of_e2, 0, 0, 4, 1, 96000], [3, "E3", "val", 0, 0, 6, 1, 48000]]
    with open(root / "v3" / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows(index)
    clips = [["recording_id", "shard", "index", "start_s"], ["E1", 0, 0, 0], ["E1", 0, 1, 5], ["E2", 0, 3, 0],
             ["E2", 0, 4, 5], ["E3", 0, 6, 0]]
    with open(root / "clips.csv", "w", newline="") as f:
        csv.writer(f).writerows(clips)
    (root / "v3" / "meta.json").write_text(json.dumps({"norm": {"spec_mean": [1, 2], "spec_std": [3, 4]}}))


def test_eco_population_holds_eco_train_only(tmp_path):
    make_eco(tmp_path / "eco")
    pop = pp.eco_population(tmp_path / "eco")
    assert pop["ids"] == ["E1", "E2"]
    assert pop["unit"] == ["Ann", "Poveda"] and pop["species"] == ["Gryllus a", "Gryllus b"]
    assert pop["rows"] == [[0, 1], [2]] and pop["src"] == [[(0, 0), (0, 1)], [(0, 4)]]
    assert pop["start_s"] == [[0, 5], [5]]
    assert not any("e3" in a for a in pop["audio"])
    assert "E3" not in json.dumps({k: v for k, v in pop.items() if k not in ("norm", "spectro", "v3")}, default=str)


def test_eco_population_refuses_a_train_recording_in_the_test_part(tmp_path):
    make_eco(tmp_path / "eco", cache_part_of_e2="val")
    with pytest.raises(SystemExit):
        pp.eco_population(tmp_path / "eco")


def test_hf_fraction_is_the_share_of_song_power_above_14_khz():
    spec = np.zeros((2, 2, 129, 40), np.float32)       # channel 0: above background; channel 1: above level
    spec[:, :, 20] = 10.0                              # 3.4 kHz
    spec[:, :, 100] = 10.0                             # 17.2 kHz
    assert abs(pp.hf_fraction(spec) - 0.5) < 1e-6
    spec[:, :, 100] = 0.0
    assert pp.hf_fraction(spec) == 0.0
    assert np.isnan(pp.hf_fraction(np.zeros((1, 2, 129, 40), np.float32)))


# ---------- classifiers ----------

def blobs(n_per=(60, 60, 6), d=8, seed=0, spread=0.3):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((len(n_per), d)) * 3
    x = np.concatenate([c + spread * rng.standard_normal((n, d)) for c, n in zip(centres, n_per)]).astype(np.float32)
    y = np.concatenate([np.full(n, j) for j, n in enumerate(n_per)])
    return x, y


def test_class_weights_sum_to_one_and_balance_the_classes():
    y = np.array([0, 0, 0, 1, 3])
    w = pp.class_weights(y, 5, False)
    assert np.allclose(w, 0.2)
    w = pp.class_weights(y, 5, True)
    assert np.isclose(w.sum(), 1.0)
    assert np.allclose([w[y == c].sum() for c in (0, 1, 3)], 1 / 3)


def test_fit_linear_separates_blobs_and_l2_shrinks_the_weights():
    x, y = blobs()
    (xs,) = pp.standardise(x)
    W, b, info = pp.fit_linear(xs, y, 3, 1e-4)
    assert ((torch.from_numpy(xs) @ W + b).argmax(1).numpy() == y).all()
    assert info["iterations"] > 0 and info["grad_norm"] < 1e-3
    W2, _, _ = pp.fit_linear(xs, y, 3, 1.0)
    assert float((W2 ** 2).sum()) < 0.1 * float((W ** 2).sum())
    W3, b3, _ = pp.fit_linear(xs, y, 3, 1e-4, init=(W, b), steps=5)
    assert torch.allclose(W3, W, atol=1e-2)


def test_balanced_loss_moves_the_boundary_toward_the_rare_class():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (400, 1)), rng.normal(1.5, 1, (20, 1))]).astype(np.float32)
    y = np.array([0] * 400 + [1] * 20)
    recall = {}
    for bal in (False, True):
        W, b, _ = pp.fit_linear(x, y, 2, 1e-6, bal)
        recall[bal] = float(((torch.from_numpy(x) @ W + b).argmax(1).numpy()[y == 1] == 1).mean())
    assert recall[True] > recall[False] + 0.3


def test_standardise_uses_the_fit_rows_and_survives_a_constant_column():
    fit = np.array([[1.0, 5.0], [3.0, 5.0]])
    a, b = pp.standardise(fit, np.array([[2.0, 6.0]]))
    assert np.allclose(a, [[-1, 0], [1, 0]]) and np.allclose(b, [[0, 1]])


def test_cv_scores_keep_recordists_whole_and_select_l2_stays_in_range():
    x, y = blobs((40, 40, 40), spread=2.5)
    units = [f"p{i % 10}" for i in range(len(y))]
    scores = pp.cv_scores(x, y, units, 3, (1e-3, 1e-1), False)
    assert set(scores) == {1e-3, 1e-1} and all(0.3 < v <= 1 for v in scores.values())
    logs = []
    best, cv = pp.select_l2(x, y, units, 3, False, grid=(1e-2, 1e-1), log=logs.append)
    assert pp.L2_MIN * 0.99 <= best <= pp.L2_MAX * 1.01 and f"{best:g}" in cv
    lo, hi = min(map(float, cv)), max(map(float, cv))
    assert (best not in (lo, hi)) or lo <= pp.L2_MIN * 10.01 or hi >= pp.L2_MAX / 10.01
    assert pp.species_balanced([1, 1, 0, 0], [0, 0, 0, 1]) == pytest.approx((2 / 3 + 0) / 2)


def test_fit_mlp_is_seeded_and_learns_blobs():
    x, y = blobs()
    (xs,) = pp.standardise(x)
    a = pp.fit_mlp(xs, y, 3, 1e-4, balanced=True, hidden=16, epochs=30, batch=16)
    b = pp.fit_mlp(xs, y, 3, 1e-4, balanced=True, hidden=16, epochs=30, batch=16)
    with torch.no_grad():
        pa, pb = a(torch.from_numpy(xs)), b(torch.from_numpy(xs))
    assert torch.equal(pa, pb) and (pa.argmax(1).numpy() == y).mean() > 0.95


# ---------- scoring ----------

def test_table_pairs_models_on_recordist_draws_and_label_rule():
    names = ["a", "b"]
    rows = [{"recording_id": i, "species": names[i % 2], "person": f"p{i % 6}"} for i in range(60)]
    good = np.array([[5.0, 0.0] if i % 2 == 0 else [0.0, 5.0] for i in range(60)])
    bad = good.copy()
    bad[::5] = bad[::5, ::-1]                    # every recordist has 2 of 10 recordings named wrongly
    pp.add_columns(rows, "good", good, names)
    pp.add_columns(rows, "bad", bad, names)
    assert rows[0]["rank_good"] == 0 and rows[0]["rank_bad"] == 1 and rows[0]["conf_good"] > 0.99
    t = pp.table(rows, ["good", "bad"], [("bad", "good")], n=200)
    assert t["good"]["top1"]["value"] == 1.0 and t["bad"]["top1"]["value"] == pytest.approx(0.8, abs=1e-3)
    d = t["delta"]["good - bad"]
    assert d["top1"]["value"] == pytest.approx(0.2, abs=1e-3) and d["top1"]["ci"][0] > 0
    assert set(d) == {"top1", "species_top1", "recordist_top1"} and t["n"]["recordists"] == 6
    unknown = [{"recording_id": 0, "species": "zzz", "person": "p"}]
    pp.add_columns(unknown, "m", np.array([[1.0, 0.0]]), names)
    assert unknown[0]["rank_m"] == 2

    pos, neg = {"value": 0.1, "ci": [0.02, 0.2]}, {"value": -0.1, "ci": [-0.2, -0.02]}
    wide = {"value": 0.1, "ci": [-0.02, 0.2]}
    assert pp.label(pos, pos, pos) == "finding" and pp.label(neg, neg, neg) == "finding"
    assert pp.label(wide, pos, pos) == "description"       # the range holds zero
    assert pp.label(pos, neg, pos) == "description"        # the sign flips without Poveda
    assert pp.label(pos, pos, neg) == "description"        # ECO-train shows the other sign
    assert pp.label(pos, pos, {"value": 0.0, "ci": [0, 0]}) == "description"
    assert pp.cosine(np.array([[1.0, 0.0]]), np.array([[0.0, 2.0]]))[0] == 0.0


# ---------- the whole analysis on synthetic embeddings ----------

def fake_populations(seed=0):
    rng = np.random.default_rng(seed)
    species = [f"Genus sp{j}" for j in range(6)]

    def pop(name, n, persons, part, sp):
        return {"name": name, "ids": [f"{name}{i}" for i in range(n)], "part": [part(i) for i in range(n)],
                "species": [sp[int(rng.integers(len(sp)))] for _ in range(n)], "unit": [persons(i) for i in range(n)],
                "native_sr": [48_000 if i % 3 else 96_000 for i in range(n)]}
    f1 = pop("f", 300, lambda i: f"t{i % 12}" if i < 240 else ("Poveda" if i % 2 else f"v{i % 5}"),
             lambda i: "train" if i < 240 else "val", species)
    eco = pop("e", 120, lambda i: f"e{i % 7}", lambda i: "eco_train", species[:4])
    return f1, eco, species


def test_analyse_runs_every_part_on_synthetic_embeddings(tmp_path, monkeypatch):
    f1, eco, species = fake_populations()
    rng = np.random.default_rng(1)
    centres = {d: rng.standard_normal((6, d)) * 1.5 for d in (32, 16)}

    def emb(pop, d, noise):
        y = np.array([species.index(s) for s in pop["species"]])
        return np.maximum(centres[d][y] + noise * rng.standard_normal((len(y), d)), 0).astype(np.float32)

    np.savez(tmp_path / "fold1_logmel.npz", ids=np.array(f1["ids"]), panns=emb(f1, 32, 1.0), rand=emb(f1, 32, 6.0),
             r18mel=emb(f1, 16, 2.0), n_seg=np.full(300, 3))
    np.savez(tmp_path / "fold1_v3.npz", ids=np.array(f1["ids"]), r18v3=emb(f1, 16, 2.0),
             hf_frac=np.where(np.array(f1["species"]) == species[0], 0.9, 0.1).astype(np.float32))
    np.savez(tmp_path / "eco_logmel.npz", ids=np.array(eco["ids"]), panns=emb(eco, 32, 1.0), rand=emb(eco, 32, 6.0),
             r18mel=emb(eco, 16, 2.0), panns_native=emb(eco, 32, 1.0), r18mel_native=emb(eco, 16, 2.0),
             n_seg=np.full(120, 2))
    np.savez(tmp_path / "eco_v3.npz", ids=np.array(eco["ids"]), r18v3=emb(eco, 16, 2.0), hf_frac=np.zeros(120, np.float32))
    monkeypatch.setattr(pp, "fold1_population", lambda: f1)
    monkeypatch.setattr(pp, "eco_population", lambda: eco)
    monkeypatch.setattr(pp, "L2_GRID", (1e-3, 1e-2))
    slow = pp.fit_mlp
    monkeypatch.setattr(pp, "fit_mlp", lambda *a, **k: slow(*a, hidden=16, epochs=5, batch=64, **k))
    res = pp.analyse(n_boot=20, out=tmp_path, log=lambda s: None)
    json.dumps(res)
    assert res["populations"]["fold1_val"] == {"recordings": 60, "recordists": 6, "species": 6,
                                               "poveda_recordings": 30, "recordings_of_species_absent_from_train": 0}
    b = res["part_b"]
    assert set(b) == {"all", "without_poveda"} and b["without_poveda"]["n"]["recordings"] == 30
    assert b["all"]["panns_ce"]["top1"]["value"] > b["all"]["rand_ce"]["top1"]["value"]
    for v in ("ce", "bal", "ce_mlp", "bal_mlp"):
        for o in ("r18v3", "r18mel", "rand"):
            assert set(b["all"]["delta"][f"panns_{v} - {o}_{v}"]) == {"top1", "species_top1", "recordist_top1"}
    assert set(res["labels"]["panns_ce - r18v3_ce"].values()) <= {"finding", "description"}
    c = res["part_c"]
    assert c["approximated_input"]["n"]["recordings"] == 120 and "panns_ce - r18mel_ce" in c["native_input"]["delta"]
    assert c["native_input"]["r18v3_ce"] == c["approximated_input"]["r18v3_ce"]      # one input only
    a = res["part_a"]
    assert a["cv"]["l2"] == pp.ECO_L2 and "panns_ce - panns_native_ce" in a["cv"]["delta"]
    assert 0 < a["cosine_native_vs_approx"]["p50"] <= 1
    assert res["above_14khz"]["species"] == 1 and res["above_14khz"]["high"]["n"]["species"] == 1
    assert res["part_d"]["train_recordings"] == 360 and "panns_bal" in res["part_d"]["all"]
    assert set(res["fits"]["panns"]["ce"]) == {"l2", "cv", "lbfgs"}
    assert set(res["by_native_rate"]) >= {"44.1 or 48 kHz", "other rates", "val_share_44_48"}

    # every fit counts as stopped at the limit when the limit is 1: each is run on and rescored
    monkeypatch.setattr(pp, "LBFGS_STEPS", 1)
    check = pp.convergence_check(res, out=tmp_path, steps=50, log=lambda s: None)
    assert set(check) == {f"{m}_{v}" for m in ("panns", "r18v3", "r18mel", "rand") for v in ("ce", "bal")}
    for name, c in check.items():
        assert c["reported"]["top1"] == pytest.approx(b["all"][name]["top1"]["value"], abs=1e-3)
        assert c["val_predictions_changed"] <= 3 and set(c["run_on"]) == {"top1", "species_top1", "recordist_top1"}
    monkeypatch.setattr(pp, "LBFGS_STEPS", 10_000)
    assert pp.convergence_check(res, out=tmp_path, log=lambda s: None) == {}


def test_analyse_refuses_embeddings_of_another_population(tmp_path, monkeypatch):
    f1, eco, _ = fake_populations()
    for name, pop in (("fold1", f1), ("eco", eco)):
        ids = np.array(pop["ids"][::-1])
        np.savez(tmp_path / f"{name}_logmel.npz", ids=ids, panns=np.zeros((len(ids), 4), np.float32))
        np.savez(tmp_path / f"{name}_v3.npz", ids=ids, r18v3=np.zeros((len(ids), 4), np.float32))
    monkeypatch.setattr(pp, "fold1_population", lambda: f1)
    monkeypatch.setattr(pp, "eco_population", lambda: eco)
    with pytest.raises(SystemExit):
        pp.analyse(n_boot=5, out=tmp_path, log=lambda s: None)
