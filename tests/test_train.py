"""Training: window index, inputs, recording-balanced and pair sampling, losses, labels."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import data as md  # noqa: E402
from model import train as tr  # noqa: E402
from model.cnn import ChirpCNN, EnvCNN, RhythmCNN, RhythmHead, SpeciesRhythmCNN, SpeciesRhythmHead  # noqa: E402


def rec(k, y, species="A", person="p", group="g"):
    return {"recording_id": k, "y": float(y), "species": species, "person": person, "group": group,
            "genus": "G", "family": "F"}


def write_scored(splits, name="toy", drop=()):
    """The scored list beside a split file: its val and test rows, less `drop`."""
    rows = [r for r in csv.DictReader(open(splits / f"{name}.csv"))
            if r["split"] in ("val", "test") and r["recording_id"] not in drop]
    (splits / "scored").mkdir(exist_ok=True)
    with open(splits / "scored" / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "split"])
        w.writerows([(r["recording_id"], r["split"]) for r in rows])


# ---------- a tiny fake dataset on disk ----------

@pytest.fixture
def fake(tmp_path, monkeypatch):
    spectro = tmp_path / "spectrograms"
    spectro.mkdir()
    rng = np.random.default_rng(0)
    # shard 0: 5 windows from 3 recordings; bg rows per recording
    np.save(spectro / "spec_00000.npy", rng.normal(-60, 5, (5, 129, 40)).astype(np.float16))
    np.save(spectro / "env_00000.npy", np.abs(rng.normal(0, 0.1, (5, 10_000))).astype(np.float16))
    oenv = rng.normal(-50, 5, (5, 8, 10_000)).astype(np.float16)
    oenv[:, 7] = np.nan                                       # a band some recordings lack
    np.save(spectro / "oenv_00000.npy", oenv)
    np.save(spectro / "bg_00000.npy", np.full((3, 129), -70, np.float16))
    clips = tmp_path / "clips.csv"
    cols = ["clip_id", "recording_id", "shard", "index", "bg_index", "excess_p99_db", "digital_silence_frac"]
    rows = [("XC1_00", "XC1", 0, 0, 0, 20, 0), ("XC1_01", "XC1", 0, 1, 0, 20, 0),
            ("XC1_02", "XC1", 0, 2, 0, 2, 0),                 # background window: not used
            ("XC2_00", "XC2", 0, 3, 1, 20, 0), ("XC3_00", "XC3", 0, 4, 2, 20, 0)]
    with open(clips, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    splits = tmp_path / "splits"
    splits.mkdir()
    with open(splits / "toy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "split", "drop_reason"])
        w.writerows([("XC1", "train", ""), ("XC2", "train", ""), ("XC3", "val", ""), ("XC4", "train", "")])
    monkeypatch.setattr(md, "SPLITS", splits)
    write_scored(splits)
    records = {k: rec(k, y) for k, y in (("XC1", 10), ("XC2", 20), ("XC3", 30), ("XC4", 40))}
    return spectro, clips, records


def test_index_uses_song_windows_of_listed_recordings(fake):
    spectro, clips, records = fake
    ix = md.Index("toy", clips, records, spectro)
    assert [r["recording_id"] for r in ix.records["train"]] == ["XC1", "XC2"]   # XC4 has no windows
    assert [r["recording_id"] for r in ix.records["val"]] == ["XC3"]
    assert len(ix.rec_items["XC1"]) == 2                                          # background left out
    assert [ix.item_rec[i] for i in ix.windows("train")] == ["XC1", "XC1", "XC2"]


def test_val_is_the_val_rows_of_the_scored_list(fake):
    """A split-file val row that the scored list leaves out (an untrained species) is not used
    for early stopping; train rows come from the split file whatever the list says."""
    spectro, clips, records = fake
    write_scored(md.SPLITS, drop={"XC3"})
    ix = md.Index("toy", clips, records, spectro)
    assert ix.records["val"] == []
    assert [r["recording_id"] for r in ix.records["train"]] == ["XC1", "XC2"]


def test_split_sha_covers_the_scored_list_and_matches_the_baselines(fake, monkeypatch):
    """Evaluation refuses a run whose split_sha differs from the baselines' for the same file,
    so both sides must compute it the same way."""
    monkeypatch.setattr(tr.baselines, "load_rows", lambda: {})
    before = tr.split_sha("toy")
    assert tr.baselines.fingerprints("toy")["split_sha"] == before
    with open(md.SPLITS / "scored" / "toy.csv", "a") as f:
        f.write("XC9,test\n")                                # a test row edited in the list only
    after = tr.split_sha("toy")
    assert after != before
    assert tr.baselines.fingerprints("toy")["split_sha"] == after


def test_index_refuses_rows_past_the_end_of_a_shard(fake, tmp_path):
    spectro, clips, records = fake
    with open(clips, "a", newline="") as f:
        csv.writer(f).writerow(["XC2_01", "XC2", 0, 9, 1, 20, 0])
    with pytest.raises(SystemExit, match="rows"):
        md.Index("toy", clips, records, spectro)


def test_snapshot_is_frozen(fake, tmp_path):
    _, clips, _ = fake
    snap = md.snapshot_clips(clips, tmp_path / "run" / "clips.csv")
    with open(clips, "a") as f:
        f.write("XC9_00,XC9,0,0,0,20,0\n")
    md.snapshot_clips(clips, snap)
    assert "XC9" not in snap.read_text()


def test_inputs_and_standardisation(fake):
    spectro, clips, records = fake
    ix = md.Index("toy", clips, records, spectro)
    items = [ix.items[i] for i in ix.windows("train")]
    mean, std = md.norm_stats(items, "spec", spectro)
    assert mean.shape == (129,) and np.all(std > 0)
    x, i = md.Windows(ix.items, "spec", mean, std, spectro)[0]
    assert x.shape == (1, 129, 40) and x.dtype == torch.float32
    raw = np.load(spectro / "spec_00000.npy")[0].astype(np.float32) - np.float32(-70)
    assert np.allclose(x[0].numpy(), (raw - mean[:, None]) / std[:, None], atol=1e-4)
    mean, std = md.norm_stats(items, "env", spectro)
    x, _ = md.Windows(ix.items, "env", mean, std, spectro)[0]
    assert x.shape == (4, 10_000) and torch.isfinite(x).all()                    # NaN band not used


def test_env_db_floor():
    class M:
        def get(self, kind, shard):
            if kind == "env":
                return np.zeros((1, 10), np.float16)
            return np.zeros((1, 8, 10), np.float16)
    x = md.env_input(M(), (0, 0, 0))
    assert x.shape == (4, 10) and np.all(x[0] == md.ENV_FLOOR_DB)



def test_missing_band_reads_as_the_floor_not_nan(fake):
    """Regression check: a 15.6 kHz recording has no 8-16 kHz band (stored NaN, band 3, used by C)."""
    spectro, clips, records = fake
    oenv = np.load(spectro / "oenv_00000.npy")
    oenv[1, 3] = np.nan
    np.save(spectro / "oenv_00000.npy", oenv)
    ix = md.Index("toy", clips, records, spectro)
    items = [ix.items[i] for i in ix.windows("train")]
    x = md.env_input(md._Maps(spectro), items[1])
    assert np.isfinite(x).all() and np.all(x[3] == md.ENV_FLOOR_DB)
    mean, std = md.norm_stats(items, "env", spectro)
    assert np.isfinite(mean).all() and np.isfinite(std).all()


def test_norm_stats_refuse_non_finite_inputs(fake, monkeypatch):
    spectro, clips, records = fake
    ix = md.Index("toy", clips, records, spectro)
    items = [ix.items[i] for i in ix.windows("train")]
    monkeypatch.setitem(md.INPUTS, "env", lambda maps, it: np.full((4, 10), np.nan, np.float32))
    with pytest.raises(SystemExit, match="not finite"):
        md.norm_stats(items, "env", spectro)

# ---------- sampling ----------

def test_balanced_batches_weigh_recordings_equally():
    rec_windows = [list(range(0, 12)), [12], [13, 14]]      # 12, 1 and 2 windows
    s = md.BalancedBatches(rec_windows, n_draws=32 * 300, seed=0)
    owner = {i: r for r, w in enumerate(rec_windows) for i in w}
    counts = Counter(owner[i] for b in s for i in b)
    share = np.array([counts[r] for r in range(3)]) / sum(counts.values())
    assert np.allclose(share, 1 / 3, atol=0.02)
    assert len(s) == 300


def test_batches_repeat_per_epoch_and_change_between_epochs():
    s = md.BalancedBatches([list(range(10)), [10, 11]], n_draws=64, seed=3)
    s.set_epoch(0)
    a = list(s)
    assert a == list(s)
    s.set_epoch(1)
    assert a != list(s)


def test_pairs_come_from_one_cell_and_different_groups():
    records = [rec("a1", 10, "S", "p", "g1"), rec("a2", 12, "S", "p", "g2"), rec("a3", 13, "S", "p", "g2"),
               rec("b1", 20, "T", "q", "h1"), rec("b2", 25, "T", "q", "h2"),
               rec("c1", 30, "U", "r", "k1")]                  # a cell with one group: never paired
    rec_windows = [[i] for i in range(len(records))]
    s = md.PairBatches(rec_windows, records, n_draws=32 * 50, batch_size=32, n_pairs=8, seed=0)
    for b in s:
        assert len(b) == 32
        for j in range(16, 32, 2):
            r1, r2 = records[b[j]], records[b[j + 1]]
            assert (r1["species"], r1["person"]) == (r2["species"], r2["person"])
            assert r1["group"] != r2["group"]
            assert r1["species"] != "U"


def test_pairs_need_a_cell_with_two_groups():
    records = [rec("a1", 10, "S", "p", "g1"), rec("a2", 12, "S", "p", "g1")]
    with pytest.raises(SystemExit, match="2 leak groups"):
        md.PairBatches([[0], [1]], records, n_draws=64)


# ---------- losses and labels ----------

def test_b_loss_by_hand():
    pred = torch.tensor([10.0, 20.0, 11.0, 14.0])          # no singles, two pairs
    y = torch.tensor([12.0, 20.0, 10.0, 15.0])
    loss, ab, rel = tr.b_loss(pred, y, n_pairs=2, lam=1.0)
    assert ab == pytest.approx((2 + 0 + 1 + 1) / 4)
    # pairs (10,20) vs (12,20): diffs -10 vs -8 -> 2; (11,14) vs (10,15): -3 vs -5 -> 2
    assert rel == pytest.approx(2.0)
    assert float(loss) == pytest.approx(ab + rel)


def test_relative_term_ignores_a_shared_offset():
    y = torch.tensor([10.0, 20.0, 15.0, 25.0])
    _, _, rel = tr.b_loss(y + 7.0, y, n_pairs=2, lam=1.0)
    assert rel == pytest.approx(0.0)


def test_shuffled_labels_permute_train_only(fake):
    spectro, clips, records = fake
    ix = md.Index("toy", clips, records, spectro)
    true = tr.labels(ix, records, False)
    shuf = tr.labels(ix, records, True)
    train = [r["recording_id"] for r in ix.records["train"]]
    assert sorted(shuf[k] for k in train) == sorted(true[k] for k in train)
    assert shuf["XC3"] == true["XC3"]
    assert shuf == tr.labels(ix, records, True)               # fixed seed


# ---------- networks ----------

def test_network_shapes():
    assert ChirpCNN()(torch.zeros(2, 1, 129, 96)).shape == (2,)
    assert EnvCNN()(torch.zeros(2, 4, 10_000)).shape == (2,)
    assert RhythmCNN()(torch.zeros(2, 1, 129, 96)).shape == (2,)
    assert SpeciesRhythmCNN([0, 0, 1], [20.0, 22.0, 25.0])(torch.zeros(2, 1, 129, 96)).shape == (2,)


def test_species_head_by_hand():
    """temperature = sum_s p(s) [A(s) + sum_k (family slope + species adjustment)(s, k) r_k]; rhythm off -> A."""
    head = SpeciesRhythmHead([0, 1, 1], [20.0, 22.0, 25.0], K=2)
    with torch.no_grad():
        head.Bfam.copy_(torch.tensor([[1.0, 2.0], [3.0, -1.0]]))
        head.Boff.copy_(torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.0]]))
    f = torch.randn(3, 128, 40)
    p = torch.eye(3)
    r = torch.tensor([[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]])
    t, logits, _ = head(f, p=p, r=r)
    assert t.tolist() == pytest.approx([20 + 1 + 2, 22 + 3.5 * 2, 25 - 3])
    assert head(f, p=p, r=torch.zeros(3, 2))[0].tolist() == pytest.approx([20, 22, 25])
    assert logits.shape == (3, 3)
    mix = torch.tensor([[0.5, 0.5, 0.0]])
    assert head(f[:1], p=mix, r=r[:1])[0].item() == pytest.approx(0.5 * (20 + 3) + 0.5 * (22 + 3.5 - 1))


def test_species_baselines_shrink_toward_the_family():
    rows = [rec("a", 10, species="X") | {"family": "F"}, rec("b", 20, species="Y") | {"family": "F"},
            rec("c", 20, species="Y") | {"family": "F"}, rec("d", 30, species="Z") | {"family": "G"}]
    t = tr.species_table(rows, {r["recording_id"]: r["y"] for r in rows})
    assert t["species"] == ["X", "Y", "Z"] and t["families"] == ["F", "G"] and t["fam_of_species"] == [0, 0, 1]
    fam_f = 50 / 3
    assert t["base"] == pytest.approx([(10 + 5 * fam_f) / 6, (40 + 5 * fam_f) / 7, 30])


def test_rhythm_head_reads_autocorrelation_by_hand():
    torch.manual_seed(0)
    head = RhythmHead()
    f = torch.randn(1, 128, 215)
    seen = {}
    head.out.register_forward_hook(lambda m, i, o: seen.update(z=i[0]))
    head(f)
    h = head.proj(f)[0].detach().numpy()
    h = h - h.mean(axis=1, keepdims=True)
    for c, lag in ((0, 1), (5, 40), (15, 107)):
        want = (h[c, :-lag] * h[c, lag:]).sum() / (h[c] ** 2).sum()
        assert seen["z"][0, c * 107 + lag - 1].item() == pytest.approx(want, abs=1e-4)
    assert torch.allclose(seen["z"][0, -128:], f.mean(dim=2)[0])


def test_rhythm_head_sees_a_period_far_beyond_the_listener():
    """A channel that repeats every 20 steps (about 0.47 s) peaks at lag 20, not at 19 or 21."""
    head = RhythmHead()
    with torch.no_grad():
        head.proj.weight.zero_(); head.proj.bias.zero_(); head.proj.weight[0, 0, 0] = 1
    f = torch.zeros(1, 128, 215)
    f[0, 0, ::20] = 1
    seen = {}
    head.out.register_forward_hook(lambda m, i, o: seen.update(z=i[0]))
    head(f)
    ac = seen["z"][0, :107]
    assert ac[19] > ac[18] and ac[19] > ac[20]


# ---------- safeguards ----------

@pytest.fixture
def runset(tmp_path, monkeypatch):
    """5 train recordings with 14 song windows each (2 batches of 32) and 1 val recording."""
    spectro = tmp_path / "spectrograms"
    spectro.mkdir()
    rng = np.random.default_rng(0)
    n = 74
    np.save(spectro / "spec_00000.npy", rng.normal(-60, 5, (n, 129, 16)).astype(np.float16))
    np.save(spectro / "env_00000.npy", np.abs(rng.normal(0, 0.1, (n, 10_000))).astype(np.float16))
    np.save(spectro / "oenv_00000.npy", rng.normal(-50, 5, (n, 8, 10_000)).astype(np.float16))
    np.save(spectro / "bg_00000.npy", np.full((6, 129), -70, np.float16))
    clips = tmp_path / "clips.csv"
    cols = ["clip_id", "recording_id", "shard", "index", "bg_index", "excess_p99_db", "digital_silence_frac"]
    rows, i = [], 0
    for r in range(6):
        for j in range(14 if r < 5 else 4):
            rows.append((f"XC{r}_{j:02d}", f"XC{r}", 0, i, r, 20, 0))
            i += 1
    with open(clips, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    splits = tmp_path / "splits"
    splits.mkdir()
    with open(splits / "toy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "split", "drop_reason"])
        w.writerows([(f"XC{r}", "train" if r < 5 else "val", "") for r in range(6)])
    records = {f"XC{r}": dict(rec(f"XC{r}", 10 + 3 * r, species="AB"[r % 2], group=f"g{r}"),
                              month="7", country="IT", time="22:00", native_sr="44100") for r in range(6)}
    monkeypatch.setattr(md, "SPLITS", splits)
    write_scored(splits)
    monkeypatch.setattr(md, "SPECTRO", spectro)
    monkeypatch.setattr(tr.baselines, "load_rows", lambda: dict(records))
    monkeypatch.setattr(tr, "epoch_cap", lambda path=None: 3)
    out = tmp_path / "runs"

    def train(*extra, model="A"):
        return tr.main(["--split", "toy", "--model", model, "--clips", str(clips), "--out", str(out),
                        "--workers", "0", "--device", "cpu", *extra])
    return train, out


class NaNAfter(ChirpCNN):
    """Returns NaN from the k-th training forward pass on (2 passes per epoch here)."""
    k = 0

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        out = super().forward(x)
        if self.training:
            self.calls += 1
            if self.calls > NaNAfter.k:
                return out * float("nan")
        return out


def test_formal_run_is_done_and_cannot_run_again(runset):
    train, out = runset
    assert train() == "done"
    e = tr.read_manifest(out)["toy_A_s0"]
    assert e["status"] == "done" and e["epochs"] == 3 and e["formal"]
    assert set(e["fingerprints"]) == {"code_sha", "inputs_sha", "records_sha", "clips_sha", "split_sha", "config_sha"}
    with pytest.raises(SystemExit, match="marked done"):
        train()
    with pytest.raises(SystemExit, match="marked done"):
        train("--resume")


def test_rhythm_cnn_starts_from_a_trained_listener_and_head(runset, tmp_path):
    train, out = runset
    assert train() == "done"
    head = tmp_path / "head.pt"
    torch.manual_seed(1)
    torch.save(RhythmHead().state_dict(), head)
    a_ck = out / "toy_A_s0" / "last.pt"
    assert train("--init-from", str(a_ck), "--init-head", str(head), "--lr", "1e-4", model="R") == "smoke"
    info = json.loads((out / "toy_R_s0" / "run.json").read_text())
    assert not info["formal"] and info["settings"]["lr"] == 1e-4
    assert info["settings"]["init_from"] == tr.file_sha(a_ck) and info["settings"]["init_head"] == tr.file_sha(head)
    assert np.isfinite(info["start_val_species_mae"])
    h = [json.loads(x) for x in (out / "toy_R_s0" / "history.jsonl").read_text().splitlines()]
    assert h[0]["lr"] == pytest.approx(1e-4) and h[-1]["lr"] == pytest.approx(1e-5)


def test_rhythm_start_reproduces_the_loaded_weights(runset, tmp_path):
    """Loading takes the listener by name and the whole head: the started model equals one built by hand."""
    train, out = runset
    assert train() == "done"
    a = torch.load(out / "toy_A_s0" / "last.pt", weights_only=False)["model"]
    torch.manual_seed(2)
    hd = RhythmHead().state_dict()
    m = RhythmCNN()
    m.load_state_dict({**{k: v for k, v in a.items() if k.startswith("features.")}, **{"head." + k: v for k, v in hd.items()}})
    m.eval()
    x = torch.randn(3, 1, 129, 16)
    ref = m(x)
    m2 = RhythmCNN()
    missing, unexpected = m2.load_state_dict({k: v for k, v in a.items() if k.startswith("features.")}, strict=False)
    assert not unexpected and all(k.startswith("head.") for k in missing)
    m2.head.load_state_dict(hd)
    m2.eval()
    assert torch.allclose(m2(x), ref)


def test_species_cnn_trains_from_a_listener_and_a_probe_head(runset, tmp_path):
    train, out = runset
    assert train() == "done"
    head = SpeciesRhythmHead([0, 0], [20.0, 20.0]).state_dict()
    for k in ("fam", "A0"):
        head.pop(k)                                     # a probe-trained head has no buffers
    path = tmp_path / "shead.pt"
    torch.save(head, path)
    assert train("--init-from", str(out / "toy_A_s0" / "last.pt"), "--init-head", str(path), "--lr", "1e-4",
                 model="S") == "smoke"
    info = json.loads((out / "toy_S_s0" / "run.json").read_text())
    assert info["species"]["species"] == ["A", "B"] and info["species_loss"]["ce_weight"] == tr.CE_W
    assert np.isfinite(info["start_val_species_mae"])
    h = [json.loads(x) for x in (out / "toy_S_s0" / "history.jsonl").read_text().splitlines()]
    assert all(np.isfinite(x["species_ce"]) and np.isfinite(x["temp_l1"]) for x in h)


def test_init_options_are_for_model_r_only(runset):
    train, _ = runset
    with pytest.raises(SystemExit):
        train("--init-from", "x.pt")


def test_lr_follows_the_cosine_schedule(runset):
    assert tr.lr_at(0, 20) == pytest.approx(3e-4)
    assert tr.lr_at(9, 20) == pytest.approx(1.67e-4, rel=1e-2)
    assert tr.lr_at(19, 20) == pytest.approx(1e-5)
    rates = [tr.lr_at(e, 20) for e in range(20)]
    assert all(a > b for a, b in zip(rates, rates[1:]))
    train, out = runset
    assert train() == "done"
    h = [json.loads(x) for x in (out / "toy_A_s0" / "history.jsonl").read_text().splitlines()]
    assert [x["lr"] for x in h] == pytest.approx([3e-4, 1.55e-4, 1e-5])
    assert json.loads((out / "toy_A_s0" / "run.json").read_text())["settings"]["lr_min"] == 1e-5


def test_resume_matches_a_straight_run(runset, tmp_path, monkeypatch):
    """A run that crashes after epoch 1 and resumes trains epoch 2 exactly as a straight run does,
    at the same learning rate."""
    train, out = runset
    straight_out = tmp_path / "straight"
    train("--out", str(straight_out))
    straight = [json.loads(x) for x in (straight_out / "toy_A_s0" / "history.jsonl").read_text().splitlines()]
    w_straight = torch.load(straight_out / "toy_A_s0" / "last.pt", weights_only=False)["model"]

    real, calls = tr.write_best, []

    def crash_after_epoch_1(*a):
        calls.append(1)
        if len(calls) == 2:                                 # last.pt for epoch 1 is already saved
            raise RuntimeError("crash")
        return real(*a)
    monkeypatch.setattr(tr, "write_best", crash_after_epoch_1)
    with pytest.raises(RuntimeError, match="crash"):
        train()
    monkeypatch.setattr(tr, "write_best", real)
    assert "toy_A_s0" not in tr.read_manifest(out)
    assert train("--resume") == "done"
    resumed = [json.loads(x) for x in (out / "toy_A_s0" / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in resumed] == [0, 1, 2]
    assert [h["lr"] for h in resumed] == pytest.approx([h["lr"] for h in straight])
    assert [h["val_species_mae"] for h in resumed] == pytest.approx([h["val_species_mae"] for h in straight])
    w = torch.load(out / "toy_A_s0" / "last.pt", weights_only=False)["model"]
    assert all(torch.allclose(w[k].float(), w_straight[k].float()) for k in w)


def test_resume_refuses_a_different_epoch_cap_or_changed_inputs(runset, monkeypatch):
    train, out = runset
    monkeypatch.setattr(tr, "epoch_cap", lambda path=None: 5)
    train("--epochs", "1")
    with pytest.raises(SystemExit, match="epochs_cap"):
        train("--resume", "--epochs", "2")
    monkeypatch.setattr(tr, "inputs_sha", lambda index, y: "changed")
    with pytest.raises(SystemExit, match="inputs_sha"):
        train("--resume", "--epochs", "1")


def test_resume_refuses_an_edited_scored_list(runset):
    """An edit to test rows changes nothing training consumes (inputs_sha), so resume must
    compare split_sha itself."""
    train, out = runset
    train("--epochs", "1")
    with open(md.SPLITS / "scored" / "toy.csv", "a") as f:
        f.write("XC9,test\n")
    with pytest.raises(SystemExit, match="split_sha"):
        train("--resume", "--epochs", "1")


def test_best_pt_keeps_the_best_epoch_when_val_worsens(runset, monkeypatch):
    """best.pt is written every epoch but changes only when val species-balanced MAE improves."""
    train, out = runset
    real = tr.evaluate

    def scripted(vals):
        it = iter(vals)

        def evaluate(*a):
            _, pooled, rows = real(*a)
            return next(it), pooled, rows
        return evaluate

    monkeypatch.setattr(tr, "evaluate", scripted([3.0, 2.0, 2.5]))   # improves, then worsens
    real_save, per_epoch = tr.save_atomic, []

    def save_atomic(obj, path):
        if path.name == "last.pt":                          # this epoch's weights, as trained
            per_epoch.append({k: v.detach().cpu().clone() for k, v in obj["model"].items()})
        return real_save(obj, path)
    monkeypatch.setattr(tr, "save_atomic", save_atomic)
    assert train() == "done"
    best = torch.load(out / "toy_A_s0" / "best.pt", weights_only=False)
    last = torch.load(out / "toy_A_s0" / "last.pt", weights_only=False)["model"]
    assert best["epoch"] == 1 and best["val_species_mae"] == 2.0 and len(per_epoch) == 3
    assert not all(torch.allclose(best["model"][k].float(), last[k].float()) for k in last)
    assert all(torch.allclose(best["model"][k].float(), per_epoch[1][k].float()) for k in per_epoch[1])


def test_resume_refuses_a_different_max_batches(runset):
    """Regression check: a run resumed with --max-batches must not end on capped epochs."""
    train, out = runset
    train("--epochs", "1")
    with pytest.raises(SystemExit, match="max_batches"):
        train("--resume", "--epochs", "1", "--max-batches", "1")


def test_formal_start_refuses_a_different_data_snapshot(runset, monkeypatch):
    """Regression check: refuse at the start, not after hours of training."""
    train, out = runset
    assert train() == "done"
    monkeypatch.setattr(tr, "records_sha", lambda records: "other snapshot")
    with pytest.raises(SystemExit, match="records_sha differs"):
        train(model="C")


def test_fresh_start_clears_what_a_failed_start_left(runset):
    """Regression check: a stale norm.npz (say NaN) or clips snapshot is not reused."""
    train, out = runset
    run = out / "toy_A_s0"
    run.mkdir(parents=True)
    np.savez(run / "norm.npz", mean=np.full(129, np.nan, np.float32), std=np.ones(129, np.float32))
    (run / "clips.csv").write_text("clip_id,recording_id,shard,index,bg_index,excess_p99_db,digital_silence_frac\n")
    assert train() == "done"
    assert np.isfinite(np.load(run / "norm.npz")["mean"]).all()
    assert len((run / "clips.csv").read_text().splitlines()) > 1


def test_smoke_settings_are_refused_in_the_formal_folder(runset, monkeypatch):
    """Smoke-test settings are refused in the formal output folder."""
    train, out = runset
    monkeypatch.setattr(tr, "OUT", out)
    with pytest.raises(SystemExit, match="refused in"):
        train("--max-batches", "1")
    assert train() == "done"


def test_smoke_runs_never_block_a_formal_name(runset):
    train, out = runset
    assert train("--max-batches", "1") == "smoke"
    import shutil
    shutil.rmtree(out / "toy_A_s0")
    assert train() == "done"


def test_nan_at_epoch_1_keeps_epoch_0_and_marks_diverged(runset, monkeypatch):
    train, out = runset
    NaNAfter.k = 2
    monkeypatch.setattr(tr, "ChirpCNN", NaNAfter)
    assert train() == "diverged"
    ck = torch.load(out / "toy_A_s0" / "last.pt", weights_only=False)
    assert ck["state"]["epoch"] == 1 and all(torch.isfinite(v.float()).all() for v in ck["model"].values())
    assert len((out / "toy_A_s0" / "history.jsonl").read_text().splitlines()) == 1
    with pytest.raises(SystemExit, match="marked diverged"):
        train("--resume")


def test_nan_at_epoch_0_leaves_no_checkpoint(runset, monkeypatch):
    train, out = runset
    NaNAfter.k = 0
    monkeypatch.setattr(tr, "ChirpCNN", NaNAfter)
    assert train() == "diverged"
    assert not list((out / "toy_A_s0").glob("*.pt"))
    assert tr.read_manifest(out)["toy_A_s0"]["best"] is None


def test_one_rerun_only_and_only_after_a_failure(runset, monkeypatch):
    train, out = runset
    with pytest.raises(SystemExit, match="--rerun needs"):
        train("--rerun")
    NaNAfter.k = 0
    monkeypatch.setattr(tr, "ChirpCNN", NaNAfter)
    train()
    assert train("--rerun") == "diverged"                   # the rerun fails too
    m = tr.read_manifest(out)
    assert m["toy_A_s0"]["status"] == "diverged" and m["toy_A_s0_r1"]["status"] == "diverged"
    assert json.loads((out / "toy_A_s0_r1" / "run.json").read_text())["train_seed"] == 100
    with pytest.raises(SystemExit, match="marked diverged"):
        train("--rerun")
    assert (out / "toy_A_s0" / "run.json").exists()         # the failed original is kept


def test_u2_uses_epoch_means():
    assert not tr.u2([4.0])
    assert tr.u2([4.0, 3.0, 4.8])                            # 1.6 x the lowest earlier mean
    assert not tr.u2([4.0, 3.0, 4.2])                        # 1.4 x
    assert not tr.u2([4.0, 3.0, 2.0])


def test_flags():
    h = [{"val_species_mae": v} for v in (4.0, 3.0, 3.5, 3.2)]
    f = tr.flags(h)
    assert f["best_epoch"] == 1 and f["early_best"]
    assert f["val_swing"] == pytest.approx(0.5 / 3.0)


def test_config_sha_ignores_the_budget(tmp_path):
    a = {"W": 256, "budget": {"epoch_cap": 20}}
    b = {"W": 256, "budget": {"epoch_cap": 30}}
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    assert tr.config_sha(tmp_path / "a.json") == tr.config_sha(tmp_path / "b.json")
    (tmp_path / "b.json").write_text(json.dumps({"W": 512, "budget": {}}))
    assert tr.config_sha(tmp_path / "a.json") != tr.config_sha(tmp_path / "b.json")


# ---------- background controls (claim 2c) ----------

@pytest.fixture
def mixed(tmp_path, monkeypatch):
    """Train XC1: 3 song + 2 low-song + 1 silent; XC2: 1 song + 4 low-song; XC3: song only;
    XC4: low-song only. Val XC5: 2 song + 1 low-song."""
    spectro = tmp_path / "spectrograms"
    spectro.mkdir()
    plan = {"XC1": [20, 20, 20, 5, 5, "silent"], "XC2": [20, 5, 5, 5, 5], "XC3": [20, 20],
            "XC4": [5, 5], "XC5": [20, 20, 5]}
    rows, i = [], 0
    for r, (k, ws) in enumerate(plan.items()):
        for j, w in enumerate(ws):
            silent = w == "silent"
            rows.append((f"{k}_{j:02d}", k, 0, i, r, 2 if silent else w, 0.9 if silent else 0))
            i += 1
    rng = np.random.default_rng(0)
    np.save(spectro / "spec_00000.npy", rng.normal(-60, 5, (i, 129, 16)).astype(np.float16))
    np.save(spectro / "env_00000.npy", np.abs(rng.normal(0, 0.1, (i, 100))).astype(np.float16))
    np.save(spectro / "oenv_00000.npy", rng.normal(-50, 5, (i, 8, 100)).astype(np.float16))
    np.save(spectro / "bg_00000.npy", np.full((len(plan), 129), -70, np.float16))
    clips = tmp_path / "clips.csv"
    with open(clips, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "recording_id", "shard", "index", "bg_index", "excess_p99_db",
                    "digital_silence_frac"])
        w.writerows(rows)
    splits = tmp_path / "splits"
    splits.mkdir()
    with open(splits / "toy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "split", "drop_reason"])
        w.writerows([(k, "val" if k == "XC5" else "train", "") for k in plan])
    monkeypatch.setattr(md, "SPLITS", splits)
    write_scored(splits)
    records = {k: rec(k, 10 + r) for r, k in enumerate(plan)}
    return spectro, clips, records, rows


def test_bg_index_holds_only_low_song_windows(mixed):
    spectro, clips, records, rows = mixed
    ix = md.Index("toy", clips, records, spectro, control="bg")
    assert [r["recording_id"] for r in ix.records["train"]] == ["XC1", "XC2"]
    assert [r["recording_id"] for r in ix.records["val"]] == ["XC5"]
    excess = {row[3]: (row[5], row[6]) for row in rows}
    for item in ix.items:
        e, silence = excess[item[1]]
        assert e < 13 and silence < 0.5                     # no song, no mostly-silent window


def test_bg_and_matched_share_recordings_and_counts(mixed):
    spectro, clips, records, _ = mixed
    bg = md.Index("toy", clips, records, spectro, control="bg")
    ma = md.Index("toy", clips, records, spectro, control="matched")
    song = md.Index("toy", clips, records, spectro)
    for part in ("train", "val"):
        assert [r["recording_id"] for r in bg.records[part]] == [r["recording_id"] for r in ma.records[part]]
    counts = {k: len(v) for k, v in bg.rec_items.items()}
    assert counts == {k: len(v) for k, v in ma.rec_items.items()} == {"XC1": 2, "XC2": 1, "XC5": 1}
    assert set(ma.items) <= set(song.items)
    again = md.Index("toy", clips, records, spectro, control="bg")
    assert again.items == bg.items                         # fixed draw


def test_matched_draws_depend_only_on_seed_and_recording():
    wins = {"XC1": {"song": [(0, i, 0) for i in range(6)], "low_song": [(0, 9, 0), (0, 10, 0)]},
            "XC2": {"song": [(0, 20, 1)], "low_song": [(0, 21, 1)]}}
    a = md.matched(wins, seed=0)
    b = md.matched({"XC1": wins["XC1"]}, seed=0)
    assert a["XC1"] == b["XC1"] and len(a["XC1"]["song"]) == 2
    draws = {tuple(md.matched(wins, seed=s)["XC1"]["song"]) for s in range(20)}
    assert len(draws) > 1


def test_control_is_for_model_a_with_true_labels():
    with pytest.raises(SystemExit):
        tr.parse(["--split", "x", "--model", "C", "--control", "bg", "--epochs", "1"])
    a = tr.parse(["--split", "x", "--model", "A", "--control", "matched", "--seed", "0", "--epochs", "1"])
    assert tr.run_name(a) == "x_A_s0_matched"
