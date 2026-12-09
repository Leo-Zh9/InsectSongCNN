"""Frozen-feature probe: PANNs Cnn14 (AudioSet) against ImageNet ResNet-18, for naming species on new recordists.

    uv run --offline python -m model.pretrained_probe check                      # port sanity check
    uv run --offline python -m model.pretrained_probe calibrate                  # level offset, input scaling
    uv run --offline python -m model.pretrained_probe embed --pop fold1 [--device mps] [--limit 50]
    uv run --offline python -m model.pretrained_probe embed --pop eco [--device mps]
    uv run --offline python -m model.pretrained_probe analyse                    # CPU: classifiers, tables
    uv run --offline python -m model.pretrained_probe converge                   # CPU: fits that hit the limit

Design, results and caveats: experiments/pretrained_probe/README.md. No network is trained here: frozen forward
passes, then a linear classifier (and a small MLP) on per-recording embeddings.

Populations: fold-1 train and val (score_flagship.populations, the v3 cache) and ECO-train. Locked-test and
ECO-test recordings are never read: the fold-1 ids come from the train and val parts only and are checked
against the split file; ECO rows whose eco_part is not train are skipped as the index files are read.

Weights: data/.cache/pretrained/panns/cnn14.npz, written by model/panns_convert.py from the official PANNs
release (Kong et al. 2020, Zenodo record 3987831) and read here with allow_pickle=False. Cnn14 below mirrors
the checkpoint's key names, so every key must load (strict). Its frontend is the checkpoint's own STFT kernels
and mel filterbank: 32 kHz, window 1024, hop 320, centred with reflect padding, power 2, 64 mel bins 50 Hz to
14 kHz, 10 log10 with ref 1 and amin 1e-10.

Approximated input (fold-1 audio is not on disk). From the saved linear spectrograms (44.1 kHz, Hann 256,
hop 64, 129 bins 172.27 Hz apart, dB re a full-scale sine, floor -100 dB, 5 s windows of 3,442 frames):
- dB -> power;
- frequency: mel_from_linear = melW^T L, where L (513 x 129) linearly interpolates a function sampled at our
  129 bin centres onto PANNs' 513 bin centres (31.25 Hz apart; all lie below our top bin). That is the
  checkpoint's mel filterbank applied to our power spectrum after linear interpolation in power;
- time: PANNs frame k of a segment is centred at 10 k ms; it gets the mean of our frames (centres
  (64 t + 128) / 44,100 s) weighted by the squared PANNs Hann window (32 ms) at their centre times, weights
  normalised to sum 1 (so the edge frames use the half window that exists, as reflect padding would);
- level: one scalar offset in dB, the median of (native log-mel - approximated log-mel) over frames and mel
  bins of a seeded sample of ECO-train recordings (calibrate), then the floor of -100 dB as amin gives.

Segments (the same audio for every model): a recording's song windows (the v3 cache rows, at most 12, from its
first 60 s). The log-mel models get adjacent song windows joined in pairs to 10 s segments; a window without an
adjacent partner is a 5 s segment. The v3-input ResNet-18 gets the same windows one by one, as v3 does. A
recording's embedding is the mean over its segments (or windows).

Models: panns (Cnn14, 2048-d fc1 output after ReLU), rand (Cnn14 with PANNs' initialisation, seed 0, BatchNorm
at its initial statistics), r18mel (ImageNet ResNet-18 on the same log-mel, standardised by a scalar train mean
and std, one channel with conv1's RGB filters summed, which equals repeating the channel; 512-d global average
of layer4), r18v3 (ImageNet ResNet-18 exactly as flagship.Flagship builds it for an untrained v3: 2 channels,
flagship.load_imagenet, the cache's centre crop and standardisation; 512-d global average of layer4). All
BatchNorm layers use their stored statistics (eval mode).
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import baselines, diag_probes as dp
from model import flagship as fl
from model import score_flagship as sf
from model import score_split as ss
from model.train_flagship import POVEDA, recordist

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PANNS_NPZ = DATA / ".cache" / "pretrained" / "panns" / "cnn14.npz"
OUT = DATA / ".cache" / "analysis" / "pretrained_probe"
EXP = ROOT / "experiments" / "pretrained_probe"
SPECTRO = DATA / "spectrograms"
ECO = DATA / ".cache" / "eco"
SPLIT_FILE = DATA / "splits" / f"{sf.SPLIT}.csv"

P_SR, P_NFFT, P_HOP, P_MELS, AMIN = 32_000, 1024, 320, 64, 1e-10
P_FMIN, P_FMAX = 50.0, 14_000.0
SR, NFFT, HOP, N_BINS, CLIP_T, CLIP_S, MAX_S = 44_100, 256, 64, 129, 3442, 5, 60
FLOOR_DB = -100.0
MAX_SEGMENTS = 6
CALIB_RECORDINGS, CALIB_SEED = 300, 0
FOLDS, FOLD_SEED = 5, 0
L2_GRID = tuple(10.0 ** e for e in range(-6, 0))      # mean CE + l2 x |W|^2
L2_MIN, L2_MAX = 1e-8, 1e2                            # the grid grows a decade at a time while the best is at an edge
ECO_L2 = dp.L2                                        # part A: the diagnostics probes' fixed strength
LBFGS_STEPS = 500
MLP_HIDDEN, MLP_EPOCHS, MLP_BATCH, MLP_LR, MLP_SEED = 512, 100, 256, 1e-3, 0
N_BOOT = 2000
HF_HZ = 14_000.0
LOGMEL_MODELS = ("panns", "rand", "r18mel")
NATIVE_MODELS = ("panns_native", "r18mel_native")
# AudioSet class indices, from memory of the AudioSet class list (not on disk, so unverified here)
AUDIOSET_NAMED = {0: "Speech", 126: "Insect", 127: "Cricket", 128: "Mosquito", 130: "Buzz", 137: "Music",
                  500: "Silence"}


# ---------- Cnn14 ----------

class _Stft(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_real = nn.Conv1d(1, P_NFFT // 2 + 1, P_NFFT, P_HOP, bias=False)
        self.conv_imag = nn.Conv1d(1, P_NFFT // 2 + 1, P_NFFT, P_HOP, bias=False)


class _Spectrogram(nn.Module):
    """B x L wave -> B x T x 513 power, centred frames with reflect padding (T = 1 + L // 320)."""

    def __init__(self):
        super().__init__()
        self.stft = _Stft()

    def forward(self, wave):
        x = F.pad(wave[:, None], (P_NFFT // 2, P_NFFT // 2), mode="reflect")
        return (self.stft.conv_real(x) ** 2 + self.stft.conv_imag(x) ** 2).transpose(1, 2)


class _Logmel(nn.Module):
    def __init__(self):
        super().__init__()
        self.melW = nn.Parameter(torch.zeros(P_NFFT // 2 + 1, P_MELS), requires_grad=False)

    def forward(self, power):
        return 10.0 * torch.log10(torch.clamp(power @ self.melW, min=AMIN))    # ref 1: nothing to subtract


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x, pool):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool) if pool > 1 else x


class Cnn14(nn.Module):
    """PANNs Cnn14. Parameter names match the released checkpoint. Blocks 1 to 5 end in 2 x 2 average pooling,
    block 6 does not pool; then mean over mel, max plus mean over time, fc1 with ReLU (the embedding), and the
    527-class AudioSet head."""

    CHANNELS = (64, 128, 256, 512, 1024, 2048)

    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = _Spectrogram()
        self.logmel_extractor = _Logmel()
        self.bn0 = nn.BatchNorm2d(P_MELS)
        c_in = 1
        for i, c in enumerate(self.CHANNELS):
            setattr(self, f"conv_block{i + 1}", ConvBlock(c_in, c))
            c_in = c
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, 527)

    def logmel(self, wave):
        """B x L wave at 32 kHz (floats in [-1, 1]) -> B x T x 64 log-mel in dB."""
        return self.logmel_extractor(self.spectrogram_extractor(wave))

    def forward(self, logmel):
        """B x T x 64 log-mel -> (2048-d embedding, 527 AudioSet logits)."""
        x = self.bn0(logmel[:, None].transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, f"conv_block{i + 1}")(x, 2 if i < 5 else 1)
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        emb = F.relu(self.fc1(x))
        return emb, self.fc_audioset(emb)


def load_state(path=PANNS_NPZ):
    """The converted checkpoint as {key: tensor}; the two __meta__ entries are returned separately."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = {"sha256": bytes(arrays.pop("__meta__sha256")).hex(), "bytes": int(arrays.pop("__meta__bytes"))}
    return {k: torch.from_numpy(v) for k, v in arrays.items()}, meta


def load_panns(path=PANNS_NPZ):
    """Cnn14 with the released weights, eval mode. Every key must map both ways with the same shape."""
    net = Cnn14()
    state, _ = load_state(path)
    own = net.state_dict()
    if set(own) != set(state):
        raise SystemExit(f"key mismatch: only in file {sorted(set(state) - set(own))[:5]}, "
                         f"only in module {sorted(set(own) - set(state))[:5]}")
    bad = [k for k in own if tuple(own[k].shape) != tuple(state[k].shape)]
    if bad:
        raise SystemExit(f"shape mismatch at {bad[:5]}")
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


def random_cnn14(frontend, seed=0):
    """Cnn14 with PANNs' own initialisation (Xavier-uniform weights, zero biases, BatchNorm weight 1 and bias 0)
    from a fixed seed; BatchNorm keeps its initial running statistics. The frontend is copied from `frontend`."""
    gen = torch.Generator().manual_seed(seed)
    net = Cnn14()
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight)
            bound = (6.0 / (fan_in + fan_out)) ** 0.5
            with torch.no_grad():
                m.weight.uniform_(-bound, bound, generator=gen)
                if m.bias is not None:
                    m.bias.zero_()
    net.spectrogram_extractor.load_state_dict(frontend.spectrogram_extractor.state_dict())
    net.logmel_extractor.load_state_dict(frontend.logmel_extractor.state_dict())
    return net.eval().requires_grad_(False)


# ---------- the approximated input ----------

def interp_matrix(src, dst):
    """len(dst) x len(src): row j holds the linear-interpolation weights that read a function sampled at the
    increasing points src at dst[j]; points outside src take the nearest end value."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    hi = np.clip(np.searchsorted(src, dst, side="right"), 1, len(src) - 1)
    lo = hi - 1
    w = np.clip((dst - src[lo]) / (src[hi] - src[lo]), 0.0, 1.0)
    m = np.zeros((len(dst), len(src)))
    m[np.arange(len(dst)), lo] += 1.0 - w
    m[np.arange(len(dst)), hi] += w
    return m


def mel_from_linear(melW):
    """The checkpoint's 513 x 64 mel filterbank -> 64 x 129: the same filterbank applied to our power spectrum
    after linear interpolation from our bin centres onto PANNs' bin centres."""
    ours = np.arange(N_BINS) * SR / NFFT
    theirs = np.arange(P_NFFT // 2 + 1) * P_SR / P_NFFT
    return (interp_matrix(ours, theirs).T @ np.asarray(melW, np.float64)).T.astype(np.float32)


def time_matrix(n_clips):
    """(500 n + 1) x (3442 n): row k averages our frames with the squared PANNs Hann window centred at 10 k ms."""
    t_in = np.concatenate([c * CLIP_S + (HOP * np.arange(CLIP_T) + NFFT / 2) / SR for c in range(n_clips)])
    tau = np.arange(n_clips * CLIP_S * P_SR // P_HOP + 1) * P_HOP / P_SR
    u = (t_in[None] - tau[:, None]) / (P_NFFT / P_SR)
    w = np.where(np.abs(u) < 0.5, (0.5 + 0.5 * np.cos(2 * np.pi * u)) ** 2, 0.0)
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


class Approx(nn.Module):
    """Saved dB spectrogram windows -> approximated PANNs log-mel. offset_db is the calibrated level offset."""

    def __init__(self, melW, offset_db=0.0):
        super().__init__()
        self.register_buffer("mel", torch.from_numpy(mel_from_linear(melW)))
        for n in (1, 2):
            self.register_buffer(f"time{n}", torch.from_numpy(time_matrix(n)))
        self.offset_db = float(offset_db)

    def forward(self, db):
        """db: B x n x 129 x 3442 (n adjacent windows, n = 1 or 2) -> B x (500 n + 1) x 64."""
        B, n = db.shape[:2]
        p = torch.pow(10.0, db.float() / 10.0).permute(0, 2, 1, 3).reshape(B, N_BINS, n * CLIP_T)
        mel = torch.einsum("mf,bft->bmt", self.mel, p) @ getattr(self, f"time{n}").T
        out = 10.0 * torch.log10(torch.clamp(mel, min=1e-30)) + self.offset_db
        return torch.clamp(out, min=10.0 * np.log10(AMIN)).transpose(1, 2)


# ---------- populations and segments ----------

def segments(src, max_segments=MAX_SEGMENTS):
    """A recording's song windows [(shard, idx), ...] in order -> segments: adjacent windows (same shard, next
    idx, so the next 5 s of audio) joined in pairs; a window without an adjacent partner alone."""
    out, j = [], 0
    while j < len(src):
        if j + 1 < len(src) and tuple(src[j + 1]) == (src[j][0], src[j][1] + 1):
            out.append([tuple(src[j]), tuple(src[j + 1])])
            j += 2
        else:
            out.append([tuple(src[j])])
            j += 1
    return out[:max_segments]


def guard_fold1(ids):
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(SPLIT_FILE))}
    bad = [k for k in ids if split.get(k) not in ("train", "val")]
    if bad:
        raise SystemExit(f"{len(bad)} recordings are not fold-1 train or val, e.g. {bad[:3]}")


def fold1_population():
    """Fold-1 train then val (the scored populations): ids, part, species, recordist unit, native rate, each
    recording's cache rows and their (shard, idx) sources."""
    records = baselines.load_rows()
    train, val = sf.populations(records)
    cache = fl.Cache()
    if train != cache.recordings("train") or val != cache.recordings("val"):
        raise SystemExit("the v3 cache does not hold exactly the fold-1 train and val populations")
    ids = train + val
    guard_fold1(ids)
    return {"name": "fold1", "ids": ids, "part": ["train"] * len(train) + ["val"] * len(val),
            "species": [records[k]["species"] for k in ids],
            "unit": [recordist(records[k]["person"]) for k in ids],
            "native_sr": [int(records[k]["native_sr"] or 0) for k in ids],
            "rows": [cache.rec_rows[k] for k in ids],
            "src": [[cache.src[r] for r in cache.rec_rows[k]] for k in ids],
            "spectro": SPECTRO, "v3": fl.CACHE, "norm": (cache.spec_mean, cache.spec_std)}


def eco_population(eco=ECO):
    """ECO-train recordings with a song window (the ECO cache's train part). Rows of every index file whose
    recording is not ECO-train are skipped as they are read, so no ECO-test row, label or path is held."""
    eco = Path(eco)
    rec = {}
    for r in csv.DictReader(open(eco / "records.csv", encoding="utf-8")):
        if r["eco_part"] != "train":
            continue
        rec[r["recording_id"]] = r
    rows, src = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(eco / "v3" / "index.csv")):
        k = r["recording_id"]
        if k not in rec:
            continue
        if r["part"] != "train":
            raise SystemExit(f"{k} is ECO-train but sits in the cache's {r['part']} part")
        rows[k].append((int(r["pos"]), int(r["row"])))
        src[k].append((int(r["pos"]), (int(r["shard"]), int(r["idx"]))))
    start = {}
    for r in csv.DictReader(open(eco / "clips.csv")):
        if r["recording_id"] in rows:
            start[(int(r["shard"]), int(r["index"]))] = (r["recording_id"], int(r["start_s"]))
    ids = sorted(rows)
    meta = json.loads((eco / "v3" / "meta.json").read_text())
    mean, std = fl._norm_stats(meta, "spec", 2)
    out = {"name": "eco", "ids": ids, "part": ["eco_train"] * len(ids),
           "species": [rec[k]["species"] for k in ids],
           "unit": [recordist(rec[k]["recordist"]) for k in ids],
           "native_sr": [int(rec[k]["native_sr"]) for k in ids],
           "rows": [[r for _, r in sorted(rows[k])] for k in ids],
           "src": [[s for _, s in sorted(src[k])] for k in ids],
           "audio": [str(eco / "audio" / rec[k]["file_name"]) for k in ids],
           "spectro": eco / "spectrograms", "v3": eco / "v3", "norm": (mean, std)}
    out["start_s"] = []
    for k, ss_ in zip(ids, out["src"]):
        for s in ss_:
            if start[s][0] != k:
                raise SystemExit(f"window {s} belongs to {start[s][0]}, not {k}")
        out["start_s"].append([start[s][1] for s in ss_])
    return out


def decode_32k(path):
    """The first 60 s of a local file as mono float32 at 32 kHz (the window our pipeline keeps)."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-t", str(MAX_S), "-i", str(path),
           "-ac", "1", "-ar", str(P_SR), "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {p.stderr.decode('utf-8', 'replace')[-200:]}")
    return np.frombuffer(p.stdout, dtype="<f4")


def cut(wave, start_s, n_clips):
    """Samples [start_s, start_s + 5 n) s of a 32 kHz wave; up to 0.05 s missing at the end is zero-filled."""
    a, b = start_s * P_SR, (start_s + CLIP_S * n_clips) * P_SR
    seg = wave[a:b]
    if len(seg) < b - a:
        if b - a - len(seg) > 0.05 * P_SR:
            raise RuntimeError(f"audio ends {(b - a - len(seg)) / P_SR:.3f} s before the window does")
        seg = np.concatenate([seg, np.zeros(b - a - len(seg), np.float32)])
    return seg


class Recordings(Dataset):
    """Item i -> (i, [dB windows n x 129 x 3442 per segment], [32 kHz wave per segment] or None)."""

    def __init__(self, pop, native=False, max_segments=MAX_SEGMENTS):
        self.spectro, self.src, self.native = Path(pop["spectro"]), pop["src"], native
        self.audio, self.start = pop.get("audio"), pop.get("start_s")
        self.max_segments = max_segments
        self.maps = {}

    def __len__(self):
        return len(self.src)

    def __getstate__(self):
        return {**self.__dict__, "maps": {}}

    def window(self, shard, idx):
        if shard not in self.maps:
            self.maps[shard] = np.load(self.spectro / f"spec_{shard:05d}.npy", mmap_mode="r")
        return np.asarray(self.maps[shard][idx])

    def __getitem__(self, i):
        segs = segments(self.src[i], self.max_segments)
        db = [np.stack([self.window(*s) for s in seg]) for seg in segs]
        waves = None
        if self.native:
            wave = decode_32k(self.audio[i])
            t0 = dict(zip([tuple(s) for s in self.src[i]], self.start[i]))
            waves = [cut(wave, t0[seg[0]], len(seg)) for seg in segs]
        return i, db, waves


# ---------- embedding passes ----------

class LogmelModels(nn.Module):
    """The frozen models that read a log-mel: panns, rand and r18mel (and the same on a native log-mel)."""

    def __init__(self, calib):
        super().__init__()
        self.panns = load_panns()
        self.rand = random_cnn14(self.panns)
        self.r18 = fl.ResNet18(1)
        fl.load_imagenet(self.r18)
        self.approx = Approx(self.panns.logmel_extractor.melW.numpy(), calib["offset_db"])
        self.mu, self.sd = float(calib["logmel_mean"]), float(calib["logmel_std"])
        self.eval().requires_grad_(False)

    def r18mel(self, logmel):
        x = ((logmel - self.mu) / self.sd).transpose(1, 2)[:, None]
        return self.r18(x)[3].mean(dim=(2, 3))

    def forward(self, logmel, native=False):
        out = {"panns": self.panns(logmel)[0], "r18mel": self.r18mel(logmel)}
        if native:
            return {f"{k}_native": v for k, v in out.items()}
        out["rand"] = self.rand(logmel)[0]
        return out


def _collate(batch):
    return batch[0]


def embed_logmel(pop, calib, device="cpu", native=False, limit=None, workers=4, batch=16, log=print):
    """Per-recording mean embeddings of the log-mel models -> {model: N x D float32, "n_seg": N}."""
    models = LogmelModels(calib).to(device)
    n = len(pop["ids"]) if limit is None else min(limit, len(pop["ids"]))
    data = Recordings(pop, native)
    if limit is not None:
        data = torch.utils.data.Subset(data, range(n))
    loader = DataLoader(data, batch_size=1, collate_fn=_collate, num_workers=workers, shuffle=False)
    sums, n_seg = {}, np.zeros(n, np.int64)
    pending = {1: [], 2: []}
    spent = defaultdict(float)

    def flush(k):
        items, pending[k] = pending[k], []
        if not items:
            return
        idx = [i for i, _, _ in items]
        t0 = time.time()
        with torch.no_grad():
            db = torch.from_numpy(np.stack([d for _, d, _ in items])).to(device)
            outs = models(models.approx(db))
            if native:
                wave = torch.from_numpy(np.stack([w for _, _, w in items])).to(device)
                outs.update(models(models.panns.logmel(wave), native=True))
            outs = {m: v.float().cpu().numpy() for m, v in outs.items()}
        spent["forward"] += time.time() - t0
        spent["segments"] += len(idx)
        for m, v in outs.items():
            if m not in sums:
                sums[m] = np.zeros((n, v.shape[1]), np.float64)
            np.add.at(sums[m], idx, v)
        np.add.at(n_seg, idx, 1)

    t_start = time.time()
    for done, (i, dbs, waves) in enumerate(loader, 1):
        for j, d in enumerate(dbs):
            k = d.shape[0]
            pending[k].append((i, d, None if waves is None else waves[j]))
            if len(pending[k]) >= batch:
                flush(k)
        if done % 500 == 0:
            log(f"  {pop['name']}: {done}/{n} recordings, {int(spent['segments'])} segments, "
                f"{time.time() - t_start:.0f} s")
    for k in pending:
        flush(k)
    if (n_seg == 0).any():
        raise SystemExit("a recording has no segment")
    out = {m: (v / n_seg[:, None]).astype(np.float32) for m, v in sums.items()}
    out["n_seg"] = n_seg
    log(f"  {pop['name']} log-mel models: {n} recordings, {int(spent['segments'])} segments, forward "
        f"{spent['forward']:.0f} s ({1000 * spent['forward'] / max(spent['segments'], 1):.0f} ms per segment), "
        f"wall {time.time() - t_start:.0f} s on {device}")
    return out


def hf_fraction(spec):
    """Windows n x 2 x 129 x T of the v3 cache (channel 0 = dB above the recording's background, channel 1 = dB
    above its level) -> share of the power above the background that sits at or above HF_HZ."""
    s = np.asarray(spec, np.float32)
    song = np.maximum(10 ** (s[:, 1] / 10) - 10 ** ((s[:, 1] - s[:, 0]) / 10), 0.0).sum(axis=(0, 2))
    hi = np.arange(N_BINS) * SR / NFFT >= HF_HZ
    return float(song[hi].sum() / song.sum()) if song.sum() > 0 else float("nan")


def embed_v3(pop, device="cpu", limit=None, batch=64, log=print):
    """ImageNet ResNet-18 on the v3 input (centre crop, cache standardisation), 512-d global average of layer4,
    mean over the recording's windows. Also each recording's share of song power above 14 kHz."""
    net = fl.ResNet18(2)
    fl.load_imagenet(net)
    net = net.eval().requires_grad_(False).to(device)
    spec = np.load(Path(pop["v3"]) / "spec.npy", mmap_mode="r")
    mean, std = (np.asarray(a, np.float32)[None, :, None, None] for a in pop["norm"])
    n = len(pop["ids"]) if limit is None else min(limit, len(pop["ids"]))
    emb, hf = np.zeros((n, 512), np.float32), np.zeros(n, np.float32)
    t0 = time.time()
    buf, owner = [], []

    def flush():
        if not buf:
            return
        x = torch.from_numpy(np.concatenate(buf)).to(device)
        with torch.no_grad():
            v = net(x)[3].mean(dim=(2, 3)).cpu().numpy()
        np.add.at(emb, np.concatenate(owner), v)
        buf.clear()
        owner.clear()

    for i in range(n):
        rows = pop["rows"][i]
        raw = np.stack([spec[r] for r in rows]).astype(np.float32)
        hf[i] = hf_fraction(raw)
        buf.append((raw[..., fl.CENTRE:fl.CENTRE + fl.SPEC_CROP] - mean) / std)
        owner.append(np.full(len(rows), i))
        if sum(len(o) for o in owner) >= batch:
            flush()
        if (i + 1) % 1000 == 0:
            log(f"  {pop['name']} v3 input: {i + 1}/{n} recordings, {time.time() - t0:.0f} s")
    flush()
    emb /= np.array([len(pop["rows"][i]) for i in range(n)], np.float32)[:, None]
    log(f"  {pop['name']} v3-input ResNet-18: {n} recordings, {time.time() - t0:.0f} s on {device}")
    return {"r18v3": emb, "hf_frac": hf}


# ---------- calibration of the approximated input ----------

def calibrate(n_rec=CALIB_RECORDINGS, seed=CALIB_SEED, log=print):
    """The level offset (ECO-train, native against approximated log-mel of each sampled recording's first
    segment) and the scalar mean and std of the approximated log-mel on a seeded fold-1 train sample (the
    standardisation of the ResNet-18 that reads the log-mel)."""
    panns = load_panns()
    approx = Approx(panns.logmel_extractor.melW.numpy(), 0.0)
    eco = eco_population()
    pick = np.sort(np.random.default_rng(seed).choice(len(eco["ids"]), min(n_rec, len(eco["ids"])), replace=False))
    data = Recordings(eco, native=True, max_segments=1)
    diffs, per_bin, wobble, n_live = [], [], [], 0
    for i in pick:
        _, dbs, waves = data[int(i)]
        with torch.no_grad():
            a = approx(torch.from_numpy(dbs[0][None]))[0].numpy()
            b = panns.logmel(torch.from_numpy(waves[0][None]))[0].numpy()
        d = np.where(b > 10 * np.log10(AMIN) + 0.1, b - a, np.nan)
        diffs.append(d.ravel())
        per_bin.append(d)
        if np.isfinite(d).all():
            wobble.append(d.std(axis=0))        # frame-to-frame disagreement left once a bin's mean error is gone
        n_live += int(np.isfinite(d).sum())
    allv = np.concatenate(diffs)
    offset = float(np.nanmedian(allv))
    bins = np.nanmedian(np.concatenate(per_bin, axis=0), axis=0) - offset
    resid = allv[np.isfinite(allv)] - offset
    out = {"offset_db": offset, "eco_recordings": int(len(pick)), "seed": seed, "values": n_live,
           "residual_db": {"p5": float(np.percentile(resid, 5)), "p25": float(np.percentile(resid, 25)),
                           "p75": float(np.percentile(resid, 75)), "p95": float(np.percentile(resid, 95)),
                           "rms": float(np.sqrt(np.mean(resid ** 2)))},
           "per_mel_bin_median_residual_db": [round(float(v), 2) for v in bins],
           "per_mel_bin_frame_std_db": [round(float(v), 2) for v in np.median(np.array(wobble), axis=0)],
           "mel_bin_centre_hz": [round(float(v)) for v in mel_centres(panns.logmel_extractor.melW.numpy())],
           "theory_offset_db": theory_offset_db()}
    log(f"level offset {offset:+.2f} dB from {len(pick)} ECO-train recordings; residual rms "
        f"{out['residual_db']['rms']:.2f} dB")
    approx.offset_db = offset
    f1 = fold1_population()
    train = [i for i, p in enumerate(f1["part"]) if p == "train"]
    pick = np.sort(np.random.default_rng(seed).choice(train, n_rec, replace=False))
    data = Recordings(f1, max_segments=1)
    s = s2 = cnt = 0.0
    for i in pick:
        _, dbs, _ = data[int(i)]
        with torch.no_grad():
            a = approx(torch.from_numpy(dbs[0][None])).double()
        s, s2, cnt = s + float(a.sum()), s2 + float((a ** 2).sum()), cnt + a.numel()
    out["logmel_mean"] = s / cnt
    out["logmel_std"] = float(np.sqrt(s2 / cnt - (s / cnt) ** 2))
    out["logmel_sample"] = {"fold1_train_recordings": int(len(pick)), "seed": seed}
    log(f"approximated log-mel on fold-1 train: mean {out['logmel_mean']:.2f} dB, std {out['logmel_std']:.2f} dB")
    return out


def mel_centres(melW):
    """The frequency where each mel filter peaks."""
    return (np.arange(melW.shape[0]) * P_SR / P_NFFT)[np.argmax(melW, axis=0)]


def theory_offset_db():
    """The offset expected for band energy: PANNs bin power over ours (dB re a full-scale sine) for white noise.
    By Parseval the same holds for any sound summed over a mel filter wider than our frequency resolution."""
    w_p = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(P_NFFT) / P_NFFT)
    w_o = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
    ref = (w_o.sum() / 2) ** 2
    return float(10 * np.log10((P_SR * (w_p ** 2).sum()) / (SR * (w_o ** 2).sum() / ref)))


# ---------- classifiers ----------

def standardise(fit, *others):
    """Columns scaled by the fit rows' mean and std (a constant column is left at 0)."""
    mu, sd = fit.mean(axis=0), fit.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return tuple(((a - mu) / sd).astype(np.float32) for a in (fit,) + others)


def class_weights(y, n_classes, balanced):
    """Per-row weights summing to 1: uniform, or each class present sharing the total equally."""
    y = np.asarray(y)
    if not balanced:
        return np.full(len(y), 1.0 / len(y), np.float32)
    count = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = 1.0 / count[y]
    return (w / w.sum()).astype(np.float32)


def fit_linear(X, y, n_classes, l2, balanced=False, init=None, steps=LBFGS_STEPS, dtype=torch.float32,
               tolerance=(1e-6, 1e-10)):
    """Multinomial logistic regression: weighted mean cross-entropy + l2 x |W|^2 (bias free), L-BFGS with a
    strong-Wolfe line search from zeros or `init`; it stops at `steps` iterations, or when the largest gradient
    entry or the change in loss falls under `tolerance`. Returns (W, b, {"iterations", "grad_norm"})."""
    X = torch.as_tensor(X, dtype=dtype)
    Y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    w = torch.from_numpy(class_weights(y, n_classes, balanced)).to(dtype)
    W = torch.zeros(X.shape[1], n_classes, dtype=dtype) if init is None else init[0].to(dtype).clone()
    b = torch.zeros(n_classes, dtype=dtype) if init is None else init[1].to(dtype).clone()
    W.requires_grad_(True)
    b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, tolerance_grad=tolerance[0], tolerance_change=tolerance[1],
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (F.cross_entropy(X @ W + b, Y, reduction="none") * w).sum() + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    closure()
    g = float(torch.cat([W.grad.ravel(), b.grad.ravel()]).abs().max())
    info = {"iterations": int(opt.state[opt._params[0]]["n_iter"]), "grad_norm": g}
    return W.detach(), b.detach(), info


def species_balanced(correct, y):
    correct, y = np.asarray(correct, float), np.asarray(y)
    return float(np.mean([correct[y == c].mean() for c in np.unique(y)]))


def cv_scores(x, y, units, n_classes, grid, balanced, folds=FOLDS, seed=FOLD_SEED):
    """Species-balanced top-1 of the out-of-fold predictions for each l2 in grid: recordist-grouped folds, each
    fold standardised on its fit rows, strengths fitted from the strongest down with warm starts."""
    fold = dp.folds_by_person(list(units), folds, seed)
    dp.guard_folds(fold, list(units))
    order = sorted(grid, reverse=True)
    pred = {l2: np.full(len(y), -1) for l2 in order}
    for f in np.unique(fold):
        fit, ev = fold != f, fold == f
        xf, xe = standardise(x[fit], x[ev])
        init = None
        for l2 in order:
            W, b, _ = fit_linear(xf, y[fit], n_classes, l2, balanced, init)
            init = (W, b)
            pred[l2][ev] = (torch.from_numpy(xe) @ W + b).argmax(1).numpy()
    return {l2: species_balanced(pred[l2] == y, y) for l2 in grid}


def select_l2(x, y, units, n_classes, balanced, grid=L2_GRID, log=print):
    """The l2 with the best cross-validated species-balanced top-1 (ties: the stronger). While the best sits at
    an end of the grid, the grid grows a decade that way (within [L2_MIN, L2_MAX])."""
    scores = cv_scores(x, y, units, n_classes, grid, balanced)
    while True:
        best = max(sorted(scores, reverse=True), key=lambda k: scores[k])
        lo, hi = min(scores), max(scores)
        if best == lo and lo / 10 >= L2_MIN * 0.99:
            scores.update(cv_scores(x, y, units, n_classes, (lo / 10,), balanced))
        elif best == hi and hi * 10 <= L2_MAX * 1.01:
            scores.update(cv_scores(x, y, units, n_classes, (hi * 10,), balanced))
        else:
            break
    log(f"    l2 {best:g}; cv species-balanced top-1 " + ", ".join(f"{k:g}: {scores[k]:.3f}" for k in sorted(scores)))
    return best, {f"{k:g}": round(v, 4) for k, v in sorted(scores.items())}


def fit_mlp(X, y, n_classes, l2, balanced=False, seed=MLP_SEED, hidden=MLP_HIDDEN, epochs=MLP_EPOCHS,
            batch=MLP_BATCH, lr=MLP_LR):
    """One hidden layer of `hidden` ReLU units; cross-entropy (class-weighted when balanced) + l2 x the squared
    weights of both layers; Adam with a cosine step size, a fixed number of passes, no early stopping."""
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    Y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    cw = None
    if balanced:
        count = np.bincount(np.asarray(y), minlength=n_classes).astype(np.float64)
        cw = torch.tensor(np.where(count > 0, 1.0 / np.maximum(count, 1), 0.0), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * ((len(X) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for s in range(0, len(X), batch):
            idx = perm[s:s + batch]
            loss = F.cross_entropy(net(X[idx]), Y[idx], weight=cw)
            loss = loss + l2 * sum((m.weight ** 2).sum() for m in net if isinstance(m, nn.Linear))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval().requires_grad_(False)


# ---------- scoring ----------

def add_columns(rows, name, logits, names):
    """Adds rank_<name> and conf_<name> to each row from its logits over the classes `names`."""
    index = {s: j for j, s in enumerate(names)}
    for r, z in zip(rows, logits):
        r[f"rank_{name}"] = sf.true_rank(z, index.get(r["species"]))
        r[f"conf_{name}"] = sf.top_confidence(z)


def table(rows, models, pairs, n=N_BOOT):
    """Top-1 (pooled, species-balanced, recordist-balanced) with recordist-bootstrap ranges, deltas paired."""
    keep = ("top1", "species_top1", "recordist_top1")
    t = sf.boot_table(rows, list(models), ss.naming_metrics, n=n, seed=0, pairs=pairs)
    out = {m: {k: t[m][k] for k in keep} for m in models}
    out["delta"] = {p: {k: v[k] for k in keep} for p, v in t.get("delta", {}).items()}
    out["n"] = {"recordings": len(rows), "recordists": len({r["person"] for r in rows}),
                "species": len({r["species"] for r in rows})}
    return out


def sign(v):
    return 0 if v is None or v == 0 else (1 if v > 0 else -1)


def label(delta_all, delta_no_poveda, delta_eco):
    """finding: the val range excludes zero, the sign holds without Poveda, and ECO-train shows the same sign.
    Otherwise description."""
    ci = delta_all["ci"]
    s = sign(delta_all["value"])
    excludes = ci is not None and (ci[0] > 0 or ci[1] < 0)
    ok = excludes and s != 0 and sign(delta_no_poveda["value"]) == s and sign(delta_eco["value"]) == s
    return "finding" if ok else "description"


# ---------- the analysis ----------

def load_embeddings(name, out=OUT):
    z = {}
    for kind in ("logmel", "v3"):
        with np.load(Path(out) / f"{name}_{kind}.npz", allow_pickle=False) as f:
            for k in f.files:
                if k == "ids":
                    if "ids" in z and list(z["ids"]) != list(f["ids"]):
                        raise SystemExit(f"{name}: the two embedding files cover different recordings")
                z["ids" if k == "ids" else k] = f[k]
    return z


def cosine(a, b):
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def part_a(eco, emb, n_boot=N_BOOT, log=print):
    """Cost of the approximation on ECO-train: cosine of native and approximated embeddings per recording, and
    recordist-grouped 5-fold naming accuracy of a linear classifier on each (species with 2+ recordists)."""
    cos = cosine(emb["panns"], emb["panns_native"])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(cos))
    other = cosine(emb["panns_native"], emb["panns_native"][perm])[perm != np.arange(len(cos))]
    q = lambda v: {f"p{p}": round(float(np.percentile(v, p)), 4) for p in (5, 25, 50, 75, 95)}  # noqa: E731
    res = {"cosine_native_vs_approx": {**q(cos), "mean": round(float(cos.mean()), 4), "min": round(float(cos.min()), 4)},
           "cosine_native_vs_other_recording_native": {**q(other), "mean": round(float(other.mean()), 4)}}
    persons = defaultdict(set)
    for s, u in zip(eco["species"], eco["unit"]):
        persons[s].add(u)
    keep = np.array([len(persons[s]) >= 2 for s in eco["species"]])
    names = sorted({s for s, k in zip(eco["species"], keep) if k})
    y = np.array([names.index(s) for s, k in zip(eco["species"], keep) if k])
    units = [u for u, k in zip(eco["unit"], keep) if k]
    fold = dp.folds_by_person(units, FOLDS, FOLD_SEED)
    dp.guard_folds(fold, units)
    rows = [{"recording_id": i, "species": names[c], "person": u}
            for i, c, u in zip(np.asarray(eco["ids"])[keep], y, units)]
    models = []
    for bal in (False, True):
        for m in ("panns_native", "panns", "r18mel_native", "r18mel", "r18v3"):
            x = emb[m][keep]
            logits = np.zeros((len(y), len(names)), np.float32)
            for f in np.unique(fold):
                fit, ev = fold != f, fold == f
                xf, xe = standardise(x[fit], x[ev])
                W, b, _ = fit_linear(xf, y[fit], len(names), ECO_L2, bal)
                logits[ev] = (torch.from_numpy(xe) @ W + b).numpy()
            name = f"{m}_{'bal' if bal else 'ce'}"
            add_columns(rows, name, logits, names)
            models.append(name)
            log(f"    part A {name}: pooled top-1 {np.mean([r[f'rank_{name}'] == 0 for r in rows]):.3f}")
    pairs = [(f"panns_native_{v}", f"panns_{v}") for v in ("ce", "bal")]
    pairs += [(f"r18mel_native_{v}", f"r18mel_{v}") for v in ("ce", "bal")]
    pairs += [(f"r18v3_{v}", f"panns_native_{v}") for v in ("ce", "bal")]
    res["cv"] = table(rows, models, pairs, n_boot)
    res["cv"]["l2"] = ECO_L2
    return res


def fit_and_score(x_fit, y, units, n_classes, names, targets, tag, sel=None, mlp=True, log=print):
    """One embedding: l2 by grouped CV inside the fit rows (unless given), linear and MLP classifiers for both
    loss variants, their columns added to each target's rows. targets: {label: (rows, x)} scored without refit."""
    info = {}
    for bal in (False, True):
        v = "bal" if bal else "ce"
        if sel is None:
            l2, cv = select_l2(x_fit, y, units, n_classes, bal, log=log)
        else:
            l2, cv = sel[v]["l2"], sel[v]["cv"]
        xs = standardise(x_fit, *[x for _, x in targets.values()])
        W, b, fit = fit_linear(xs[0], y, n_classes, l2, bal)
        info[v] = {"l2": l2, "cv": cv, "lbfgs": fit}
        net = fit_mlp(xs[0], y, n_classes, l2, bal) if mlp else None
        for (_, (rows, _)), xt in zip(targets.items(), xs[1:]):
            xt = torch.from_numpy(xt)
            add_columns(rows, f"{tag}_{v}", (xt @ W + b).numpy(), names)
            if mlp:
                with torch.no_grad():
                    add_columns(rows, f"{tag}_{v}_mlp", net(xt).numpy(), names)
    return info


def subset_tables(rows, models, pairs, n_boot):
    out = {"all": table(rows, models, pairs, n_boot)}
    rest = [r for r in rows if r["person"] != POVEDA]
    if len(rest) < len(rows):
        out["without_poveda"] = table(rest, models, pairs, n_boot)
    return out


def analyse(n_boot=N_BOOT, out=OUT, log=print):
    torch.manual_seed(0)
    f1, eco = fold1_population(), eco_population()
    e1, e2 = load_embeddings("fold1", out), load_embeddings("eco", out)
    if list(e1["ids"]) != f1["ids"] or list(e2["ids"]) != eco["ids"]:
        raise SystemExit("the saved embeddings do not cover the current populations")
    part = np.array(f1["part"])
    tr, va = part == "train", part == "val"
    names = sorted({s for s, p in zip(f1["species"], f1["part"]) if p == "train"})
    index = {s: j for j, s in enumerate(names)}
    y = np.array([index[s] for s, p in zip(f1["species"], f1["part"]) if p == "train"])
    units = [u for u, p in zip(f1["unit"], f1["part"]) if p == "train"]
    C = len(names)
    dp.guard_persons(set(units), {u for u, p in zip(f1["unit"], f1["part"]) if p == "val"}, "fold-1 val")
    dp.guard_persons(set(units), set(eco["unit"]), "ECO-train")

    def rows_of(pop, mask):
        return [{"recording_id": k, "species": s, "person": u, "native_sr": sr}
                for k, s, u, sr, m in zip(pop["ids"], pop["species"], pop["unit"], pop["native_sr"], mask) if m]

    res = {"populations": {
        "fold1_train": {"recordings": int(tr.sum()), "species": C, "recordists": len(set(units))},
        "fold1_val": {"recordings": int(va.sum()), "recordists": len({u for u, m in zip(f1["unit"], va) if m}),
                      "species": len({s for s, m in zip(f1["species"], va) if m}),
                      "poveda_recordings": int(sum(u == POVEDA for u, m in zip(f1["unit"], va) if m)),
                      "recordings_of_species_absent_from_train":
                          int(sum(s not in index for s, m in zip(f1["species"], va) if m))},
        "eco_train": {"recordings": len(eco["ids"]), "species": len(set(eco["species"])),
                      "recordists": len(set(eco["unit"])),
                      "recordings_of_species_in_fold1_train": int(sum(s in index for s in eco["species"]))},
        "segments": {"fold1_mean_per_recording": round(float(e1["n_seg"].mean()), 2),
                     "eco_mean_per_recording": round(float(e2["n_seg"].mean()), 2)}}}

    log("part A: cost of the approximation on ECO-train")
    res["part_a"] = part_a(eco, e2, n_boot, log)

    log("parts B and C: fit on fold-1 train, score fold-1 val and ECO-train")
    val_rows = rows_of(f1, va)
    eco_keep = np.array([s in index for s in eco["species"]])
    eco_rows = rows_of(eco, eco_keep)
    eco_native_rows = [dict(r) for r in eco_rows]
    fits = {}
    for m in ("panns", "r18v3", "r18mel", "rand"):
        log(f"  {m}")
        targets = {"val": (val_rows, e1[m][va]), "eco": (eco_rows, e2[m][eco_keep])}
        if f"{m}_native" in e2:
            targets["eco_native"] = (eco_native_rows, e2[f"{m}_native"][eco_keep])
        fits[m] = fit_and_score(e1[m][tr], y, units, C, names, targets, m, log=log)
    res["fits"] = fits
    variants = ("ce", "bal", "ce_mlp", "bal_mlp")
    models = [f"{m}_{v}" for v in variants for m in ("panns", "r18v3", "r18mel", "rand")]
    pairs = [(f"{o}_{v}", f"panns_{v}") for v in variants for o in ("r18v3", "r18mel", "rand")]
    res["part_b"] = subset_tables(val_rows, models, pairs, n_boot)
    res["part_c"] = {"approximated_input": table(eco_rows, models, pairs, n_boot)}
    # native input: PANNs and the log-mel ResNet-18 read the native log-mel; r18v3 has one input only
    for r, a in zip(eco_native_rows, eco_rows):
        for k, v in a.items():
            if k.startswith(("rank_r18v3", "conf_r18v3")):
                r[k] = v
    nat_models = [f"{m}_{v}" for v in variants for m in ("panns", "r18v3", "r18mel")]
    nat_pairs = [(f"{o}_{v}", f"panns_{v}") for v in variants for o in ("r18v3", "r18mel")]
    res["part_c"]["native_input"] = table(eco_native_rows, nat_models, nat_pairs, n_boot)

    labels = {}
    for v in variants:
        for o in ("r18v3", "r18mel"):
            p = f"panns_{v} - {o}_{v}"
            labels[p] = {k: label(res["part_b"]["all"]["delta"][p][k],
                                  res["part_b"]["without_poveda"]["delta"][p][k],
                                  res["part_c"]["approximated_input"]["delta"][p][k])
                         for k in ("top1", "species_top1", "recordist_top1")}
    res["labels"] = labels

    log("subsets: species above 14 kHz, native rate")
    hf = e1["hf_frac"]
    by = defaultdict(list)
    for s, h, m in zip(f1["species"], hf, tr):
        if m and np.isfinite(h):
            by[s].append(h)
    high = sorted(s for s, v in by.items() if np.median(v) > 0.5)
    sub = {"high": [r for r in val_rows if r["species"] in high],
           "other": [r for r in val_rows if r["species"] not in high]}
    cols = [f"{m}_{v}" for v in ("ce", "bal") for m in ("panns", "r18v3", "r18mel")]
    sub_pairs = [(f"{o}_{v}", f"panns_{v}") for v in ("ce", "bal") for o in ("r18v3", "r18mel")]
    res["above_14khz"] = {"rule": "species whose median fold-1 train share of song power at or above 14 kHz "
                                  "(of the power below 22.05 kHz that the saved spectrogram holds) exceeds 0.5",
                          "species": len(high), "train_species": len(by),
                          **{k: table(v, cols, sub_pairs, n_boot) for k, v in sub.items() if v}}
    rate = {"44.1 or 48 kHz": [r for r in val_rows if r["native_sr"] in (44_100, 48_000)],
            "other rates": [r for r in val_rows if r["native_sr"] not in (44_100, 48_000)]}
    res["by_native_rate"] = {"train_share_44_48": round(float(np.mean(
        [sr in (44_100, 48_000) for sr, m in zip(f1["native_sr"], tr) if m])), 3),
        "val_share_44_48": round(len(rate["44.1 or 48 kHz"]) / len(val_rows), 3),
        **{k: table(v, cols, sub_pairs, n_boot) for k, v in rate.items() if v}}

    log("part D: fit on fold-1 train plus ECO-train, score fold-1 val")
    d_rows = rows_of(f1, va)
    yd = np.concatenate([y, [index[s] for s, k in zip(eco["species"], eco_keep) if k]])
    ud = units + [u for u, k in zip(eco["unit"], eco_keep) if k]
    d_fits = {}
    for m in ("panns", "r18v3", "r18mel", "rand"):
        log(f"  {m}")
        x = np.concatenate([e1[m][tr], e2[m][eco_keep]])
        d_fits[m] = fit_and_score(x, yd, ud, C, names, {"val": (d_rows, e1[m][va])}, m, log=log)
    res["part_d"] = {"fits": d_fits, "train_recordings": int(len(yd)), **subset_tables(d_rows, models, pairs, n_boot)}
    return res


def convergence_check(res, out=OUT, steps=4000, log=print):
    """Part B linear fits that stopped at the iteration limit, run on in float64 (up to `steps` more iterations,
    gradient tolerance 1e-7) and rescored on fold-1 val: how far the reported numbers are from a converged fit."""
    f1 = fold1_population()
    e1 = load_embeddings("fold1", out)
    part = np.array(f1["part"])
    tr, va = part == "train", part == "val"
    names = sorted({s for s, m in zip(f1["species"], tr) if m})
    y = np.array([names.index(s) for s, m in zip(f1["species"], tr) if m])
    rows = [{"recording_id": k, "species": s, "person": u}
            for k, s, u, m in zip(f1["ids"], f1["species"], f1["unit"], va) if m]
    keep = ("top1", "species_top1", "recordist_top1")
    check = {}
    for m, fits in res["fits"].items():
        for v, fit in fits.items():
            if fit["lbfgs"]["iterations"] < LBFGS_STEPS:
                continue
            xs, xv = standardise(e1[m][tr], e1[m][va])
            W, b, _ = fit_linear(xs, y, len(names), fit["l2"], v == "bal")
            W2, b2, info = fit_linear(xs, y, len(names), fit["l2"], v == "bal", (W, b), steps, torch.float64,
                                      (1e-7, 1e-13))
            xv64 = torch.from_numpy(xv).double()
            z = {"reported": (xv64 @ W.double() + b.double()).numpy(), "run_on": (xv64 @ W2 + b2).numpy()}
            entry = {"l2": fit["l2"], "further_iterations": info["iterations"], "grad_norm": info["grad_norm"],
                     "val_predictions_changed": int((z["reported"].argmax(1) != z["run_on"].argmax(1)).sum())}
            for k, logits in z.items():
                add_columns(rows, k, logits, names)
                met = ss.naming_metrics(rows, k)
                entry[k] = {q: round(met[q], 3) for q in keep}
            check[f"{m}_{v}"] = entry
            log(f"  {m}_{v}: {entry['reported']} -> {entry['run_on']} after {info['iterations']} more iterations")
    return check


# ---------- the port check ----------

def port_check(n_rec=8, seed=1, log=print):
    state, meta = load_state()
    net = load_panns()
    real = state["spectrogram_extractor.stft.conv_real.weight"][:, 0].double()
    imag = state["spectrogram_extractor.stft.conv_imag.weight"][:, 0].double()
    window = real[0]
    n = torch.arange(P_NFFT, dtype=torch.float64)
    k = torch.arange(P_NFFT // 2 + 1, dtype=torch.float64)[:, None]
    hann = 0.5 - 0.5 * torch.cos(2 * np.pi * n / P_NFFT)
    ang = 2 * np.pi * k * n[None] / P_NFFT
    melW = state["logmel_extractor.melW"].numpy()
    freqs = np.arange(P_NFFT // 2 + 1) * P_SR / P_NFFT
    live = freqs[(melW > 0).any(axis=1)]
    res = {"file": meta, "arrays": len(state), "all_keys_and_shapes_match": True,
           "frontend": {"window_vs_periodic_hann_max_abs": float((window - hann).abs().max()),
                        "kernels_vs_window_times_cos_max_abs": float((real - window * torch.cos(ang)).abs().max()),
                        "kernels_vs_window_times_sin_max_abs":
                            float(torch.minimum((imag - window * torch.sin(ang)).abs().max(),
                                                (imag + window * torch.sin(ang)).abs().max())),
                        "mel_bins": int(melW.shape[1]),
                        "mel_support_hz": [float(live.min()), float(live.max())]}}
    eco = eco_population()
    pick = np.sort(np.random.default_rng(seed).choice(len(eco["ids"]), n_rec, replace=False))
    data = Recordings(eco, native=True, max_segments=1)
    gen = torch.Generator().manual_seed(0)
    inputs = {"silence": torch.zeros(1, 10 * P_SR), "white noise": 0.1 * torch.randn(1, 10 * P_SR, generator=gen),
              "440 Hz tone": 0.1 * torch.sin(2 * np.pi * 440 * torch.arange(10 * P_SR) / P_SR)[None]}
    insect = {}
    for i in pick:
        _, _, waves = data[int(i)]
        insect[f"{eco['ids'][i]} ({eco['species'][i]})"] = torch.from_numpy(waves[0][None])
    out = {}
    with torch.no_grad():
        for name, wave in {**insect, **inputs}.items():
            p = torch.sigmoid(net(net.logmel(wave))[1])[0]
            top = torch.topk(p, 5)
            out[name] = {"top5": [[int(j), round(float(v), 3)] for v, j in zip(top.values, top.indices)],
                         "p_insect_126": round(float(p[126]), 3), "p_cricket_127": round(float(p[127]), 3)}
            log(f"  {name}: " + ", ".join(f"{j} ({v:.2f})" for j, v in out[name]["top5"]))
    res["audioset_head"] = out
    tops = [v["top5"][0][0] for k, v in out.items() if k in insect]
    res["insect_top1_indices"] = sorted(set(tops))
    res["insect_recordings_with_126_or_127_in_top5"] = int(sum(
        any(j in (126, 127) for j, _ in v["top5"]) for k, v in out.items() if k in insect))
    res["index_names_from_memory"] = {str(k): v for k, v in AUDIOSET_NAMED.items()}
    res["native_against_approximated"] = head_agreement(net, eco, data, log=log)
    return res


def head_agreement(net, eco, data, n_rec=40, seed=2, log=print):
    """The AudioSet head on the first segment of n_rec ECO-train recordings, native input against approximated
    input: how often Insect (126) or Cricket (127) is among the top 5, and how often the top class agrees."""
    calib = json.loads((OUT / "calib.json").read_text())
    approx = Approx(net.logmel_extractor.melW.numpy(), calib["offset_db"])
    pick = np.sort(np.random.default_rng(seed).choice(len(eco["ids"]), n_rec, replace=False))
    hits, same, tops = {"native": 0, "approximated": 0}, 0, {"native": defaultdict(int), "approximated": defaultdict(int)}
    with torch.no_grad():
        for i in pick:
            _, dbs, waves = data[int(i)]
            z = {"native": net(net.logmel(torch.from_numpy(waves[0][None].copy())))[1][0],
                 "approximated": net(approx(torch.from_numpy(dbs[0][None])))[1][0]}
            for k, v in z.items():
                top = [int(j) for j in torch.topk(v, 5).indices]
                hits[k] += int(126 in top or 127 in top)
                tops[k][top[0]] += 1
            same += int(z["native"].argmax() == z["approximated"].argmax())
    out = {"recordings": int(n_rec), "seed": seed, "insect_or_cricket_in_top5": hits, "same_top_class": same,
           "top_class_counts": {k: {str(j): c for j, c in sorted(v.items(), key=lambda t: -t[1])[:6]}
                                for k, v in tops.items()}}
    log(f"  AudioSet head, {n_rec} ECO-train recordings: Insect or Cricket in the top 5 for {hits['native']} native, "
        f"{hits['approximated']} approximated; same top class {same}")
    return out


# ---------- command line ----------

def _save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("check", "calibrate", "embed", "analyse", "converge"))
    ap.add_argument("--pop", choices=("fold1", "eco"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    if a.command == "check":
        _save(port_check(log=log), out / "port_check.json")
    elif a.command == "calibrate":
        _save(calibrate(log=log), out / "calib.json")
    elif a.command == "embed":
        calib = json.loads((out / "calib.json").read_text())
        pop = fold1_population() if a.pop == "fold1" else eco_population()
        tag = a.pop if a.limit is None else f"{a.pop}_limit{a.limit}"
        ids = np.array(pop["ids"][:a.limit] if a.limit else pop["ids"])
        np.savez(out / f"{tag}_v3.npz", ids=ids, **embed_v3(pop, a.device, a.limit, log=log))
        emb = embed_logmel(pop, calib, a.device, native=a.pop == "eco", limit=a.limit, workers=a.workers, log=log)
        np.savez(out / f"{tag}_logmel.npz", ids=ids, **emb)
    elif a.command == "analyse":
        res = analyse(a.boot, out, log)
        res["calibration"] = json.loads((out / "calib.json").read_text())
        res["port_check"] = json.loads((out / "port_check.json").read_text())
        _save(res, EXP / "results.json")
    else:
        res = json.loads((EXP / "results.json").read_text())
        res["convergence_check"] = convergence_check(res, out, log=log)
        _save(res, EXP / "results.json")


if __name__ == "__main__":
    sys.exit(main())
