"""Flagship CNN v3: one network that names the species and reads temperature through that naming.

Method and results: notes/METHOD.md.

Input is a group of up to W = 4 consecutive song windows of one recording (a mask marks the real ones; `cont`
marks a window whose audio directly follows the previous window's, i.e. the next stored window of the recording).
- sound, per window: ResNet-18 (ImageNet start, 2 input channels) on the 2 x 129 x 410 spectrogram crop.
  Stages 1 and 2 keep frequency position: mean and std over time per (channel, frequency row), flattened, then a
  linear projection to 256 each. Stages 3 and 4: attention over frequency rows (starts uniform), then mean and std
  over time. 256 + 256 + 512 + 1024 = 2048 values;
- rhythm: env channels 0-4 (broadband + 1-16 kHz), a 1D CNN down to 1 ms steps, 16 learned traces per window.
  The traces of a contiguous run of windows are stitched (up to 4 windows, about 20 s) and cropped to the group's
  time crop; per run, the unbiased normalised autocorrelation (each lag divided by its overlap count) at lags
  1..100 ms plus 40 log-spaced bins 100 ms to 2.5 s, and a reliability feature per lag point, log(1 + cycles
  observed) = log(1 + (L - lag) / lag). Each window gets its run's 16 x 140 + 140 values plus its own 16 trace
  means: 2396 values;
- ultrasound, per window: env channels 5-7 (16-128 kHz), a small 1D CNN, pooled: 64 values. Ultrasound feeds the
  species logits only, never the readings.
Group: Linear(sound + rhythm -> 512) per window, + position embedding, 2-layer transformer encoder, masked mean
-> h. Species logits = Linear([h, mean ultrasound]); posterior p = softmax(logits + log prior). Readings
r = Linear(h -> K = 16); T(p) = p @ A + ((p @ slope) * r).sum(1), slope = family slope + species offset.

Group readings (train_flagship --group-readings FAMILIES, notes/DECISIONS.md R17; off by default): a second
r_g = Linear(h -> K), built after every other module, so with the option off nothing about the network changes.
Every class reads one set: the classes of the named families (g, a 0/1 mask over classes) r_g, every other class r.
forward's "r" is then [r, r_g] (B x 2K) and every use of it is routed by the class it is read for:
- T(p) = p @ A + (((p * (1 - g)) @ slope) * r).sum(1) + (((p * g) @ slope) * r_g).sum(1): the posterior's in-group
  part reads r_g, the rest r, so every class keeps a temperature (stage 3's L1(T(p_pred)), predict, the scorer);
- with p one-hot (stage 2 and 3's L1(T(p_true)), the twins' band, the scorer's species=) that is the true class's
  set alone;
- adj_true = (slope[true] * R_true).sum(1), R_true = r_g for an in-group true class, else r; so
  T(one-hot) = A[true] + adj_true holds as without the option.
A caller that hands temperature() or adjustment() a K-wide r on such a network is stopped. The flag is the run's
run.json settings["group_readings"], read wherever a run's network is rebuilt (readings_group).

Time alignment: spectrogram frames are Hann 256 / hop 64 at 44.1 kHz, pooled 8 to 512 samples (11.61 ms);
pooled frame j is centred at sample 512 j + 352 and owns samples [512 j + 96, 512 j + 608). A crop of frames
o .. o + 409 is the env span starting at env_offset(o) (0.5 ms samples), 9,520 samples long.

Band availability: an octave band counts only if the recording's native rate holds the whole band
(prepare_data.band_top gives top == hi); other bands are blanked to 0 at load (no availability input).
"""
import csv
import functools
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from model import paths

ROOT = Path(__file__).resolve().parents[1]
CACHE = paths.CACHE / "v3"
DECODED = ROOT / "data" / "decoded.csv"
PRETRAINED = paths.CACHE / "pretrained" / "resnet18-f37072fd.pth"

W = 4                                   # windows per group
N_BINS, SPEC_T, ENV_T = 129, 430, 10_000
SR, NFFT, HOP, POOL, ENV_RATE = 44_100, 256, 64, 8, 2_000
FRAME_SAMPLES = HOP * POOL                              # 512 samples, 11.61 ms
FRAME0_START = NFFT // 2 + HOP * (POOL - 1) // 2 - FRAME_SAMPLES // 2   # 96: frame 0 owns [96, 608)
SPEC_CROP = 410                                         # 20 frames of shift
ENV_PER_FRAME = FRAME_SAMPLES * ENV_RATE / SR           # 23.22 env samples per pooled frame
ENV_CROP = round(SPEC_CROP * ENV_PER_FRAME)             # 9,520
CENTRE = (SPEC_T - SPEC_CROP) // 2
OCT_BANDS = [(1000 * 2 ** k, 2000 * 2 ** k) for k in range(7)]   # env channels 1..7
RHYTHM_CH, ULTRA_CH = (0, 1, 2, 3, 4), (5, 6, 7)
ULTRA_EDGES = {16: (5, 6, 7), 32: (6, 7), 64: (7,)}   # cut-off kHz -> env channels emptied
FINE_LAGS, COARSE_BINS, MAX_LAG = 100, 40, 2500       # 1 ms steps
TRACES, ULTRA_D, D, K_READINGS, FREQ_D = 16, 64, 512, 16, 256
STAGE_C, STAGE_F = (64, 128, 256, 512), (33, 17)      # channels; frequency rows of stages 1 and 2
SOUND_D = 2 * FREQ_D + 2 * (STAGE_C[2] + STAGE_C[3])  # 2048
RUN_D = TRACES * (FINE_LAGS + COARSE_BINS) + FINE_LAGS + COARSE_BINS
RHYTHM_D = RUN_D + TRACES                             # 2396

# augmentation (train only)
GAIN_DB, MAX_FMASKS, FMASK_MAX = 6.0, 2, 8
ULTRA_CUT_P, RHYTHM_OFF_P = 0.3, 0.1
WARM_MAX_LOG = 0.045                    # |log f| cap: a song made f times faster still fills the 410-frame crop
WARM_C_MAX = 0.021                      # largest |log pitch factor| (6 °C at 0.35% per °C), for processed items
WARM_RF = 12                            # env samples the rhythm CNN reads past the crop end
PROCESS_P = 0.5                         # share of ordinary train items processed like a twin (f = 1)
WARM_DT = (1.0, 6.0)                    # partner temperature offsets, °C, before the per-family cap


def env_offset(o):
    """Env sample (0.5 ms) where a spectrogram crop starting at pooled frame o starts."""
    return round((o * FRAME_SAMPLES + FRAME0_START) * ENV_RATE / SR)


# ---------- spectrogram branch ----------

class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    """torchvision's ResNet-18 without the final pool and fc; parameter names match torchvision's. Returns the
    four stage outputs."""

    def __init__(self, in_ch=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        c_in = 64
        for i, c in enumerate(STAGE_C):
            stride = 1 if i == 0 else 2
            setattr(self, f"layer{i + 1}", nn.Sequential(BasicBlock(c_in, c, stride), BasicBlock(c, c, 1)))
            c_in = c

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        out = []
        for i in range(4):
            x = getattr(self, f"layer{i + 1}")(x)
            out.append(x)
        return out


def load_imagenet(resnet, path=PRETRAINED):
    """Loads torchvision ImageNet weights. conv1's RGB filters are summed to one channel and copied to each
    input channel divided by the channel count (x 0.5 for 2). fc is dropped; the file has no
    num_batches_tracked. Every other key must match both ways. Returns the dropped file keys."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    dropped = sorted(k for k in sd if k.startswith("fc."))
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    in_ch = resnet.conv1.weight.shape[1]
    sd["conv1.weight"] = sd["conv1.weight"].sum(1, keepdim=True).repeat(1, in_ch, 1, 1) / in_ch
    missing, unexpected = resnet.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise SystemExit(f"ImageNet weights do not match: missing {missing}, unexpected {unexpected}")
    return dropped


def _time_stats(x):
    """Mean and std over the last axis."""
    return x.mean(dim=-1), (x.var(dim=-1, correction=0) + 1e-5).sqrt()


class FreqAttnPool(nn.Module):
    """B x C x F x T -> B x 2C: softmax attention over frequency rows at each time step (a 1x1 conv score,
    zero-initialised so it starts uniform), then mean and std over time."""

    def __init__(self, c):
        super().__init__()
        self.score = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, x):
        z = (x * self.score(x).softmax(dim=2)).sum(dim=2)
        return torch.cat(_time_stats(z), dim=1)


class FreqKeepPool(nn.Module):
    """B x C x F x T -> B x d: mean and std over time per (channel, frequency row), flattened, projected."""

    def __init__(self, c, f, d=FREQ_D):
        super().__init__()
        self.proj = nn.Linear(2 * c * f, d)

    def forward(self, x):
        return self.proj(torch.cat(_time_stats(x), dim=1).flatten(1))


# ---------- rhythm and ultrasound branches ----------

def coarse_matrix(fine=FINE_LAGS, bins=COARSE_BINS, max_lag=MAX_LAG):
    """MAX_LAG x bins averaging matrix: bin i averages lags in (e_i, e_i+1], edges log-spaced from `fine` ms
    to `max_lag` ms. Row j is lag j + 1."""
    edges = np.logspace(np.log10(fine), np.log10(max_lag), bins + 1)
    lags = np.arange(1, max_lag + 1)
    m = np.zeros((max_lag, bins), np.float32)
    for i in range(bins):
        sel = (lags > edges[i]) & (lags <= edges[i + 1] + 1e-9)
        m[sel, i] = 1.0 / sel.sum()
    return torch.from_numpy(m)


def run_autocorr(h, lengths, lags=MAX_LAG):
    """Unbiased normalised autocorrelation of each channel of h (R x C x Lmax, run r valid over its first
    lengths[r] steps) at lags 1..lags: centred on the valid part, each lag's sum divided by its overlap count
    (L - lag), then by the lag-0 value. Lags at or beyond L read 0."""
    Lmax = h.shape[2]
    idx = torch.arange(Lmax, device=h.device)
    valid = (idx[None] < lengths[:, None]).to(h.dtype)[:, None]
    h = h * valid
    h = (h - h.sum(dim=2, keepdim=True) / lengths[:, None, None].to(h.dtype)) * valid
    n = 1 << math.ceil(math.log2(Lmax + lags + 1))          # no wrap-around up to `lags`
    ac = torch.fft.irfft(torch.fft.rfft(h, n=n).abs() ** 2, n=n)[..., :lags + 1]
    cnt = (lengths[:, None] - torch.arange(lags + 1, device=h.device)[None]).clamp(min=1).to(h.dtype)
    ac = ac / cnt[:, None]
    return ac[..., 1:] / (ac[..., :1] + 1e-6)


def reliability(lengths, coarse):
    """R -> R x 140: log(1 + cycles observed) at lags 1..100 and averaged over the coarse bins."""
    lag = torch.arange(1, MAX_LAG + 1, device=lengths.device, dtype=torch.float32)
    rel = torch.log1p((lengths[:, None].float() - lag).clamp(min=0) / lag)
    return torch.cat([rel[:, :FINE_LAGS], rel @ coarse], dim=1)


def run_features(h, lengths, coarse):
    """Stitched runs R x C x Lmax -> R x (C * 140 + 140)."""
    ac = run_autocorr(h, lengths)
    return torch.cat([ac[..., :FINE_LAGS].flatten(1), (ac @ coarse).flatten(1), reliability(lengths, coarse)], dim=1)


def stitch_runs(traces, mask, cont, eo, step=2):
    """traces N x C x T (the valid windows of mask, in order, each the full window at env/step resolution).
    A run is a maximal sequence of valid windows of one group, each with cont True after the first. Each run's
    traces are joined and cropped to the group's time crop: from eo // step in its first window to the same
    point plus ENV_CROP // step in its last. Returns padded runs R x C x Lmax, lengths R, and the run of each
    valid window (N)."""
    T = traces.shape[2]
    first = [int(e) // step for e in eo.tolist()]
    m, c = mask.tolist(), cont.tolist()
    runs, run_of, i = [], [], 0
    for b in range(len(m)):
        for j in range(len(m[b])):
            if not m[b][j]:
                continue
            if j > 0 and m[b][j - 1] and c[b][j]:
                runs[-1][1].append(i)
            else:
                runs.append((b, [i]))
            run_of.append(len(runs) - 1)
            i += 1
    pieces, lengths = [], []
    for b, ws in runs:
        s = first[b]
        n = (len(ws) - 1) * T + ENV_CROP // step
        x = traces[ws].transpose(0, 1).reshape(traces.shape[1], -1)[:, s:s + n]
        pieces.append(x)
        lengths.append(x.shape[1])
    Lmax = max(lengths)
    out = traces.new_zeros(len(pieces), traces.shape[1], Lmax)
    for r, x in enumerate(pieces):
        out[r, :, :x.shape[1]] = x
    return out, torch.tensor(lengths, device=traces.device), torch.tensor(run_of, device=traces.device)


class RhythmBranch(nn.Module):
    def __init__(self, c_in=len(RHYTHM_CH), traces=TRACES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 9, stride=2, padding=4), nn.BatchNorm1d(32), nn.ReLU(),   # 0.5 ms -> 1 ms
            nn.Conv1d(32, traces, 1))
        self.register_buffer("coarse", coarse_matrix(), persistent=False)

    def forward(self, env, mask, cont, eo):
        """env N x 5 x 10000 (valid windows, full length) -> N x RHYTHM_D."""
        traces = self.net(env)
        runs, lengths, run_of = stitch_runs(traces, mask, cont, eo)
        return torch.cat([run_features(runs, lengths, self.coarse)[run_of], traces.mean(dim=2)], dim=1)


class UltraBranch(nn.Module):
    def __init__(self, c_in=len(ULTRA_CH), d=ULTRA_D):
        super().__init__()
        layers, c = [], c_in
        for c_out in (16, 32, d):
            layers += [nn.Conv1d(c, c_out, 9, stride=4, padding=4), nn.BatchNorm1d(c_out), nn.ReLU()]
            c = c_out
        self.net = nn.Sequential(*layers)

    def forward(self, env):
        return self.net(env).mean(dim=2)


# ---------- the network ----------

def group_mask(table, families):
    """Per class of a species table (run.json "species"): is its family one of `families`? Stops on a family the
    table does not have."""
    unknown = sorted(set(families) - set(table["families"]))
    if unknown:
        raise SystemExit(f"no family {unknown} in this species table")
    return [table["families"][f] in set(families) for f in table["fam_of_species"]]


def readings_group(info):
    """The group-readings mask of a run (its run.json, or last.pt's "info"), or None for a run without them."""
    families = info["settings"].get("group_readings")
    return group_mask(info["species"], families) if families else None


class Flagship(nn.Module):
    def __init__(self, fam_of_species, base, prior, K=K_READINGS, d=D, pretrained=PRETRAINED, dropout=0.0,
                 group=None):
        super().__init__()
        self.drop = nn.Dropout(dropout)    # on window embeddings and h; 0 in v3
        S, Fm = len(fam_of_species), int(max(fam_of_species)) + 1
        self.resnet = ResNet18(2)
        if pretrained:
            load_imagenet(self.resnet, pretrained)
        self.keep = nn.ModuleList(FreqKeepPool(c, f) for c, f in zip(STAGE_C[:2], STAGE_F))
        self.pools = nn.ModuleList(FreqAttnPool(c) for c in STAGE_C[2:])
        self.rhythm = RhythmBranch()
        self.ultra = UltraBranch()
        self.sound_norm, self.rhythm_norm = nn.LayerNorm(SOUND_D), nn.LayerNorm(RHYTHM_D)
        self.embed = nn.Linear(SOUND_D + RHYTHM_D, d)
        self.pos = nn.Parameter(torch.randn(W, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, dim_feedforward=4 * d, dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.seq = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.clf = nn.Linear(d + ULTRA_D, S)
        self.r = nn.Linear(d, K)
        self.register_buffer("fam", torch.as_tensor(fam_of_species, dtype=torch.long))
        self.register_buffer("A0", torch.as_tensor(base, dtype=torch.float32))
        self.register_buffer("log_prior", torch.as_tensor(np.log(np.asarray(prior, np.float64)), dtype=torch.float32))
        self.A = nn.Parameter(self.A0.clone())
        self.Bfam = nn.Parameter(torch.full((Fm, K), K ** -0.5))   # the sum of K readings keeps r's scale
        self.Boff = nn.Parameter(torch.zeros(S, K))
        self.r_group = None
        if group is not None:               # last, so every other module's start is the one without it
            self.r_group = nn.Linear(d, K)
            self.register_buffer("grp", torch.as_tensor(group, dtype=torch.float32), persistent=False)

    def sound(self, spec):
        s = self.resnet(spec)
        return self.sound_norm(torch.cat([k(x) for k, x in zip(self.keep, s[:2])]
                                         + [p(x) for p, x in zip(self.pools, s[2:])], dim=1))

    def forward(self, spec, env, mask, cont, eo, rhythm_off=None):
        """spec B x W x 2 x 129 x 410 (cropped), env B x W x 8 x 10000 (full windows), mask B x W (True = a real
        window; window 0 always real), cont B x W (True = audio follows the previous window), eo B (env offset of
        the group's crop), rhythm_off B (True = zero the rhythm features of that group). Returns logits (B x S,
        before the prior), readings r (B x K) and h (B x d)."""
        B, Wn = mask.shape
        flat = mask.reshape(-1)
        env_v = env.reshape(B * Wn, *env.shape[2:])[flat]
        sound = self.sound(spec.reshape(B * Wn, *spec.shape[2:])[flat])
        rhythm = self.rhythm_norm(self.rhythm(env_v[:, list(RHYTHM_CH)], mask, cont, eo))
        if rhythm_off is not None:
            keep = (~rhythm_off).repeat_interleave(Wn)[flat]
            rhythm = rhythm * keep[:, None].to(rhythm.dtype)
        eo_w = eo.repeat_interleave(Wn)[flat].tolist()
        ultra = self.ultra(torch.stack([env_v[i, list(ULTRA_CH), o:o + ENV_CROP] for i, o in enumerate(eo_w)]))
        e = self.drop(self.embed(torch.cat([sound, rhythm], dim=1)))
        seq = e.new_zeros(B * Wn, e.shape[1])
        seq[flat] = e
        seq = seq.view(B, Wn, -1) + self.pos[:Wn]
        seq = self.seq(seq, src_key_padding_mask=~mask)
        m = mask.to(seq.dtype)[..., None]
        n = m.sum(dim=1)
        h = self.drop(self.out_norm((seq * m).sum(dim=1) / n))
        u = ultra.new_zeros(B * Wn, ultra.shape[1])
        u[flat] = ultra
        u = (u.view(B, Wn, -1) * m).sum(dim=1) / n
        r = self.r(h)
        if self.r_group is not None:
            r = torch.cat([r, self.r_group(h)], dim=1)
        return {"logits": self.clf(torch.cat([h, u], dim=1)), "r": r, "h": h}

    def slope(self):
        return self.Bfam[self.fam] + self.Boff

    def posterior(self, logits):
        return (logits + self.log_prior).softmax(dim=1)

    def _split(self, r):
        K = self.r.out_features
        if r.shape[-1] != 2 * K:
            raise ValueError(f"this network has group readings: r must be [r, r_g], {2 * K} wide, not {r.shape[-1]}")
        return r[:, :K], r[:, K:]

    def temperature(self, p, r):
        """T(p) = p @ A + ((p @ slope) * r).sum(1); with group readings see the module docstring."""
        if self.r_group is None:
            return p @ self.A + ((p @ self.slope()) * r).sum(dim=1)
        r, r_g = self._split(r)
        s = self.slope()
        return p @ self.A + (((p * (1 - self.grp)) @ s) * r).sum(dim=1) + (((p * self.grp) @ s) * r_g).sum(dim=1)

    def adjustment(self, species, r):
        """adj_true = (slope[true] * r).sum(1); with group readings r_g for an in-group true class."""
        if self.r_group is None:
            return (self.slope()[species] * r).sum(dim=1)
        r, r_g = self._split(r)
        return (self.slope()[species] * torch.where(self.grp[species, None] > 0, r_g, r)).sum(dim=1)

    def penalty(self):
        return (self.Boff ** 2).sum() + ((self.A - self.A0) ** 2).sum()

    def param_groups(self, lr_resnet, lr_rest, wd):
        """ResNet at lr_resnet, everything else at lr_rest. Weight decay on conv and linear weights only (not on
        biases, norms, the position embedding, A, Bfam or Boff, which have their own targets)."""
        groups = {}
        for name, p in self.named_parameters():
            lr = lr_resnet if name.startswith("resnet.") else lr_rest
            decay = p.ndim > 1 and name not in ("pos", "Bfam", "Boff")
            groups.setdefault((lr, decay), []).append(p)
        return [{"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd if decay else 0.0}
                for (lr, decay), ps in groups.items()]


# ---------- the cache ----------

def _norm_stats(meta, name, n_ch):
    """Per-channel train mean and std of one array from meta.json. Accepts meta["norm"][f"{name}_mean"|"_std"] (the
    cache builder's layout), meta["norm"][name]["mean"|"std"], meta[name]["mean"|"std"] or
    meta[f"{name}_mean"|f"{name}_std"]."""
    for get in (lambda m: {"mean": m["norm"][f"{name}_mean"], "std": m["norm"][f"{name}_std"]},
                lambda m: m["norm"][name], lambda m: m[name],
                lambda m: {"mean": m[f"{name}_mean"], "std": m[f"{name}_std"]}):
        try:
            d = get(meta)
            mean, std = np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32)
        except (KeyError, TypeError):
            continue
        if mean.shape == (n_ch,) and std.shape == (n_ch,):
            return mean, np.maximum(std, 1e-6)
    raise SystemExit(f"meta.json has no per-channel mean and std for {name} ({n_ch} channels)")


def available(native_sr):
    """8 env channels -> True where usable: the broadband envelope always; an octave band only if the native
    rate holds the whole band (prepare_data.band_top gives top == hi)."""
    sys.path.insert(0, str(ROOT / "data"))
    from prepare_data import band_top
    out = [True]
    for lo, hi in OCT_BANDS:
        t = band_top(lo, hi, int(native_sr))
        out.append(t is not None and t[2] == hi)
    return np.array(out)


class Cache:
    """The v3 cache: index rows grouped by recording in position order, memory-mapped arrays opened lazily (so
    each DataLoader worker opens its own). Native rate per recording from the index's native_sr column if it has
    one, else data/decoded.csv."""

    def __init__(self, root=CACHE, decoded=DECODED):
        self.root = Path(root)
        rows = list(csv.DictReader(open(self.root / "index.csv")))
        self.meta = json.loads((self.root / "meta.json").read_text())
        parts = {r["part"] for r in rows}
        if parts - {"train", "val"}:
            raise SystemExit(f"the cache holds parts {sorted(parts)}; only train and val are allowed")
        self.n = len(rows)
        self.rec_rows, self.part, self.src = {}, {}, [None] * self.n
        for r in rows:
            k = r["recording_id"]
            self.rec_rows.setdefault(k, []).append((int(r["pos"]), int(r["row"])))
            self.part[k] = r["part"]
            self.src[int(r["row"])] = (int(r["shard"]), int(r["idx"]))
        for k in self.rec_rows:
            self.rec_rows[k] = [row for _, row in sorted(self.rec_rows[k])]
        if rows and "native_sr" in rows[0]:
            sr = {r["recording_id"]: r["native_sr"] for r in rows}
        else:
            sr = {d["recording_id"]: d["native_sr"] for d in csv.DictReader(open(decoded))}
        missing = sorted(set(self.part) - set(sr))
        if missing:
            raise SystemExit(f"no native rate for {len(missing)} recordings, e.g. {missing[:3]}")
        by_sr = {s: available(s) for s in {sr[k] for k in self.part}}
        self.avail = {k: by_sr[sr[k]] for k in self.part}
        self.row_rec = [None] * self.n
        for k, rr in self.rec_rows.items():
            for row in rr:
                self.row_rec[row] = k
        self.spec_mean, self.spec_std = _norm_stats(self.meta, "spec", 2)
        self.env_mean, self.env_std = _norm_stats(self.meta, "env", 8)
        self._spec = self._env = None

    def __getstate__(self):                 # workers reopen the maps; never pickle a memmap
        return {**self.__dict__, "_spec": None, "_env": None}

    def recordings(self, part):
        return sorted(k for k, p in self.part.items() if p == part)

    def windows(self, part):
        return sum(len(self.rec_rows[k]) for k in self.recordings(part))

    @property
    def spec(self):
        if self._spec is None:
            self._spec = np.load(self.root / "spec.npy", mmap_mode="r")
        return self._spec

    @property
    def env(self):
        if self._env is None:
            self._env = np.load(self.root / "env.npy", mmap_mode="r")
        return self._env

    def raw_group(self, rows):
        """Raw cache values of one group, padded to W: spec W x 2 x 129 x 430 and env W x 8 x 10000 (float32,
        unavailable bands blanked to 0), mask W, cont W (the window is the next stored window after the
        previous one, so its audio follows on)."""
        n = len(rows)
        spec = np.zeros((W, 2, N_BINS, SPEC_T), np.float32)
        env = np.zeros((W, 8, ENV_T), np.float32)
        lo, hi = min(rows), max(rows)
        if hi - lo + 1 == n and list(rows) == list(range(lo, hi + 1)):
            spec[:n], env[:n] = self.spec[lo:hi + 1], self.env[lo:hi + 1]
        else:
            for j, r in enumerate(rows):
                spec[j], env[j] = self.spec[r], self.env[r]
        env[:n, ~self.avail[self.row_rec[rows[0]]]] = 0.0
        mask = np.zeros(W, bool)
        mask[:n] = True
        cont = np.zeros(W, bool)
        for j in range(1, n):
            (s0, i0), (s1, i1) = self.src[rows[j - 1]], self.src[rows[j]]
            cont[j] = s0 == s1 and i1 == i0 + 1
        return spec, env, mask, cont


def gain(x, g):
    """Song gain on background-adjusted dB: power above the background scaled by g; x <= 0 unchanged."""
    pos = x > 0
    out = x.copy()
    out[pos] = 10 * np.log10(1 + g * (10 ** (x[pos] / 10) - 1))
    return out


class Groups(Dataset):
    """Item (rows, seed, train) -> spec W x 2 x 129 x 410 (cropped, standardised), env W x 8 x 10000
    (standardised; the model crops it), mask W, cont W, eo (env offset of the crop), rhythm_off.
    Train items are augmented from their own seed (so a batch is the same on resume, whatever the worker):
    one time shift per group, song gain per group on channel 0, ultrasound cut-off per group, rhythm off per
    group, up to 2 frequency masks per window. Eval items take the centre crop. With `noise` (model.noise_mix,
    train_flagship --noise-mix) a train group is first mixed with a donor's background noise, from its own random
    stream, so every other draw is the same as without it; None (the default) leaves every item as it was."""

    def __init__(self, cache, process_p=0.0, noise=None):
        self.cache, self.process_p, self.noise = cache, process_p, noise

    def __len__(self):
        return self.cache.n

    def __getitem__(self, item):
        rows, seed, train = item[:3]
        warm = item[3] if len(item) > 3 else None
        c, n = self.cache, len(rows)
        raw_s, env, mask, cont = c.raw_group(list(rows))
        if train and self.noise is not None:    # D9 noise mixing on the windows as cached, before any other step
            k = c.row_rec[rows[0]]
            raw_s, env = self.noise(raw_s, env, n, k, c.avail[k], seed)
        rng = np.random.default_rng(seed) if train else None
        if warm is None:
            o = int(rng.integers(0, SPEC_T - SPEC_CROP + 1)) if train else CENTRE
            prng = np.random.default_rng((seed, 2)) if train else None
            if train and prng.random() < self.process_p:   # processed like a twin, unwarped, so "processed"
                fr, cr = math.exp(prng.uniform(0, WARM_MAX_LOG)), math.exp(prng.uniform(0, WARM_C_MAX))
                raw_s, env, lcut = warm_group(raw_s, env, n, 1.0, 1.0, prng.uniform(*WARM_CUT), fr, cr)
                cont = np.zeros_like(cont)  # is not a cue that only twins carry
                o = min(o, warm_offset(SPEC_T, lcut, 1.0))
        else:                               # a warming twin: same draws as its twin, only f and c differ
            f, c_, fr, cr = warm
            cut = np.random.default_rng((seed, int(f > 1))).uniform(*WARM_CUT)   # own draw per twin
            raw_s, env, lcut = warm_group(raw_s, env, n, f, c_, cut, fr, cr)
            cont = np.zeros_like(cont)      # no stitching: a stretched window's tail is padding
            o = warm_offset(raw_s.shape[-1], lcut, rng.random())
        spec = raw_s[:, :, :, o:o + SPEC_CROP].copy()
        off = False
        if train:
            g = 10 ** (rng.uniform(-GAIN_DB, GAIN_DB) / 10)
            spec[:n, 0] = gain(spec[:n, 0], g)
            if rng.random() < ULTRA_CUT_P:
                env[:n, list(ULTRA_EDGES[int(rng.choice(list(ULTRA_EDGES)))])] = 0.0
            off = bool(rng.random() < RHYTHM_OFF_P) and warm is None
        spec[:n] = (spec[:n] - c.spec_mean[:, None, None]) / c.spec_std[:, None, None]
        env[:n] = (env[:n] - c.env_mean[:, None]) / c.env_std[:, None]
        if train:
            for j in range(n):
                for _ in range(int(rng.integers(0, MAX_FMASKS + 1))):
                    w = int(rng.integers(1, FMASK_MAX + 1))
                    f0 = int(rng.integers(0, N_BINS - w + 1))
                    spec[j, :, f0:f0 + w] = 0.0
        return (torch.from_numpy(spec), torch.from_numpy(env), torch.from_numpy(mask), torch.from_numpy(cont),
                torch.tensor(env_offset(o)), torch.tensor(off))


# ---------- warming partners ----------

WARM_CUT = (0.25, 0.45)                 # low-pass, cycles per OUTPUT sample, drawn per twin


WARM_PAD = 32                           # reflect padding (input samples) so the FFT's wrap-around stays off the window


def _resample_axis(x, size, axis, cut):
    """Band-limited resampling of one axis to `size` samples by FFT (zero-padded or truncated spectrum, reflect
    padding against wrap-around), low-passed with a raised-cosine edge from 0.9 to 1.1 x `cut` cycles per OUTPUT
    sample. Levels (the mean) are kept."""
    x = np.moveaxis(np.asarray(x, np.float32), axis, -1)
    n = x.shape[-1]
    pad = min(WARM_PAD, n - 1)
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="reflect")
    N = n + 2 * pad
    M = round(N * size / n)
    X = np.fft.rfft(xp, axis=-1)
    k = np.arange(min(X.shape[-1], M // 2 + 1))
    edge = np.clip((k / M - 0.9 * cut) / (0.2 * cut), 0, 1)
    gain = (0.5 + 0.5 * np.cos(np.pi * edge)) * (M / N)
    Y = np.zeros(x.shape[:-1] + (M // 2 + 1,), np.complex64)
    Y[..., :len(k)] = X[..., :len(k)] * gain
    y = np.fft.irfft(Y, M, axis=-1)
    s0 = round(pad * M / N)
    y = y[..., s0:s0 + size].astype(np.float32)
    if y.shape[-1] < size:
        y = np.concatenate([y, np.repeat(y[..., -1:], size - y.shape[-1], axis=-1)], axis=-1)
    return np.moveaxis(y, -1, axis)


def warm_group(raw_s, env, n, f, c, cut, f_ref, c_ref):
    """A group as if the insect were warmer (f > 1) or cooler (f < 1). Raw (unstandardised) values in and out.
    - Time: every window resampled so the song runs SPEC_T / round(SPEC_T / f) times faster (the factor actually
      applied; envelopes by the same factor), low-passed at `cut` cycles per output sample. Speeding a window up
      also speeds up its background noise, which a network could read as "warm"; each twin draws its own cut
      (WARM_CUT), whose spread swamps that cue.
    - Pitch: the frequency axis scaled by c (always resampled, so c = 1 looks the same).
    - Shared marks: both twins of a pair get the same top-row fill (rows from round(129 / c_ref) copy the row
      below) and the same zero tail in the envelopes (from round(10,000 / f_ref)), where c_ref and f_ref are the
      pair's larger factors; so neither padding nor fill tells the warm twin from the cool one.
    Unavailable bands stay 0. Returns (spec, env, env samples before the tail)."""
    T2 = round(SPEC_T / f)
    L2 = round(ENV_T * T2 / SPEC_T)
    s = np.zeros((raw_s.shape[0], raw_s.shape[1], N_BINS, T2), np.float32)
    x = _resample_axis(raw_s[:n], T2, 3, cut)
    nb = round(N_BINS * c)
    x = _resample_axis(x, nb, 2, 0.45)
    s[:n] = x[:, :, :N_BINS] if nb >= N_BINS else np.concatenate(
        [x, np.repeat(x[:, :, -1:], N_BINS - nb, axis=2)], axis=2)
    top = round(N_BINS / c_ref)
    if top < N_BINS:
        s[:n, :, top:] = s[:n, :, top - 1:top]
    lcut = min(round(ENV_T / f_ref), ENV_T)
    e = np.zeros_like(env)
    y = _resample_axis(env[:n], L2, 2, cut)
    m = min(L2, lcut)
    e[:n, :, :m] = y[..., :m]
    for j in range(n):                      # blanked (unavailable) bands stay exactly 0
        e[j, ~env[j].any(axis=1)] = 0.0
    return s, e, lcut


def warm_offset(T2, lcut, u):
    """Crop start for a twin of T2 frames whose envelopes are real up to sample lcut, at relative position u in
    [0, 1): the envelope crop plus the rhythm CNN's reach (WARM_RF) stays inside the real samples."""
    hi = T2 - SPEC_CROP
    while hi > 0 and env_offset(hi) + ENV_CROP + WARM_RF > lcut:
        hi -= 1
    return int(round(u * max(hi, 0)))


def warm_factors(b_family, dt_range=WARM_DT, carrier=0.0, rng=None):
    """One pair: dt uniform in [lo, min(hi, cap)] (cap keeps |b dt| <= WARM_MAX_LOG). Time factors are rounded to
    whole spectrogram frames and each twin's offset recomputed from the factor actually applied. Returns
    ((f_w, c_w, f_ref, c_ref), dt_w), ((f_c, c_c, f_ref, c_ref), dt_c) with dt_w > 0 > dt_c."""
    lo, hi = dt_range
    b = max(b_family, 1e-9)
    hi = max(min(hi, WARM_MAX_LOG / b), lo)
    dt = min(float(rng.uniform(lo, hi)), WARM_MAX_LOG / b)
    fw = SPEC_T / round(SPEC_T / math.exp(b * dt))
    fc = SPEC_T / round(SPEC_T * math.exp(b * dt))
    cw, cc = math.exp(carrier * dt), math.exp(-carrier * dt)
    ref = (max(fw, 1 / fc), max(cw, 1 / cc))
    return ((fw, cw) + ref, math.log(fw) / b), ((fc, cc) + ref, math.log(fc) / b)


def group_rows(rows, rng):
    """Up to W consecutive song windows of one recording, from a uniform start."""
    if len(rows) <= W:
        return list(rows)
    s = int(rng.integers(0, len(rows) - W + 1))
    return list(rows[s:s + W])


def eval_groups(rows):
    """All of a recording's windows in consecutive groups of W (the last may be shorter)."""
    return [list(rows[i:i + W]) for i in range(0, len(rows), W)]


class GroupBatches(Sampler):
    """Batches of `groups` groups. "recording": a train recording uniformly; "tempered": a species with
    probability proportional to (its train recordings) ** 0.5, then one of its recordings uniformly; "recordist":
    a recordist with probability proportional to (their train recordings) ** 0.5, then one of their recordings
    uniformly (needs `persons`). Each batch item is (rows, seed, True, the recording's position in `recs`).
    With pairs > 0 (needs warm_b, recording -> family warming coefficient), each batch then gets `pairs` warm
    and cool twins of extra groups drawn the same way, from a separate random stream so the main draws equal a
    run without pairs; twin items are (rows, seed, True, i, (f, c, f_ref, c_ref), dt), warm then cool. Deterministic in (seed, stage, pass);
    `start` skips batches already done."""

    def __init__(self, rec_rows, recs, species, n_batches, groups, mode, seed, stage, pas, start=0, power=0.5,
                 persons=None, pairs=0, warm_b=None, carrier=0.0):
        self.rec_rows, self.recs, self.n_batches, self.groups = rec_rows, recs, n_batches, groups
        self.mode, self.key, self.start = mode, (seed, stage, pas), start
        self.pairs, self.warm_b, self.carrier = pairs, warm_b, carrier
        by = {}
        for i, k in enumerate(recs):
            by.setdefault(species[k] if mode != "recordist" else persons[k], []).append(i)
        self.sp_recs = [by[s] for s in sorted(by)]
        w = np.array([len(v) for v in self.sp_recs], np.float64) ** power
        self.sp_p = w / w.sum()

    def __len__(self):
        return self.n_batches - self.start

    def _draw(self, rng):
        if self.mode in ("tempered", "recordist"):
            cand = self.sp_recs[rng.choice(len(self.sp_recs), p=self.sp_p)]
            return cand[int(rng.integers(0, len(cand)))]
        return int(rng.integers(0, len(self.recs)))

    def batches(self):
        rng = np.random.default_rng(self.key)
        prng = np.random.default_rng((*self.key, 1))
        for _ in range(self.n_batches):
            out = []
            for _ in range(self.groups):
                i = self._draw(rng)
                rows = group_rows(self.rec_rows[self.recs[i]], rng)
                out.append((tuple(rows), int(rng.integers(0, 2 ** 62)), True, i))
            for _ in range(self.pairs):
                i = self._draw(prng)
                rows = tuple(group_rows(self.rec_rows[self.recs[i]], prng))
                seed = int(prng.integers(0, 2 ** 62))
                (wf, dtw), (cf, dtc) = warm_factors(self.warm_b[self.recs[i]], carrier=self.carrier, rng=prng)
                out.append((rows, seed, True, i, wf, dtw))
                out.append((rows, seed, True, i, cf, dtc))
            yield out

    def __iter__(self):
        for b, batch in enumerate(self.batches()):
            if b >= self.start:
                yield batch


class TrainGroups(Groups):
    """Groups whose items carry the recording index and the warming offset (0 for ordinary items), last."""

    def __getitem__(self, item):
        rows, seed, train, i = item[:4]
        warm, dt = (item[4], item[5]) if len(item) > 4 else (None, 0.0)
        base = (list(rows), seed, train) + ((warm,) if warm is not None else ())
        return (*super().__getitem__(base), torch.tensor(i), torch.tensor(dt, dtype=torch.float32))


# ---------- BatchNorm statistics and scoring ----------

def bn_groups(cache, recs, n_windows=2_000, seed=0):
    """A fixed, seeded set of train groups holding about n_windows windows (recording-uniform draws)."""
    rng = np.random.default_rng((seed, 7))
    out, n = [], 0
    while n < n_windows:
        rows = group_rows(cache.rec_rows[recs[int(rng.integers(0, len(recs)))]], rng)
        out.append(rows)
        n += len(rows)
    return out


def _loader(cache, groups, batch_groups, workers):
    items = [(list(g), 0, False) for g in groups]
    batches = [items[i:i + batch_groups] for i in range(0, len(items), batch_groups)]
    return DataLoader(Groups(cache), batch_sampler=batches, num_workers=workers,
                      multiprocessing_context="spawn" if workers else None)


@torch.no_grad()
def recompute_bn(model, cache, groups, dev, batch_groups=8, workers=0):
    """Reset every BatchNorm and re-estimate its statistics (cumulative average) on the given train groups,
    centre crop, no augmentation, dropout off. Leaves the model in eval mode."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    for spec, env, mask, cont, eo, _ in _loader(cache, groups, batch_groups, workers):
        model(spec.to(dev), env.to(dev), mask.to(dev), cont.to(dev), eo.to(dev))
    for m in bns:
        m.momentum = 0.1
    model.eval()


class Scorer(nn.Module):
    """The scorer's interface. Raw cache values in, as Cache.raw_group gives them (spec B x W x 2 x 129 x 430,
    env B x W x 8 x 10000 with unavailable bands already blanked, mask B x W, cont B x W); centre crop and
    standardisation (meta.json train statistics) happen here, exactly as Groups does for eval items.
    forward(spec, env, mask, cont, rhythm=True, ultrasound=True, species=None) -> (T [B], logits + log prior
    [B, S], readings [B, K], or [B, 2K] with group readings). ultrasound=False empties env channels 5-7 (raw 0, as the 16 kHz cut-off in
    training); rhythm=False zeroes the rhythm features; species (true indices) replaces p with one-hot."""

    def __init__(self, net, species, spec_mean, spec_std, env_mean, env_std):
        super().__init__()
        self.net, self.species = net, list(species)
        for k, v in (("spec_mean", spec_mean), ("spec_std", spec_std), ("env_mean", env_mean), ("env_std", env_std)):
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

    def forward(self, spec, env, mask, cont=None, rhythm=True, ultrasound=True, species=None):
        if cont is None:
            raise ValueError("pass cont (Cache.raw_group gives it): which windows continue the previous one's audio")
        mask = mask.bool()
        spec = spec[..., CENTRE:CENTRE + SPEC_CROP].float()
        env = env.float()
        if not ultrasound:
            env = env.clone()
            env[:, :, list(ULTRA_CH)] = 0.0
        m = mask[..., None, None, None].to(spec.dtype)
        spec = (spec - self.spec_mean[:, None, None]) / self.spec_std[:, None, None] * m
        env = (env - self.env_mean[:, None]) / self.env_std[:, None] * mask[..., None, None].to(env.dtype)
        B = mask.shape[0]
        eo = torch.full((B,), env_offset(CENTRE), dtype=torch.long, device=mask.device)
        off = None if rhythm else torch.ones(B, dtype=torch.bool, device=mask.device)
        out = self.net(spec, env, mask, cont.bool(), eo, rhythm_off=off)
        logits = out["logits"] + self.net.log_prior
        p = logits.softmax(1) if species is None else F.one_hot(species.long(), len(self.species)).to(logits.dtype)
        return self.net.temperature(p, out["r"]), logits, out["r"]


def load_for_scoring(path, device, cache=None, workers=0):
    """last.pt -> Scorer in eval mode: EMA weights, BatchNorm statistics recomputed on the run's 2,000 seeded
    train windows (centre crop). The cache must be the one the run trained on (meta.json and index.csv sha).
    For runs that trained on this one cache's train part only: a run with an ECOSoundSet cache, extra caches or
    an exclusion list drew from another train mix and is refused here (score_split.load_run loads it)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    info = ck["info"]
    other = sorted({"eco_cache", "extra_caches", "excluded"} & set(info))
    if other:
        raise SystemExit(f"refused: {path} trained on its own train mix ({', '.join(other)}); load it with "
                         "model.score_split.load_run")
    cache = cache if isinstance(cache, Cache) else Cache(cache or info.get("cache", CACHE))
    for name, key in (("meta.json", "meta_sha"), ("index.csv", "index_sha")):
        if hashlib.sha256((cache.root / name).read_bytes()).hexdigest() != info["fingerprints"][key]:
            raise SystemExit(f"{cache.root / name} differs from the cache this run trained on")
    t = info["species"]
    net = Flagship(t["fam_of_species"], t["base"], info["prior"], pretrained=None, group=readings_group(info))
    net.load_state_dict(ck["ema"])
    net.to(device)
    s = info["settings"]
    recompute_bn(net, cache, bn_groups(cache, cache.recordings("train"), s["bn_windows"], s["seed"]), device,
                 workers=workers)
    return Scorer(net, t["species"], cache.spec_mean, cache.spec_std, cache.env_mean, cache.env_std).to(device).eval()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def cosine_factor(step, total, warmup, floor=0.01):
    """Linear warmup over `warmup` steps, then cosine from 1 to `floor` at the last step."""
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(total - warmup - 1, 1)
    return floor + (1 - floor) * (1 + math.cos(math.pi * min(t, 1.0))) / 2
