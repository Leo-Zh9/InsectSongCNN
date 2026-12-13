"""The network of release v1 and its read: species probabilities and a temperature from groups of song windows.

The definition repeats model/flagship.py as the released weights trained on it (sources.json holds that file's
sha256). Input: a group of up to W consecutive song windows of one recording (`mask` marks real windows, `cont` a
window whose audio follows the previous one).
- sound, per window: ResNet18 on the 2 x 129 x 410 crop, stages 1 and 2 by FreqKeepPool, 3 and 4 by FreqAttnPool;
- rhythm: env channels RHYTHM_CH, a 1D CNN to TRACES traces at 1 ms, stitched over a contiguous run of windows and
  cropped to the group's crop (stitch_runs), then run_features plus each window's own trace means;
- ultrasound, per window: env channels ULTRA_CH, a small 1D CNN, pooled; it feeds the species logits only.
Group: Linear(sound + rhythm -> D) per window, position embedding, 2-layer transformer, masked mean -> h. Species
logits = Linear([h, mean ultrasound]); readings r = Linear(h -> K).

The read of a recording (Release.read): each naming member's logits averaged over the groups, then
softmax(logits + that member's log prior); the species probabilities p are the mean over the members. Each
temperature network reads T = p @ A + ((p @ slope) * r).sum(1) per group with that p, slope = family slope + species
offset; a seed's temperature is the mean over the groups and the release's the mean over the seeds.

Time: pooled frame j owns samples [512 j + 96, 512 j + 608) at 44.1 kHz; a crop of frames o .. o + 409 is the env
span from env_offset(o), ENV_CROP samples long.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import frontend

W = 4                                   # windows per group
N_BINS, SPEC_T, ENV_T = 129, 430, 10_000
SR, NFFT, HOP, POOL, ENV_RATE = 44_100, 256, 64, 8, 2_000
FRAME_SAMPLES = HOP * POOL                              # 512 samples, 11.61 ms
FRAME0_START = NFFT // 2 + HOP * (POOL - 1) // 2 - FRAME_SAMPLES // 2   # 96: frame 0 owns [96, 608)
SPEC_CROP = 410
ENV_PER_FRAME = FRAME_SAMPLES * ENV_RATE / SR           # 23.22 env samples per pooled frame
ENV_CROP = round(SPEC_CROP * ENV_PER_FRAME)             # 9,520
CENTRE = (SPEC_T - SPEC_CROP) // 2
RHYTHM_CH, ULTRA_CH = (0, 1, 2, 3, 4), (5, 6, 7)
FINE_LAGS, COARSE_BINS, MAX_LAG = 100, 40, 2500       # 1 ms steps
TRACES, ULTRA_D, D, K_READINGS, FREQ_D = 16, 64, 512, 16, 256
STAGE_C, STAGE_F = (64, 128, 256, 512), (33, 17)      # channels; frequency rows of stages 1 and 2
SOUND_D = 2 * FREQ_D + 2 * (STAGE_C[2] + STAGE_C[3])  # 2048
RUN_D = TRACES * (FINE_LAGS + COARSE_BINS) + FINE_LAGS + COARSE_BINS
RHYTHM_D = RUN_D + TRACES                             # 2396


def env_offset(o):
    """Env sample (0.5 ms) where a spectrogram crop starting at pooled frame o starts."""
    return round((o * FRAME_SAMPLES + FRAME0_START) * ENV_RATE / SR)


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
    """torchvision's ResNet-18 without the final pool and fc. Returns the four stage outputs."""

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


def _time_stats(x):
    """Mean and std over the last axis."""
    return x.mean(dim=-1), (x.var(dim=-1, correction=0) + 1e-5).sqrt()


class FreqAttnPool(nn.Module):
    """B x C x F x T -> B x 2C: softmax attention over frequency rows (a 1x1 conv score), then mean and std over
    time."""

    def __init__(self, c):
        super().__init__()
        self.score = nn.Conv2d(c, 1, 1)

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
    """Unbiased normalised autocorrelation of h (R x C x Lmax, run r valid for lengths[r] steps) at lags 1..lags:
    centred, each lag divided by its overlap count (L - lag), then by lag 0. Lags at or beyond L read 0."""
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
    """traces N x C x T (mask's valid windows in order, at env/step resolution) -> (runs R x C x Lmax, lengths R,
    run of each valid window N). A run is a maximal sequence of a group's valid windows with cont True after the
    first, joined and cropped from eo // step in its first window to that point plus ENV_CROP // step."""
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


class Flagship(nn.Module):
    """The network for inference. Every parameter and buffer comes from a state dict (from_state); the values set
    here only give the shapes."""

    def __init__(self, n_species, n_families, K=K_READINGS, d=D):
        super().__init__()
        self.resnet = ResNet18(2)
        self.keep = nn.ModuleList(FreqKeepPool(c, f) for c, f in zip(STAGE_C[:2], STAGE_F))
        self.pools = nn.ModuleList(FreqAttnPool(c) for c in STAGE_C[2:])
        self.rhythm = RhythmBranch()
        self.ultra = UltraBranch()
        self.sound_norm, self.rhythm_norm = nn.LayerNorm(SOUND_D), nn.LayerNorm(RHYTHM_D)
        self.embed = nn.Linear(SOUND_D + RHYTHM_D, d)
        self.pos = nn.Parameter(torch.zeros(W, d))
        layer = nn.TransformerEncoderLayer(d, 4, dim_feedforward=4 * d, dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.seq = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.clf = nn.Linear(d + ULTRA_D, n_species)
        self.r = nn.Linear(d, K)
        self.register_buffer("fam", torch.zeros(n_species, dtype=torch.long))
        self.register_buffer("A0", torch.zeros(n_species))
        self.register_buffer("log_prior", torch.zeros(n_species))
        self.A = nn.Parameter(torch.zeros(n_species))
        self.Bfam = nn.Parameter(torch.zeros(n_families, K))
        self.Boff = nn.Parameter(torch.zeros(n_species, K))

    @classmethod
    def from_state(cls, state):
        """A network in eval mode holding exactly the tensors of `state`; a missing or extra key stops."""
        net = cls(state["clf.weight"].shape[0], state["Bfam"].shape[0])
        net.load_state_dict(state, strict=True)
        return net.eval().requires_grad_(False)

    def sound(self, spec):
        s = self.resnet(spec)
        return self.sound_norm(torch.cat([k(x) for k, x in zip(self.keep, s[:2])]
                                         + [p(x) for p, x in zip(self.pools, s[2:])], dim=1))

    def forward(self, spec, env, mask, cont, eo):
        """spec B x W x 2 x 129 x 410, env B x W x 8 x 10000, mask B x W (window 0 always real), cont B x W, eo B
        -> logits (B x S, before the prior), r (B x K)."""
        B, Wn = mask.shape
        flat = mask.reshape(-1)
        env_v = env.reshape(B * Wn, *env.shape[2:])[flat]
        sound = self.sound(spec.reshape(B * Wn, *spec.shape[2:])[flat])
        rhythm = self.rhythm_norm(self.rhythm(env_v[:, list(RHYTHM_CH)], mask, cont, eo))
        eo_w = eo.repeat_interleave(Wn)[flat].tolist()
        ultra = self.ultra(torch.stack([env_v[i, list(ULTRA_CH), o:o + ENV_CROP] for i, o in enumerate(eo_w)]))
        e = self.embed(torch.cat([sound, rhythm], dim=1))
        seq = e.new_zeros(B * Wn, e.shape[1])
        seq[flat] = e
        seq = seq.view(B, Wn, -1) + self.pos[:Wn]
        seq = self.seq(seq, src_key_padding_mask=~mask)
        m = mask.to(seq.dtype)[..., None]
        n = m.sum(dim=1)
        h = self.out_norm((seq * m).sum(dim=1) / n)
        u = ultra.new_zeros(B * Wn, ultra.shape[1])
        u[flat] = ultra
        u = (u.view(B, Wn, -1) * m).sum(dim=1) / n
        return {"logits": self.clf(torch.cat([h, u], dim=1)), "r": self.r(h)}

    def slope(self):
        return self.Bfam[self.fam] + self.Boff


# ---------- the read ----------

def standardise(spec, env, mask, norm):
    """Windows as the front end stores them (spec G x W x 2 x 129 x 430, env G x W x 8 x 10000) -> the network's
    input: the centre crop of the spectrogram, both arrays minus the train mean over the train std per channel,
    padded windows 0."""
    mean_s, std_s, mean_e, std_e = (torch.as_tensor(norm[k], dtype=torch.float32)
                                    for k in ("spec_mean", "spec_std", "env_mean", "env_std"))
    spec = spec[..., CENTRE:CENTRE + SPEC_CROP].float()
    env = env.float()
    spec = (spec - mean_s[:, None, None]) / std_s[:, None, None] * mask[..., None, None, None].to(spec.dtype)
    env = (env - mean_e[:, None]) / std_e[:, None] * mask[..., None, None].to(env.dtype)
    return spec, env


@torch.no_grad()
def read_groups(net, norm, spec, env, mask, cont):
    """One network on the groups of a recording -> (logits before the prior G x S, readings G x K), float32 arrays.
    PyTorch's NNPACK route for convolutions is off for the pass and back as it stood after it: from 16 windows in
    one call that route costs 3 to 4 times the time."""
    spec, env, mask, cont = (torch.as_tensor(np.asarray(x)) for x in (spec, env, mask, cont))
    mask, cont = mask.bool(), cont.bool()
    spec, env = standardise(spec, env, mask, norm)
    eo = torch.full((mask.shape[0],), env_offset(CENTRE), dtype=torch.long)
    with torch.backends.nnpack.flags(enabled=False):
        out = net(spec, env, mask, cont, eo)
    return out["logits"].numpy(), out["r"].numpy()


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def temperature(p, A, slope, r):
    """T = p @ A + ((p @ slope) * r).sum(1) for each group's readings r (G x K), p one recording's probabilities."""
    p, A, slope, r = (np.asarray(x, np.float64) for x in (p, A, slope, r))
    return p @ A + ((p @ slope) * r).sum(1)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Release:
    """The networks of one release folder (tools/export_release.py writes it): manifest.json names the naming
    members and the temperature seeds, species.json the species in logit order with their families, norm.json the
    standardisation, frontend.json the front-end settings, which have to be this package's. Weights are plain
    tensors, loaded with weights_only=True. verify stops unless the manifest lists every file this loads and each
    listed file has the manifest's sha256."""

    def __init__(self, folder, verify=True):
        folder = Path(folder)
        self.manifest = json.loads((folder / "manifest.json").read_text())
        self.naming, self.seeds = list(self.manifest["naming"]), list(self.manifest["temperature"])
        if verify:
            loads = ["species.json", "norm.json", "frontend.json"] + [f"{n}.pt" for n in self.naming + self.seeds]
            unlisted = [name for name in loads if name not in self.manifest["files"]]
            if unlisted:
                raise ValueError(f"the manifest of this release does not list {', '.join(unlisted)}")
            for name, sha in self.manifest["files"].items():
                if sha256_file(folder / name) != sha:
                    raise ValueError(f"{name} differs from the file the manifest of this release names")
        frontend.check_settings(json.loads((folder / "frontend.json").read_text()))
        table = json.loads((folder / "species.json").read_text())
        self.species, self.family = table["species"], table["family"]
        self.norm = json.loads((folder / "norm.json").read_text())
        self.nets = {n: Flagship.from_state(torch.load(folder / f"{n}.pt", map_location="cpu", weights_only=True))
                     for n in self.naming + self.seeds}
        for n, net in self.nets.items():
            if net.clf.out_features != len(self.species):
                raise ValueError(f"{n} names {net.clf.out_features} species, species.json {len(self.species)}")

    def read(self, spec, env, mask, cont):
        """The groups of one recording (the front end's arrays) -> probabilities (S, the mean over the naming
        members), temperature (degC, the mean over the seeds), and what they come from: logits (network -> G x S,
        before the prior), r (seed -> G x K), seed_temperature (seed -> degC)."""
        logits, r = {}, {}
        for n in self.naming:
            logits[n], _ = read_groups(self.nets[n], self.norm, spec, env, mask, cont)
        p = np.mean([softmax(logits[n].astype(np.float64).mean(0) + self.nets[n].log_prior.numpy().astype(np.float64))
                     for n in self.naming], axis=0)
        seed_t = {}
        for n in self.seeds:
            net = self.nets[n]
            logits[n], r[n] = read_groups(net, self.norm, spec, env, mask, cont)
            seed_t[n] = float(temperature(p, net.A.numpy(), net.slope().numpy(), r[n]).mean())
        return {"probabilities": p, "temperature": float(np.mean(list(seed_t.values()))), "logits": logits, "r": r,
                "seed_temperature": seed_t}
