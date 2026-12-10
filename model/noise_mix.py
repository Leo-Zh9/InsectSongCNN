"""Training-time noise mixing of notes/DECISIONS.md D9 (10 Dec lines), the stationary kind, for the arm R14 runs.

    train_flagship ... --noise-mix data/.cache/noise_d9          # off unless given

What a training group gets. With probability P_MIX, independently per group (a group is the trainer's item: up to
four consecutive song windows of one recording, so the share of windows mixed is P_MIX as well):
- a donor: a recordist drawn with weight proportional to the square root of their eligible donor recordings, then
  one of their recordings uniformly. Donors are the rows of donors.npz (data/noise_pool.py, (b)): cached train
  rows of fold-1, iNaturalist and the added xeno-canto rows, eligible when the background's own prominence is under
  6 dB. NoiseMix refuses to start unless every eligible donor is a training recording of the run and none is a
  val, test, dev, ECO-test or locked test row (held_ids);
- a target song level tau, uniform on LEVEL_DB. The song level is the record's (z_snr.py, noise_probe): the 99th
  percentile of cache channel 0 per window, median over the windows (here the group's, at most four). A group
  whose own level is at or under tau is left as it is: noise cannot raise a song level;
- fresh noise for every window of the group (synthesise): white Gaussian noise shaped to the donor's background
  spectrum bg and read by the project's own code, so the spectrogram is the probe's stationary noise (each bin's
  median over frames is bg, model.noise_probe.stationary_noise) and the envelope channels are the envelopes of
  that same signal, fluctuating as a background's do. No noise window is reused: each is drawn once, from the
  item's seed. (The probe gave the envelope channels a constant at the donor's median band levels, which after
  the background subtraction sat flat at or near 0; a first version of this module did the same and drew the
  spectrogram noise from a bank of 32 windows, each about 750 times a pass. Both were replaced before any run.);
- one gain g for the group, solved (Brent, XTOL) so that the group's song level after mixing equals tau.
- the ultrasound channels blanked: env channels 6 and 7 (32 to 128 kHz) of a mixed group are set to 0 exactly as
  the trainer's 32 kHz ultrasound cut-off sets them (flagship.ULTRA_EDGES[32], before normalisation, no flag). The
  noise has no band there (the donors' backgrounds stop at 22 kHz), so without this a mixed group's audible band
  would be faint while its ultrasound still carried the loud song (channel 6's 99th percentile 27.2 dB in mixed
  groups against 9.2 in clean faint ones); dev recordings never have those channels.

The arithmetic, on the cached window as stored (cache_v3: channel 0 = pooled dB minus the recording's p10 background
per bin, channel 1 = pooled dB minus its level scalar; env = dB minus each channel's p10). Work in channel 1's frame
(dB relative to the recording's level scalar L): P = channel 1 - channel 0 = p10 - L per bin. The noise in that
frame is Z + g, Z the pooled noise in dB re full scale, with g = G - L for the probe's absolute gain G. As in the
probe, every value is a power sum:
  M = 10 log10(10^(ch1/10) + 10^((Z + g)/10));
  p10' = p10_of_sum(P, q + g): the 10th percentile of a bin holding two independent exponential powers with those
  10th percentiles, q being this noise's own p10 per bin over its full-resolution frames; p10' stands for the
  mixed recording's background as cache_v3 would recompute it;
  level' = mean over bins of p10'; channel 0' = M - p10', channel 1' = M - level';
  env channel c: E' = dbsum(E, N_c + g - d_c) - dbsum(0, p10(N_c) + g - d_c), N_c the noise's envelope channel
  (dB re full scale), p10(N_c) its 10th percentile over live samples, and d_c = (the recording's env p10) - L.
  d is exact from donors.npz for fold-1, iNaturalist and xeno-canto train rows. For recordings donors.npz does not
  hold (ECO-train, whose shards are gone, and BioAcoustica), d is estimated from P: channels 0 to 5, 10 log10 of
  P's power summed over the channel's bins plus a constant (kappa, the median residual over donors.npz rows);
  channels 6 and 7, the channel-4 estimate plus the median of d_c - d_4 (omega), then blanked as said above.
  Results are rounded to float16 as the cache stores them.
Two differences from the probe's arithmetic: mixing is done on pooled frames, not on full-resolution frames before
pooling; and the backgrounds are modelled (p10_of_sum; dbsum of the two p10s for the envelope), not recomputed over
every stored window of the recording (the cache holds song windows only). Measured on 60 iNaturalist train
recordings against the probe's own pipeline fed the same synthesised signals (shards, same donor, same absolute
gain): cached values differ by 0.53 dB (median absolute, channel 0) and 1.0 dB (envelope, mostly a constant: the
envelope's std is the same to 0.01 dB); at a common gain the song level computed here is 0.03 dB above the probe's
at the median (10th to 90th percentile -1.3 to +1.3 dB), and the gain solved for tau differs by 0.1 dB (10th to
90th percentile -4.2 to +2.8). Absolute levels never enter: the cached representation is invariant to a gain common
to a recording, so only the noise's spectral shape and its level relative to the recording matter.

Envelope statistics (first four windows; median over recordings of: the 99th percentile of broadband channel 0,
its std over time, the std of the 1-2 kHz channel): real faint dev recordings 17.9, 5.6, 6.8 dB; clean faint
training groups 16.5, 4.6, 6.0; the loud dev third brought to the faint median by this code 14.5, 3.6, 5.4 (by the
constant envelope of the first version 8.4, 1.9, 0.3); mixed training groups 13.5, 3.4, 5.4. No exact zeros in any.
Stationary noise fluctuates less than real backgrounds do, so some gap remains.

Cost: synthesis (STFT, envelope, octave bands at 44.1 kHz) is about 45 ms a window; a batch of 8 groups takes
about 610 ms of one worker's time with mixing against 15 to 30 ms without, so 6 workers supply a batch every
100 ms or so against a GPU step of about 300 ms.

The two numbers, fixed before any training run from measured backgrounds only (no val or dev score read):
- LEVEL_DB = (14.7, 23.0) dB: the 5th and 33.3rd percentiles of the song levels of 6,000 training groups drawn as
  stages 2 and 3 draw them (recording-uniform, consecutive windows) from xd_N1c's five caches (bootstrap sd 0.11
  and 0.17 dB). The upper end is the top of the training set's own faint third (it equals D9's dev cut, 23 dB, to
  0.03 dB); the lower end keeps a mixed window above the song rule's 13 dB, where the training set has few groups.
  The probe's target, 19.44 dB, lies inside.
- P_MIX = 0.35: with tau uniform on LEVEL_DB, noise acts on a drawn group with probability q = 0.815 (its own level
  above tau); f = 0.333 of groups are in the faint third with their own background and r = 0.148 are in it and above
  a drawn tau. P_MIX = f / (q + r) = 0.346 makes a pass's faint range hold as many groups with a donor's background
  as with their own. Mixed groups are then 0.285 of a pass, about 7,500 of xd_N1c's 26,376; the most likely donor
  recording (a recordist with one eligible recording, probability 1 / 1,190.5) is drawn about 6.3 times a pass,
  under D9's limit of 14 draws of one item a pass (R6's pass length).

Every draw comes from the item's own seed in a separate stream (seed, STREAM), so the trainer's crop, gain, cut-off,
rhythm-off and frequency-mask draws are the same with and without mixing, and a resumed run repeats its noise.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np

from model import cache_v3, paths
from model.flagship import ULTRA_EDGES

CODE = ("model/noise_mix.py", "data/prepare_data.py")     # fingerprinted by the trainer when mixing is on
DONORS = paths.CACHE / "noise_d9"
DONORS_FILE = "donors.npz"
SPLIT = Path(__file__).resolve().parents[1] / "data" / "splits" / "exp1_fold1.csv"
P_MIX = 0.35
LEVEL_DB = (14.7, 23.0)
SOURCES = ("fold1", "inat", "xc")       # D9's donor sources; never BioAcoustica or ECO-train
STREAM = 3                              # an item's mixing stream: (item seed, STREAM); Groups uses 0, 1 and 2
G_SPAN = 100.0                          # gain search: the noise's mean level within +-G_SPAN dB of the level scalar
XTOL = 0.05                             # dB
N_BINS, SPEC_T, N_ENV = 129, 430, 8
FREQ = np.fft.rfftfreq(256, 1 / 44_100)
BAND_BINS = [FREQ >= 2_000] + [(FREQ >= 1_000 * 2 ** k) & (FREQ < 2_000 * 2 ** k) for k in range(5)]
ESTIMATED = 6                           # env channels 0..5 estimated from P's band power; 6 and 7 from channel 4
LN = np.log(10) / 10
BLANKED = list(ULTRA_EDGES[32])           # env channels a mixed group loses: the trainer's 32 kHz cut-off


# ---------- arithmetic ----------

def to16(x):
    """As the cache stores values: float16, read back as float32."""
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def dbsum(a, b):
    """Power sum of two dB values or arrays: 10 log10(10^(a/10) + 10^(b/10))."""
    return np.logaddexp(np.asarray(a, np.float64) * LN, np.asarray(b, np.float64) * LN) / LN


def song_level(ch0):
    """The record's song level of windows (n x F x T, cache channel 0): per window the 99th percentile, the median."""
    return float(np.median([np.percentile(w, 99) for w in ch0]))


def _p10_sum_table(lim=80.0, step=0.1, iters=60):
    """The 10th percentile of the sum of two independent exponential powers, as an excess in dB over the larger of
    their own 10th percentiles, on a grid of their ratio (dB). Exp(1) and Exp(r): CDF(x) = 1 - (e^-x - r e^-x/r) /
    (1 - r), Gamma(2) at r = 1. Bisection on log x between the larger p10 and ten times it."""
    rho = np.round(np.arange(-lim, lim + step / 2, step), 6)
    r = 10.0 ** (rho / 10)
    p = -np.log(0.9)                               # p10 of Exp(1)
    lo = np.log(p * np.maximum(1.0, r))
    hi = lo + np.log(10.0)
    one = np.abs(rho) < 1e-9
    rs = np.where(one, 2.0, r)                     # placeholder where r = 1 (the Gamma(2) branch)
    for _ in range(iters):
        mid = (lo + hi) / 2
        x = np.exp(mid)
        cdf = np.where(one, 1 - np.exp(-x) * (1 + x), 1 - (np.exp(-x) - rs * np.exp(-x / rs)) / (1 - rs))
        lo, hi = np.where(cdf < 0.1, mid, lo), np.where(cdf < 0.1, hi, mid)
    excess = 10 * np.log10(np.exp((lo + hi) / 2) / (p * np.maximum(1.0, r)))
    return rho, excess


P10_RHO, P10_EXCESS = _p10_sum_table()


def p10_of_sum(a, b):
    """The p10 (dB) of a bin holding two independent stationary powers whose own p10s are a and b (dB): the
    larger plus the tabulated excess (7.0 dB at equal levels, 0 when one is far below). Per frame a white
    noise's STFT power is exponential; the recording's background is taken to be so as well."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.maximum(a, b) + np.interp(b - a, P10_RHO, P10_EXCESS, left=0.0, right=0.0)


def background(raw_s, n):
    """P = p10 - L per bin (channel 1 - channel 0, constant over time), from the group's windows."""
    return (np.asarray(raw_s[:n, 1], np.float64) - raw_s[:n, 0]).mean(axis=(0, 2))


class Group:
    """One group's spectrogram arithmetic in channel 1's frame, with the powers precomputed for the gain search."""

    def __init__(self, raw_s, n, noise_db, noise_p10):
        """noise_db: n x F x T pooled noise windows (dB re full scale, at g = 0); noise_p10: their p10 per bin over
        the full-resolution frames."""
        self.n = n
        self.P = background(raw_s, n)
        self.ps = np.power(np.float32(10), np.asarray(raw_s[:n, 1], np.float32) / np.float32(10))
        self.pn = np.power(np.float32(10), np.asarray(noise_db[:n], np.float32) / np.float32(10))
        self.Pq = np.asarray(noise_p10, np.float64)
        self.ref = float(self.Pq.mean())

    def at(self, g):
        """(M, p10') at gain g: the mixed pooled dB and the mixed background, channel 1's frame."""
        G = 10.0 ** (g / 10)
        p10 = p10_of_sum(self.P, self.Pq + g)
        m = 10 * np.log10(self.ps + np.float32(G) * self.pn)
        return m, p10

    def level(self, g):
        m, p10 = self.at(g)
        return song_level(m - p10[None, :, None].astype(np.float32))

    def solve(self, tau, span=G_SPAN, xtol=XTOL):
        """(g, status): the gain at which the group's song level is tau; "floor" when even the loudest noise leaves
        it above tau (the noise's own level is then the group's), g at the top of the range; (None, "at or under")
        when the group is at tau or under it without noise."""
        from scipy.optimize import brentq
        lo, hi = -span - self.ref, span - self.ref
        if self.level(lo) <= tau:           # within float16 rounding of tau already
            return None, "at or under"
        if self.level(hi) > tau:
            return hi, "floor"
        return float(brentq(lambda g: self.level(g) - tau, lo, hi, xtol=xtol)), "mixed"


def apply_gain(raw_s, env, n, grp, g, noise_env, d, avail):
    """Write the mixed group into raw_s and env (in place) at gain g: spectrogram as Group.at; envelope channel c
    as dbsum(E, N + g - d_c) - dbsum(0, p10(N) + g - d_c), N the noise's envelope channel (n x 8 x L dB re full
    scale, at g = 0) and p10(N) its 10th percentile over live samples. d: the recording's env offsets (8, env p10 -
    level scalar); avail: its usable env channels. A band the noise lacks (NaN) adds nothing."""
    m, p10 = grp.at(g)
    level = float(p10.mean())
    raw_s[:n, 0] = to16(m - p10[None, :, None].astype(np.float32))
    raw_s[:n, 1] = to16(m - np.float32(level))
    nq = cache_v3.env_background(noise_env[:n])
    shift = g - np.asarray(d, np.float64)
    for c in range(N_ENV):
        if not avail[c] or not np.isfinite(nq[c]) or not np.isfinite(shift[c]):
            continue
        e = env[:n, c]
        if not e.any():                     # a dead channel: the cache holds 0, and so would the rebuilt one
            continue
        env[:n, c] = to16(dbsum(e, noise_env[:n, c] + shift[c]) - dbsum(0.0, nq[c] + shift[c]))
    return raw_s, env


# ---------- donors ----------

def load_donors(path=DONORS):
    """donors.npz of data/noise_pool.py (a folder holding it, or the file) -> arrays and the file's sha256."""
    p = Path(path)
    p = p / DONORS_FILE if p.is_dir() else p
    raw = p.read_bytes()
    z = np.load(p, allow_pickle=False)
    need = ("ids", "source", "recordist", "bg", "level", "p10", "env_p10", "eligible")
    missing = [k for k in need if k not in z.files]
    if missing:
        raise SystemExit(f"refused: {p} lacks {missing}; it is not the noise pool pass's donors.npz")
    d = {k: z[k] for k in need}
    d["ids"] = d["ids"].astype(str)
    d["source"] = d["source"].astype(str)
    return d, hashlib.sha256(raw).hexdigest(), p


def held_ids(cache, split=SPLIT):
    """Recordings no donor may be: every recording of the run's view outside its train part (fold-1 val, ECO-test,
    the inat dev part), the locked test rows, and every fold-1 split row that is not train (ids only)."""
    from model import baselines
    held = {k for k, part in cache.part.items() if part != "train"}
    held |= baselines.locked_test_ids()
    with open(split, newline="", encoding="utf-8") as f:
        held |= {r["recording_id"] for r in csv.DictReader(f) if r["split"] != "train"}
    return held


def eligible_donors(d, train_ids, held):
    """Indices of the eligible donors. Stops unless each is a D9 source's row, a training recording of the run,
    and not a held row."""
    i = np.flatnonzero(d["eligible"])
    if not len(i):
        raise SystemExit("refused: donors.npz holds no eligible donor")
    bad_src = sorted(set(d["source"][i]) - set(SOURCES))
    if bad_src:
        raise SystemExit(f"refused: donors from sources {bad_src}; D9 names {SOURCES} only")
    ids = d["ids"][i]
    train_ids = set(train_ids)
    held_rows = sorted(set(ids) & set(held))
    if held_rows:
        raise SystemExit(f"refused: {len(held_rows)} donors are val, test, dev or locked rows")
    outside = sorted(set(ids) - train_ids)
    if outside:
        raise SystemExit(f"refused: {len(outside)} donors are not training recordings of this run")
    return i


def recordist_tables(recordists):
    """(probability per recordist, member indices per recordist): weight sqrt(recordings), members in order."""
    recordists = np.asarray(recordists)
    units, inv, counts = np.unique(recordists, return_inverse=True, return_counts=True)
    w = np.sqrt(counts.astype(np.float64))
    members = [np.flatnonzero(inv == u) for u in range(len(units))]
    return w / w.sum(), members


def draw_donor(rng, prob, members):
    """A recordist by prob, then one of their entries uniformly: an index into the eligible donors."""
    m = members[int(rng.choice(len(prob), p=prob))]
    return int(m[int(rng.integers(0, len(m)))])


# ---------- envelope offsets ----------

def band_power(P):
    """10 log10 of P's power over each of channels 0..5's bins (channel 0: 2 kHz and up, as the broadband envelope;
    channel 5: 16 kHz to the top bin)."""
    pw = 10.0 ** (np.asarray(P, np.float64) / 10)
    return np.array([10 * np.log10(pw[..., b].sum(-1)) for b in BAND_BINS]).T


def offset_estimator(d):
    """(kappa (6), omega (2)) from donors.npz rows: kappa_c = median of d_c - band_power_c(P), omega =
    median of d_c - d_4 for channels 6 and 7, over the rows where both are finite."""
    dd = d["env_p10"].astype(np.float64) - d["level"].astype(np.float64)[:, None]
    bp = band_power(d["p10"].astype(np.float64) - d["level"].astype(np.float64)[:, None])
    kappa = np.array([np.nanmedian(np.where(np.isfinite(dd[:, c]), dd[:, c] - bp[:, c], np.nan))
                      for c in range(ESTIMATED)])
    omega = np.array([np.nanmedian(dd[:, c] - dd[:, 4]) for c in (6, 7)])
    return kappa, omega


def estimate_offsets(P, kappa, omega):
    """A recording's env offsets d (8) from its P when donors.npz does not hold it."""
    est = band_power(P) + kappa
    return np.concatenate([est, est[4] + omega])


# ---------- the noise ----------

_MODULES = {}


def _prepare_data():
    """data/prepare_data.py, the project's spectrogram and envelope code (imported once per process)."""
    if "pd" not in _MODULES:
        import sys
        d = str(Path(__file__).resolve().parents[1] / "data")
        if d not in sys.path:
            sys.path.insert(0, d)
        import prepare_data
        _MODULES["pd"] = prepare_data
        _MODULES["spec"] = prepare_data.Spec(256, 64)
    return _MODULES["pd"], _MODULES["spec"]


def synthesise(bg, n, rng):
    """n fresh windows of stationary noise with the donor's background spectrum, made as signals and read by the
    project's own code (prepare_data): white Gaussian noise (5 s at 44.1 kHz) shaped in frequency by bg (linear in
    dB between the STFT's bin centres, less a white noise's STFT median), then
    - spec, n x F x T dB: Spec.power and Spec.db per window, each bin shifted so that its median over the n
      windows' frames is bg (model.noise_probe.stationary_noise's step; after the shaping the shift is close to
      one constant), floored, float16 as the shards store windows;
    - env, n x 8 x L dB: prepare_data.envelope (broadband, above 2 kHz) and octave_envelopes of the same signals,
      raised by the mean of that shift so the two sit on one scale, read as cache_v3.env_raw reads stored windows.
      At 44.1 kHz channels 6 and 7 (32 to 128 kHz) have no band (NaN, no noise there) and channel 5 holds 16 to
      21.6 kHz: the donor's background is measured up to 22 kHz only.
    The envelope therefore fluctuates as the envelope of that background does (the probe's was a constant)."""
    pd, S = _prepare_data()
    f = np.fft.rfftfreq(pd.WINDOW, 1 / pd.SR)
    white = 10 * np.log10(np.log(2) * (S.window ** 2).sum() / S.ref_power)
    amp = 10.0 ** ((np.interp(f, FREQ, np.asarray(bg, np.float64)) - white) / 20)
    sig = np.stack([np.fft.irfft(np.fft.rfft(rng.standard_normal(pd.WINDOW)) * amp, pd.WINDOW) for _ in range(n)])
    db = np.stack([S.db(S.power(y)) for y in sig])
    med = np.median(db.transpose(1, 0, 2).reshape(db.shape[1], -1), axis=1)
    shift = np.asarray(bg, np.float64) - med
    spec = to16(np.maximum(db + shift[None, :, None], cache_v3.FLOOR_DB))
    sig = sig * 10.0 ** (float(shift.mean()) / 20)
    env = np.stack([to16(pd.envelope(y)) for y in sig])
    oenv = np.stack([pd.octave_envelopes(y, pd.SR, 1)[0] for y in sig]).astype(np.float32)
    return spec, cache_v3.env_raw(env, oenv)


# ---------- the transform ----------

class NoiseMix:
    """The trainer's transform. NoiseMix(path, train_ids, held, seed)(raw_s, env, n, recording, avail, item_seed)
    -> (raw_s, env), mixed in place or unchanged. Pickles small (no memory maps); workers need numpy and scipy.
    Every draw, the noise signals included, comes from the item seed, which the sampler derives from the run seed;
    `seed` is recorded only."""

    def __init__(self, path, train_ids, held, seed, p=P_MIX, level_db=LEVEL_DB):
        d, self.sha, self.path = load_donors(path)
        i = eligible_donors(d, train_ids, held)
        self.p, self.level_db = float(p), tuple(float(x) for x in level_db)
        self.seed = seed
        self.bg = d["bg"][i].astype(np.float32)
        self.prob, self.members = recordist_tables(d["recordist"][i])
        self.n_donors, self.n_recordists = len(i), len(self.prob)
        train_ids = set(train_ids)
        known = [j for j, k in enumerate(d["ids"]) if k in train_ids]
        dd = d["env_p10"].astype(np.float64) - d["level"].astype(np.float64)[:, None]
        self.offsets = {d["ids"][j]: dd[j].astype(np.float32) for j in known}
        self.kappa, self.omega = offset_estimator(d)

    def settings(self):
        return {"donors": str(self.path.resolve()), "donors_sha": self.sha, "p": self.p,
                "level_db": list(self.level_db), "donor_recordings": int(self.n_donors),
                "donor_recordists": int(self.n_recordists), "noise": "fresh signals per draw",
                "blanked_env": BLANKED, "stream": STREAM, "known_offsets": len(self.offsets),
                "kappa": [round(float(x), 4) for x in self.kappa], "omega": [round(float(x), 4) for x in self.omega]}

    def draws(self, seed):
        """One item's draws in a fixed order: (u, donor, tau, the generator the noise signals then come from)."""
        rng = np.random.default_rng((seed, STREAM))
        u = float(rng.random())
        donor = draw_donor(rng, self.prob, self.members)
        tau = float(rng.uniform(*self.level_db))
        return u, donor, tau, rng

    def noise(self, donor, n, rng):
        """(pooled spec n x F x T, its full-resolution p10 per bin, env n x 8 x L): fresh noise of one donor."""
        spec, env = synthesise(self.bg[donor], n, rng)
        p10, _ = cache_v3.spec_background(spec)
        return cache_v3.pool_time(spec), p10, env

    def offsets_of(self, recording, P):
        o = self.offsets.get(recording)
        return o if o is not None else estimate_offsets(P, self.kappa, self.omega)

    def apply(self, raw_s, env, n, recording, avail, seed):
        """(raw_s, env, info); info: status ("skip" by p, "at or under" tau, "mixed", "floor"), donor, tau, g."""
        u, donor, tau, rng = self.draws(seed)
        info = {"status": "skip", "donor": donor, "tau": tau, "g": None}
        if u >= self.p:
            return raw_s, env, info
        if song_level(raw_s[:n, 0]) <= tau:
            info["status"] = "at or under"
            return raw_s, env, info
        spec, p10, noise_env = self.noise(donor, n, rng)
        grp = Group(raw_s, n, spec, p10)
        g, info["status"] = grp.solve(tau)
        info["g"] = g
        if g is None:
            return raw_s, env, info
        apply_gain(raw_s, env, n, grp, g, noise_env, self.offsets_of(recording, grp.P), avail)
        env[:n, BLANKED] = 0.0
        return raw_s, env, info

    def __call__(self, raw_s, env, n, recording, avail, seed):
        raw_s, env, _ = self.apply(raw_s, env, n, recording, avail, seed)
        return raw_s, env
