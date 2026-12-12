"""Training-time noise mixing of notes/DECISIONS.md D9, the stationary kind (derivations: experiments/noise_mix).

    train_flagship ... --noise-mix data/.cache/noise_d9          # off unless given

With probability P_MIX, independently per training group (up to four consecutive song windows of one recording):
- a donor: a recordist drawn with weight sqrt(their eligible donor recordings), then one of their recordings
  uniformly, from donors.npz (data/noise_pool.py). NoiseMix refuses to start unless every eligible donor is a
  training recording of the run and none is a held row (held_ids);
- a target song level tau, uniform on LEVEL_DB (song_level: per window the 99th percentile of cache channel 0, the
  median over the group's windows). A group at or under tau stays unchanged;
- fresh stationary noise for every window, shaped to the donor's background bg (synthesise);
- one gain g for the group, solved (Brent, XTOL) so that its song level after mixing equals tau;
- env channels BLANKED set to 0, as the trainer's 32 kHz ultrasound cut-off sets them.

Arithmetic on the cached window, in channel 1's frame (dB re the recording's level scalar L): P = channel 1 -
channel 0 = p10 - L per bin; M = dbsum(channel 1, Z + g), Z the pooled noise; p10' = p10_of_sum(P, q + g), q the
noise's own p10; level' = mean of p10'; channel 0' = M - p10', channel 1' = M - level'; env channel c: E' =
dbsum(E, N_c + g - d_c) - dbsum(0, p10(N_c) + g - d_c), d_c = env p10 - L from donors.npz, else estimate_offsets.
Results round to float16 as the cache stores them.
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
SOURCES = ("fold1", "inat", "xc")       # donor sources; never BioAcoustica or ECO-train
STREAM = 3                              # an item's mixing stream: (item seed, STREAM); Groups uses 0, 1 and 2
G_SPAN = 100.0                          # gain search: the noise's mean level within +-G_SPAN dB of the level scalar
XTOL = 0.05                             # dB
N_BINS, SPEC_T, N_ENV = 129, 430, 8
FREQ = np.fft.rfftfreq(256, 1 / 44_100)
BAND_BINS = [FREQ >= 2_000] + [(FREQ >= 1_000 * 2 ** k) & (FREQ < 2_000 * 2 ** k) for k in range(5)]
ESTIMATED = 6                           # env channels 0..5 estimated from P's band power; 6 and 7 from channel 4
LN = np.log(10) / 10
BLANKED = list(ULTRA_EDGES[32])           # env channels a mixed group loses: the trainer's 32 kHz cut-off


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
    """(rho, excess): the p10 of Exp(1) + Exp(r) in dB above the larger of their own p10s, on a grid of rho =
    10 log10 r; bisection on log x between the larger p10 and ten times it."""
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
    """The p10 (dB) of a bin holding two independent exponential powers whose own p10s are a and b (dB): the
    larger plus the tabulated excess (7.0 dB at equal levels, 0 when one is far below)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.maximum(a, b) + np.interp(b - a, P10_RHO, P10_EXCESS, left=0.0, right=0.0)


def background(raw_s, n):
    """P = p10 - L per bin (channel 1 - channel 0, constant over time), from the group's windows."""
    return (np.asarray(raw_s[:n, 1], np.float64) - raw_s[:n, 0]).mean(axis=(0, 2))


class Group:
    """One group's spectrogram arithmetic in channel 1's frame, with the powers precomputed for the gain search."""

    def __init__(self, raw_s, n, noise_db, noise_p10):
        """noise_db: n x F x T pooled noise dB re full scale at g = 0; noise_p10: its full-resolution p10 per bin."""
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
        """(g, status): the gain at which the group's song level is tau ("mixed"); (top of the range, "floor") when
        even the loudest noise leaves it above tau; (None, "at or under") when it is at or under tau without noise."""
        from scipy.optimize import brentq
        lo, hi = -span - self.ref, span - self.ref
        if self.level(lo) <= tau:           # within float16 rounding of tau already
            return None, "at or under"
        if self.level(hi) > tau:
            return hi, "floor"
        return float(brentq(lambda g: self.level(g) - tau, lo, hi, xtol=xtol)), "mixed"


def apply_gain(raw_s, env, n, grp, g, noise_env, d, avail):
    """Mix in place at gain g (module docstring). noise_env: n x 8 x L dB re full scale at g = 0; d: the recording's
    8 env offsets; avail: its usable env channels. A band the noise lacks (NaN) adds nothing."""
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
    """Indices of the eligible donors; stops unless each is a SOURCES row, a training recording and not held."""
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


def band_power(P):
    """10 log10 of P's power over each BAND_BINS entry: env channel 0 (2 kHz and up) to 5 (16 kHz to the top bin)."""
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
    """(spec n x F x T dB, env n x 8 x L dB): n windows of white Gaussian noise (5 s at 44.1 kHz) shaped by bg less
    a white noise's STFT median, read by prepare_data. spec: each bin shifted so its median over the windows' frames
    is bg, floored, float16. env: envelope and octave_envelopes of the same signals raised by the mean shift, as
    cache_v3.env_raw reads them; channels 6 and 7 are NaN and channel 5 holds 16 to 21.6 kHz."""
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


class NoiseMix:
    """The trainer's transform: NoiseMix(path, train_ids, held, seed)(raw_s, env, n, recording, avail, item_seed)
    -> (raw_s, env), mixed in place or unchanged. Pickles small (no memory maps); workers need numpy and scipy.
    Every draw comes from the item seed; `seed` is recorded only."""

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
