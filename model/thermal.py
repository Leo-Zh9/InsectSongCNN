"""Which parts of a song change with temperature, measured on fold-1 TRAIN recordings only.

For every train recording (up to 8 song windows from the v3 cache) four song measures are taken, each the
median over its windows:
- fast rate: pulse (syllable) rate, the autocorrelation peak of the broadband power envelope in 8 to 250 Hz,
  banded to the species' first-pass median x/÷ 1.5 as baselines.B2 does;
- slow rate: chirp rate, the autocorrelation peak in 0.4 to 8 Hz (lags up to 2.5 s); none for trillers;
- duty: share of envelope samples above halfway (in dB) between the window's p10 and p99; with the fast rate it
  gives pulse duration = duty / fast rate;
- carrier: peak frequency of the background-removed spectrogram, 1 to 22 kHz.

Each measure is logged and regressed on temperature within species (species-demeaned, species with at least
5 measured recordings and a 4 °C range), pooled overall and per family, with recordist-bootstrap 95% ranges.
A second fit demeans within species x recordist (the same person recording one species on different days),
which removes recorder and site effects at the cost of data.

Decision rules, fixed before the first run (they choose the warming transform the trainer uses):
1. Time: if the fast-rate and slow-rate coefficients' ranges overlap, warming is one time stretch per family.
   If they do not overlap, the chirp gaps are stretched by the slow coefficient and the pulses by the fast one.
2. Pulse duration: if its coefficient's range excludes minus the fast-rate coefficient (i.e. duration does not
   shrink with the period), the stretch keeps pulse duration fixed and moves only the gaps; else everything scales.
3. Carrier: shifted only if its coefficient's range excludes zero and its size is above 0.3% per °C.
4. A family uses its own coefficient if it has at least 30 measured recordings and its range excludes zero;
   otherwise the overall coefficient.

    uv run --offline python -m model.thermal          # writes data/.cache/v3/thermal.json
"""
import argparse
import json
import math
from collections import defaultdict

import numpy as np

from model import baselines, flagship

ENV_SR = 2_000
SPEC_HZ = 44_100 / 256                  # 129 bins, 0 to 22.05 kHz
FAST = (8.0, 250.0)
SLOW = (0.4, 8.0)
MAX_LAG = int(2.5 * ENV_SR)
PER_REC = 8
MIN_REC, MIN_RANGE = 5, 4.0
FAMILY_MIN = 30
N_BOOT = 1_000
MEASURES = ("fast", "slow", "duty", "duration", "carrier")


def acf(power, max_lag=MAX_LAG):
    e = power - power.mean()
    s = np.fft.rfft(e, 2 * len(e))
    ac = np.fft.irfft(np.abs(s) ** 2)[:max_lag + 1]
    return ac / ac[0] if ac[0] > 0 else None


def peak(ac, lo, hi, r_min=baselines.R_MIN):
    a, b = max(int(ENV_SR / hi), 1), min(int(math.ceil(ENV_SR / lo)), len(ac) - 2)
    k = np.arange(a, b + 1)
    k = k[(ac[k] > ac[k - 1]) & (ac[k] >= ac[k + 1])]
    if not len(k):
        return None
    j = k[np.argmax(ac[k])]
    return ENV_SR / j if ac[j] >= r_min else None


def window_measures(env_db, spec_db):
    """env_db: broadband envelope (dB relative to the recording's p10), spec_db: 129 x T background-removed dB."""
    x = env_db.astype(np.float64)
    ac = acf(10 ** (x / 10))
    p10, p99 = np.percentile(x, [10, 99])
    duty = float(np.mean(x > (p10 + p99) / 2)) if p99 - p10 > 3 else None
    s = (10 ** (spec_db.astype(np.float64) / 10)).mean(axis=1)
    lo = int(1_000 / SPEC_HZ)
    carrier = (lo + int(np.argmax(s[lo:]))) * SPEC_HZ
    return ac, duty, carrier


def recording_measures(cache, train_ids):
    spec, env = cache.spec, cache.env
    acs, out = {}, {}
    for k in train_ids:
        rows = cache.rec_rows[k]
        pick = rows if len(rows) <= PER_REC else [rows[i] for i in np.linspace(0, len(rows) - 1, PER_REC).astype(int)]
        a, d, c = [], [], []
        for row in pick:
            ac, duty, carrier = window_measures(np.asarray(env[row, 0]), np.asarray(spec[row, 0]))
            if ac is not None:
                a.append(ac)
            if duty is not None:
                d.append(duty)
            c.append(carrier)
        acs[k] = a
        out[k] = {"duty": float(np.median(d)) if d else None, "carrier": float(np.median(c))}
    return acs, out


def rates(acs, out, rows):
    first = defaultdict(list)
    for k, a in acs.items():
        r = [p for p in (peak(x, *FAST) for x in a) if p is not None]
        if r:
            first[rows[k]["species"]].append(float(np.median(r)))
    med = {s: float(np.median(v)) for s, v in first.items()}
    for k, a in acs.items():
        m = med.get(rows[k]["species"])
        fast = [p for p in (peak(x, m / baselines.BAND, m * baselines.BAND) for x in a) if p is not None] if m else []
        slow = [p for p in (peak(x, *SLOW) for x in a) if p is not None]
        o = out[k]
        o["fast"] = float(np.median(fast)) if fast else None
        o["slow"] = float(np.median(slow)) if slow else None
        o["duration"] = o["duty"] / o["fast"] if o["duty"] and o["fast"] else None


def points(out, rows, measure, by, min_n):
    """Demeaned (log measure, temperature, person, family) within groups keyed by `by` that hold at least
    min_n measured recordings over a MIN_RANGE spread of temperature."""
    g = defaultdict(list)
    for k, o in out.items():
        v = o.get(measure)
        if v and v > 0 and rows[k]["y"] is not None:
            g[by(rows[k])].append((math.log(v), float(rows[k]["y"]), rows[k]["person"], rows[k]["family"]))
    pts = []
    for items in g.values():
        ts = [t for _, t, _, _ in items]
        if len(items) < min_n or max(ts) - min(ts) < MIN_RANGE:
            continue
        mx, mt = np.mean([x for x, _, _, _ in items]), np.mean(ts)
        pts += [(x - mx, t - mt, p, f) for x, t, p, f in items]
    return pts


def slope(pts):
    if len(pts) < 10:
        return None
    x = np.array([p[0] for p in pts])
    t = np.array([p[1] for p in pts])
    den = (t * t).sum()
    return float((x * t).sum() / den) if den > 0 else None


def boot(pts, rng, n=N_BOOT):
    people = defaultdict(list)
    for p in pts:
        people[p[2]].append(p)
    keys = list(people)
    vals = []
    for _ in range(n):
        s = slope([p for i in rng.integers(0, len(keys), len(keys)) for p in people[keys[i]]])
        if s is not None:
            vals.append(s)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def summarise(pts, rng):
    s = slope(pts)
    return {"per_degC": s, "pct_per_degC": None if s is None else 100 * (math.exp(s) - 1),
            "ci": boot(pts, rng), "n": len(pts), "recordists": len({p[2] for p in pts})}


def species(r):
    return r["species"]


def species_person(r):
    return (r["species"], r["person"])


def warm_coefficients(res, rows, recs):
    """Apply decision rules 3 and 4 to a thermal.json result: (recording -> time coefficient per °C, carrier
    coefficient per °C, family table). Rules 1 and 2 chose one stretch per family with everything scaling."""
    overall = res["within_species"]["fast"]["per_degC"]
    fam = {}
    for f, v in res["family"]["fast"].items():
        if v["n"] >= FAMILY_MIN and v["ci"] and (v["ci"][0] > 0 or v["ci"][1] < 0):
            fam[f] = v["per_degC"]
    car = res["within_species"]["carrier"]
    carrier = car["per_degC"] if car["ci"] and (car["ci"][0] > 0 or car["ci"][1] < 0) and \
        abs(car["pct_per_degC"]) > 0.3 else 0.0
    return {k: fam.get(rows[k]["family"], overall) for k in recs}, carrier, {"overall": overall, **fam}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(flagship.CACHE / "thermal.json"))
    args = ap.parse_args(argv)
    rows = baselines.load_rows()
    cache = flagship.Cache()
    train_ids = [k for k, p in cache.part.items() if p == "train"]
    acs, out = recording_measures(cache, train_ids)
    rates(acs, out, rows)
    rng = np.random.default_rng(0)
    res = {"train_recordings": len(train_ids), "coverage": {}, "within_species": {}, "within_species_person": {},
           "family": {}}
    for m in MEASURES:
        res["coverage"][m] = sum(1 for o in out.values() if o.get(m))
        sp = points(out, rows, m, species, MIN_REC)
        res["within_species"][m] = summarise(sp, rng)
        res["within_species_person"][m] = summarise(points(out, rows, m, species_person, 3), rng)
        fam = defaultdict(list)
        for p in sp:
            fam[p[3]].append(p)
        res["family"][m] = {f: summarise(v, rng) for f, v in sorted(fam.items()) if len(v) >= FAMILY_MIN}
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    for key in ("within_species", "within_species_person"):
        print(key)
        for m in MEASURES:
            r = res[key][m]
            print(f"  {m:9s} n={r['n']:5d} people={r['recordists']:4d} "
                  f"{r['pct_per_degC'] if r['pct_per_degC'] is None else round(r['pct_per_degC'], 2)} %/°C ci={r['ci']}")
    print("coverage", res["coverage"])
    for m in ("fast", "slow"):
        print(m, {f: (round(v["pct_per_degC"], 2), [round(c, 4) for c in v["ci"]] if v["ci"] else None, v["n"])
                  for f, v in res["family"][m].items()})


if __name__ == "__main__":
    main()
