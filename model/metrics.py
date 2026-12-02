"""Recording-level metrics and paired bootstrap, shared by step 8 (baselines) and step 10.

A scored row is a dict with: recording_id, y (true temperature), species, person
(the recordist, names normalised as in create_splits), group (leak group), and one
prediction per model under the model's name.

Within-cell skill (PLAN step 8): a cell is one (species, person) that holds scored
recordings from at least 2 distinct leak groups. Inside each cell, both the truth and
the prediction are centred on the cell's own means; within-cell MAE is the mean
|centred prediction - centred truth| over those recordings, and the slope is the
least-squares slope of centred prediction regressed on centred truth (1 is perfect,
0 is no within-cell skill).
"""
from collections import defaultdict

import numpy as np

N_BOOT = 2_000
CI = (2.5, 97.5)


def mae(rows, model):
    return float(np.mean([abs(r[model] - r["y"]) for r in rows]))


def balanced_mae(rows, model, key):
    """Mean over the values of `key` of each value's MAE."""
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(abs(r[model] - r["y"]))
    return float(np.mean([np.mean(v) for v in by.values()]))


def cells(rows):
    """(species, person) -> rows, keeping cells with 2 or more distinct leak groups."""
    by = defaultdict(list)
    for r in rows:
        by[(r["species"], r["person"])].append(r)
    return {k: v for k, v in by.items() if len({r["group"] for r in v}) >= 2}


def centred(rows, model):
    """(centred truth, centred prediction) arrays over every recording in a kept cell."""
    ys, ps = [], []
    for v in cells(rows).values():
        y = np.array([r["y"] for r in v])
        p = np.array([r[model] for r in v])
        ys.append(y - y.mean())
        ps.append(p - p.mean())
    if not ys:
        return np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ps)


def within_cell_mae(rows, model):
    y, p = centred(rows, model)
    return float(np.mean(np.abs(p - y))) if len(y) else float("nan")


def within_cell_slope(rows, model):
    y, p = centred(rows, model)
    den = float(np.sum(y * y))
    return float(np.sum(y * p) / den) if den > 0 else float("nan")


METRICS = {
    "pooled_mae": mae,
    "species_mae": lambda rows, m: balanced_mae(rows, m, "species"),
    "recordist_mae": lambda rows, m: balanced_mae(rows, m, "person"),
    "within_cell_mae": within_cell_mae,
    "within_cell_slope": within_cell_slope,
}


UNITS = ("person", "group", "cell")


def unit_key(r, unit):
    return (r["species"], r["person"]) if unit == "cell" else r[unit]


def resample(rows, unit, rng):
    """Rows of as many units as there are, drawn with replacement (unit: person, group or
    cell). A unit drawn twice appears twice. Copies of a recordist or cell get their own
    person label, so they form separate cells; copies of a leak group get their own group
    label and stay in their cell, as distinct sessions."""
    assert unit in UNITS, unit
    by = defaultdict(list)
    for r in rows:
        by[unit_key(r, unit)].append(r)
    keys = list(by)
    field = "group" if unit == "group" else "person"
    out = []
    for i, j in enumerate(rng.integers(0, len(keys), len(keys))):
        for r in by[keys[j]]:
            out.append(r | {field: (r[field], i)})
    return out


def bootstrap(rows, metric, models, unit, n=N_BOOT, seed=0):
    """Point value and 95% CI of metric for each model, and of model[1] - model[0] when
    two models are given (paired: the same draws score both). metric is a METRICS name or a
    function (rows, model) -> value."""
    fn = metric if callable(metric) else METRICS[metric]
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n):
        s = resample(rows, unit, rng)
        vals = [fn(s, m) for m in models]
        for m, v in zip(models, vals):
            draws[m].append(v)
        if len(models) == 2:
            draws["delta"].append(vals[1] - vals[0])
    res = {}
    for m in models:
        res[m] = {"value": fn(rows, m), "ci": [float(np.nanpercentile(draws[m], c)) for c in CI],
                  "nan_draws": int(np.sum(~np.isfinite(draws[m])))}
    if len(models) == 2:
        res["delta"] = {"value": fn(rows, models[1]) - fn(rows, models[0]),
                        "ci": [float(np.nanpercentile(draws["delta"], c)) for c in CI],
                        "nan_draws": int(np.sum(~np.isfinite(draws["delta"])))}
    return res


def cell_units(rows, unit):
    """How many bootstrap units hold the recordings of the within-cell cells. Under 2, a
    within-cell CI has no between-unit spread to measure and decides nothing."""
    return len({unit_key(r, unit) for v in cells(rows).values() for r in v})


SIGN_FLIP_MAX_UNITS = 20        # under this many units, an exact sign-flip test decides
SIGN_FLIP_ALPHA = 0.025         # one-sided


def centred_errors(rows, model):
    """recording_id -> |centred prediction - centred truth| over every recording in a kept cell."""
    out = {}
    for v in cells(rows).values():
        y = np.array([r["y"] for r in v])
        p = np.array([r[model] for r in v])
        for r, e in zip(v, np.abs((p - p.mean()) - (y - y.mean()))):
            out[r["recording_id"]] = float(e)
    return out


def sign_flip(unit_sums):
    """Exact one-sided sign-flip test of "below zero" on per-unit sums T_u (bug hunt B1).
    The statistic is T = sum of T_u, where T_u sums (|model error| - |comparator error|) over
    the unit's cell recordings, so T / N is the within-cell MAE difference. Every one of the
    2^U sign assignments is scored; p = share with T_flip <= T. Assumes the units are
    independent and, under the null, each T_u is as likely positive as negative (the two
    predictions are exchangeable for each recording)."""
    t = np.asarray(list(unit_sums), dtype=np.float64)
    u = len(t)
    if u == 0:
        return {"p": float("nan"), "units": 0, "below_zero": False}
    signs = 1 - 2 * ((np.arange(2 ** u)[:, None] >> np.arange(u)[None, :]) & 1)
    flips = signs @ t
    p = float(np.mean(flips <= t.sum() + 1e-12))
    return {"p": p, "units": u, "below_zero": p <= SIGN_FLIP_ALPHA, "alpha": SIGN_FLIP_ALPHA}

