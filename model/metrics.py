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



# ---------- within-species and across-outing skill ----------

def within_species_slope(rows, model, min_n=3):
    """Prediction change per true degree inside species: truth and prediction centred on each
    species' own means (species with min_n or more recordings), slope of prediction on truth."""
    by = defaultdict(list)
    for r in rows:
        by[r["species"]].append(r)
    ys, ps = [], []
    for v in by.values():
        if len(v) >= min_n:
            y = np.array([r["y"] for r in v], dtype=float)
            p = np.array([r[model] for r in v], dtype=float)
            ys.append(y - y.mean())
            ps.append(p - p.mean())
    if not ys:
        return float("nan")
    y, p = np.concatenate(ys), np.concatenate(ps)
    den = float(y @ y)
    return float(y @ p / den) if den > 0 else float("nan")


def outing_points(rows, model, control):
    """One point per (species, outing): the outing means of truth, prediction and control, centred
    on the species' mean over its outings; species with 2 or more outings only. An outing is one
    person on one date, keyed on the person field, so resampled copies of a recordist stay apart."""
    cell_ids, sp_ids, cell_sp = {}, {}, []
    cell = np.empty(len(rows), dtype=int)
    for i, r in enumerate(rows):
        key = (r["species"], r["person"], r.get("date", ""))
        if key not in cell_ids:
            cell_ids[key] = len(cell_ids)
            cell_sp.append(sp_ids.setdefault(r["species"], len(sp_ids)))
        cell[i] = cell_ids[key]
    if not len(rows):
        return np.zeros((0, 3))
    vals = np.array([[r["y"], r[model], r[control]] for r in rows], dtype=float)
    n = np.bincount(cell)
    means = np.stack([np.bincount(cell, vals[:, j]) / n for j in range(3)], axis=1)
    cell_sp = np.array(cell_sp)
    n_out = np.bincount(cell_sp)
    sp_mean = np.stack([np.bincount(cell_sp, means[:, j]) / n_out for j in range(3)], axis=1)
    keep = n_out[cell_sp] >= 2
    return (means - sp_mean[cell_sp])[keep]


def _corr(a, b, tol=1e-9):
    """NaN when either side is constant (to rounding): a species-constant prediction has no
    across-outing correlation, not a tiny one made of float noise."""
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > tol and b.std() > tol else float("nan")


ACROSS_CONTROL = "KNN"      # B3 (the old control) scores worse than the train mean (evaluation audit 2)


def across_outing(rows, model, control=ACROSS_CONTROL):
    """Across-outing skill within species: corr of outing truth and prediction, the partial
    correlation given `control` (both residualised on it; the textbook sample partial), and the
    prediction change per true degree. control is a row field: "KNN" (knn_control) or the old "B3"."""
    a = outing_points(rows, model, control)
    y, p, z = a[:, 0], a[:, 1], a[:, 2]
    out = {"corr": _corr(y, p), "partial": float("nan"), "slope": float("nan"), "n_points": len(y)}
    if len(y) > 2 and y.std() > 0:
        out["slope"] = float(np.polyfit(y, p, 1)[0])
    if len(y) > 3 and z.std() > 0:
        res = lambda u: u - np.polyfit(z, u, 1)[0] * z  # noqa: E731
        out["partial"] = _corr(res(y), res(p))
    return out


# ---------- kNN place / day / hour control (train labels only) ----------

KNN_K = 100
KNN_W = (300.0, 15.0, 3.0)        # km, days, hours per unit distance; tuned leave-one-recordist-out
KNN_MISSING = (2000.0, 60.0, 6.0)  # on fold-1 train (evaluation audit, analyse.py), with these penalties
KNN_GRID = ((10, 25, 50, 100), ((100, 15, 3), (300, 15, 3), (100, 30, 6), (300, 30, 1000), (50, 10, 3)))


def _day_of_year(date):
    import datetime
    try:
        y, m, d = map(int, str(date).split("-"))
        return datetime.date(y, m, d).timetuple().tm_yday
    except (ValueError, TypeError):
        return np.nan


def _hour(time):
    try:
        h, m = str(time).split(":")
        return int(h) + int(m) / 60
    except ValueError:
        return np.nan


def knn_features(rows):
    """N x 4: lat, lon, day of year, hour of day (NaN when missing)."""
    f = lambda v: np.nan if v in (None, "") else float(v)  # noqa: E731
    return np.array([[f(r.get("lat")), f(r.get("lon")), _day_of_year(r.get("date")), _hour(r.get("time"))]
                     for r in rows], dtype=float).reshape(-1, 4)


def knn_distance(a, b, w=KNN_W):
    """Weighted sum of great-circle km, circular day-of-year gap and circular hour gap; a
    missing field costs its KNN_MISSING value."""
    la1, lo1 = np.radians(a[:, 0])[:, None], np.radians(a[:, 1])[:, None]
    la2, lo2 = np.radians(b[:, 0])[None], np.radians(b[:, 1])[None]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    km = 2 * 6371 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    dd = np.abs(a[:, 2][:, None] - b[:, 2][None])
    dd = np.minimum(dd, 365 - dd)
    dh = np.abs(a[:, 3][:, None] - b[:, 3][None])
    dh = np.minimum(dh, 24 - dh)
    parts = [np.where(np.isnan(x), m, x) / s for x, m, s in zip((km, dd, dh), KNN_MISSING, w)]
    return parts[0] + parts[1] + parts[2]


def _knn_mean(d, y, k):
    k = min(k, d.shape[1])
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    return y[idx].mean(1)


def fit_knn(train, k=KNN_K, w=KNN_W):
    """predict(rows) -> array: mean train temperature of the k nearest train recordings in place,
    season and hour. Fitted on train labels only."""
    ftr = knn_features(train)
    ytr = np.array([r["y"] for r in train], dtype=float)
    return lambda rows: _knn_mean(knn_distance(knn_features(rows), ftr, w), ytr, k)


def tune_knn(train, grid=KNN_GRID, n_query=2500, seed=0):
    """(k, w, table): the grid point with the lowest leave-one-recordist-out MAE on train
    (queries never see their own recordist), on a seeded subsample of queries."""
    f = knn_features(train)
    y = np.array([r["y"] for r in train], dtype=float)
    person = np.array([r["person"] for r in train])
    q = np.random.default_rng(seed).choice(len(train), min(n_query, len(train)), replace=False)
    same = person[q][:, None] == person[None]
    table = []
    for w in grid[1]:
        d = knn_distance(f[q], f, w) + same * 1e9
        for k in grid[0]:
            table.append((k, tuple(w), float(np.mean(np.abs(_knn_mean(d, y, k) - y[q])))))
    k, w, _ = min(table, key=lambda t: t[2])
    return k, w, table
