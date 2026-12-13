"""Four-seed read of the station-label recipe on fold-1 val, and the slope inside recordist-and-species cells.

Readings as fresh_seeds.py takes them: per-group readings from experiments/temp_posterior/extract.py
(groups_<run>.npz); a recording's posterior is the mean over xd_NZ0..3 of softmax(logits + log prior); temperature
per group is p @ A + ((p @ slope) * r).sum(1), averaged over the recording's groups. A mean of runs averages their
readings. One set of 2,000 recordist draws (seed 0) serves every column and pair.

Four station-label runs share the recipe apart from the seed: xd_TW0 and xd_TW (R15, controls v3_s0 and tm_T0),
xd_TW2 and xd_TW3 (R20, controls xd_TC2 and xd_TC3). TW23 is xd_TW2+xd_TW3. The table holds every single run, the
six pair means, the four triple means and the four-seed mean, the mean error at each number of members, d (station
run minus its control) per pair, and the mean d over the four pairs, R15's two and R20's two.

In-cell read: a cell is one recordist and one species with 3 or more val recordings whose typed labels span 2 degC
or more. The slope regresses the prediction on the typed label, both centred on the cell's means (1 tracks the
label, 0 ignores it), off Poveda and inside Poveda's cells, with ranges from 2,000 cell draws and 2,000 recordist
draws (metrics.bootstrap, seed 0). The station value on the same footing comes from
data/.cache/weather/work/matched.json (analyse.py writes it), on hour-matched rows in cells that still meet the
rule; the JSON keeps that file's sha256.

Writes scores_all_seeds.json: counts and metrics only. CPU, no training.

    uv run --offline python -I experiments/weather_labels/all_seeds.py
"""
import contextlib, hashlib, io, itertools, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
GROUPS = ROOT / "experiments/temp_posterior"
from model import baselines, metrics, score_flagship as sf

CONTROL = {"xd_TW0": "v3_s0", "xd_TW": "tm_T0", "xd_TW2": "xd_TC2", "xd_TW3": "xd_TC3"}
STATION = list(CONTROL)
TW23, FOUR = "xd_TW2+xd_TW3", "+".join(STATION)
N_BOOT = 2000
MIN_N, MIN_SPAN = 3, 2.0
baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
_, ids = sf.populations(records)

G = {n: np.load(GROUPS / f"groups_{n}.npz") for n in [*STATION, *CONTROL.values(), "xd_TL2"]}
owner, species = G[STATION[0]]["owner"], G[STATION[0]]["species"].tolist()
for n, g in G.items():
    assert np.array_equal(g["owner"], owner) and g["species"].tolist() == species, n
assert sorted(set(owner.tolist())) == ids
pos = {k: i for i, k in enumerate(ids)}
gi = np.array([pos[k] for k in owner])
n_g = np.bincount(gi, minlength=len(ids)).astype(float)


def rec_mean(x):
    out = np.zeros(len(ids))
    np.add.at(out, gi, x)
    return out / n_g


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


members = []
for k in range(4):
    z = np.load(ROOT / f"data/.cache/flagship/xd_NZ{k}/passes/p17_val.npz", allow_pickle=False)
    zs, zid = z["species_list"].tolist(), z["ids"].tolist()
    assert sorted(zid) == ids and set(zs) == set(species)
    o, m = np.array([zid.index(i) for i in ids]), np.array([zs.index(s) for s in species])
    members.append(softmax(z["logits"][o][:, m].astype(np.float64) + z["log_prior"][m].astype(np.float64)))
P_NZ4 = np.mean(members, axis=0)[gi]

T = {}
for n, g in G.items():
    A, slope, r = (g[f].astype(np.float64) for f in ("A", "slope", "r"))
    T[n] = rec_mean(P_NZ4 @ A + ((P_NZ4 @ slope) * r).sum(1))
BY_SIZE = {k: ["+".join(c) for c in itertools.combinations(STATION, k)] for k in (1, 2, 3, 4)}
for k in (2, 3, 4):
    for c in BY_SIZE[k]:
        T[c] = np.mean([T[n] for n in c.split("+")], axis=0)

rows = []
for i, k in enumerate(ids):
    row = {f: records[k][f] for f in ("recording_id", "y", "person", "species", "group")}
    row.update({c: float(t[i]) for c, t in T.items()})
    rows.append(row)

MEAN_D = {"mean d|four pairs": STATION, "mean d|R15 pairs": STATION[:2], "mean d|R20 pairs": STATION[2:]}
MEAN_BY_SIZE = {f"mean of the {w}": BY_SIZE[k] for k, w in ((1, "four singles"), (2, "six pairs"), (3, "four triples"))}


def mae(rs, m):
    return metrics.balanced_mae(rs, m, "person")


def fn(rs, m):
    if m in MEAN_D:
        return {"recordist_mae": float(np.mean([mae(rs, s) - mae(rs, CONTROL[s]) for s in MEAN_D[m]]))}
    if m in MEAN_BY_SIZE:
        return {"recordist_mae": float(np.mean([mae(rs, c) for c in MEAN_BY_SIZE[m]]))}
    return {"recordist_mae": mae(rs, m)}


def pooled(rs, m, lo=-np.inf, hi=np.inf):
    """(recordings, mean absolute error) where lo <= true temperature < hi."""
    e = [abs(r[m] - float(r["y"])) for r in rs if lo <= float(r["y"]) < hi]
    return len(e), round(float(np.mean(e)), 3)


models = [*CONTROL.values(), *(c for k in BY_SIZE for c in BY_SIZE[k]), *MEAN_BY_SIZE, *MEAN_D]
pairs = [(c, s) for s, c in CONTROL.items()] + [(TW23, FOUR)]
seed = lambda n: json.load(open(ROOT / f"data/.cache/flagship/{n}/run.json"))["settings"]["seed"]  # noqa: E731
out = {"set": "fold-1 val", "boot": N_BOOT, "boot_unit": "recordist", "metric": "recordist-balanced MAE, degC",
       "posterior": "NZ4 (mean of xd_NZ0..3)", "TW23": TW23,
       "pairs": {s: {"seed": seed(s), "control": c, "control_seed": seed(c)} for s, c in CONTROL.items()}}
for name, sub in {"all": rows, "without Poveda": [r for r in rows if sf.POVEDA not in r["person"]]}.items():
    out[name] = sf.boot_table(sub, models, fn, N_BOOT, 0, pairs)
    out[name]["n_recordings"], out[name]["n_recordists"] = len(sub), len({r["person"] for r in sub})
    out[name]["pooled"] = {m: {"pooled_mae": pooled(sub, m)[1],
                               **{k: dict(zip(("recordings", "mae"), pooled(sub, m, lo, hi)))
                                  for k, lo, hi in (("at_28_or_above", 28.0, np.inf), ("below_16", -np.inf, 16.0))}}
                           for m in (TW23, FOUR)}

# ---------- inside recordist-and-species cells ----------

IN_CELL = (TW23, "xd_TW2", "xd_TC2", "xd_TL2")
r3 = lambda x: round(float(x), 3)  # noqa: E731


def in_cells(rs, span=MIN_SPAN):
    """(rows of the cells that hold MIN_N or more rows spanning `span` degC or more, how many cells)."""
    by = defaultdict(list)
    for r in rs:
        by[(r["species"], r["person"])].append(r)
    keep = [v for v in by.values() if len(v) >= MIN_N and np.ptp([float(r["y"]) for r in v]) >= span]
    return [r for v in keep for r in v], len(keep)


def cell_slope(rs, m):
    by = defaultdict(list)
    for r in rs:
        by[(r["species"], r["person"])].append((float(r["y"]), r[m]))
    num = den = 0.0
    for v in by.values():
        y, p = np.array(v).T
        num += float(((p - p.mean()) * (y - y.mean())).sum())
        den += float(((y - y.mean()) ** 2).sum())
    return num / den


def ranged(rs, cols):
    """Slope of one column, or of cols[1] minus cols[0], with its range by cell draws and by recordist draws."""
    b = {u: metrics.bootstrap(rs, cell_slope, list(cols), u, N_BOOT, 0)[cols[0] if len(cols) == 1 else "delta"]
         for u in ("cell", "person")}
    return {"value": r3(b["cell"]["value"]), "ci_cell_draws": [r3(c) for c in b["cell"]["ci"]],
            "ci_recordist_draws": [r3(c) for c in b["person"]["ci"]]}


def cell_block(rs, cells, cols=IN_CELL):
    return {"recordings": len(rs), "cells": cells, "recordists": len({r["person"] for r in rs}),
            "slope": {m: r3(cell_slope(rs, m)) for m in cols}}


off, n_off = in_cells([r for r in rows if sf.POVEDA not in r["person"]])
pov, n_pov = in_cells([r for r in rows if sf.POVEDA in r["person"]])
block = {"cell": f"one recordist and one species, {MIN_N} or more val recordings, typed labels spanning "
                 f"{MIN_SPAN:g} degC or more; leak groups not required",
         "slope": "prediction on the typed label, both centred on the cell's means", "boot": N_BOOT,
         "off Poveda": cell_block(off, n_off), "Poveda": cell_block(pov, n_pov)}
block["off Poveda"]["ranges"] = {TW23: ranged(off, [TW23]), "xd_TL2 - xd_TC2": ranged(off, ["xd_TC2", "xd_TL2"]),
                                 "xd_TL2 - xd_TW2": ranged(off, ["xd_TW2", "xd_TL2"])}

matched = (ROOT / "data/.cache/weather/work/matched.json").read_bytes()
station = {m["id"]: m["T"] for m in json.loads(matched) if m["mode"] == "hour"}
hour, n_hour = in_cells([r | {"station": station[r["recording_id"]]} for r in off if r["recording_id"] in station])
block["off Poveda"]["station_hour_rows"] = {
    "source": "data/.cache/weather/work/matched.json, mode hour", "sha256": hashlib.sha256(matched).hexdigest(),
    "hour_rows_in_file": len(station), "cells_keep": "the cell rule again after the hour cut",
    **cell_block(hour, n_hour, ("station", TW23)), "ranges": {"station": ranged(hour, ["station"])}}
out["in_cell"] = block

json.dump(out, open(HERE / "scores_all_seeds.json", "w"), indent=1)
show = lambda v: f"{v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})"  # noqa: E731
for name in ("all", "without Poveda"):
    t = out[name]
    print(name, t["n_recordings"], "recordings,", t["n_recordists"], "recordists")
    for c in models[:-len(MEAN_D)]:
        print(f"  {c:32s} {t[c]['recordist_mae']['value']:.3f}")
    for k, v in t["delta"].items():
        print(f"  d {k:44s} {show(v['recordist_mae'])}")
    for c in MEAN_D:
        print(f"  {c:46s} {show(t[c]['recordist_mae'])}")
    print("  pooled", t["pooled"])
for name in ("off Poveda", "Poveda"):
    print("in cells,", name, block[name])
