"""R20 read: station-label arms against same-seed controls on fold-1 val, every temperature through NZ4's posterior.

Per-group readings come from experiments/temp_posterior/extract.py (groups_<run>.npz). A recording's posterior is the
mean over xd_NZ0..3 of softmax(logits + log prior); temperature per group is p @ A + ((p @ slope) * r).sum(1),
averaged over the recording's groups. With several seeds, TCavg and TWavg average each arm's readings and go to
data/.cache/analysis/temp/TW<seeds>_val.npz. One set of 2,000 recordist draws serves every column and pair. CPU, no
training.

    uv run --offline python -I experiments/weather_labels/fresh_seeds.py 2 [3]
"""
import contextlib, io, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
GROUPS = ROOT / "experiments/temp_posterior"
from model import baselines, metrics, score_flagship as sf

SEEDS = sys.argv[1:] or ["2"]
N_BOOT = 2000
baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
_, ids = sf.populations(records)

G = {f"{arm}{s}": np.load(GROUPS / f"groups_xd_{arm}{s}.npz") for s in SEEDS for arm in ("TC", "TW")}
first = next(iter(G.values()))
owner, species = first["owner"], first["species"].tolist()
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
P_NZ4 = np.mean(members, axis=0)

T = {}
for n, g in G.items():
    A, slope, r = (g[f].astype(np.float64) for f in ("A", "slope", "r"))
    p = P_NZ4[gi]
    T[f"{n}|NZ4"] = rec_mean(p @ A + ((p @ slope) * r).sum(1))
    T[f"{n}|own"] = rec_mean(g["T"].astype(np.float64))
if len(SEEDS) > 1:
    for arm in ("TC", "TW"):
        T[f"{arm}avg|NZ4"] = np.mean([T[f"{arm}{s}|NZ4"] for s in SEEDS], axis=0)
    np.savez(ROOT / f"data/.cache/analysis/temp/TW{''.join(SEEDS)}_val.npz", ids=np.array(ids),
             T=T["TWavg|NZ4"], T_control=T["TCavg|NZ4"])

rows = []
for i, k in enumerate(ids):
    row = {f: records[k][f] for f in ("recording_id", "y", "person")}
    row.update({c: float(t[i]) for c, t in T.items()})
    rows.append(row)


def fn(rs, m):
    if m.startswith("mean d|"):
        c = m.split("|")[1]
        return {"recordist_mae": float(np.mean([metrics.balanced_mae(rs, f"TW{s}|{c}", "person")
                                                - metrics.balanced_mae(rs, f"TC{s}|{c}", "person") for s in SEEDS]))}
    return {"recordist_mae": metrics.balanced_mae(rs, m, "person")}


models = list(T) + [f"mean d|{c}" for c in ("NZ4", "own")]
pairs = [(f"TC{s}|{c}", f"TW{s}|{c}") for s in SEEDS for c in ("NZ4", "own")]
out = {"seeds": SEEDS, "boot": N_BOOT, "boot_unit": "recordist", "metric": "recordist-balanced MAE, degC",
       "posterior": "NZ4 (mean of xd_NZ0..3)", "own": "each run's own posterior, as scored"}
for name, sub in {"all": rows, "without Poveda": [r for r in rows if sf.POVEDA not in r["person"]]}.items():
    out[name] = sf.boot_table(sub, models, fn, N_BOOT, 0, pairs)
    out[name]["n_recordings"] = len(sub)
tag = "_".join(SEEDS)
json.dump(out, open(HERE / f"scores_fresh_{tag}.json", "w"), indent=1)
for name in ("all", "without Poveda"):
    t = out[name]
    print(name)
    for c in T:
        print(f"  {c:10s} {t[c]['recordist_mae']['value']:.3f}")
    for k, v in t["delta"].items():
        v = v["recordist_mae"]
        print(f"  d {k:24s} {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")
    for c in ("NZ4", "own"):
        v = t[f"mean d|{c}"]["recordist_mae"]
        print(f"  mean d {c:5s} {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")
