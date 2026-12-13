"""Best and worst cases behind the headline averages, fold-1 val. CPU, no training.

Naming: NZ4 (mean of softmax(logits + log prior) over xd_NZ0..3, final pass). Temperature: TW23, the readings
experiments/weather_labels/fresh_seeds.py saves, and v3_s0 as scored, from experiments/temp_posterior/groups_v3_s0.npz.
For TW23 also the error by bands of the predicted temperature, the one a reader of a prediction can look up.
Writes spread.json beside this file.

    uv run --offline python -I experiments/spread/spread.py
"""
import contextlib, io, json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
from model import baselines, score_flagship as sf

F = ROOT / "data/.cache/flagship"
baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
train_ids, ids = sf.populations(records)
r3 = lambda x: round(float(x), 3)  # noqa: E731


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def units(values, keys, min_n):
    """Mean of `values` per key, over keys with at least min_n recordings."""
    return {k: (float(values[keys == k].mean()), int((keys == k).sum()))
            for k in sorted(set(keys.tolist())) if (keys == k).sum() >= min_n}


def quantiles(a, low="worst", high="best"):
    a = np.asarray(a)
    return {"units": len(a), low: r3(a.min()), "p10": r3(np.percentile(a, 10)), "p25": r3(np.percentile(a, 25)),
            "median": r3(np.median(a)), "p75": r3(np.percentile(a, 75)), "p90": r3(np.percentile(a, 90)),
            high: r3(a.max())}


# ---------- naming ----------
members = []
for k in range(4):
    z = np.load(F / f"xd_NZ{k}/passes/p17_val.npz", allow_pickle=False)
    assert z["ids"].tolist() == ids
    members.append(softmax(z["logits"].astype(np.float64) + z["log_prior"].astype(np.float64)))
p = np.mean(members, axis=0)
names = z["species_list"].tolist()
species, person = z["species"], z["person"]
true = np.array([names.index(s) for s in species])
order = np.argsort(-p, axis=1)
ok = order[:, 0] == true
run = json.load(open(F / "xd_NZ0/run.json"))
n_train = np.rint(np.array(run["prior"]) * run["train_recordings"]).astype(int)
conf = p.max(1)

naming = {"recordings": len(ids), "species": len(set(species.tolist())),
          "top1": r3(ok.mean()), "top3": r3((order[:, :3] == true[:, None]).any(1).mean()),
          "top5": r3((order[:, :5] == true[:, None]).any(1).mean())}
for min_n in (5, 20):
    u = units(ok, species, min_n)
    acc = np.array([v[0] for v in u.values()])
    naming[f"per_species_{min_n}plus"] = dict(quantiles(acc), at_85_or_above=int((acc >= 0.85).sum()),
                                              under_50=int((acc < 0.5).sum()))
    if min_n == 20:
        rows = []
        for s, (a, n) in u.items():
            m = species == s
            wrong = Counter(names[j] for j in order[m, 0] if names[j] != s).most_common(1)
            rows.append({"species": s, "top1": r3(a), "val_recordings": n, "val_recordists": len(set(person[m].tolist())),
                         "train_recordings": int(n_train[names.index(s)]),
                         "most_confused_with": wrong[0][0] if wrong else None})
        naming["species_20plus"] = sorted(rows, key=lambda r: r["top1"])
u = units(ok, person, 5)
naming["per_recordist_5plus"] = quantiles([v[0] for v in u.values()])
bins = [("under 20", 0, 20), ("20 to 49", 20, 50), ("50 to 99", 50, 100), ("100 to 199", 100, 200), ("200 or more", 200, 10**9)]
naming["by_train_recordings"] = []
for label, lo, hi in bins:
    m = (n_train[true] >= lo) & (n_train[true] < hi)
    per = [ok[m & (species == s)].mean() for s in set(species[m].tolist())]
    naming["by_train_recordings"].append({"train_recordings": label, "val_species": len(per), "val_recordings": int(m.sum()),
                                          "top1": r3(ok[m].mean()), "species_balanced": r3(np.mean(per))})
naming["by_confidence"] = [{"top_probability_at_least": t, "share_of_recordings": r3((conf >= t).mean()),
                            "top1": r3(ok[conf >= t].mean())} for t in (0.5, 0.6, 0.7, 0.8, 0.9)]

# ---------- temperature ----------
y = np.array([float(records[k]["y"]) for k in ids])
who = np.array([records[k]["person"] for k in ids])
kind = np.array([records[k]["species"] for k in ids])
y_train = np.array([float(records[k]["y"]) for k in train_ids])


def temperature(T):
    err = np.abs(T - y)
    out = {"recordings": len(ids), "mean_error": r3(err.mean()), "median_error": r3(np.median(err)),
           "p75": r3(np.percentile(err, 75)), "p90": r3(np.percentile(err, 90)), "p95": r3(np.percentile(err, 95)),
           "worst": r3(err.max()), "within": {f"{t} degC": r3((err <= t).mean()) for t in (1, 2, 3, 5, 8)},
           "label_range": {"min": r3(y.min()), "p5": r3(np.percentile(y, 5)), "median": r3(np.median(y)),
                           "p95": r3(np.percentile(y, 95)), "max": r3(y.max())},
           "error_guessing_train_mean": r3(np.abs(y - y_train.mean()).mean()), "by_true_temperature": []}
    for lo, hi in [(-50, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 99)]:
        m = (y >= lo) & (y < hi)
        out["by_true_temperature"].append({"from": lo, "below": hi, "recordings": int(m.sum()),
                                           "recordists": len(set(who[m].tolist())), "mean_error": r3(err[m].mean()),
                                           "mean_signed_error": r3((T[m] - y[m]).mean())})
    out["per_recordist_5plus"] = quantiles([v[0] for v in units(err, who, 5).values()], "best", "worst")
    out["per_species_5plus"] = quantiles([v[0] for v in units(err, kind, 5).values()], "best", "worst")
    return out


def by_predicted(T, step=2, min_recordings=30, min_recordists=5):
    """Error by bands of the predicted temperature T. Bands start `step` degC wide on whole degrees; the band with
    the fewest recordings among those under min_recordings recordings or min_recordists recordists joins its
    neighbour on the side of the median prediction, until none is under. The end bands are open."""
    edges = list(range(int(np.floor(T.min() / step)) * step, int(np.floor(T.max() / step)) * step + 2 * step, step))
    bands = [[lo, lo + step] for lo in edges[:-1]]
    inside = lambda b: (T >= b[0]) & (T < b[1])  # noqa: E731
    size = lambda b: (int(inside(b).sum()), len(set(who[inside(b)].tolist())))  # noqa: E731
    mid = float(np.median(T))
    while len(bands) > 1:
        short = [b for b in bands if size(b)[0] < min_recordings or size(b)[1] < min_recordists]
        if not short:
            break
        b = min(short, key=lambda b: (size(b)[0], b[0]))
        i = bands.index(b)
        j = i + 1 if b[1] <= mid or i == 0 else i - 1
        bands[min(i, j)] = [bands[min(i, j)][0], bands[max(i, j)][1]]
        del bands[max(i, j)]
    rows = []
    for k, b in enumerate(bands):
        m = inside(b)
        rows.append({"from": b[0] if k else None, "below": b[1] if k < len(bands) - 1 else None,
                     "recordings": int(m.sum()), "recordists": len(set(who[m].tolist())),
                     "mean_error": r3(np.abs(T[m] - y[m]).mean()),
                     "mean_truth_minus_prediction": r3((y[m] - T[m]).mean())})
    return {"step": step, "min_recordings": min_recordings, "min_recordists": min_recordists,
            "predicted_range": {"min": r3(T.min()), "max": r3(T.max())}, "bands": rows}


tw = np.load(ROOT / "data/.cache/analysis/temp/TW23_val.npz")
assert tw["ids"].tolist() == ids
g = np.load(ROOT / "experiments/temp_posterior/groups_v3_s0.npz")
pos = {k: i for i, k in enumerate(ids)}
gi = np.array([pos[k] for k in g["owner"]])
T_v3 = np.zeros(len(ids))
np.add.at(T_v3, gi, g["T"].astype(np.float64))
T_v3 /= np.bincount(gi, minlength=len(ids))
temps = {"temperature_TW23": temperature(tw["T"].astype(np.float64)), "temperature_v3_s0": temperature(T_v3)}
temps["temperature_TW23"]["by_predicted_temperature"] = by_predicted(tw["T"].astype(np.float64))

json.dump({"set": "fold-1 val", "naming_NZ4": naming, **temps}, open(HERE / "spread.json", "w"), indent=1)
print(json.dumps({k: v for k, v in naming.items() if k != "species_20plus"}, indent=1))
for r in naming["species_20plus"]:
    print(r)
print(json.dumps(temps, indent=1))
