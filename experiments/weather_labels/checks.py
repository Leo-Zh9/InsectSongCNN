"""Checks on the val comparison: recordists whose labels sit within 0.5 degC of the station on half their rows or
more left out; recordists where the station beats v3_s0; the largest val recordist's day-mean rows; v3_s0 on the
val rows without a station hour.

    uv run --offline python -I experiments/weather_labels/checks.py

Reads work/matched.json, work/metrics.json and work/pop.json; writes work/checks.json."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WORK as W  # noqa: E402

rng = np.random.default_rng(1)
m = json.load(open(W / "matched.json"))
met = json.load(open(W / "metrics.json"))
cb = met["step4"]["calibration_fit_on_train"]["typed = a + b*weather + c*species_mean (leave-recordist-out)"]
val = [r for r in m if r["part"] == "val"]
for r in val:
    r["W"] = r["T"]; r["Wblend"] = cb[0] + cb[1] * r["T"] + cb[2] * r["B1"]
def per_unit(rows, p):
    by = defaultdict(list)
    for r in rows: by[r["unit"]].append(abs(r[p] - r["y"]))
    return {u: float(np.mean(v)) for u, v in by.items()}
def boot(rows, p, q):
    ea, eb = per_unit(rows, p), per_unit(rows, q); us = sorted(ea)
    x = np.array([ea[u] for u in us]); y = np.array([eb[u] for u in us])
    idx = rng.integers(0, len(us), (2000, len(us))); d = x[idx].mean(1) - y[idx].mean(1)
    return {"a": round(float(x.mean()), 3), "b": round(float(y.mean()), 3), "diff": round(float(x.mean() - y.mean()), 3),
            "lo": round(float(np.percentile(d, 2.5)), 3), "hi": round(float(np.percentile(d, 97.5)), 3), "recordists": len(us)}
hv = [r for r in val if r["mode"] == "hour"]
share = defaultdict(list)
for r in hv: share[r["unit"]].append(abs(r["T"] - r["y"]) <= 0.5)
copied = {u for u, v in share.items() if len(v) >= 5 and np.mean(v) >= 0.5}
out = {"recordists_with_half_or_more_labels_within_0p5C_of_station": {"count": len(copied),
       "recordings": sum(len(share[u]) for u in copied)}}
keep = [r for r in hv if r["unit"] not in copied]
out["val_with_time_without_copied"] = {"W_vs_v3": boot(keep, "W", "v3"), "Wblend_vs_v3": boot(keep, "Wblend", "v3"),
                                       "W_vs_B1": boot(keep, "W", "B1")}
ew, ev = per_unit(hv, "W"), per_unit(hv, "v3")
out["val_with_time_recordists_where_W_beats_v3"] = {"W_better": sum(ew[u] < ev[u] for u in ew), "of": len(ew)}
big = [r for r in hv if r["unit_n"] >= 20]
out["val_with_time_recordists_with_20plus_val"] = {"W_vs_v3": boot(big, "W", "v3"), "recordings": len(big)}
pv = [r for r in val if r["poveda"] and r["mode"] == "daymean"]
out["largest_val_recordist_daymean_rows"] = {"n": len(pv),
    "mae_W_daymean": round(float(np.mean([abs(r["W"] - r["y"]) for r in pv])), 3),
    "mae_v3": round(float(np.mean([abs(r["v3"] - r["y"]) for r in pv])), 3),
    "mae_B1": round(float(np.mean([abs(r["B1"] - r["y"]) for r in pv])), 3),
    "station_km_median": float(np.median([r["km"] for r in pv]))}
pop = json.load(open(W / "pop.json"))
hour_ids = {r["id"] for r in hv}
for name, rows in (("matched", [r for r in pop if r["part"] == "val" and r["id"] in hour_ids]),
                   ("unmatched", [r for r in pop if r["part"] == "val" and r["id"] not in hour_ids])):
    by = defaultdict(list)
    for r in rows:
        by[r["unit"]].append(abs(r["v3"] - r["y"]))
    out.setdefault("v3_val_by_station_hour", {})[name] = {
        "recordings": len(rows), "recordists": len(by),
        "recordist_balanced_mae": round(float(np.mean([np.mean(v) for v in by.values()])), 3)}
json.dump(out, open(W / "checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
