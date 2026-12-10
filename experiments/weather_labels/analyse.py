"""Match each fold-1 train and val recording to the nearest station's observed hourly temperature and compare it
with the typed label; score the station value as a temperature predictor on fold-1 val.

    uv run --offline python -I experiments/weather_labels/analyse.py

Reads work/pop.json, work/plan.json and the downloaded hourly dumps. Only observation sources count (common.
OBS_SOURCES): a model hour at the nearest station passes to the next station, up to three. Clock times are local,
converted with the station's time zone; a recording without a time gets the mean of its local day's 24 hours.
Writes work/matched.json, work/metrics.json and work/fetch_more.txt (station-years still to request).
"""
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WORK, Hourly, local_to_utc, write_fetch_list  # noqa: E402

N_BOOT = 2000
OBS_ONLY = True
rng = np.random.default_rng(0)
H = Hourly()

pop = json.load(open(WORK / "pop.json"))
plan = json.load(open(WORK / "plan.json"))["plan"]


def match(r, as_utc=False):
    cands = plan.get(r["id"]) or []
    if not cands:
        return None
    misses = []
    for c in cands:
        if r["hour"] is not None:
            if as_utc:
                y, m, d = int(r["date"][:4]), int(r["date"][5:7]), int(r["date"][8:10])
                dt = datetime(y, m, d, tzinfo=timezone.utc) + timedelta(hours=r["hour"])
            else:
                dt = local_to_utc(r["date"], r["hour"], c["tz"], r["lon"])
            t, kind = H.at(c["station"], dt)
            if t is not None and OBS_ONLY and kind == "model":
                continue
            if t is not None:
                return {"T": t, "kind": kind, "km": c["km"], "elev": c["elev"], "mode": "hour"}
            if isinstance(kind, tuple) and kind[0] == "missing_file":
                misses.append((c["station"], kind[1]))
        else:  # no clock time: mean of the local calendar day's 24 hours
            vals, kinds = [], set()
            for h in range(24):
                dt = local_to_utc(r["date"], float(h), c["tz"], r["lon"])
                t, kind = H.at(c["station"], dt)
                if t is not None and OBS_ONLY and kind == "model":
                    continue
                if t is None:
                    if isinstance(kind, tuple) and kind[0] == "missing_file":
                        misses.append((c["station"], kind[1]))
                    continue
                vals.append(t)
                kinds.add(kind)
            if len(vals) >= 18:
                return {"T": float(np.mean(vals)), "kind": "model" if "model" in kinds else "obs", "km": c["km"],
                        "elev": c["elev"], "mode": "daymean", "Tmax": float(np.max(vals))}
    return {"misses": misses}


matched, fetch2 = [], set()
for r in pop:
    m = match(r)
    if m is None:
        continue
    if "T" not in m:
        fetch2.update(m["misses"])
        continue
    d = dict(r)
    d.update(m)
    if r["hour"] is not None:
        mu = match(r, as_utc=True)
        d["T_utc"] = mu["T"] if mu and "T" in mu else None
    matched.append(d)
todo = write_fetch_list(WORK / "fetch_more.txt", fetch2)
json.dump(matched, open(WORK / "matched.json", "w"))


# ---------- metrics ----------
def stats(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    if len(y) < 3:
        return {"n": int(len(y))}
    d = x - y
    return {"n": int(len(y)), "mean_diff_weather_minus_typed": round(float(d.mean()), 3),
            "mae": round(float(np.abs(d).mean()), 3), "median_abs": round(float(np.median(np.abs(d))), 3),
            "corr": round(float(np.corrcoef(x, y)[0, 1]), 3), "sd_diff": round(float(d.std()), 3)}


def centred(vals, keys):
    vals, keys = np.asarray(vals, float), np.asarray(keys)
    out = np.full(len(vals), np.nan)
    for k in np.unique(keys):
        m = keys == k
        if m.sum() >= 2:
            out[m] = vals[m] - vals[m].mean()
    return out


def slope(a, b):
    """least-squares slope of a on b (both centred)."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or (b ** 2).sum() == 0:
        return None
    return round(float((a * b).sum() / (b ** 2).sum()), 3)


def within(rows, pred="T"):
    y = [r["y"] for r in rows]
    x = [r[pred] for r in rows]
    sp = [r["species"] for r in rows]
    cell = [f'{r["species"]}|{r["unit"]}' for r in rows]
    out = {}
    for name, keys in (("species", sp), ("species_x_recordist", cell)):
        yc, xc = centred(y, keys), centred(x, keys)
        ok = ~np.isnan(yc)
        out[name] = {"n": int(ok.sum()),
                     "slope_typed_on_weather": slope(yc, xc), "slope_weather_on_typed": slope(xc, yc),
                     "corr": round(float(np.corrcoef(yc[ok], xc[ok])[0, 1]), 3) if ok.sum() > 2 else None,
                     "sd_typed": round(float(np.nanstd(yc)), 3), "sd_weather": round(float(np.nanstd(xc)), 3)}
    return out


def balanced(rows, pred):
    by = defaultdict(list)
    for r in rows:
        by[r["unit"]].append(abs(r[pred] - r["y"]))
    return float(np.mean([np.mean(v) for v in by.values()]))


def boot_diff(rows, a, b, n=N_BOOT):
    """paired recordist bootstrap of balanced MAE(a) - balanced MAE(b)."""
    by = defaultdict(lambda: ([], []))
    for r in rows:
        by[r["unit"]][0].append(abs(r[a] - r["y"]))
        by[r["unit"]][1].append(abs(r[b] - r["y"]))
    ea = np.array([np.mean(v[0]) for v in by.values()])
    eb = np.array([np.mean(v[1]) for v in by.values()])
    k = len(ea)
    idx = rng.integers(0, k, size=(n, k))
    d = ea[idx].mean(1) - eb[idx].mean(1)
    return {"diff": round(float(ea.mean() - eb.mean()), 3), "lo": round(float(np.percentile(d, 2.5)), 3),
            "hi": round(float(np.percentile(d, 97.5)), 3), "recordists": k}


def boot_mae(rows, a, n=N_BOOT):
    by = defaultdict(list)
    for r in rows:
        by[r["unit"]].append(abs(r[a] - r["y"]))
    e = np.array([np.mean(v) for v in by.values()])
    idx = rng.integers(0, len(e), size=(n, len(e)))
    m = e[idx].mean(1)
    return [round(float(e.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


res = {"source": "Meteostat hourly station data (data.meteostat.net), nearest station within 100 km with an observed value",
       "match": {}}
hourly = [r for r in matched if r["mode"] == "hour"]
daily = [r for r in matched if r["mode"] == "daymean"]
for part in ("train", "val"):
    loc = [r for r in pop if r["part"] == part and r["id"] in plan]
    res["match"][part] = {
        "with_date_coords": len(loc),
        "with_time": sum(1 for r in loc if r["hour"] is not None),
        "station_within_100km": sum(1 for r in loc if plan[r["id"]]),
        "matched_hour": sum(1 for r in hourly if r["part"] == part),
        "matched_daymean": sum(1 for r in daily if r["part"] == part),
        "matched_hour_model_filled": sum(1 for r in hourly if r["part"] == part and r["kind"] == "model"),
        "station_km_median": float(np.median([r["km"] for r in hourly if r["part"] == part] or [np.nan])),
    }

# overall comparison (recordings with a clock time)
cmp = {}
for name, rows in (("train", [r for r in hourly if r["part"] == "train"]),
                   ("val", [r for r in hourly if r["part"] == "val"]),
                   ("val_without_poveda", [r for r in hourly if r["part"] == "val" and not r["poveda"]]),
                   ("train_plus_val", hourly),
                   ("train_plus_val_obs_only", [r for r in hourly if r["kind"] == "obs"]),
                   ("train_plus_val_station_within_25km", [r for r in hourly if r["km"] <= 25])):
    s = stats([r["y"] for r in rows], [r["T"] for r in rows])
    if len(rows) > 3:
        s["recordist_balanced_mae"] = round(balanced(rows, "T"), 3)
        s["recordists"] = len({r["unit"] for r in rows})
        s["within"] = within(rows)
        tu = [r for r in rows if r.get("T_utc") is not None]
        s["mae_if_times_read_as_utc"] = stats([r["y"] for r in tu], [r["T_utc"] for r in tu]).get("mae")
    cmp[name] = s
res["typed_vs_weather_hourly"] = cmp
res["typed_vs_weather_daymean_no_time"] = {
    part: stats([r["y"] for r in daily if r["part"] == part], [r["T"] for r in daily if r["part"] == part])
    for part in ("train", "val")}
res["typed_vs_weather_daymean_no_time"]["val_without_poveda"] = stats(
    [r["y"] for r in daily if r["part"] == "val" and not r["poveda"]],
    [r["T"] for r in daily if r["part"] == "val" and not r["poveda"]])
res["typed_vs_weather_daymean_no_time"]["val_poveda"] = stats(
    [r["y"] for r in daily if r["part"] == "val" and r["poveda"]],
    [r["T"] for r in daily if r["part"] == "val" and r["poveda"]])
res["typed_vs_daymax_no_time"] = {part: stats([r["y"] for r in daily if r["part"] == part],
                                               [r["Tmax"] for r in daily if r["part"] == part])
                                  for part in ("train", "val")}

# per recordist (hour-matched), described by size
per = []
for part in ("train", "val"):
    by = defaultdict(list)
    for r in hourly:
        if r["part"] == part:
            by[r["unit"]].append(r)
    for u, rows in sorted(by.items(), key=lambda kv: -kv[1][0]["unit_n"]):
        s = stats([r["y"] for r in rows], [r["T"] for r in rows])
        s.update({"recordist": f"{part} recordist with {rows[0]['unit_n']} {part} recordings",
                  "is_largest_val": bool(rows[0]["poveda"]),
                  "share_within_0p5": round(float(np.mean([abs(r["T"] - r["y"]) <= 0.5 for r in rows])), 3)})
        if len(rows) >= 20:
            s["within_species"] = within(rows)["species"]
        per.append(s)
res["per_recordist_hourly"] = per

# label quirks (train + val, hour-matched)
q = {}
for key, fn in (("round:whole_not_mult5", lambda r: r["round"] == "whole"),
                ("round:mult5", lambda r: r["round"] == "mult5"),
                ("round:half", lambda r: r["round"] == "half"),
                ("round:decimal", lambda r: r["round"] == "decimal"),
                ("tier:A", lambda r: r["tier"] == "A"), ("tier:B", lambda r: r["tier"] == "B"),
                ("tier:C", lambda r: r["tier"] == "C"), ("tier:D", lambda r: r["tier"] == "D"),
                ("signal:sun", lambda r: "sun" in r["signals"]),
                ("signal:weather_report", lambda r: "weather_report" in r["signals"]),
                ("signal:capt_tag", lambda r: any("capt" in s for s in r["signals"])),
                ("night_20_to_06", lambda r: r["hour"] >= 20 or r["hour"] < 6),
                ("day_08_to_18", lambda r: 8 <= r["hour"] < 18)):
    rows = [r for r in hourly if fn(r)]
    s = stats([r["y"] for r in rows], [r["T"] for r in rows])
    if len(rows) > 3:
        s["recordists"] = len({r["unit"] for r in rows})
    q[key] = s
res["by_label_quirk_hourly"] = q

# ---------- step 4: weather alone as a predictor on fold-1 val ----------
val_h = [r for r in hourly if r["part"] == "val"]
step4 = {}
# calibrations fitted on train only
tr = [r for r in hourly if r["part"] == "train"]
X = np.array([[1.0, r["T"]] for r in tr])
Y = np.array([r["y"] for r in tr])
cal = np.linalg.lstsq(X, Y, rcond=None)[0]
# leave-own-recordist-out species mean on train, for a blend weight
by_sp = defaultdict(list)
for r in pop:
    if r["part"] == "train":
        by_sp[r["species"]].append((r["unit"], r["y"]))
rows_b, Xb, Yb = [], [], []
for r in tr:
    other = [y for u, y in by_sp[r["species"]] if u != r["unit"]]
    if len(other) >= 3:
        Xb.append([1.0, r["T"], float(np.mean(other))])
        Yb.append(r["y"])
blend = np.linalg.lstsq(np.array(Xb), np.array(Yb), rcond=None)[0]
step4["calibration_fit_on_train"] = {"typed = a + b*weather": [round(float(v), 3) for v in cal],
                                     "typed = a + b*weather + c*species_mean (leave-recordist-out)":
                                         [round(float(v), 3) for v in blend], "n_blend": len(Yb)}
for r in val_h:
    r["W"] = r["T"]
    r["Wcal"] = float(cal[0] + cal[1] * r["T"])
    r["Wblend"] = float(blend[0] + blend[1] * r["T"] + blend[2] * r["B1"])
preds = ("W", "Wcal", "Wblend", "v3", "B1", "B2")
for name, rows in (("val_with_time", val_h), ("val_with_time_without_poveda", [r for r in val_h if not r["poveda"]])):
    step4[name] = {"recordings": len(rows), "recordists": len({r["unit"] for r in rows}),
                   "recordist_balanced_mae": {p: boot_mae(rows, p) for p in preds},
                   "pooled_mae": {p: round(float(np.mean([abs(r[p] - r["y"]) for r in rows])), 3) for p in preds},
                   "W_minus_v3": boot_diff(rows, "W", "v3"), "W_minus_B1": boot_diff(rows, "W", "B1"),
                   "Wblend_minus_v3": boot_diff(rows, "Wblend", "v3"),
                   "within": {p: within(rows, p) for p in ("W", "v3")}}
# whole val: hour value where there is a clock time, else the day mean
val_all = [r for r in matched if r["part"] == "val"]
for r in val_all:
    r["W"] = r["T"]
    r["Wcal"] = float(cal[0] + cal[1] * r["T"])
    r["Wblend"] = float(blend[0] + blend[1] * r["T"] + blend[2] * r["B1"])
for name, rows in (("val_any_weather", val_all), ("val_any_weather_without_poveda", [r for r in val_all if not r["poveda"]])):
    step4[name] = {"recordings": len(rows), "recordists": len({r["unit"] for r in rows}),
                   "recordist_balanced_mae": {p: boot_mae(rows, p) for p in preds},
                   "W_minus_v3": boot_diff(rows, "W", "v3"), "Wblend_minus_v3": boot_diff(rows, "Wblend", "v3")}
# the full-val references for orientation
allval = [r for r in pop if r["part"] == "val"]
step4["full_val_reference"] = {"recordings": len(allval), "recordists": len({r["unit"] for r in allval}),
                               "recordist_balanced_mae": {p: round(balanced(allval, p), 3) for p in ("v3", "B1", "B2")}}
res["step4"] = step4
json.dump(res, open(WORK / "metrics.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("match",)}, indent=1))
print(f"fallback station-years missing: {len(fetch2)}, not yet requested: {todo}")
