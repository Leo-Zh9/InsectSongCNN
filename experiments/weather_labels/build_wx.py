"""R15: station-temperature labels for the iNaturalist and xeno-canto subset extra caches (arm xd_TW).

    uv run --offline python -I experiments/weather_labels/build_wx.py            # labels; lists station-years still to fetch
    experiments/weather_labels/fetch.sh data/.cache/weather/work/fetch_wx.txt
    uv run --offline python -I experiments/weather_labels/build_wx.py --write    # when nothing is left to fetch: the caches
    uv run --offline python -I experiments/weather_labels/build_wx.py --lossy [--write]    # R22, the same loop

Candidates are the rows the temperature trainer would draw from these caches: part "train" and lossless
(model.finetune_eco.train_recordings); with --lossy, the lossy iNaturalist rows too, which the trainer draws under
--temp-lossy. A candidate gets a label only if all hold:
- a date, a clock time and coordinates; the iNaturalist time carries its own UTC offset (read with it); the
  xeno-canto subset time is local and is converted with the station's time zone, as in analyse.py;
- the iNaturalist location is not obscured, and the observation is not marked captive;
- xeno-canto subset rows are tier A (model.temp_labels.tier on the remark text);
- a Meteostat station within 50 km has an observed temperature at that hour (common.OBS_SOURCES; a model hour
  passes to the next station, up to three);
- the unit is not a fold-1 train recordist: an extra unit whose model.finetune_eco.unit_key equals that of a
  fold-1 train person (every Poveda name counted as one, train_flagship.recordist) is left unlabelled, since the
  trainer would draw it as that recordist (finetune_eco.link_units) and it adds no recordist;
- the label, station value minus OFFSET_C (0.40 degC, the train mean difference station minus typed in
  results.json), is within 0 to 50 degC.
Writes data/.cache/expand/inat/wx and data/.cache/expand/xc/wx: index.csv, meta.json, spec.npy and env.npy are
symbolic links to the v3 cache next to them; records.csv is the v3 records file with temperature_c set to the label
for labelled rows and blank for every other row. Counts and the check against the xeno-canto subset's typed values
go to experiments/weather_labels/r15_labels.json; the per-recording table (station ids) to work/wx_matched.json.

--lossy (R22, arm xd_TL) also takes the lossy iNaturalist train rows as candidates, under the same rules. It keeps
at most UNIT_CAP station rows a unit (the lossless rows first, then a seeded draw of the lossy ones) and adds one
level offset to every kept label: minus the mean of label minus the species' typed fold-1 train mean
(work/pop.json), over the kept rows whose species has a typed mean. It writes the caches as expand/<name>/wxl,
r22_labels.json, work/fetch_wxl.txt and work/wxl_matched.json, and leaves the R15 files alone.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, ROOT, WORK, Hourly, Stations, full_date, local_to_utc, r1, write_fetch_list  # noqa: E402

sys.path.insert(0, str(ROOT))
from model import temp_labels as tl  # noqa: E402  (regular expressions only; reads no labels)

OFFSET_C = 0.40            # train mean difference station minus typed (results.json, observation hours), 2 decimals
MAX_KM, K = 50.0, 3
LABEL_RANGE = (0.0, 50.0)
UNIT_CAP, CAP_SEED = 100, 0
EXPAND = ROOT / "data" / ".cache" / "expand"
LINKED = ("index.csv", "meta.json", "spec.npy", "env.npy")
INAT_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?(Z|[+-]\d{2}:\d{2})$")


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def inat_utc(date, clock):
    """iNaturalist observed_on (local date) and time with its own offset -> UTC, or None without an offset."""
    m = INAT_TIME.match((clock or "").strip())
    if not (m and full_date(date)):
        return None
    hh, mm, ss, off = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0), m.group(4)
    tz = timezone.utc if off == "Z" else timezone(
        (1 if off[0] == "+" else -1) * timedelta(hours=int(off[1:3]), minutes=int(off[4:6])))
    return datetime(int(date[:4]), int(date[5:7]), int(date[8:10]), hh, mm, ss, tzinfo=tz).astimezone(timezone.utc)


def fold1_train_keys():
    """unit_key of every fold-1 train person of the v3 cache, each name and its recordist (Poveda as one)."""
    from model import baselines
    from model.finetune_eco import unit_key
    from model.train_flagship import recordist
    ids = {r["recording_id"] for r in read(ROOT / "data" / ".cache" / "v3" / "index.csv") if r["part"] == "train"}
    rows = baselines.load_rows()
    keys = set()
    for k in ids:
        p = rows[k]["person"]
        keys.update({unit_key(p), unit_key(recordist(p))})
    return keys, unit_key


def held_out_keys(unit_key):
    """unit_key of every fold-1 val or test person and of every extra-cache unit outside the train part."""
    from model import baselines
    from model.train_flagship import recordist
    rows = baselines.load_rows()
    keys = set()
    for r in read(ROOT / "data" / ".cache" / "v3" / "index.csv"):
        if r["part"] != "train":
            p = rows[r["recording_id"]]["person"]
            keys.update({unit_key(p), unit_key(recordist(p))})
    for name in ("inat", "xc"):
        keys.update(unit_key(r["unit"]) for r in read(EXPAND / name / "v3" / "records.csv") if r["part"] != "train")
    return keys


def check_offset():
    m = json.load(open(HERE / "results.json"))
    got = round(m["typed_vs_weather_hourly"]["train"]["mean_diff_weather_minus_typed"], 2)
    if abs(got - OFFSET_C) > 1e-9:
        raise SystemExit(f"OFFSET_C {OFFSET_C} differs from results.json's train mean difference {got}")


def candidates(lossy=False):
    """(cache name, recording id, unit, species, utc time or a local (date, hour) pair, lat, lon, typed or None,
    reason) for every train-part lossless row of the two caches; reason is None for a row that may be labelled.
    With lossy, the lossy iNaturalist train rows as well."""
    out = []
    v3 = read(EXPAND / "inat" / "v3" / "records.csv")
    raw = {r["recording_id"]: r for r in read(ROOT / "data" / ".cache" / "inat" / "records.csv")}
    for r in v3:
        if r["part"] != "train" or not (r["lossless"] == "1" or lossy):
            continue
        m = raw.get(r["recording_id"], {})
        when = inat_utc(m.get("date", ""), m.get("time", ""))
        lat, lon = r1(m.get("lat")), r1(m.get("lon"))
        why = ("obscured" if m.get("obscured") == "True" else "captive" if m.get("captive") == "True"
               else "no time with offset" if when is None else "no coordinates" if lat is None or lon is None
               else None)
        out.append({"cache": "inat", "id": r["recording_id"], "unit": r["unit"], "species": r["species"],
                    "lossless": r["lossless"] == "1", "utc": when, "date": m.get("date", "")[:10], "lat": lat, "lon": lon, "typed": None, "why": why})
    v3 = read(EXPAND / "xc" / "v3" / "records.csv")
    raw = {r["recording_id"]: r for r in read(EXPAND / "xc" / "records.csv")}
    for r in v3:
        if r["part"] != "train" or r["lossless"] != "1":
            continue
        m = raw.get(r["recording_id"], {})
        tier = tl.tier(tl.signals(m.get("remarks", "")))
        hour = tl.hour(m.get("time"))
        lat, lon = r1(m.get("lat")), r1(m.get("lon"))
        typed = float(m["temperature_c"]) if m.get("temperature_c") not in (None, "") else None
        why = ("tier " + tier if tier != "A" else "no time" if hour is None or not full_date(m.get("date", ""))
               else "no coordinates" if lat is None or lon is None else None)
        out.append({"cache": "xc", "id": r["recording_id"], "unit": r["unit"], "species": r["species"],
                    "lossless": True, "utc": None, "hour": hour, "date": m.get("date", "")[:10], "lat": lat, "lon": lon,
                    "typed": typed, "tier": tier, "why": why})
    return out


def label(rows, st, hourly):
    missing = set()
    for r in rows:
        if r["why"]:
            continue
        cands = st.near(r["lat"], r["lon"], r["date"], MAX_KM, K)
        if not cands:
            r["why"] = "no station within 50 km"
            continue
        r["why"] = "no observed hour"
        for c in cands:
            dt = r["utc"] if r["cache"] == "inat" else local_to_utc(r["date"], r["hour"], c["tz"], r["lon"])
            t, kind = hourly.at(c["station"], dt)
            if t is None:
                if kind[0] == "missing_file":
                    missing.add((c["station"], kind[1]))
                continue
            if kind != "obs":
                continue
            y = round(t - OFFSET_C, 2)
            if not LABEL_RANGE[0] <= y <= LABEL_RANGE[1]:
                r["why"] = "label outside 0 to 50"
                break
            r.update({"why": None, "label": y, "station": c["station"], "km": c["km"]})
            break
    return missing


def slope(a, b):
    return float((a * b).sum() / (b * b).sum()) if (b * b).sum() else None


def typed_check(rows):
    """Labelled xeno-canto subset rows that also carry a typed temperature: label against typed."""
    import numpy as np
    xs = [r for r in rows if r["cache"] == "xc" and r["why"] is None and r["typed"] is not None]
    if len(xs) < 3:
        return {"n": len(xs)}
    y = np.array([r["typed"] for r in xs])
    x = np.array([r["label"] for r in xs])
    sp = np.array([r["species"] for r in xs])
    yc, xc_ = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for s in set(sp.tolist()):
        m = sp == s
        if m.sum() >= 2:
            yc[m], xc_[m] = y[m] - y[m].mean(), x[m] - x[m].mean()
    ok = ~np.isnan(yc)
    by = defaultdict(list)
    for r in xs:
        by[r["unit"]].append(abs(r["label"] - r["typed"]))
    return {"n": len(xs), "recordists": len(by), "species": len(set(sp.tolist())),
            "mean_diff_label_minus_typed": round(float((x - y).mean()), 3),
            "mae": round(float(np.abs(x - y).mean()), 3),
            "recordist_balanced_mae": round(float(np.mean([np.mean(v) for v in by.values()])), 3),
            "corr": round(float(np.corrcoef(x, y)[0, 1]), 3),
            "within_species": {"n": int(ok.sum()),
                               "slope_typed_on_label": round(slope(yc[ok], xc_[ok]), 3),
                               "slope_label_on_typed": round(slope(xc_[ok], yc[ok]), 3),
                               "corr": round(float(np.corrcoef(yc[ok], xc_[ok])[0, 1]), 3)}}


def cap_units(rows, unit_key):
    """Marks the labelled rows over UNIT_CAP a unit: lossless rows stay first, lossy ones by a seeded draw."""
    by = defaultdict(list)
    for r in rows:
        if r["why"] is None:
            by[unit_key(r["unit"])].append(r)
    for u in sorted(by):
        rs = sorted(by[u], key=lambda r: r["id"])
        keep = [r for r in rs if r["lossless"]]
        rest = [r for r in rs if not r["lossless"]]
        random.Random(f"{CAP_SEED}:{u}").shuffle(rest)
        for r in (keep + rest)[UNIT_CAP:]:
            r["why"] = f"over {UNIT_CAP} rows a unit"


def level_offset(rows):
    """Minus the mean of label minus the species' typed fold-1 train mean, over labelled rows with such a mean."""
    typed = defaultdict(list)
    for r in json.load(open(WORK / "pop.json")):
        if r["part"] == "train":
            typed[r["species"]].append(r["y"])
    gaps = [r["label"] - sum(typed[r["species"]]) / len(typed[r["species"]])
            for r in rows if r["why"] is None and r["species"] in typed]
    return round(-sum(gaps) / len(gaps), 2), len(gaps)


def write_cache(name, labels, to="wx"):
    src, dst = EXPAND / name / "v3", EXPAND / name / to
    dst.mkdir(exist_ok=True)
    for f in LINKED:
        link = dst / f
        if link.is_symlink() or link.exists():
            if not (link.is_symlink() and os.readlink(link) == f"../v3/{f}"):
                raise SystemExit(f"{link} exists and is not the expected link")
            continue
        link.symlink_to(f"../v3/{f}")
    rows = read(src / "records.csv")
    cols = list(rows[0].keys())
    if "temperature_c" not in cols:
        cols.append("temperature_c")
    with open(dst / "records.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for r in rows:
            y = labels.get(r["recording_id"])
            w.writerow({**r, "temperature_c": "" if y is None else f"{y:.2f}"})
    return sum(1 for r in rows if r["recording_id"] in labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the two wx caches (stops if files are missing)")
    ap.add_argument("--lossy", action="store_true", help="R22: lossy iNaturalist rows too, a unit cap, a level offset")
    a = ap.parse_args()
    tag, to, report = ("wxl", "wxl", "r22_labels.json") if a.lossy else ("wx", "wx", "r15_labels.json")
    check_offset()
    rows = candidates(a.lossy)
    keys, unit_key = fold1_train_keys()
    held = held_out_keys(unit_key)
    for r in rows:
        if unit_key(r["unit"]) in keys:
            r["why"] = "unit is a fold-1 train recordist"
        elif unit_key(r["unit"]) in held:
            r["why"] = "unit is a val, test or dev recordist"
    missing = label(rows, Stations(), Hourly())
    todo = write_fetch_list(WORK / f"fetch_{tag}.txt", missing)
    out = {"offset_c": OFFSET_C, "max_km": MAX_KM, "label_range": LABEL_RANGE, "caches": {}}
    level = 0.0
    if a.lossy:
        cap_units(rows, unit_key)
        level, n = level_offset(rows)
        for r in rows:
            if r["why"] is None and not LABEL_RANGE[0] <= r["label"] + level <= LABEL_RANGE[1]:
                r["why"] = "label outside 0 to 50"
        out.update({"unit_cap": UNIT_CAP, "cap_seed": CAP_SEED, "level_offset_c": level, "level_offset_rows": n})
    for name in ("inat", "xc"):
        rs = [r for r in rows if r["cache"] == name]
        ok = [r for r in rs if r["why"] is None]
        out["caches"][name] = {
            "candidates_train_lossless": sum(r["lossless"] for r in rs),
            "candidates_train_lossy": sum(not r["lossless"] for r in rs),
            "candidate_units": len({r["unit"] for r in rs}),
            "labelled": len(ok), "labelled_lossy": sum(not r["lossless"] for r in ok),
            "labelled_units": len({r["unit"] for r in ok}),
            "largest_unit_rows": max(Counter(r["unit"] for r in ok).values()) if ok else 0,
            "labelled_species": len({r["species"] for r in ok}),
            "left_out": dict(sorted(Counter(r["why"] for r in rs if r["why"]).items())),
            "station_km_median": sorted(r["km"] for r in ok)[len(ok) // 2] if ok else None}
    out["xc_label_vs_typed"] = typed_check(rows)
    out["station_years_missing"] = len(missing)
    out["station_years_not_yet_requested"] = todo
    print(json.dumps(out, indent=1))
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump([{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in r.items()} for r in rows],
              open(WORK / f"{tag}_matched.json", "w"))
    if a.write:
        if todo:
            raise SystemExit(f"{todo} station-years not yet requested: run fetch.sh on work/fetch_{tag}.txt first")
        for name in ("inat", "xc"):
            labels = {r["id"]: round(r["label"] + level, 2) for r in rows if r["cache"] == name and r["why"] is None}
            out["caches"][name]["written"] = write_cache(name, labels, to)
        text = json.dumps(out, indent=1)
        if '"lat"' in text or '"station"' in text:
            raise SystemExit(f"{report} would hold a coordinate or a station id")
        (HERE / report).write_text(text)


if __name__ == "__main__":
    main()
