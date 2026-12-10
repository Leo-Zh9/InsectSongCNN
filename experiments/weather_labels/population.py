"""The fold-1 train and val population (recordists replaced by size ranks, coordinates rounded to 0.1 degree) with
v3_s0, B1 and B2 val predictions, and the label and place counts per source. Reads repository metadata only.

    uv run --offline python -I experiments/weather_labels/population.py

Writes data/.cache/weather/work/pop.json and counts.json."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from model import temp_labels as tl  # noqa: E402
from model import per_species_temp as pt  # noqa: E402
from model import score_flagship as sf  # noqa: E402
from model.train_flagship import POVEDA  # noqa: E402

from common import WORK, full_date, r1  # noqa: E402

WORK.mkdir(parents=True, exist_ok=True)


def has(v):
    return v not in (None, "", "nan")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------- population: the scorer's fold-1 train and val ----------
train, val = tl.load()
units_train = Counter(r["unit"] for r in train)
units_val = Counter(r["unit"] for r in val)
rank_t = {u: i + 1 for i, (u, _) in enumerate(units_train.most_common())}
rank_v = {u: i + 1 for i, (u, _) in enumerate(units_val.most_common())}
ids_val = [r["recording_id"] for r in val]
rec_val = {r["recording_id"]: r for r in val}
refs = sf.read_references(ids_val, rec_val, {"B1": (sf.BASE_PREDS, "B1"), "B2": (sf.V1_PREDS, "B2")})
v3 = pt.load_arrays(tl.V3_VAL, ids_val, rec_val)
v3T = dict(zip(ids_val, v3["T"].tolist()))

pop = []
for part, rows, rank in (("train", train, rank_t), ("val", val, rank_v)):
    for r in rows:
        d = {"id": r["recording_id"], "part": part, "unit": f"{part}-{rank[r['unit']]:02d}",
             "unit_n": (units_train if part == "train" else units_val)[r["unit"]],
             "poveda": r["unit"] == POVEDA, "species": r["species"], "y": r["y"], "date": r["date"] or "",
             "hour": r["hour"], "lat": r1(r["lat"]), "lon": r1(r["lon"]), "tier": r["tier"], "round": r["round"],
             "signals": sorted(r["signals"]), "text_agrees": r["text_agrees"]}
        if part == "val":
            k = r["recording_id"]
            d.update({"v3": v3T[k], "B1": refs["B1"][k], "B2": refs["B2"][k]})
        pop.append(d)
json.dump(pop, open(WORK / "pop.json", "w"))

# ---------- step 1 counts ----------
counts = {}


def tally(name, rows):
    """rows: dicts with temp (bool), date, time (bool), coords (bool)."""
    c = Counter()
    for r in rows:
        c["n"] += 1
        c["a_typed_temp"] += r["temp"]
        dc = r["date"] and r["coords"]
        c["b_date_time_coords"] += bool(dc and r["time"])
        c["c_date_coords_no_time"] += bool(dc and not r["time"])
        c["typed_temp_and_b"] += bool(r["temp"] and dc and r["time"])
        c["typed_temp_and_c"] += bool(r["temp"] and dc and not r["time"])
        c["no_date_or_coords"] += bool(not dc)
    counts[name] = dict(c)


for part, rows in (("train", train), ("val", val)):
    tally(f"xeno-canto fold-1 scorer {part}", [
        {"temp": r["y"] is not None, "date": full_date(r["date"]), "time": r["hour"] is not None,
         "coords": r["lat"] is not None and r["lon"] is not None} for r in rows])

# whole fold-1 split (train and val rows; test rows not read)
split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(REPO / "data/splits/exp1_fold1.csv"))}
recs = {r["recording_id"]: r for r in csv.DictReader(open(REPO / "data/records.csv")) if split.get(r["recording_id"]) in ("train", "val")}
for part in ("train", "val"):
    tally(f"xeno-canto fold-1 split rows {part}", [
        {"temp": has(r["temperature_c"]), "date": full_date(r["date"]), "time": tl.hour(r["time"]) is not None,
         "coords": has(r["lat"]) and has(r["lon"])} for k, r in recs.items() if split[k] == part])

# ECO-train (ECO-test rows are not read)
eco = [r for r in csv.DictReader(open(REPO / "data/.cache/eco/records.csv")) if r["eco_part"] == "train"]
tally("ECOSoundSet train", [{"temp": has(r["air_c"]) or has(r["temperature_c"]), "date": full_date(r["date"]),
                              "time": False, "coords": has(r["lat"]) and has(r["lon"])} for r in eco])
counts["ECOSoundSet train"]["note"] = "no time column; air_c counted as typed temperature"
counts["ECOSoundSet train"]["air_c"] = sum(has(r["air_c"]) for r in eco)
counts["ECOSoundSet train"]["substrate_c_only"] = sum(has(r["substrate_c"]) and not has(r["air_c"]) for r in eco)

# expanded-set additions (as trained on by xd_N1: the v3 caches), joined to the raw metadata
sel = {r["recording_id"]: r for r in csv.DictReader(open(REPO / "experiments/expand_data/selection.csv"))}
inat_raw = {r["recording_id"]: r for r in csv.DictReader(open(REPO / "data/.cache/inat/records.csv"))}
ba_raw = {r["recording_id"]: r for r in csv.DictReader(open(REPO / "data/.cache/bioacoustica/records.csv"))}
xc_raw = {r["recording_id"]: r for r in csv.DictReader(open(REPO / "data/.cache/expand/xc/records.csv"))}


def inat_time(t):
    return tl.hour((t or "").split("+")[0].split("-")[0]) is not None


for src, path, raw, kind in (
        ("iNaturalist", "data/.cache/expand/inat/v3/records.csv", inat_raw, "inat"),
        ("BioAcoustica", "data/.cache/expand/bioacoustica/v3/records.csv", ba_raw, "ba"),
        ("xeno-canto subset", "data/.cache/expand/xc/v3/records.csv", xc_raw, "xc")):
    by = defaultdict(list)
    for r in csv.DictReader(open(REPO / path)):
        k = r["recording_id"]
        m = raw.get(k, {})
        s = sel.get(k, {})
        if kind == "inat":
            temp = has(s.get("temp_parsed")) and s.get("temp_parsed") not in ("0", "False") and (has(s.get("temp_mean_c")) or has(s.get("temp_start_c")))
            t = inat_time(m.get("time"))
        elif kind == "ba":
            temp = has(r.get("temperature_c")) or has(m.get("temperature_start"))
            t = tl.hour(m.get("time") if ":" in (m.get("time") or "") else (m.get("time", "")[:2] + ":" + m.get("time", "")[2:] if len(m.get("time") or "") == 4 else "")) is not None
        else:
            temp = has(r.get("temperature_c")) or has(m.get("temperature_c"))
            t = tl.hour(m.get("time")) is not None
        by[r["part"]].append({"temp": temp, "date": full_date(m.get("date", "")), "time": t,
                              "coords": has(m.get("lat")) and has(m.get("lon"))})
    for part, rows in by.items():
        tally(f"{src} ({part} part, expanded cache)", rows)

# later caches (not in the 17,576)
for src, path, rawp in (("iNaturalist late", "data/.cache/expand/inat_late/v4/records.csv", "data/.cache/inat_late/records.csv"),
                        ("GBIF media", "data/.cache/expand/gbif_media/v4/records.csv", "data/.cache/gbif_media/records.csv"),
                        ("xeno-canto late", "data/.cache/expand/xc/v4_late/records.csv", "data/.cache/expand/xc/records.csv")):
    raw = {r["recording_id"]: r for r in csv.DictReader(open(REPO / rawp))}
    by = defaultdict(list)
    for r in csv.DictReader(open(REPO / path)):
        m = raw.get(r["recording_id"], {})
        tt = m.get("time", "")
        by[r.get("part", "?")].append({"temp": has(r.get("temperature_c")) or has(m.get("temperature_c")),
                                       "date": full_date(m.get("date", "")),
                                       "time": tl.hour(tt.split("+")[0]) is not None,
                                       "coords": has(m.get("lat")) and has(m.get("lon"))})
    for part, rows in by.items():
        tally(f"{src} ({part} part, later cache, not in the 17,576)", rows)

# recordist units, recordings and species with a date, a clock time and coordinates in the additions
units = {}
for src, path, raw in (("iNaturalist train", "data/.cache/expand/inat/v3/records.csv", inat_raw),
                       ("iNaturalist dev", "data/.cache/expand/inat/v3/records.csv", inat_raw),
                       ("xeno-canto subset", "data/.cache/expand/xc/v3/records.csv", xc_raw),
                       ("BioAcoustica", "data/.cache/expand/bioacoustica/v3/records.csv", ba_raw)):
    want = "dev" if src.endswith("dev") else "train"
    u, sp, n = set(), set(), 0
    for r in csv.DictReader(open(REPO / path)):
        if r["part"] != want:
            continue
        m = raw.get(r["recording_id"], {})
        t = m.get("time") or ""
        if len(t) == 4 and t.isdigit():
            t = t[:2] + ":" + t[2:]
        if full_date(m.get("date", "")) and tl.hour(t) is not None and has(m.get("lat")) and has(m.get("lon")):
            u.add(r["unit"])
            sp.add(r["species"])
            n += 1
    units[src] = {"recordings": n, "units": len(u), "species": len(sp)}
counts["_units_with_date_time_coords"] = units
json.dump(counts, open(WORK / "counts.json", "w"), indent=1)
print("pop", len(pop), "train units", len(units_train), "val units", len(units_val))
