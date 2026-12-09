"""Survey of audio that could be added to the naming and temperature training sets.

Metadata only: no audio is fetched. Subcommands:

    uv run --offline python data/source_survey.py pool     # Part 1: rows of data/records.csv not in the split
    uv run --offline python data/source_survey.py gbif         # Part 2: GBIF sound datasets (pulls metadata pages)
    uv run --offline python data/source_survey.py gbifdetail   # Part 2: the same pages by format, licence, new names
    uv run --offline python data/source_survey.py inat         # Part 2: iNaturalist counts per species (its API)
    uv run --offline python data/source_survey.py insectset    # Part 2: InsectSet459 and InsectSet66 annotation files
    uv run --offline python data/source_survey.py ecoonline    # Part 2: ECOSoundSet's list of recordings elsewhere
    uv run --offline python data/source_survey.py xcgap        # Part 2: what the GBIF copy of xeno-canto lacks
    uv run --offline python data/source_survey.py bioacoustica # Part 2: BioAcoustica tables
    uv run --offline python data/source_survey.py write        # merge all into experiments/sourcing/results.json

insectset, ecoonline, xcgap and bioacoustica read metadata files that were fetched by hand into
data/.cache/sourcing/ (the URLs are in experiments/sourcing/README.md).

Reads data/records.csv (never temperature_c of a val or test row: the only temperature use is "is the field
blank" on rows outside the split), data/splits/exp1_fold1.csv, data/decoded.csv, data/altered_recordings.csv,
data/flag_overrides.csv and data/.cache/eco/records.csv. Writes experiments/sourcing/ and data/.cache/sourcing/.
"""
import csv
import io
import json
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import create_splits as cs  # noqa: E402

OUT = REPO / "experiments" / "sourcing"
CACHE = HERE / ".cache" / "sourcing"
UA = "orthoptera-audio-survey/0.1 (metadata counts only)"
POVEDA = "Poveda"            # model/train_flagship.py: every credit holding this name is one recordist
MIN_DURATION_S = 6
MAX_S = 60
XC_DATASET = "ecce3417-d4fd-4fab-9009-09ad3f3f62b3"
INAT_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
ORTHOPTERA_KEY = 1458        # GBIF backbone key of order Orthoptera
GBIF = "https://api.gbif.org/v1"
INAT = "https://api.inaturalist.org/v1"
INAT_ORTHOPTERA = 47651


def unit(person):
    """model/train_flagship.py `recordist`."""
    return POVEDA if POVEDA in person else person


def surname(name):
    import unicodedata
    t = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKD", name.translate(cs.SPELL))
                   .encode("ascii", "ignore").decode().lower())
    return t[-1] if len(t) >= 2 else None


def get_json(url, tries=5, timeout=90):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(3 * (i + 1))


def cached(name, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if p.exists():
        return json.loads(p.read_text())
    d = get_json(url)
    p.write_text(json.dumps(d))
    time.sleep(0.4)
    return d


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ----------------------------------------------------------------------------- Part 1

def load_state():
    rows = list(csv.DictReader(open(HERE / "records.csv", newline="", encoding="utf-8")))
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(HERE / "splits" / "exp1_fold1.csv"))}
    log = io.StringIO()
    with redirect_stdout(log):
        person = cs.people(sorted({r["recordist"] for r in rows}))
    for r in rows:
        r["person"] = person[r["recordist"]]
        r["unit"] = unit(r["person"])
        r["split"] = split.get(r["recording_id"], "")
    return rows, split, log.getvalue()


def pool():
    rows, split, people_log = load_state()
    by_id = {r["recording_id"]: r for r in rows}
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / "one_person_groups.txt").write_text(people_log)

    in_split = [r for r in rows if r["split"]]
    train = [r for r in in_split if r["split"] == "train"]
    held = [r for r in in_split if r["split"] in ("val", "test")]
    train_sp = {r["species"] for r in train}
    val_sp = {r["species"] for r in in_split if r["split"] == "val"}
    held_units = {r["unit"] for r in held}
    held_surnames = {s for r in held for p in cs.JOINT.split(r["recordist"]) if (s := surname(p))}
    eco_test = set()
    eco_path = HERE / ".cache" / "eco" / "records.csv"
    if eco_path.exists():
        for r in csv.DictReader(open(eco_path, newline="", encoding="utf-8")):
            if r["eco_part"] == "test":
                eco_test.add(cs.name_key(r["recordist"]))

    altered = {r["recording_id"] for r in csv.DictReader(open(HERE / "altered_recordings.csv", encoding="utf-8"))}
    override_excl = {r["recording_id"] for r in csv.DictReader(open(HERE / "flag_overrides.csv"))
                     if r["action"] == "exclude"}

    # decoded.csv statistics, used for the native rate and the bytes a 60 s stream costs
    dec = {d["recording_id"]: d for d in csv.DictReader(open(HERE / "decoded.csv"))}
    by_pd, by_p = defaultdict(list), defaultdict(list)
    for k, d in dec.items():
        r = by_id[k]
        if d["input_kbps"]:
            v = (int(d["native_sr"]), float(d["input_kbps"]))
            by_pd[(r["unit"], r["recording_device"].strip().lower())].append(v)
            by_p[r["unit"]].append(v)
    all_kbps = [float(d["input_kbps"]) for d in dec.values() if d["input_kbps"]]
    glob_kbps = statistics.mean(all_kbps)

    def guess(r):
        """(likely native rate or None, kbps, basis) from the same person's decoded recordings."""
        v = by_pd.get((r["unit"], r["recording_device"].strip().lower()))
        basis = "same recordist and device"
        if not v:
            v, basis = by_p.get(r["unit"]), "same recordist"
        if not v:
            return None, glob_kbps, "none (global mean bitrate)"
        return Counter(x[0] for x in v).most_common(1)[0][0], statistics.mean(x[1] for x in v), basis

    # ---- the funnel
    outside = [r for r in rows if not r["split"]]
    steps = []

    def step(name, keep, pool_rows):
        kept = [r for r in pool_rows if keep(r)]
        steps.append({"step": name, "removed": len(pool_rows) - len(kept), "left": len(kept)})
        return kept

    c = outside
    steps.append({"step": "rows of records.csv not in exp1_fold1.csv", "removed": 0, "left": len(c)})
    c = step("species named (not blank)", lambda r: r["species"] and r["species"] != "Animalia", c)
    with_species = c
    c = step("not a time-expanded suspect, not in altered_recordings.csv, not an exclude override",
             lambda r: r["time_expanded_suspect"] != "True" and r["recording_id"] not in altered
             and r["recording_id"] not in override_excl, c)
    c = step(f"duration at least {MIN_DURATION_S} s and an audio link",
             lambda r: r["audio_url"] and r["duration_s"] and int(r["duration_s"]) >= MIN_DURATION_S, c)
    c = step("recordist not in fold-1 val or test (person grouping of create_splits.people, Poveda as one)",
             lambda r: r["unit"] not in held_units, c)

    # leak groups with val and test: run the split code's own grouping on the union
    union = [r for r in in_split if r["split"] != "dropped"] + c
    log = io.StringIO()
    with redirect_stdout(log):
        groups = cs.leak_groups(union)
    held_groups = {groups[r["recording_id"]] for r in held}
    c = step("not in a leak group with a val or test recording (same date within 5 km, same-individual links)",
             lambda r: groups[r["recording_id"]] not in held_groups, c)
    clean_all = c                      # every species, wav and mp3
    # the same funnel for the rows of the 203 train species only
    o = [r for r in outside if r["species"] in train_sp]
    f203 = [{"step": "rows outside the split, species in fold-1 train", "left": len(o)}]
    for name, keep in (
            ("not time-expanded, altered or excluded", lambda r: r["time_expanded_suspect"] != "True"
             and r["recording_id"] not in altered and r["recording_id"] not in override_excl),
            (f"at least {MIN_DURATION_S} s", lambda r: int(r["duration_s"]) >= MIN_DURATION_S),
            ("recordist not in val or test", lambda r: r["unit"] not in held_units),
            ("no leak group with val or test", lambda r: groups[r["recording_id"]] not in held_groups),
            ("wav", lambda r: r["audio_format"] != "audio/mpeg")):
        o = [r for r in o if keep(r)]
        f203.append({"step": name, "left": len(o)})
    o = [r for r in outside if r["species"] in train_sp]
    short = [r for r in o if int(r["duration_s"]) < MIN_DURATION_S]
    removed_people = Counter(r["unit"] for r in o if r["unit"] in held_units).most_common(10)
    wav = [r for r in clean_all if r["audio_format"] != "audio/mpeg"]
    mp3 = [r for r in clean_all if r["audio_format"] == "audio/mpeg"]
    steps.append({"step": "wav (mp3 reported apart)", "removed": len(mp3), "left": len(wav)})

    def describe(species_set, label):
        tr = defaultdict(list)
        for r in train:
            tr[r["species"]].append(r)
        add, addm = defaultdict(list), defaultdict(list)
        for r in wav:
            if r["species"] in species_set:
                add[r["species"]].append(r)
        for r in mp3:
            if r["species"] in species_set:
                addm[r["species"]].append(r)
        table = []
        for s in sorted(species_set):
            now_u = {r["unit"] for r in tr[s]}
            add_u = {r["unit"] for r in add[s]}
            g = [guess(r) for r in add[s]]
            rates = Counter(x[0] for x in g if x[0])
            table.append({
                "species": s, "family": (tr[s] or add[s] or [{"family": ""}])[0]["family"],
                "train_recordings": len(tr[s]), "train_recordists": len(now_u),
                "addable_wav": len(add[s]), "addable_recordists": len(add_u),
                "new_recordists": len(add_u - now_u),
                "addable_from_new_recordists": sum(r["unit"] not in now_u for r in add[s]),
                "recordists_after": len(now_u | add_u),
                "addable_mp3": len(addm[s]),
                "new_recordists_mp3_only": len({r["unit"] for r in addm[s]} - now_u - add_u),
                "addable_no_temperature": sum(r["temperature_c"] == "" for r in add[s]),
                "addable_weather_service": sum(r["weather_service_temp"] == "True" for r in add[s]),
                "addable_cc_by_nc": sum("-nc" in r["license"] for r in add[s]),
                "likely_native_rates": "; ".join(f"{k} Hz x{v}" for k, v in rates.most_common(4)),
                "native_rate_unknown": sum(x[0] is None for x in g),
                "in_val_species": s in val_sp,
            })
        write_csv(OUT / f"pool_{label}_species.csv", list(table[0]), [list(t.values()) for t in table])

        def total(sub, name):
            return {"subset": name, "species": len(sub),
                    "species_with_additions": sum(t["addable_wav"] > 0 for t in sub),
                    "species_gaining_new_recordist": sum(t["new_recordists"] > 0 for t in sub),
                    "species_gaining_2plus_new_recordists": sum(t["new_recordists"] >= 2 for t in sub),
                    "train_recordings": sum(t["train_recordings"] for t in sub),
                    "addable_wav": sum(t["addable_wav"] for t in sub),
                    "addable_from_new_recordists": sum(t["addable_from_new_recordists"] for t in sub),
                    "new_species_recordist_pairs": sum(t["new_recordists"] for t in sub),
                    "addable_mp3": sum(t["addable_mp3"] for t in sub),
                    "median_train_recordists_now": statistics.median(t["train_recordists"] for t in sub) if sub else 0,
                    "median_recordists_after": statistics.median(t["recordists_after"] for t in sub) if sub else 0}
        subsets = [total(table, "all"),
                   total([t for t in table if t["train_recordings"] < 20], "under 20 train recordings"),
                   total([t for t in table if t["train_recordings"] < 50], "under 50 train recordings"),
                   total([t for t in table if t["train_recordings"] >= 100], "100 or more train recordings"),
                   total([t for t in table if t["train_recordists"] <= 2], "1 or 2 train recordists"),
                   total([t for t in table if t["train_recordists"] <= 4], "4 or fewer train recordists")]
        write_csv(OUT / f"pool_{label}_totals.csv", list(subsets[0]), [list(t.values()) for t in subsets])
        return table, subsets

    t_train, s_train = describe(train_sp, "train203")
    t_val, s_val = describe(val_sp, "val92")

    addable = [r for r in wav if r["species"] in train_sp]
    addable_mp3 = [r for r in mp3 if r["species"] in train_sp]
    write_csv(OUT / "pool_addable_ids.csv",
              ["recording_id", "species", "recordist", "person", "audio_format", "duration_s", "license",
               "has_temperature", "weather_service_temp", "in_val_species"],
              [[r["recording_id"], r["species"], r["recordist"], r["unit"], r["audio_format"], r["duration_s"],
                r["license"], r["temperature_c"] != "", r["weather_service_temp"], r["species"] in val_sp]
               for r in sorted(addable + addable_mp3, key=lambda r: cs.xc_number(r["recording_id"]))])

    # ---- size and time of a 60 s stream per recording, from decoded.csv
    def size(pool_rows):
        gb, basis, rates = 0.0, Counter(), Counter()
        secs = 0
        for r in pool_rows:
            sr, kbps, b = guess(r)
            s = min(int(r["duration_s"]), MAX_S)
            secs += s
            gb += kbps * s / 8 / 1e6
            basis[b] += 1
            rates[sr or "unknown"] += 1
        return {"recordings": len(pool_rows), "seconds_streamed": secs, "gb_streamed": round(gb, 1),
                "bitrate_basis": dict(basis), "likely_native_rate": {str(k): v for k, v in rates.most_common()}}
    ts = sorted(time.mktime(time.strptime(d["retrieved_utc"], "%Y-%m-%dT%H:%M:%SZ")) for d in dec.values())
    active = sum(b - a for a, b in zip(ts, ts[1:]) if b - a < 300)
    per_hour = (len(ts) - 1) / (active / 3600)
    dec_gb = sum(float(d["input_kbps"]) * float(d["decoded_s"]) / 8 / 1e6 for d in dec.values() if d["input_kbps"])
    est = size(addable)
    est["hours_at_past_rate"] = round(len(addable) / per_hour, 1)
    est_mp3 = size(addable_mp3)
    # the bitrates in decoded.csv are wav only; an mp3 stream is at most 320 kbps
    est_mp3["gb_streamed"] = round(est_mp3["seconds_streamed"] * 320 / 8 / 1e6, 2)
    est_mp3["bitrate_basis"] = "320 kbps upper bound"
    past = {"recordings": len(dec), "gb_streamed": round(dec_gb, 1), "recordings_per_hour": round(per_hour),
            "mean_decoded_s": round(statistics.mean(float(d["decoded_s"]) for d in dec.values()), 1),
            "native_rates": dict(Counter(d["native_sr"] for d in dec.values()).most_common(8)),
            "under_44k": sum(int(d["native_sr"]) < 44100 for d in dec.values())}

    # ---- wider controls reported next to the main rule
    eco_hit = [r for r in addable if any(cs.name_key(p) in eco_test
                                         for p in [r["recordist"]] + cs.JOINT.split(r["recordist"]))]
    sur_hit = [r for r in addable if any(surname(p) in held_surnames for p in cs.JOINT.split(r["recordist"]))]
    never_trained = {r["unit"] for r in addable} - {r["unit"] for r in train}
    other_folds = defaultdict(set)
    for f in range(2, 6):
        for x in csv.DictReader(open(HERE / "splits" / f"exp1_fold{f}.csv")):
            if x["split"] in ("val", "test") and x["recording_id"] in by_id:
                other_folds[f].add(by_id[x["recording_id"]]["unit"])
    fold_clean = {f"fold{f}": sum(r["unit"] not in u for r in addable) for f, u in other_folds.items()}

    # ---- species outside the 203 that naming could take on without the temperature rule
    cand = defaultdict(list)
    for r in clean_all:
        if r["species"] not in train_sp and r["audio_format"] != "audio/mpeg":
            cand[r["species"]].append(r)
    new_sp = []
    for s, v in cand.items():
        new_sp.append({"species": s, "family": v[0]["family"], "recordings": len(v),
                       "recordists": len({r["unit"] for r in v}),
                       "with_temperature": sum(r["temperature_c"] != "" and r["weather_service_temp"] != "True"
                                               for r in v),
                       "countries": len({r["country"] for r in v})})
    new_sp.sort(key=lambda t: -t["recordings"])
    write_csv(OUT / "pool_new_species.csv", list(new_sp[0]), [list(t.values()) for t in new_sp])
    bars = {}
    for n, k in ((10, 3), (20, 3), (20, 5), (50, 5), (100, 5)):
        hit = [t for t in new_sp if t["recordings"] >= n and t["recordists"] >= k]
        bars[f"{n}_recordings_{k}_recordists"] = {"species": len(hit), "recordings": sum(t["recordings"] for t in hit)}

    # the same bars with every recordist counted (val and test people too): what xeno-canto holds, not what
    # fold-1 training may use
    anyone = defaultdict(list)
    for r in with_species:
        if (r["species"] not in train_sp and r["audio_format"] != "audio/mpeg" and r["time_expanded_suspect"] != "True"
                and r["recording_id"] not in altered and int(r["duration_s"]) >= MIN_DURATION_S):
            anyone[r["species"]].append(r)
    bars_anyone = {}
    for n, k in ((10, 3), (20, 3), (20, 5), (50, 5)):
        hit = [v for v in anyone.values() if len(v) >= n and len({r["unit"] for r in v}) >= k]
        bars_anyone[f"{n}_recordings_{k}_recordists"] = {"species": len(hit), "recordings": sum(len(v) for v in hit)}
    examples = [(t["species"], t["recordings"], t["recordists"]) for t in new_sp
                if t["recordings"] >= 20 and t["recordists"] >= 3]

    res = {
        "fold1": {"train": len(train), "val": sum(r["split"] == "val" for r in in_split),
                  "test": sum(r["split"] == "test" for r in in_split),
                  "dropped": sum(r["split"] == "dropped" for r in in_split),
                  "train_species": len(train_sp), "val_species": len(val_sp),
                  "train_recordists": len({r["unit"] for r in train}), "held_recordists": len(held_units)},
        "funnel": steps,
        "funnel_train_species": f203,
        "train_species_rows_under_6s": {"rows": len(short),
                                        "by_recordist": Counter(r["unit"] for r in short).most_common(5),
                                        "by_seconds": dict(sorted(Counter(int(r["duration_s"]) for r in short).items()))},
        "train_species_rows_by_held_recordists": removed_people,
        "unnamed_rows_outside_split": len(outside) - len(with_species),
        "train203": {"totals": s_train,
                     "addable_recordists": len({r["unit"] for r in addable}),
                     "addable_recordists_not_in_train_at_all": len(never_trained),
                     "addable_by_licence": dict(Counter(r["license"].split("/licenses/")[-1].strip("/")
                                                        for r in addable).most_common()),
                     "addable_without_temperature": sum(r["temperature_c"] == "" for r in addable),
                     "addable_weather_service_temperature": sum(r["weather_service_temp"] == "True" for r in addable),
                     "addable_recordist_temperature_but_species_or_row_rule_failed":
                         sum(r["temperature_c"] != "" and r["weather_service_temp"] != "True" for r in addable),
                     "top_recordists": Counter(r["unit"] for r in addable).most_common(12)},
        "val92": {"totals": s_val},
        "mp3_option": {"addable_mp3_train_species": len(addable_mp3),
                       "recordists": len({r["unit"] for r in addable_mp3}),
                       "recordists_new_to_train": len({r["unit"] for r in addable_mp3} - {r["unit"] for r in train}),
                       "size": est_mp3},
        "download_estimate": est, "past_pipeline": past,
        "wider_controls": {
            "addable_by_eco_test_recordist": len(eco_hit),
            "addable_sharing_a_surname_with_a_held_recordist": len(sur_hit),
            "surnames_hit": Counter(r["recordist"] for r in sur_hit).most_common(15),
            "addable_also_clean_for_other_fold": fold_clean},
        "new_species_outside_203": {"species_with_any_clean_wav": len(new_sp), "bars": bars,
                                    "bars_counting_val_and_test_recordists_too": bars_anyone,
                                    "species_at_20_recordings_3_recordists": examples},
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "part1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- Part 2: GBIF

def facet(params, field, limit=1000):
    q = urllib.parse.urlencode({**params, "limit": 0, "facet": field, "facetLimit": limit}, doseq=True)
    d = get_json(f"{GBIF}/occurrence/search?{q}")
    return d["count"], {c["name"]: c["count"] for c in d["facets"][0]["counts"]}


KEEP = ("key", "datasetKey", "species", "speciesKey", "genus", "family", "recordedBy", "eventDate", "year",
        "decimalLatitude", "decimalLongitude", "countryCode", "license", "catalogNumber", "occurrenceID",
        "references", "basisOfRecord", "dynamicProperties", "identifiedBy", "rightsHolder", "institutionCode",
        "collectionCode", "fieldNotes", "occurrenceRemarks", "behavior", "lifeStage", "sex")


def pull_dataset(key, count):
    """Every Orthoptera sound occurrence of one GBIF dataset, trimmed, cached per page. Deep offsets are slow
    on GBIF, so a dataset over 9,000 records is read year by year (and its records with no year apart)."""
    d = CACHE / "gbif_occ"
    d.mkdir(parents=True, exist_ok=True)
    base = {"orderKey": ORTHOPTERA_KEY, "mediaType": "Sound", "datasetKey": key}
    parts = [("", {}, count)]
    if count > 9000:
        _, years = facet(base, "year", 300)
        parts = [(f"_y{y}", {"year": y}, c) for y, c in sorted(years.items())]
        if sum(years.values()) < count:
            raise RuntimeError(f"{key}: {count - sum(years.values())} records carry no year")
    out = []
    for tag, extra, n in parts:
        for off in range(0, n, 300):
            p = d / f"{key}{tag}_{off}.json"
            if p.exists():
                out.extend(json.loads(p.read_text()))
                continue
            q = urllib.parse.urlencode({**base, **extra, "limit": 300, "offset": off})
            page = get_json(f"{GBIF}/occurrence/search?{q}")["results"]
            rows = []
            for x in page:
                r = {k: x.get(k) for k in KEEP if x.get(k) not in (None, "")}
                r["media"] = [{k: m.get(k) for k in ("type", "format", "identifier", "license", "rightsHolder",
                                                     "creator", "description", "references") if m.get(k)}
                              for m in x.get("media", []) if m.get("type") == "Sound"]
                rows.append(r)
            p.write_text(json.dumps(rows))
            out.extend(rows)
            time.sleep(0.5)
    seen = {}
    for r in out:
        seen[r["key"]] = r
    return list(seen.values())


def name_keys(name):
    return {cs.name_key(p) for p in [name] + cs.JOINT.split(name) if p.strip()}


def held_people():
    """Name keys of fold-1 val and test recordists and of every recordist in records.csv, plus the train
    counts per species."""
    rows, split, _ = load_state()
    held = [r for r in rows if r["split"] in ("val", "test")]
    hk = set().union(*(name_keys(r["recordist"]) for r in held))
    hs = {s for r in held for p in cs.JOINT.split(r["recordist"]) if (s := surname(p))}
    ak = set().union(*(name_keys(r["recordist"]) for r in rows))
    asur = {s for r in rows for p in cs.JOINT.split(r["recordist"]) if (s := surname(p))}
    tr = Counter(r["species"] for r in rows if r["split"] == "train")
    tru = defaultdict(set)
    for r in rows:
        if r["split"] == "train":
            tru[r["species"]].add(r["unit"])
    va = {r["species"] for r in rows if r["split"] == "val"}
    return hk, hs, ak, asur, tr, tru, va


def short_lic(s):
    return (s or "none").replace("http://creativecommons.org/", "").replace("https://creativecommons.org/", "")


def gbif():
    CACHE.mkdir(parents=True, exist_ok=True)
    hk, hs, ak, asur, tr, tru, va = held_people()
    base = {"orderKey": ORTHOPTERA_KEY, "mediaType": "Sound"}
    n, ds = facet(base, "datasetKey")
    xc_now = get_json(f"{GBIF}/occurrence/search?datasetKey={XC_DATASET}&limit=0")["count"]
    xc_meta = get_json(f"{GBIF}/dataset/{XC_DATASET}")
    res = {"orthoptera_sound_occurrences": n,
           "xeno_canto": {"gbif_count_now": xc_now, "gbif_orthoptera_sound_now": ds.get(XC_DATASET),
                          "records_csv": sum(1 for _ in csv.DictReader(open(HERE / "records.csv", encoding="utf-8"))),
                          "gbif_modified": xc_meta.get("modified"), "gbif_pubDate": xc_meta.get("pubDate"),
                          "gbif_dataset_licence": xc_meta.get("license"), "doi": xc_meta.get("doi")}}
    table, per_sp = [], []
    for key, c in sorted(ds.items(), key=lambda kv: -kv[1]):
        meta = cached(f"gbif_dataset_{key}.json", f"{GBIF}/dataset/{key}")
        org = cached(f"gbif_org_{meta.get('publishingOrganizationKey')}.json",
                     f"{GBIF}/organization/{meta.get('publishingOrganizationKey')}")
        row = {"datasetKey": key, "title": meta.get("title", ""), "publisher": org.get("title", ""),
               "sound_occurrences": c, "doi": meta.get("doi", "")}
        if key != XC_DATASET:
            occ = pull_dataset(key, c)
            named = [x for x in occ if x.get("species")]
            sp = Counter(x["species"] for x in named)
            people_sp = defaultdict(set)
            for x in named:
                people_sp[x["species"]].add((x.get("recordedBy") or "").strip().lower())
            fmt = Counter(m.get("format", "?") for x in occ for m in x["media"])
            mlic = Counter(short_lic(m.get("license")) for x in occ for m in x["media"])
            host = Counter(urllib.parse.urlparse(m.get("identifier", "")).netloc for x in occ for m in x["media"])
            row.update({
                "species": len(sp), "recordists": len({(x.get("recordedBy") or "").lower() for x in occ}),
                "train_species_covered": sum(s in tr for s in sp),
                "val_species_covered": sum(s in va for s in sp),
                "records_on_train_species": sum(c2 for s, c2 in sp.items() if s in tr),
                "records_on_val_species": sum(c2 for s, c2 in sp.items() if s in va),
                "records_on_species_under_20_train": sum(c2 for s, c2 in sp.items() if s in tr and tr[s] < 20),
                "records_on_species_under_50_train": sum(c2 for s, c2 in sp.items() if s in tr and tr[s] < 50),
                "records_on_species_1_2_train_recordists":
                    sum(c2 for s, c2 in sp.items() if s in tr and len(tru[s]) <= 2),
                "basis": "; ".join(f"{k} {v}" for k, v in Counter(x.get("basisOfRecord") for x in occ).items()),
                "record_licences": "; ".join(f"{k} {v}" for k, v in
                                             Counter(short_lic(x.get("license")) for x in occ).most_common()),
                "media_licences": "; ".join(f"{k} {v}" for k, v in mlic.most_common(8)),
                "media_formats": "; ".join(f"{k} {v}" for k, v in fmt.most_common(8)),
                "media_hosts": "; ".join(f"{k} {v}" for k, v in host.most_common(3)),
                "sound_files": sum(len(x["media"]) for x in occ),
                "records_by_held_recordist_name": sum(bool(name_keys(x.get("recordedBy") or "") & hk) for x in occ),
                "records_by_any_known_recordist_name":
                    sum(bool(name_keys(x.get("recordedBy") or "") & ak) for x in occ),
                "countries": "; ".join(f"{k} {v}" for k, v in
                                       Counter(x.get("countryCode") or "?" for x in occ).most_common(6)),
                "with_dynamicProperties": sum("dynamicProperties" in x for x in occ),
            })
            for s, c2 in sp.items():
                if s in tr:
                    per_sp.append([key, meta.get("title", "")[:60], s, c2, len(people_sp[s]), tr[s],
                                   len(tru[s]), s in va])
        table.append(row)
    cols = sorted({k for t in table for k in t}, key=lambda k: (k not in ("datasetKey", "title", "publisher",
                                                                           "sound_occurrences"), k))
    write_csv(OUT / "gbif_sound_datasets.csv", cols, [[t.get(k, "") for k in cols] for t in table])
    write_csv(OUT / "gbif_sound_per_species.csv",
              ["datasetKey", "dataset", "species", "sound_records", "recordists", "train_recordings",
               "train_recordists", "in_val_species"], sorted(per_sp, key=lambda r: (r[0], -r[3])))
    res["datasets"] = table
    (CACHE / "part2_gbif.json").write_text(json.dumps(res, indent=1))
    for t in table:
        print(json.dumps(t, ensure_ascii=False))
    print(json.dumps(res["xeno_canto"]))


def insectset():
    """InsectSet459 (Zenodo 18554693) and InsectSet66 (Zenodo 8252141) annotation files against our lists."""
    Z = CACHE / "zenodo"
    rows, split, _ = load_state()
    by_id = {r["recording_id"]: r for r in rows}
    hk, hs, ak, asur, tr, tru, va = held_people()
    held_ids = {k for k, v in split.items() if v in ("val", "test")}
    res = {}
    ann = list(csv.DictReader(open(Z / "InsectSet459_annotation.csv", newline="", encoding="utf-8")))
    orth = [a for a in ann if a["group"] == "Orthoptera"]
    for a in orth:
        a["sp"] = a["species_name"].replace("_", " ")
        m = re.search(r"_XC(\d+)", a["file_name"])
        a["xc"] = f"XC{m.group(1)}" if m else ""
        a["src"] = "xeno-canto" if a["xc"] else "iNaturalist" if "_IN" in a["file_name"] else "other"
        a["nc"] = "-nc" in a["license"]
        a["held_name"] = bool(name_keys(a["contributor"]) & hk)
    xc = [a for a in orth if a["src"] == "xeno-canto"]
    inat = [a for a in orth if a["src"] == "iNaturalist"]
    res["insectset459"] = {
        "files": len(ann), "orthoptera_files": len(orth), "orthoptera_species": len({a["sp"] for a in orth}),
        "by_source": dict(Counter(a["src"] for a in orth)),
        "by_extension": dict(Counter(a["file_name"].rsplit(".", 1)[-1] for a in orth)),
        "source_file_extension_inat": dict(Counter(
            urllib.parse.urlparse(a["file"]).path.rsplit(".", 1)[-1].lower() for a in inat).most_common(6)),
        "licences": dict(Counter(short_lic(a["license"]) for a in orth).most_common()),
        "subset": dict(Counter(a["subset"] for a in orth)),
        "with_temperature": sum(a["temperature"] != "" for a in orth),
        "with_temperature_by_source": dict(Counter(a["src"] for a in orth if a["temperature"] != "")),
        "xc_files": len(xc), "xc_in_records_csv": sum(a["xc"] in by_id for a in xc),
        "xc_in_fold1_val_or_test": sum(a["xc"] in held_ids for a in xc),
        "xc_in_fold1_train": sum(split.get(a["xc"]) == "train" for a in xc),
        "xc_not_in_split": sum(a["xc"] in by_id and a["xc"] not in split for a in xc),
        "inat_files": len(inat), "inat_contributors": len({a["contributor"] for a in inat}),
        "inat_on_train_species": sum(a["sp"] in tr for a in inat),
        "inat_on_val_species": sum(a["sp"] in va for a in inat),
        "inat_train_species_covered": len({a["sp"] for a in inat if a["sp"] in tr}),
        "inat_val_species_covered": len({a["sp"] for a in inat if a["sp"] in va}),
        "inat_on_train_species_not_nc": sum(a["sp"] in tr and not a["nc"] for a in inat),
        "inat_on_train_species_contributors": len({a["contributor"] for a in inat if a["sp"] in tr}),
        "inat_contributor_name_matches_held_recordist": sum(a["held_name"] for a in inat),
        "inat_contributor_name_matches_any_xc_recordist": sum(bool(name_keys(a["contributor"]) & ak) for a in inat),
        "inat_on_species_under_20_train": sum(a["sp"] in tr and tr[a["sp"]] < 20 for a in inat),
        "inat_on_species_under_50_train": sum(a["sp"] in tr and tr[a["sp"]] < 50 for a in inat),
        "inat_on_species_1_2_train_recordists": sum(a["sp"] in tr and len(tru[a["sp"]]) <= 2 for a in inat),
        "file_name_pattern": "Genus_species_XC<xeno-canto id>.ext or Genus_species_IN<observation id>_<sound id>.ext",
    }
    per = defaultdict(lambda: [0, set(), 0])
    for a in inat:
        if a["sp"] in tr:
            per[a["sp"]][0] += 1
            per[a["sp"]][1].add(a["contributor"])
            per[a["sp"]][2] += not a["nc"]
    write_csv(OUT / "insectset459_inat_per_species.csv",
              ["species", "inat_files", "inat_contributors", "inat_files_not_nc", "train_recordings",
               "train_recordists", "in_val_species"],
              sorted(([s, v[0], len(v[1]), v[2], tr[s], len(tru[s]), s in va] for s, v in per.items()),
                     key=lambda r: -r[1]))
    res["insectset459"]["inat_species_gaining_3plus_contributors"] = sum(len(v[1]) >= 3 for v in per.values())
    res["insectset459"]["inat_weak_species_gaining_3plus_contributors"] = sum(
        len(v[1]) >= 3 and tr[s] < 50 for s, v in per.items())
    p66 = Z / "InsectSet66_annotation.csv"
    if p66.exists():
        a66 = list(csv.DictReader(open(p66, newline="", encoding="utf-8")))
        res["insectset66"] = {"files": len(a66), "columns": list(a66[0]),
                              "example": a66[0]}
    (CACHE / "part2_insectset.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


LIC_ALL = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"     # licences that allow derived works
LIC_OPEN = "cc0,cc-by,cc-by-sa"                         # the same without the non-commercial ones


def inat_get(name, path, params):
    d = CACHE / "inat"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if p.exists():
        return json.loads(p.read_text())
    out = get_json(f"{INAT}/{path}?{urllib.parse.urlencode(params)}")
    p.write_text(json.dumps(out))
    time.sleep(1.1)
    return out


def inat():
    """iNaturalist research-grade Orthoptera observations with sound: counts per species and observers."""
    hk, hs, ak, asur, tr, tru, va = held_people()
    base = {"taxon_id": INAT_ORTHOPTERA, "sounds": "true", "quality_grade": "research"}
    totals = {}
    for label, extra in (("all_sound_observations", {"quality_grade": "research,needs_id,casual"}),
                         ("research_grade", {}),
                         ("research_grade_cc_derivatives_allowed", {"sound_license": LIC_ALL}),
                         ("research_grade_cc_without_nc", {"sound_license": LIC_OPEN}),
                         ("research_grade_no_derivatives", {"sound_license": "cc-by-nd,cc-by-nc-nd"}),
                         ("needs_id", {"quality_grade": "needs_id"})):
        totals[label] = inat_get(f"total_{label}.json", "observations", {**base, **extra, "per_page": 0})["total_results"]
    totals["research_grade_all_rights_reserved"] = (
        totals["research_grade"] - totals["research_grade_cc_derivatives_allowed"]
        - totals["research_grade_no_derivatives"])
    counts = {}
    for label, lic in (("all", LIC_ALL), ("open", LIC_OPEN)):
        page, got = 1, {}
        while True:
            d = inat_get(f"species_counts_{label}_{page}.json", "observations/species_counts",
                         {**base, "sound_license": lic, "per_page": 500, "page": page, "rank": "species"})
            for x in d["results"]:
                got[x["taxon"]["name"]] = (x["count"], x["taxon"]["id"])
            if page * 500 >= d["total_results"] or not d["results"]:
                break
            page += 1
        counts[label] = got
    allc, openc = counts["all"], counts["open"]
    table = []
    for s in sorted(tr):
        n, tid = allc.get(s, (0, None))
        obs = 0
        if tid:
            obs = inat_get(f"observers_{tid}.json", "observations/observers",
                           {"taxon_id": tid, "sounds": "true", "quality_grade": "research",
                            "sound_license": LIC_ALL, "per_page": 0})["total_results"]
        table.append({"species": s, "inat_licensed": n, "inat_without_nc": openc.get(s, (0, 0))[0],
                      "inat_observers": obs, "train_recordings": tr[s], "train_recordists": len(tru[s]),
                      "in_val_species": s in va})
    write_csv(OUT / "inat_per_species.csv", list(table[0]), [list(t.values()) for t in table])

    def tot(sub):
        return {"species": len(sub), "species_on_inat": sum(t["inat_licensed"] > 0 for t in sub),
                "species_with_10plus": sum(t["inat_licensed"] >= 10 for t in sub),
                "species_with_5plus_observers": sum(t["inat_observers"] >= 5 for t in sub),
                "observations_licensed": sum(t["inat_licensed"] for t in sub),
                "observations_without_nc": sum(t["inat_without_nc"] for t in sub),
                "species_observer_pairs": sum(t["inat_observers"] for t in sub)}
    res = {"totals_orthoptera": totals,
           "species_on_inat_with_licensed_sound": len(allc),
           "species_with_20plus_licensed": sum(c >= 20 for c, _ in allc.values()),
           "species_with_20plus_licensed_not_in_train": sum(c >= 20 and s not in tr for s, (c, _) in allc.items()),
           "name_matching": "exact binomial match between iNaturalist taxon names and the GBIF names in records.csv",
           "train203": tot(table), "val92": tot([t for t in table if t["in_val_species"]]),
           "under_20_train_recordings": tot([t for t in table if t["train_recordings"] < 20]),
           "under_50_train_recordings": tot([t for t in table if t["train_recordings"] < 50]),
           "one_or_two_train_recordists": tot([t for t in table if t["train_recordists"] <= 2]),
           "train_species_absent_from_inat": [t["species"] for t in table if t["inat_licensed"] == 0][:400],
           "top_inat_species_outside_train": sorted(((s, c) for s, (c, _) in allc.items() if s not in tr),
                                                    key=lambda x: -x[1])[:40]}
    (CACHE / "part2_inat.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


def ecoonline():
    """ECOSoundSet's list of recordings on other platforms (online_recordings_metadata.csv, Zenodo 18636037):
    it carries the sample rate, licence and author of each, which GBIF does not."""
    rows, split, _ = load_state()
    by_id = {r["recording_id"]: r for r in rows}
    hk, hs, ak, asur, tr, tru, va = held_people()
    on = list(csv.DictReader(open(CACHE / "zenodo" / "eco_online_recordings_metadata.csv", newline="",
                                  encoding="utf-8-sig")))
    res = {"rows": len(on), "platforms": {}}
    for x in on:
        sp = [s.strip() for s in x["recorded_species"].split(",") if s.strip()]
        x["sp"] = " ".join(sp[0].split()[:2]) if len(sp) == 1 else ""
        x["sr"] = int(x["sampling_rate"]) if x["sampling_rate"] else 0
        x["s"] = int(x["duration_min"] or 0) * 60 + int(x["duration_sec"] or 0)
    for plat in sorted({x["online_platform"] for x in on}):
        v = [x for x in on if x["online_platform"] == plat]
        ours = [x for x in v if x["sp"] in tr]
        ok = [x for x in ours if x["sr"] >= 44100 and x["s"] >= MIN_DURATION_S and "ND" not in x["license"]
              and not (name_keys(x["author_name"]) & hk)]
        per = defaultdict(set)
        for x in ok:
            per[x["sp"]].add(x["author_name"])
        res["platforms"][plat or "(blank)"] = {
            "recordings": len(v), "authors": len({x["author_name"] for x in v}),
            "single_species": sum(bool(x["sp"]) for x in v),
            "on_train_species": len(ours), "train_species_covered": len({x["sp"] for x in ours}),
            "on_val_species": sum(x["sp"] in va for x in v),
            "val_species_covered": len({x["sp"] for x in v if x["sp"] in va}),
            "licences": dict(Counter(x["license"] for x in v).most_common()),
            "sample_rates": dict(Counter(x["sr"] for x in v).most_common(8)),
            "under_44k": sum(0 < x["sr"] < 44100 for x in v),
            "author_matches_held_recordist": sum(bool(name_keys(x["author_name"]) & hk) for x in v),
            "author_matches_any_xc_recordist": sum(bool(name_keys(x["author_name"]) & ak) for x in v),
            "usable_on_train_species": len(ok),
            "usable_note": "single species of the 203, 44.1 kHz or more, 6 s or more, no ND licence, "
                           "author name not a val or test recordist",
            "usable_authors": len({x["author_name"] for x in ok}),
            "usable_without_nc": sum("NC" not in x["license"] for x in ok),
            "usable_species": len(per),
            "usable_species_with_3plus_authors": sum(len(a) >= 3 for a in per.values()),
            "usable_on_species_under_20_train": sum(tr[x["sp"]] < 20 for x in ok),
            "usable_on_species_under_50_train": sum(tr[x["sp"]] < 50 for x in ok),
            "usable_on_species_1_2_train_recordists": sum(len(tru[x["sp"]]) <= 2 for x in ok),
            "usable_hours_first_60s": round(sum(min(x["s"], MAX_S) for x in ok) / 3600, 1),
            "example_link": v[0]["download_link"],
        }
    # native rate of our own xeno-canto pool, where ECOSoundSet lists the same recording
    sr = {}
    for x in on:
        i = eco_xc_id(x["download_link"]) if x["online_platform"] == "Xeno-canto" else ""
        if i and x["sr"]:
            sr[i] = x["sr"]
    ids = [r["recording_id"] for r in csv.DictReader(open(OUT / "pool_addable_ids.csv"))
           if r["audio_format"] != "audio/mpeg"]
    hit = [sr[i] for i in ids if i in sr]
    res["pool_native_rate_from_ecosoundset"] = {
        "addable_wav": len(ids), "listed_with_rate": len(hit),
        "rates": dict(Counter(hit).most_common(10)), "under_44k": sum(h < 44100 for h in hit)}
    (CACHE / "part2_ecoonline.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


def bioacoustica():
    """BioAcoustica (bio.acousti.ca), from the public tables of github.com/BioAcoustica/audioblast_ingest."""
    D = CACHE / "bioacoustica"
    hk, hs, ak, asur, tr, tru, va = held_people()
    all_sp = {r["species"] for r in csv.DictReader(open(HERE / "records.csv", encoding="utf-8"))}
    taxa = {t["taxon"]: t for t in csv.DictReader(open(D / "taxa.txt", encoding="utf-8"))}

    def in_orthoptera(name):
        seen = 0
        while name in taxa and seen < 30:
            if name == "Orthoptera":
                return True
            name, seen = taxa[name]["parent_taxon"], seen + 1
        return name == "Orthoptera"

    def binomial(name):
        t = taxa.get(name)
        if not t or t["Rank"] not in ("Species", "Subspecies"):
            return ""
        u = [t[f"Unit name {i}"] for i in (1, 2, 3, 4) if t[f"Unit name {i}"]]
        if t["Rank"] == "Subspecies":
            u = u[:-1]
        return f"{u[0]} {u[-1]}" if len(u) >= 2 else ""
    rec = [r for r in csv.DictReader(open(D / "recordings.csv", encoding="utf-8")) if in_orthoptera(r["taxon"])]
    temp = defaultdict(dict)
    for d in csv.DictReader(open(D / "details.csv", encoding="utf-8")):
        if d["type"] == "recordings" and d["name"] in ("temperature_start", "temperature_end", "substrate_cage",
                                                       "humidity_start"):
            temp[d["id"]][d["name"]] = d["value"]
    for r in rec:
        r["sp"] = binomial(r["taxon"])
        r["who"] = r["author"] or r["rights_holder"]
        r["held"] = bool((name_keys(r["author"]) | name_keys(r["rights_holder"])) & hk) or \
            any(surname(p) in hs for p in re.split(r"\s*;\s*", r["who"]) if p)
        r["sr"] = int(r["sample_rate"] or 0)
        r["dur"] = float(r["Duration"] or 0)
        try:
            r["t"] = float(temp[r["id"]].get("temperature_start", ""))
        except ValueError:
            r["t"] = None
        r["ok"] = (r["sr"] >= 44100 and r["dur"] >= MIN_DURATION_S and r["type"] == "audio/x-wav"
                   and bool(r["license"]) and not r["held"])
    ours = [r for r in rec if r["sp"] in tr]
    ok = [r for r in ours if r["ok"]]
    labelled = [r for r in rec if r["t"] is not None]
    lab_ok = [r for r in labelled if r["ok"] and r["sp"]]
    per = defaultdict(list)
    for r in lab_ok:
        per[r["sp"]].append(r)
    table = []
    for s, v in per.items():
        ts = [r["t"] for r in v]
        table.append([s, len(v), len({r["who"] for r in v}), min(ts), max(ts), round(max(ts) - min(ts), 1),
                      s in tr, s in va, tr.get(s, 0), len(tru.get(s, ())), s in all_sp])
    write_csv(OUT / "bioacoustica_temperature_per_species.csv",
              ["species", "recordings_with_temperature", "recordists", "min_c", "max_c", "spread_c",
               "in_train_species", "in_val_species", "train_recordings", "train_recordists", "in_records_csv"],
              sorted(table, key=lambda t: -t[1]))
    pern = defaultdict(set)
    for r in ok:
        pern[r["sp"]].add(r["who"])
    write_csv(OUT / "bioacoustica_per_species.csv",
              ["species", "usable", "recordists", "with_temperature", "train_recordings", "train_recordists",
               "in_val_species"],
              sorted(([s, sum(r["sp"] == s for r in ok), len(v), sum(r["sp"] == s and r["t"] is not None for r in ok),
                       tr[s], len(tru[s]), s in va] for s, v in pern.items()), key=lambda t: -t[1]))
    res = {
        "orthoptera_recordings": len(rec), "orthoptera_species": len({r["sp"] for r in rec if r["sp"]}),
        "licences": dict(Counter(short_lic(r["license"]) for r in rec).most_common()),
        "sample_rates": dict(Counter(r["sr"] for r in rec).most_common(8)),
        "formats": dict(Counter(r["type"] for r in rec).most_common()),
        "authors": Counter(r["who"] for r in rec).most_common(12),
        "gb_total": round(sum(int(r["size_raw"] or 0) for r in rec) / 1e9, 1),
        "by_held_recordist_name_or_surname": sum(r["held"] for r in rec),
        "held_names_hit": Counter(r["who"] for r in rec if r["held"]).most_common(8),
        "on_train_species": len(ours), "train_species_covered": len({r["sp"] for r in ours}),
        "on_val_species": sum(r["sp"] in va for r in rec),
        "val_species_covered": len({r["sp"] for r in rec if r["sp"] in va}),
        "usable_on_train_species": len(ok),
        "usable_note": "wav, 44.1 kHz or more, 6 s or more, licence stated, author and rights holder not a val or "
                       "test recordist (name key or surname)",
        "usable_train_species": len(pern), "usable_recordists": len({r["who"] for r in ok}),
        "usable_recordists_top": Counter(r["who"] for r in ok).most_common(8),
        "usable_on_species_under_20_train": sum(tr[r["sp"]] < 20 for r in ok),
        "usable_on_species_under_50_train": sum(tr[r["sp"]] < 50 for r in ok),
        "usable_on_species_1_2_train_recordists": sum(len(tru[r["sp"]]) <= 2 for r in ok),
        "usable_gb": round(sum(int(r["size_raw"] or 0) for r in ok) / 1e9, 1),
        "usable_gb_first_60s": round(sum(int(r["size_raw"] or 0) * min(1, MAX_S / r["dur"]) for r in ok) / 1e9, 1),
        "temperature": {
            "recordings_with_temperature_start": len(labelled),
            "with_temperature_end_too": sum("temperature_end" in temp[r["id"]] for r in labelled),
            "with_cage_or_substrate_note": sum("substrate_cage" in temp[r["id"]] for r in labelled),
            "cage_values": Counter(temp[r["id"]].get("substrate_cage", "")[:40] for r in labelled).most_common(8),
            "usable_with_temperature": len(lab_ok), "usable_species": len(per),
            "usable_recordists": Counter(r["who"] for r in lab_ok).most_common(8),
            "range_c": [min(r["t"] for r in lab_ok), max(r["t"] for r in lab_ok)] if lab_ok else None,
            "on_train_species": sum(r["sp"] in tr for r in lab_ok),
            "train_species": len({r["sp"] for r in lab_ok if r["sp"] in tr}),
            "train_species_with_10plus_and_8c_spread": sum(t[1] >= 10 and t[5] >= 8 and t[6] for t in table),
            "species_outside_train_with_10plus_and_8c_spread": sum(t[1] >= 10 and t[5] >= 8 and not t[6] for t in table),
            "whole_degree_share": round(sum(r["t"] == int(r["t"]) for r in lab_ok) / max(1, len(lab_ok)), 2),
        },
    }
    (CACHE / "part2_bioacoustica.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


LOSSY = ("audio/mpeg", "audio/mp3", "audio/mp4", "audio/x-hx-aac-adts")


def lic_class(s):
    s = (s or "").lower()
    if "-nd" in s or "by-nd" in s:
        return "no derivatives"
    if "nc" in s or "non-commercial" in s:
        return "non-commercial"
    if "creativecommons" in s or s.startswith("cc"):
        return "open"
    return "unclear or none"


def gbifdetail():
    """From the cached GBIF pages: per dataset, what is left on the 203 train species after the name rule, split
    by lossless or lossy file and by licence class; and the temperature notes two archives carry."""
    hk, hs, ak, asur, tr, tru, va = held_people()
    all_sp = {r["species"] for r in csv.DictReader(open(HERE / "records.csv", encoding="utf-8"))}
    occ = defaultdict(list)
    for p in sorted((CACHE / "gbif_occ").glob("*.json")):
        for x in json.loads(p.read_text()):
            occ[p.name[:36]].append(x)
    titles = {t["datasetKey"]: t["title"] for t in json.loads((CACHE / "part2_gbif.json").read_text())["datasets"]}
    res, per_sp = {}, []
    for key, rows in occ.items():
        rows = list({x["key"]: x for x in rows}.values())
        ours = [x for x in rows if x.get("species") in tr and x["media"]]
        for x in ours:
            who = x.get("recordedBy") or ""
            x["held"] = bool(name_keys(who) & hk) or any(surname(p) in hs for p in cs.JOINT.split(who) if p)
            x["known"] = bool(name_keys(who) & ak) or any(surname(p) in asur for p in cs.JOINT.split(who) if p)
            m = x["media"][0]
            x["lossy"] = (m.get("format") or "") in LOSSY
            x["lic"] = lic_class(m.get("license") or x.get("license"))
        clean = [x for x in ours if not x["held"]]
        new = [x for x in clean if not x["known"]]
        sp_people = defaultdict(set)
        for x in new:
            sp_people[x["species"]].add((x.get("recordedBy") or "").lower())
        res[titles.get(key, key)] = {
            "datasetKey": key, "records": len(rows), "on_train_species": len(ours),
            "by_held_recordist_name_or_surname": len(ours) - len(clean),
            "after_name_rule": len(clean),
            "after_name_rule_lossless": sum(not x["lossy"] for x in clean),
            "after_name_rule_by_licence": dict(Counter(x["lic"] for x in clean)),
            "after_name_rule_lossless_by_licence": dict(Counter(x["lic"] for x in clean if not x["lossy"])),
            "by_recordist_names_unknown_to_xeno_canto": len(new),
            "new_recordist_names": len({(x.get("recordedBy") or "").lower() for x in new}),
            "train_species_with_new_recordists": len(sp_people),
            "train_species_gaining_3plus_new_recordists": sum(len(v) >= 3 for v in sp_people.values()),
            "species_under_50_train_gaining_3plus": sum(len(v) >= 3 and tr[s] < 50 for s, v in sp_people.items()),
            "species_1_2_recordists_gaining_3plus": sum(len(v) >= 3 and len(tru[s]) <= 2 for s, v in sp_people.items()),
            "new_on_species_under_20_train": sum(tr[x["species"]] < 20 for x in new),
            "new_on_species_under_50_train": sum(tr[x["species"]] < 50 for x in new),
            "new_on_val_species": sum(x["species"] in va for x in new),
            "new_lossless_derivatives_allowed": sum(not x["lossy"] and x["lic"] in ("open", "non-commercial")
                                                    for x in new),
            "new_lossless_open": sum(not x["lossy"] and x["lic"] == "open" for x in new),
            "new_any_format_derivatives_allowed": sum(x["lic"] in ("open", "non-commercial") for x in new),
        }
        for s, v in sp_people.items():
            n = [x for x in new if x["species"] == s]
            per_sp.append([titles.get(key, key)[:50], s, len(n), len(v), sum(not x["lossy"] for x in n),
                           sum(x["lic"] == "open" for x in n), sum(x["lic"] == "non-commercial" for x in n),
                           tr[s], len(tru[s]), s in va])
    write_csv(OUT / "gbif_new_recordists_per_species.csv",
              ["dataset", "species", "records_by_new_recordist_names", "new_recordist_names", "lossless",
               "open_licence", "non_commercial", "train_recordings", "train_recordists", "in_val_species"],
              sorted(per_sp, key=lambda r: (r[0], -r[2])))

    # ---- temperature notes
    temps = {}
    bor = list({x["key"]: x for x in occ.get("f11db245-3f9f-4fc6-a0cc-12b4124d081b", [])}.values())
    rows_t = []
    for x in bor:
        m = re.search(r"Temperature:\s*(-?[\d.]+)\s*(?:°|�|deg)?\s*([FC])", x.get("fieldNotes", ""))
        if m and x.get("species"):
            v = float(m.group(1))
            # The units in this export are scrambled: 1,248 of 1,260 values marked F lie between 10 and 35,
            # and 141 of 250 marked C lie below 5 (a Celsius value converted once more). Read on that
            # assumption; it needs a check against the BLB catalogue before any use as a label.
            if m.group(2) == "F":
                c = v if v < 50 else (v - 32) / 1.8
            else:
                c = v * 1.8 + 32 if v < 5 else v
            if 0 <= c <= 45:
                rows_t.append((x["species"], round(c, 1), x.get("recordedBy", ""), "captive" in x["fieldNotes"].lower()))
    temps["Borror Lab of Bioacoustics"] = temp_summary(rows_t, tr, all_sp) | {
        "records": len(bor), "files": "mp3 on osuc.osu.edu; the media rights line reads Copyright Borror Lab of "
        "Bioacoustics, Ohio State University 2018 (the GBIF record itself is CC0)",
        "captive_share": round(sum(r[3] for r in rows_t) / max(1, len(rows_t)), 2),
        "units_caveat": "values read as Celsius under an assumption about a unit mix-up in the export",
        "years": dict(Counter(str(x.get("year")) for x in bor).most_common(5))}
    ans = list({x["key"]: x for x in occ.get("20524cf7-66f8-49d2-a274-102e1090e502", [])}.values())
    rows_t, durs = [], []
    for x in ans:
        d = x.get("dynamicProperties", "")
        m = re.search(r"temperatureInFahrenheit\W+(-?[\d.]+)", d)
        u = re.search(r"clipDurationInSeconds\W+([\d.]+)", d)
        if u:
            durs.append(float(u.group(1)))
        if m:
            c = (float(m.group(1)) - 32) / 1.8
            if 0 <= c <= 45:
                rows_t.append((x.get("species") or "", round(c, 1), x.get("recordedBy", ""),
                               float(u.group(1)) if u else 0))
    named = [r for r in rows_t if r[0]]
    temps["Academy of Natural Sciences (Otte tapes)"] = temp_summary(named, tr, all_sp) | {
        "records": len(ans), "with_temperature_any": len(rows_t),
        "with_temperature_and_species": len(named),
        "with_temperature_species_and_6s": sum(r[3] >= MIN_DURATION_S for r in named),
        "clip_seconds_median": statistics.median(durs) if durs else None,
        "clips_6s_or_longer": sum(u >= MIN_DURATION_S for u in durs),
        "files": "mp3 clips on ans-images.ansp.org, CC BY-NC; the temperature is the one spoken on the tape"}
    out = {"per_dataset_on_train_species": res, "temperature_notes": temps}
    (CACHE / "part2_gbifdetail.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def temp_summary(rows_t, tr, all_sp):
    per = defaultdict(list)
    for r in rows_t:
        per[r[0]].append(r[1])
    good = {s: v for s, v in per.items() if len(v) >= 10 and max(v) - min(v) >= 8}
    return {"with_temperature": len(rows_t), "species": len(per),
            "recordists": Counter(r[2] for r in rows_t).most_common(4),
            "range_c": [min(r[1] for r in rows_t), max(r[1] for r in rows_t)] if rows_t else None,
            "species_with_10plus_and_8c_spread": len(good),
            "recordings_in_those_species": sum(len(v) for v in good.values()),
            "of_those_in_train_species": sum(s in tr for s in good),
            "of_those_in_records_csv_species": sum(s in all_sp for s in good),
            "top_species": sorted(((s, len(v), round(max(v) - min(v), 1)) for s, v in per.items()),
                                  key=lambda t: -t[1])[:12]}


def eco_xc_id(link):
    m = re.search(r"xeno-canto\.org/(\d+)", link) or re.search(r"/XC(\d+)[-.]", link)
    return f"XC{m.group(1)}" if m else ""


def xcgap():
    """How complete is the GBIF copy of xeno-canto? ECOSoundSet listed xeno-canto recordings straight from the
    site (species of north-west and central Europe only), so its list shows what the GBIF copy lacks."""
    hk, hs, ak, asur, tr, tru, va = held_people()
    ours = {r["recording_id"] for r in csv.DictReader(open(HERE / "records.csv", encoding="utf-8"))}
    on = [x for x in csv.DictReader(open(CACHE / "zenodo" / "eco_online_recordings_metadata.csv", newline="",
                                         encoding="utf-8-sig")) if x["online_platform"] == "Xeno-canto"]
    for x in on:
        x["xc"] = eco_xc_id(x["download_link"])
        sp = [s.strip() for s in x["recorded_species"].split(",") if s.strip()]
        x["sp"] = " ".join(sp[0].split()[:2]) if len(sp) == 1 else ""
        x["known"] = bool(name_keys(x["author_name"]) & ak)
    miss = [x for x in on if x["xc"] and x["xc"] not in ours]
    new = [x for x in miss if not x["known"] and x["sp"] in tr]
    per = defaultdict(set)
    for x in new:
        per[x["sp"]].add(x["author_name"])
    res = {"eco_listed_xc": len(on), "with_an_id": sum(bool(x["xc"]) for x in on),
           "highest_id_listed": max(int(x["xc"][2:]) for x in on if x["xc"]),
           "in_gbif_copy": sum(x["xc"] in ours for x in on), "not_in_gbif_copy": len(miss),
           "share_missing": round(len(miss) / max(1, sum(bool(x["xc"]) for x in on)), 3),
           "missing_authors": len({x["author_name"] for x in miss}),
           "missing_by_names_already_in_gbif_copy": sum(x["known"] for x in miss),
           "missing_by_new_names": sum(not x["known"] for x in miss),
           "new_names": len({x["author_name"] for x in miss if not x["known"]}),
           "missing_licences": dict(Counter(x["license"] for x in miss).most_common()),
           "new_on_train_species": len(new), "train_species": len(per),
           "train_species_gaining_3plus_new_names": sum(len(v) >= 3 for v in per.values()),
           "new_on_species_under_50_train": sum(tr[x["sp"]] < 50 for x in new),
           "new_on_val_species": sum(x["sp"] in va for x in new),
           "new_licences": dict(Counter(x["license"] for x in new)),
           "top_new_authors": Counter(x["author_name"] for x in new).most_common(6),
           "gbif_statement": "the GBIF dataset description says it is a subset: only recordists who agreed to "
                             "share metadata with GBIF are included"}
    (CACHE / "part2_xc_gap.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


# Part 3: facts for a choice, in the order of expected value. Numbers are filled from the parts in write().
RANKING_NAMING = [
    ("iNaturalist research-grade sound observations", "per-file URLs from the GBIF occurrence list or the iNaturalist API",
     "names differ from xeno-canto (logins), so the name rule is weak: add an audio fingerprint check"),
    ("xeno-canto rows already in data/records.csv (Part 1)", "existing pipeline, no new code",
     "recordist rule and leak groups applied in Part 1; rerun find_duplicates.py after decoding"),
    ("BioAcoustica (NHM tapes of Ragge and Reynolds)", "per-file wav URLs on files.audioblast.org",
     "drop Heller (test recordist); Ingrisch files probably repeat his xeno-canto uploads in train"),
    ("observation.org", "per-file URLs from GBIF", "user ids only; fingerprint check; most files are NC-ND"),
    ("InsectSet459", "three zip archives, 83.7 GB", "drop by file name every XC id in val or test and every held recordist"),
    ("xeno-canto recordings missing from the GBIF copy", "xeno-canto API v3 (key)", "same rules as Part 1"),
    ("DORSA (SysTax and ZFMK)", "media hosts are down", "drop Heller; Ingrisch and Schmidt overlap xeno-canto"),
]
RANKING_TEMPERATURE = [
    ("BioAcoustica (NHM tapes)", "thermometer reading at the start, and for most at the end, of each recording; "
     "caged or free insect noted"),
    ("ECOSoundSet", "already downloaded; air and substrate temperature"),
    ("Borror Lab of Bioacoustics (Walker, Alexander 1954 to 1957)", "temperature per recording, mostly Oecanthus, "
     "60% captive; mp3 only on GBIF and the host does not resolve; units scrambled in the export"),
    ("Field cricket set, Zenodo 20596912", "138 recordings of 48 marked males with temperature to 0.1 C, one species"),
    ("ANSP Otte tapes", "temperature spoken on tape for 2,034 clips; 250 named to species, 37 of them 6 s or longer"),
    ("Orthoptera Species File", "temperature written in the title of 116 of the 202 recordings audioBlast lists"),
    ("xeno-canto pool of Part 1", "weather-service or no temperature: nothing new for the temperature network"),
    ("iNaturalist", "about 150 sound observations carry a temperature field; no use at scale"),
]
BLOCKERS = [
    {"source": "xeno-canto API v3", "blocker": "an API key tied to a personal account",
     "steps": ["open https://xeno-canto.org/account and sign in (or register from that page)",
               "copy the API key shown on the account page",
               "query https://xeno-canto.org/api/3/recordings?query=grp:grasshoppers&key=<key>&page=1 and page "
               "through numPages; compare the ids with data/records.csv"]},
    {"source": "xeno-canto web pages", "blocker": "the site answers scripted requests with a proof-of-work visitor "
     "check (Anubis), so the site's own totals could not be read; file URLs under /sounds/uploaded/ still answer"},
    {"source": "Macaulay Library", "blocker": "account, request ticket and a licence decision by the library",
     "steps": ["sign in with a Cornell Lab account at https://search.macaulaylibrary.org",
               "filter to the taxon and to audio, use Export (10,000 rows per export)",
               "open a ticket at https://support.ebird.org, topic The Macaulay Library (Media Requests), attach the "
               "catalogue numbers, state affiliation and a usage description of up to 500 words",
               "requests over 40,000 assets or over 100 species are usually refused"]},
    {"source": "Borror Lab of Bioacoustics", "blocker": "the mp3 host in GBIF (osuc.osu.edu) does not resolve and the "
     "media line reads Copyright Borror Lab; files and terms need a request through "
     "https://mbd.osu.edu/collections/borror-laboratory-bioacoustics"},
    {"source": "DORSA", "blocker": "SysTax at Ulm is switched off (12,004 wav links do not resolve) and the ZFMK "
     "biocase links return 404; the files need a request to ZFMK (Museum Koenig Bonn)"},
    {"source": "Orthoptera Species File", "blocker": "sounds sit in TaxonWorks; its API needs a project token; "
     "audioBlast lists 202 of about 2,050"},
    {"source": "SINA", "blocker": "orthsoc.org refuses the TLS version of this machine's curl; the 265 wav files listed "
     "in the EOL archive (Zenodo 13312646) answer on ifasgallery.ifas.ufl.edu; per-file temperature not verified"},
    {"source": "Tierstimmenarchiv", "blocker": "suche.tierstimmenarchiv.de timed out; GBIF lists 145 Orthoptera mp3"},
]


def write():
    """Merge the cached parts into experiments/sourcing/results.json and one table per train species."""
    parts = {}
    for name in ("part1", "part2_gbif", "part2_gbifdetail", "part2_inat", "part2_insectset", "part2_ecoonline",
                 "part2_bioacoustica", "part2_xc_gap"):
        p = CACHE / f"{name}.json"
        if p.exists():
            parts[name] = json.loads(p.read_text())
    tf = CACHE / "inat" / "temperature_fields.json"
    if tf.exists():
        parts["part2_inat"]["temperature_fields_orthoptera_sound"] = json.loads(tf.read_text())

    def table(name):
        p = OUT / name
        return list(csv.DictReader(open(p, newline="", encoding="utf-8"))) if p.exists() else []
    pool_t = {r["species"]: r for r in table("pool_train203_species.csv")}
    inat_api = {r["species"]: r for r in table("inat_per_species.csv")}
    bio = {r["species"]: r for r in table("bioacoustica_per_species.csv")}
    g = defaultdict(dict)
    for r in table("gbif_new_recordists_per_species.csv"):
        g[r["dataset"]][r["species"]] = r
    inat_g = next((v for k, v in g.items() if k.startswith("iNaturalist")), {})
    obs = next((v for k, v in g.items() if k.startswith("Observation.org")), {})
    rows = []
    for s, p in sorted(pool_t.items()):
        i, o, b, a = inat_g.get(s, {}), obs.get(s, {}), bio.get(s, {}), inat_api.get(s, {})
        row = {"species": s, "family": p["family"], "in_val_species": p["in_val_species"],
               "train_recordings": int(p["train_recordings"]), "train_recordists": int(p["train_recordists"]),
               "pool_addable_wav": int(p["addable_wav"]), "pool_new_recordists": int(p["new_recordists"]),
               "pool_addable_mp3": int(p["addable_mp3"]),
               "inat_gbif_records": int(i.get("records_by_new_recordist_names", 0)),
               "inat_gbif_recordist_names": int(i.get("new_recordist_names", 0)),
               "inat_gbif_lossless": int(i.get("lossless", 0)),
               "inat_gbif_open_licence": int(i.get("open_licence", 0)),
               "inat_api_licensed_now": int(a.get("inat_licensed", 0)),
               "observation_org_records": int(o.get("records_by_new_recordist_names", 0)),
               "observation_org_names": int(o.get("new_recordist_names", 0)),
               "observation_org_derivatives_allowed": int(o.get("open_licence", 0)) + int(o.get("non_commercial", 0)),
               "bioacoustica_usable": int(b.get("usable", 0)), "bioacoustica_recordists": int(b.get("recordists", 0))}
        row["new_recordists_pool_inat_bioacoustica"] = (row["pool_new_recordists"] + row["inat_gbif_recordist_names"]
                                                        + row["bioacoustica_recordists"])
        rows.append(row)
    write_csv(OUT / "combined_per_species.csv", list(rows[0]), [list(r.values()) for r in rows])

    def summ(sub, name):
        return {"subset": name, "species": len(sub),
                "train_recordings": sum(r["train_recordings"] for r in sub),
                "pool_addable_wav": sum(r["pool_addable_wav"] for r in sub),
                "species_pool_adds_a_new_recordist": sum(r["pool_new_recordists"] >= 1 for r in sub),
                "inat_records": sum(r["inat_gbif_records"] for r in sub),
                "inat_lossless": sum(r["inat_gbif_lossless"] for r in sub),
                "species_inat_3plus_names": sum(r["inat_gbif_recordist_names"] >= 3 for r in sub),
                "bioacoustica_usable": sum(r["bioacoustica_usable"] for r in sub),
                "species_bioacoustica_any": sum(r["bioacoustica_usable"] > 0 for r in sub),
                "observation_org_derivatives_allowed": sum(r["observation_org_derivatives_allowed"] for r in sub),
                "species_3plus_new_recordists_any_source": sum(r["new_recordists_pool_inat_bioacoustica"] >= 3 for r in sub),
                "species_no_new_recordist_any_source": sum(r["new_recordists_pool_inat_bioacoustica"] == 0 for r in sub)}
    combined = [summ(rows, "all 203"),
                summ([r for r in rows if r["in_val_species"] == "True"], "92 val species"),
                summ([r for r in rows if r["train_recordings"] < 20], "under 20 train recordings"),
                summ([r for r in rows if r["train_recordings"] < 50], "under 50 train recordings"),
                summ([r for r in rows if r["train_recordists"] <= 2], "1 or 2 train recordists")]
    write_csv(OUT / "combined_totals.csv", list(combined[0]), [list(c.values()) for c in combined])
    parts["combined"] = combined
    parts["part3"] = {"naming_order": [dict(zip(("source", "download", "leak_control"), r)) for r in RANKING_NAMING],
                      "temperature_order": [dict(zip(("source", "what_it_holds"), r)) for r in RANKING_TEMPERATURE],
                      "blockers": BLOCKERS}
    (OUT / "results.json").write_text(json.dumps(parts, indent=1, ensure_ascii=False))
    for c in combined:
        print(json.dumps(c))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"pool": pool, "gbif": gbif, "insectset": insectset, "inat": inat, "ecoonline": ecoonline, "bioacoustica": bioacoustica, "gbifdetail": gbifdetail, "xcgap": xcgap, "write": write}.get(cmd, lambda: sys.exit(__doc__))()
