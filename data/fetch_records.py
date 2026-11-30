"""Build data/records.csv from the xeno-canto Orthoptera dataset on GBIF.

One row per recording, with its temperature label, metadata, audio link and
an `eligible` flag. Run from the repo root:

    python3 data/fetch_records.py
"""
import csv
import json
import re
import shutil
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "ecce3417-d4fd-4fab-9009-09ad3f3f62b3"
API = "https://api.gbif.org/v1/occurrence/search"
PAGE = 300
HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
OUT = HERE / "records.csv"
OVERRIDES = HERE / "flag_overrides.csv"

COLUMNS = [
    "recording_id", "species", "genus", "family", "temperature_c",
    "recordist", "date", "time", "year", "month", "lat", "lon", "country",
    "recording_device", "microphone", "behavior",
    "audio_url", "audio_format", "duration_s", "license", "remarks",
    "time_expanded_suspect", "weather_service_temp", "eligible",
]

# Recordings played back slower than real time (bat detectors, edited files)
# fake the pulse rate, so they are flagged and left out. "10x" must not be part
# of a size such as "10x10x10cm" or a word such as "0510xeno".
TIME_EXPANDED_REMARKS = re.compile(
    r"time.?expan|slowed|slow(ed)? down|pitch.?shift"
    r"|(?<![\d.])(?<!\d )x ?10(?!\.?\d)|(?<![\d.])10 ?x(?! ?[\d.+]|[a-z])|tenfold"
    r"|expansion de temps|ralenti|zeitdehnung",
    re.IGNORECASE,
)
# Time-expansion bat detectors. The Pettersson D1000X is left out: it records
# full-spectrum in real time (its files here are 384 kHz with matching durations).
TIME_EXPANDED_DEVICE = re.compile(r"d ?240 ?x|d ?980", re.IGNORECASE)
# Temperatures looked up from an online weather service after the fact, not read
# at the site. A regional hourly estimate can be several degrees off at the insect.
WEATHER_SERVICE_TEMP = re.compile(r"visual ?crossing", re.IGNORECASE)
TEMP_IN_TEXT = re.compile(r'airTemperatureInCelsius"?\s*:\s*"?(-?[\d.]+)')

# Eligibility rules.
TEMP_MIN, TEMP_MAX = -10.0, 50.0
MIN_DURATION_S = 6
MIN_ROWS, MIN_SPREAD_C, MIN_RECORDISTS = 10, 8.0, 3


def get_json(url, tries=6, timeout=120):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            if i == tries - 1:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(5 * (i + 1))


def fetch_page(offset):
    path = CACHE / f"page_{offset}.json"
    if path.exists():
        return json.loads(path.read_text())
    page = get_json(f"{API}?datasetKey={DATASET}&limit={PAGE}&offset={offset}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(page["results"]))
    tmp.rename(path)
    return page["results"]


def parse_props(text):
    if not text:
        return {}
    try:
        return json.loads(text)
    except ValueError:
        m = TEMP_IN_TEXT.search(text)
        return {"airTemperatureInCelsius": m.group(1)} if m else {}


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def to_row(x):
    props = parse_props(x.get("dynamicProperties"))
    sound = next((m for m in x.get("media", []) if m.get("type") == "Sound"), {})
    dur = re.match(r"\s*(\d+)\s*s", sound.get("description") or "")
    return {
        "recording_id": x.get("catalogNumber") or f"GBIF{x['key']}",
        "species": x.get("species") or "",
        "genus": x.get("genus") or "",
        "family": x.get("family") or "",
        "temperature_c": to_float(props.get("airTemperatureInCelsius")),
        "recordist": x.get("recordedBy") or "",
        "date": x.get("eventDate") or "",
        "time": x.get("eventTime") or "",
        "year": x.get("year") or "",
        "month": x.get("month") or "",
        "lat": x.get("decimalLatitude", ""),
        "lon": x.get("decimalLongitude", ""),
        "country": x.get("countryCode") or "",
        "recording_device": props.get("recordingDevice") or "",
        "microphone": props.get("microphone") or "",
        "behavior": x.get("behavior") or "",
        "audio_url": sound.get("identifier") or "",
        "audio_format": sound.get("format") or "",
        "duration_s": int(dur.group(1)) if dur else "",
        "license": sound.get("license") or "",
        "remarks": x.get("fieldNotes") or "",
    }


def flag_match(row):
    """Return the regex match that flags a row as time-expanded, or None."""
    return (TIME_EXPANDED_REMARKS.search(row["remarks"])
            or TIME_EXPANDED_DEVICE.search(row["recording_device"]))


def load_overrides():
    if not OVERRIDES.exists():
        return {}
    with open(OVERRIDES, newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            if r["action"] not in ("clear_flag", "exclude"):
                sys.exit(f"flag_overrides.csv: unknown action {r['action']!r}")
            out[r["recording_id"]] = r["action"]
        return out


def row_passes(r):
    t = r["temperature_c"]
    return bool(t is not None and TEMP_MIN <= t <= TEMP_MAX
            and r["species"] and r["species"] != "Animalia"
            and r["genus"] and r["family"]
            and r["audio_url"]
            and r["duration_s"] != "" and r["duration_s"] >= MIN_DURATION_S
            and not r["time_expanded_suspect"]
            and not r["weather_service_temp"]
            and not r["excluded"])


def snippet(text, m, width=100):
    a = max(0, m.start() - (width - (m.end() - m.start())) // 2)
    return text[a:a + width].replace("\n", " ")


def main():
    CACHE.mkdir(exist_ok=True)
    count = get_json(f"{API}?datasetKey={DATASET}&limit=0")["count"]
    offsets = range(0, count, PAGE)
    print(f"GBIF reports {count} records; fetching {len(offsets)} pages")
    done = 0
    raw = []
    with ThreadPoolExecutor(6) as ex:
        for results in ex.map(fetch_page, offsets):
            raw.extend(results)
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(offsets)} pages", flush=True)

    rows = {}
    for x in raw:
        r = to_row(x)
        rows[r["recording_id"]] = r
    if len(rows) != count:
        shutil.rmtree(CACHE)
        sys.exit(f"got {len(rows)} unique recordings but GBIF reported {count}; "
                 "the dataset changed during the pull. Cache deleted: run again.")

    overrides = load_overrides()
    flagged = []
    for r in rows.values():
        m = flag_match(r)
        action = overrides.get(r["recording_id"])
        r["time_expanded_suspect"] = bool(m) and action != "clear_flag"
        r["excluded"] = action == "exclude"
        r["weather_service_temp"] = bool(WEATHER_SERVICE_TEMP.search(r["remarks"]))
        if m:
            src = r["remarks"] if m.re is TIME_EXPANDED_REMARKS else r["recording_device"]
            flagged.append((r["recording_id"], action, snippet(src, m)))

    by_species = defaultdict(list)
    for r in rows.values():
        if row_passes(r):
            by_species[r["species"]].append(r)
    ok_species = {
        s for s, v in by_species.items()
        if len(v) >= MIN_ROWS
        and max(r["temperature_c"] for r in v) - min(r["temperature_c"] for r in v) >= MIN_SPREAD_C
        and len({r["recordist"] for r in v}) >= MIN_RECORDISTS
    }
    for r in rows.values():
        r["eligible"] = row_passes(r) and r["species"] in ok_species

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for rid in sorted(rows):
            r = dict(rows[rid])
            if r["temperature_c"] is None:
                r["temperature_c"] = ""
            w.writerow(r)

    labelled = [r for r in rows.values() if r["temperature_c"] is not None]
    elig = [r for r in rows.values() if r["eligible"]]
    hot = sorted((r for r in elig if r["temperature_c"] >= 40), key=lambda r: r["recording_id"])
    ints = sum(r["temperature_c"] == int(r["temperature_c"]) for r in labelled)
    print(f"\nrecords: {len(rows)}  labelled: {len(labelled)}  "
          f"eligible: {len(elig)} recordings, {len(ok_species)} species")
    print(f"left out for a weather-service temperature: "
          f"{sum(r['weather_service_temp'] for r in labelled)} labelled")
    print(f"integer-valued temperatures: {ints / len(labelled):.0%} of labelled")
    print(f"\nflagged as time-expanded ({len(flagged)}); add a clear_flag row to "
          "flag_overrides.csv for any that are real-time:")
    for rid, action, text in sorted(flagged):
        print(f"  {rid}{' [cleared]' if action == 'clear_flag' else ''}: {text}")
    print(f"\neligible recordings at 40 C or above ({len(hot)}); add an exclude row "
          "for any that look wrong:")
    for r in hot:
        print(f"  {r['recording_id']} {r['temperature_c']} C {r['species']} ({r['recordist']}, {r['country']})")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
