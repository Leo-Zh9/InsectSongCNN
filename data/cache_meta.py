"""Date, time, place and any thermometer reading of each recording of an extra cache, beside its index.

    uv run --offline python -I data/cache_meta.py CACHE_DIR MANIFEST [--kind xc|inat|gbif|commons]

Writes CACHE_DIR/meta_rows.csv with the columns of COLUMNS, one row per recording of CACHE_DIR/records.csv, in its
order. A separate job tests weather-history temperatures as labels; these fields decide whether a recording can
also train the temperature network. Nothing is filled in: a field the source does not give stays empty.

temperature_c is a thermometer value the source states for the recording, and temperature_from says where it was
read: "source" (a temperature field of the source: xeno-canto's parsed temperature, an iNaturalist observation
field) or "text" (one value in degrees Celsius in the recording's notes or description, read by TEMP_TEXT; two or
more different values leave it empty). Only rows of the cache are kept as the manifest is read.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

COLUMNS = ["recording_id", "date", "time", "lat", "lon", "country", "temperature_c", "temperature_from"]
TEMP_TEXT = re.compile(r"(?<![\d.,])(-?\d{1,2}(?:[.,]\d)?)\s*(?:°|º|deg(?:rees?)?)\s*C\b", re.I)
TEXT_FIELDS = {"xc": ("remarks",), "inat": ("temperature_text", "description", "notes"),
               "gbif": ("notes", "media_description"), "commons": ("description",)}
SOURCE_TEMP = {"xc": "temperature_c", "inat": None, "gbif": None, "commons": None}


def text_temperature(*texts):
    """The one temperature in degrees Celsius the texts state, or None (none, or two that differ)."""
    found = {float(m.replace(",", ".")) for t in texts for m in TEMP_TEXT.findall(t or "")}
    found = {v for v in found if 0 <= v <= 50}
    return found.pop() if len(found) == 1 else None


def meta_row(rid, m, kind):
    out = {"recording_id": rid, "date": m.get("date", ""), "time": m.get("time", ""), "lat": m.get("lat", ""),
           "lon": m.get("lon", ""), "country": m.get("country", ""), "temperature_c": "", "temperature_from": ""}
    col = SOURCE_TEMP[kind]
    if col and (m.get(col) or "").strip():
        out["temperature_c"], out["temperature_from"] = m[col].strip(), "source"
        return out
    t = text_temperature(*(m.get(c, "") for c in TEXT_FIELDS[kind]))
    if t is not None:
        out["temperature_c"], out["temperature_from"] = f"{t:g}", "text"
    return out


def build(cache_dir, manifest, kind):
    csv.field_size_limit(sys.maxsize)
    with open(Path(cache_dir) / "records.csv", newline="", encoding="utf-8") as f:
        ids = [r["recording_id"] for r in csv.DictReader(f)]
    want, meta = set(ids), {}
    with open(manifest, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["recording_id"] in want:
                meta[r["recording_id"]] = r
    missing = [i for i in ids if i not in meta]
    if missing:
        raise SystemExit(f"{len(missing)} cache ids are not in {manifest}, e.g. {missing[:3]}")
    return [meta_row(i, meta[i], kind) for i in ids]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cache", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--kind", choices=sorted(TEXT_FIELDS), required=True)
    a = ap.parse_args(argv)
    rows = build(a.cache, a.manifest, a.kind)
    with open(a.cache / "meta_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"{a.cache / 'meta_rows.csv'}: {n} rows; date {sum(bool(r['date']) for r in rows)}, time "
          f"{sum(bool(r['time']) for r in rows)}, coordinates {sum(bool(r['lat'] and r['lon']) for r in rows)}, "
          f"all three {sum(bool(r['date'] and r['time'] and r['lat'] and r['lon']) for r in rows)}, thermometer "
          f"{sum(bool(r['temperature_c']) for r in rows)}")


if __name__ == "__main__":
    main()
