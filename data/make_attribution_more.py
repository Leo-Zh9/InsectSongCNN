"""The attribution list of the caches of the second sourcing round (data/fetch_more.py): xc/v4_late (the late rows only), inat_late/v4 and
gbif/v4 under data/.cache/expand/.

    uv run --offline python -I data/make_attribution_more.py [--out FILE]

The same rules and columns as data/make_attribution.py (DECISIONS D5, P2), which it imports: one row per recording
in a cache, sorted by source and recording id; a licence outside D5 or a credit in the form of an account key stops
the run; a field the source does not give stays empty. The GBIF credit is the file's rights holder as the dataset
publishes it, else its creator, and the url is the GBIF occurrence page.

The default output is git-ignored (data/.cache/expand2/attribution_v4.csv) because the credits are people's names;
copy it beside experiments/expand_data/attribution.csv when the caches are published.
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_attribution as ma  # noqa: E402
from dedup import guard_locked  # noqa: E402

CACHE = HERE / ".cache"
OUT = CACHE / "expand2" / "attribution_v4.csv"
GBIF_KEY = re.compile(r"gbif:\S*", re.I)                # the screen's account key of a GBIF row


def gbif_credit(rid, m):
    return m["licence"], m["rights_holder"], m["source_record_url"]


# cache -> (source, cache records, metadata file, the metadata columns read, how a row becomes licence, credit, url)
CACHES = {
    "xc": ("xeno-canto", CACHE / "expand" / "xc" / "v4_late" / "records.csv", HERE / "records.csv",
           ["recording_id", "license", "recordist"], ma.xc_credit),
    "inat_late": ("inaturalist", CACHE / "expand" / "inat_late" / "v4" / "records.csv",
                  CACHE / "inat_late" / "records.csv",
                  ["recording_id", "licence", "attribution", "source_record_url"], ma.inat_credit),
    "gbif": ("gbif", CACHE / "expand" / "gbif_media" / "v4" / "records.csv", CACHE / "gbif_media" / "records.csv",
             ["recording_id", "licence", "rights_holder", "source_record_url"], gbif_credit),
}


def cache_rows(source, cache_records, metadata, columns, credit):
    """One attribution row per recording of one cache (make_attribution.source_rows with its own table). The
    metadata is read for the cache's own ids only, and a cache that lists a locked test id stops before it is read."""
    guard_locked(metadata, {r["recording_id"] for r in ma.read_columns(cache_records, ["recording_id"])})
    saved = ma.SOURCES.get(source)
    ma.SOURCES[source] = ("", metadata, columns, credit)
    try:
        return ma.source_rows(source, cache_records, metadata)
    finally:
        if saved is None:
            del ma.SOURCES[source]
        else:
            ma.SOURCES[source] = saved


def build(caches):
    rows, seen = [], set()
    for name, (source, records, metadata, columns, credit) in caches.items():
        for r in cache_rows(source, records, metadata, columns, credit):
            if GBIF_KEY.fullmatch(r["rights_holder"]):
                raise ValueError(f"{r['recording_id']}: the credit has the form of an account key")
            if r["recording_id"] in seen:
                raise ValueError(f"{r['recording_id']} is in two caches")
            seen.add(r["recording_id"])
            rows.append(r)
    return sorted(rows, key=lambda r: (r["source"], r["recording_id"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    caches = {k: v for k, v in CACHES.items() if v[1].exists()}
    missing = sorted(set(CACHES) - set(caches))
    rows = build(caches)
    ma.write(rows, a.out)
    print(f"{a.out}: {len(rows)} rows" + (f" (no cache yet: {', '.join(missing)})" if missing else ""))
    for source in sorted({r["source"] for r in rows}):
        mine = [r for r in rows if r["source"] == source]
        print(f"{source}: {len(mine)}; empty credit {sum(not r['rights_holder'] for r in mine)}, empty licence "
              f"{sum(not r['licence'] for r in mine)}")


if __name__ == "__main__":
    main()
