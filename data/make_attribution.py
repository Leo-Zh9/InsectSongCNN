"""The attribution list of the recordings added from iNaturalist, BioAcoustica and the xeno-canto subset.

    uv run --offline python -I data/make_attribution.py

Writes experiments/expand_data/attribution.csv (DECISIONS D5, P2): one row per recording that is in a cache
under data/.cache/expand/<name>/v3, with exactly the columns of COLUMNS, sorted by source and recording id.
The same inputs give the same bytes.

What is read, and nothing else:
  - of each cache's records.csv: recording_id, species, source and part. A recording is listed because it is
    in a cache, not because it was selected;
  - of the fetched metadata of each source, the columns named in SOURCES.

rights_holder is the credit as the source publishes it for that file:
  - iNaturalist: the attribution string of the sound file, as the API returned it. For a CC0 file that
    string says that no rights are reserved and names nobody;
  - BioAcoustica: the author and the rights holder of the recording, as listed, separated by "; " when both
    are given and differ;
  - xeno-canto: the credited recordist.

The recordist unit of a cache, the account keys and logins of the manifests and the outputs of the leak
screen (selection.csv, removed.csv, leak_report.json) are never read. read_columns keeps only the columns it
is asked for, and a credit that has the form of an account key stops the run.

A field the source does not give stays empty and is counted in the summary; nothing is filled in. A licence
outside D5 stops the run, because such a recording must not be in a cache.
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import fetch_common as fc  # noqa: E402

COLUMNS = ["recording_id", "source", "species", "licence", "rights_holder", "url", "part"]
CACHE_COLUMNS = ["recording_id", "species", "source", "part"]
PARTS = ("train", "dev")
EXPAND = HERE / ".cache" / "expand"
OUT = REPO / "experiments" / "expand_data" / "attribution.csv"
ACCOUNT_KEY = re.compile(r"(inat|ba|xc):\S*", re.I)   # the form of an account or unit key of the screen
XC_PAGE = "https://xeno-canto.org/{number}"            # the page of a recording, as data/build_expansion.py


def inat_credit(rid, m):
    return m["licence"], m["attribution"], m["source_record_url"]


def bioacoustica_credit(rid, m):
    people = []
    for credit in (m["author"].strip(), m["rights_holder"].strip()):
        if credit and credit not in people:
            people.append(credit)
    return m["licence"], "; ".join(people), m["source_record_url"]


def xc_credit(rid, m):
    return fc.licence_code(m["license"]), m["recordist"], XC_PAGE.format(number=rid[2:])


# source -> (cache folder, metadata file, the metadata columns read, how a row becomes licence, credit, url)
SOURCES = {
    "inaturalist": ("inat", HERE / ".cache" / "inat" / "records.csv",
                    ["recording_id", "licence", "attribution", "source_record_url"], inat_credit),
    "bioacoustica": ("bioacoustica", HERE / ".cache" / "bioacoustica" / "records.csv",
                     ["recording_id", "licence", "author", "rights_holder", "source_record_url"],
                     bioacoustica_credit),
    "xeno-canto": ("xc", HERE / "records.csv", ["recording_id", "license", "recordist"], xc_credit),
}


def read_columns(path, columns, ids=None):
    """The rows of a csv file with the named columns only. Any other column is dropped as the row is read; with
    ids, so is every row whose recording_id is not in ids."""
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: no column {', '.join(missing)}")
        return [{c: r[c] or "" for c in columns} for r in reader if ids is None or r["recording_id"] in ids]


def source_rows(source, cache_records, metadata):
    """One attribution row per recording of one cache. A recording the metadata does not list keeps its id,
    species and part, and its other fields stay empty."""
    _, _, columns, credit = SOURCES[source]
    cached = read_columns(cache_records, CACHE_COLUMNS)
    meta = {m["recording_id"]: m for m in read_columns(metadata, columns, {r["recording_id"] for r in cached})}
    blank = {c: "" for c in columns}
    rows, seen = [], set()
    for r in cached:
        rid = r["recording_id"]
        if r["source"] != source:
            raise ValueError(f"{cache_records}: {rid} has source {r['source']!r}, not {source!r}")
        if r["part"] not in PARTS:
            raise ValueError(f"{cache_records}: {rid} has part {r['part']!r}")
        if rid in seen:
            raise ValueError(f"{cache_records}: {rid} is listed twice")
        seen.add(rid)
        licence, holder, url = (v.strip() for v in credit(rid, meta.get(rid, blank)))
        if licence == "none":
            licence = ""
        if licence and not fc.licence_ok(licence):
            raise ValueError(f"{rid}: licence {licence!r} is outside D5")
        if ACCOUNT_KEY.fullmatch(holder):
            raise ValueError(f"{rid}: the credit has the form of an account key")
        rows.append({"recording_id": rid, "source": source, "species": r["species"], "licence": licence,
                     "rights_holder": holder, "url": url, "part": r["part"]})
    return rows


def build(caches, metadata):
    """caches, metadata: source -> path of the cache's records.csv, and of the source's fetched metadata."""
    rows = [row for source in SOURCES for row in source_rows(source, caches[source], metadata[source])]
    return sorted(rows, key=lambda r: (r["source"], r["recording_id"]))


def write(rows, out):
    """Refuses a row with any key beyond COLUMNS."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="raise", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    lines = []
    for source in SOURCES:
        mine = [r for r in rows if r["source"] == source]
        parts = Counter(r["part"] for r in mine)
        lines.append(f"{source}: {len(mine)} rows (" + ", ".join(f"{p} {parts[p]}" for p in PARTS) + ")")
        mix = Counter(r["licence"] or "missing" for r in mine).most_common()
        lines.append("  licences: " + ", ".join(f"{k} {n}" for k, n in mix))
        lines.append("  empty fields: " + ", ".join(
            f"{c} {sum(not r[c] for r in mine)}" for c in ("species", "licence", "rights_holder", "url")))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--expand", type=Path, default=EXPAND, help="folder that holds <name>/v3/records.csv")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    caches = {s: args.expand / name / "v3" / "records.csv" for s, (name, _, _, _) in SOURCES.items()}
    rows = build(caches, {s: meta for s, (_, meta, _, _) in SOURCES.items()})
    write(rows, args.out)
    print(f"{args.out}: {len(rows)} rows")
    print(summary(rows))


if __name__ == "__main__":
    main()
