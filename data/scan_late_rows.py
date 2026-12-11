"""Score every late row of a frozen rerun against every held fingerprint.

    uv run --offline python -I data/scan_late_rows.py --freeze BASE_SELECTION.csv [--selection CSV]
        [--fp-root DIR] [--threshold 0.0825] [--workers 2] [--out JSON]

A late row is a row of --selection (the selection.csv a rerun of data/build_expansion.py wrote) whose id is
not in --freeze (the selection.csv that rerun froze). Each late row is scored against every fingerprint of
four reference groups: fold-1 val, fold-1 test, ECO-test, and the dev rows of the frozen selection.

Why: the screen scores a new file only against the held recordings of its own genus and the 20 held
recordings with the nearest coarse spectrum (fingerprint.candidates). A pair outside that candidate search
is never scored, so a file can sit at or above the threshold against a held recording and still be
selected. notes/DECISIONS.md D38: after a rerun every added row is scored against every held fingerprint,
and an id at or above the threshold goes into experiments/expand_data/drop_ids.txt.

The score is the screen's own: build_expansion.score_stores is called with one genus for every query and
every reference, which makes its candidate search return every reference. Nothing is cached. A pair is a
hit when its unrounded score is at or above the threshold, as in the screen; scores are written with four
decimals, as in the screen's match files.

Which fingerprint a row has: a xeno-canto row is keyed by its id in the store new_xc; an iNaturalist or
BioAcoustica row by the file name its manifest gives, in new_inat or new_bioacoustica; a BioAcoustica tape
whose training span does not start the tape has a second fingerprint in new_bioacoustica_span, and both are
scored. A late row with a fingerprint missing is listed and not counted as scored.

Held rows are read for their id alone. The val and test ids come from the split file (id and split, no
label); the ECO-test references are every fingerprint of the store eco_test. No records table of the held
sets is opened, so no species or temperature of a held row is read. In the output a held recording is
named by the first 8 hex digits of the sha256 of its id, a frozen dev row by its id.

Writes --out, a JSON with: the threshold; the late rows counted, scored and by source; the late rows with
no fingerprint; the reference fingerprints per group; the val and test recordings with no fingerprint; the
pairs scored; every pair at or above the threshold (late id, reference group, reference, score); and the
highest scores below it (--near, default 5, among the pairs at 0.75 of the threshold or more).

Prints to standard output the late ids at or above the threshold, one per line, which is what
drop_ids.txt takes. Progress goes to standard error.

Exit code: 0 when no pair reaches the threshold; 3 when one does; 2 when none does and a late row could
not be scored for want of a fingerprint.

Audio is untrusted. This script opens no audio file: it reads fingerprint stores and CSV tables, which is
why it is run with -I.
"""
import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_expansion as be  # noqa: E402
import fingerprint as fp  # noqa: E402

# the store and the key of a row's fingerprint, as build_expansion's inat_candidates, ba_candidates and
# xc_candidates set them
STORE = {be.INAT: "new_inat", be.BA: "new_bioacoustica", be.XC: "new_xc", be.GBIF: "new_gbif", be.COMMONS: "new_commons"}
HELD_STORE, ECO_STORE = "held_xc", "eco_test"       # as build_expansion.load_project names them
VAL, TEST, ECO, DEV = "val", "test", "ECO-test", "frozen dev"
GROUPS = (VAL, TEST, ECO, DEV)
NEAR_SHARE = 0.75                                    # the scores below the threshold that are kept for --near
ONE_GENUS = "every reference"                        # one genus for all: the candidate search returns all
SCAN = be.OUT / "late_rows_scan.json"


def say(*a):
    print(*a, file=sys.stderr, flush=True)


def read_selection(path):
    """The rows of a selection.csv by id: the id, the source and the part of a row are what is used."""
    rows = be.read_csv(path)
    if not rows:
        raise SystemExit(f"{path} has no rows")
    missing = [c for c in ("recording_id", "source", "part") if c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} lacks the columns {missing}")
    out = {r["recording_id"]: r for r in rows}
    if len(out) != len(rows):
        raise SystemExit(f"{path} holds an id twice")
    return out


def short(rid):
    """The name a held recording goes by in the output."""
    return hashlib.sha256(rid.encode("utf-8")).hexdigest()[:8]


def column(path, key, value):
    """{row[key]: row[value]} of a CSV, reading those two columns and no other."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = next(rows, [])
        missing = [c for c in (key, value) if c not in head]
        if missing:
            raise SystemExit(f"{path} lacks the columns {missing}")
        k, v = head.index(key), head.index(value)
        for r in rows:
            if len(r) > max(k, v):
                out[r[k]] = r[v]
    return out


def live_keys(root, store):
    """The keys of a store that hold a fingerprint, or None when the store is not there. A store that is
    not there is never made here."""
    path = Path(root) / store
    if not (path / "meta.json").exists():
        return None
    s = fp.Store(path)
    return {s.rows[i]["key"] for i in s.live()}


def fingerprints(rows, inat, bioacoustica, spans, gbif=None, commons=None):
    """{recording id: [(store, key)]} for selection rows: every fingerprint the screen asks of the row.
    inat, bioacoustica: the manifests (read only when a row of that source is there). spans: the prepare
    step's spans.csv of the BioAcoustica tapes, or a path that does not exist. gbif: the manifest of the GBIF
    sound datasets (data/fetch_more.py), read only when a row of that source is there."""
    names, starts = {}, None
    out = {}
    for r in rows:
        rid, source = r["recording_id"], r["source"]
        if source == be.XC:
            out[rid] = [(STORE[source], rid)]
            continue
        if source not in STORE:
            raise SystemExit(f"{rid}: no fingerprint store is known for the source {source}")
        if source not in names:
            if (source == be.GBIF and gbif is None) or (source == be.COMMONS and commons is None):
                raise SystemExit(f"{rid}: a {source} row, and no --{source} manifest")
            manifest = {be.INAT: inat, be.GBIF: gbif, be.COMMONS: commons}.get(source, bioacoustica)
            names[source] = column(manifest, "recording_id", "file_name")
        name = names[source].get(rid, "")
        out[rid] = [(STORE[source], name)] if name else []
        if source == be.BA:
            if starts is None:
                starts = column(spans, "recording_id", "span_start_s") if Path(spans).exists() else {}
            if be.num(starts.get(rid)):                   # a span that starts the tape has no second one
                out[rid].append((be.SPAN_STORE, f"{rid}@{starts[rid]}"))
    return out


def references(frozen, split, root, inat, bioacoustica, spans):
    """({(store, key): (group, name)}, the val and test recordings with no fingerprint by group, the frozen
    dev rows with no fingerprint, the fingerprints of the store held_xc that are neither val nor test and
    are not scored). Val and test: the ids of the split file that the store held_xc holds. ECO-test: every
    fingerprint of the store eco_test. Frozen dev: the dev rows of the frozen selection."""
    refs, bare = {}, Counter()
    held = live_keys(root, HELD_STORE)
    eco = live_keys(root, ECO_STORE)
    for name, keys in ((HELD_STORE, held), (ECO_STORE, eco)):
        if keys is None:
            raise SystemExit(f"no fingerprint store {Path(root) / name}")
    for rid, part in column(split, "recording_id", "split").items():
        if part in (VAL, TEST):
            if rid in held:
                refs[(HELD_STORE, rid)] = (part, short(rid))
            else:
                bare[part] += 1
    for key in eco:
        refs[(ECO_STORE, key)] = (ECO, short(key))
    dev = [r for r in frozen.values() if r["part"] == "dev"]
    dev_bare = 0
    stores = {}
    for rid, prints in fingerprints(dev, inat, bioacoustica, spans).items():
        found = 0
        for store, key in prints:
            if store not in stores:
                stores[store] = live_keys(root, store) or set()
            if key in stores[store]:
                refs[(store, key)] = (DEV, rid)
                found += 1
        dev_bare += not prints or found < len(prints)
    other = len(held) - sum(store == HELD_STORE for store, _ in refs)
    return refs, {g: bare[g] for g in (VAL, TEST)}, dev_bare, other


def scan(late, refs, root, threshold, workers=2, near=5, log=None):
    """Score every late fingerprint against every reference fingerprint.

    late: {recording id: [(store, key)]}. refs: {(store, key): (group, name)}. Returns (hits, close,
    pairs scored, scored ids, ids with a fingerprint missing): hits and close are rows of (late id, group,
    name, score), a hit at or above the threshold on the unrounded score, close the `near` highest below
    it. A pair is one late fingerprint and one reference fingerprint."""
    log = log or say
    floor = threshold * NEAR_SHARE if near else threshold
    live, missing, queries = {}, [], defaultdict(dict)
    for rid, prints in late.items():
        for store, _ in prints:
            if store not in live:
                live[store] = live_keys(root, store) or set()
        if not prints or any(key not in live[store] for store, key in prints):
            missing.append(rid)
            continue
        for store, key in prints:
            queries[store][key] = rid
    by_store = defaultdict(set)
    for store, key in refs:
        by_store[store].add(key)
    best, pairs = {}, 0
    for q_store in sorted(queries):
        q_keys = set(queries[q_store])
        for r_store in sorted(by_store):
            r_keys = by_store[r_store]
            pairs += len(q_keys) * len(r_keys)
            log(f"{q_store} against {r_store}: {len(q_keys)} late fingerprints, {len(r_keys)} references")
            with redirect_stdout(sys.stderr):            # the screen's scorer logs to standard output
                rows = be.score_stores(Path(root) / q_store, Path(root) / r_store, q_keys, r_keys,
                                       dict.fromkeys(q_keys, ONE_GENUS), dict.fromkeys(r_keys, ONE_GENUS),
                                       threshold=floor, workers=workers)
            for a, b, score, _ in rows:
                k = (queries[q_store][a], *refs[(r_store, b)])
                best[k] = max(best.get(k, 0.0), score)   # a tape scored through two fingerprints: the higher
    rows = sorted(((rid, group, name, s) for (rid, group, name), s in best.items()),
                  key=lambda x: (-x[3], be.natural(x[0]), x[1], x[2]))
    hits = [x for x in rows if x[3] >= threshold]
    close = [x for x in rows if x[3] < threshold][:near]
    scored = sorted({rid for q in queries.values() for rid in q.values()}, key=be.natural)
    return hits, close, pairs, scored, sorted(missing, key=be.natural)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selection", type=Path, default=be.OUT / "selection.csv",
                    help="the selection.csv a rerun wrote")
    ap.add_argument("--freeze", type=Path, required=True, metavar="FILE",
                    help="the selection.csv that rerun froze: the rows of --selection that are not in it are "
                         "the late rows, and its dev rows are a reference group")
    ap.add_argument("--fp-root", type=Path, default=be.FP_ROOT)
    ap.add_argument("--threshold", type=float, default=be.FROZEN_THRESHOLD)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=SCAN, help="the JSON report")
    ap.add_argument("--near", type=int, default=5, help="how many of the highest scores below the threshold "
                                                        "the report lists")
    ap.add_argument("--split", type=Path, default=be.HERE / "splits" / "exp1_fold1.csv",
                    help="the split file: only the id and the split of a row are read")
    ap.add_argument("--inat", type=Path, default=be.HERE / ".cache" / "inat" / "records.csv",
                    help="iNaturalist manifest: only the id and the file name of a row are read")
    ap.add_argument("--bioacoustica", type=Path, default=be.HERE / ".cache" / "bioacoustica" / "records.csv",
                    help="BioAcoustica manifest: only the id and the file name of a row are read")
    ap.add_argument("--gbif", type=Path, help="manifest of the GBIF sound datasets (data/fetch_more.py): only "
                                              "the id and the file name of a row are read")
    ap.add_argument("--commons", type=Path, help="manifest of the Wikimedia Commons files (data/fetch_more.py): "
                                                 "only the id and the file name of a row are read")
    ap.add_argument("--bioacoustica-shards", type=Path, default=be.HERE / ".cache" / "expand" / "bioacoustica",
                    help="where spans.csv of the prepared BioAcoustica tapes is")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if not 0 < a.threshold < 1:
        raise SystemExit("--threshold is a score between 0 and 1")
    frozen = read_selection(a.freeze)
    selection = read_selection(a.selection)
    spans = a.bioacoustica_shards / "spans.csv"
    late_rows = [r for rid, r in selection.items() if rid not in frozen]
    late = fingerprints(late_rows, a.inat, a.bioacoustica, spans, a.gbif, a.commons)
    refs, held_bare, dev_bare, other = references(frozen, a.split, a.fp_root, a.inat, a.bioacoustica, spans)
    hits, close, pairs, scored, missing = scan(late, refs, a.fp_root, a.threshold, max(1, a.workers), max(0, a.near))

    def rows(found):
        return [{"recording_id": rid, "reference_group": group, "reference": name, "score": round(s, 4)}
                for rid, group, name, s in found]
    ids = sorted({rid for rid, _, _, _ in hits}, key=be.natural)
    groups = Counter(group for group, _ in refs.values())
    be.write_json(a.out, {
        "what": "every late row of a frozen rerun scored against every held fingerprint (data/scan_late_rows.py)",
        "selection": str(a.selection), "freeze": str(a.freeze), "fp_root": str(a.fp_root),
        "threshold": a.threshold,
        "late_rows": len(late_rows), "late_rows_scored": len(scored),
        "late_rows_by_source": dict(Counter(r["source"] for r in late_rows)),
        "late_rows_without_fingerprint": missing,
        "reference_fingerprints": {g: groups[g] for g in GROUPS},
        "held_recordings_without_fingerprint": held_bare,
        "frozen_dev_rows_without_fingerprint": dev_bare,
        "held_xc_fingerprints_neither_val_nor_test_not_scored": other,
        "pairs_scored": pairs,
        "pairs_at_or_above_threshold": rows(hits),
        "late_ids_at_or_above_threshold": ids,
        "highest_scores_below_threshold": rows(close),
        "note": "A pair is one late fingerprint and one reference fingerprint. A hit is decided on the "
                "unrounded score. A held recording is named by the first 8 hex digits of the sha256 of its "
                "id, a frozen dev row by its id."})
    for rid in ids:
        print(rid, flush=True)
    say(f"{len(late_rows)} late rows, {len(scored)} scored, {pairs} pairs, {len(hits)} at or above {a.threshold} "
        f"({len(ids)} late ids); report in {a.out}")
    if missing:
        say(f"{len(missing)} late rows have a fingerprint missing and were not scored: {missing[:5]}")
    return 3 if ids else 2 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
