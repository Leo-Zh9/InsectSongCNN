"""The duplicate filter: a recording that is already held, in any cache, does not enter again.

    uv run --offline python -I data/dedup.py audit [--out data/.cache/dedup/audit] [--workers 4]
    uv run --offline python -I data/dedup.py check --name NAME --kind KIND --manifest CSV --ids IDS.txt
        [--store STORE] [--decoded DECODED.csv] [--out data/.cache/dedup/pass_NAME.csv]
    uv run --offline python -I data/dedup.py register --name NAME --cache DIR --kind KIND --manifest CSV [--store S]

A candidate is a duplicate of a held recording when any one of these holds:
- id: it shares a file id with a held recording (the same recording id, the same file sha256, or the same decoded
  audio: sha256 and sample count of decoded.csv, the key build_expansion.decoded_hashes uses), or its URLs and text
  name a held recording of another source (xeno-canto XC<n>, BioAcoustica node BA<n>, iNaturalist observation,
  observation.org observation, GBIF occurrence), or a held row's text names it. A Commons or museum copy of a
  xeno-canto or BioAcoustica file is caught here. A source's own ids in its own text (a xeno-canto remark citing
  another XC number) and two sounds of one observation are not matches.
- content: its fingerprint scores at or above the screen's threshold (data/fingerprint.py, 0.0825) against any
  held-out recording (fold-1 val and test, ECO-test, frozen dev: every pair, as data/scan_late_rows.py scores them),
  or against a held training recording with the screen's candidate search (same genus plus the 20 nearest spectra)
  and D30's copy rule (build_expansion.agrees): a score of 0.30, or date within 3 days, or place within 30 km (55
  km when an iNaturalist place is obscured). A lower pair that agrees in neither is chance for a regular song (D18,
  D30); the audit lists it as content_chance.
- session: same recordist (create_splits.name_key), same date, same species, places within 1 km, and the audio
  overlaps: the two fingerprints score 0.30 or more (D30's copy level; two cuts of one singer on one evening score
  like a regular song, 0.08 to 0.14, and the audit lists them as session_chance), or, with a fingerprint missing,
  the same start minute and lengths within 2 s (clock overlap alone is not enough: one evening's cuts share a start
  time). The screen never scores two files of one account against each other, so a
  session uploaded twice by one person is caught here and nowhere else.
The held copy is always the one kept: a duplicate candidate is refused, never admitted as a new recordist.

Held: the training caches (fold-1 train in data/.cache/v3, ECO train, the expansion caches v3 and v4) plus every
cache registered later (data/.cache/dedup/registry.csv). Fold-1 rows are read from data/records.csv through the
split file, train ids only, and the temperature column is never read; ECO rows from the ECO train part only.

check writes the pass file model/cache_ext.py requires (--dedup-pass) before it builds a new cache: one row per
candidate, verdict pass or duplicate, with the match.

audit scores every held recording against every other, within and across caches, the held-out sets included:
fold-1 train, val and test; ECO train and ECO-test; the expansion caches' train and frozen dev rows. Held-out rows
are read as ids, decoded-audio hashes and fingerprints only (no metadata, no label). Fingerprint pairs come from
the screen's candidate search (build_expansion.score_stores: same genus plus the 20 nearest spectra) over every
pair of stores, a store with itself included and no pair left out for sharing an account; they are cached under
the audit folder. A pair with a held-out row needs no evidence beyond the threshold (D38 rule b). Pairs that cross
a split boundary (train against val, test, dev or ECO-test, or two held-out sets) are reported apart. The proposed
removals keep the held-out copy and then the copy held longest; the audit deletes nothing.

Reads no audio: fingerprint stores and CSV tables only, so it runs with -I.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import create_splits as cs  # noqa: E402

CACHE = HERE / ".cache"
EXP = CACHE / "expand"
OUT = CACHE / "dedup"
REGISTRY = OUT / "registry.csv"
FP_ROOT = CACHE / "expand2" / "fp"
MATCHES = CACHE / "expand2" / "work"           # the screen's match files of the last rerun (pairs at threshold)
SPLIT = HERE / "splits" / "exp1_fold1.csv"
THRESHOLD = 0.0825                              # fingerprint.THRESHOLD, the screen's frozen value
PLACE_KM = 1.0
LINK_SCORE = 0.30                               # D30: a copy at 0.30, or a pair agreeing in date or in place
HELD_OUT = ("val", "test", "ECO-test", "frozen dev")     # scan_late_rows' groups: a lone hit at threshold removes
SLACK_S = 120.0
PASS_COLUMNS = ["recording_id", "verdict", "kind", "held_id", "held_cache", "detail"]

# kind -> (manifest, fingerprint store, how a row's store key is made)
KINDS = {
    "fold1": (HERE / "records.csv", "xc_train", "id"),
    "eco": (CACHE / "eco" / "records_prep.csv", "eco_train", "id"),
    "inat": (CACHE / "inat" / "records.csv", "new_inat", "file"),
    "inat_late": (CACHE / "inat_late" / "records.csv", "new_inat", "file"),
    "ba": (CACHE / "bioacoustica" / "records.csv", "new_bioacoustica", "file"),
    "xc": (EXP / "xc" / "records.csv", "new_xc", "id"),
    "gbif": (CACHE / "gbif_media" / "records.csv", "new_gbif", "file"),
}
HELD = {   # cache name -> (folder, kind)
    "fold1": (CACHE / "v3", "fold1"),
    "eco": (CACHE / "eco" / "v3", "eco"),
    "inat": (EXP / "inat" / "v3", "inat"),
    "bioacoustica": (EXP / "bioacoustica" / "v3", "ba"),
    "xc": (EXP / "xc" / "v3", "xc"),
    "xc_late": (EXP / "xc" / "v4_late", "xc"),
    "inat_late": (EXP / "inat_late" / "v4", "inat_late"),
    "gbif": (EXP / "gbif_media" / "v4", "gbif"),
}
# decoded.csv of each kind: recording id -> sha256 and sample count of the decoded audio (no label is in it)
DECODED = {"fold1": HERE / "decoded.csv", "eco": CACHE / "eco" / "decoded.csv",
           "inat": EXP / "inat" / "decoded.csv", "inat_late": EXP / "inat_late" / "decoded.csv",
           "ba": EXP / "bioacoustica" / "decoded.csv", "xc": EXP / "xc" / "decoded.csv",
           "gbif": EXP / "gbif_media" / "decoded.csv"}
HELD_OUT_STORES = {"held_xc": "fold1", "eco_test": "eco"}       # fingerprint stores of fold-1 val+test, ECO-test
SPAN_STORE = "new_bioacoustica_span"
# columns read from each manifest; nothing else (no temperature column of fold-1 or ECO is read)
META_COLS = ("recording_id", "species", "species_mapped", "recordist", "date", "time", "lat", "lon", "country",
             "duration_s", "file_name", "sha256", "audio_url", "media_url", "source_record_url", "notes", "remarks",
             "description", "media_description", "occurrence_id", "title", "eco_part", "obscured")

ID_PATTERNS = (
    ("XC", re.compile(r"xeno-?canto\.org/(?:sounds/uploaded/[^ ]*?XC)?(\d{3,8})\b", re.I)),
    ("XC", re.compile(r"\bXC ?(\d{3,8})\b")),
    ("BA", re.compile(r"bio\.acousti\.ca/(?:node/)?(\d{2,8})\b", re.I)),
    ("BA", re.compile(r"\bBA(\d{2,8})\b")),
    ("INATOBS", re.compile(r"inaturalist\.org/observations/(\d+)", re.I)),
    ("OBSORG", re.compile(r"(?:observation\.org|waarneming\.nl)/observation/(\d+)", re.I)),
    ("GBIFOCC", re.compile(r"gbif\.org/occurrence/(\d+)", re.I)),
)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- records

FAMILY = {"xc": "XC", "fold1": "XC", "ba": "BA", "inat": "INATOBS", "inat_late": "INATOBS", "gbif": "GBIFOCC"}


def row_ids(rid, texts=(), sha="", kind="", pcm=""):
    """(file ids, container ids, referenced ids) of a row. File ids: its own id, its file's sha256 and its decoded
    audio's hash (pcm: sha256:samples; two uploads or re-wrappings of one file decode to the same samples). Container
    ids: the iNaturalist observation or GBIF occurrence the file belongs to (two sounds of one observation are two
    files, so containers never match each other). Referenced ids: the ids its URLs and text name, leaving out its
    own source's ids (a xeno-canto remark that cites another XC number is a cross-reference, not a copy). Pure."""
    files, containers, refs = {rid}, set(), set()
    m = re.fullmatch(r"INAT(\d+)_\d+", rid or "")
    if m:
        containers.add(f"INATOBS{m[1]}")
    m = re.fullmatch(r"GBIF(\d+)_\d+", rid or "")
    if m:
        containers.add(f"GBIFOCC{m[1]}")
    own = FAMILY.get(kind, "")
    for t in texts:
        for prefix, rx in ID_PATTERNS:
            if prefix != own:
                refs.update(f"{prefix}{n}" for n in rx.findall(t or ""))
    if sha:
        files.add(f"SHA:{sha.lower()}")
    if pcm:
        files.add(f"PCM:{pcm.lower()}")
    for x in (files, containers, refs):
        x.discard("")
    return files, containers, refs - files - containers


def canonical_ids(rid, texts=(), sha="", kind="", pcm=""):
    """Every source id a row carries (file, container and referenced ids together). Pure."""
    f, c, r = row_ids(rid, texts, sha, kind, pcm)
    return f | c | r


def person_key(name):
    name = (name or "").strip()
    if not name or name.lower() in ("unknown", "anonymous", "none"):
        return ""
    return cs.name_key(name)


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def make_rec(rid, cache, kind, m, store="", key="", pcm="", split="train"):
    """A held or candidate recording from a manifest row m (a dict of META_COLS). pcm: the decoded audio's hash.
    split: train, dev, val, test or ECO-test. Pure."""
    texts = [m.get(c, "") for c in ("audio_url", "media_url", "source_record_url", "notes", "remarks", "description",
                                    "media_description", "occurrence_id", "title")]
    date = (m.get("date") or "").strip()[:10]
    return {"rid": rid, "cache": cache, "kind": kind, "species": m.get("species_mapped") or m.get("species") or "",
            "person": person_key(m.get("recordist")), "date": date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else "",
            "time": (m.get("time") or "").strip(), "lat": num(m.get("lat")), "lon": num(m.get("lon")),
            "duration": num(m.get("duration_s")), "obscured": (m.get("obscured") or "") == "True",
            "ids": canonical_ids(rid, texts, m.get("sha256", ""), kind, pcm),
            "id_parts": row_ids(rid, texts, m.get("sha256", ""), kind, pcm),
            "store": store, "key": key, "split": split, "prints": [(store, key)] if store and key else []}


RECORDS = HERE / "records.csv"                 # fold-1 records: it holds the locked test rows


def locked_ids():
    """The locked test rows, from TEST_LOCK's own guarded path (model.baselines.locked_test_ids: the test rows of
    LOCKED_SPLITS while a TEST_LOCK is in force). No second list is kept here."""
    root = str(HERE.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from model import baselines
    return baselines.locked_test_ids()


def guard_locked(path, want_ids):
    """Stop before data/records.csv is opened unless every requested row is outside the locked test split: no
    column beyond the id of a locked row is ever read. Reading data/records.csv needs an id list."""
    if Path(path).resolve() != RECORDS.resolve():
        return
    if want_ids is None:
        raise SystemExit(f"{path}: read without an id list, which would read locked test rows")
    bad = sorted(set(want_ids) & locked_ids())
    if bad:
        raise SystemExit(f"{path}: {len(bad)} locked test rows asked for (e.g. {bad[:2]}); only their ids may "
                         "be used")


def read_cols(path, want_ids=None, filt=None):
    """{recording_id: {column: value}} for the META_COLS a CSV has; rows outside want_ids are skipped before
    any other field is looked at. data/records.csv is read only for ids outside the locked test split
    (guard_locked)."""
    guard_locked(path, want_ids)
    csv.field_size_limit(sys.maxsize)
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = next(rows)
        idx = {c: head.index(c) for c in META_COLS if c in head}
        rid_i = idx["recording_id"]
        for r in rows:
            if len(r) <= rid_i or (want_ids is not None and r[rid_i] not in want_ids):
                continue
            m = {c: (r[i] if i < len(r) else "") for c, i in idx.items()}
            if filt and not filt(m):
                continue
            out[r[rid_i]] = m
    return out


def cache_parts(folder):
    """{recording id: part} of a cache (records.csv, else index.csv's train rows)."""
    folder = Path(folder)
    rec = folder / "records.csv"
    with open(rec if rec.exists() else folder / "index.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rec.exists():
        return {r["recording_id"]: r.get("part") or "train" for r in rows}
    return {i: "train" for i in sorted({r["recording_id"] for r in rows if r.get("part", "train") == "train"})}


def cache_ids(folder):
    """The recording ids a cache holds."""
    return list(cache_parts(folder))


def pcm_hashes(path, want=None):
    """{recording id: sha256:samples} of the decoded audio, from a decoded.csv (build_expansion.decoded_hashes'
    key); only the id and the two hash columns are read."""
    path = Path(path)
    if not path.exists():
        return {}
    csv.field_size_limit(sys.maxsize)
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = next(rows)
        i, j, k = head.index("recording_id"), head.index("sha256_native"), head.index("n_samples_native")
        for r in rows:
            if len(r) <= max(i, j, k) or (want is not None and r[i] not in want):
                continue
            if len(r[j]) == 64 and r[k]:
                out[r[i]] = f"{r[j]}:{r[k]}"
    return out


def span_keys(root=FP_ROOT):
    """{BioAcoustica recording id: [span store keys]} (BA<n>@<start>), the tapes that train from a later span."""
    p = Path(root) / SPAN_STORE / "index.csv"
    out = defaultdict(list)
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[r["key"].split("@")[0]].append(r["key"])
    return out


def split_train_ids(split=SPLIT):
    with open(split, newline="", encoding="utf-8") as f:
        return {r["recording_id"] for r in csv.DictReader(f) if r["split"] == "train"}


def registry():
    if not REGISTRY.exists():
        return {}
    with open(REGISTRY, newline="", encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def held_recs(held=HELD, kinds=KINDS, spans=None):
    """Every held training recording (and the expansion's frozen dev rows, split dev), from each cache's ids and
    its manifest. spans: span_keys(), to give BioAcoustica tapes their second fingerprint."""
    recs = []
    caches = {n: (Path(d), k, kinds[k][0], kinds[k][1]) for n, (d, k) in held.items()}
    for n, r in registry().items():
        caches[n] = (Path(r["cache"]), r["kind"], Path(r["manifest"]), r["store"])
    for name, (folder, kind, manifest, store) in sorted(caches.items()):
        if not folder.exists():
            log(f"{name}: no cache at {folder}")
            continue
        parts = cache_parts(folder)
        ids = list(parts)
        want = set(ids)
        if kind == "fold1":
            want &= split_train_ids()
        filt = (lambda m: m.get("eco_part") == "train") if kind == "eco" else None
        meta = read_cols(manifest, want, filt)
        if kind == "eco":
            want &= set(meta)                  # ECO train rows only: an ECO-test row is never read here
        pcm = pcm_hashes(DECODED[kind], want) if kind in DECODED else {}
        by = kinds.get(kind, (None, None, "file"))[2]
        for rid in ids:
            if rid not in want:
                continue
            m = meta.get(rid, {"recording_id": rid})
            key = m.get("file_name", "") if by == "file" else rid
            r = make_rec(rid, name, kind, m, store, key, pcm.get(rid, ""),
                         "dev" if parts[rid] == "dev" else "train")
            if kind == "ba" and spans:
                r["prints"] += [(SPAN_STORE, k) for k in spans.get(rid, ())]
            recs.append(r)
        log(f"{name}: {len(ids)} ids, {sum(r['cache'] == name for r in recs)} held recordings")
    return recs


def store_keys(root, store):
    p = Path(root) / store / "index.csv"
    if not p.exists():
        return set()
    with open(p, newline="", encoding="utf-8") as f:
        return {r["key"] for r in csv.DictReader(f) if int(r.get("frames") or 0) > 0}


def held_out_recs(root=FP_ROOT, split=SPLIT):
    """Fold-1 val and test and ECO-test as ids, decoded-audio hashes and fingerprints only: no metadata and no
    label is read. Fold-1: the split file's val and test ids (store held_xc keyed by id). ECO-test: the keys of
    the store eco_test (file names), named by their ECO id where records_prep's file_name column gives one."""
    recs = []
    with open(split, newline="", encoding="utf-8") as f:
        part = {r["recording_id"]: r["split"] for r in csv.DictReader(f) if r["split"] in ("val", "test")}
    held = store_keys(root, "held_xc")
    pcm = pcm_hashes(DECODED["fold1"], set(part))
    for rid, p in sorted(part.items()):
        recs.append(make_rec(rid, "fold1", "fold1", {"recording_id": rid}, "held_xc" if rid in held else "",
                             rid if rid in held else "", pcm.get(rid, ""), p))
    csv.field_size_limit(sys.maxsize)
    by_file = {}
    with open(KINDS["eco"][0], newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = next(rows)
        i, j, k = head.index("recording_id"), head.index("file_name"), head.index("eco_part")
        for r in rows:
            if r[k] == "test":
                by_file[r[j]] = r[i]
    pcm = pcm_hashes(DECODED["eco"], set(by_file.values()))
    eco_live = store_keys(root, "eco_test")
    for key in sorted(eco_live | set(by_file)):
        rid = by_file.get(key, key)
        live = key in eco_live
        recs.append(make_rec(rid, "eco", "eco", {"recording_id": rid}, "eco_test" if live else "",
                             key if live else "", pcm.get(rid, ""), "ECO-test"))
    log(f"held out: {sum(r['split'] in ('val', 'test') for r in recs)} fold-1 val and test, "
        f"{sum(r['split'] == 'ECO-test' for r in recs)} ECO-test")
    return recs


# ----------------------------------------------------------------------------- matching

def km(a, b):
    if None in (a["lat"], a["lon"], b["lat"], b["lon"]):
        return None
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dp, dl = p2 - p1, math.radians(b["lon"] - a["lon"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(h)))


def clock(rec):
    t = re.match(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", rec["time"] or "")
    if not (rec["date"] and t):
        return None
    return datetime.fromisoformat(rec["date"]) + timedelta(hours=int(t[1]), minutes=int(t[2]),
                                                             seconds=int(t[3] or 0))


def same_session(a, b, km_max=PLACE_KM):
    """Same recordist, date, species and place (within km_max); both places must be known. Pure."""
    if not (a["person"] and a["person"] == b["person"] and a["date"] and a["date"] == b["date"]
            and a["species"] and a["species"] == b["species"]):
        return False
    d = km(a, b)
    return d is not None and d <= km_max


def clocks_overlap(a, b, slack=SLACK_S):
    """True or False when both start times are known, None otherwise. Pure."""
    ta, tb = clock(a), clock(b)
    if ta is None or tb is None:
        return None
    da, db = (a["duration"] or 0.0), (b["duration"] or 0.0)
    return ta <= tb + timedelta(seconds=db + slack) and tb <= ta + timedelta(seconds=da + slack)


def same_file_by_clock(a, b):
    """Used only when a fingerprint is missing: the same start minute and lengths within 2 s. A clock overlap
    alone does not say the audio overlaps (several cuts of one evening share a start time). Pure."""
    ta, tb = clock(a), clock(b)
    if ta is None or tb is None or a["duration"] is None or b["duration"] is None:
        return False
    return ta == tb and abs(a["duration"] - b["duration"]) <= 2.0


def session_match(a, b, score=None):
    """The detail of a session duplicate of two rows already in one session, or None: the fingerprints score at
    or above the threshold, or, with a fingerprint missing, the same start and length."""
    s = score(a, b) if score else None
    if s is not None:
        return f"same session, score {s:.4f}" if s >= LINK_SCORE else None
    return "same session, same start and length (no fingerprint)" if same_file_by_clock(a, b) else None


def copy_evidence(a, b, s):
    """D30's copy rule for a fingerprint pair at the threshold between two training recordings, as the screen
    applies it (build_expansion.agrees): a score of 0.30, or the two agree in date (3 days) or in place (30 km,
    55 km with an obscured iNaturalist place). The detail, or None. Pure."""
    if s >= LINK_SCORE:
        return f"score {s:.4f}"
    import build_expansion as be
    x, y = ({"day": be.day(r["date"]), "place": be.place(r["lat"], r["lon"]), "obscured": r.get("obscured")}
            for r in (a, b))
    if be.agree_date(x, y):
        return f"score {s:.4f}, dates within {be.WIDE_DAYS} days"
    if be.agree_place(x, y):
        return f"score {s:.4f}, places within {be.WIDE_KM:g} km"
    return None


class Index:
    """Held recordings looked up by source id and by session."""

    def __init__(self, recs):
        self.recs = recs
        self.by_own = defaultdict(list)          # file and container ids
        self.by_file = defaultdict(list)
        self.by_ref = defaultdict(list)
        self.by_session = defaultdict(list)
        self.by_key = {(r["cache"], r["rid"]): r for r in recs}
        for r in recs:
            files, containers, refs = r["id_parts"]
            for i in files:
                self.by_file[i].append(r)
            for i in files | containers:
                self.by_own[i].append(r)
            for i in refs:
                self.by_ref[i].append(r)
            if r["person"] and r["date"] and r["species"]:
                self.by_session[(r["person"], r["date"], r["species"])].append(r)

    def id_matches(self, cand):
        """Held rows that share a file id with the candidate, that the candidate's text names, or whose text names
        the candidate's file or container."""
        files, containers, refs = cand["id_parts"]
        out = {}
        hits = [(i, h) for i in files for h in self.by_file.get(i, ())]
        hits += [(i, h) for i in refs for h in self.by_own.get(i, ())]
        hits += [(i, h) for i in files | containers for h in self.by_ref.get(i, ())]
        for i, h in hits:
            if (h["cache"], h["rid"]) != (cand["cache"], cand["rid"]):
                out.setdefault((h["cache"], h["rid"]), i)
        return out

    def session_candidates(self, cand):
        return [h for h in self.by_session.get((cand["person"], cand["date"], cand["species"]), ())
                if (h["cache"], h["rid"]) != (cand["cache"], cand["rid"]) and same_session(cand, h)]


def decide(cand, index, content=(), score=None):
    """The first match of a candidate against the held index, as (kind, held rid, held cache, detail), or None.
    content: (held cache, held rid, score) fingerprint hits from the screen's search. score(cand, held) gives the
    fingerprint score of a session pair or None. Pure apart from score."""
    for (cache, rid), i in sorted(index.id_matches(cand).items()):
        return ("id", rid, cache, i)
    for cache, rid, s in sorted(content, key=lambda x: -x[2]):
        h = index.by_key.get((cache, rid))
        if cache in HELD_OUT or (h is not None and h["split"] != "train"):
            return ("content", rid, cache, f"score {s:.4f} against a held-out recording")
        d = copy_evidence(cand, h, s) if h is not None else None
        if d:
            return ("content", rid, cache, d)
    for h in index.session_candidates(cand):
        d = session_match(cand, h, score)
        if d:
            return ("session", h["rid"], h["cache"], d)
    return None


# ----------------------------------------------------------------------------- fingerprints

class Prints:
    """Fingerprint stores under one root, opened once; score(a, b) of two recs with a store key each."""

    def __init__(self, root=FP_ROOT):
        self.root, self.stores = Path(root), {}

    def power(self, rec):
        import fingerprint as fp
        if not (rec["store"] and rec["key"]):
            return None
        if rec["store"] not in self.stores:
            p = self.root / rec["store"]
            self.stores[rec["store"]] = fp.Store(p) if (p / "meta.json").exists() else None
        s = self.stores[rec["store"]]
        i = s.at.get(rec["key"]) if s else None
        if i is None or int(s.rows[i]["frames"]) <= 0:
            return None
        return s.power(i)

    def score(self, a, b):
        import fingerprint as fp
        pa, pb = self.power(a), self.power(b)
        if pa is None or pb is None:
            return None
        try:
            return fp.score_pair(pa, pb)[0]
        except Exception:                      # noqa: BLE001 - too short to overlap 4 s: no score
            return None


def screen_hits(recs, matches=MATCHES, threshold=THRESHOLD):
    """Pairs of held recordings the screen's match files score at or above the threshold: [(a, b, score)].
    A match file names its two stores; keys map to recordings through each rec's (store, key)."""
    by_key = defaultdict(list)
    for r in recs:
        if r["store"] and r["key"]:
            by_key[(r["store"], r["key"])].append(r)
    span = {}
    for r in recs:                             # a BioAcoustica tape's second fingerprint, BA<n>@<start>
        if r["kind"] == "ba":
            span[r["rid"]] = r
    out = []
    for path in sorted(Path(matches).glob("matches_*__*.csv")):
        qa, qb = path.stem[len("matches_"):].split("__")
        with open(path, newline="", encoding="utf-8") as f:
            for m in csv.DictReader(f):
                if float(m["score"]) < threshold:
                    continue
                ra = by_key.get((qa, m["a"])) or ([span[m["a"].split("@")[0]]] if "@" in m["a"]
                                                  and m["a"].split("@")[0] in span else [])
                rb = by_key.get((qb, m["b"])) or ([span[m["b"].split("@")[0]]] if "@" in m["b"]
                                                  and m["b"].split("@")[0] in span else [])
                for x in ra:
                    for y in rb:
                        if (x["cache"], x["rid"]) != (y["cache"], y["rid"]):
                            out.append((x, y, float(m["score"])))
    return out


def all_store_hits(recs, root=FP_ROOT, out=None, workers=4, threshold=THRESHOLD):
    """Fingerprint pairs at or above the threshold between every two held recordings, within and across stores,
    with the screen's candidate search (build_expansion.score_stores: every reference of the query's genus plus
    its 20 nearest coarse spectra; a held-out row has no genus, so it is searched by spectrum alone). Two stores
    are scored in both directions, a store against itself once; no pair is left out for sharing an account.
    Results are cached per store pair under `out`. Returns [(rec, rec, score)], best score per pair."""
    import build_expansion as be
    from contextlib import redirect_stdout
    by = defaultdict(lambda: defaultdict(list))
    for r in recs:
        for st, k in r["prints"]:
            by[st][k].append(r)
    genus = {st: {k: (rs[0]["species"].split()[0] if rs[0]["species"] else "") for k, rs in keys.items()}
             for st, keys in by.items()}
    stores = sorted(st for st in by if (Path(root) / st / "meta.json").exists())
    best = {}
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(stores):
        for b in stores[i:]:
            for q, r in ((a, b),) if a == b else ((a, b), (b, a)):
                with redirect_stdout(sys.stderr):
                    rows = be.score_stores(Path(root) / q, Path(root) / r, set(by[q]), set(by[r]), genus[q],
                                           genus[r], same=(q == r), threshold=threshold, workers=workers,
                                           cache=Path(out) / f"scores_{q}__{r}.csv" if out else None)
                for kq, kr, sc, _ in rows:
                    for x in by[q].get(kq, ()):
                        for y in by[r].get(kr, ()):
                            k = tuple(sorted([(x["cache"], x["rid"]), (y["cache"], y["rid"])]))
                            if k[0] != k[1] and sc > best.get(k, (0.0,))[0]:
                                best[k] = (sc, x, y)
    return [(x, y, sc) for sc, x, y in best.values()]


# ----------------------------------------------------------------------------- audit

def group_pairs(pairs):
    """Connected groups of (cache, rid) over the pairs. Pure."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = defaultdict(set)
    for x in list(parent):
        groups[find(x)].add(x)
    return [sorted(g) for g in groups.values() if len(g) > 1]


CACHE_ORDER = ("fold1", "eco", "bioacoustica", "xc", "inat", "xc_late", "inat_late", "gbif")


SPLIT_RANK = {"test": 0, "val": 0, "ECO-test": 0, "dev": 1, "train": 2}


def keep_first(group, split=None):
    """The member kept: a held-out row first (val, test, ECO-test; then frozen dev), then the earliest cache in
    CACHE_ORDER (the copy held longest), then the lowest id. split: (cache, rid) -> split. Pure."""
    order = {c: i for i, c in enumerate(CACHE_ORDER)}
    split = split or {}
    return min(group, key=lambda x: (SPLIT_RANK.get(split.get(x, "train"), 2), order.get(x[0], len(order)), x[1]))


def direct_removals(pairs, split=None):
    """The rows to propose for removal from duplicate pairs [(a, b)], by direct hits only: rows are taken in
    keep_first's order, and a row goes when it is directly paired with a row that stays; a row linked only through
    a row that goes stays (a chain of pairs does not pull it in). A held-out row (val, test, ECO-test) always
    stays. Returns {removed: kept partner}. Pure."""
    split = split or {}
    nbr = defaultdict(set)
    for a, b in pairs:
        if a != b:
            nbr[a].add(b)
            nbr[b].add(a)
    def rank(x):                               # keep_first's order
        return (SPLIT_RANK.get(split.get(x, "train"), 2),
                CACHE_ORDER.index(x[0]) if x[0] in CACHE_ORDER else len(CACHE_ORDER), x[1])
    stays, out = set(), {}
    for x in sorted(nbr, key=rank):
        partners = sorted(nbr[x] & stays, key=rank)
        if partners and SPLIT_RANK.get(split.get(x, "train"), 2) != 0:
            out[x] = partners[0]
        else:
            stays.add(x)
    return out


def crosses(sa, sb):
    """True when a pair crosses a split boundary: train or dev against a held-out set, train against dev, or two
    different held-out sets. Pure."""
    return sa != sb


def audit(recs, prints=None, matches=MATCHES, hits=None):
    """{kind: [(a, b, detail)]} over the held recordings, a and b being (cache, rid). hits: fingerprint pairs
    [(rec, rec, score)] (all_store_hits); without them the screen's match files are read. A pair with a row that
    is not train (val, test, ECO-test, frozen dev) is content at the threshold alone (D38 rule b); two training
    rows need D30's copy rule (copy_evidence), and a pair that fails it is content_chance."""
    index = Index(recs)
    found = defaultdict(dict)
    for r in recs:
        for (cache, rid), i in index.id_matches(r).items():
            k = tuple(sorted([(r["cache"], r["rid"]), (cache, rid)]))
            if k[0] != k[1]:
                found["id"].setdefault(k, i)
    for a, b, s in (screen_hits(recs, matches) if hits is None else hits):
        k = tuple(sorted([(a["cache"], a["rid"]), (b["cache"], b["rid"])]))
        if k in found["id"]:
            continue
        if a["split"] != "train" or b["split"] != "train":
            found["content"][k] = f"score {s:.4f}, a held-out or dev row"
            continue
        d = copy_evidence(a, b, s)
        if d:
            found["content"][k] = d
        else:                                  # D30: chance level for a regular song; listed, not a duplicate
            found["content_chance"][k] = f"score {s:.4f}, date and place disagree"
    seen = set()
    for key, members in index.by_session.items():
        if len(members) < 2:
            continue
        for a, b in combinations(members, 2):
            k = tuple(sorted([(a["cache"], a["rid"]), (b["cache"], b["rid"])]))
            if k in seen or k[0] == k[1] or k in found["id"] or k in found["content"] or not same_session(a, b):
                continue
            seen.add(k)
            d = session_match(a, b, prints.score if prints else None)
            if d:
                found["session"][k] = d
            elif prints:
                s = prints.score(a, b)
                if s is not None and s >= THRESHOLD:   # two cuts of one singer score like a regular song
                    found["session_chance"][k] = f"same session, score {s:.4f} under {LINK_SCORE}"
    split = {(r["cache"], r["rid"]): r["split"] for r in recs}
    for kind in ("id", "content"):               # a pair across a split boundary is reported as held_out_hit
        for k in [k for k in found[kind] if crosses(split.get(k[0], "train"), split.get(k[1], "train"))]:
            found["held_out_hit"][k] = f"{kind}: {found[kind].pop(k)}"
    return {kind: [(a, b, d) for (a, b), d in sorted(v.items())] for kind, v in found.items() if v}


def cmd_audit(a):
    recs = held_recs(spans=span_keys(a.fp_root)) + held_out_recs(a.fp_root)
    log(f"held recordings: {len(recs)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hits = all_store_hits(recs, a.fp_root, out / "scores", a.workers) if not a.screen_files else None
    res = audit(recs, Prints(a.fp_root), a.matches, hits)
    split = {(r["cache"], r["rid"]): r["split"] for r in recs}
    tag = lambda x: f"{x[0]}:{split.get(x, 'train')}"          # noqa: E731
    rows, removal = [], []
    for kind, pairs in res.items():
        for x, y, d in pairs:
            rows.append({"kind": kind, "cache_a": x[0], "split_a": split.get(x), "id_a": x[1], "cache_b": y[0],
                         "split_b": split.get(y), "id_b": y[1], "crosses": int(crosses(split.get(x), split.get(y))),
                         "detail": d})
    cols = ["kind", "cache_a", "split_a", "id_a", "cache_b", "split_b", "id_b", "crosses", "detail"]
    with open(out / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(out / "split_crossing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(r for r in rows if r["crosses"] and not r["kind"].endswith("_chance"))
    dup = {k: v for k, v in res.items() if not k.endswith("_chance")}
    groups = group_pairs([(x, y) for v in dup.values() for x, y, _ in v])
    kind_of = defaultdict(set)
    for kind, pairs in dup.items():
        for x, y, _ in pairs:
            kind_of[x].add(kind)
            kind_of[y].add(kind)
    gone = direct_removals([(x, y) for v in dup.values() for x, y, _ in v], split)
    pair_kind = {tuple(sorted([x, y])): kind for kind, v in dup.items() for x, y, _ in v}
    held_out_only = sum(1 for g in groups for m in g if SPLIT_RANK.get(split.get(m), 2) == 0
                        and m != keep_first(g, split))
    for m, keep in sorted(gone.items()):
        removal.append({"cache": m[0], "split": split.get(m), "recording_id": m[1], "keep_cache": keep[0],
                        "keep_split": split.get(keep), "keep_id": keep[1],
                        "kind": pair_kind[tuple(sorted([m, keep]))], "kinds": ";".join(sorted(kind_of[m]))})
    with open(out / "proposed_removals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cache", "split", "recording_id", "keep_cache", "keep_split", "keep_id",
                                          "kind", "kinds"])
        w.writeheader()
        w.writerows(removal)
    cross = {k: [(x, y) for x, y, _ in v if crosses(split.get(x), split.get(y))] for k, v in res.items()}
    eco_fold1 = {k: sum(1 for x, y in v if {tag(x), tag(y)} & {"eco:train"} and
                        ({tag(x), tag(y)} & {"fold1:val", "fold1:test"})) for k, v in cross.items()}
    summary = {
        "held_recordings": len(recs), "by_cache_and_split": Counter(tag((r["cache"], r["rid"])) for r in recs),
        "with_fingerprint": sum(bool(r["prints"]) for r in recs),
        "with_decoded_hash": sum(any(i.startswith("PCM:") for i in r["id_parts"][0]) for r in recs),
        "fingerprint_pairs_at_threshold": len(hits) if hits is not None else None,
        "pairs_by_kind": {k: len(v) for k, v in res.items()},
        "pairs_by_kind_and_cache_pair": {k: Counter("|".join(sorted([tag(x), tag(y)])) for x, y, _ in v)
                                         for k, v in res.items()},
        "split_crossing_by_kind": {k: len(v) for k, v in cross.items()},
        "split_crossing_by_kind_and_cache_pair": {k: Counter("|".join(sorted([tag(x), tag(y)])) for x, y in v)
                                                  for k, v in cross.items()},
        "eco_train_vs_fold1_val_test_by_kind": eco_fold1,
        "groups": len(groups), "group_sizes": Counter(len(g) for g in groups),
        "proposed_removals": len(removal), "removals_by_cache_and_split": Counter(f"{r['cache']}:{r['split']}"
                                                                                for r in removal),
        "held_out_members_not_proposed": held_out_only,
        "threshold": THRESHOLD, "link_score": LINK_SCORE, "place_km": PLACE_KM, "clock_slack_s": SLACK_S,
        "search": "screen's candidate search over every store pair (genus plus 20 nearest spectra; held-out rows "
                  "by spectrum alone), not every pair"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=dict) + "\n")
    print(json.dumps(summary, indent=1, default=dict))


# ----------------------------------------------------------------------------- check (before caching)

def held_index_hash(recs):
    h = hashlib.sha256()
    for r in sorted(recs, key=lambda r: (r["cache"], r["rid"])):
        h.update(f"{r['cache']}\t{r['rid']}\n".encode())
    return h.hexdigest()


def content_hits(cands, recs, root=FP_ROOT, workers=2):
    """{candidate rid: [(held cache, held rid, score)]}: the candidates' store scored against each held store with
    the screen's candidate search, and against every held-out fingerprint as data/scan_late_rows.py does."""
    import build_expansion as be
    import scan_late_rows as sl
    from contextlib import redirect_stdout
    out = defaultdict(list)
    q_by_store = defaultdict(dict)
    for c in cands:
        if c["store"] and c["key"]:
            q_by_store[c["store"]][c["key"]] = c
    r_by_store = defaultdict(dict)
    for r in recs:
        if r["store"] and r["key"]:
            r_by_store[r["store"]].setdefault(r["key"], r)
    for qs, qk in q_by_store.items():
        q_genus = {k: c["species"].split()[0] if c["species"] else "" for k, c in qk.items()}
        for rs, rk in r_by_store.items():
            r_genus = {k: r["species"].split()[0] if r["species"] else "" for k, r in rk.items()}
            with redirect_stdout(sys.stderr):
                rows = be.score_stores(Path(root) / qs, Path(root) / rs, set(qk), set(rk), q_genus, r_genus,
                                       same=(qs == rs), threshold=THRESHOLD, workers=workers)
            for a, b, s, _ in rows:
                for x, y in ((a, b), (b, a)):
                    if x in qk and y in rk and (qk[x]["cache"], qk[x]["rid"]) != (rk[y]["cache"], rk[y]["rid"]):
                        out[qk[x]["rid"]].append((rk[y]["cache"], rk[y]["rid"], s))
    frozen = {r["recording_id"]: r for r in be.read_csv(be.OUT / "frozen" / "selection.csv")} \
        if (be.OUT / "frozen" / "selection.csv").exists() else {}
    refs, _, _, _ = sl.references(frozen, SPLIT, root, KINDS["inat"][0], KINDS["ba"][0],
                                  EXP / "bioacoustica" / "spans.csv")
    late = {c["rid"]: [(c["store"], c["key"])] for c in cands if c["store"] and c["key"]}
    hits, _, _, _, _ = sl.scan(late, refs, root, THRESHOLD, workers=workers, near=0, log=log)
    for rid, group, name, s in hits:
        out[rid].append((group, name, s))
    return out


def check(cands, recs, content=None, score=None):
    """Pass-file rows for the candidates: duplicate with its match, or pass. Pure apart from score."""
    index = Index(recs)
    rows = []
    for c in cands:
        d = decide(c, index, (content or {}).get(c["rid"], ()), score)
        rows.append({"recording_id": c["rid"], "verdict": "duplicate" if d else "pass",
                     "kind": d[0] if d else "", "held_id": d[1] if d else "", "held_cache": d[2] if d else "",
                     "detail": d[3] if d else ""})
    return rows


def write_pass(path, rows, held_hash):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(f"# dedup pass file; held index sha256 {held_hash}\n")
        w = csv.DictWriter(f, fieldnames=PASS_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_pass(path):
    """{recording_id: verdict} of a pass file written by check."""
    with open(path, newline="", encoding="utf-8") as f:
        lines = [x for x in f if not x.startswith("#")]
    rows = list(csv.DictReader(lines))
    if not rows or set(PASS_COLUMNS) - set(rows[0]):
        raise SystemExit(f"{path} is not a dedup pass file")
    return {r["recording_id"]: r["verdict"] for r in rows}


def require_pass(ids, path):
    """Stop unless every id is in the pass file with verdict pass (model/cache_ext.py calls this)."""
    if path is None:
        raise SystemExit("dedup: no pass file (data/dedup.py check); a new cache is not built unfiltered")
    verdict = read_pass(path)
    missing = sorted(i for i in ids if i not in verdict)
    dup = sorted(i for i in ids if verdict.get(i) == "duplicate")
    if missing or dup:
        raise SystemExit(f"dedup: {len(missing)} ids not checked (e.g. {missing[:3]}), {len(dup)} duplicates "
                         f"selected (e.g. {dup[:3]}); {path}")


def cmd_check(a):
    recs = held_recs()
    held_out = held_out_recs(a.fp_root)        # ids and decoded hashes; their fingerprints are scanned below
    want = {x.strip() for x in Path(a.ids).read_text().split() if x.strip()}
    meta = read_cols(a.manifest, want)
    pcm = pcm_hashes(a.decoded, want) if a.decoded else {}
    store = a.store or KINDS.get(a.kind, (None, "", ""))[1]
    by = KINDS.get(a.kind, (None, None, "file"))[2]
    cands = [make_rec(i, a.name, a.kind, meta.get(i, {"recording_id": i}), store,
                      meta.get(i, {}).get("file_name", "") if by == "file" else i, pcm.get(i, ""))
             for i in sorted(want)]
    content = content_hits(cands, recs, a.fp_root)
    prints = Prints(a.fp_root)
    rows = check(cands, recs + held_out, content, prints.score)
    out = a.out or OUT / f"pass_{a.name}.csv"
    write_pass(out, rows, held_index_hash(recs))
    print(json.dumps({"candidates": len(rows), "verdict": Counter(r["verdict"] for r in rows),
                      "kind": Counter(r["kind"] for r in rows if r["kind"]), "out": str(out)}, indent=1))


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    reg = registry()
    reg[a.name] = {"name": a.name, "cache": str(a.cache), "kind": a.kind, "manifest": str(a.manifest),
                   "store": a.store or ""}
    with open(REGISTRY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "cache", "kind", "manifest", "store"])
        w.writeheader()
        w.writerows(reg.values())
    print(f"registered {a.name}: {a.cache}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--out", type=Path, default=OUT / "audit")
    p.add_argument("--fp-root", type=Path, default=FP_ROOT)
    p.add_argument("--matches", type=Path, default=MATCHES)
    p.add_argument("--screen-files", action="store_true", help="read the screen's match files instead of scoring")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("check")
    p.add_argument("--name", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--store", help="fingerprint store of the candidates under --fp-root")
    p.add_argument("--decoded", type=Path, help="the candidates' decoded.csv (prepare step): decoded-audio hashes")
    p.add_argument("--fp-root", type=Path, default=FP_ROOT)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("register")
    p.add_argument("--name", required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--store")
    a = ap.parse_args(argv)
    {"audit": cmd_audit, "check": cmd_check, "register": cmd_register}[a.cmd](a)


if __name__ == "__main__":
    main()
