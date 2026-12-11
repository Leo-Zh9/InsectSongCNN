"""The leak screen and the frozen priority order of the newly downloaded recordings.

    uv run --offline python -I data/build_expansion.py [--inat CSV] [--bioacoustica CSV] [--xc CSV] [--workers 3]

Its job: no recording by a held-out recordist, and no copy of a held-out recording, enters training. The
held set is fold-1 val and test plus ECO-test. Rules: experiments/expand_data/PLAN.md ("The leak screen's
rules") and notes/DECISIONS.md D2, D5, D10 to D16.

Candidates are the rows of three sources that name a class species (a fold-1 train species): the
iNaturalist and BioAcoustica download manifests (data/fetch_common.COMMON_COLUMNS; a listing.csv is taken
too when its state.jsonl is given) and the unused xeno-canto rows of data/select_xc_subset.py. A file that
is not on disk when the script runs is not selectable; running it again later takes it in.

What happens to a candidate, in this order (the first rule that hits is the one reported):

  not_downloaded        the file is not here (for xeno-canto: its shards are not complete yet)
  not_class_species     no fold-1 train species (BioAcoustica rows fetched for their thermometer reading)
  licence               outside CC0, BY, BY-SA, BY-NC, BY-NC-SA (D5)
  low_rate, short       native rate under 44.1 kHz; under 4.9 s (D15)
  altered_audio         the description says bat detector, heterodyne or time expansion
  no_person             a BioAcoustica row that names no person (D14)
  byte_identical_species_conflict   the same bytes are filed under two species: every file of the group
  a_name                name or login matches a held recordist, exactly or possibly, ECO-test included (rule a).
                        A held person is every name of their group in create_splits.people. A login or name
                        that is a held given name and a surname initial takes the account out when one of its
                        files is in a country of that recordist, a country is not known, or one of its files
                        matches a recording of the project by fingerprint. Any word of a held name of three
                        letters or more can be the given name, so a name written surname first is read too
  d_no_place            an iNaturalist file with no coordinates (rule d)
  c_outing              same species and date within 5 km of a held recording, 30 km when obscured; 3 days
                        and 30 km against held recordings longer than 60 s (rule c)
  c_margin              the file alone: same species within 3 days and 30 km of any held recording; within
                        1 day and by country where a place is missing
  no_fingerprint        the file has no fingerprint (no whole 5 s window, or it did not decode), so rule b
                        cannot see it
  b_fingerprint         it fingerprint-matches a held recording (rule b)
  account_*             its whole account is out: a rule c hit, a confirmed copy, an uncleared home range
  copy_of_removed       byte-identical to a file one of the leak rules removed
  copy_of_train         it fingerprint-matches a fold-1 train or ECO-train recording (the existing copy is kept)
  byte_identical_copy   a second copy of a file already kept (the lowest id of a sha256 group stays; where
                        a source gives no sha256, the hash of the decoded audio stands in for it)
  copy_of_new           a fingerprint copy of a kept file of another account, on the evidence a link needs
                        (the lowest id stays)
  removed_before        with --freeze: a file the earlier run screened and removed, which no rule hits now
  new_row_held_hit      with --freeze: a new file of an account with frozen rows, when new files alone are
                        what takes the account out (a name, an outing, a confirmed copy, a home range)
  new_row_species_conflict  with --freeze: a new file with the bytes of a frozen row and another species
  would_link_frozen_dev with --freeze: a new file that would join or link to a dev unit of the frozen rows
  dev_matches_train     a dev file that fingerprint-matches a selected training file of another unit
  listed_by_hand        an id of the hand list (--drop-ids, experiments/expand_data/drop_ids.txt): removed
                        whatever the rules say. A frozen selected row in the list stops the run.

Accounts are then linked into recordist units (a confirmed copy, a shared outing, a byte-identical file, a
shared name, a joint credit), 15% of the iNaturalist observer units go to the dev part by a seeded hash,
and every (source, part, species) gets a seeded order of observer rounds. The cap per species and the dev
limit are not applied here.

A fingerprint pair links two accounts, or names an account as an existing training recordist, only at a
score of 0.30 or more or when date and place both agree: a wrong link merges two people. An account stays
out of the dev part, without being linked, when its login or name may be a training recordist's or that of
a person of the kept xeno-canto or BioAcoustica rows, and when one of its files shares a date and a place
(5 km, any species) with a training recording; a dev unit that shares them with a selected training file
moves to the training part. An iNaturalist account also stays out of the dev part, as its own unit, when
two or more of its files match training recordings by fingerprint, whatever their date and place, or when
one of its files has a lone hit against a held recording: too little to name its owner, enough not to
measure on it.

The unit column holds one string per linked unit. A unit that is an existing fold-1 train or ECO-train
recordist carries that person's name exactly as the existing records have it, and is never in the dev
part; any other unit carries its first account key (inat:<login>, ba:<key>, xc:<key>). Two existing
recordists are never one unit: a link that would join them is refused and listed. No unit has the name
key of a held recordist.

A fingerprint pair is a confirmed copy when it agrees in date (3 days) or place (30 km). Against the held
set alone, two files of one account that match recordings of one held recordist are confirmed copies too
when those are two different held recordings (--two-hits files drops that last condition). An xeno-canto
account that is itself an existing training recordist is exempt from this clause.

A fingerprint covers the first 60 s of a file. A BioAcoustica tape that trains from a 60 s span further
in has a second fingerprint, of that span, made from the span's stored windows; a hit on either counts.

--freeze FILE takes an earlier selection.csv, and --freeze-removed FILE the removed.csv written with it:
the selected rows are written back as they are and are never removed or drawn again, the files that run
screened and removed stay removed, and the run only adds files that run did not screen, none of them dev.
A file whose reported rule there is not_downloaded or no_fingerprint was not screened: those two rules
say what was on disk, not what the file is, so the file is screened afresh. The ceiling on lone
fingerprint hits looks at a source only once all its files are on disk; with --freeze the threshold is
the frozen run's (--freeze-threshold, 0.0825 unless given), the ceiling moves nothing, and the report
says what it would have chosen.

A frozen row is judged as its run judged it: by the rows that run acted on, with the name rule and the
byte-identical test of that run. What new files alone say against a frozen row or its account takes out
the new files and is reported; the frozen row stays, and the run goes on. Such files carry
new_row_held_hit, new_row_species_conflict or would_link_frozen_dev in removed.csv, and a later run does
not count their evidence against a frozen row either. What the rules of today would change in the frozen
rows is listed in the report and not applied.

When that happens (an account with frozen rows gains such evidence, a new file goes as new_row_held_hit, or
a link is left out because only new files carry it) the three files are still written and the run ends
with exit code 3, which nothing else here uses: a person looks before anything trains on the selection.

Reruns chain. The next rerun freezes the selection.csv and the removed.csv that the previous rerun wrote,
the pair the caches were built from, and never an older pair: the rows a rerun added are frozen rows of
the next one, and its removed.csv carries the marks above.

Held rows are read for exclusion only: id, recordist, date, place, species, genus and duration. Their
temperature is never read, and no held id, species or label is written to experiments/. Pair-level detail
that names held ids stays under data/.cache/expand/screen/, which no trainer or scorer reads.

Audio is untrusted. This script never opens an audio file: fingerprints come from the stores under
data/.cache/expand/fp/, and a file missing from its store is fingerprinted by data/fingerprint.py (ffmpeg
only, local files only), which is why the script is run with -I.

Writes experiments/expand_data/leak_report.json, selection.csv and removed.csv. Two runs on the same
inputs give the same bytes.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import date as _date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import create_splits as cs  # noqa: E402
import fetch_bioacoustica as fb  # noqa: E402
import fetch_common as fc  # noqa: E402
import fetch_inat as fi  # noqa: E402

csv.field_size_limit(10**9)

OUT = REPO / "experiments" / "expand_data"
WORK = HERE / ".cache" / "expand" / "screen"
FP_ROOT = HERE / ".cache" / "expand" / "fp"
GATE = OUT / "fingerprint_gate.json"
DROP = OUT / "drop_ids.txt"       # the hand list: ids removed whatever the rules say
# with --freeze: the report keys that say a late file brings evidence against a frozen row. The files are
# written and the run ends with HOLD_EXIT, a code nothing else here uses, so that a person looks first.
HOLD_KEYS = ("frozen_accounts_with_evidence_from_new_files", "new_files_removed_as_new_row_held_hit",
             "links_left_out_because_only_new_files_carry_them")
HOLD_EXIT = 3

SEED = 20261209
DEV_SHARE = 0.15                  # D11
MIN_RATE = 44_100                 # D15
MIN_SECONDS = 4.9                 # D15
OUTING_KM = 5.0                   # rule c
WIDE_KM = 30.0                    # rule c against long held recordings; a copy's place agreement; a cleared range
WIDE_DAYS = 3
OBSCURED_EXTRA_KM = 25.0          # an obscured iNaturalist place is off by up to about this: 5 km becomes 30 km
LONG_S = 60                       # the shards and the fingerprint hold the first 60 s
RANGE_MIN_ROWS = 3                # home range: at least this many of a held recordist's located rows covered
RANGE_SHARE = 0.5                 # ... and at least this share of them
LONE_CEILING = 0.02               # files removed by a lone fingerprint hit, per source
LINK_SCORE = 0.30                 # a fingerprint pair links two accounts at this score, or on date and place both
DEV_TRAIN_FILES = 2               # files of an account matching training recordings that keep it out of dev
MATCHES_TRAINING = "two or more files match training recordings by fingerprint"
LONE_HELD_HIT = "a file with a lone fingerprint hit against a held recording"
NEW_PEOPLE = "possible name match to a person of the new xeno-canto or BioAcoustica rows"
MARGIN_DAYS = 1                   # rule c's file-level margin where a place is missing
INITIALS_MAX = 4                  # letters after a given name that can still stand for the surnames
TEMP_RANGE = (0.0, 50.0)          # a thermometer reading outside it is not taken
TEMP_SPREAD = 5.0                 # start and end further apart than this: no mean
SPAN_STORE = "new_bioacoustica_span"
FROZEN_THRESHOLD = 0.0825         # the fingerprint threshold of the published selection: --freeze keeps it
# rules that say what was on disk, not what the file is: a file whose reported rule is one of them was not
# screened, and a later run screens it afresh
TRANSIENT = ("not_downloaded", "no_fingerprint")
# rules of a run with frozen rows for a file whose evidence speaks against a frozen row: the file goes, the
# frozen row stays, and no later run counts that evidence against a frozen row either
SET_ASIDE = ("new_row_held_hit", "new_row_species_conflict", "would_link_frozen_dev")
ALTERED_FLAG = "altered_audio_mentioned"
LOSSLESS = re.compile(r"^(pcm_|flac$|alac$)")
INAT, BA, XC, GBIF, COMMONS = "inaturalist", "bioacoustica", "xeno-canto", "gbif", "commons"
SOURCES = (INAT, BA, XC, GBIF, COMMONS)
# sources whose uploader is a login: rule d and the home range apply to them. GBIF sound datasets
# (data/fetch_more.py) are screened as one: several credit a platform user id, not a name
LOGIN_SOURCES = (INAT, GBIF, COMMONS)          # Wikimedia Commons credits uploaders, often by user name
# "two (b) hits against one held recordist": "recordings" = two files of one account match two different
# recordings of one held recordist; "files" = two files are enough, even against one held recording.
# An xeno-canto account that is itself an existing training recordist is never taken out by this clause:
# the split keeps recordists apart, so that person is no held recordist. Its hit files still go by rule b.
TWO_HITS = "recordings"
# links between accounts, strongest first: who an account is, then what it shares with another
LINK_ORDER = ["name of a training recordist", "joint credit", "same name", "same display name",
              "byte-identical file", "confirmed copy of a training recording", "confirmed copy between accounts",
              "shared outing"]
# D14: the tapes credited to Fer Willemse (1986 to 1989) are not the held Luc Willemse (2024 to 2025)
CLEARED_POSSIBLE = {("willemse_f", "Luc Willemse")}

RULES = ["not_downloaded", "not_class_species", "licence", "low_rate", "short", "altered_audio", "no_person",
         "byte_identical_species_conflict", "a_name", "d_no_place", "c_outing", "c_margin", "no_fingerprint",
         "b_fingerprint", "account_c_outing", "account_confirmed_copy", "account_home_range", "copy_of_removed",
         "copy_of_train", "byte_identical_copy", "copy_of_new", "removed_before", "new_row_held_hit",
         "new_row_species_conflict", "would_link_frozen_dev", "dev_matches_train", "listed_by_hand"]
LEAK_RULES = ("a_name", "c_outing", "c_margin", "b_fingerprint", "account_c_outing", "account_confirmed_copy",
              "account_home_range", "new_row_held_hit")
# the stretch of audio a fingerprint covers, per source
COVERAGE = {INAT: "the first 60 s of the file", XC: "the first 60 s of the file",
            BA: "the first 60 s of the tape, and the chosen 60 s span when that span does not start the tape",
            GBIF: "the first 60 s of the file", COMMONS: "the first 60 s of the file"}
SELECTION_COLUMNS = ["recording_id", "source", "part", "priority", "species", "unit", "licence", "rights_holder",
                     "url", "lossless", "temp_start_c", "temp_end_c", "temp_mean_c", "temp_parsed", "lamp_lit", "sun",
                     "caged"]
REMOVED_COLUMNS = ["recording_id", "source", "account", "rule", "all_rules"]


def log(*a, **k):
    print(*a, **{**k, "flush": True})


# ----------------------------------------------------------------------------- small helpers

def num(v):
    try:
        x = float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def day(s):
    """A date string as a day number, or None when it is not a full date."""
    try:
        return _date.fromisoformat((s or "").strip()[:10]).toordinal()
    except ValueError:
        return None


def place(lat, lon):
    la, lo = num(lat), num(lon)
    return (la, lo) if la is not None and lo is not None else None


def name_keys(name):
    """create_splits name keys of a credit and of each person in it."""
    return {cs.name_key(p) for p in [name] + cs.JOINT.split(name) if p and p.strip()}


def seeded(*parts):
    """A number in [0, 1) from the seed and the parts: the same on every machine and run."""
    h = hashlib.sha256("|".join([str(SEED), *map(str, parts)]).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


_PAIRS = ("а a б b в v г g д d е e ё e ж zh з z и i й y к k л l м m н n о o п p р r с s т t у u ф f х kh "
          "ц ts ч ch ш sh щ shch ы y э e ю yu я ya є ye і i ї yi ґ g ђ dj ј j љ lj њ nj ћ c џ dz ў u "
          "α a β v γ g δ d ε e ζ z η i θ th ι i κ k λ l μ m ν n ξ x ο o π p ρ r σ s ς s τ t υ y φ f χ ch ψ ps "
          "ω o").split()
TRANSLIT = {**dict(zip(_PAIRS[::2], _PAIRS[1::2])), "ъ": "", "ь": ""}
MARKED = "йёїў"                   # one letter each; taken apart they are и, е, і, у and a mark


def latin(name, marked=True):
    """A name with its Cyrillic and Greek letters written in Latin ones, by one fixed table ('Тимур Гаврилов'
    gives 'timur gavrilov'). A name with no such letter comes back as it is. marked: й, ё, ї and ў are read by
    the table (y, e, yi, u), which has to happen before the name is taken apart into letters and marks;
    without it they are read as the bare letter (i, e, i, u), as the published selection read them."""
    text = name or ""
    if marked:
        whole = unicodedata.normalize("NFC", text)
        if any(ch.lower() in MARKED for ch in whole):
            text = "".join(TRANSLIT[ch.lower()] if ch.lower() in MARKED else ch for ch in whole)
    apart = unicodedata.normalize("NFD", text)
    if not any(ch.lower() in TRANSLIT for ch in apart):
        return text
    return "".join(TRANSLIT.get(ch.lower(), ch) for ch in apart)


def readings(name, wide=True):
    """The Latin readings of a name that the name rule compares: the table's and the bare-letter one
    ('Сергей' is 'sergey' and 'sergei'). Without `wide`, the bare-letter reading alone: the rule as the
    published selection was screened with it."""
    bare = latin(name, marked=False)
    return [bare] if not wide or latin(name) == bare else [bare, latin(name)]


def other_script(name):
    """'latin' when latin() rewrote a letter of the name, 'unread' when a letter is left that the name
    rule cannot read (another script), else ''."""
    text = unicodedata.normalize("NFD", name or "")
    rest = unicodedata.normalize("NFKD", latin(name).translate(cs.SPELL))
    if any(ch.isalpha() and not ch.isascii() for ch in rest):
        return "unread"
    return "latin" if any(ch.lower() in TRANSLIT for ch in text) else ""


def thaw(row):
    """A row of an earlier selection.csv with its numbers as numbers: written back, it is the same text."""
    out = dict(row)
    for k in ("priority", "lossless", "temp_parsed", "lamp_lit", "sun", "caged"):
        if out.get(k) not in ("", None):
            out[k] = int(out[k])
    return out


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


class Links:
    """Union-find over account keys that remembers why two were joined.

    A node named 'train:<person>' is an existing training recordist. Two of those are two people, so a join
    that would put two of them in one group is refused and listed: links are applied strongest first
    (LINK_ORDER, then by name), which makes the result independent of the order they were proposed in."""

    def __init__(self):
        self.parent, self.why, self.refused, self._done = {}, [], [], 0
        self.by, self.left = {}, {}

    def add(self, a):
        self.parent.setdefault(a, a)

    def join(self, a, b, reason, by=()):
        """by: with frozen rows, the new files that carry this link. A link that a row of the frozen run
        carries too is given without it, and then it is that run's link whatever else carries it."""
        self.add(a)
        self.add(b)
        if a != b:
            w = (reason, *sorted((a, b)))
            self.why.append(w)
            if not by:
                self.by[w] = None
            elif self.by.get(w, set()) is not None:
                self.by[w] = self.by.get(w, set()) | set(by)

    def set_aside(self, guarded):
        """With frozen rows: a link that only new files carry may not reach a guarded account (one of a
        frozen dev unit). Such a link is left out of the groups; returns {link: the files that carry it}.
        A link is left out when, by the links of the frozen run's rows alone, its two ends are in two
        groups and one of the two holds a guarded account. No left-out link moves an account into or out
        of such a group, so which links go does not depend on the order they are looked at in."""
        fresh = {w: ids for w, ids in self.by.items() if ids}
        self.left, self._done = fresh, -1
        roots = {self.find(a) for a in guarded}
        self.left = {w: set(ids) for w, ids in sorted(fresh.items())
                     if self._find(w[1]) != self._find(w[2]) and {self._find(w[1]), self._find(w[2])} & roots}
        self._done = -1
        return dict(self.left)

    def _find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def _settle(self):
        if self._done == len(self.why):
            return
        self.parent = {a: a for a in self.parent}
        self.refused = []
        person = {a: a.startswith("train:") for a in self.parent}
        rank = {r: n for n, r in enumerate(LINK_ORDER)}
        for reason, a, b in sorted(set(self.why) - set(self.left),
                                   key=lambda w: (rank.get(w[0], len(rank)), w[1], w[2])):
            ra, rb = self._find(a), self._find(b)
            if ra == rb:
                continue
            if person[ra] and person[rb]:
                self.refused.append((reason, a, b))
                continue
            lo, hi = min(ra, rb), max(ra, rb)
            self.parent[hi] = lo
            person[lo] = person[ra] or person[rb]
        self._done = len(self.why)

    def find(self, a):
        self.add(a)
        self._settle()
        return self._find(a)

    def groups(self):
        self._settle()
        out = defaultdict(set)
        for a in self.parent:
            out[self._find(a)].add(a)
        return out


# ----------------------------------------------------------------------------- the project's own tables

HELD_KEEP = ("recording_id", "recordist", "date", "lat", "lon", "country", "species", "genus", "duration_s")


def trainer_unit(person):
    """model/train_flagship.py `recordist`: every credit holding Poveda is one recordist."""
    return fc.POVEDA if fc.POVEDA in person else person


def load_project(records=HERE / "records.csv", split_path=HERE / "splits" / "exp1_fold1.csv",
                 eco_records=HERE / ".cache" / "eco" / "records.csv",
                 eco_meta=HERE / ".cache" / "eco" / "meta" / "recording_metadata.csv"):
    """The held set, the training set and the ids no selection may hold.

    held: one dict per fold-1 val or test row and per ECO-test row, with HELD_KEEP only (never a
    temperature), plus `set` (val, test, eco_test), `unit` (the recordist as the scorer groups them), `day`,
    `place`, `long` (over 60 s) and `fp` (store name, key). train: one dict per fold-1 train and ECO-train
    row with id, person (the string the trainer's records carry), species, genus, day, place and fp.
    """
    split = {r["recording_id"]: r["split"] for r in read_csv(split_path)}
    held, train, eligible_names, all_names = [], [], set(), set()
    raw_train = []
    with open(records, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            all_names.add(r["recordist"])
            if r["eligible"] == "True":
                eligible_names.add(r["recordist"])
            s = split.get(r["recording_id"], "")
            if s in ("val", "test"):
                r = {k: r[k] for k in HELD_KEEP}             # nothing else of a held row is kept
                r["set"] = s
                held.append(r)
            elif s == "train":
                raw_train.append({k: r[k] for k in ("recording_id", "recordist", "date", "lat", "lon", "country",
                                                    "species", "genus")})
    with redirect_stdout(io.StringIO()):
        person = cs.people(eligible_names)                    # the labels create_splits.load_rows gives
        group = cs.people(all_names)                          # every spelling and joint credit of one person

    def label(n):
        return fc.POVEDA if fc.POVEDA in n else group.get(n, n)
    held_names = {r["recordist"] for r in held}
    if any(fc.POVEDA in n for n in held_names):
        held_names |= {n for n in all_names if fc.POVEDA in n}
    # a held person is every name of their group: a spelling or a joint credit that only dropped rows
    # carry is that person too
    held_labels = {label(n) for n in held_names}
    held_names |= {n for n in all_names if label(n) in held_labels}
    for r in held:
        r["unit"] = trainer_unit(person.get(r["recordist"], r["recordist"]))
        r["fp"] = ("held_xc", r["recording_id"])
    for r in raw_train:
        train.append({"id": r["recording_id"], "person": person.get(r["recordist"], r["recordist"]),
                      "name": r["recordist"], "species": r["species"], "genus": r["species"].split()[0],
                      "day": day(r["date"]), "place": place(r["lat"], r["lon"]), "country": r["country"],
                      "set": "fold1_train",
                      "fp": ("xc_train", r["recording_id"])})
    eco_ids, eco_country = set(), {}
    if eco_meta and Path(eco_meta).exists():                  # the country of an ECO recording: its place when
        with open(eco_meta, newline="", encoding="utf-8-sig") as f:      # it has no coordinates
            eco_country = {"ECO" + r["recording_id"]: r["country_code"] for r in csv.DictReader(f)}
    if eco_records and Path(eco_records).exists():
        with open(eco_records, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                eco_ids.add(r["recording_id"])
                r["country"] = eco_country.get(r["recording_id"], "")
                if r["eco_part"] == "test":
                    h = {k: r[k] for k in HELD_KEEP}
                    h.update(set="eco_test", unit=r["recordist"], fp=("eco_test", r["file_name"]))
                    held.append(h)
                    held_names.add(r["recordist"])
                else:
                    train.append({"id": r["recording_id"], "person": r["recordist"], "name": r["recordist"],
                                  "species": r["species"], "genus": r["species"].split()[0],
                                  "day": day(r["date"]), "place": place(r["lat"], r["lon"]),
                                  "country": r["country"], "set": "eco_train",
                                  "fp": ("eco_train", r["recording_id"])})
    for h in held:
        h["id"] = h.pop("recording_id")
        h["genus"] = h["species"].split()[0] if h["species"] else h["genus"]
        h["day"], h["place"] = day(h["date"]), place(h["lat"], h["lon"])
        h["long"] = (num(h["duration_s"]) or 0) > LONG_S
    blocked = {i: s for i, s in split.items() if s != "train"}
    blocked.update({h["id"]: "eco_test" for h in held if h["set"] == "eco_test"})
    where = defaultdict(set)                                  # a held person -> the countries of their held rows
    for h in held:
        where[label(h["recordist"])].add(h.get("country") or "")
    held_countries = {n: sorted(where.get(label(n), {""})) for n in held_names}
    return {"held": held, "train": train, "held_names": held_names, "held_countries": held_countries,
            "blocked": blocked,
            "existing": set(split) | eco_ids, "classes": sorted({t["species"] for t in train
                                                                 if t["set"] == "fold1_train"})}


# ----------------------------------------------------------------------------- candidates

def load_manifest(path, state=None):
    """Rows of a download manifest. A listing.csv becomes a manifest when its state.jsonl is given
    (fetch_common.merge_state, as the fetch scripts' own `manifest` step)."""
    rows = read_csv(path)
    missing = [c for c in fc.COMMON_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} lacks the columns {missing}")
    if state:
        st = fc.load_state(Path(state))
        rows = [{k: ("" if v is None else str(v)) for k, v in fc.merge_state(r, st.get(r["recording_id"])).items()}
                for r in rows]
    return rows


def _flags(r):
    return frozenset(f for f in (r.get("flags") or "").split(";") if f)


def _common(r, source):
    return {"id": r["recording_id"], "source": source, "species": r["species_mapped"],
            "genus": r["species_mapped"].split()[0] if r["species_mapped"] else "",
            "date": r["date"], "day": day(r["date"]), "place": place(r["lat"], r["lon"]),
            "country": r["country"],
            "licence": r["licence"], "rights_holder": r["rights_holder"], "url": r["source_record_url"],
            "sha256": r["sha256"], "file_name": r["file_name"], "bytes": r["bytes"],
            "lossless": bool(LOSSLESS.match(r["codec"] or "")), "sample_rate": num(r["sample_rate"]),
            "duration_s": num(r["duration_s"]), "status": r["status"], "flags": _flags(r),
            "known": r.get("known_recordist", ""), "listed_held": (r.get("held_match") or "").split(":")[0],
            "fp_key": r["file_name"], "row": r}


def inat_candidates(rows):
    out = []
    for r in rows:
        if not r["species_mapped"]:
            continue
        c = _common(r, INAT)
        login = r.get("inat_login") or ""
        c.update(account=r["recordist_key"] or f"inat:{login.lower()}", login=login,
                 names=[r.get("inat_user_name") or "", r["recordist"], r["rights_holder"]],
                 persons=[r["inat_user_name"]] if r.get("inat_user_name") else [],
                 has_user_name=bool((r.get("inat_user_name") or "").strip()),
                 obscured=r.get("obscured") == "True" or "obscured" in c["flags"], store="new_inat")
        out.append(c)
    return out


def gbif_candidates(rows, source=GBIF, store="new_gbif"):
    """Rows of a GBIF sound-dataset manifest (data/fetch_more.py). The account is the dataset and the person
    credited for the file (the media creator, else recordedBy); a file that credits nobody is its own account."""
    out = []
    for r in rows:
        if not r["species_mapped"]:
            continue
        c = _common(r, source)
        names = [r["recordist"], r["rights_holder"], r.get("recorded_by") or "", r.get("creator") or ""]
        named = bool((r["recordist"] or "").strip()) and not re.fullmatch(r"user \d+", r["recordist"].strip(), re.I)
        c.update(account=r["recordist_key"] or f"{source}:none/{c['id']}", login="",
                 names=[n for n in names if n], persons=fc.split_credit(r["recordist"]) if named else [],
                 has_user_name=named, obscured=False, store=store)
        out.append(c)
    return out


def no_person(r):
    """A BioAcoustica row that names no person: no author and no rights holder, an organisation, or a
    citation of a published work (a year in the credit)."""
    who = r["recordist"]
    return not who.strip() or bool(fb.ORGANISATION.search(who)) or bool(re.search(r"\d{4}", who))


def ba_candidates(rows, spans=None):
    """Every BioAcoustica row on a class species, and every downloaded row (some were fetched for their
    thermometer reading alone). spans: recording id -> where the 60 s span that trains starts in the tape,
    in seconds (the prepare step's spans.csv). span_key is '' when the span starts the tape, the key of
    the span's own fingerprint when it does not, None when the tape has no span on record."""
    out = []
    for r in rows:
        if not r["species_mapped"] and r["status"] != "ok":
            continue
        c = _common(r, BA)
        people = [p for credit in (r.get("author") or "", r["rights_holder"]) for p in fc.split_credit(credit)
                  if not fb.ORGANISATION.search(p)]
        nobody = no_person(r) or not r["recordist_key"]
        # a row with no person is its own account: what one such row does says nothing about the next
        c.update(account=f"ba:none/{c['id']}" if nobody else "ba:" + r["recordist_key"], login="", names=people,
                 persons=[] if nobody else fc.split_credit(r["recordist"]),
                 has_user_name=True, obscured=False, store="new_bioacoustica", no_person=nobody, span_key="")
        if spans is not None and c["species"] and r["status"] == "ok":
            start = spans.get(c["id"])
            c["span_key"] = None if start is None else f"{c['id']}@{start}" if num(start) else ""
        out.append(c)
    return out


def xc_complete(xc_dir, window=None, max_windows=None):
    """Ids of the xeno-canto subset whose shards are complete, the clips rows of those ids, and id ->
    native rate. A recording is complete when clips.csv lists every window decoded.csv says it has."""
    import prepare_data as pd
    window = window or pd.WINDOW
    max_windows = max_windows or pd.MAX_S // pd.WINDOW_S
    xc_dir = Path(xc_dir)
    clips = pd.read_appended(xc_dir / "clips.csv")
    decoded = {d["recording_id"]: d for d in pd.read_appended(xc_dir / "decoded.csv")}
    have = Counter(c["recording_id"] for c in clips)
    done, rate = set(), {}
    for rid, d in decoded.items():
        try:
            want = min(int(d["n_samples_44k"]) // window, max_windows)
            shard = xc_dir / "spectrograms" / f"spec_{int(d['shard']):05d}.npy"
            rate[rid] = int(d["native_sr"])
        except (KeyError, TypeError, ValueError):             # a row cut short by a writer still at work
            continue
        if want > 0 and have[rid] == want and shard.exists():
            done.add(rid)
    return done, [c for c in clips if c["recording_id"] in done], rate


def decoded_hashes(xc_dir):
    """id -> the sha256 and the length of the decoded audio (decoded.csv). It stands in for the sha256 of
    the file where the source gives none: two uploads of one file decode to the same samples."""
    import prepare_data as pd
    return {d["recording_id"]: f"{d['sha256_native']}:{d['n_samples_native']}"
            for d in pd.read_appended(Path(xc_dir) / "decoded.csv")
            if len(d.get("sha256_native") or "") == 64 and d.get("n_samples_native")}


def xc_candidates(rows, done=(), rate=None, failed=(), decoded=None):
    """failed: ids the prepare step gave up on. They are settled, as the finished ones are.
    decoded: decoded_hashes of the finished ones."""
    out = []
    for r in rows:
        rid = r["recording_id"]
        out.append({
            "id": rid, "source": XC, "species": r["species"], "genus": r["species"].split()[0],
            "date": r["date"], "day": day(r["date"]), "place": place(r["lat"], r["lon"]),
            "country": r["country"],
            "licence": fc.licence_code(r["license"]), "rights_holder": r["recordist"],
            "url": f"https://xeno-canto.org/{rid[2:]}", "sha256": "", "file_name": "", "bytes": "",
            "decoded": (decoded or {}).get(rid, "") if rid in done else "",
            "lossless": r["audio_format"] != "audio/mpeg", "sample_rate": (rate or {}).get(rid),
            "duration_s": num(r["duration_s"]),
            "status": "ok" if rid in done else "failed: prepare" if rid in failed else "pending",
            "flags": frozenset(), "known": "", "listed_held": "", "fp_key": rid, "row": r,
            "account": "xc:" + cs.name_key(r["recordist"]), "login": "", "names": [r["recordist"]],
            "persons": [r["recordist"]], "has_user_name": True, "obscured": False, "store": "new_xc"})
    return out


# ----------------------------------------------------------------------------- fingerprints

def fingerprint_state(cands, fp_root=FP_ROOT):
    """Set c['fp'] on every candidate: 'ok', 'none' (not in its store, or stored for another file size),
    'too_short' (no whole 5 s window) or 'failed'. A tape whose training span does not start the tape
    needs the fingerprint of that span as well; a tape with no span on record has none."""
    import fingerprint as fp
    stores = {}

    def store(name):
        if name not in stores:
            p = Path(fp_root) / name
            stores[name] = fp.Store(p) if (p / "meta.json").exists() else None
        return stores[name]
    for c in cands:
        s = store(c["store"])
        i = s.at.get(c["fp_key"]) if s else None
        if i is None or (c["bytes"] not in ("", None) and s.rows[i]["bytes"] != str(c["bytes"])):
            c["fp"] = "none"
        elif int(s.rows[i]["frames"]) > 0:
            c["fp"] = "ok"
        else:
            c["fp"] = "too_short" if s.rows[i]["note"] == "too_short" else "failed"
        key = c.get("span_key", "")
        if c["fp"] == "ok" and key != "":
            s = store(SPAN_STORE)
            i = s.at.get(key) if (s and key) else None
            if i is None:
                c["fp"] = "none"
            elif int(s.rows[i]["frames"]) == 0:
                c["fp"] = "too_short" if s.rows[i]["note"] == "too_short" else "failed"


def update_stores(cands, audio_dirs, xc_dir, fp_root=FP_ROOT, work=WORK, workers=3, ba_dir=None):
    """Fingerprint every downloaded candidate that its store does not hold yet. Audio goes through
    data/fingerprint.py (ffmpeg only); the xeno-canto subset comes from its finished shards. A BioAcoustica
    span that does not start its tape is fingerprinted from its finished shards too: they hold the very
    windows that train, and fingerprint.py reads a file from its start only."""
    import fingerprint as fp
    moved = sorted((c for c in cands if c.get("span_key")), key=lambda c: natural(c["id"]))
    if moved and ba_dir:
        done, clips, _ = xc_complete(ba_dir)
        jobs = [("shard", c["span_key"], c["id"], "") for c in moved if c["id"] in done]
        if jobs:
            snap = Path(work) / "ba_clips_snapshot.csv"
            write_csv(snap, list(clips[0].keys()), clips)
            log(f"fingerprints, {BA} spans:")
            fp.build(fp.Store(Path(fp_root) / SPAN_STORE), jobs, (str(Path(ba_dir) / "spectrograms"), str(snap)),
                     workers, log=log)
    for source, name in ((INAT, "new_inat"), (BA, "new_bioacoustica"), (GBIF, "new_gbif"), (COMMONS, "new_commons")):
        paths = []
        dirs = audio_dirs.get(source) or []
        dirs = [dirs] if isinstance(dirs, (str, Path)) else list(dirs)
        for c in cands:
            if c["source"] == source and c["status"] == "ok" and c["file_name"]:
                for d in dirs:                       # several folders: the first that holds the file
                    p = Path(d) / c["file_name"]
                    if p.is_file() and str(p.stat().st_size) == str(c["bytes"]):
                        paths.append(p)
                        break
        if paths:
            log(f"fingerprints, {source}:")
            fp.build(fp.Store(Path(fp_root) / name), fp.audio_jobs(paths), None, workers, log=log)
    done, clips, _ = xc_complete(xc_dir)
    ids = sorted(c["id"] for c in cands if c["source"] == XC and c["id"] in done)
    if ids:
        snap = Path(work) / "xc_clips_snapshot.csv"
        write_csv(snap, list(clips[0].keys()), clips)
        log(f"fingerprints, {XC}:")
        fp.build(fp.Store(Path(fp_root) / "new_xc"), fp.shard_jobs(ids),
                 (str(Path(xc_dir) / "spectrograms"), str(snap)), workers, log=log)


MATCH_COLUMNS = ["a", "b", "score", "lag_s"]
CHUNK_PAIRS = 1_500_000


def score_stores(q_path, r_path, q_keys, r_keys, q_genus, r_genus, q_group=None, r_group=None, same=False,
                 threshold=None, workers=3, cache=None):
    """Pairs of (query key, reference key, score, lag in seconds) at or above the threshold.

    Queries are the live entries of the query store named in q_keys, references likewise. A query is
    scored against every reference of its genus plus the 20 nearest by coarse spectrum
    (fingerprint.candidates). q_group and r_group map a key to a group (an account): a pair inside one group
    is not scored. same=True says the two stores are one: each unordered pair is scored once and a file is
    never scored against itself. The result is kept in `cache` and reused while the entries, the threshold
    and the fingerprint's settings are the same.
    """
    import fingerprint as fp
    from dataclasses import asdict
    threshold = fp.THRESHOLD if threshold is None else threshold
    q, r = fp.Store(q_path), (None if same else fp.Store(r_path))
    r = q if same else r
    ql = [i for i in q.live() if q.rows[i]["key"] in q_keys]
    rl = [i for i in r.live() if r.rows[i]["key"] in r_keys]
    sig = hashlib.sha256(json.dumps({
        "layout": asdict(q.layout), "settings": asdict(fp.SETTINGS), "threshold": threshold, "same": same,
        "q": sorted((q.rows[i]["key"], q.rows[i]["bytes"], q.rows[i]["frames"], q_genus.get(q.rows[i]["key"], ""),
                     (q_group or {}).get(q.rows[i]["key"], "")) for i in ql),
        "r": sorted((r.rows[i]["key"], r.rows[i]["bytes"], r.rows[i]["frames"], r_genus.get(r.rows[i]["key"], ""),
                     (r_group or {}).get(r.rows[i]["key"], "")) for i in rl)}, sort_keys=True).encode()).hexdigest()
    if cache and Path(cache).exists() and Path(str(cache) + ".key").exists() \
            and Path(str(cache) + ".key").read_text().strip() == sig:
        rows = [(m["a"], m["b"], float(m["score"]), float(m["lag_s"])) for m in read_csv(cache)]
        log(f"  {Path(cache).name}: {len(rows)} pairs (kept from an earlier run)")
        return rows
    rows = []
    if ql and rl:
        qg = [q_genus.get(q.rows[i]["key"], "") for i in ql]
        rg = [r_genus.get(r.rows[i]["key"], "") for i in rl]
        cand = fp.candidates(qg, q.spectra(ql), rg, r.spectra(rl), q.layout)
        rl_a = np.asarray(rl, dtype=np.int64)
        groups = sorted({*(q_group or {}).values(), *(r_group or {}).values()})
        gid = {g: n for n, g in enumerate(groups)}
        qa = np.asarray([gid.get((q_group or {}).get(q.rows[i]["key"]), -1) for i in ql])
        ra = np.asarray([gid.get((r_group or {}).get(r.rows[i]["key"]), -2) for i in rl])
        pairs = {}
        if same:
            pos = {int(i): n for n, i in enumerate(ql)}        # store row -> position among the queries
            extra = defaultdict(list)
            for n, c in enumerate(cand):
                me = ql[n]
                refs = rl_a[c[ra[c] != qa[n]]]
                pairs[me] = refs[refs > me]
                for b in refs[refs < me]:                     # a nearest-spectrum pick that points backwards
                    cb = rl_a[cand[pos[int(b)]]] if int(b) in pos else np.zeros(0, dtype=np.int64)
                    if me not in cb:
                        extra[int(b)].append(me)
            for b, more in extra.items():
                pairs[b] = np.unique(np.concatenate([pairs.get(b, np.zeros(0, dtype=np.int64)),
                                                     np.asarray(more, dtype=np.int64)]))
        else:
            for n, c in enumerate(cand):
                pairs[ql[n]] = rl_a[c[ra[c] != qa[n]]]
        pairs = {k: v for k, v in pairs.items() if len(v)}
        total = sum(len(v) for v in pairs.values())
        log(f"  {Path(q_path).name} against {Path(r_path).name}: {len(ql)} queries, {len(rl)} references, "
            f"{total} pairs")
        chunk, size = {}, 0
        chunks = []
        for k in sorted(pairs):
            chunk[k] = pairs[k]
            size += len(pairs[k])
            if size >= CHUNK_PAIRS:
                chunks.append(chunk)
                chunk, size = {}, 0
        if chunk:
            chunks.append(chunk)
        quiet = (lambda *a, **k: None)
        for n, ch in enumerate(chunks, 1):
            part = fp.score_sets(q_path, r_path, q_genus, r_genus, threshold=threshold, workers=workers,
                                 same_key_ok=True, pairs=ch, log=quiet)
            rows.extend((a, b, s, lag) for a, b, s, lag, _ in part)
            log(f"    part {n} of {len(chunks)}: {len(rows)} pairs at or above {threshold} so far")
    rows.sort(key=lambda x: (x[0], x[1]))
    if cache:
        write_csv(cache, MATCH_COLUMNS, [dict(zip(MATCH_COLUMNS, (a, b, f"{s:.4f}", f"{lag:.2f}")))
                                         for a, b, s, lag in rows])
        Path(str(cache) + ".key").write_text(sig + "\n")
        rows = [(m["a"], m["b"], float(m["score"]), float(m["lag_s"])) for m in read_csv(cache)]
    return rows


def all_matches(cands, project, fp_root=FP_ROOT, work=WORK, workers=3):
    """Every fingerprint pair at or above the gate's threshold, as recording ids:
    {'held': [(new id, held id, score)], 'train': [(new id, train id, score)], 'new': [(new id, new id, score)]}.
    Scored: every candidate with a fingerprint, whatever the other rules say about it, so an account's
    evidence is complete. A tape with a span fingerprint is scored through both of its fingerprints: a pair
    found by either counts, at the higher score, and 'span_only' holds, per kind, the pairs that the span
    alone found."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    by_store = defaultdict(list)
    for c in cands:
        if c.get("fp") == "ok" and c["species"]:
            by_store[c["store"]].append((c["fp_key"], c))
            if c.get("span_key"):
                by_store[SPAN_STORE].append((c["span_key"], c))
    new = {s: {"keys": {k for k, _ in v}, "genus": {k: c["genus"] for k, c in v},
               "group": {k: c["account"] for k, c in v}, "id": {k: c["id"] for k, c in v}}
           for s, v in by_store.items()}
    found = {"held": {}, "train": {}, "new": {}}              # pair -> [score by the first 60 s, score by a span]

    def note(kind, a, b, score, span):
        if kind == "new":
            a, b = sorted((a, b), key=natural)
        pair = found[kind].setdefault((a, b), [None, None])
        pair[span] = max(pair[span] or 0.0, score)
    refs = defaultdict(lambda: {"keys": set(), "genus": {}, "id": {}})
    for kind, rows in (("held", project["held"]), ("train", project["train"])):
        for x in rows:
            store, key = x["fp"]
            d = refs[(kind, store)]
            d["keys"].add(key)
            d["genus"][key] = x["genus"]
            d["id"][key] = x["id"]
    for (kind, store), d in sorted(refs.items()):
        if not (Path(fp_root) / store / "meta.json").exists():
            raise SystemExit(f"no fingerprint store {Path(fp_root) / store}")
        for s in sorted(new):
            rows = score_stores(Path(fp_root) / s, Path(fp_root) / store, new[s]["keys"], d["keys"],
                                new[s]["genus"], d["genus"], workers=workers,
                                cache=work / f"matches_{s}__{store}.csv")
            for a, b, sc, _ in rows:
                note(kind, new[s]["id"][a], d["id"][b], sc, s == SPAN_STORE)
    names = sorted(new)
    for i, s in enumerate(names):
        for t in names[i:]:
            rows = score_stores(Path(fp_root) / s, Path(fp_root) / t, new[s]["keys"], new[t]["keys"],
                                new[s]["genus"], new[t]["genus"], new[s]["group"], new[t]["group"],
                                same=(s == t), workers=workers, cache=work / f"matches_{s}__{t}.csv")
            for a, b, sc, _ in rows:
                note("new", new[s]["id"][a], new[t]["id"][b], sc, SPAN_STORE in (s, t))
    out = {k: sorted((a, b, max(x for x in v if x is not None)) for (a, b), v in found[k].items()) for k in found}
    out["span_only"] = {k: sorted((a, b, v[1]) for (a, b), v in found[k].items() if v[0] is None) for k in found}
    return out


# ----------------------------------------------------------------------------- rule a: names

def name_verdict(c, held, wide=True):
    """('held' | 'possible' | '', held name, rule) for a candidate: the strongest reading over its names
    and login, and over what its listing already said. D14's cleared pair is not a match. Cyrillic and
    Greek names are read in Latin letters, in each of their readings (`wide`, see readings)."""
    names = [r for n in c["names"] for r in readings(n, wide)]
    if c["source"] == INAT:
        v = fi.observer_check(held, names, c["login"])
    else:
        v, cleared = ("", "", ""), False
        for p in names:
            for q in ([p] if c["source"] == BA else [p] + [x for x in cs.JOINT.split(p) if x.strip()]):
                m = held.match(q)
                if m[0] == "possible" and (fc.person_key(q), m[1]) in CLEARED_POSSIBLE:
                    cleared = True
                    continue
                if m[0] == "held" or (m[0] and not v[0]):
                    v = m
                if v[0] == "held":
                    break
        if cleared and not v[0]:
            return v
    if v[0] != "held" and c["status"] == "held_recordist":
        return "held", v[1], "listed as a held recordist"
    if not v[0] and c["listed_held"]:
        return c["listed_held"], "", "flagged in the listing"
    return v


def held_matcher(project, wide=True):
    """The name test over the held names (Cyrillic and Greek ones in Latin letters)."""
    return fc.Held({r for n in project["held_names"] for r in readings(n, wide)})


def held_countries(project, wide=True):
    """Held name, as held_matcher has it -> the countries of that person's held rows ('' is a row with none)."""
    return {r: v for n, v in project.get("held_countries", {}).items() for r in readings(n, wide)}


def by_given(people, wide=True):
    """Given name of three letters or more -> (the words that can be the surname, name) of each person of
    two words or more. The first word is the given name, and the surname is the word after it or the last
    one. With `wide` every other word of three letters or more can be the given name as well, with any of
    the rest as the surname: a held name written surname first ('Vandenberg Tomas') is found too."""
    out = defaultdict(list)
    for tokens, name in people:
        if len(tokens) < 2:
            continue
        if len(tokens[0]) >= 3:
            out[tokens[0]].append(((tokens[1], tokens[-1]), name))
        for i in range(1, len(tokens) if wide else 0):
            if len(tokens[i]) >= 3:
                out[tokens[i]].append((tuple(tokens[:i] + tokens[i + 1:]), name))
    return out


def given_and_initial(text, index, wide=True):
    """Names of `index` (by_given) that `text` can be short for: the given name, then the initial of a
    surname, then either no more than INITIALS_MAX letters in all or more of that surname. 'marta_fp' and
    'tomasvini' read as 'Marta Fischer' and 'Tomas Vandenberg' this way."""
    found = set()
    for k in {"".join(fc.tokens(r)) for r in readings(text or "", wide)}:
        for n in range(3, len(k)):
            rest = k[n:]
            for surnames, name in index.get(k[:n], ()):
                if any(rest[0] == s[0] and (len(rest) <= INITIALS_MAX or s.startswith(rest)) for s in surnames):
                    found.add(name)
    return sorted(found)


def copied_accounts(cands, matches):
    """Accounts with a file whose fingerprint matches a recording of the project, held or training."""
    acc = {c["id"]: c["account"] for c in cands}
    return {acc[a] for kind in ("held", "train") for a, _, _ in matches[kind] if a in acc}


def initials_rule(cands, people, countries, copied=(), wide=True):
    """The given-name-and-initial clause of rule a, by account: {account: {held_names, out, why}}. Such a
    match is weak, so a second fact decides: the account is out when one of its files is in a country where
    that held recordist has rows, when the country of a file or of a held row is not known, or when a file
    of the account matches a recording of the project by fingerprint (`copied`): its owner had a hand in
    the project's recordings, whatever the country."""
    index = by_given(people, wide)
    by_acc = defaultdict(list)
    for c in cands:
        by_acc[c["account"]].append(c)
    out, memo = {}, {}
    for acc in sorted(by_acc):
        files = by_acc[acc]
        names = set()
        for t in {t for f in files for t in [f["login"], *f["names"]] if t and t.strip()}:
            if t not in memo:
                memo[t] = given_and_initial(t, index, wide)
            names.update(memo[t])
        if not names:
            continue
        mine = {f["country"] or "" for f in files}
        why = set()
        for name in names:
            theirs = countries.get(name)
            if theirs is None or "" in theirs or "" in mine:
                why.add("a country is not known")
            elif mine & set(theirs):
                why.add("a file in a country where the held recordist has rows")
        if acc in copied:
            why.add("a file of the account matches a recording of the project")
        out[acc] = {"held_names": sorted(names), "out": bool(why),
                    "why": "; ".join(sorted(why)) or "no file in a country where the held recordist has rows"}
    return out


def fingerprint_doubt(by_id, train_ids, lone_ids):
    """iNaturalist accounts whose audio touches the project's recordings: {account: set of reasons}.
    train_ids: the new files that match a training recording at the threshold, whatever their date and
    place; DEV_TRAIN_FILES of them in one account count. lone_ids: the new files with a lone hit against a
    held recording; one counts. Neither names the owner of the account, so it is not linked to anyone;
    it is kept out of the dev part."""
    out = defaultdict(set)
    per = Counter(by_id[i]["account"] for i in train_ids if i in by_id and by_id[i]["source"] == INAT)
    for acc, n in per.items():
        if n >= DEV_TRAIN_FILES:
            out[acc].add(MATCHES_TRAINING)
    for i in lone_ids:
        if i in by_id and by_id[i]["source"] == INAT:
            out[by_id[i]["account"]].add(LONE_HELD_HIT)
    return dict(out)


def loose_train_names(cands, train_matcher, wide=True):
    """Login accounts whose login or name may be a training recordist's: any reading of the name test,
    exact or possible, or a given name followed by a surname initial. Such an account stays out of the dev
    part. It is not made one unit with that recordist: that takes a real link. train_matcher: the name
    test over the people to compare with, the existing training recordists or the people of the new rows."""
    index = by_given(train_matcher.people, wide)
    by_acc = defaultdict(list)
    for c in cands:
        if c["source"] in LOGIN_SOURCES:
            by_acc[c["account"]].append(c)
    out, memo = set(), {}
    for acc, files in by_acc.items():
        key = (files[0]["login"], tuple(sorted({r for f in files for n in f["names"] if n and n.strip()
                                                for r in readings(n, wide)})))
        if key not in memo:
            memo[key] = bool(fi.observer_check(train_matcher, list(key[1]), key[0])[0]
                             or any(given_and_initial(t, index, wide) for t in (key[0], *key[1])))
        if memo[key]:
            out.add(acc)
    return out


# ----------------------------------------------------------------------------- rule c: the same outing

def near(c, h, km):
    """True when candidate c and row h can be within km of each other. With coordinates on both sides it is
    the distance (an obscured place gets OBSCURED_EXTRA_KM more). Without them the countries decide: the
    same country, or one unknown, counts as near."""
    if c["place"] and h["place"]:
        return cs.km(c["place"], h["place"]) <= km + (OBSCURED_EXTRA_KM if c.get("obscured") else 0.0)
    return not c.get("country") or not h.get("country") or c["country"] == h["country"]


def same_place(x, y):
    """Two rows with coordinates, within OUTING_KM of each other (OBSCURED_EXTRA_KM more when a place is
    obscured)."""
    return bool(x["place"] and y["place"] and cs.km(x["place"], y["place"]) <= OUTING_KM + (
        OBSCURED_EXTRA_KM if x.get("obscured") or y.get("obscured") else 0.0))


class Outings:
    """Held (or training) rows by species and day, for rule c."""

    def __init__(self, rows):
        self.same, self.wide = defaultdict(list), defaultdict(list)
        for h in rows:
            if h["day"] is not None and h["species"]:
                self.same[(h["species"], h["day"])].append(h)
                self.wide[h["species"]].append(h)

    def hit(self, c, widen_all=False, located_only=False):
        """The first row that makes c a same-outing hit, with the clause, or (None, '').
        located_only: only pairs with coordinates on both sides count."""
        if c["day"] is None or not c["species"]:
            return None, ""
        for h in self.same.get((c["species"], c["day"]), ()):
            if (not located_only or (c["place"] and h["place"])) and near(c, h, OUTING_KM):
                return h, "same date" if (c["place"] and h["place"]) else "same date, place by country"
        for h in self.wide.get(c["species"], ()):
            if (h.get("long") or widen_all) and abs(h["day"] - c["day"]) <= WIDE_DAYS \
                    and (not located_only or (c["place"] and h["place"])) and near(c, h, WIDE_KM):
                return h, "within 3 days" if (c["place"] and h["place"]) else "within 3 days, place by country"
        return None, ""

    def margin(self, c):
        """The first row inside the file-level margin of c, with the clause, or (None, ''): the same species
        within WIDE_DAYS and WIDE_KM of any row, long or not; where a place is missing, within MARGIN_DAYS
        and by country as near() reads it."""
        if c["day"] is None or not c["species"]:
            return None, ""
        for h in self.wide.get(c["species"], ()):
            apart = abs(h["day"] - c["day"])
            if c["place"] and h["place"]:
                if apart <= WIDE_DAYS and near(c, h, WIDE_KM):
                    return h, "within 3 days and 30 km"
            elif apart <= MARGIN_DAYS and near(c, h, WIDE_KM):
                return h, "within 1 day, place by country"
        return None, ""


# ----------------------------------------------------------------------------- home range

def haversine(a, b):
    """Distances in km between every point of a (n x 2, degrees) and every point of b (m x 2)."""
    a, b = np.radians(np.asarray(a, dtype=np.float64)), np.radians(np.asarray(b, dtype=np.float64))
    dla = a[:, None, 0] - b[None, :, 0]
    dlo = a[:, None, 1] - b[None, :, 1]
    h = np.sin(dla / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(dlo / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def home_ranges(cands, held):
    """One row per (login account, held recordist) where the account covers RANGE_SHARE or more of the
    recordist's located rows, RANGE_MIN_ROWS at least: a held row is covered when a file of the account lies
    within OUTING_KM of it, on any date. The pair is cleared when on some date both recorded and even their
    two nearest places that day are more than WIDE_KM apart (obscured files get OBSCURED_EXTRA_KM more in
    both tests)."""
    hrows = [h for h in held if h["place"]]
    if not hrows:
        return []
    hp = np.asarray([h["place"] for h in hrows])
    hday = np.asarray([h["day"] if h["day"] is not None else -1 for h in hrows])
    units = sorted({(h["unit"]) for h in hrows})
    uid = {u: i for i, u in enumerate(units)}
    hu = np.asarray([uid[h["unit"]] for h in hrows])
    located = np.bincount(hu, minlength=len(units))
    by_acc = defaultdict(list)
    for c in cands:
        if c["source"] in LOGIN_SOURCES and c["status"] == "ok" and c["place"]:
            by_acc[c["account"]].append(c)
    out = []
    for acc in sorted(by_acc):
        files = by_acc[acc]
        ap = np.asarray([c["place"] for c in files])
        extra = np.asarray([OBSCURED_EXTRA_KM if c["obscured"] else 0.0 for c in files])
        aday = np.asarray([c["day"] if c["day"] is not None else -2 for c in files])
        d = np.concatenate([haversine(ap[i:i + 256], hp) for i in range(0, len(ap), 256)])
        covered_row = (d <= (OUTING_KM + extra)[:, None]).any(axis=0)
        covered = np.bincount(hu[covered_row], minlength=len(units))
        for u in np.flatnonzero((covered >= RANGE_MIN_ROWS) & (covered >= RANGE_SHARE * located)):
            cols = np.flatnonzero(hu == u)
            shared = sorted(set(aday.tolist()) & set(hday[cols].tolist()))
            apart, cleared = [], False
            for dd in shared:
                rows_a = np.flatnonzero(aday == dd)
                sub = d[np.ix_(rows_a, cols[hday[cols] == dd])] - extra[rows_a][:, None]
                apart.append(float(sub.min()))
                cleared = cleared or sub.min() > WIDE_KM
            out.append({"account": acc, "files": len(files), "held_recordist": units[u],
                        "located_rows": int(located[u]), "covered_rows": int(covered[u]),
                        "share": round(float(covered[u] / located[u]), 3), "shared_dates": len(shared),
                        "km_apart_on_a_shared_date": round(max(apart), 1) if apart else None,
                        "cleared": bool(cleared)})
    return out


# ----------------------------------------------------------------------------- rule b: copies

def agree_date(c, x):
    return c["day"] is not None and x["day"] is not None and abs(c["day"] - x["day"]) <= WIDE_DAYS


def agree_place(c, x):
    return bool(c["place"] and x["place"] and cs.km(c["place"], x["place"]) <= WIDE_KM + (
        OBSCURED_EXTRA_KM if c.get("obscured") or x.get("obscured") else 0.0))


def agrees(c, x):
    """A fingerprint pair agrees when the two are within WIDE_DAYS in date or within WIDE_KM in place."""
    return agree_date(c, x) or agree_place(c, x)


def strong(c, x, score):
    """The evidence a link between two accounts needs, and the naming of an account as a training
    recordist: a score of LINK_SCORE or more, or a pair that agrees in date and in place. Against the held
    set agrees() is enough, because there the cautious side is to remove."""
    return score >= LINK_SCORE or (agree_date(c, x) and agree_place(c, x))


def copies(pairs, threshold, by_id, other, owner, two=None, exempt=()):
    """Sort fingerprint pairs at or above the threshold into confirmed copies and lone hits.

    pairs: (new id, other id, score). other: id -> row with day and place. owner: other id -> the recordist
    (or account) that holds it. A new file is a confirmed copy when one of its pairs agrees in date or
    place. With two='files' it is one too when its account has two files matching recordings of one owner;
    with two='recordings' those must also be two different recordings. The plan states that second clause
    for held recordists, so only the comparison against the held set passes `two`. An account in `exempt`
    is never confirmed by that clause. Returns
    (confirmed: new id -> owners, lone: new id -> best score, best: new id -> best score)."""
    best, agree, per, refs = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    for a, b, s in pairs:
        if s < threshold or a not in by_id or b not in other:
            continue
        best[a] = max(best.get(a, 0.0), s)
        o = owner[b]
        per[(by_id[a]["account"], o)].add(a)
        refs[(by_id[a]["account"], o)].add(b)
        if agrees(by_id[a], other[b]):
            agree[a].add(o)
    confirmed = defaultdict(set)
    for a, owners in agree.items():
        confirmed[a] |= owners
    for key, files in per.items():
        if two and key[0] not in exempt and len(files) >= 2 and (two == "files" or len(refs[key]) >= 2):
            for a in files:
                confirmed[a].add(key[1])
    lone = {a: s for a, s in best.items() if a not in confirmed}
    return dict(confirmed), lone, best


# ----------------------------------------------------------------------------- temperature fields

LAMP = re.compile(r"lamp|bulb", re.IGNORECASE)
STREET = re.compile(r"street\s?(lamp|light)", re.IGNORECASE)
WATTS = re.compile(r"^\s*\d{2,3}\s*W?\s*$", re.IGNORECASE)
SUN = re.compile(r"sun", re.IGNORECASE)
NO_SUN = re.compile(r"no sun|sunset", re.IGNORECASE)
CAGE = re.compile(r"cage", re.IGNORECASE)
NOT_CAGED = re.compile(r"outside (the )?cage|not in cage", re.IGNORECASE)


def temperature_fields(r):
    """(fields, parse rules that fired) for a BioAcoustica manifest row.

    temp_start_c, temp_end_c: the thermometer readings as numbers, when the unit is degrees Celsius and
    both lie in TEMP_RANGE. temp_mean_c: their mean (D17), or the one reading given; empty when the two are
    more than TEMP_SPREAD apart, because no one temperature describes that recording. temp_parsed: 1 when
    a mean was written, 0 when a reading is given but the unit, the range or the spread rules it out, empty
    when the row gives none. lamp_lit: the light field names a lamp or a bulb (not a street lamp), or is a
    bare wattage, or the thermometer note or the biotic-factors note names a lamp. sun: the light field
    names sun (not 'no sun' or 'sunset'). caged: the substrate field names a cage (not 'outside the cage').
    Flags are 1, 0, or empty when the fields they are read from say nothing."""
    out = {k: "" for k in SELECTION_COLUMNS[10:]}
    rules = []
    unit = (r.get("temperature_unit") or "").strip()
    a, b = num(r.get("temperature_start")), num(r.get("temperature_end"))
    if a is not None or b is not None:
        both = [x for x in (a, b) if x is not None]
        if unit.lower() not in ("°c", "c", "celsius") or not all(TEMP_RANGE[0] <= x <= TEMP_RANGE[1] for x in both):
            rules.append("reading not usable (unit or range)")
            out["temp_parsed"] = 0
        else:
            out["temp_start_c"] = "" if a is None else f"{a:g}"
            out["temp_end_c"] = "" if b is None else f"{b:g}"
            if len(both) == 2 and abs(a - b) > TEMP_SPREAD:
                rules.append("start and end too far apart: no mean")
                out["temp_parsed"] = 0
            else:
                out["temp_parsed"] = 1
                out["temp_mean_c"] = f"{sum(both) / len(both):g}"
                rules.append("mean of start and end" if len(both) == 2 else "one reading only")
    light, where, cage = r.get("light") or "", r.get("temperature_where") or "", r.get("substrate_cage") or ""
    biotic = STREET.sub("", r.get("biotic_factors") or "")
    if light.strip() or where.strip() or LAMP.search(biotic):
        lamp = ""
        if LAMP.search(STREET.sub("", light)):
            lamp = "lamp: light names a lamp or bulb"
        elif WATTS.match(light):
            lamp = "lamp: light is a bare wattage"
        elif LAMP.search(where):
            lamp = "lamp: thermometer note names a lamp"
        elif LAMP.search(biotic):
            lamp = "lamp: biotic-factors note names a lamp"
        out["lamp_lit"] = int(bool(lamp))
        if lamp:
            rules.append(lamp)
    if light.strip():
        sun = bool(SUN.search(NO_SUN.sub("", light)))
        out["sun"] = int(sun)
        if sun:
            rules.append("sun: light names sun")
    if cage.strip():
        caged = bool(CAGE.search(NOT_CAGED.sub("", cage)))
        out["caged"] = int(caged)
        if caged:
            rules.append("caged: substrate names a cage")
    return out, rules


def exempt_accounts(cands, train):
    """xeno-canto accounts that are existing training recordists: the recordist field is, to the letter,
    the recordist of a fold-1 train or ECO-train row."""
    names = {t["name"] for t in train}
    return {c["account"] for c in cands if c["source"] == XC and c["names"] and c["names"][0] in names}


def sha_groups(cands, decoded=True):
    """Downloaded files with the same bytes, two or more: {key: files by id}. The key is the sha256 and the
    size of the file. Where the source gives no sha256 (xeno-canto) and `decoded` is set, it is the hash
    and the length of the decoded audio; without `decoded` such files are in no group, as in the published
    selection."""
    sha = defaultdict(list)
    for c in cands:
        if c["status"] == "ok" and c["sha256"]:
            sha[(c["sha256"], str(c["bytes"]))].append(c)
        elif c["status"] == "ok" and decoded and c.get("decoded"):
            sha[("decoded", c["decoded"])].append(c)
    return {k: sorted(v, key=lambda c: natural(c["id"])) for k, v in sha.items() if len(v) > 1}


def mixed_species(cands, decoded=True):
    """Ids of the files of a byte-identical group that is filed under two species."""
    return {c["id"] for group in sha_groups(cands, decoded).values()
            if len({c["species"] for c in group}) > 1 for c in group}


def names_out(cands, project, matches, wide=True):
    """The accounts that the given-name-and-initial clause of rule a takes out, from these candidates alone."""
    matcher = held_matcher(project, wide)
    return {acc for acc, m in initials_rule(cands, matcher.people, held_countries(project, wide),
                                            copied_accounts(cands, matches), wide).items() if m["out"]}


def accounts_out(cands, project, matches, threshold, widen_all=False):
    """The accounts that each whole-account rule takes out, from these candidates alone, and their
    confirmed copies of held recordings: ({rule: accounts}, confirmed)."""
    by_id = {c["id"]: c for c in cands}
    held = project["held"]
    outings = Outings(held)
    confirmed, _, _ = copies(matches["held"], threshold, by_id, {h["id"]: h for h in held},
                             {h["id"]: (h["set"] == "eco_test", h["unit"]) for h in held}, TWO_HITS,
                             exempt_accounts(cands, project["train"]))
    return {"account_c_outing": {c["account"] for c in cands
                                 if outings.hit(c, widen_all and c["source"] in LOGIN_SOURCES)[0] is not None},
            "account_confirmed_copy": {by_id[a]["account"] for a in confirmed},
            "account_home_range": {r["account"] for r in home_ranges(cands, held) if not r["cleared"]}}, confirmed


def two_hit_groups(pairs, threshold, by_id, held_by_id, exempt):
    """What the two-hits clause sees: one row per (account, held recordist) with two or more files that hit.
    No held id is named."""
    per = defaultdict(dict)
    refs = defaultdict(set)
    for a, b, s in pairs:
        if s >= threshold and a in by_id and b in held_by_id:
            k = (by_id[a]["account"], held_by_id[b]["unit"])
            per[k][a] = max(per[k].get(a, 0.0), s)
            refs[k].add(b)
    out = []
    for (acc, who), files in sorted(per.items()):
        if len(files) < 2:
            continue
        meets = TWO_HITS == "files" or len(refs[(acc, who)]) >= 2
        out.append({"account": acc, "held_recordist": who, "held_sets": sorted({held_by_id[b]["set"]
                                                                              for b in refs[(acc, who)]}),
                    "files_that_hit": len(files), "held_recordings_hit": len(refs[(acc, who)]),
                    "scores": [round(files[a], 4) for a in sorted(files, key=natural)],
                    "outcome": ("exempt: an existing training recordist on xeno-canto" if meets and acc in exempt
                                else "account out" if meets else "one held recording only: files out by rule b")})
    return out


# ----------------------------------------------------------------------------- the screen

def natural(rid):
    return tuple(int(x) for x in re.findall(r"\d+", rid)) or (0,), rid


def screen(cands, project, matches, gate, widen_all=False, complete=SOURCES, frozen=None, gone=None, fixed=None,
           drop=()):
    """Apply every rule. Pure: no disk, no clock. Returns a dict with `selection` (rows of selection.csv),
    `removed` (rows of removed.csv) and the pieces the report and the checks use.

    complete: the sources whose files are all on disk. The ceiling on lone hits looks at those alone: the
    lone hits of a source still arriving remove files and cannot move the threshold.
    frozen: the rows of an earlier selection.csv by id. They are written back as they are; a rule that hits
    one is noted and the checks decide. Every other row is new: never dev, placed after the frozen rows of
    its cell, and removed when it would link to a frozen dev unit.
    gone: the rows of the removed.csv written with that selection, by id, for the files that run screened
    (read_removed). They stay removed and are written back as they are, so a rerun adds only files that
    were not on disk before.
    fixed: the fingerprint threshold of the frozen run. It is used as it is; what the ceiling on lone hits
    would have chosen is worked out and reported, and decides nothing.
    drop: the ids of the hand list. Each is removed as listed_by_hand; one that is a frozen row stops the run."""
    frozen, gone, drop = frozen or {}, gone or {}, set(drop)
    listed = sorted(drop & set(frozen), key=natural)
    if listed:
        raise SystemExit(f"{len(listed)} ids of the hand list are frozen selected rows: {listed[:5]}")
    held, train = project["held"], project["train"]
    by_id = {c["id"]: c for c in cands}
    assert len(by_id) == len(cands), "a candidate id appears twice"
    lost = sorted(set(frozen) - set(by_id), key=natural)
    if lost:
        raise SystemExit(f"{len(lost)} frozen rows are not among the candidates: {lost[:5]}")
    both = sorted(set(frozen) & set(gone), key=natural)
    if both:
        raise SystemExit(f"{len(both)} ids are both frozen and removed before: {both[:5]}")
    classes = set(project["classes"])
    hits, held_back = defaultdict(list), defaultdict(list)
    by_account = defaultdict(list)
    for c in cands:
        by_account[c["account"]].append(c)
    # with frozen rows: `old` are the rows whose evidence the frozen run acted on, and every other candidate
    # is new. What new files alone say against an account with frozen rows takes out the new files of that
    # account (new_row_held_hit) and is reported (`news`); the frozen rows stay.
    old = settled(frozen, gone) if frozen else None
    past_cands = [c for c in cands if c["id"] in old] if frozen else []
    has_frozen = {by_id[i]["account"] for i in frozen}
    news = defaultdict(set)

    def out(c, rule):
        book = held_back if c["id"] in frozen else hits       # a frozen row stays where it is
        if rule not in book[c["id"]]:
            book[c["id"]].append(rule)

    def new(*ids):
        """Those of the ids that the frozen run did not act on: none without frozen rows."""
        return [i for i in ids if old is not None and i not in old]

    def shown(acc, names):
        """The new files that alone show one of these names for the account: none when a row of the frozen
        run shows one too."""
        files = [f for f in by_account[acc] if set(f["persons"]) & set(names)] if old is not None else []
        return [] if any(f["id"] in old for f in files) else [f["id"] for f in files]

    def arrived(*accs):
        """The files of those of the accounts that have no row of the frozen run."""
        return [f["id"] for acc in accs if old is not None and not any(f["id"] in old for f in by_account[acc])
                for f in by_account[acc]]

    def account_out(acc, rule, before):
        """Take the files of an account out by a whole-account rule. before: the accounts the rule takes
        out on the rows of the frozen run alone. An account with frozen rows that is not among them is out
        on the word of new files: those go, the frozen rows stay, and the account is reported. (With no
        new file of its own it is the rule that changed, which not_applied reports.)"""
        aside = acc in has_frozen and acc not in before
        if aside and any(c["id"] not in old for c in by_account[acc]):
            news[acc].add(rule)
        for c in by_account[acc]:
            if not aside:
                out(c, rule)
            elif c["id"] not in old:
                out(c, "new_row_held_hit")
        return aside

    # ---- rows that never get as far as the leak rules
    for c in cands:
        if c["id"] in drop:
            out(c, "listed_by_hand")
        if c["status"] not in ("ok", "held_recordist", "skipped_licence"):
            out(c, "not_downloaded")
        if c["species"] not in classes:
            out(c, "not_class_species")
        if not fc.licence_ok(c["licence"]):
            out(c, "licence")
        if c["sample_rate"] is not None and c["sample_rate"] < MIN_RATE:
            out(c, "low_rate")
        if c["duration_s"] is not None and c["duration_s"] < MIN_SECONDS:
            out(c, "short")
        if ALTERED_FLAG in c["flags"]:
            out(c, "altered_audio")
        if c.get("no_person"):
            out(c, "no_person")
    sha = sha_groups(cands)
    past_mixed = mixed_species(past_cands, decoded=False)
    for group in sha.values():                                # one file, two species: the label is not reliable
        if len({c["species"] for c in group}) > 1:
            for c in group:
                out(c, "byte_identical_species_conflict")
            if any(c["id"] in frozen and c["id"] not in past_mixed for c in group):
                for c in group:                               # a frozen row stays; what speaks against it goes
                    if c["id"] not in old:
                        out(c, "new_row_species_conflict")

    # ---- rule a
    matcher = held_matcher(project)
    verdict = {}
    by_names = {}
    for c in cands:
        k = (c["source"], c["login"], tuple(c["names"]), c["status"] == "held_recordist", c["listed_held"])
        if k not in by_names:
            by_names[k] = name_verdict(c, matcher)
        verdict[c["id"]] = by_names[k]
        if verdict[c["id"]][0]:
            out(c, "a_name")
    abbreviated = initials_rule(cands, matcher.people, held_countries(project), copied_accounts(cands, matches))
    past_names = names_out(past_cands, project, matches, wide=False) if frozen else set()
    for acc, m in abbreviated.items():
        if m["out"]:
            aside = account_out(acc, "a_name", past_names)
            for c in by_account[acc]:
                if not verdict[c["id"]][0] and not (aside and c["id"] in old):
                    verdict[c["id"]] = ("possible", m["held_names"][0], "given name and surname initial")

    # ---- rule d
    for c in cands:
        if c["source"] in LOGIN_SOURCES and c["place"] is None:
            out(c, "d_no_place")

    # ---- rule c, and its file-level margin
    outings = Outings(held)
    c_hit, m_hit = {}, {}
    for c in cands:
        h, clause = outings.hit(c, widen_all and c["source"] in LOGIN_SOURCES)
        if h is not None:
            c_hit[c["id"]] = (h["id"], clause)
            out(c, "c_outing")
            continue
        h, clause = outings.margin(c)
        if h is not None:
            m_hit[c["id"]] = (h["id"], clause)
            out(c, "c_margin")

    # ---- no fingerprint
    for c in cands:
        if c["status"] == "ok" and c.get("fp") != "ok":
            out(c, "no_fingerprint")

    # ---- rule b, with the ceiling on lone hits
    held_by_id = {h["id"]: h for h in held}
    held_owner = {h["id"]: (h["set"] == "eco_test", h["unit"]) for h in held}
    screened = Counter(c["source"] for c in cands if c["status"] == "ok" and c["species"] in classes)
    before_b = {i: list(v) for i, v in hits.items() if v}
    exempt = exempt_accounts(cands, train)
    steps, chosen, kept = [], None, None
    for step in gate["halving_rule"]:
        t = step["threshold"]
        confirmed, lone, best = copies(matches["held"], t, by_id, held_by_id, held_owner, TWO_HITS, exempt)
        lone_alone = Counter(by_id[a]["source"] for a in lone if a not in before_b)
        share = {s: (lone_alone[s] / screened[s] if screened[s] else 0.0) for s in SOURCES}
        steps.append({"threshold": t, "r": step["r"], "flag_rate_allowed": step["flag_rate_allowed"],
                      "files_with_a_hit": len(best), "confirmed_copies": len(confirmed), "lone_hits": len(lone),
                      "lone_hits_no_other_rule": {s: lone_alone[s] for s in SOURCES},
                      "share_of_source": {s: round(share[s], 5) for s in SOURCES},
                      "train_matches": len({a for a, b, s in matches["train"] if s >= t}),
                      "new_pairs": sum(s >= t for _, _, s in matches["new"])})
        if chosen is None and all(share[s] <= LONE_CEILING for s in SOURCES if s in complete):
            chosen = (t, step, confirmed, lone, best)
        if fixed is not None and abs(t - fixed) < 1e-9:
            kept = (t, step, confirmed, lone, best)
    by_ceiling = chosen[0] if chosen else None                # what the ceiling asks for, used or not
    if fixed is not None:
        if kept is None:
            raise SystemExit(f"the frozen threshold {fixed} is not a step of the gate's table")
        chosen = kept
    if chosen is None:
        raise SystemExit("lone fingerprint hits stay above the ceiling at every threshold of the gate's table")
    threshold, gate_step, confirmed, lone, best = chosen
    for a in best:
        out(by_id[a], "b_fingerprint")

    # ---- whole accounts
    acc_c = {by_id[i]["account"] for i in c_hit}
    acc_copy = {by_id[a]["account"] for a in confirmed}
    ranges = home_ranges(cands, held)
    acc_range = {r["account"] for r in ranges if not r["cleared"]}
    past_out = accounts_out(past_cands, project, matches, threshold, widen_all)[0] if frozen else {}
    for rule, accs in (("account_c_outing", acc_c), ("account_confirmed_copy", acc_copy),
                       ("account_home_range", acc_range)):
        for acc in accs:
            account_out(acc, rule, past_out.get(rule, ()))

    # ---- byte-identical files: a copy of a removed file goes with it
    for group in sha.values():
        if any(set(hits[c["id"]]) & set(LEAK_RULES) for c in group):
            for c in group:
                if not set(hits[c["id"]]) & set(LEAK_RULES):
                    out(c, "copy_of_removed")

    # ---- new against train: the existing copy is kept
    train_by_id = {t["id"]: t for t in train}
    train_owner = {t["id"]: t["person"] for t in train}
    t_confirmed, t_lone, t_best = copies(matches["train"], threshold, by_id, train_by_id, train_owner)
    for a in t_best:
        out(by_id[a], "copy_of_train")

    # ---- one file of each byte-identical group stays (a frozen one before any other)
    for group in sha.values():
        alive = sorted((c for c in group if not hits[c["id"]]), key=lambda c: c["id"] not in frozen)
        for c in alive[1:]:
            out(c, "byte_identical_copy")

    # ---- a copy between two accounts: one file stays (a frozen one, else the lowest id)
    copy_pairs = 0
    for a, b, s in sorted(((*sorted((a, b), key=natural), s) for a, b, s in matches["new"] if s >= threshold),
                          key=lambda p: (natural(p[0]), natural(p[1]))):
        if a in by_id and b in by_id and by_id[a]["account"] != by_id[b]["account"] \
                and not hits[a] and not hits[b] and strong(by_id[a], by_id[b], s):
            copy_pairs += 1
            out(by_id[a if (a not in frozen and b in frozen) else b], "copy_of_new")

    # ---- a file the earlier run screened and removed stays removed
    for c in cands:
        if c["id"] in gone and not hits[c["id"]]:
            out(c, "removed_before")

    # ---- links between accounts, and to training recordists
    links = Links()
    never_dev = defaultdict(set)
    for c in cands:
        links.add(c["account"])
    tnode = {}                                                # a training person -> its node
    for t in train:
        tnode.setdefault(t["person"], "train:" + t["person"])
    train_keys = defaultdict(set)                             # name key -> training persons
    name_person = {}
    for t in train:
        name_person[t["name"]] = t["person"]
        for k in name_keys(t["name"]):
            if len(k) >= 2:
                train_keys[k].add(t["person"])
    train_matcher = fc.Held(set(name_person))
    acc_names = {}
    for acc, files in by_account.items():
        c = files[0]
        acc_names[acc] = sorted({p for f in files for p in f["persons"] if p and p.strip()})
        if c["source"] == BA:                                 # a joint credit is its people
            for part in acc[3:].split("+"):
                if "ba:" + part in by_account and part:
                    links.join(acc, "ba:" + part, "joint credit", arrived(acc, "ba:" + part))
        if c["source"] == XC:
            for p in cs.JOINT.split(c["names"][0]):
                if p.strip() and "xc:" + cs.name_key(p) in by_account:
                    links.join(acc, "xc:" + cs.name_key(p), "joint credit", arrived(acc, "xc:" + cs.name_key(p)))
    for acc, names in acc_names.items():
        src = by_account[acc][0]["source"]
        for p in names:
            persons = set()
            for k in name_keys(p) if src == XC else {cs.name_key(p)}:
                persons |= train_keys.get(k, set())
            if not persons:
                m = train_matcher.match(p)
                if m[0] == "held":
                    persons.add(name_person[m[1]])
            for person in persons:
                links.join(acc, tnode[person], "name of a training recordist", shown(acc, [p]))
        for f in by_account[acc]:
            if f["known"]:
                never_dev[acc].add("listed as a recordist of records.csv")
                who = f["known"].rsplit(" (", 1)[0]
                if f["known"].endswith("(train)") and who in name_person:
                    links.join(acc, tnode[name_person[who]], "name of a training recordist", new(f["id"]))
    named = defaultdict(set)                                  # person name -> non-login accounts
    for acc, names in acc_names.items():
        if by_account[acc][0]["source"] not in LOGIN_SOURCES:
            for p in names:
                named[p].add(acc)
    new_matcher = fc.Held(set(named)) if named else None
    by_display = defaultdict(lambda: defaultdict(set))        # name key -> account -> its names with that key
    for acc, names in acc_names.items():
        for p in names:
            if new_matcher:
                m = new_matcher.match(p)
                if m[0] == "held":
                    for other in named[m[1]]:
                        if other != acc:
                            links.join(acc, other, "same name", shown(acc, [p]) + shown(other, [m[1]]))
            if by_account[acc][0]["source"] in LOGIN_SOURCES and len(fc.tokens(p)) >= 2:
                by_display[cs.name_key(p)][acc].add(p)
    # the first of a group is joined to each other one: with frozen rows it is one that a row of the frozen
    # run puts in the group, so that the links of that run do not hang on a new file
    for accs in by_display.values():
        first, *rest = sorted(accs, key=lambda a: (bool(shown(a, accs[a])), a))
        for other in rest:
            links.join(first, other, "same display name", shown(first, accs[first]) + shown(other, accs[other]))
    for group in sha.values():
        people = sorted((c for c in group if not c.get("no_person")), key=lambda c: bool(new(c["id"])))
        for c in people[1:]:
            if c["account"] != people[0]["account"]:
                links.join(people[0]["account"], c["account"], "byte-identical file", new(people[0]["id"], c["id"]))
    # a fingerprint pair links two accounts, or names an account as a training recordist, on strong
    # evidence only (LINK_SCORE, or date and place both): a wrong link merges two people for good
    for a, b, s in matches["train"]:
        if s >= threshold and a in by_id and b in train_by_id and strong(by_id[a], train_by_id[b], s):
            links.join(by_id[a]["account"], tnode[train_owner[b]], "confirmed copy of a training recording", new(a))
    n_confirmed, n_lone, n_best = copies(
        [(a, b, s) for a, b, s in matches["new"]] + [(b, a, s) for a, b, s in matches["new"]],
        threshold, by_id, by_id, {c["id"]: c["account"] for c in cands})
    for a, b, s in matches["new"]:
        if s >= threshold and a in by_id and b in by_id and by_id[a]["account"] != by_id[b]["account"] \
                and strong(by_id[a], by_id[b], s):
            links.join(by_id[a]["account"], by_id[b]["account"], "confirmed copy between accounts", new(a, b))
    # a shared outing between two accounts: same species and date, both places known
    slot = defaultdict(list)
    for c in cands:
        if c["status"] == "ok" and c["day"] is not None and c["place"] and c["species"] and not c.get("no_person"):
            slot[(c["species"], c["day"])].append(c)
    for group in slot.values():
        if len({c["account"] for c in group}) < 2:
            continue
        for i, x in enumerate(group):
            for y in group[i + 1:]:
                if x["account"] != y["account"] and same_place(x, y):
                    links.join(x["account"], y["account"], "shared outing", new(x["id"], y["id"]))
    # what keeps an account out of the dev part without making it one unit with anybody: a shared outing
    # with a training recording (same species; or any species on the same date and place), and a login or
    # name that may be a training recordist's
    train_outings = Outings(train)
    train_day = defaultdict(list)
    for t in train:
        if t["day"] is not None and t["place"]:
            train_day[t["day"]].append(t)
    for c in cands:
        if c["status"] != "ok":
            continue
        if train_outings.hit(c)[0] is not None:
            never_dev[c["account"]].add("shared outing with a training recording")
        if c["place"] and any(same_place(c, t) for t in train_day.get(c["day"], ())):
            never_dev[c["account"]].add("same date and place as a training recording")
    loose = loose_train_names(cands, train_matcher)
    for acc in loose:
        never_dev[acc].add("possible name match to a training recordist")
    # the people of the kept rows that are not login accounts train as well, so the same holds for them
    # (those rows are settled here: nothing below removes one, save for a link to a frozen dev unit)
    people = {p for c in cands if c["source"] not in LOGIN_SOURCES and c["status"] == "ok" and not hits[c["id"]]
              for p in c["persons"] if p and p.strip()}
    loose_new = loose_train_names(cands, fc.Held(people)) if people else set()
    for acc in loose_new:
        never_dev[acc].add(NEW_PEOPLE)
    doubt = fingerprint_doubt(by_id, t_best, lone)
    for acc, why in doubt.items():
        never_dev[acc] |= why

    # ---- units
    frozen_unit = {}
    for rid, row in frozen.items():
        if frozen_unit.setdefault(by_id[rid]["account"], row["unit"]) != row["unit"]:
            raise SystemExit(f"the frozen rows give the account {by_id[rid]['account']} two units")
    frozen_part = {}
    for row in frozen.values():
        if frozen_part.setdefault(row["unit"], row["part"]) != row["part"]:
            raise SystemExit(f"the frozen rows put the unit {row['unit']} in two parts")
    # a link that only new files carry does not reach a frozen dev unit: the files go, the link is not made
    dev_accounts = {acc for acc, u in frozen_unit.items() if frozen_part[u] == "dev"}
    left = links.set_aside(dev_accounts) if frozen else {}
    for ids in left.values():
        for i in sorted(ids, key=natural):
            out(by_id[i], "would_link_frozen_dev")
    ends = {x for _, a, b in left for x in (a, b) if not x.startswith("train:")}
    groups = links.groups()
    unit_of, unit_train = {}, {}
    for root, members in groups.items():
        persons = sorted(m[6:] for m in members if m.startswith("train:"))
        accounts = sorted(m for m in members if not m.startswith("train:"))
        assert len(persons) <= 1, f"two training recordists in one unit: {persons}"
        # one string per unit: the existing person's own, else a frozen training unit of the group, else
        # the first account of the group
        kept = sorted({frozen_unit[m] for m in accounts if m in frozen_unit and frozen_part[frozen_unit[m]] == "train"})
        name = persons[0] if persons else kept[0] if kept else (accounts[0] if accounts else root)
        for m in accounts:
            unit_of[m] = frozen_unit.get(m, name)
        if persons:
            unit_train[name] = persons
        # a new file may not join a frozen dev unit: neither by its own account nor through a link, made
        # or left out. An account with frozen training rows keeps its other new files: only the files
        # that carry a left-out link went, above. Every such file is marked, whatever else removes it.
        if any(m in dev_accounts or m in ends for m in accounts):
            for m in accounts:
                if m not in frozen_unit or m in dev_accounts:
                    for c in by_account[m]:
                        if c["id"] not in old:
                            out(c, "would_link_frozen_dev")
    multi_train = sorted(set(links.refused))

    # ---- the dev draw
    members_of = defaultdict(set)
    for acc, u in unit_of.items():
        members_of[u].add(acc)
    alive_ids = {c["id"] for c in cands if not hits[c["id"]]}
    alive_units = {unit_of[by_id[i]["account"]] for i in alive_ids}
    part_of, dev_pool = {}, []
    for u in sorted(alive_units):
        if u in frozen_part:
            part_of[u] = frozen_part[u]
            continue
        accs = members_of[u]
        ok = (not frozen and u not in unit_train and all(by_account[a][0]["source"] == INAT for a in accs)
              and not any(never_dev.get(a) for a in accs))
        if ok:
            dev_pool.append(u)
        part_of[u] = "dev" if ok and seeded("dev", u) < DEV_SHARE else "train"

    # ---- no dev unit shares a date and a place with a selected training file, whatever the species:
    # the unit goes to the training part, and so on until nothing moves (a frozen dev unit stays, and
    # the new file goes)
    by_day = defaultdict(list)
    for i in alive_ids:
        c = by_id[i]
        if c["day"] is not None and c["place"]:
            by_day[c["day"]].append(c)
    flipped, moved = set(), True
    while moved:
        moved = False
        for files in by_day.values():
            if len({part_of[unit_of[c["account"]]] for c in files}) < 2:
                continue
            for x in files:
                ux = unit_of[x["account"]]
                for y in files:
                    if part_of[ux] != "dev":
                        break
                    if part_of[unit_of[y["account"]]] == "train" and not hits[y["id"]] and same_place(x, y):
                        if ux not in frozen_part:
                            part_of[ux] = "train"
                            flipped.add(ux)
                            moved = True
                        elif y["id"] not in frozen:
                            out(y, "would_link_frozen_dev")
    alive_ids = {c["id"] for c in cands if not hits[c["id"]]}

    # ---- a dev file may not match a training file of another unit
    dev_pairs = 0
    for a, b, s in matches["new"]:
        if s >= threshold and a in alive_ids and b in alive_ids:
            pa, pb = part_of[unit_of[by_id[a]["account"]]], part_of[unit_of[by_id[b]["account"]]]
            if pa != pb:
                dev_pairs += 1
                d, t = (a, b) if pa == "dev" else (b, a)
                if d in frozen and t not in frozen:
                    out(by_id[t], "would_link_frozen_dev")
                else:
                    out(by_id[d], "dev_matches_train")
    alive_ids = {c["id"] for c in cands if not hits[c["id"]]}

    # ---- priority: observer rounds, seeded, inside each (source, part, species); new rows come after the
    # frozen rows of their cell
    last = Counter()
    for row in frozen.values():
        k = (row["source"], row["part"], row["species"])
        last[k] = max(last[k], int(row["priority"]))
    cells = defaultdict(lambda: defaultdict(list))
    for i in alive_ids - set(frozen):
        c = by_id[i]
        u = unit_of[c["account"]]
        cells[(c["source"], part_of[u], c["species"])][u].append(i)
    selection, parse_rules = [thaw(row) for row in frozen.values()], Counter()
    for (source, part, species), by_unit in cells.items():
        order = sorted(by_unit, key=lambda u: (seeded("unit", source, part, species, u), u))
        files = {u: sorted(v, key=lambda i: (seeded("file", i), i)) for u, v in by_unit.items()}
        n, rnd, total = last[(source, part, species)], 0, sum(len(v) for v in files.values())
        total += n
        while n < total:
            for u in order:
                if rnd < len(files[u]):
                    n += 1
                    c = by_id[files[u][rnd]]
                    row = {"recording_id": c["id"], "source": source, "part": part, "priority": n,
                           "species": species, "unit": u, "licence": c["licence"],
                           "rights_holder": c["rights_holder"], "url": c["url"], "lossless": int(c["lossless"])}
                    temp, rules = temperature_fields(c["row"]) if source == BA else (
                        {k: "" for k in SELECTION_COLUMNS[10:]}, [])
                    parse_rules.update(rules)
                    row.update(temp)
                    selection.append(row)
            rnd += 1
    selection.sort(key=lambda r: (SOURCES.index(r["source"]), r["part"], r["species"], r["priority"]))

    # ---- with frozen rows: what today's name rule and byte-identical test would change in them. Reported,
    # not applied: a frozen row is judged as its run judged it.
    not_applied = None
    if frozen:
        old_matcher = held_matcher(project, wide=False)
        wider = names_out(past_cands, project, matches) - past_names
        named_now = Counter(by_id[i]["account"] for i in frozen
                            if by_id[i]["account"] in wider
                            or (verdict[i][0] and verdict[i][2] != "given name and surname initial"
                                and not name_verdict(by_id[i], old_matcher, wide=False)[0]))
        dev_cands = [c for c in cands if c["account"] in dev_accounts]
        loose_then = loose_train_names(dev_cands, train_matcher, wide=False)
        n_dev = Counter(by_id[i]["account"] for i, row in frozen.items() if row["part"] == "dev")
        not_applied = {
            "a_name": dict(sorted(named_now.items())),
            "never_dev": {acc: {"dev_files": n_dev[acc],
                                "why": sorted(never_dev[acc] & {"possible name match to a training recordist",
                                                                NEW_PEOPLE})}
                          for acc in sorted(((loose | loose_new) & dev_accounts) - loose_then)},
            "same_decoded_audio": sorted(([c["id"] for c in group if c["id"] in frozen] for key, group in sha.items()
                                          if key[0] == "decoded" and sum(c["id"] in frozen for c in group) > 1),
                                         key=lambda ids: natural(ids[0]))}

    order = {r: n for n, r in enumerate(RULES)}
    removed = []
    for c in sorted(cands, key=lambda c: (SOURCES.index(c["source"]), natural(c["id"]))):
        if c["id"] in gone:
            removed.append({k: gone[c["id"]][k] for k in REMOVED_COLUMNS})
        elif hits[c["id"]]:
            rules = sorted(hits[c["id"]], key=order.get)
            removed.append({"recording_id": c["id"], "source": c["source"], "account": c["account"],
                            "rule": rules[0], "all_rules": ";".join(rules)})

    return {"selection": selection, "removed": removed, "hits": hits, "threshold": threshold,
            "gate_step": gate_step, "steps": steps, "fixed": fixed, "by_ceiling": by_ceiling,
            "verdict": verdict, "c_hit": c_hit, "m_hit": m_hit,
            "abbreviated": abbreviated, "confirmed": confirmed, "lone": lone, "best": best, "ranges": ranges,
            "accounts_out": {"account_c_outing": acc_c, "account_confirmed_copy": acc_copy,
                             "account_home_range": acc_range},
            "t_confirmed": t_confirmed, "t_lone": t_lone, "t_best": t_best,
            "n_confirmed": n_confirmed, "n_lone": n_lone, "links": links, "unit_of": unit_of,
            "unit_train": unit_train, "multi_train": multi_train, "part_of": part_of, "dev_pool": dev_pool,
            "never_dev": never_dev, "loose": loose, "doubt": doubt, "flipped": flipped, "dev_pairs": dev_pairs,
            "copy_pairs": copy_pairs, "sha": sha, "screened": screened,
            "parse_rules": parse_rules, "by_id": by_id, "before_b": before_b, "widen_all": widen_all,
            "complete": tuple(s for s in SOURCES if s in complete), "frozen": frozen, "held_back": held_back, "gone": gone,
            "news": news, "left": left, "not_applied": not_applied, "loose_new": loose_new, "drop": drop,
            "exempt": exempt, "two_hits": two_hit_groups(matches["held"], threshold, by_id, held_by_id, exempt)}


# ----------------------------------------------------------------------------- the must-be-zero checks

ZEROS = ["rule_a", "rule_b", "rule_c", "rule_d", "account_out", "held_or_dropped_id", "id_already_in_a_set",
         "other_rule", "copy_between_selected_files", "dev_shares_a_unit_with_training",
         "dev_account_in_both_parts", "dev_linked_to_training",
         "dev_shares_an_outing_or_file_with_training", "dev_fingerprint_match_with_training",
         "unit_is_a_held_name", "unit_is_not_the_existing_person", "unit_of_an_account_differs",
         "dev_account_with_fingerprint_doubt", "frozen_row_changed", "new_row_in_dev", "removed_row_selected"]


def violations(selection, cands, project, matches, threshold, links, widen_all=False, frozen=None, gone=None,
               drop=()):
    """Count what must be zero, from the selection rows and the inputs alone: nothing the screen wrote down
    about its own decisions is trusted here, save for the links it left out, and those are checked against
    the rows. Returns {check: [recording ids]}.

    A row's own name, fingerprint, outing and place are checked on every row. What other files say about a
    row's account or its bytes is taken from all candidates for a new row. For a frozen row it must also
    follow from the rows the frozen run acted on (settled), under the name rule and the byte-identical
    test of that run: the screen never removes a frozen row, so one that those rows speak against stops
    the run here, and what only new files say is not held against it."""
    by_id = {c["id"]: c for c in cands}
    bad = {k: [] for k in ZEROS}
    frozen = frozen or {}
    kept_out = set(gone or ())                                # the files an earlier run screened and removed
    outings = Outings(project["held"])
    classes = set(project["classes"])
    held_hit = {a for a, b, s in matches["held"] if s >= threshold}
    train_hit = {a for a, b, s in matches["train"] if s >= threshold}

    def view(some, wide=True, decoded=True):
        """What a set of candidates says about whole accounts and byte-identical groups."""
        out, confirmed = accounts_out(some, project, matches, threshold, widen_all)
        return {"matcher": held_matcher(project, wide), "wide": wide,
                "names": names_out(some, project, matches, wide), "out": set().union(*out.values()),
                "mixed": mixed_species(some, decoded),
                "doubt": set(fingerprint_doubt({c["id"]: c for c in some}, train_hit, held_hit - set(confirmed)))}
    now = view(cands)
    acted_on = settled(frozen, gone) if frozen else set()
    then = view([c for c in cands if c["id"] in acted_on], wide=False, decoded=False) if frozen else now

    def said(rid, key, x):
        return x in now[key] and (rid not in frozen or x in then[key])
    rows, cells = {}, Counter()
    for r in selection:
        rid = r["recording_id"]
        if rid in rows or rid not in by_id:
            bad["other_rule"].append(rid)
            continue
        rows[rid] = r
        cells[(r["source"], r["part"], r["species"], str(r["priority"]))] += 1
        c = by_id[rid]
        mine = then if rid in frozen else now
        if name_verdict(c, mine["matcher"], mine["wide"])[0] or said(rid, "names", c["account"]):
            bad["rule_a"].append(rid)
        if rid in held_hit or c.get("fp") != "ok":
            bad["rule_b"].append(rid)
        if outings.hit(c, widen_all and c["source"] in LOGIN_SOURCES)[0] is not None \
                or outings.margin(c)[0] is not None:
            bad["rule_c"].append(rid)
        if c["source"] in LOGIN_SOURCES and c["place"] is None:
            bad["rule_d"].append(rid)
        if said(rid, "out", c["account"]):
            bad["account_out"].append(rid)
        if rid in project["blocked"]:
            bad["held_or_dropped_id"].append(rid)
        if rid in project["existing"]:
            bad["id_already_in_a_set"].append(rid)
        if (c["status"] != "ok" or c["species"] not in classes or r["species"] != c["species"]
                or not fc.licence_ok(c["licence"]) or (c["sample_rate"] or MIN_RATE) < MIN_RATE
                or (c["duration_s"] or MIN_SECONDS) < MIN_SECONDS or ALTERED_FLAG in c["flags"]
                or c.get("no_person") or said(rid, "mixed", rid) or r["part"] not in ("train", "dev")
                or (r["part"] == "dev" and c["source"] != INAT) or rid in drop):
            bad["other_rule"].append(rid)
    for rid, r in rows.items():                               # one priority, one row, in each cell
        if cells[(r["source"], r["part"], r["species"], str(r["priority"]))] > 1:
            bad["other_rule"].append(rid)
    # the unit column: never a held person's name; an account that is an existing training recordist by
    # name carries that person's string; one account has one unit
    held_keys = {cs.name_key(n) for n in project["held_names"]} | {cs.name_key(h["unit"]) for h in project["held"]}
    person_of_name = {t["name"]: t["person"] for t in project["train"]}
    by_key = defaultdict(set)
    for name, person in person_of_name.items():
        by_key[cs.name_key(name)].add(person)
    unit_of_account = defaultdict(set)
    for rid, r in rows.items():
        c = by_id[rid]
        unit_of_account[c["account"]].add(r["unit"])
        if cs.name_key(r["unit"]) in held_keys:
            bad["unit_is_a_held_name"].append(rid)
        who = set()
        if c["known"].endswith("(train)"):
            who.add(person_of_name.get(c["known"].rsplit(" (", 1)[0]))
        for p in c["persons"]:
            if p.strip() and len(by_key.get(cs.name_key(p), ())) == 1:
                who |= by_key[cs.name_key(p)]
        who.discard(None)
        if len(who) == 1 and r["unit"] not in who:
            bad["unit_is_not_the_existing_person"].append(rid)
    for rid, r in rows.items():
        if len(unit_of_account[by_id[rid]["account"]]) > 1:
            bad["unit_of_an_account_differs"].append(rid)
    part = {rid: r["part"] for rid, r in rows.items()}
    for a, b, s in matches["new"]:                            # two selected files that are one recording
        if s >= threshold and a in part and b in part and by_id[a]["account"] != by_id[b]["account"] \
                and strong(by_id[a], by_id[b], s):
            bad["copy_between_selected_files"] += [a, b]
    dev = [r for r in rows.values() if r["part"] == "dev"]
    trn = [r for r in rows.values() if r["part"] == "train"]
    train_units = {r["unit"] for r in trn} | {t["person"] for t in project["train"]}
    train_accounts = {by_id[r["recording_id"]]["account"] for r in trn}
    part_of_account = {}
    for r in rows.values():
        part_of_account.setdefault(by_id[r["recording_id"]]["account"], set()).add(r["part"])
    crossed = set()
    with_frozen = {by_id[rid]["account"] for rid in frozen if rid in by_id}
    for w in links.why:
        _, a, b = w
        if w in links.left:
            # a link the screen did not make, because only new files carry it and it reaches a frozen dev
            # unit: then none of those files is selected, and no file of an end that has no frozen row
            bare = {x for x in (a, b) if x not in with_frozen}
            bad["dev_linked_to_training"] += [rid for rid in rows if rid in links.left[w]
                                              or (rid not in frozen and by_id[rid]["account"] in bare)]
            continue
        pa, pb = [{"train"} if x.startswith("train:") else part_of_account.get(x, set()) for x in (a, b)]
        if ("dev" in pa and "train" in pb) or ("train" in pa and "dev" in pb):
            crossed |= {a, b}
    train_keys = set()
    for t in project["train"]:
        train_keys |= {k for k in name_keys(t["name"]) if len(k) >= 2}
    # a dev account may not have the login or name of somebody who trains: an existing training recordist,
    # or a person of the selected rows that are not login accounts. A frozen dev row is held to the first
    # only, under the name rule of its run.
    dev_cands = [by_id[r["recording_id"]] for r in dev]
    trainers = fc.Held(set(person_of_name))
    people = {p for r in trn if r["source"] not in LOGIN_SOURCES
              for p in by_id[r["recording_id"]]["persons"] if p and p.strip()}
    loose = loose_train_names(dev_cands, trainers) | (loose_train_names(dev_cands, fc.Held(people)) if people else set())
    loose_then = loose_train_names(dev_cands, trainers, wide=False) if frozen else loose
    day_new, day_old, shas = defaultdict(list), defaultdict(list), defaultdict(set)
    for r in trn:
        c = by_id[r["recording_id"]]
        if c["day"] is not None and c["place"]:
            day_new[c["day"]].append(c)
        if c["sha256"]:
            shas[c["sha256"]].add(c["account"])
    for t in project["train"]:
        if t["day"] is not None and t["place"]:
            day_old[t["day"]].append(t)
    train_outings = Outings(project["train"])
    for r in dev:
        rid = r["recording_id"]
        c = by_id[rid]
        if r["unit"] in train_units:
            bad["dev_shares_a_unit_with_training"].append(rid)
        if c["account"] in train_accounts:
            bad["dev_account_in_both_parts"].append(rid)
        if c["account"] in crossed or c["account"] in (loose_then if rid in frozen else loose) \
                or any(cs.name_key(p) in train_keys for p in c["persons"] if p.strip()):
            bad["dev_linked_to_training"].append(rid)
        shared = c["sha256"] and shas.get(c["sha256"], set()) - {c["account"]}
        outing = any(x["account"] != c["account"] and same_place(c, x) for x in day_new.get(c["day"], ()))
        existing = any(same_place(c, t) for t in day_old.get(c["day"], ()))
        if shared or outing or existing or train_outings.hit(c)[0] is not None:
            bad["dev_shares_an_outing_or_file_with_training"].append(rid)
        if rid in train_hit:
            bad["dev_fingerprint_match_with_training"].append(rid)
        if said(rid, "doubt", c["account"]):
            bad["dev_account_with_fingerprint_doubt"].append(rid)
    for a, b, s in matches["new"]:
        if s >= threshold and part.get(a) and part.get(b) and part[a] != part[b]:
            bad["dev_fingerprint_match_with_training"].append(a if part[a] == "dev" else b)
    for a in train_hit & set(part):                           # a selected copy of a training recording
        bad["other_rule"].append(a)
    for rid, was in frozen.items():                           # a published row is there, unchanged
        if rid not in rows or any(str(rows[rid][k]) != str(was[k]) for k in SELECTION_COLUMNS):
            bad["frozen_row_changed"].append(rid)
    if frozen:
        bad["new_row_in_dev"] = [rid for rid, r in rows.items() if rid not in frozen and r["part"] != "train"]
    bad["removed_row_selected"] = [rid for rid in rows if rid in kept_out]
    return {k: sorted(set(v)) for k, v in bad.items()}


def check(selection, cands, project, matches, threshold, links, widen_all=False, frozen=None, gone=None, drop=()):
    """Stop unless every must-be-zero count is zero. Returns the counts."""
    bad = violations(selection, cands, project, matches, threshold, links, widen_all, frozen, gone, drop)
    counts = {k: len(v) for k, v in bad.items()}
    if any(counts.values()):
        raise AssertionError("the selection breaks the screen: " + json.dumps(
            {k: v[:5] for k, v in bad.items() if v}, ensure_ascii=False))
    return counts


# ----------------------------------------------------------------------------- the report

def expected_missed(m, r):
    """E = (M + 1)(1 - r) / r."""
    return (m + 1) * (1 - r) / r


def level(r, e):
    if r >= 0.99:
        return "r of 0.99 or more: the screen runs as designed"
    if e <= 1:
        return "r under 0.99 and E of 1 or less: the screen runs at the measured recall"
    return "E above 1: rule c in its widened form applies against every held recording for login sources"


def report(res, cands, project, seen, zeros):
    by_id, hits = res["by_id"], res["hits"]
    held = project["held"]
    held_by_id = {h["id"]: h for h in held}
    order = {r: n for n, r in enumerate(RULES)}
    sel = res["selection"]
    sel_ids = {r["recording_id"]: r for r in sel}
    t = res["threshold"]

    sources = {}
    for s in SOURCES:
        mine = [c for c in cands if c["source"] == s]
        first = Counter(min(hits[c["id"]], key=order.get) for c in mine if hits[c["id"]])
        anyr = Counter(r for c in mine for r in hits[c["id"]])
        rows = [r for r in sel if r["source"] == s]
        sources[s] = {
            "rows_in_the_input": seen[s]["rows"], "on_disk": seen[s]["downloaded"],
            "candidates": len(mine), "candidate_accounts": len({c["account"] for c in mine}),
            "removed": sum(bool(hits[c["id"]]) for c in mine),
            "removed_by_first_rule": {r: first[r] for r in RULES if first[r]},
            "removed_by_any_rule": {r: anyr[r] for r in RULES if anyr[r]},
            "selected_train": sum(r["part"] == "train" for r in rows),
            "selected_dev": sum(r["part"] == "dev" for r in rows),
            "units_train": len({r["unit"] for r in rows if r["part"] == "train"}),
            "units_dev": len({r["unit"] for r in rows if r["part"] == "dev"}),
            "units": len({r["unit"] for r in rows}),
            "units_that_are_existing_training_recordists": len({r["unit"] for r in rows} & set(res["unit_train"])),
            "files_of_existing_training_recordists": sum(r["unit"] in res["unit_train"] for r in rows),
            "accounts_selected": len({by_id[r["recording_id"]]["account"] for r in rows}),
            "species_train": len({r["species"] for r in rows if r["part"] == "train"}),
            "species_dev": len({r["species"] for r in rows if r["part"] == "dev"}),
            "lossless_train": sum(r["lossless"] for r in rows if r["part"] == "train"),
            "lossless_dev": sum(r["lossless"] for r in rows if r["part"] == "dev"),
        }
    n_files = Counter(c["account"] for c in cands)
    accounts = {rule: {"accounts": len(accs), "files": sum(n_files[a] for a in accs),
                       "by_source": dict(Counter(a.split(":")[0] for a in accs)),
                       "list": [{"account": a, "files": n_files[a]} for a in sorted(accs, key=lambda a: (-n_files[a], a))]}
                for rule, accs in res["accounts_out"].items()}

    # rule a and rule c in detail (counts only)
    verdicts = Counter((by_id[i]["source"], v[0], v[2]) for i, v in res["verdict"].items() if v[0])
    names = {s: {"exact": sum(n for (src, kind, _), n in verdicts.items() if src == s and kind == "held"),
                 "possible": sum(n for (src, kind, _), n in verdicts.items() if src == s and kind == "possible"),
                 "by_rule": {f"{kind}: {rule}": n for (src, kind, rule), n in sorted(verdicts.items()) if src == s}}
             for s in SOURCES}
    eco_names = {h["unit"] for h in held if h["set"] == "eco_test"}
    names["matches_to_an_eco_test_name"] = {
        kind: sum(1 for i, v in res["verdict"].items() if v[0] == kind and v[1] in eco_names)
        for kind in ("held", "possible")}
    sel_accounts = {by_id[i]["account"] for i in sel_ids}
    clause = "given name and surname initial"
    other = {acc for acc in res["abbreviated"]
             if any(res["verdict"][c["id"]][0] and res["verdict"][c["id"]][2] != clause
                    for c in cands if c["account"] == acc)}
    names["given_name_and_surname_initial"] = {
        "accounts_out": [{"account": acc, "held_names": m["held_names"], "why": m["why"], "files": n_files[acc],
                          "also_out_by_another_reading_of_the_name": acc in other}
                         for acc, m in sorted(res["abbreviated"].items()) if m["out"]],
        "matched_and_kept": [{"account": acc, "held_names": m["held_names"], "why": m["why"],
                              "files": n_files[acc], "selected": acc in sel_accounts}
                             for acc, m in sorted(res["abbreviated"].items()) if not m["out"]]}
    script = defaultdict(set)
    for c in cands:
        for n in c["names"]:
            if other_script(n):
                script[other_script(n)].add(c["account"])
    names["other_scripts"] = {
        "accounts_with_a_cyrillic_or_greek_name_read_in_latin_letters": len(script["latin"]),
        "of_those_selected": len(script["latin"] & sel_accounts),
        "accounts_with_a_name_the_rule_cannot_read": len(script["unread"]),
        "selected_accounts_with_a_name_the_rule_cannot_read": len(script["unread"] & sel_accounts),
        "note": "A name in a script outside the table gives the name rule nothing to compare; the login of "
                "such an account is still compared."}
    outing = Counter((by_id[i]["source"], clause, held_by_id[h]["set"]) for i, (h, clause) in res["c_hit"].items())
    rule_c = {"files": len(res["c_hit"]),
              "by_source_clause_and_held_set": {f"{s} | {clause} | {hs}": n for (s, clause, hs), n in sorted(outing.items())},
              "files_hit_only_through_the_country": sum("country" in cl for _, cl in res["c_hit"].values()),
              "accounts_hit_only_through_the_country": len(
                  {by_id[i]["account"] for i, (_, cl) in res["c_hit"].items()}
                  - {by_id[i]["account"] for i, (_, cl) in res["c_hit"].items() if "country" not in cl})}
    margin = Counter((by_id[i]["source"], cl, held_by_id[h]["set"]) for i, (h, cl) in res["m_hit"].items())
    rule_c["file_margin"] = {
        "what": "File only: the same species within 3 days and 30 km of any held recording; within 1 day "
                "and by country where a place is missing.",
        "files": len(res["m_hit"]),
        "files_no_other_rule_removes": sum(hits[i] == ["c_margin"] for i in res["m_hit"]),
        "by_source_clause_and_held_set": {f"{s} | {cl} | {hs}": n for (s, cl, hs), n in sorted(margin.items())}}
    # what the country fallback costs: accounts whose every rule c hit is against a held row with no
    # coordinates, and their files that no other rule removes
    by_country = ({by_id[i]["account"] for i in res["c_hit"]}
                  - {by_id[i]["account"] for i, (_, cl) in res["c_hit"].items() if "country" not in cl})
    c_rules = {"c_outing", "account_c_outing"}
    cost = [{"account": acc, "files": sum(c["account"] == acc for c in cands),
             "files_no_other_rule_removes": sum(c["account"] == acc and set(hits[c["id"]]) <= c_rules
                                                for c in cands)}
            for acc in sorted(by_country)]
    cost.sort(key=lambda x: (-x["files_no_other_rule_removes"], x["account"]))
    rule_c["cost_of_the_country_fallback"] = {
        "accounts": len(cost), "files": sum(x["files"] for x in cost),
        "files_no_other_rule_removes": sum(x["files_no_other_rule_removes"] for x in cost),
        "list": cost}

    # rule b
    caught = ("a_name", "c_outing", "account_c_outing")
    m_files = sorted(a for a in res["confirmed"] if not set(hits[a]) & set(caught))
    r = res["gate_step"]["r"]
    e = expected_missed(len(m_files), r)
    held_set_of = defaultdict(set)
    how = defaultdict(set)
    for a, b, s in res["matches"]["held"]:
        if s >= t and b in held_by_id:
            held_set_of[a].add(held_by_id[b]["set"])
            if a in res["confirmed"]:
                how[a].add("date or place agrees" if agrees(by_id[a], held_by_id[b]) else "two files, one recordist")
    fingerprint = {
        "threshold": t, "gate_threshold": res["steps"][0]["threshold"], "two_hits_reading": TWO_HITS,
        "two_hits_clause": {
            "account_out": [g for g in res["two_hits"] if g["outcome"] == "account out"],
            "saved_by_the_exemption": [g for g in res["two_hits"] if g["outcome"].startswith("exempt")],
            "two_files_against_one_held_recording": [g for g in res["two_hits"]
                                                     if g["outcome"].startswith("one held recording")],
            "exempt_xeno_canto_accounts": len(res["exempt"])},
        "ceiling": LONE_CEILING, "ceiling_fired": t != res["steps"][0]["threshold"],
        "ceiling_looks_at": list(res["complete"]),
        "threshold_kept_from_the_frozen_run": res["fixed"] is not None,
        "threshold_the_ceiling_would_choose": res["by_ceiling"],
        "ceiling_would_have_moved_the_threshold": res["fixed"] is not None and res["by_ceiling"] != t,
        "class_species_rows_still_to_arrive": {s: res.get("waiting", {}).get(s, 0) for s in SOURCES},
        "halving_steps": res["steps"],
        "r": r, "recall_per_encoding": res["gate_step"]["recall"],
        "M_confirmed_copies_not_caught_by_a_or_c": len(m_files), "E_expected_missed_copies": round(e, 4),
        "level": level(r, e), "widened_rule_c_against_every_held_recording": res["widen_all"],
        "files_with_a_hit": len(res["best"]),
        "confirmed_copies": [{"recording_id": a, "source": by_id[a]["source"], "account": by_id[a]["account"],
                              "score": round(res["best"][a], 4), "held_set": sorted(held_set_of[a]),
                              "how": sorted(how[a]),
                              "caught_by_a_or_c": bool(set(hits[a]) & set(caught))}
                             for a in sorted(res["confirmed"], key=natural)],
        "lone_hits": [{"recording_id": a, "source": by_id[a]["source"], "score": round(s, 4),
                       "held_set": sorted(held_set_of[a]),
                       "other_rules": sorted(set(hits[a]) - {"b_fingerprint"}, key=order.get)}
                      for a, s in sorted(res["lone"].items(), key=lambda kv: natural(kv[0]))],
        "lone_hits_by_source": dict(Counter(by_id[a]["source"] for a in res["lone"])),
        "lone_hits_no_other_rule_by_source": dict(Counter(by_id[a]["source"] for a in res["lone"]
                                                          if a not in res["before_b"])),
        "screened_files_by_source": dict(res["screened"]),
    }

    # what a fingerprint covers
    moved = [c for c in cands if c.get("span_key")]
    span_only = res["matches"].get("span_only", {})
    coverage = {
        "stretch_of_audio_per_source": dict(COVERAGE),
        "training_windows": "Training windows are cut from those stretches alone: the first 60 s of an "
                            "iNaturalist or xeno-canto file, and the chosen span of a BioAcoustica tape.",
        "span_fingerprint_made_from": "the stored windows of the span (the shards that train), because "
                                      "data/fingerprint.py decodes a file from its start only",
        "bioacoustica_tapes_whose_span_does_not_start_the_tape": len(moved),
        "of_those_fingerprinted_on_the_span": sum(c.get("fp") == "ok" for c in moved),
        "of_those_selected": sum(c["id"] in sel_ids for c in moved),
        "bioacoustica_tapes_with_no_span_on_record": sum(c.get("span_key", "") is None for c in cands),
        "pairs_only_the_span_fingerprint_found": {
            "against_held": [{"recording_id": a, "score": round(sc, 4)}
                             for a, _, sc in span_only.get("held", []) if sc >= t],
            "against_training": [{"recording_id": a, "training_id": b, "score": round(sc, 4)}
                                 for a, b, sc in span_only.get("train", []) if sc >= t],
            "between_new_files": [{"a": a, "b": b, "score": round(sc, 4)}
                                  for a, b, sc in span_only.get("new", []) if sc >= t]}}

    # tails and blind spots
    long_by = Counter(h["set"] for h in held if h["long"])
    no_fp = [h for h in held if not h.get("has_fp")]
    blind = {
        "held_recordings_longer_than_60_s": {k: long_by[k] for k in ("val", "test", "eco_test")},
        "held_recordings": dict(Counter(h["set"] for h in held)),
        "held_recordings_with_no_fingerprint": dict(Counter(h["set"] for h in no_fp)),
        "of_those_with_date_species_and_coordinates": dict(Counter(
            h["set"] for h in no_fp if h["day"] is not None and h["place"])),
        "of_those_with_date_species_and_country_only": dict(Counter(
            h["set"] for h in no_fp if h["day"] is not None and not h["place"] and h.get("country"))),
        "of_those_with_no_date": dict(Counter(h["set"] for h in no_fp if h["day"] is None)),
        "held_recordings_without_coordinates": dict(Counter(h["set"] for h in held if not h["place"])),
        "held_recordings_without_a_date": dict(Counter(h["set"] for h in held if h["day"] is None)),
        "eco_test_recordists_in_the_name_rule": len(eco_names),
        "note": ("Rule b cannot see a held recording that has no fingerprint (no whole 5 s window, or no "
                 "shard). Rule a covers every ECO-test recordist by name. Rule c covers an ECO-test recording "
                 "that has a date: within 5 km when it has coordinates, by country when it has none. An "
                 "ECO-test recording with no date is covered by rule a alone."),
    }

    # exposed set: selected files of accounts that show no user name, per val species
    val_species = {h["species"] for h in held if h["set"] == "val"}
    exposed = Counter()
    exposed_other = 0
    for rrow in sel:
        c = by_id[rrow["recording_id"]]
        if not c["has_user_name"]:
            if c["species"] in val_species:
                exposed[(rrow["part"], c["species"])] += 1
            else:
                exposed_other += 1
    exposed_set = {
        "selected_files_of_accounts_with_no_user_name": sum(not by_id[i]["has_user_name"] for i in sel_ids),
        "accounts": len({by_id[i]["account"] for i in sel_ids if not by_id[i]["has_user_name"]}),
        "on_val_species": {p: sum(n for (pp, _), n in exposed.items() if pp == p) for p in ("train", "dev")},
        "on_other_species": exposed_other,
        "train_per_val_species": {s: n for (p, s), n in sorted(exposed.items()) if p == "train"},
        "dev_per_val_species": {s: n for (p, s), n in sorted(exposed.items()) if p == "dev"},
    }

    # natural positives: files by people already in training, against the training fingerprints
    train_by_id = {x["id"]: x for x in project["train"]}
    hit_person = defaultdict(set)
    for a, b, s in res["matches"]["train"]:
        if s >= t and b in train_by_id:
            hit_person[a].add(train_by_id[b]["person"])

    def positives(files):
        files = [c for c in files if c.get("fp") == "ok"]
        matched = [c for c in files if c["id"] in hit_person]
        same = [c for c in matched if res["unit_of"][c["account"]] in hit_person[c["id"]]]
        scores = sorted(res["t_best"][c["id"]] for c in matched)
        return {"files_with_a_fingerprint": len(files), "match_training": len(matched),
                "match_training_of_the_same_person": len(same),
                "score_lowest_median_highest": [round(scores[0], 4), round(scores[len(scores) // 2], 4),
                                                round(scores[-1], 4)] if scores else [],
                "matches_left_at_each_halving_step": {
                    str(st["threshold"]): sum(res["t_best"][c["id"]] >= st["threshold"] for c in matched)
                    for st in res["steps"]}}
    natural_positives = {
        "inaturalist_files_listed_as_a_training_recordist": positives(
            [c for c in cands if c["source"] == INAT and c["known"].endswith("(train)")]),
        "inaturalist_files_of_any_recordist_of_records_csv": positives(
            [c for c in cands if c["source"] == INAT and c["known"]]),
        "ingrisch_tapes": positives([c for c in cands if c["source"] == BA and c["account"] == "ba:ingrisch_s"]),
        "all_new_files_matching_training": len(res["t_best"]),
        "of_those_confirmed": len(res["t_confirmed"]),
        "of_those_lone": len(res["t_lone"]),
        "lone_by_source": dict(Counter(by_id[a]["source"] for a in res["t_lone"])),
    }

    # links, units and the dev draw
    reasons = defaultdict(set)
    for why, a, b in res["links"].why:
        reasons[why].add((a, b))
    linking = {"pairs_by_reason": {k: len(v) for k, v in sorted(reasons.items())},
               "accounts_by_reason": {k: len({x for p in v for x in p if not x.startswith("train:")})
                                      for k, v in sorted(reasons.items())},
               "links_refused_because_they_would_join_two_training_recordists": [
                   {"reason": why, "a": a, "b": b} for why, a, b in res["multi_train"]],
               "new_pairs_at_the_threshold": sum(s >= t for _, _, s in res["matches"]["new"]),
               "new_files_confirmed_as_copies_between_accounts": len(res["n_confirmed"]),
               "new_files_with_a_lone_hit_between_accounts": len(res["n_lone"]),
               "dev_and_train_pairs_resolved_by_removing_the_dev_file": res["dev_pairs"],
               "link_score": LINK_SCORE,
               "what_links": "A fingerprint pair links two accounts, or names an account as a training "
                             "recordist, at the link score or when date and place both agree.",
               "pairs_agreeing_in_date_or_place_only_and_not_linked": {
                   "against_training": sum(
                       1 for a, b, sc in res["matches"]["train"]
                       if sc >= t and a in by_id and b in train_by_id and agrees(by_id[a], train_by_id[b])
                       and not strong(by_id[a], train_by_id[b], sc)),
                   "between_new_accounts": sum(
                       1 for a, b, sc in res["matches"]["new"]
                       if sc >= t and a in by_id and b in by_id and agrees(by_id[a], by_id[b])
                       and not strong(by_id[a], by_id[b], sc))},
               "copies_between_selected_files_of_two_accounts": res["copy_pairs"],
               "files_removed_as_copy_of_new": dict(Counter(by_id[i]["source"] for i, v in hits.items()
                                                            if "copy_of_new" in v))}
    # the plan links such accounts for the draw; it does not pass a removal on along a link
    acc_rules = ("a_name", "account_c_outing", "account_confirmed_copy", "account_home_range")
    gone_units = {res["unit_of"][c["account"]] for c in cands if set(hits[c["id"]]) & set(acc_rules)}
    gone_accounts = {c["account"] for c in cands if set(hits[c["id"]]) & set(acc_rules)}
    beside = [r for r in sel if r["unit"] in gone_units and by_id[r["recording_id"]]["account"] not in gone_accounts]
    beside_n = Counter(by_id[r["recording_id"]]["account"] for r in beside)
    removed_in = defaultdict(set)
    for c in cands:
        if set(hits[c["id"]]) & set(acc_rules):
            removed_in[res["unit_of"][c["account"]]].add(c["account"])
    linking["residual_selected_accounts_linked_to_a_removed_account"] = {
        "note": "Removal is not passed along a link. These accounts share a unit with an account a leak rule "
                "removed, and their files are selected.",
        "files": dict(Counter(r["source"] for r in beside)), "accounts": len(beside_n),
        "list": [{"account": acc, "selected_files": n, "unit": res["unit_of"][acc],
                  "removed_accounts_in_the_unit": sorted(removed_in[res["unit_of"][acc]])}
                 for acc, n in sorted(beside_n.items(), key=lambda kv: (-kv[1], kv[0]))]}
    sources_of = defaultdict(set)
    for rrow in sel:
        sources_of[rrow["unit"]].add(rrow["source"])
    linking["units"] = {
        "distinct": len(sources_of),
        "existing_training_recordists": len(set(sources_of) & set(res["unit_train"])),
        "in_more_than_one_source": sum(len(v) > 1 for v in sources_of.values()),
        "existing_training_recordists_by_files": [
            {"unit": u, "files": n, "accounts": len({by_id[r["recording_id"]]["account"] for r in sel
                                                     if r["unit"] == u})}
            for u, n in sorted(Counter(r["unit"] for r in sel if r["unit"] in res["unit_train"]).items(),
                               key=lambda kv: (-kv[1], kv[0]))]}
    dev_units = sorted({r["unit"] for r in sel if r["part"] == "dev"})
    never = Counter(why for v in res["never_dev"].values() for why in v)
    n_sel = Counter(by_id[r["recording_id"]]["account"] for r in sel)
    # the accounts that this reason alone keeps out: without it the seed would draw their unit
    members, source_of = defaultdict(set), {c["account"]: c["source"] for c in cands}
    for acc, u in res["unit_of"].items():
        members[u].add(acc)
    drawn_but = set()
    for acc in res["doubt"]:
        u = res["unit_of"].get(acc)
        if u is not None and not res["frozen"] and u not in res["unit_train"] and seeded("dev", u) < DEV_SHARE \
                and all(source_of[m] == INAT and res["never_dev"].get(m, set()) <= res["doubt"].get(m, set())
                        for m in members[u]):
            drawn_but.add(acc)
    train_matcher = fc.Held({x["name"] for x in project["train"]})
    loose = set()
    for rrow in sel:
        if rrow["part"] == "dev":
            c = by_id[rrow["recording_id"]]
            if c["account"] not in loose and any(train_matcher.match(p)[0] for p in c["persons"]):
                loose.add(c["account"])
    dev = {"share": DEV_SHARE, "seed": SEED, "units_that_could_be_drawn": len(res["dev_pool"]),
           "units_drawn": sum(res["part_of"][u] == "dev" for u in res["dev_pool"]),
           "units_with_a_selected_file": len(dev_units),
           "accounts_kept_out_of_dev_by_reason": dict(never),
           "accounts_kept_out_of_dev_for_their_fingerprints": [
               {"account": acc, "why": sorted(why), "selected_files": n_sel[acc],
                "files_matching_training": sum(by_id[i]["account"] == acc for i in res["t_best"]),
                "files_with_a_lone_hit_against_held": sum(by_id[i]["account"] == acc for i in res["lone"]),
                "drawn_for_dev_but_for_this": acc in drawn_but}
               for acc, why in sorted(res["doubt"].items())],
           "units_moved_to_training_for_a_date_and_place_shared_with_a_training_file": len(res["flipped"]),
           "dev_accounts_with_a_loose_name_match_to_a_training_recordist": len(loose)}

    # extra rules
    groups = res["sha"]
    extra = {
        "altered_audio_files": sum("altered_audio" in hits[c["id"]] for c in cands),
        "byte_identical_groups": dict(Counter(g[0]["source"] for g in groups.values())),
        "byte_identical_files_in_groups": dict(Counter(c["source"] for g in groups.values() for c in g)),
        "byte_identical_groups_spanning_accounts": sum(len({c["account"] for c in g}) > 1 for g in groups.values()),
        "byte_identical_groups_spanning_species": sum(len({c["species"] for c in g}) > 1 for g in groups.values()),
        "removed_as_byte_identical_species_conflict": dict(Counter(
            by_id[i]["source"] for i, v in hits.items() if "byte_identical_species_conflict" in v)),
        "removed_as_byte_identical_copy": dict(Counter(by_id[i]["source"] for i, v in hits.items()
                                                       if "byte_identical_copy" in v)),
        "removed_as_copy_of_a_removed_file": dict(Counter(by_id[i]["source"] for i, v in hits.items()
                                                          if "copy_of_removed" in v)),
        "selected_files_by_a_training_recordist": dict(Counter(
            r["source"] for r in sel if r["unit"] in res["unit_train"])),
    }

    # temperature fields of the selected BioAcoustica rows
    ba = [r for r in sel if r["source"] == BA]
    temps = {"selected_rows": len(ba), "with_a_reading": sum(r["temp_mean_c"] != "" for r in ba),
             "with_a_reading_and_lossless": sum(r["temp_mean_c"] != "" and r["lossless"] == 1 for r in ba),
             "species_with_a_reading": len({r["species"] for r in ba if r["temp_mean_c"] != ""}),
             "units_with_a_reading": len({r["unit"] for r in ba if r["temp_mean_c"] != ""}),
             "parse_rules": dict(sorted(res["parse_rules"].items())),
             "lamp_lit": sum(r["lamp_lit"] == 1 for r in ba), "sun": sum(r["sun"] == 1 for r in ba),
             "caged": sum(r["caged"] == 1 for r in ba),
             "with_a_reading_and_lamp_lit": sum(r["temp_mean_c"] != "" and r["lamp_lit"] == 1 for r in ba),
             "with_a_reading_and_sun": sum(r["temp_mean_c"] != "" and r["sun"] == 1 for r in ba),
             "with_a_reading_and_caged": sum(r["temp_mean_c"] != "" and r["caged"] == 1 for r in ba),
             "start_and_end_too_far_apart_no_mean": sum(
                 r["temp_parsed"] == 0 and r["temp_start_c"] != "" and r["temp_end_c"] != "" for r in ba),
             "reading_given_and_not_taken": sum(r["temp_parsed"] == 0 for r in ba)}

    # reported, not acted on
    mapping = Counter()
    for c in cands:
        if c["source"] == BA and c["species"] and c["row"].get("species_match") in ("gbif synonym", "gbif fuzzy match"):
            mapping[(c["row"]["species_match"], c["row"]["species_source"], c["species"],
                     "selected" if c["id"] in sel_ids else "not selected")] += 1
    by_map = defaultdict(lambda: {"rows": 0, "selected": 0})
    for (howm, src, dst, state), n in mapping.items():
        d = by_map[(howm, src, dst)]
        d["rows"] += n
        d["selected"] += n if state == "selected" else 0
    species_mapping = [{"how": howm, "source_name": src, "class_name": dst, **d}
                       for (howm, src, dst), d in sorted(by_map.items())]
    noted = {
        "bioacoustica_rows_by_mapping": dict(Counter(
            c["row"].get("species_match", "") for c in cands if c["source"] == BA and c["species"])),
        "inaturalist_selected_with_app_suggested_id": {
            p: sum(1 for r in sel if r["source"] == INAT and r["part"] == p
                   and "vision_id" in by_id[r["recording_id"]]["flags"]) for p in ("train", "dev")},
        "selected_bioacoustica_rows_with_uncertain_id": sum(
            "uncertain_id" in by_id[r["recording_id"]]["flags"] for r in ba),
        "selected_rows_with_no_date": dict(Counter(r["source"] for r in sel
                                                  if by_id[r["recording_id"]]["day"] is None)),
        "selected_rows_with_no_coordinates": dict(Counter(r["source"] for r in sel
                                                         if not by_id[r["recording_id"]]["place"])),
    }

    frozen = res["frozen"]
    freeze = {
        "frozen_rows": len(frozen), "new_rows": len(sel) - len(frozen),
        "new_rows_by_source": dict(Counter(r["source"] for r in sel if r["recording_id"] not in frozen)),
        "new_files_removed_as_would_link_frozen_dev": dict(Counter(
            by_id[i]["source"] for i, v in hits.items() if "would_link_frozen_dev" in v)),
        "frozen_rows_a_rule_hits_now": {i: v for i, v in sorted(res["held_back"].items()) if v},
        "frozen_accounts_with_evidence_from_new_files": [
            {"account": acc, "rules": sorted(rules),
             "frozen_rows": sum(by_id[i]["account"] == acc for i in frozen),
             "new_files_removed": sum("new_row_held_hit" in hits[c["id"]] for c in cands if c["account"] == acc)}
            for acc, rules in sorted(res["news"].items())],
        "new_files_removed_as_new_row_held_hit": dict(Counter(
            by_id[i]["source"] for i, v in hits.items() if "new_row_held_hit" in v)),
        "new_files_removed_as_new_row_species_conflict": dict(Counter(
            by_id[i]["source"] for i, v in hits.items() if "new_row_species_conflict" in v)),
        "links_left_out_because_only_new_files_carry_them": dict(Counter(w[0] for w in res["left"])),
        "threshold_kept_from_the_frozen_run": res["fixed"],
        "not_applied_to_frozen_rows": None if res["not_applied"] is None else {
            "what": "What the rules as they are now would change in the frozen rows; none of it is applied. "
                    "a_name: the wider name rule (й, ё, ї, ў read by the table as well; every word of a held "
                    "name as a possible given name) would remove these rows. never_dev: the wider name "
                    "rule, or a possible name match to a person of the new xeno-canto or BioAcoustica rows, "
                    "would move these dev accounts to the training part. same_decoded_audio: frozen rows "
                    "of a source with no sha256 whose decoded audio is the same; all but the first of each "
                    "list would be removed as byte_identical_copy.",
            "a_name": {"accounts": len(res["not_applied"]["a_name"]),
                       "files": sum(res["not_applied"]["a_name"].values()),
                       "list": [{"account": acc, "files": n} for acc, n in res["not_applied"]["a_name"].items()]},
            "never_dev": {"accounts": len(res["not_applied"]["never_dev"]),
                          "dev_files": sum(v["dev_files"] for v in res["not_applied"]["never_dev"].values()),
                          "list": [{"account": acc, **v} for acc, v in res["not_applied"]["never_dev"].items()]},
            "same_decoded_audio": {"groups": len(res["not_applied"]["same_decoded_audio"]),
                                   "files_that_would_go": sum(len(g) - 1 for g in res["not_applied"]["same_decoded_audio"]),
                                   "list": res["not_applied"]["same_decoded_audio"]}},
        "removed_rows_written_back": len(res["gone"]),
        "of_those_no_rule_hits_now": dict(Counter(
            by_id[i]["source"] for i, v in hits.items() if "removed_before" in v)),
        "note": "With --freeze the rows of the earlier selection are written back as they are, and so are "
                "the rows of its removed.csv for the files that run screened. Every other row is new: "
                "never dev, after the frozen rows of its cell. A frozen row is never removed here. The "
                "must-be-zero checks stop the run when a leak rule hits a frozen row on the word of the "
                "rows that run acted on; what only new files say against a frozen account takes out the "
                "new files (new_row_held_hit, new_row_species_conflict, would_link_frozen_dev) and is "
                "listed here. The counts by rule in this report are this run's own; removed.csv keeps the "
                "earlier rule of a row written back. The next rerun freezes this run's selection.csv and "
                "removed.csv."}

    return {"what": "leak screen and frozen priority order of data/build_expansion.py",
            "inputs": seen, "seed": SEED, "sources": sources, "accounts_removed": accounts,
            "freeze": freeze, "fingerprint_coverage": coverage,
            "listed_by_hand": {
                **res.get("drop_file", {"file": "", "sha256": "", "ids_listed": len(res["drop"])}),
                "rows_removed": sum("listed_by_hand" in r["all_rules"].split(";") for r in res["removed"]),
                "of_those_by_no_other_rule": sum(r["all_rules"] == "listed_by_hand" for r in res["removed"]),
                "ids_not_among_the_candidates": len(res["drop"] - set(by_id))},
            "rule_a_names": names, "rule_c_outings": rule_c, "fingerprint": fingerprint,
            "tails_and_blind_spots": blind, "exposed_set": exposed_set, "home_range": res["ranges"],
            "natural_positives": natural_positives, "linking": linking, "dev": dev, "extra_rules": extra,
            "bioacoustica_temperature": temps, "bioacoustica_species_mapping": species_mapping,
            "noted_not_acted_on": noted, "must_be_zero": zeros,
            "selection_rows": len(sel), "removed_rows": len(res["removed"])}


# ----------------------------------------------------------------------------- command line

def load_candidates(a):
    done, _, rate = xc_complete(a.xc_dir)
    inat = load_manifest(a.inat, a.inat_state)
    ba = load_manifest(a.bioacoustica, a.bioacoustica_state)
    xc = read_csv(a.xc)
    spans = a.bioacoustica_shards / "spans.csv"
    spans = {r["recording_id"]: r["span_start_s"] for r in read_csv(spans)} if spans.exists() else None
    failed = a.xc_dir / "prepare_failures.csv"
    failed = {r["recording_id"] for r in read_csv(failed)} if failed.exists() else set()
    gbif = load_manifest(a.gbif) if a.gbif else []
    commons = load_manifest(a.commons) if a.commons else []
    seen = {INAT: {"path": str(a.inat), "rows": len(inat), "downloaded": sum(r["status"] == "ok" for r in inat)},
            GBIF: {"path": str(a.gbif or ""), "rows": len(gbif), "downloaded": sum(r["status"] == "ok" for r in gbif)},
            COMMONS: {"path": str(a.commons or ""), "rows": len(commons),
                      "downloaded": sum(r["status"] == "ok" for r in commons)},
            BA: {"path": str(a.bioacoustica), "rows": len(ba), "downloaded": sum(r["status"] == "ok" for r in ba)},
            XC: {"path": str(a.xc), "rows": len(xc), "downloaded": sum(r["recording_id"] in done for r in xc)}}
    for s in SOURCES:
        log(f"{s}: {seen[s]['rows']} rows in {seen[s]['path']}, {seen[s]['downloaded']} on disk")
    return (inat_candidates(inat) + ba_candidates(ba, spans)
            + xc_candidates(xc, done, rate, failed, decoded_hashes(a.xc_dir)) + gbif_candidates(gbif)
            + gbif_candidates(commons, COMMONS, "new_commons")), seen


def still_to_arrive(cands, classes):
    """Class-species rows per source that are not on disk and may still come: a source with none is
    complete, and only then does the ceiling on lone hits look at it."""
    return Counter(c["source"] for c in cands
                   if c["species"] in classes and (c["status"] == "pending" or c["status"].startswith("deferred")))


def on_hold(doc):
    """The HOLD_KEYS of a report's freeze part that are not empty: what a person has to look at."""
    return [k for k in HOLD_KEYS if doc["freeze"][k]]


def read_drop(path):
    """The hand list of ids to remove: one id per line, '#' starts a comment. Returns the ids and what the
    report says of the file. No file, no ids."""
    path = Path(path)
    if not path.exists():
        return set(), {"file": str(path), "sha256": "", "ids_listed": 0}
    raw = path.read_bytes()
    ids = {line.split("#", 1)[0].strip() for line in raw.decode("utf-8").splitlines()} - {""}
    return ids, {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "ids_listed": len(ids)}


def read_frozen(path):
    """The rows of an earlier selection.csv, by id. A file with no rows is not a selection: the run stops."""
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"{path} has no rows: --freeze takes the selection.csv of an earlier run")
    missing = [c for c in SELECTION_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} lacks the columns {missing}")
    out = {r["recording_id"]: r for r in rows}
    if len(out) != len(rows):
        raise SystemExit(f"{path} holds an id twice")
    return out


def read_removed(path):
    """The rows of the removed.csv written with a frozen selection, by id, for the files that run screened.
    A row whose reported rule is one of TRANSIENT is left out: the file was not on disk then, or had no
    fingerprint yet, so no rule was the last word on it and this run screens it afresh."""
    rows = read_csv(path)
    missing = [c for c in REMOVED_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} lacks the columns {missing}")
    return {r["recording_id"]: r for r in rows if r["rule"] not in TRANSIENT}


def settled(frozen, gone):
    """With frozen rows: the ids whose evidence the earlier run acted on. They are its selected rows and
    the files it screened and removed, less the files it set aside (SET_ASIDE): what such a file says
    against a frozen row was reported then and is not counted now. Every other candidate is new."""
    return set(frozen) | {i for i, r in (gone or {}).items() if not set(r["all_rules"].split(";")) & set(SET_ASIDE)}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inat", type=Path, default=HERE / ".cache" / "inat" / "records.csv",
                    help="iNaturalist manifest (or listing.csv with --inat-state)")
    ap.add_argument("--inat-state", type=Path, help="state.jsonl, when --inat is a listing.csv")
    ap.add_argument("--inat-audio", type=Path, nargs="+", default=[HERE / ".cache" / "inat" / "audio"],
                    help="one or more folders of the iNaturalist files (a late fetch keeps its own folder)")
    ap.add_argument("--bioacoustica", type=Path, default=HERE / ".cache" / "bioacoustica" / "records.csv")
    ap.add_argument("--bioacoustica-state", type=Path)
    ap.add_argument("--bioacoustica-audio", type=Path, default=HERE / ".cache" / "bioacoustica" / "audio")
    ap.add_argument("--bioacoustica-shards", type=Path, default=HERE / ".cache" / "expand" / "bioacoustica",
                    help="where the prepared BioAcoustica spans are: spans.csv, clips.csv, decoded.csv, spectrograms/")
    ap.add_argument("--xc", type=Path, default=HERE / ".cache" / "expand" / "xc" / "records.csv",
                    help="records of the xeno-canto subset (data/select_xc_subset.py)")
    ap.add_argument("--xc-dir", type=Path, default=HERE / ".cache" / "expand" / "xc",
                    help="where its clips.csv, decoded.csv and spectrograms/ are")
    ap.add_argument("--gbif", type=Path, help="manifest of the GBIF sound datasets (data/fetch_more.py gbif); "
                                              "none by default")
    ap.add_argument("--gbif-audio", type=Path, default=HERE / ".cache" / "gbif_media" / "audio")
    ap.add_argument("--commons", type=Path, help="manifest of the Wikimedia Commons files (data/fetch_more.py "
                                                 "commons); none by default")
    ap.add_argument("--commons-audio", type=Path, default=HERE / ".cache" / "commons" / "audio")
    ap.add_argument("--records", type=Path, default=HERE / "records.csv")
    ap.add_argument("--split", type=Path, default=HERE / "splits" / "exp1_fold1.csv")
    ap.add_argument("--eco-records", type=Path, default=HERE / ".cache" / "eco" / "records.csv")
    ap.add_argument("--eco-meta", type=Path, default=HERE / ".cache" / "eco" / "meta" / "recording_metadata.csv",
                    help="ECOSoundSet metadata: only the country of each recording is read")
    ap.add_argument("--fp-root", type=Path, default=FP_ROOT)
    ap.add_argument("--gate", type=Path, default=GATE)
    ap.add_argument("--work", type=Path, default=WORK, help="match files and pair-level detail (git-ignored)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--two-hits", choices=("files", "recordings"), default=TWO_HITS,
                    help="what 'two (b) hits against one held recordist' needs: two files of one account "
                         "(default), or two files that match two different held recordings")
    ap.add_argument("--only-matches", action="store_true", help="stop once the fingerprint pairs are stored")
    ap.add_argument("--freeze", type=Path, metavar="FILE",
                    help="an earlier selection.csv: its rows keep their part, unit and priority and are never "
                         "removed or drawn again; the run only adds rows, and none of them to the dev part. "
                         "Reruns chain: freeze the selection.csv and removed.csv of the previous rerun (the "
                         "pair the caches were built from), never an older pair")
    ap.add_argument("--freeze-removed", type=Path, metavar="FILE",
                    help="the removed.csv written with that selection: the files it screened stay removed; "
                         "a file it reported as not_downloaded or no_fingerprint is screened afresh")
    ap.add_argument("--freeze-threshold", type=float, metavar="T",
                    help=f"with --freeze: the fingerprint threshold of the frozen run (default {FROZEN_THRESHOLD}); "
                         "it is kept, and the ceiling on lone hits is reported without moving it")
    ap.add_argument("--drop-ids", type=Path, default=DROP, metavar="FILE",
                    help="a hand list of recording ids, one per line, '#' starts a comment: each is removed "
                         "as listed_by_hand whatever the rules say. A frozen selected row in the list stops "
                         "the run. No file, no list")
    return ap.parse_args(argv)


def held_fingerprints(project, fp_root=FP_ROOT):
    """Mark each held row with has_fp: whether its store holds a fingerprint for it."""
    import fingerprint as fp
    stores = {}
    for h in project["held"]:
        name, key = h["fp"]
        if name not in stores:
            p = Path(fp_root) / name
            stores[name] = fp.Store(p) if (p / "meta.json").exists() else None
        s = stores[name]
        i = s.at.get(key) if s else None
        h["has_fp"] = i is not None and int(s.rows[i]["frames"]) > 0


def uncaught_copies(res):
    """M: files confirmed as copies of a held recording that rules a and c had not already caught."""
    caught = {"a_name", "c_outing", "account_c_outing"}
    return sorted(a for a in res["confirmed"] if not set(res["hits"][a]) & caught)


def write_details(res, project, work):
    """Pair-level detail for a reader, under the work folder. It names held ids, so it stays out of
    experiments/."""
    by_id = res["by_id"]
    held = {h["id"]: h for h in project["held"]}
    t = res["threshold"]
    rows = [{"recording_id": a, "account": by_id[a]["account"], "held_id": b, "held_set": held[b]["set"],
             "held_recordist": held[b]["unit"], "score": f"{s:.4f}", "agrees": int(agrees(by_id[a], held[b])),
             "confirmed": int(a in res["confirmed"])}
            for a, b, s in res["matches"]["held"] if s >= t and a in by_id and b in held]
    write_csv(Path(work) / "held_pairs.csv", ["recording_id", "account", "held_id", "held_set", "held_recordist",
                                             "score", "agrees", "confirmed"], rows)
    rows = [{"recording_id": i, "account": by_id[i]["account"], "held_id": h, "held_set": held[h]["set"],
             "held_recordist": held[h]["unit"], "clause": clause}
            for i, (h, clause) in sorted(res["c_hit"].items())]
    write_csv(Path(work) / "outing_hits.csv", ["recording_id", "account", "held_id", "held_set", "held_recordist",
                                              "clause"], rows)
    write_csv(Path(work) / "links.csv", ["reason", "a", "b"],
              [dict(zip(("reason", "a", "b"), w)) for w in sorted(set(res["links"].why))])


def summary(doc):
    log("")
    log(f"{'source':14}{'candidates':>11}{'removed':>9}{'train':>7}{'dev':>6}{'units':>7}")
    for s in SOURCES:
        d = doc["sources"][s]
        log(f"{s:14}{d['candidates']:>11}{d['removed']:>9}{d['selected_train']:>7}{d['selected_dev']:>6}"
            f"{d['units']:>7}   ({d['units_that_are_existing_training_recordists']} units are existing "
            f"training recordists)")
        log("   first rule: " + ", ".join(f"{k} {v}" for k, v in d["removed_by_first_rule"].items()))
    f = doc["fingerprint"]
    log(f"threshold {f['threshold']} (ceiling fired: {f['ceiling_fired']}); files with a hit {f['files_with_a_hit']}, "
        f"confirmed {len(f['confirmed_copies'])}, lone {len(f['lone_hits'])}; "
        f"M {f['M_confirmed_copies_not_caught_by_a_or_c']}, E {f['E_expected_missed_copies']}")
    log("must be zero: " + ", ".join(f"{k} {v}" for k, v in doc["must_be_zero"].items()))


def main(argv=None):
    global TWO_HITS
    a = parse(argv)
    TWO_HITS = a.two_hits
    workers = max(1, min(a.workers, 3))          # a training run shares the machine
    if bool(a.freeze) != bool(a.freeze_removed):
        raise SystemExit("--freeze and --freeze-removed go together: the selection.csv and the removed.csv "
                         "of one earlier run")
    if a.freeze_threshold is not None and not a.freeze:
        raise SystemExit("--freeze-threshold goes with --freeze")
    frozen = read_frozen(a.freeze) if a.freeze else None      # read before anything is written
    gone = read_removed(a.freeze_removed) if a.freeze else None
    fixed = (FROZEN_THRESHOLD if a.freeze_threshold is None else a.freeze_threshold) if a.freeze else None
    drop, drop_file = read_drop(a.drop_ids)
    listed = sorted(drop & set(frozen or ()), key=natural)
    if listed:                                                # before the fingerprints: nothing is written
        raise SystemExit(f"{len(listed)} ids of {a.drop_ids} are frozen selected rows: {listed[:5]}")
    project = load_project(a.records, a.split, a.eco_records, a.eco_meta)
    cands, seen = load_candidates(a)
    a.work.mkdir(parents=True, exist_ok=True)
    update_stores(cands, {INAT: a.inat_audio, BA: a.bioacoustica_audio, GBIF: a.gbif_audio,
                                COMMONS: a.commons_audio}, a.xc_dir, a.fp_root,
                  a.work, workers,
                  a.bioacoustica_shards)
    fingerprint_state(cands, a.fp_root)
    matches = all_matches(cands, project, a.fp_root, a.work, workers)
    log("fingerprint pairs at or above the gate's threshold: "
        + ", ".join(f"{k} {len(matches[k])}" for k in ("held", "train", "new"))
        + "; found by a span fingerprint alone: "
        + ", ".join(f"{k} {len(v)}" for k, v in matches["span_only"].items()))
    if a.only_matches:
        return
    held_fingerprints(project, a.fp_root)
    gate = json.loads(a.gate.read_text())
    import fingerprint as fp
    if min(step["threshold"] for step in gate["halving_rule"]) < fp.THRESHOLD:
        raise SystemExit(f"{a.gate} asks for a threshold under the {fp.THRESHOLD} the pairs were scored at")
    waiting = still_to_arrive(cands, set(project["classes"]))
    complete = tuple(s for s in SOURCES if not waiting[s] and (s != GBIF or a.gbif)
                     and (s != COMMONS or a.commons))     # no --gbif: no GBIF source
    log("the ceiling on lone hits looks at: " + (", ".join(complete) or "no source")
        + "".join(f"; {s} still has {n} rows to arrive" for s, n in sorted(waiting.items())))
    res = screen(cands, project, matches, gate, complete=complete, frozen=frozen, gone=gone, fixed=fixed,
                 drop=drop)
    r = res["gate_step"]["r"]
    if r < 0.99 and expected_missed(len(uncaught_copies(res)), r) > 1:
        res = screen(cands, project, matches, gate, widen_all=True, complete=complete, frozen=frozen, gone=gone,
                     fixed=fixed, drop=drop)
    if fixed is not None and res["by_ceiling"] != res["threshold"]:
        log(f"the ceiling on lone hits would choose {res['by_ceiling']}; the frozen threshold {fixed} is kept")
    res["matches"], res["waiting"], res["drop_file"] = matches, dict(waiting), drop_file
    seen["freeze"] = str(a.freeze) if a.freeze else ""
    zeros = check(res["selection"], cands, project, matches, res["threshold"], res["links"], res["widen_all"],
                  frozen, gone, drop)
    doc = report(res, cands, project, seen, zeros)
    write_details(res, project, a.work)
    write_csv(a.out / "selection.csv", SELECTION_COLUMNS, res["selection"])
    write_csv(a.out / "removed.csv", REMOVED_COLUMNS, res["removed"])
    write_json(a.out / "leak_report.json", doc)
    summary(doc)
    hold = on_hold(doc) if a.freeze else []
    if hold:
        log(f"late files bring evidence against frozen rows ({', '.join(hold)} in the report's freeze part): "
            f"the three files are written, and the run ends with exit code {HOLD_EXIT} so that a person looks "
            "before anything trains on them")
        raise SystemExit(HOLD_EXIT)


if __name__ == "__main__":
    main()
