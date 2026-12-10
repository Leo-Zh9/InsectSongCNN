"""Pick the unused xeno-canto recordings the species network gains, and turn them into shards.

    uv run --offline python data/select_xc_subset.py             # write the selection
    uv run --offline python -I data/select_xc_subset.py prepare  # spectrogram shards of the selection

Pool (the usable pool of data/source_survey.py `pool`, rebuilt here and compared with
experiments/sourcing/pool_addable_ids.csv): rows of data/records.csv that are in no part of
data/splits/exp1_fold1.csv, name a fold-1 train species, are not time-expanded, altered or excluded by
an override, last 6 s or more, are wav, are not by a fold-1 val or test recordist, and share no leak
group with a val or test recording. Added here: the licence allows derived works (DECISIONS D5), and
the recordist is not an ECO-test recordist.

Rule: a pool recording is taken when (1) its recordist has no fold-1 train recording of its species,
or (2) its species has fewer than 50 fold-1 train recordings.

Recordists are compared as people: create_splits.people merges spelling variants and joint credits,
and every credit holding "Poveda" is one recordist, as in model/train_flagship.py.

Of a val or test row only the id, recordist, date, place and remarks are kept in memory (what the
exclusions need); its species and temperature are dropped when the file is read.

Writes data/.cache/expand/xc/records.csv (the columns of data/records.csv, with eligible set to True
so data/prepare_data.py takes the rows) and experiments/expand_data/xc_subset.csv (one row per
recording: id, species, recordist key, licence, clause).

`prepare` runs data/prepare_data.py as it is on that records file, with every output under
data/.cache/expand/xc/. Rerunning it resumes. Requests carry a generic client name.
"""
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import create_splits as cs  # noqa: E402

RECORDS = HERE / "records.csv"
SPLIT = HERE / "splits" / "exp1_fold1.csv"
ALTERED = HERE / "altered_recordings.csv"
OVERRIDES = HERE / "flag_overrides.csv"
ECO_RECORDS = HERE / ".cache" / "eco" / "records.csv"
SURVEY_POOL = REPO / "experiments" / "sourcing" / "pool_addable_ids.csv"
OUT = HERE / ".cache" / "expand" / "xc"
SUMMARY = REPO / "experiments" / "expand_data" / "xc_subset.csv"

POVEDA = "Poveda"            # model/train_flagship.py `recordist`
MIN_DURATION_S = 6           # data/source_survey.py
SKIP_FORMAT = "audio/mpeg"   # data/prepare_data.py SKIP_FORMATS
FEW_TRAIN = 50               # clause 2: species with fewer fold-1 train recordings than this
LICENCES = ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa")   # DECISIONS D5
HELD = ("val", "test")
HELD_KEEP = ("recording_id", "recordist", "date", "year", "month", "lat", "lon", "remarks")
NEW_RECORDIST, FEW, BOTH = "new_recordist", "under_50", "both"
SUMMARY_COLUMNS = ["recording_id", "species", "recordist_key", "licence", "clause"]

MIN_FREE_GB = 40
WORKERS = 3
USER_AGENT = "research-download/1.0"   # generic: no project or personal name


def unit(person):
    return POVEDA if POVEDA in person else person


def name_keys(name):
    return {cs.name_key(p) for p in [name] + cs.JOINT.split(name) if p.strip()}


def licence_code(s):
    """'cc-by-nc-sa' for a Creative Commons licence URL, 'cc0' for the public-domain dedication,
    'none' for a blank and 'other' for anything else."""
    s = (s or "").strip().lower()
    if not s:
        return "none"
    if "/publicdomain/zero/" in s:
        return "cc0"
    if "/licenses/" in s:
        code = s.split("/licenses/")[1].split("/")[0]
        if code and all(p in ("by", "nc", "sa", "nd") for p in code.split("-")):
            return "cc-" + code
    return "other"


def read_split(path=SPLIT):
    with open(path, newline="") as f:
        return {r["recording_id"]: r["split"] for r in csv.DictReader(f)}


def held_ids(path=SPLIT):
    return {i for i, s in read_split(path).items() if s in HELD}


def load(records=RECORDS, split_path=SPLIT):
    """(rows, columns). Each row gains person, unit and split; val and test rows keep HELD_KEEP only."""
    split = read_split(split_path)
    with open(records, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames)
        rows = []
        for r in reader:
            s = split.get(r["recording_id"], "")
            if s in HELD:
                r = {k: r[k] for k in HELD_KEEP}
            r["split"] = s
            rows.append(r)
    with redirect_stdout(io.StringIO()):
        person = cs.people(sorted({r["recordist"] for r in rows}))
    for r in rows:
        r["person"] = person[r["recordist"]]
        r["unit"] = unit(r["person"])
    return rows, columns


def eco_test_keys(path=ECO_RECORDS):
    with open(path, newline="", encoding="utf-8") as f:
        return set().union(*(name_keys(r["recordist"]) for r in csv.DictReader(f) if r["eco_part"] == "test"))


def id_column(path, column="recording_id"):
    if not Path(path).exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r[column] for r in csv.DictReader(f)}


def usable_pool(rows, altered=(), excluded=(), groups=None):
    """(pool, funnel): the survey's usable pool, rebuilt. pool: rows outside the split that pass each
    step. funnel: rows left after each step, in order. groups maps recording id to leak group; by
    default create_splits.leak_groups on the train, val and test rows plus the candidates."""
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] in HELD]
    train_species = {r["species"] for r in train}
    held_units = {r["unit"] for r in held}
    held_keys = set().union(*(name_keys(r["recordist"]) for r in held)) if held else set()
    funnel = []

    def step(name, keep, c):
        c = [r for r in c if keep(r)]
        funnel.append((name, len(c)))
        return c

    c = step("rows of records.csv in no part of the split", lambda r: not r["split"], rows)
    c = step("species named", lambda r: r["species"] and r["species"] != "Animalia", c)
    c = step("not time-expanded, altered or excluded by an override",
             lambda r: r["time_expanded_suspect"] != "True" and r["recording_id"] not in altered
             and r["recording_id"] not in excluded, c)
    c = step(f"an audio link and at least {MIN_DURATION_S} s",
             lambda r: r["audio_url"] and r["duration_s"] and int(r["duration_s"]) >= MIN_DURATION_S, c)
    c = step("recordist not in val or test",
             lambda r: r["unit"] not in held_units and not name_keys(r["recordist"]) & held_keys, c)
    if groups is None:
        with redirect_stdout(io.StringIO()):
            groups = cs.leak_groups([r for r in rows if r["split"] in ("train",) + HELD] + c)
    held_groups = {groups[r["recording_id"]] for r in held}
    c = step("no leak group shared with a val or test recording",
             lambda r: groups[r["recording_id"]] not in held_groups, c)
    c = step("wav", lambda r: r["audio_format"] != SKIP_FORMAT, c)
    c = step("species in fold-1 train", lambda r: r["species"] in train_species, c)
    return c, funnel


def allowed(pool, eco_keys=()):
    """(rows, funnel): the pool rows whose licence allows derived works and whose recordist is not in
    ECO-test."""
    c = [r for r in pool if licence_code(r["license"]) in LICENCES]
    funnel = [("licence allows derived works (D5)", len(c))]
    c = [r for r in c if not name_keys(r["recordist"]) & set(eco_keys)]
    return c, funnel + [("recordist not in ECO-test", len(c))]


def select(pool, rows):
    """[(row, clause)] for the pool rows the rule takes, in id order."""
    count = Counter(r["species"] for r in rows if r["split"] == "train")
    units = defaultdict(set)
    for r in rows:
        if r["split"] == "train":
            units[r["species"]].add(r["unit"])
    out = []
    for r in sorted(pool, key=lambda r: cs.xc_number(r["recording_id"])):
        new = r["unit"] not in units[r["species"]]
        few = count[r["species"]] < FEW_TRAIN
        if new or few:
            out.append((r, BOTH if new and few else NEW_RECORDIST if new else FEW))
    return out


def check(selected, rows, split_path=SPLIT, eco_keys=()):
    """Stop unless the selection is clean. The val and test ids are read again from the split file."""
    ids = [r["recording_id"] for r, _ in selected]
    assert len(ids) == len(set(ids)), "a recording is selected twice"
    split = read_split(split_path)
    hit = set(ids) & held_ids(split_path)
    assert not hit, f"{len(hit)} selected ids are val or test ids, e.g. {sorted(hit)[:3]}"
    assert not set(ids) & set(split), "a selected id is in the split file"
    held = [r for r in rows if r["split"] in HELD]
    held_units = {r["unit"] for r in held}
    held_keys = set().union(*(name_keys(r["recordist"]) for r in held)) if held else set()
    train_species = {r["species"] for r in rows if r["split"] == "train"}
    for r, clause in selected:
        rid = r["recording_id"]
        assert r["unit"] not in held_units and not name_keys(r["recordist"]) & held_keys, \
            f"{rid}: val or test recordist"
        assert not name_keys(r["recordist"]) & set(eco_keys), f"{rid}: ECO-test recordist"
        assert licence_code(r["license"]) in LICENCES, f"{rid}: licence {r['license']}"
        assert r["audio_format"] != SKIP_FORMAT, f"{rid}: {r['audio_format']}"
        assert r["species"] in train_species, f"{rid}: {r['species']} is not a train species"
        assert clause in (NEW_RECORDIST, FEW, BOTH), clause


def summary_rows(selected):
    return [{"recording_id": r["recording_id"], "species": r["species"],
             "recordist_key": cs.name_key(r["unit"]), "licence": licence_code(r["license"]),
             "clause": clause} for r, clause in selected]


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def report(selected, rows, funnel):
    train = [r for r in rows if r["split"] == "train"]
    count = Counter(r["species"] for r in train)
    train_units = {r["unit"] for r in train}
    by_species = Counter(r["species"] for r, _ in selected)
    gained = defaultdict(set)
    for r, clause in selected:
        if clause != FEW:
            gained[r["species"]].add(r["unit"])
    sel_units = Counter(r["unit"] for r, _ in selected)
    return {
        "funnel": funnel,
        "selected": len(selected),
        "by_clause": dict(Counter(c for _, c in selected)),
        "by_licence": dict(Counter(licence_code(r["license"]) for r, _ in selected)),
        "species_gaining_rows": len(by_species),
        "species_under_50_gaining_rows": sum(count[s] < FEW_TRAIN for s in by_species),
        "species_gaining_a_new_recordist": len(gained),
        "species_recordist_pairs_new": sum(len(v) for v in gained.values()),
        "recordists": len(sel_units),
        "recordists_not_in_fold1_train": len(set(sel_units) - train_units),
        "rows_by_recordists_not_in_fold1_train": sum(n for u, n in sel_units.items() if u not in train_units),
        "top_recordists": sel_units.most_common(8),
        "seconds_streamed": sum(min(int(r["duration_s"]), 60) for r, _ in selected),
    }


def run_select():
    rows, columns = load()
    eco = eco_test_keys()
    with open(OVERRIDES, newline="") as f:
        excluded = {r["recording_id"] for r in csv.DictReader(f) if r["action"] == "exclude"}
    pool, funnel = usable_pool(rows, id_column(ALTERED), excluded)
    with open(SURVEY_POOL, newline="", encoding="utf-8") as f:
        survey = {r["recording_id"] for r in csv.DictReader(f) if r["audio_format"] != SKIP_FORMAT}
    mine = {r["recording_id"] for r in pool}
    assert mine == survey, f"pool differs from the survey's: {len(mine - survey)} extra, {len(survey - mine)} missing"
    pool, more = allowed(pool, eco)
    selected = select(pool, rows)
    check(selected, rows, eco_keys=eco)
    write_csv(OUT / "records.csv", columns, [{**r, "eligible": "True"} for r, _ in selected])
    write_csv(SUMMARY, SUMMARY_COLUMNS, summary_rows(selected))
    print(json.dumps(report(selected, rows, funnel + more), indent=1, ensure_ascii=False))


def run_prepare(extra):
    """data/prepare_data.py, unchanged, on the selection. Every output goes under OUT."""
    import prepare_data as pd
    records = OUT / "records.csv"
    ids = id_column(records)
    assert ids, f"{records} is missing or empty; run the selection first"
    hit = ids & set(read_split())
    assert not hit, f"{len(hit)} ids of {records} are in the split file, e.g. {sorted(hit)[:3]}"
    cfg = json.loads(pd.CONFIG.read_text())
    pd.USER_AGENT = USER_AGENT
    sys.argv = ["prepare_data.py", "--w", str(cfg["W"]), "--h", str(cfg["H"]),
                "--records", str(records), "--out", str(OUT / "spectrograms"),
                "--clips", str(OUT / "clips.csv"), "--decoded", str(OUT / "decoded.csv"),
                "--failures", str(OUT / "prepare_failures.csv"),
                "--failure-log", str(OUT / "prepare_failures_log.csv"),
                "--min-free-gb", str(MIN_FREE_GB), "--workers", str(WORKERS), *extra]
    print(" ".join(sys.argv), flush=True)
    pd.main()


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        run_prepare(sys.argv[2:])
    else:
        run_select()
