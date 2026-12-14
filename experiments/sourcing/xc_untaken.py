"""Count what the xeno-canto listing holds beyond the recordings training takes. Counts only.

    uv run --offline python -I experiments/sourcing/xc_untaken.py

Reads data/records.csv (the GBIF copy of xeno-canto's Orthoptera set, data/fetch_records.py), the fold-1 split
table, the fold-1 cache index, the two xeno-canto expansion caches' used lists, the subset selection and the leak
screen's removals, the override, altered-recording and duplicate lists, and the ECO records (recordist and part
only). Writes xc_untaken.json: each block states its rule; no recordist name, unit key or recording id; each table
by base name with its sha256.

A val or test row keeps its id, recordist, date, place and remarks (select_xc_subset.load): no species and no
temperature of the locked test is read. Such a row counts as eligible, and as carrying a typed temperature, by
its place in the split table, which holds eligible rows only.

Every recording sits in one place: a fold-1 cache, the split table without a cache row, an expansion cache, the
subset selection without a cache row, or none of them (untaken). The untaken rows pass the steps of
select_xc_subset.usable_pool and `allowed`, with mp3 kept and counted apart; the wav rows of class species that
pass, joined with the selection, equal the pool that script builds. A recordist is create_splits.people's person
with every Poveda credit as one, as there.
"""
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
sys.path.insert(0, str(DATA))
import create_splits as cs  # noqa: E402
import fetch_records as fr  # noqa: E402
import select_xc_subset as sx  # noqa: E402

OUT = REPO / "experiments" / "sourcing" / "xc_untaken.json"
EXPAND = DATA / ".cache" / "expand" / "xc"
TABLES = {"listing": sx.RECORDS, "split": sx.SPLIT, "fold-1 cache index": DATA / ".cache" / "v3" / "index.csv",
          "subset cache, used list": EXPAND / "v3" / "used.csv",
          "late cache, used list": EXPAND / "v4_late" / "used.csv", "subset selection": sx.SUMMARY,
          "leak screen, removed": REPO / "experiments" / "expand_data" / "removed.csv",
          "overrides": sx.OVERRIDES, "altered recordings": sx.ALTERED, "duplicates": cs.DUPLICATES,
          "ECO records": sx.ECO_RECORDS}
MP3 = sx.SKIP_FORMAT
THIN = (20, sx.FEW_TRAIN)               # class species under this many fold-1 train recordings
NEW_CLASS = (20, 3)                     # recordings and recordists a species outside the classes needs
NOT_FETCHED = "not_downloaded"          # the leak screen's rule for a selected file that is not on disk
DROPS = (("leak group", "shares a leak group"), ("species absent from train", "species absent from train"),
         ("altered recording", "altered recording"), ("native rate under 44.1 kHz", "native rate"),
         ("duplicate audio", "duplicate audio"), ("recordist shared with test", "shares a recordist"))


def temperature(r):
    """The row's temperature field as a number, None when blank."""
    try:
        return float(r["temperature_c"])
    except ValueError:
        return None


def weather(r):
    return r["weather_service_temp"] == "True"


def typed(r):
    """A temperature the recordist entered: inside fetch_records' range, not a weather-service value."""
    t = temperature(r)
    return t is not None and fr.TEMP_MIN <= t <= fr.TEMP_MAX and not weather(r)


def named(r):
    return bool(r["species"]) and r["species"] != "Animalia"


def sound(r):
    return bool(r["audio_url"]) and r["duration_s"] != "" and int(r["duration_s"]) >= fr.MIN_DURATION_S


def row_rule(r, excluded=()):
    """fetch_records.row_passes on a row of the written listing."""
    return bool(typed(r) and named(r) and r["genus"] and r["family"] and sound(r)
                and r["time_expanded_suspect"] != "True" and r["recording_id"] not in excluded)


def species_rule(rs):
    """fetch_records' species rule on the rows of one species that pass the row rule: the parts that fail."""
    t = [temperature(r) for r in rs]
    fails = [name for name, ok in (("rows", len(rs) >= fr.MIN_ROWS), ("spread", max(t) - min(t) >= fr.MIN_SPREAD_C),
                                   ("recordists", len({r["recordist"] for r in rs}) >= fr.MIN_RECORDISTS)) if not ok]
    return fails


def tally(rs, species=True):
    out = {"recordings": len(rs), "recordists": len({r["unit"] for r in rs})}
    if species:
        out["species"] = len({r["species"] for r in rs if named(r)})
    return out


def place(r, cached, used, picked):
    """The one place a listing row sits in. cached: id -> part of the fold-1 cache; used: id -> (cache, in it);
    picked: the ids of the subset selection."""
    k = r["recording_id"]
    if r["split"] == "test":
        return "test"
    if k in cached:
        assert cached[k] == r["split"] and k not in used and k not in picked, k
        return f"fold-1 {cached[k]} cache"
    if r["split"]:
        assert k not in used and k not in picked, k
        return f"split {r['split']}, no cache row"
    if k in used:
        cache, inside = used[k]
        assert k in picked, k
        return cache if inside else f"{cache}, no song window"
    return "selected, no cache row" if k in picked else "untaken"


def account(rows, cached, used, picked, removed=None, drops=None, altered=(), excluded=(), eco_keys=(), groups=None):
    """Every block of xc_untaken.json but the table fingerprints. rows: select_xc_subset.load's; removed: id -> the
    leak screen's rule; drops: id -> the split table's drop reason; groups: id -> leak group (create_splits'
    by default)."""
    removed, drops = removed or {}, drops or {}
    held = [r for r in rows if r["split"] in sx.HELD]
    seen = [r for r in rows if r["split"] not in sx.HELD]               # the rows read whole
    where = {r["recording_id"]: place(r, cached, used, picked) for r in rows}
    at = defaultdict(list)
    for r in rows:
        at[where[r["recording_id"]]].append(r)
    classes = {r["species"] for r in rows if r["split"] == "train"}
    held_units = {r["unit"] for r in held}
    held_keys = set().union(*(sx.name_keys(r["recordist"]) for r in held)) if held else set()
    in_training = at["fold-1 train cache"] + at["subset cache"] + at["late cache"]
    train_units, temp_units = {r["unit"] for r in in_training}, {r["unit"] for r in at["fold-1 train cache"]}
    fold1 = Counter(r["species"] for r in rows if r["split"] == "train")
    assert all(r["eligible"] == "True" for r in seen if r["split"]) and not any(
        r["eligible"] == "True" for r in seen if not r["split"]), "the split table is not the eligible rows"

    # ---------- the steps of select_xc_subset.usable_pool and allowed, on every row outside the split ----------
    steps = [("species named", named),
             ("not time-expanded, altered or excluded by an override",
              lambda r: r["time_expanded_suspect"] != "True" and r["recording_id"] not in altered
              and r["recording_id"] not in excluded),
             (f"an audio link and {fr.MIN_DURATION_S} s or more", sound),
             ("recordist not in val or test",
              lambda r: r["unit"] not in held_units and not sx.name_keys(r["recordist"]) & held_keys)]
    c = [r for r in rows if not r["split"]]
    for _, keep in steps:
        c = [r for r in c if keep(r)]
    if groups is None:
        with redirect_stdout(io.StringIO()):
            groups = cs.leak_groups([r for r in rows if r["split"] in ("train",) + sx.HELD] + c)
    held_groups = {groups[r["recording_id"]] for r in held}
    steps += [("no leak group shared with a val or test recording",
               lambda r: groups.get(r["recording_id"]) not in held_groups),
              ("licence allows derived works (D5)", lambda r: sx.licence_code(r["license"]) in sx.LICENCES),
              ("recordist not in ECO-test", lambda r: not sx.name_keys(r["recordist"]) & set(eco_keys))]

    def funnel(rs, first):
        out = [{"step": first, "left": len(rs)}]
        for name, keep in steps:
            rs = [r for r in rs if keep(r)]
            out.append({"step": name, "left": len(rs)})
        return rs, out

    pool, _ = sx.usable_pool(rows, altered, excluded, groups)           # the selection's own pool: wav, class species
    mine = [r for r in rows if not r["split"] and r["audio_format"] != MP3 and r["species"] in classes
            and all(keep(r) for _, keep in steps[:5])]
    assert {r["recording_id"] for r in mine} == {r["recording_id"] for r in pool}, "not the selection's pool"

    # ---------- the listing ----------
    filled = [r for r in seen if temperature(r) is not None]
    listing = {
        "rule": "every row of the listing; species: named by a row outside val and test (not blank, not Animalia); "
                "recordists: persons of create_splits.people, every Poveda credit as one",
        "recordings": len(rows), "species": len({r["species"] for r in seen if named(r)}),
        "rows_with_no_species_name": sum(not named(r) for r in seen),
        "recordists": len({r["unit"] for r in rows}),
        "temperature": {
            "rule": "filled: the temperature field is not blank; in_range: from "
                    f"{fr.TEMP_MIN:g} to {fr.TEMP_MAX:g} degC; weather_service: the remarks name a weather service "
                    "(fetch_records); typed: in range and not weather-service. A val or test row counts in each "
                    "but weather_service by its place in the split table; its field is not read",
            "filled": len(filled) + len(held),
            "in_range": sum(fr.TEMP_MIN <= temperature(r) <= fr.TEMP_MAX for r in filled) + len(held),
            "weather_service": sum(weather(r) for r in filled),
            "typed": sum(typed(r) for r in seen) + len(held)},
        "eligible": {
            "rule": "fetch_records: a typed temperature, a species, genus and family, an audio link, "
                    f"{fr.MIN_DURATION_S} s or more, not time-expanded, no exclude override; and the species has "
                    f"{fr.MIN_ROWS} such rows spanning {fr.MIN_SPREAD_C:g} degC from {fr.MIN_RECORDISTS} recordists. "
                    "These are the rows of the split table",
            "recordings": sum(bool(r["split"]) for r in rows)}}

    # ---------- where the recordings in use sit ----------
    reasons = Counter(next((name for name, text in DROPS if text in drops.get(r["recording_id"], "")), "other")
                      for r in at["split dropped, no cache row"])
    uncached = at["split train, no cache row"]
    late = [r for r in uncached if r["unit"] not in temp_units]
    kept_out = Counter(removed.get(r["recording_id"], "in no table") for r in at["selected, no cache row"])
    in_use = {
        "rule": "one place a recording, in this order: the locked test (the split table's count; nothing else of "
                "these rows is read), the fold-1 cache index, the split table without a cache row, the used lists "
                "of the two expansion caches, the subset selection without a cache row",
        "fold1_train_cache": tally(at["fold-1 train cache"]),
        "fold1_val_cache": {"recordings": len(at["fold-1 val cache"])},
        "locked_test": {"recordings": len(at["test"])},
        "subset_cache": {**tally(at["subset cache"]), "no_song_window": len(at["subset cache, no song window"])},
        "late_cache": {"rule": "rows the fetch reaches after the subset cache; a cache of its own (D42)",
                       **tally(at["late cache"]), "no_song_window": len(at["late cache, no song window"])},
        "class_species": len(classes),
        "recordists_in_a_training_cache": len(train_units),
        "recordists_in_the_fold1_train_cache": len(temp_units),
        "recordists_in_val_or_test": len(held_units)}
    not_cached = {
        "rule": "rows of the split table with no row in the fold-1 cache index, and selected rows in no "
                "expansion cache",
        "train": {"rule": "eligible train rows, each with a typed temperature; the cache build skips mp3 (D1). "
                          "outside_the_fold1_train_cache: by a recordist with no recording in that cache",
                  "recordings": len(uncached), "mp3": sum(r["audio_format"] == MP3 for r in uncached),
                  "other": sum(r["audio_format"] != MP3 for r in uncached),
                  "outside_the_fold1_train_cache": {"recordings": len(late),
                                                    "recordists": len({r["unit"] for r in late})}},
        "val": {"recordings": len(at["split val, no cache row"])},
        "dropped": {"rule": "eligible rows the split leaves out, by the class of its reason",
                    "recordings": len(at["split dropped, no cache row"]), "by_reason": dict(sorted(reasons.items()))},
        "selected": {"rule": "rows of the subset selection in no expansion cache, by the leak screen's rule "
                             f"({NOT_FETCHED}: the file is not on disk)",
                     "recordings": len(at["selected, no cache row"]), "by_rule": dict(sorted(kept_out.items()))}}

    # ---------- untaken, on the class species ----------
    untaken = at["untaken"]
    usable, class_funnel = funnel([r for r in untaken if r["species"] in classes],
                                  "untaken rows that name a class species")
    known = [r for r in usable if r["unit"] in train_units]
    new = [r for r in usable if r["unit"] not in train_units]
    gain = Counter(r["species"] for r in usable)
    labelled = [r for r in usable if typed(r)]
    service = [r for r in usable if weather(r)]
    outside = [r for r in labelled if r["unit"] not in temp_units]
    wav = [r for r in usable if r["audio_format"] != MP3]

    def formats(rs):
        return {"wav": sum(r["audio_format"] != MP3 for r in rs), "mp3": sum(r["audio_format"] == MP3 for r in rs)}

    thin = {}
    for n in THIN:
        sp = {s for s in classes if fold1[s] < n}
        rs = [r for r in usable if r["species"] in sp]
        thin[f"under_{n}"] = {"species": len(sp), "species_gaining_rows": sum(gain[s] > 0 for s in sp),
                              "recordings": len(rs), **formats(rs)}
    on_classes = {
        "rule": "untaken rows that name a class species (a species of a fold-1 train row), through the steps of "
                "select_xc_subset.usable_pool and allowed; mp3 kept. The last step's rows are the usable ones",
        "funnel": class_funnel,
        "usable": {**tally(usable), **formats(usable)},
        "by_recordists_in_a_training_cache": {
            "rule": "the recordist has a recording in the fold-1 train cache, the subset cache or the late cache",
            **tally(known), **formats(known)},
        "by_new_recordists": {"rule": "the recordist has none", **tally(new), **formats(new)},
        "wav_rows_the_selection_rule_takes": {
            "rule": "select_xc_subset.select on the usable wav rows: a recordist with no fold-1 train recording "
                    f"of the species, or a species under {sx.FEW_TRAIN} fold-1 train recordings",
            "recordings": len(sx.select(wav, rows))},
        "thin_species": {"rule": "class species under N fold-1 train recordings (the split table), and the "
                                 "usable rows on them", **thin},
        "temperature": {
            "rule": "typed and weather_service as in the listing block; out_of_range: a value outside the range "
                    "that names no weather service; outside_the_fold1_train_cache: typed "
                    "rows by a recordist with no recording in the fold-1 train cache, the rows the typed labels "
                    "train on",
            "typed": tally(labelled),
            "typed_outside_the_fold1_train_cache": tally(outside),
            "weather_service": tally(service),
            "none": sum(temperature(r) is None for r in usable),
            "out_of_range": len(usable) - len(labelled) - len(service)
                            - sum(temperature(r) is None for r in usable)}}

    # ---------- untaken, outside the class species ----------
    rest = [r for r in untaken if named(r) and r["species"] not in classes]
    clear, rest_funnel = funnel(rest, "untaken rows that name a species outside the classes")
    every = [r for r in rest if all(keep(r) for name, keep in steps if "recordist" not in name and "leak" not in name)]
    passing = [r for r in rest if row_rule(r, excluded)]

    def big(rs):
        by = defaultdict(list)
        for r in rs:
            by[r["species"]].append(r)
        ok = [v for v in by.values() if len(v) >= NEW_CLASS[0] and len({r["unit"] for r in v}) >= NEW_CLASS[1]]
        return {"species": len(ok), "recordings": sum(len(v) for v in ok)}

    by = defaultdict(list)
    for r in passing:
        by[r["species"]].append(r)
    fails = {s: species_rule(v) for s, v in by.items()}
    assert all(fails.values()), "a species passes fetch_records' rule and its rows are not eligible"
    many = {s: v for s, v in by.items() if len(v) >= fr.MIN_ROWS}
    kept = {r["recording_id"] for r in clear}
    spare = [r for r in passing if r["recording_id"] in kept]
    spare_far = [r for r in spare if r["unit"] not in temp_units]
    spare_by = Counter(r["species"] for r in spare)
    off_classes = {
        "rule": "untaken rows that name a species outside the classes",
        **tally(rest), **formats(rest),
        "untaken_rows_with_no_species_name": sum(not named(r) for r in untaken),
        "funnel": rest_funnel,
        f"species_with_{NEW_CLASS[0]}_recordings_from_{NEW_CLASS[1]}_recordists": {
            "rule": "usable: the funnel's last rows; every_recordist: the same steps without the two recordist "
                    "steps and the leak-group step, so val, test and ECO-test recordists count",
            "usable": big(clear), "every_recordist": big(every), "every_recordist_rows": tally(every)},
        "typed_temperatures": {
            "rule": "rows that pass fetch_records' row rule and are not eligible: the species fails its rule "
                    f"({fr.MIN_ROWS} rows, {fr.MIN_SPREAD_C:g} degC, {fr.MIN_RECORDISTS} recordists as credited); "
                    "fails_on counts species by each part that fails",
            **tally(passing),
            f"species_with_{fr.MIN_ROWS}_or_more": len(many),
            f"recordings_on_species_with_{fr.MIN_ROWS}_or_more": sum(len(v) for v in many.values()),
            "fails_on": {k: sum(k in f for f in fails.values()) for k in ("rows", "spread", "recordists")},
            f"fails_on_among_species_with_{fr.MIN_ROWS}_or_more": {
                k: sum(k in fails[s] for s in many) for k in ("spread", "recordists")},
            "usable": {
                "rule": "of those rows, the ones the funnel keeps; outside_the_fold1_train_cache: by a recordist "
                        "with no recording in that cache",
                **tally(spare), f"species_with_{fr.MIN_ROWS}_or_more": sum(n >= fr.MIN_ROWS for n in spare_by.values()),
                "outside_the_fold1_train_cache": tally(spare_far)}}}

    return {"listing": listing, "in_use": in_use, "not_cached": not_cached,
            "untaken": {"rule": "rows in no part of the split table, in no expansion cache and not selected",
                        **tally(untaken), **formats(untaken),
                        "on_class_species": on_classes, "outside_class_species": off_classes}}


def read(path, key="recording_id"):
    with open(path, newline="", encoding="utf-8") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def build():
    """The whole of xc_untaken.json from the tables on disk."""
    rows, _ = sx.load(TABLES["listing"], TABLES["split"])
    cached = {k: r["part"] for k, r in read(TABLES["fold-1 cache index"]).items()}
    used = {}
    for name in ("subset cache", "late cache"):
        for k, r in read(TABLES[f"{name}, used list"]).items():
            assert k not in used and r["source"] == "xeno-canto" and r["part"] == "train", k
            used[k] = (name, r["used"] == "1")
    removed = {k: r["rule"] for k, r in read(TABLES["leak screen, removed"]).items() if r["source"] == "xeno-canto"}
    drops = {k: r["drop_reason"] for k, r in read(TABLES["split"]).items() if r["split"] == "dropped"}
    excluded = {k for k, r in read(TABLES["overrides"]).items() if r["action"] == "exclude"}
    return {"what": "counts of the xeno-canto listing against what training takes; no audio of the untaken rows is "
                    "on disk",
            "tables": {role: {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                       for role, p in TABLES.items()},
            "held_rows": "a val or test row keeps id, recordist, date, place and remarks; no species or temperature "
                         "of the locked test is read",
            **account(rows, cached, used, set(read(TABLES["subset selection"])), removed, drops,
                      set(read(TABLES["altered recordings"])), excluded, sx.eco_test_keys(TABLES["ECO records"]))}


def main():
    out = build()
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "tables"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
