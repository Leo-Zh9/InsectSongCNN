"""experiments/sourcing/xc_untaken.py: the place of each recording, the funnel on the untaken rows, the temperature
counts and the species outside the classes, on an invented table; then the tables on disk, when they are there.
No network."""
import csv
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import create_splits as cs  # noqa: E402
import fetch_records as fr  # noqa: E402
import select_xc_subset as sx  # noqa: E402
from experiments.sourcing import xc_untaken as xu  # noqa: E402

BY_SA = "http://creativecommons.org/licenses/by-sa/4.0/"
ND = "http://creativecommons.org/licenses/by-nc-nd/4.0/"
WAV, MP3 = "audio/vnd.wave", "audio/mpeg"
COLUMNS = ["recording_id", "species", "genus", "family", "temperature_c", "recordist", "date", "year", "month",
           "lat", "lon", "audio_url", "audio_format", "duration_s", "license", "remarks", "time_expanded_suspect",
           "weather_service_temp", "eligible"]
ANA, BEN, FLO, DEE, CY, HAL, IDA, EVE, GIL = ("Ana Ruiz", "Ben Okoro", "Flo Late", "Dee Val", "Cy Held", "Hal Sub",
                                             "Ida Late", "Eve New", "Gil Eco")


def day(n):
    return f"2001-{1 + n // 28:02d}-{1 + n % 28:02d}"


# id: (recordist, species, split, temperature, changes). Each row has a day and a place of its own.
TABLE = {
    "XC1": (ANA, "Alpha one", "train", "20", {}), "XC2": (ANA, "Alpha one", "train", "24", {}),
    "XC3": (BEN, "Beta two", "train", "18", {}),
    "XC4": (FLO, "Alpha one", "train", "22", {"audio_format": MP3}),            # no cache row: mp3
    "XC5": (ANA, "Beta two", "train", "19", {}),                                # no cache row
    "XC6": (DEE, "Alpha one", "val", "15", {}), "XC7": (DEE, "Alpha one", "val", "16", {}),
    "XC8": (CY, "Beta two", "test", "30", {}), "XC9": (CY, "Gamma three", "test", "31", {}),
    "XC10": (ANA, "Alpha one", "dropped", "21", {}),
    "XC11": (HAL, "Alpha one", "", "", {}), "XC12": (HAL, "Alpha one", "", "", {}),     # the subset cache
    "XC13": (IDA, "Beta two", "", "", {}),                                              # the late cache
    "XC14": (ANA, "Alpha one", "", "", {}), "XC15": (ANA, "Alpha one", "", "", {}),     # selected, in no cache
    "XC21": (ANA, "Alpha one", "", "25", {"weather_service_temp": "True"}),             # usable
    "XC22": (EVE, "Alpha one", "", "26", {"audio_format": MP3, "genus": ""}),           # usable, a new recordist
    "XC23": (CY, "Alpha one", "", "", {}),                                              # a test recordist
    "XC24": (ANA, "Alpha one", "", "", {"time_expanded_suspect": "True"}),
    "XC25": (ANA, "Alpha one", "", "", {"duration_s": "5"}),
    "XC26": (ANA, "Alpha one", "", "", {"license": ND}),
    "XC27": (ANA, "Alpha one", "", "", {"date": day(8), "lat": "8.0"}),                 # the day and place of XC8
    "XC28": (ANA, "Alpha one", "", "21", {}),                                           # an exclude override
    "XC29": (GIL, "Alpha one", "", "", {}),                                             # an ECO-test recordist
    "XC30": (HAL, "Beta two", "", "17", {"audio_format": MP3, "genus": ""}),            # usable, the subset's recordist
    "XC31": (ANA, "Alpha one", "", "", {}),                                             # an altered recording
    "XC41": (ANA, "Gamma three", "", "10", {}), "XC42": (ANA, "Gamma three", "", "12", {}),
    "XC43": (CY, "Gamma three", "", "30", {}),
    "XC44": (ANA, "", "", "", {}),                                                      # no species name
    "XC45": (ANA, "Delta four", "", "55", {}),                                          # out of range
}
CACHED = {"XC1": "train", "XC2": "train", "XC3": "train", "XC6": "val"}
USED = {"XC11": ("subset cache", True), "XC12": ("subset cache", False), "XC13": ("late cache", True)}
PICKED = {"XC11", "XC12", "XC13", "XC14", "XC15"}
REMOVED = {"XC14": "b_fingerprint", "XC15": xu.NOT_FETCHED}
DROPS = {"XC10": "train shares a leak group with test or val"}
ALTERED, EXCLUDED = {"XC31"}, {"XC28"}
ECO = sx.name_keys(GIL)
NAMES = (ANA, BEN, FLO, DEE, CY, HAL, IDA, EVE, GIL)


def listing(table=TABLE):
    out = []
    for rid, (recordist, species, split, t, change) in table.items():
        n = int(rid[2:])
        r = {"recording_id": rid, "species": species, "genus": "G", "family": "F", "temperature_c": t,
             "recordist": recordist, "date": day(n), "year": "2001", "month": day(n)[5:7], "lat": f"{n}.0",
             "lon": "7.0", "audio_url": f"https://example.org/{rid}.wav", "audio_format": WAV, "duration_s": "30",
             "license": BY_SA, "remarks": "", "time_expanded_suspect": "False", "weather_service_temp": "False",
             "eligible": str(bool(split)), "split": split}
        out.append({**r, **change})
    return out


def loaded(rows):
    """The rows as select_xc_subset.load hands them over: a val or test row keeps HELD_KEEP alone."""
    person = cs.people(sorted({r["recordist"] for r in rows}), quiet=True)
    out = []
    for r in rows:
        k = {c: r[c] for c in sx.HELD_KEEP} if r["split"] in sx.HELD else dict(r)
        who = person[r["recordist"]]
        out.append({**k, "split": r["split"], "person": who, "unit": sx.unit(who)})
    return out


def groups(rows):
    g = {r["recording_id"]: r["recording_id"] for r in rows}
    return {**g, "XC27": "XC8"}


@pytest.fixture
def small(monkeypatch):
    """The bars a 30-row table can reach: 2 recordings from 2 recordists, 3 rows a species, thin under 3 or 4."""
    monkeypatch.setattr(xu, "NEW_CLASS", (2, 2))
    monkeypatch.setattr(xu, "THIN", (3, 4))
    monkeypatch.setattr(fr, "MIN_ROWS", 3)


def counted(table=TABLE, **kw):
    rows = loaded(listing(table))
    args = {"removed": REMOVED, "drops": DROPS, "altered": ALTERED, "excluded": EXCLUDED, "eco_keys": ECO,
            "groups": groups(rows), **kw}
    return xu.account(rows, CACHED, USED, PICKED, **args)


def test_a_held_row_carries_no_species_and_no_temperature():
    rows = loaded(listing())
    held = [r for r in rows if r["split"] in sx.HELD]
    assert len(held) == 4 and all("species" not in r and "temperature_c" not in r for r in held)
    counted()                                                   # a read of either field would stop here


def test_the_listing_block(small):
    got = counted()["listing"]
    assert (got["recordings"], got["species"], got["rows_with_no_species_name"], got["recordists"]) == (31, 4, 1, 9)
    # filled: 5 train, the dropped row, XC21, XC22, XC28, XC30, three of Gamma, XC45; and the 4 val and test rows
    assert {k: v for k, v in got["temperature"].items() if k != "rule"} == {
        "filled": 18, "in_range": 17, "weather_service": 1, "typed": 16}
    assert got["eligible"]["recordings"] == 10


def test_each_recording_sits_in_one_place(small):
    out = counted()
    use, off = out["in_use"], out["not_cached"]
    assert use["fold1_train_cache"] == {"recordings": 3, "recordists": 2, "species": 2}
    assert use["fold1_val_cache"] == {"recordings": 1} and use["locked_test"] == {"recordings": 2}
    assert use["subset_cache"] == {"recordings": 1, "recordists": 1, "species": 1, "no_song_window": 1}
    assert {k: v for k, v in use["late_cache"].items() if k != "rule"} == {
        "recordings": 1, "recordists": 1, "species": 1, "no_song_window": 0}
    assert (use["class_species"], use["recordists_in_a_training_cache"], use["recordists_in_the_fold1_train_cache"],
            use["recordists_in_val_or_test"]) == (2, 4, 2, 2)
    assert {k: v for k, v in off["train"].items() if k != "rule"} == {
        "recordings": 2, "mp3": 1, "other": 1, "outside_the_fold1_train_cache": {"recordings": 1, "recordists": 1}}
    assert off["val"] == {"recordings": 1}
    assert (off["dropped"]["recordings"], off["dropped"]["by_reason"]) == (1, {"leak group": 1})
    assert (off["selected"]["recordings"], off["selected"]["by_rule"]) == (2, {"b_fingerprint": 1, "not_downloaded": 1})
    assert out["untaken"]["recordings"] == 16
    assert out["listing"]["recordings"] == 3 + 1 + 2 + 2 + 1 + 1 + 2 + (1 + 1) + 1 + 16


def test_the_funnel_on_the_class_species(small):
    got = counted()["untaken"]["on_class_species"]
    assert [s["left"] for s in got["funnel"]] == [11, 11, 8, 7, 6, 5, 4, 3]
    assert [s["step"] for s in got["funnel"]][1:] == [
        "species named", "not time-expanded, altered or excluded by an override", "an audio link and 6 s or more",
        "recordist not in val or test", "no leak group shared with a val or test recording",
        "licence allows derived works (D5)", "recordist not in ECO-test"]
    assert got["usable"] == {"recordings": 3, "recordists": 3, "species": 2, "wav": 1, "mp3": 2}
    known, new = got["by_recordists_in_a_training_cache"], got["by_new_recordists"]
    assert {k: v for k, v in known.items() if k != "rule"} == {
        "recordings": 2, "recordists": 2, "species": 2, "wav": 1, "mp3": 1}
    assert {k: v for k, v in new.items() if k != "rule"} == {
        "recordings": 1, "recordists": 1, "species": 1, "wav": 0, "mp3": 1}
    assert got["wav_rows_the_selection_rule_takes"]["recordings"] == 1          # Alpha one has 3 train rows
    thin = got["thin_species"]                                  # train rows: Alpha one 3, Beta two 2
    assert thin["under_3"] == {"species": 1, "species_gaining_rows": 1, "recordings": 1, "wav": 0, "mp3": 1}
    assert thin["under_4"] == {"species": 2, "species_gaining_rows": 2, "recordings": 3, "wav": 1, "mp3": 2}


def test_each_step_drops_the_row_made_for_it(small):
    """Without its fault, a row passes: the usable count rises by one for each."""
    fix = {"XC23": {0: ANA}, "XC24": {4: {}}, "XC25": {4: {}}, "XC26": {4: {}}, "XC29": {0: ANA}}
    for rid, change in fix.items():
        row = list(TABLE[rid])
        for i, v in change.items():
            row[i] = v
        assert counted({**TABLE, rid: tuple(row)})["untaken"]["on_class_species"]["usable"]["recordings"] == 4, rid
    assert counted(excluded=set())["untaken"]["on_class_species"]["usable"]["recordings"] == 4
    assert counted(altered=set())["untaken"]["on_class_species"]["usable"]["recordings"] == 4
    assert counted(eco_keys=())["untaken"]["on_class_species"]["usable"]["recordings"] == 4
    assert counted(groups={k: k for k in TABLE})["untaken"]["on_class_species"]["usable"]["recordings"] == 4


def test_the_temperature_of_the_usable_rows(small):
    got = counted()["untaken"]["on_class_species"]["temperature"]
    assert got["typed"] == {"recordings": 2, "recordists": 2, "species": 2}             # XC22 and XC30
    assert got["typed_outside_the_fold1_train_cache"] == {"recordings": 2, "recordists": 2, "species": 2}
    assert got["weather_service"] == {"recordings": 1, "recordists": 1, "species": 1} and got["none"] == 0
    assert got["out_of_range"] == 0                     # 3 usable rows: 2 typed, 1 weather-service
    # the override's typed row counts once the override is gone
    assert counted(excluded=set())["untaken"]["on_class_species"]["temperature"]["typed"]["recordings"] == 3


def test_the_species_outside_the_classes(small):
    got = counted()["untaken"]["outside_class_species"]
    assert {k: got[k] for k in ("recordings", "recordists", "species", "wav", "mp3")} == {
        "recordings": 4, "recordists": 2, "species": 2, "wav": 4, "mp3": 0}
    assert got["untaken_rows_with_no_species_name"] == 1
    assert [s["left"] for s in got["funnel"]] == [4, 4, 4, 4, 3, 3, 3, 3]
    bar = got["species_with_2_recordings_from_2_recordists"]
    assert bar["usable"] == {"species": 0, "recordings": 0}                             # one recordist is left
    assert bar["every_recordist"] == {"species": 1, "recordings": 3}
    assert bar["every_recordist_rows"] == {"recordings": 4, "recordists": 2, "species": 2}
    t = got["typed_temperatures"]
    assert {k: t[k] for k in ("recordings", "recordists", "species")} == {"recordings": 3, "recordists": 2,
                                                                         "species": 1}
    assert (t["species_with_3_or_more"], t["recordings_on_species_with_3_or_more"]) == (1, 3)
    assert t["fails_on"] == {"rows": 0, "spread": 0, "recordists": 1}                   # two credited names
    assert t["fails_on_among_species_with_3_or_more"] == {"spread": 0, "recordists": 1}
    assert {k: v for k, v in t["usable"].items() if k != "rule"} == {
        "recordings": 2, "recordists": 1, "species": 1, "species_with_3_or_more": 0,
        "outside_the_fold1_train_cache": {"recordings": 0, "recordists": 0, "species": 0}}


def test_tables_that_disagree_stop_the_count(small):
    rows = loaded(listing())
    args = {"removed": REMOVED, "drops": DROPS, "altered": ALTERED, "excluded": EXCLUDED, "eco_keys": ECO,
            "groups": groups(rows)}
    with pytest.raises(AssertionError):                         # a cache row of another part than the split's
        xu.account(rows, {**CACHED, "XC1": "val"}, USED, PICKED, **args)
    with pytest.raises(AssertionError):                         # a used row the selection does not hold
        xu.account(rows, CACHED, USED, PICKED - {"XC11"}, **args)
    with pytest.raises(AssertionError):                         # a split row in an expansion cache
        xu.account(rows, CACHED, {**USED, "XC5": ("subset cache", True)}, PICKED, **args)
    with pytest.raises(AssertionError, match="eligible rows"):  # an eligible row outside the split table
        counted({**TABLE, "XC21": (ANA, "Alpha one", "", "25", {"eligible": "True"})})
    with pytest.raises(AssertionError, match="fetch_records"):  # a third name: Gamma three passes the species rule
        counted({**TABLE, "XC46": (BEN, "Gamma three", "", "11", {})})


def test_the_row_rule_is_fetch_records_own(small):
    base = listing({"XC1": (ANA, "Alpha one", "", "20", {})})[0]
    assert xu.row_rule(base) and xu.typed(base)
    for change in ({"temperature_c": ""}, {"temperature_c": "50.5"}, {"temperature_c": "-10.5"}, {"species": ""},
                   {"species": "Animalia"}, {"genus": ""}, {"family": ""}, {"audio_url": ""}, {"duration_s": ""},
                   {"duration_s": "5"}, {"time_expanded_suspect": "True"}, {"weather_service_temp": "True"}):
        r = {**base, **change}
        assert not xu.row_rule(r), change
        # the same row as fetch_records holds it before it writes the listing
        t = xu.temperature(r)
        raw = {**r, "temperature_c": t, "duration_s": int(r["duration_s"]) if r["duration_s"] else "",
               "time_expanded_suspect": r["time_expanded_suspect"] == "True",
               "weather_service_temp": r["weather_service_temp"] == "True", "excluded": False}
        assert not fr.row_passes(raw), change
    assert not xu.row_rule(base, excluded={"XC1"})
    for t in ("-10", "50", "6.5"):
        assert xu.typed({**base, "temperature_c": t})
    rows = [{**base, "temperature_c": t, "recordist": n} for t, n in (("10", "a"), ("18", "b"), ("12", "c"))]
    assert xu.species_rule(rows) == []                          # 3 rows, 8 degC, 3 credited names
    assert xu.species_rule(rows[:2]) == ["rows", "recordists"]
    assert xu.species_rule([rows[0], rows[2], {**rows[2], "recordist": "b"}]) == ["spread"]


def test_the_written_file_holds_counts_and_no_name(small, tmp_path, monkeypatch):
    rows = listing()
    files = {"listing": ("records.csv", COLUMNS, rows),
             "split": ("exp1_fold1.csv", ["recording_id", "split", "drop_reason"],
                       [{"recording_id": r["recording_id"], "split": r["split"],
                         "drop_reason": DROPS.get(r["recording_id"], "")} for r in rows if r["split"]]),
             "fold-1 cache index": ("index.csv", ["recording_id", "part"],
                                    [{"recording_id": k, "part": v} for k, v in CACHED.items()]),
             "subset selection": ("xc_subset.csv", ["recording_id"], [{"recording_id": k} for k in sorted(PICKED)]),
             "leak screen, removed": ("removed.csv", ["recording_id", "source", "rule"],
                                      [{"recording_id": k, "source": "xeno-canto", "rule": v}
                                       for k, v in REMOVED.items()]),
             "overrides": ("flag_overrides.csv", ["recording_id", "action"],
                           [{"recording_id": k, "action": "exclude"} for k in EXCLUDED]
                           + [{"recording_id": "XC21", "action": "clear_flag"}]),
             "altered recordings": ("altered_recordings.csv", ["recording_id"],
                                    [{"recording_id": k} for k in ALTERED]),
             "duplicates": ("duplicates.csv", ["set_id", "recording_id"], []),
             "ECO records": ("records.csv", ["recordist", "eco_part"],
                             [{"recordist": GIL, "eco_part": "test"}, {"recordist": ANA, "eco_part": "train"}])}
    for name, cache in (("subset cache", "v3"), ("late cache", "v4_late")):
        files[f"{name}, used list"] = (f"{cache}/used.csv", ["recording_id", "source", "part", "used"], [
            {"recording_id": k, "source": "xeno-canto", "part": "train", "used": str(int(inside))}
            for k, (c, inside) in USED.items() if c == name])
    tables = {}
    for i, (role, (name, columns, body)) in enumerate(files.items()):
        path = tmp_path / str(i) / name
        path.parent.mkdir(parents=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(body)
        tables[role] = path
    monkeypatch.setattr(xu, "TABLES", tables)
    monkeypatch.setattr(xu, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(cs, "DUPLICATES", tables["duplicates"])
    xu.main()
    text = (tmp_path / "out.json").read_text()
    out = json.loads(text)
    assert {k: v for k, v in out.items() if k not in ("what", "tables", "held_rows")} == counted()
    assert [t["file"] for t in out["tables"].values()] == [p.name for p in tables.values()]
    assert all(re.fullmatch("[0-9a-f]{64}", t["sha256"]) for t in out["tables"].values())
    assert not re.search(r"XC\d", text) and str(tmp_path) not in text
    for name in NAMES:
        assert not any(part in text for part in (name, *name.split(), cs.name_key(name)))


def blocks(d):
    yield d
    for v in d.values():
        if isinstance(v, dict):
            yield from blocks(v)


def test_the_tables_on_disk_give_the_stored_counts():
    missing = [p.name for p in xu.TABLES.values() if not p.exists()]
    if missing or not xu.OUT.exists():
        pytest.skip("the listing or a cache table is not on disk")
    text = xu.OUT.read_text()
    stored, out = json.loads(text), xu.build()
    if stored["tables"] == out["tables"]:
        assert stored == out
    use, off, un = out["in_use"], out["not_cached"], out["untaken"]
    places = (use["fold1_train_cache"], use["fold1_val_cache"], use["locked_test"], use["subset_cache"],
              use["late_cache"], off["train"], off["val"], off["dropped"], off["selected"], un)
    assert sum(p["recordings"] for p in places) + use["subset_cache"]["no_song_window"] \
        + use["late_cache"]["no_song_window"] == out["listing"]["recordings"]
    assert out["listing"]["eligible"]["recordings"] == sum(
        p["recordings"] for p in (use["fold1_train_cache"], use["fold1_val_cache"], use["locked_test"], off["train"],
                                  off["val"], off["dropped"]))
    for part in ("on_class_species", "outside_class_species"):
        left = [s["left"] for s in un[part]["funnel"]]
        assert left == sorted(left, reverse=True)
    assert un["on_class_species"]["wav_rows_the_selection_rule_takes"]["recordings"] == 0
    for b in blocks({k: v for k, v in out.items() if k != "tables"}):           # each block of blocks states its rule
        assert "rule" in b or b.keys() >= {"listing", "untaken"} or not any(isinstance(v, dict) for v in b.values())
    with open(xu.TABLES["listing"], newline="", encoding="utf-8") as f:
        credits = {r["recordist"] for r in csv.DictReader(f)}
    parts = {p for c in credits for p in [c, *cs.JOINT.split(c)] if len(p) >= 6 and p != sx.POVEDA}
    assert sum(p in text for p in parts) == 0 and not re.search(r"XC\d", text)
    assert str(Path.home()) not in text and str(ROOT) not in text


def numbers(d):
    if isinstance(d, dict):
        d = list(d.values())
    if isinstance(d, list):
        return set().union(*(numbers(v) for v in d)) if d else set()
    return {d} if isinstance(d, int) and not isinstance(d, bool) else set()


def test_the_readme_section_cites_the_stored_counts_alone():
    text = (ROOT / "experiments" / "sourcing" / "README.md").read_text()
    section = text.split("## What xeno-canto still holds\n")[1].split("\n## ")[0]
    prose = re.sub(r"`[^`]*`|\bD\d+\b|fold-1|mp3", " ", section)
    cited = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\d|\d", prose)}
    bars = {*xu.THIN, *xu.NEW_CLASS, fr.MIN_ROWS, fr.MIN_RECORDISTS, fr.MIN_DURATION_S, sx.FEW_TRAIN}
    assert len(cited) > 50 and cited <= numbers(json.loads(xu.OUT.read_text())) | bars, sorted(
        cited - numbers(json.loads(xu.OUT.read_text())) - bars)
