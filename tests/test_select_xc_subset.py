"""data/select_xc_subset.py: the pool's exclusions, the two clauses, the recordist grouping, the checks that
stop a val or test id, and the arguments it hands to prepare_data.py. No network."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import create_splits as cs  # noqa: E402
import prepare_data as pd  # noqa: E402
import select_xc_subset as sx  # noqa: E402
from experiments.sourcing import source_survey as ss  # noqa: E402

BY_SA = "http://creativecommons.org/licenses/by-sa/4.0/"
COLUMNS = ["recording_id", "species", "temperature_c", "recordist", "date", "year", "month", "lat", "lon",
           "audio_url", "audio_format", "duration_s", "license", "remarks", "time_expanded_suspect", "eligible"]


def row(rid, recordist, species="Common one", split="", date="2024-07-01", lat="45.0", lon="7.0", **kw):
    r = {"recording_id": rid, "species": species, "temperature_c": "", "recordist": recordist, "date": date,
         "year": date[:4], "month": date[5:7], "lat": lat, "lon": lon,
         "audio_url": f"https://xeno-canto.org/sounds/uploaded/A/{rid}.wav", "audio_format": "audio/vnd.wave",
         "duration_s": "30", "license": BY_SA, "remarks": "", "time_expanded_suspect": "False",
         "eligible": "False", "split": split}
    r.update(kw)
    return r


def grouped(rows):
    person = cs.people(sorted({r["recordist"] for r in rows}), quiet=True)
    for r in rows:
        r["person"] = person[r["recordist"]]
        r["unit"] = sx.unit(r["person"])
    return rows


def world(extra):
    """60 train recordings of 'Common one' by Ann, 3 of 'Rare two' by Ann, one val recording by Val Held."""
    rows = [row(f"XC{i}", "Ann Train", split="train", date="2020-01-01", lat="10.0", lon="10.0")
            for i in range(1, 61)]
    rows += [row(f"XC{i}", "Ann Train", "Rare two", split="train", date="2020-01-02", lat="10.0", lon="10.0")
             for i in range(61, 64)]
    rows.append(row("XC900", "Val Held", split="val", date="2023-05-05", lat="50.0", lon="5.0"))
    return grouped(rows + extra)


def pool_ids(rows, **kw):
    groups = {r["recording_id"]: r["recording_id"] for r in rows}
    groups.update(kw.pop("groups", {}))
    return {r["recording_id"] for r in sx.usable_pool(rows, groups=groups, **kw)[0]}


def clauses(rows):
    pool, _ = sx.usable_pool(rows, groups={r["recording_id"]: r["recording_id"] for r in rows})
    return {r["recording_id"]: c for r, c in sx.select(sx.allowed(pool)[0], rows)}


# ---------------------------------------------------------------- constants shared with other files

def test_constants_match_the_files_they_come_from():
    assert sx.SKIP_FORMAT in pd.SKIP_FORMATS and len(pd.SKIP_FORMATS) == 1
    assert sx.MIN_DURATION_S == ss.MIN_DURATION_S and sx.POVEDA == ss.POVEDA
    text = (ROOT / "model" / "train_flagship.py").read_text()
    assert f'POVEDA = "{sx.POVEDA}"' in text and "return POVEDA if POVEDA in person else person" in text
    assert sx.unit("A. Poveda, B. Other") == "Poveda" and sx.unit("Ann Train") == "Ann Train"


def test_licences_allowed_are_those_of_d5():
    code = sx.licence_code
    assert code("http://creativecommons.org/licenses/by-nc-sa/4.0/") == "cc-by-nc-sa"
    assert code("http://creativecommons.org/licenses/by-sa/4.0/") == "cc-by-sa"
    assert code("http://creativecommons.org/publicdomain/zero/1.0/") == "cc0"
    assert code("http://creativecommons.org/licenses/by-nc-nd/4.0/") == "cc-by-nc-nd"
    assert code("") == "none" and code("All rights reserved") == "other"
    assert set(sx.LICENCES) == {"cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}


# ---------------------------------------------------------------- the two clauses

def test_each_clause_and_neither():
    rows = world([row("XC101", "Bea New"),                       # new recordist, well-covered species
                  row("XC102", "Ann Train", "Rare two"),         # known recordist, species under 50
                  row("XC103", "Bea New", "Rare two"),           # both
                  row("XC104", "Ann Train")])                    # neither
    assert clauses(rows) == {"XC101": sx.NEW_RECORDIST, "XC102": sx.FEW, "XC103": sx.BOTH}


def test_fifty_train_recordings_is_not_few():
    rows = world([row("XC102", "Ann Train", "Rare two")])
    rows += grouped([row(f"XC{i}", "Ann Train", "Rare two", split="train") for i in range(200, 247)])
    assert sum(r["species"] == "Rare two" and r["split"] == "train" for r in rows) == 50
    assert clauses(rows) == {}
    rows.pop()
    assert clauses(rows) == {"XC102": sx.FEW}


def test_a_spelling_variant_or_joint_credit_is_not_a_new_recordist():
    rows = world([row("XC101", "ANN TRAIN"), row("XC102", "Ann Träin"), row("XC103", "Ann Train, Bea New"),
                  row("XC104", "Bea New")])
    # the joint credit makes Ann and Bea one person, so no row is by a recordist new to the species
    assert clauses(rows) == {}


def test_new_to_the_species_is_enough_for_clause_one():
    rows = world([row("XC101", "Cy Other")])
    rows += grouped([row(f"XC{i}", "Cy Other", "Third", split="train") for i in range(300, 360)])
    assert clauses(rows) == {"XC101": sx.NEW_RECORDIST}


# ---------------------------------------------------------------- the pool's exclusions

def test_pool_leaves_out_every_part_of_the_split():
    rows = world([row("XC101", "Bea New"), row("XC102", "Bea New", split="dropped"),
                  row("XC103", "Bea New", split="test", date="2022-02-02", lat="1.0", lon="1.0")])
    assert pool_ids(rows) == set()          # XC103 makes Bea a test recordist
    rows = world([row("XC101", "Bea New"), row("XC102", "Bea New", split="dropped")])
    assert pool_ids(rows) == {"XC101"}


def test_pool_leaves_out_held_recordists_under_any_spelling():
    rows = world([row("XC101", "VAL HELD"), row("XC102", "Val Held, Bea New"), row("XC103", "Bea New"),
                  row("XC104", "Cy Other")])
    assert pool_ids(rows) == {"XC104"}      # the joint credit ties Bea to the val recordist


def test_poveda_credits_are_one_held_recordist():
    rows = world([row("XC901", "Pablo Poveda", split="val", date="2021-01-01"), row("XC101", "Poveda Lab"),
                  row("XC102", "Bea New")])
    assert pool_ids(rows) == {"XC102"}


def test_pool_leaves_out_mp3_short_altered_unnamed_and_other_species():
    rows = world([row("XC101", "Bea New", audio_format="audio/mpeg"), row("XC102", "Bea New", duration_s="5"),
                  row("XC103", "Bea New", time_expanded_suspect="True"), row("XC104", "Bea New"),
                  row("XC105", "Bea New"), row("XC106", "Bea New", "Not trained"),
                  row("XC107", "Bea New", "Animalia"), row("XC108", "Bea New", audio_url=""),
                  row("XC109", "Bea New", duration_s="6")])
    assert pool_ids(rows, altered={"XC104"}, excluded={"XC105"}) == {"XC109"}


def test_pool_leaves_out_a_shared_outing_with_a_held_recording(monkeypatch):
    monkeypatch.setattr(cs, "DUPLICATES", ROOT / "nowhere.csv")
    rows = world([row("XC101", "Bea New", date="2023-05-05", lat="50.01", lon="5.0"),     # about 1 km from XC900
                  row("XC102", "Bea New", date="2023-05-20", lat="50.01", lon="5.0"),     # her same month and place
                  row("XC103", "Bea New", date="2023-07-06", lat="50.01", lon="5.0"),
                  row("XC104", "Cy Other", date="2023-05-05", lat="52.0", lon="5.0")])
    assert {r["recording_id"] for r in sx.usable_pool(rows)[0]} == {"XC103", "XC104"}


def test_no_derivatives_unlicensed_and_eco_test_recordists_are_left_out():
    rows = world([row("XC101", "Bea New", license="http://creativecommons.org/licenses/by-nc-nd/4.0/"),
                  row("XC102", "Bea New", license=""), row("XC103", "Eco Tester"), row("XC104", "Bea New")])
    pool, _ = sx.usable_pool(rows, groups={r["recording_id"]: r["recording_id"] for r in rows})
    kept, funnel = sx.allowed(pool, eco_keys=sx.name_keys("ECO TESTER"))
    assert [r["recording_id"] for r in kept] == ["XC104"]
    assert [n for _, n in funnel] == [2, 1]


# ---------------------------------------------------------------- checks on the selection

def split_file(tmp_path, rows):
    p = tmp_path / "split.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "split", "drop_reason"])
        w.writerows([r["recording_id"], r["split"], ""] for r in rows if r["split"])
    return p


def test_check_passes_a_clean_selection_and_stops_a_held_id(tmp_path):
    rows = world([row("XC101", "Bea New")])
    p = split_file(tmp_path, rows)
    good = [(rows[-1], sx.NEW_RECORDIST)]
    sx.check(good, rows, split_path=p)
    val = dict(next(r for r in rows if r["split"] == "val"), species="Common one", license=BY_SA,
               audio_format="audio/vnd.wave")
    with pytest.raises(AssertionError, match="val or test ids"):
        sx.check(good + [(val, sx.NEW_RECORDIST)], rows, split_path=p)
    with pytest.raises(AssertionError, match="split file"):
        sx.check([(rows[0], sx.FEW)], rows, split_path=p)             # a train id
    with pytest.raises(AssertionError, match="twice"):
        sx.check(good + good, rows, split_path=p)


def test_check_stops_a_held_recordist_a_bad_licence_and_mp3(tmp_path):
    rows = world([row("XC101", "Bea New")])
    p = split_file(tmp_path, rows)
    ok = rows[-1]
    held = grouped([row("XC102", "VAL HELD")] + rows)[0]
    for bad, msg in ((held, "val or test recordist"),
                     (dict(ok, license="http://creativecommons.org/licenses/by-nc-nd/4.0/"), "licence"),
                     (dict(ok, audio_format="audio/mpeg"), "audio/mpeg"),
                     (dict(ok, species="Not trained"), "not a train species")):
        with pytest.raises(AssertionError, match=msg):
            sx.check([(bad, sx.NEW_RECORDIST)], rows, split_path=p)
    with pytest.raises(AssertionError, match="ECO-test"):
        sx.check([(ok, sx.NEW_RECORDIST)], rows, split_path=p, eco_keys=sx.name_keys("Bea New"))


def test_load_keeps_no_species_or_temperature_of_a_held_row(tmp_path):
    rows = world([row("XC101", "Bea New", temperature_c="21.5")])
    rows[-2]["temperature_c"] = "19.0"                                   # the val row
    p = split_file(tmp_path, rows)
    rec = tmp_path / "records.csv"
    with open(rec, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    loaded, columns = sx.load(rec, p)
    assert columns == COLUMNS
    val = next(r for r in loaded if r["split"] == "val")
    assert set(val) == set(sx.HELD_KEEP) | {"split", "person", "unit"}
    out = next(r for r in loaded if r["recording_id"] == "XC101")
    assert out["temperature_c"] == "21.5" and out["split"] == "" and out["unit"] == "Bea New"


def test_summary_rows_carry_the_normalised_recordist_and_the_licence():
    rows = world([row("XC101", "Béa Nøw", license="http://creativecommons.org/publicdomain/zero/1.0/")])
    assert sx.summary_rows([(rows[-1], sx.NEW_RECORDIST)]) == [
        {"recording_id": "XC101", "species": "Common one", "recordist_key": "beanow", "licence": "cc0",
         "clause": sx.NEW_RECORDIST}]


# ---------------------------------------------------------------- the files on disk

def test_the_committed_selection_holds_no_split_id_and_only_allowed_licences():
    if not sx.SUMMARY.exists():
        pytest.skip("selection not written")
    with open(sx.SUMMARY, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == sx.SUMMARY_COLUMNS
    ids = {r["recording_id"] for r in rows}
    assert len(ids) == len(rows)
    assert not ids & sx.held_ids() and not ids & set(sx.read_split())
    assert {r["licence"] for r in rows} <= set(sx.LICENCES)
    assert {r["clause"] for r in rows} <= {sx.NEW_RECORDIST, sx.FEW, sx.BOTH}
    records = sx.OUT / "records.csv"
    if records.exists():
        with open(records, newline="", encoding="utf-8") as f:
            rec = list(csv.DictReader(f))
        assert [r["recording_id"] for r in rec] == [r["recording_id"] for r in rows]
        assert {r["eligible"] for r in rec} == {"True"} and sx.SKIP_FORMAT not in {r["audio_format"] for r in rec}


# ---------------------------------------------------------------- the prepare step

def write_records(path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id"])
        w.writerows([i] for i in ids)


def test_prepare_keeps_every_output_under_its_folder_and_names_no_project(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sx, "OUT", tmp_path / "xc")
    monkeypatch.setattr(pd, "main", lambda: seen.update(argv=list(sys.argv), ua=pd.USER_AGENT))
    monkeypatch.setattr(pd, "USER_AGENT", pd.USER_AGENT)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    write_records(tmp_path / "xc" / "records.csv", ["XC0"])
    sx.run_prepare([])
    a = seen["argv"]
    flags = dict(zip(a[1::2], a[2::2]))
    for flag in ("--records", "--out", "--clips", "--decoded", "--failures", "--failure-log"):
        assert Path(flags[flag]).is_relative_to(tmp_path / "xc"), flag
    assert flags["--min-free-gb"] == "40" and int(flags["--workers"]) <= 3
    assert flags["--w"] == "256" and flags["--h"] == "64"
    assert seen["ua"] == sx.USER_AGENT
    assert not any(w in sx.USER_AGENT.lower() for w in ("chirp", "thermometer", "github", "leo", "zh"))


def test_prepare_refuses_a_records_file_holding_a_split_id(tmp_path, monkeypatch):
    monkeypatch.setattr(sx, "OUT", tmp_path / "xc")
    monkeypatch.setattr(pd, "main", lambda: pytest.fail("prepare_data ran"))
    held = sorted(sx.held_ids())[0]
    write_records(tmp_path / "xc" / "records.csv", ["XC0", held])
    with pytest.raises(AssertionError, match="in the split file"):
        sx.run_prepare([])
    write_records(tmp_path / "xc" / "records.csv", [])
    with pytest.raises(AssertionError, match="missing or empty"):
        sx.run_prepare([])
