"""data/make_attribution.py: the seven columns and no others, the published credit per source, rows taken from
the caches, empty fields left empty, a fixed order, and no recordist unit or account key in the file.

Everything here is synthetic: invented ids, names, logins and keys, tiny csv files, no cache, no network.

    uv run --offline --with pytest pytest tests/test_make_attribution.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import make_attribution as ma  # noqa: E402

SEVEN = ["recording_id", "source", "species", "licence", "rights_holder", "url", "part"]
INAT, BA, XC = "inaturalist", "bioacoustica", "xeno-canto"
BY_SA = "http://creativecommons.org/licenses/by-sa/4.0/"
BY_NC_SA = "http://creativecommons.org/licenses/by-nc-sa/4.0/"
BY_NC_ND = "http://creativecommons.org/licenses/by-nc-nd/4.0/"

# What must never reach the file: the recordist units of the caches and the account columns of the manifests.
UNITS = ["inat:unit-of-pip", "inat:unit-of-dev", "ba:unit-of-tape", "unit named Orla Example", "xc:unit-of-xc",
         "inat:unit-linked-to-xc"]
ACCOUNT_VALUES = ["inat:key-pip", "inat:key-dev", "login_pip", "login_dev", "900001", "900002",
                  "Display Name Of Pip", "ba:key-tape", "example o", "possible: Held Example (surname)",
                  "train: Known Example"]

CACHE_HEADER = ["recording_id", "species", "unit", "part", "source", "lossless", "temperature_c"]
INAT_HEADER = ["recording_id", "source_record_url", "recordist", "recordist_key", "licence", "rights_holder",
               "held_match", "known_recordist", "inat_login", "inat_user_name", "inat_user_id", "attribution"]
BA_HEADER = ["recording_id", "source_record_url", "recordist", "recordist_key", "licence", "rights_holder",
             "held_match", "known_recordist", "author"]
XC_HEADER = ["recording_id", "species", "recordist", "license", "audio_url"]


def save(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def world(tmp_path, inat_meta=None, ba_meta=None, xc_meta=None, inat_cache=None):
    """Three small caches and their metadata. Returns the two dicts build() takes."""
    caches = {
        INAT: save(tmp_path / "inat" / "v3" / "records.csv", CACHE_HEADER, inat_cache or [
            ["INAT20_2", "Gryllus one", UNITS[0], "train", INAT, "0", ""],
            ["INAT100_1", "Gryllus one", UNITS[0], "train", INAT, "1", ""],
            ["INAT30_7", "Tettigonia two", UNITS[1], "dev", INAT, "0", ""],
            ["INAT40_1", "Tettigonia two", UNITS[0], "train", INAT, "0", ""]]),
        BA: save(tmp_path / "bioacoustica" / "v3" / "records.csv", CACHE_HEADER, [
            ["BA7", "Chorthippus three", UNITS[2], "train", BA, "1", "21.5"],
            ["BA8", "Chorthippus three", UNITS[3], "train", BA, "1", ""],
            ["BA9", "Chorthippus three", UNITS[2], "train", BA, "1", ""],
            ["BA10", "Chorthippus three", UNITS[2], "train", BA, "1", ""]]),
        XC: save(tmp_path / "xc" / "v3" / "records.csv", CACHE_HEADER, [
            ["XC555", "Gryllus one", UNITS[4], "train", XC, "1", ""],
            ["XC444", "Oecanthus four", UNITS[5], "train", XC, "1", ""]]),
    }
    meta = {
        INAT: save(tmp_path / "meta" / "inat.csv", INAT_HEADER, inat_meta or [
            ["INAT20_2", "https://www.inaturalist.org/observations/20", "Pip Example", "inat:key-pip", "cc-by-nc",
             "Display Name Of Pip", "", "train: Known Example", "login_pip", "Display Name Of Pip", "900001",
             "(c) Pip Example, some rights reserved (CC BY-NC)"],
            ["INAT100_1", "https://www.inaturalist.org/observations/100", "Pip Example", "inat:key-pip", "cc0",
             "Display Name Of Pip", "", "", "login_pip", "Display Name Of Pip", "900001", "no rights reserved"],
            ["INAT30_7", "https://www.inaturalist.org/observations/30", "login_dev", "inat:key-dev", "cc-by",
             "login_dev", "possible: Held Example (surname)", "", "login_dev", "", "900002",
             "(c) Dev Example, some rights reserved (CC BY)"],
            ["INAT40_1", "https://www.inaturalist.org/observations/40", "Pip Example", "inat:key-pip", "cc-by-sa",
             "Display Name Of Pip", "", "", "login_pip", "Display Name Of Pip", "900001", ""],
            ["INAT999_1", "https://www.inaturalist.org/observations/999", "Pip Example", "inat:key-pip", "cc-by",
             "Display Name Of Pip", "", "", "login_pip", "Display Name Of Pip", "900001",
             "(c) Not In A Cache, some rights reserved (CC BY)"]]),
        BA: save(tmp_path / "meta" / "ba.csv", BA_HEADER, ba_meta or [
            ["BA7", "https://bio.acousti.ca/node/7", "O. Example", "example o", "cc-by", "Example Museum, Town", "",
             "", "O. Example"],
            ["BA8", "https://bio.acousti.ca/node/8", "Orla Example", "example o", "cc-by-sa", "Orla Example", "",
             "", ""],
            ["BA9", "https://bio.acousti.ca/node/9", "O. Example", "example o", "cc-by", "", "", "", "O. Example"],
            ["BA10", "https://bio.acousti.ca/node/10", "O. Example", "example o", "cc-by", "O. Example", "", "",
             "O. Example"]]),
        XC: save(tmp_path / "meta" / "xc.csv", XC_HEADER, xc_meta or [
            ["XC555", "Gryllus one", "Ann Example", BY_SA, "https://xeno-canto.org/sounds/uploaded/A/XC555.wav"],
            ["XC444", "Oecanthus four", "Bo Example-Sample", BY_NC_SA,
             "https://xeno-canto.org/sounds/uploaded/B/XC444.wav"],
            ["XC333", "Oecanthus four", "Not In A Cache", BY_SA,
             "https://xeno-canto.org/sounds/uploaded/B/XC333.wav"]]),
    }
    return caches, meta


def written(tmp_path, **kw):
    out = tmp_path / "out" / "attribution.csv"
    ma.write(ma.build(*world(tmp_path, **kw)), out)
    with open(out, newline="", encoding="utf-8") as f:
        table = list(csv.reader(f))
    return out, table[0], [dict(zip(table[0], r)) for r in table[1:]], table


def test_the_file_has_the_seven_columns_and_no_others(tmp_path):
    _, header, _, table = written(tmp_path)
    assert ma.COLUMNS == SEVEN
    assert header == SEVEN
    assert all(len(r) == 7 for r in table)


def test_a_row_with_any_further_column_is_refused(tmp_path):
    rows = ma.build(*world(tmp_path))
    rows[0]["unit"] = UNITS[0]
    with pytest.raises(ValueError):
        ma.write(rows, tmp_path / "out" / "attribution.csv")


def test_no_unit_and_no_account_column_reaches_the_file(tmp_path):
    out, _, rows, _ = written(tmp_path)
    text = out.read_text(encoding="utf-8")
    for value in UNITS + ACCOUNT_VALUES:
        assert value not in text, value
    holders = {r["rights_holder"] for r in rows}
    assert not holders & set(UNITS + ACCOUNT_VALUES)


def test_only_the_named_columns_are_read(tmp_path):
    caches, meta = world(tmp_path)
    assert "unit" not in ma.CACHE_COLUMNS
    assert all("unit" not in r for r in ma.read_columns(caches[INAT], ma.CACHE_COLUMNS))
    for _, _, columns, _ in ma.SOURCES.values():
        assert not {"unit", "recordist_key", "inat_login", "inat_user_name", "inat_user_id", "held_match",
                    "known_recordist"} & set(columns)
    with pytest.raises(ValueError):
        ma.read_columns(meta[XC], ["recording_id", "no_such_column"])


def test_a_credit_that_is_an_account_key_stops_the_run(tmp_path):
    leaked = [["INAT20_2", "https://www.inaturalist.org/observations/20", "Pip Example", "inat:key-pip", "cc-by",
               "Display Name Of Pip", "", "", "login_pip", "Display Name Of Pip", "900001", "inat:key-pip"]]
    cache = [["INAT20_2", "Gryllus one", UNITS[0], "train", INAT, "0", ""]]
    with pytest.raises(ValueError):
        ma.build(*world(tmp_path, inat_meta=leaked, inat_cache=cache))


def test_the_credit_is_the_one_the_source_publishes(tmp_path):
    _, _, rows, _ = written(tmp_path)
    by = {r["recording_id"]: r for r in rows}
    assert by["INAT20_2"] == {
        "recording_id": "INAT20_2", "source": INAT, "species": "Gryllus one", "licence": "cc-by-nc",
        "rights_holder": "(c) Pip Example, some rights reserved (CC BY-NC)",
        "url": "https://www.inaturalist.org/observations/20", "part": "train"}
    assert by["INAT100_1"]["rights_holder"] == "no rights reserved" and by["INAT100_1"]["licence"] == "cc0"
    assert by["INAT30_7"]["part"] == "dev"
    assert by["BA7"]["rights_holder"] == "O. Example; Example Museum, Town"
    assert by["BA8"]["rights_holder"] == "Orla Example"       # no author listed: the rights holder alone
    assert by["BA9"]["rights_holder"] == "O. Example"         # no rights holder listed: the author alone
    assert by["BA10"]["rights_holder"] == "O. Example"        # the same credit twice is written once
    assert by["BA7"]["url"] == "https://bio.acousti.ca/node/7" and by["BA8"]["licence"] == "cc-by-sa"
    assert by["XC555"] == {
        "recording_id": "XC555", "source": XC, "species": "Gryllus one", "licence": "cc-by-sa",
        "rights_holder": "Ann Example", "url": "https://xeno-canto.org/555", "part": "train"}
    assert by["XC444"]["licence"] == "cc-by-nc-sa" and by["XC444"]["rights_holder"] == "Bo Example-Sample"


def test_rows_are_the_recordings_of_the_caches(tmp_path):
    _, _, rows, _ = written(tmp_path)
    assert sorted(r["recording_id"] for r in rows) == sorted(
        ["INAT20_2", "INAT100_1", "INAT30_7", "INAT40_1", "BA7", "BA8", "BA9", "BA10", "XC555", "XC444"])


def test_sorted_by_source_then_id_and_the_same_bytes_each_time(tmp_path):
    out, _, rows, _ = written(tmp_path)
    keys = [(r["source"], r["recording_id"]) for r in rows]
    assert keys == sorted(keys)
    assert [r["source"] for r in rows] == [BA] * 4 + [INAT] * 4 + [XC] * 2
    first = out.read_bytes()
    out2, _, _, _ = written(tmp_path)
    assert out2.read_bytes() == first and b"\r" not in first


def test_a_field_the_source_does_not_give_stays_empty_and_is_counted(tmp_path):
    xc_meta = [["XC555", "Gryllus one", "", "", "https://xeno-canto.org/sounds/uploaded/A/XC555.wav"]]
    _, _, rows, _ = written(tmp_path, xc_meta=xc_meta)
    by = {r["recording_id"]: r for r in rows}
    assert by["INAT40_1"]["rights_holder"] == "" and by["INAT40_1"]["licence"] == "cc-by-sa"
    assert (by["XC555"]["licence"], by["XC555"]["rights_holder"]) == ("", "")
    # a recording the metadata does not list at all keeps its id, species and part
    assert by["XC444"] == {"recording_id": "XC444", "source": XC, "species": "Oecanthus four", "licence": "",
                           "rights_holder": "", "url": "https://xeno-canto.org/444", "part": "train"}
    text = ma.summary(rows)
    assert "inaturalist: 4 rows (train 3, dev 1)" in text
    assert "empty fields: species 0, licence 0, rights_holder 1, url 0" in text
    assert "empty fields: species 0, licence 2, rights_holder 2, url 0" in text


def test_a_licence_outside_the_five_stops_the_run(tmp_path):
    xc_meta = [["XC555", "Gryllus one", "Ann Example", BY_NC_ND, ""], ["XC444", "Oecanthus four", "Bo", BY_SA, ""]]
    with pytest.raises(ValueError):
        ma.build(*world(tmp_path, xc_meta=xc_meta))


@pytest.mark.parametrize("row", [
    ["INAT20_2", "Gryllus one", UNITS[0], "val", INAT, "0", ""],      # a part that is neither train nor dev
    ["INAT20_2", "Gryllus one", UNITS[0], "train", XC, "0", ""],      # another source's row in this cache
])
def test_a_cache_row_of_the_wrong_part_or_source_stops_the_run(tmp_path, row):
    with pytest.raises(ValueError):
        ma.build(*world(tmp_path, inat_cache=[row]))


def test_an_id_listed_twice_in_a_cache_stops_the_run(tmp_path):
    row = ["INAT20_2", "Gryllus one", UNITS[0], "train", INAT, "0", ""]
    with pytest.raises(ValueError):
        ma.build(*world(tmp_path, inat_cache=[row, row]))
