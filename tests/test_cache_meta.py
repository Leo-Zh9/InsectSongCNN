"""data/cache_meta.py: the date, time, place and thermometer sidecar of an extra cache. Invented rows only.

    uv run --offline --with pytest pytest tests/test_cache_meta.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import cache_meta as cm  # noqa: E402


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize("texts, want", [
    (("air 23.5 °C at dusk",), 23.5), (("24,0°C", ""), 24.0), (("18 degrees C",), 18.0),
    (("20 °C then 22 °C",), None), (("no reading",), None), (("120 °C",), None), (("23.5 °C", "23.5°C"), 23.5)])
def test_text_temperature_takes_one_plain_value(texts, want):
    assert cm.text_temperature(*texts) == want


def test_rows_follow_the_cache_order_and_keep_only_cache_ids(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    write(cache / "records.csv", [{"recording_id": "XC2"}, {"recording_id": "XC1"}])
    write(tmp_path / "m.csv", [
        {"recording_id": "XC1", "date": "2020-06-01", "time": "21:00", "lat": "45.1", "lon": "7.2", "country": "IT",
         "temperature_c": "", "remarks": "temp 19 °C"},
        {"recording_id": "XC2", "date": "2021-07-02", "time": "", "lat": "", "lon": "", "country": "FR",
         "temperature_c": "26", "remarks": "30 °C"},
        {"recording_id": "XC9", "date": "", "time": "", "lat": "", "lon": "", "country": "",
         "temperature_c": "11", "remarks": ""}])
    rows = cm.build(cache, tmp_path / "m.csv", "xc")
    assert [r["recording_id"] for r in rows] == ["XC2", "XC1"]
    assert rows[0]["temperature_c"] == "26" and rows[0]["temperature_from"] == "source"
    assert rows[1]["temperature_c"] == "19" and rows[1]["temperature_from"] == "text"
    assert rows[0]["lat"] == "" and set(rows[0]) == set(cm.COLUMNS)


def test_a_cache_id_missing_from_the_manifest_stops(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    write(cache / "records.csv", [{"recording_id": "GBIF1_1"}])
    write(tmp_path / "m.csv", [{"recording_id": "GBIF2_1", "date": ""}])
    with pytest.raises(SystemExit):
        cm.build(cache, tmp_path / "m.csv", "gbif")
