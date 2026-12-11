"""data/inhouse_labels.py: the remark parser and the label order. Invented texts and ids; no network, no audio.

    uv run --offline --with pytest pytest tests/test_inhouse_labels.py -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import inhouse_labels as il  # noqa: E402


@pytest.mark.parametrize("text, value", [
    ("Calling song, 22 C, dense grass", 22.0), ("22°C", 22.0), ("t = 21,5 °C", 21.5), ("14.7c, son ténu", 14.7),
    ("Local temperature: aprox. 23°C.", 23.0), ("air 72 F at dusk", 22.22), ("68°F", 20.0),
    ("18-20 °C", 19.0), ("from 18 to 21 deg C", 19.5), ("Temperatur 19 Grad C", 19.0),
    ("22 C at start, 21.5 C at end", 21.75)])
def test_a_number_with_a_unit_is_explicit(text, value):
    p = il.parse_remark(text)
    assert p["status"] == "explicit" and p["value"] == pytest.approx(value, abs=0.01)


@pytest.mark.parametrize("text", ["air temp 18°", "Temperature is 65 degrees", "temperature 61, 61",
                                  "10 C at 6 pm, 25 C at noon", "water 15 C", "18-30 °C", "60 C under the lamp"])
def test_a_number_without_a_clear_unit_or_a_disagreement_goes_to_a_reader(text):
    assert il.parse_remark(text)["status"] == "ambiguous"


@pytest.mark.parametrize("text", ["warm evening", "XC12345 recorded at 21:30", "c'est 22 c'est tout",
                                  "48.2 N 7.5 E, 300 m", "", "two males, 5 kHz peak", "N 45° 12'"])
def test_vague_or_unrelated_text_gives_nothing(text):
    p = il.parse_remark(text)
    assert p["status"] in ("none", "ambiguous") and p["value"] is None
    if text in ("warm evening", "XC12345 recorded at 21:30", ""):
        assert p["status"] == "none"


def test_an_inat_temperature_field_is_typed_and_fahrenheit_converted():
    assert il.inat_field_temperature(json.dumps({"Air temperature (C)": "21.5"})) == (21.5, "Air temperature (C)")
    assert il.inat_field_temperature(json.dumps({"Temperature (F)": "77"}))[0] == pytest.approx(25.0)
    assert il.inat_field_temperature(json.dumps({"Water temperature": "12"})) is None
    assert il.inat_field_temperature(json.dumps({"Pulses per second": "40"})) is None


def test_ba_thermometer_follows_d32():
    assert il.ba_thermometer({"temperature_unit": "°C", "temperature_start": "20", "temperature_end": "22"}) == 21
    assert il.ba_thermometer({"temperature_unit": "°C", "temperature_start": "20", "temperature_end": "26"}) is None
    assert il.ba_thermometer({"temperature_unit": "°F", "temperature_start": "70"}) is None


def test_label_order_and_typed_rows():
    meta = {"recording_id": "GBIF1_1", "temperature_c": ""}
    assert il.label_row({**meta, "temperature_c": "20"}, {"notes": "22 C"}, "gbif") == dict.fromkeys(il.LABEL_COLUMNS, "")
    got = il.label_row(meta, {"notes": "22 C"}, "gbif", read=(18.0, "x"), station=(17.0, "y"))
    assert got["label_kind"] == "remark_explicit" and got["label_c"] == "22"
    got = il.label_row(meta, {"notes": "Temperature is 65 degrees"}, "gbif", read=(18.33, "65 F"), station=(17.0, "y"))
    assert got["label_kind"] == "remark_read"
    assert il.label_row(meta, {"notes": "warm"}, "gbif", station=(17.0, "R15"))["label_kind"] == "station"
    assert il.label_row(meta, {}, "gbif", paper=(25.0, "table S1"))["label_kind"] == "paper_table"
    assert il.label_row(meta, {}, "gbif")["label_kind"] == ""
