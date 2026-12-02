"""Bug hunt of 2 Dec, group B: the split corrections in data/create_splits.py."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import create_splits as cs  # noqa: E402


def row(rid, person, date="2024-07-01", lat="45.0", lon="7.0", t=20.0, **kw):
    r = {"recording_id": rid, "person": person, "draw_person": person, "recordist": person, "date": date,
         "year": date[:4], "month": date[5:7], "lat": lat, "lon": lon, "remarks": "", "temperature_c": t,
         "species": "S", "genus": "G", "family": "F"}
    r.update(kw)
    return r


def test_name_variants_with_letters_nfkd_keeps_are_one_person():
    """B5: ł is not decomposed by NFKD, so Wałach and Walach used to be two people."""
    names = {"Karol Wałach", "Karol Walach", "Ana Øster", "Ana Oster"}
    p = cs.people(names, quiet=True)
    assert p["Karol Wałach"] == p["Karol Walach"] and p["Ana Øster"] == p["Ana Oster"]
    old = cs.people(names, spell=False, quiet=True)
    assert old["Karol Wałach"] != old["Karol Walach"]                 # what splits_v1 used


def test_unlocated_recording_joins_that_persons_day(monkeypatch):
    """B2: same person, same date, one recording without coordinates."""
    monkeypatch.setattr(cs, "DUPLICATES", ROOT / "nowhere.csv")
    rows = [row("XC1", "a"), row("XC2", "a", lat="", lon=""), row("XC3", "a", lat="46.5", lon="9.0"),
            row("XC4", "b", lat="", lon="")]
    g = cs.leak_groups(rows)
    assert g["XC1"] == g["XC2"] == g["XC3"]          # XC3 is 180 km away but shares the day with XC2
    assert g["XC4"] != g["XC1"]


def test_exclusions_drop_low_rates_altered_and_duplicates(tmp_path, monkeypatch):
    """B3 and B4: rates under 44.1 kHz, the hand-checked altered list, and copies of one audio
    (one kept when temperatures agree, none when they differ)."""
    dec = tmp_path / "decoded.csv"
    dec.write_text("recording_id,native_sr\nXC1,15625\nXC2,44100\n")
    alt = tmp_path / "altered.csv"
    alt.write_text("recording_id,reason\nXC3,heterodyne: test\n")
    dup = tmp_path / "dup.csv"
    dup.write_text("set_id,recording_id,kind,offset_windows,n_windows\n0,XC10,identical,0,4\n0,XC9,identical,0,4\n"
                   "1,XC20,truncated,0,2\n1,XC21,truncated,0,5\n")
    monkeypatch.setattr(cs, "DECODED", dec)
    monkeypatch.setattr(cs, "ALTERED", alt)
    monkeypatch.setattr(cs, "DUPLICATES", dup)
    rows = [row(k, "a") for k in ("XC1", "XC2", "XC3", "XC9", "XC10", "XC20")] + [row("XC21", "a", t=25.0)]
    ex = cs.exclusions(rows)
    assert set(ex) == {"XC1", "XC3", "XC10", "XC20", "XC21"}
    assert ex["XC10"] == "duplicate audio of XC9"                  # the lowest XC number stays
    assert ex["XC20"].startswith("duplicate audio, conflicting temperatures")
    g = cs.leak_groups(rows)
    assert g["XC9"] == g["XC10"] and g["XC20"] == g["XC21"]


def test_corrections_only_drop_and_name_variants_keep_the_top_side():
    rows = [row("XC1", "karolwalach"), row("XC2", "karolwalach")]
    rows[1]["person"] = rows[0]["person"] = "Karol"
    split = {"XC1": "test", "XC2": "val"}
    reasons = cs.person_variants(rows, split)
    assert split == {"XC1": "test", "XC2": "dropped"} and "name variant" in reasons["XC2"]


def test_regenerated_files_only_add_drops_to_splits_v1():
    """The real files: every recording keeps its splits_v1 side or is dropped."""
    if not cs.V1.exists():
        return
    for p in sorted(cs.V1.glob("exp*.csv")):
        old = {r["recording_id"]: r["split"] for r in csv.DictReader(open(p))}
        new = {r["recording_id"]: r["split"] for r in csv.DictReader(open(cs.OUT / p.name))}
        assert set(old) == set(new), p.name
        assert all(new[k] in (old[k], "dropped") for k in new), p.name
