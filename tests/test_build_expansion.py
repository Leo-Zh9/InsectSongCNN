"""data/build_expansion.py: the leak screen, the dev draw and the priority order.

Everything here is synthetic: no cache, no network, no real recording. Each rule gets a planted case that it
must remove, and each must-be-zero check gets a planted violation that it must refuse.

    uv run --offline --with pytest pytest tests/test_build_expansion.py -q
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import build_expansion as be  # noqa: E402
import fetch_common as fc  # noqa: E402
import fingerprint as fp  # noqa: E402
import prepare_data as pd  # noqa: E402

SP = "Gryllus campestris"
RECALL = {"mp3_64k": 1.0, "sr22_trim3.3": 0.9933}
GATE = {"threshold": 0.08, "halving_rule": [
    {"threshold": 0.08, "r": 0.9933, "flag_rate_allowed": 0.01, "recall": RECALL},
    {"threshold": 0.10, "r": 0.9933, "flag_rate_allowed": 0.005, "recall": RECALL},
    {"threshold": 0.30, "r": 0.9800, "flag_rate_allowed": 0.0025, "recall": RECALL}]}
NO_MATCHES = {"held": [], "train": [], "new": []}


# ---------------------------------------------------------------- builders

def cand(rid, account="inat:alice", source=be.INAT, species=SP, date="2024-07-01", lat=48.0, lon=2.0, **kw):
    login = account.split(":", 1)[1] if source == be.INAT else ""
    c = {"id": rid, "source": source, "species": species, "genus": species.split()[0] if species else "",
         "date": date, "day": be.day(date), "place": be.place(lat, lon), "country": "FR", "licence": "cc-by",
         "rights_holder": "someone", "url": f"https://example.org/{rid}", "sha256": "", "file_name": rid + ".wav",
         "bytes": "100", "lossless": True, "sample_rate": 48000.0, "duration_s": 20.0, "status": "ok",
         "flags": frozenset(), "known": "", "listed_held": "", "fp_key": rid + ".wav", "row": {}, "fp": "ok",
         "account": account, "login": login, "names": [], "persons": [], "has_user_name": False,
         "obscured": False, "store": {be.INAT: "new_inat", be.BA: "new_bioacoustica", be.XC: "new_xc"}[source]}
    c.update(kw)
    if "names" in kw and "persons" not in kw and source != be.INAT:
        c["persons"] = list(kw["names"])
    return c


def held(rid, unit="Held Person", part="val", species=SP, date="2024-07-01", lat=48.0, lon=2.0, long=False,
         country="FR"):
    return {"id": rid, "set": part, "unit": unit, "recordist": unit, "species": species,
            "genus": species.split()[0], "date": date, "day": be.day(date), "place": be.place(lat, lon),
            "country": country, "long": long, "fp": ("held_xc", rid), "has_fp": True}


def train(rid, person="Train Person", species=SP, date="2020-01-01", lat=10.0, lon=10.0, part="fold1_train"):
    return {"id": rid, "person": person, "name": person, "species": species, "genus": species.split()[0],
            "day": be.day(date), "place": be.place(lat, lon), "country": "DE", "set": part,
            "fp": ("xc_train", rid)}


def project(held_rows=(), train_rows=(), blocked=None, classes=(SP, "Oecanthus pellucens")):
    held_rows, train_rows = list(held_rows), list(train_rows)
    block = {h["id"]: h["set"] for h in held_rows}
    block.update(blocked or {})
    return {"held": held_rows, "train": train_rows, "held_names": {h["unit"] for h in held_rows},
            "held_countries": {h["unit"]: sorted({x["country"] for x in held_rows if x["unit"] == h["unit"]})
                               for h in held_rows},
            "blocked": block, "existing": set(block) | {t["id"] for t in train_rows}, "classes": sorted(classes)}


def run(cands, proj, matches=None, gate=GATE, **kw):
    m = {**NO_MATCHES, **(matches or {})}
    res = be.screen(cands, proj, m, gate, **kw)
    res["matches"] = m
    return res


def rule_of(res, rid):
    return {r["recording_id"]: r["rule"] for r in res["removed"]}.get(rid)


def part_of(res, rid):
    return {r["recording_id"]: r["part"] for r in res["selection"]}.get(rid)


def far(i):
    """A place and a date of its own for file i, so nothing links by accident."""
    return {"lat": -60.0 + (i % 100), "lon": -170.0 + 3 * (i // 100), "date": f"20{10 + i % 15:02d}-06-{1 + i % 28:02d}"}


# ---------------------------------------------------------------- the simple rules

def test_rows_that_never_reach_the_leak_rules():
    cands = [cand("INAT1_1"),
             cand("INAT2_1", status="pending"),
             cand("INAT3_1", licence="cc-by-nd"),
             cand("INAT4_1", sample_rate=32000.0),
             cand("INAT5_1", duration_s=4.8),
             cand("INAT6_1", flags=frozenset({be.ALTERED_FLAG})),
             cand("BA1", "ba:none/BA1", be.BA, no_person=True),
             cand("BA2", "ba:smith_j", be.BA, species="", names=["J. Smith"]),
             cand("INAT7_1", fp="too_short"),
             cand("INAT8_1", species="Unknown species")]
    res = run(cands, project())
    assert [r["recording_id"] for r in res["selection"]] == ["INAT1_1"]
    assert {r["recording_id"]: r["rule"] for r in res["removed"]} == {
        "INAT2_1": "not_downloaded", "INAT3_1": "licence", "INAT4_1": "low_rate", "INAT5_1": "short",
        "INAT6_1": "altered_audio", "BA1": "no_person", "BA2": "not_class_species", "INAT7_1": "no_fingerprint",
        "INAT8_1": "not_class_species"}


def test_a_file_at_exactly_the_limits_stays():
    res = run([cand("INAT1_1", sample_rate=44100.0, duration_s=4.9)], project())
    assert len(res["selection"]) == 1


# ---------------------------------------------------------------- rule a

def test_rule_a_takes_exact_and_possible_names_and_logins():
    proj = project([held("XC1", "Klaus Hartmann"), held("ECO9", "Joss Dellinger", part="eco_test"),
                    held("XC2", "Bram Dekkers")])
    cands = [cand("INAT1_1", "inat:u1", names=["Klaus Hartmann", "", ""]),            # the same name
             cand("INAT2_1", "inat:u2", names=["K. Hartmann", "", ""], **far(2)),     # initial and surname
             cand("INAT3_1", "inat:u3", names=["Petra Hartmann", "", ""], **far(3)),  # possible: the surname
             cand("INAT4_1", "inat:dellinger12", names=["", "", ""], **far(4)),       # an ECO-test name in a login
             cand("INAT5_1", "inat:u5", names=["Mary Jones", "", ""], **far(5)),
             cand("INAT6_1", "inat:u6", names=["", "", ""], status="held_recordist", **far(6)),
             cand("INAT7_1", "inat:u7", names=["", "", ""], listed_held="possible", **far(7)),
             cand("XC10", "xc:klaushartmannmeier", be.XC, names=["Klaus Hartmann Meier"], **far(8)),
             cand("BA3", "ba:hartmann_k", be.BA, names=["Klaus Hartmann"], **far(9))]
    res = run(cands, proj)
    assert [r["recording_id"] for r in res["selection"]] == ["INAT5_1"]
    assert all(rule_of(res, c["id"]) == "a_name" for c in cands if c["id"] != "INAT5_1")
    assert res["verdict"]["INAT3_1"][0] == "possible" and res["verdict"]["INAT1_1"][0] == "held"


def test_fer_willemse_is_cleared_and_only_he():
    proj = project([held("XC2", "Luc Willemse", date="2001-01-01", lat=-30.0, lon=100.0)])
    cands = [cand("BA1", "ba:willemse_f", be.BA, names=["Fer Willemse"], listed_held="possible"),
             cand("BA2", "ba:willemse_j", be.BA, names=["Jan Willemse"], **far(2)),
             cand("INAT1_1", "inat:u1", names=["Fer Willemse", "", ""], **far(3)),
             cand("BA4", "ba:willemse_l", be.BA, names=["Luc Willemse"], **far(4))]
    res = run(cands, proj)
    assert [r["recording_id"] for r in res["selection"]] == ["BA1"]
    assert rule_of(res, "BA2") == rule_of(res, "INAT1_1") == rule_of(res, "BA4") == "a_name"


# ---------------------------------------------------------------- rule c and rule d

def test_rule_c_same_species_and_date_within_5_km_takes_the_account():
    proj = project([held("XC1", lat=48.0, lon=2.0, date="2024-07-01")])
    cands = [cand("INAT1_1", "inat:near", lat=48.03, lon=2.0),                       # about 3 km
             cand("INAT1_2", "inat:near", **far(1)),                                # the same account, elsewhere
             cand("INAT2_1", "inat:six", lat=48.06, lon=2.0),                        # about 7 km
             cand("INAT3_1", "inat:otherday", date="2024-07-02"),
             cand("INAT4_1", "inat:othersp", species="Oecanthus pellucens"),
             cand("INAT5_1", "inat:hidden", lat=48.2, lon=2.0, obscured=True),       # 22 km, obscured
             cand("INAT6_1", "inat:hiddenfar", lat=48.4, lon=2.0, obscured=True)]    # 44 km, obscured
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == "c_outing" and rule_of(res, "INAT1_2") == "account_c_outing"
    assert rule_of(res, "INAT5_1") == "c_outing"
    # 7 km, the next day, and 44 km from an obscured place: inside the file-level margin
    assert rule_of(res, "INAT2_1") == rule_of(res, "INAT3_1") == rule_of(res, "INAT6_1") == "c_margin"
    assert {r["recording_id"] for r in res["selection"]} == {"INAT4_1"}


def test_rule_c_widens_for_held_recordings_longer_than_60_s():
    proj = project([held("XC1", date="2024-07-01", long=True), held("XC2", date="2023-07-01", long=False)])
    cands = [cand("INAT1_1", "inat:a", date="2024-07-04", lat=48.2, lon=2.0),         # 3 days, 22 km: long
             cand("INAT2_1", "inat:b", date="2024-07-05", lat=48.0, lon=2.0),         # 4 days
             cand("INAT3_1", "inat:c", date="2024-07-03", lat=48.4, lon=2.0),         # 44 km
             cand("INAT4_1", "inat:d", date="2023-07-03", lat=48.0, lon=2.0)]         # 2 days from a short one
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == "c_outing"
    assert rule_of(res, "INAT4_1") == "c_margin"               # the short one: the file, not the account
    assert {r["recording_id"] for r in res["selection"]} == {"INAT2_1", "INAT3_1"}
    wide = run(cands, proj, widen_all=True)                    # the level for E above 1: every held recording
    assert rule_of(wide, "INAT4_1") == "c_outing"


def test_rule_c_uses_the_country_when_the_held_recording_has_no_coordinates():
    proj = project([held("ECO1", part="eco_test", lat="", lon="", country="FR")])
    cands = [cand("INAT1_1", "inat:fr"), cand("INAT2_1", "inat:de", country="DE"),
             cand("INAT3_1", "inat:unknown", country="")]
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == "c_outing" and rule_of(res, "INAT3_1") == "c_outing"
    assert [r["recording_id"] for r in res["selection"]] == ["INAT2_1"]


def test_rule_d_is_for_login_sources():
    cands = [cand("INAT1_1", lat="", lon=""), cand("BA1", "ba:smith_j", be.BA, names=["J. Smith"], lat="", lon="")]
    res = run(cands, project())
    assert rule_of(res, "INAT1_1") == "d_no_place"
    assert [r["recording_id"] for r in res["selection"]] == ["BA1"]


# ---------------------------------------------------------------- rule b

def test_a_lone_fingerprint_hit_removes_that_file_only():
    proj = project([held("XC1", date="2010-01-01", lat=-30.0, lon=100.0)])
    cands = [cand("INAT1_1"), cand("INAT1_2", **far(1))] + [cand(f"INAT9_{i}", f"inat:o{i}", **far(i + 10))
                                                            for i in range(60)]
    res = run(cands, proj, {"held": [("INAT1_1", "XC1", 0.4)]})
    assert rule_of(res, "INAT1_1") == "b_fingerprint" and part_of(res, "INAT1_2")
    assert list(res["lone"]) == ["INAT1_1"] and not res["confirmed"]
    assert res["accounts_out"]["account_confirmed_copy"] == set()


def test_a_copy_that_agrees_in_date_or_place_takes_the_account():
    proj = project([held("XC1", date="2024-07-03", lat=-30.0, lon=100.0),          # 2 days from the file
                    held("XC2", date="2001-01-01", lat=48.2, lon=2.0, species="Oecanthus pellucens")])  # 22 km
    cands = [cand("INAT1_1", "inat:bydate"), cand("INAT1_2", "inat:bydate", **far(1)),
             cand("INAT2_1", "inat:byplace"), cand("INAT2_2", "inat:byplace", **far(2)),
             cand("INAT3_1", "inat:clean", **far(3))]
    res = run(cands, proj, {"held": [("INAT1_1", "XC1", 0.5), ("INAT2_1", "XC2", 0.5)]})
    assert set(res["confirmed"]) == {"INAT1_1", "INAT2_1"}
    assert rule_of(res, "INAT1_2") == rule_of(res, "INAT2_2") == "account_confirmed_copy"
    assert [r["recording_id"] for r in res["selection"]] == ["INAT3_1"]
    assert be.uncaught_copies(res) == ["INAT1_1", "INAT2_1"]


def test_two_hits_against_one_held_recordist_take_the_account():
    proj = project([held("XC1", "Held One", date="2001-01-01", lat=-30.0, lon=100.0),
                    held("XC2", "Held One", date="2002-01-01", lat=-31.0, lon=100.0),
                    held("XC3", "Held Two", date="2003-01-01", lat=-32.0, lon=100.0)])
    cands = [cand("INAT1_1", "inat:two"), cand("INAT1_2", "inat:two", **far(1)), cand("INAT1_3", "inat:two", **far(2)),
             cand("INAT2_1", "inat:split", **far(3)), cand("INAT2_2", "inat:split", **far(4)),
             cand("INAT2_3", "inat:split", **far(5))] + [cand(f"INAT9_{i}", f"inat:o{i}", **far(i + 10))
                                                         for i in range(200)]
    res = run(cands, proj, {"held": [("INAT1_1", "XC1", 0.3), ("INAT1_2", "XC2", 0.3),
                                     ("INAT2_1", "XC1", 0.3), ("INAT2_2", "XC3", 0.3)]})
    assert set(res["confirmed"]) == {"INAT1_1", "INAT1_2"}
    assert rule_of(res, "INAT1_3") == "account_confirmed_copy"
    assert set(res["lone"]) == {"INAT2_1", "INAT2_2"} and part_of(res, "INAT2_3")


def test_two_hits_on_one_held_recording_count_only_in_the_files_reading(monkeypatch):
    proj = project([held("XC1", "Held One", date="2001-01-01", lat=-30.0, lon=100.0),
                    held("XC2", "Held One", date="2002-01-01", lat=-31.0, lon=100.0)])
    cands = [cand("INAT1_1", "inat:takes"), cand("INAT1_2", "inat:takes", **far(1)),
             cand("INAT1_3", "inat:takes", **far(2)), cand("INAT2_1", "inat:two"), cand("INAT2_2", "inat:two", **far(3)),
             cand("INAT2_3", "inat:two", **far(4))] + [cand(f"INAT9_{i}", f"inat:o{i}", **far(i + 10))
                                                       for i in range(200)]
    pairs = {"held": [("INAT1_1", "XC1", 0.3), ("INAT1_2", "XC1", 0.3),          # two takes, one held recording
                      ("INAT2_1", "XC1", 0.3), ("INAT2_2", "XC2", 0.3)]}         # two held recordings
    assert be.TWO_HITS == "recordings"
    res = run(cands, proj, pairs)
    assert res["accounts_out"]["account_confirmed_copy"] == {"inat:two"}
    assert set(res["lone"]) == {"INAT1_1", "INAT1_2"} and part_of(res, "INAT1_3")
    assert [(g["account"], g["files_that_hit"], g["held_recordings_hit"], g["outcome"]) for g in res["two_hits"]] == [
        ("inat:takes", 2, 1, "one held recording only: files out by rule b"), ("inat:two", 2, 2, "account out")]
    be.check(res["selection"], cands, proj, {**NO_MATCHES, **pairs}, res["threshold"], res["links"])
    monkeypatch.setattr(be, "TWO_HITS", "files")
    res = run(cands, proj, pairs)
    assert res["accounts_out"]["account_confirmed_copy"] == {"inat:takes", "inat:two"}


def test_an_xeno_canto_training_recordist_is_not_taken_out_by_two_hits_and_nobody_else_is_exempt():
    proj = project([held("XC1", "Held One", date="2001-01-01", lat=-30.0, lon=100.0),
                    held("XC2", "Held One", date="2002-01-01", lat=-31.0, lon=100.0),
                    held("XC3", "Held One", date="2024-07-02", lat=-32.0, lon=100.0)],
                   [train("XC50", "Tina Trainer"), train("XC51", "Tom Trainer")])
    cands = []
    for acc, src, who in (("xc:tinatrainer", be.XC, "Tina Trainer"),            # the training recordist herself
                          ("xc:tinatrainerjr", be.XC, "Tina Trainer Jr"),       # not that recordist to the letter
                          ("inat:tina", be.INAT, "Tina Trainer"),               # a name match on another site
                          ("xc:tomtrainer", be.XC, "Tom Trainer")):
        n = len(cands)
        tag = "XC9" if src == be.XC else "INAT9"
        tail = "" if src == be.XC else "_1"
        names = [who] if src == be.XC else [who, "", ""]
        cands += [cand(f"{tag}{n + j}{tail}", acc, src, names=names, persons=[who], **far(n + j)) for j in range(3)]
    cands[9].update(date="2024-07-01", day=be.day("2024-07-01"))                # Tom: a copy that agrees in date
    cands += [cand(f"INAT8{i}_1", f"inat:o{i}", **far(i + 50)) for i in range(200)]
    cands += [cand(f"XC8{i}", f"xc:other{i}", be.XC, names=[f"Other{i} Person"], **far(i + 300)) for i in range(200)]
    ids = [c["id"] for c in cands[:12]]
    pairs = {"held": [(ids[0], "XC1", 0.2), (ids[1], "XC2", 0.2), (ids[3], "XC1", 0.2), (ids[4], "XC2", 0.2),
                      (ids[6], "XC1", 0.2), (ids[7], "XC2", 0.2), (ids[9], "XC3", 0.9)]}
    assert be.exempt_accounts(cands, proj["train"]) == {"xc:tinatrainer", "xc:tomtrainer"}
    res = run(cands, proj, pairs)
    assert res["accounts_out"]["account_confirmed_copy"] == {"xc:tinatrainerjr", "inat:tina", "xc:tomtrainer"}
    assert rule_of(res, ids[0]) == rule_of(res, ids[1]) == "b_fingerprint"      # her two hit files still go
    assert res["threshold"] == 0.08
    assert {r["recording_id"]: r["unit"] for r in res["selection"] if r["unit"] == "Tina Trainer"} == {
        ids[2]: "Tina Trainer"}
    assert rule_of(res, ids[5]) == rule_of(res, ids[8]) == rule_of(res, ids[11]) == "account_confirmed_copy"
    outcome = {g["account"]: g["outcome"] for g in res["two_hits"]}
    assert outcome == {"xc:tinatrainer": "exempt: an existing training recordist on xeno-canto",
                       "xc:tinatrainerjr": "account out", "inat:tina": "account out"}
    assert res["two_hits"][0]["scores"] == [0.2, 0.2]
    be.check(res["selection"], cands, proj, {**NO_MATCHES, **pairs}, res["threshold"], res["links"])
    forced = res["selection"] + [{**res["selection"][0], "recording_id": ids[5], "source": be.XC,
                                  "unit": "xc:tinatrainerjr", "part": "train"}]
    assert be.violations(forced, cands, proj, {**NO_MATCHES, **pairs}, res["threshold"], res["links"])["account_out"]


def test_two_weak_hits_do_not_link_an_account_to_a_training_recordist_or_to_another_account():
    proj = project(train_rows=[train("XC50", "Big Trainer"), train("XC51", "Big Trainer")])
    cands = [cand("INAT1_1", "inat:a"), cand("INAT1_2", "inat:a", **far(1)), cand("INAT1_3", "inat:a", **far(2)),
             cand("INAT2_1", "inat:b", **far(3)), cand("INAT2_2", "inat:b", **far(4)),
             cand("INAT3_1", "inat:c", **far(5)), cand("INAT3_2", "inat:c", **far(6)),
             cand("INAT2_3", "inat:b", **far(7)), cand("INAT3_3", "inat:c", **far(8))]
    res = run(cands, proj, {"train": [("INAT1_1", "XC50", 0.09), ("INAT1_2", "XC51", 0.09)],
                            "new": [("INAT2_1", "INAT3_1", 0.09), ("INAT2_2", "INAT3_2", 0.09)]})
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT1_2") == "copy_of_train"
    units = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert units["INAT1_3"] == "inat:a" and units["INAT2_3"] == "inat:b" and units["INAT3_3"] == "inat:c"
    assert res["links"].why == []


def test_two_training_recordists_are_never_one_unit():
    proj = project(train_rows=[train("XC50", "Anna Alpha", date="2024-07-01", lat=48.0, lon=2.0),
                               train("XC60", "Bert Beta", date="2023-05-05", lat=20.0, lon=20.0)])
    cands = [cand("INAT1_1", "inat:anna", names=["Anna Alpha", "", ""], persons=["Anna Alpha"], date="2023-05-06",
                  lat=20.0, lon=20.0),                                       # Anna, with a copy of Bert's recording
             cand("INAT1_2", "inat:anna", names=["Anna Alpha", "", ""], persons=["Anna Alpha"], **far(1)),
             cand("INAT2_1", "inat:both", date="2024-07-01", lat=48.0, lon=2.0),          # a copy of each of them
             cand("INAT2_2", "inat:both", date="2023-05-05", lat=20.0, lon=20.0),
             cand("INAT2_3", "inat:both", **far(2)),
             cand("XC70", "xc:bertbeta", be.XC, names=["Bert Beta"], **far(3))]
    pairs = {"train": [("INAT1_1", "XC60", 0.9), ("INAT2_1", "XC50", 0.9), ("INAT2_2", "XC60", 0.9)]}
    res = run(cands, proj, pairs)
    units = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert units == {"INAT1_2": "Anna Alpha", "INAT2_3": "Anna Alpha", "XC70": "Bert Beta"}
    assert {r["part"] for r in res["selection"]} == {"train"}
    assert res["multi_train"] == [
        ("confirmed copy of a training recording", "inat:anna", "train:Bert Beta"),
        ("confirmed copy of a training recording", "inat:both", "train:Bert Beta")]
    shuffled = list(reversed(cands))
    assert run(shuffled, proj, pairs)["selection"] == res["selection"]
    be.check(res["selection"], cands, proj, {**NO_MATCHES, **pairs}, res["threshold"], res["links"])


def test_the_ceiling_moves_the_threshold_by_the_gate_s_table():
    proj = project([held(f"XC{i}", f"Held {i}", date="2001-01-01", lat=-30.0, lon=100.0) for i in range(5)])
    cands = [cand(f"INAT{i}_1", f"inat:o{i}", **far(i)) for i in range(100)]
    weak = [(f"INAT{i}_1", f"XC{i}", 0.09) for i in range(3)]                        # 3% of the source: over 2%
    res = run(cands, proj, {"held": weak + [("INAT4_1", "XC4", 0.5)]})
    assert res["threshold"] == 0.10 and res["steps"][0]["lone_hits"] == 4 and res["steps"][1]["lone_hits"] == 1
    assert rule_of(res, "INAT4_1") == "b_fingerprint" and part_of(res, "INAT0_1")
    under = run(cands, proj, {"held": weak[:2] + [("INAT4_1", "XC4", 0.5)]})         # 3 lone files of 100: 3%...
    assert under["threshold"] == 0.10
    fine = run(cands, proj, {"held": weak[:1] + [("INAT4_1", "XC4", 0.5)]})          # 2%: the ceiling holds
    assert fine["threshold"] == 0.08 and rule_of(fine, "INAT0_1") == "b_fingerprint"
    with pytest.raises(SystemExit):
        run(cands, proj, {"held": [(f"INAT{i}_1", f"XC{i % 5}", 0.9) for i in range(0, 100, 7)]},
            gate={"halving_rule": GATE["halving_rule"][:2]})


def test_a_lone_hit_on_a_file_another_rule_removed_does_not_count_towards_the_ceiling():
    proj = project([held("XC0", "Held 0", date="2001-01-01", lat=-30.0, lon=100.0)])
    cands = [cand(f"INAT{i}_1", f"inat:o{i}", **far(i)) for i in range(100)]
    for c in cands[:3]:
        c["sample_rate"] = 22050.0
    res = run(cands, proj, {"held": [(f"INAT{i}_1", "XC0", 0.09) for i in (0, 50)]})
    assert res["threshold"] == 0.08 and res["steps"][0]["lone_hits_no_other_rule"][be.INAT] == 1


# ---------------------------------------------------------------- home range

def range_project(shared_far=False):
    rows = [held(f"XC{i}", "Home Body", date=f"2020-0{i + 1}-10", lat=48.0 + 0.001 * i, lon=2.0,
                 species="Oecanthus pellucens") for i in range(4)]
    if shared_far:
        rows.append(held("XC9", "Home Body", date="2024-08-01", lat=40.0, lon=2.0, species="Oecanthus pellucens"))
    return project(rows)


def test_an_account_inside_a_held_recordist_s_home_range_is_out():
    cands = [cand("INAT1_1", "inat:local", date="2024-08-01", lat=48.01, lon=2.0),
             cand("INAT1_2", "inat:local", **far(1)), cand("INAT2_1", "inat:away", **far(2))]
    res = run(cands, range_project())
    assert [r["account"] for r in res["ranges"]] == ["inat:local"] and not res["ranges"][0]["cleared"]
    assert res["ranges"][0]["covered_rows"] == 4 and res["ranges"][0]["shared_dates"] == 0
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT1_2") == "account_home_range"
    assert [r["recording_id"] for r in res["selection"]] == ["INAT2_1"]


def test_a_shared_date_far_apart_clears_the_home_range():
    cands = [cand("INAT1_1", "inat:local", date="2024-08-01", lat=48.01, lon=2.0)]
    res = run(cands, range_project(shared_far=True))             # that day the recordist was 890 km away
    assert res["ranges"][0]["cleared"] and res["ranges"][0]["km_apart_on_a_shared_date"] > 800
    assert len(res["selection"]) == 1


def test_home_range_needs_three_rows_and_half_of_them():
    few = project([held(f"XC{i}", "Two Rows", lat=48.0, lon=2.0, date=f"2020-0{i + 1}-10") for i in range(2)])
    assert run([cand("INAT1_1", date="2024-08-01")], few)["ranges"] == []
    spread = project([held(f"XC{i}", "Wide", lat=48.0 if i < 3 else 30.0 + i, lon=2.0, date=f"2020-01-{i + 10}")
                      for i in range(8)])
    assert run([cand("INAT1_1", date="2024-08-01")], spread)["ranges"] == []      # 3 of 8 rows: under half


# ---------------------------------------------------------------- new against train, byte-identical files

def test_a_copy_of_a_training_recording_is_dropped_and_its_account_takes_that_recordist_s_name():
    proj = project(train_rows=[train("XC50", "Torsten Lindholm", date="2024-07-02", lat=-5.0, lon=5.0),
                               train("XC51", "Torsten Lindholm"), train("ECO7", "Eco Person", part="eco_train")])
    cands = [cand("INAT1_1", "inat:copier"), cand("INAT1_2", "inat:copier", **far(1)),
             cand("INAT2_1", "inat:lone", **far(2)), cand("INAT2_2", "inat:lone", **far(3)),
             cand("BA1", "ba:lindholm_t", be.BA, names=["T. Lindholm"], **far(4))]
    res = run(cands, proj, {"train": [("INAT1_1", "XC50", 0.5), ("INAT2_1", "ECO7", 0.2)]})
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT2_1") == "copy_of_train"
    units = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert units == {"INAT1_2": "Torsten Lindholm", "INAT2_2": "inat:lone", "BA1": "Torsten Lindholm"}
    assert all(r["part"] == "train" for r in res["selection"] if r["unit"] == "Torsten Lindholm")


def test_one_file_of_a_byte_identical_group_stays_and_its_accounts_are_one_unit():
    cands = [cand("INAT10_2", "inat:a", sha256="aa"), cand("INAT9_30", "inat:a", sha256="aa", **far(1)),
             cand("INAT100_1", "inat:b", sha256="aa", **far(2)), cand("INAT5_1", "inat:b", **far(3)),
             cand("INAT6_1", "inat:c", sha256="bb", **far(4))]
    res = run(cands, project())
    assert rule_of(res, "INAT10_2") == rule_of(res, "INAT100_1") == "byte_identical_copy"
    units = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert set(units) == {"INAT9_30", "INAT5_1", "INAT6_1"}        # 9_30 is the lowest id of the group
    assert units["INAT9_30"] == units["INAT5_1"] == "inat:a" and units["INAT6_1"] == "inat:c"


def test_the_same_bytes_under_two_species_remove_every_file_of_the_group():
    cands = [cand("INAT1_1", "inat:a", sha256="aa"), cand("INAT1_2", "inat:a", sha256="aa", species="Oecanthus pellucens",
                                                          **far(1)),
             cand("INAT2_1", "inat:b", sha256="aa", **far(2)), cand("INAT2_2", "inat:b", **far(3)),
             cand("INAT3_1", "inat:c", sha256="bb", **far(4)), cand("INAT3_2", "inat:c", sha256="bb", **far(5))]
    res = run(cands, project())
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT1_2") == rule_of(res, "INAT2_1") == \
        "byte_identical_species_conflict"
    assert rule_of(res, "INAT3_2") == "byte_identical_copy"                      # one species: one copy stays
    assert {r["recording_id"] for r in res["selection"]} == {"INAT2_2", "INAT3_1"}
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "INAT1_1", "unit": "inat:a",
                                  "priority": 99}]
    assert be.violations(forced, cands, project(), NO_MATCHES, res["threshold"], res["links"])["other_rule"] == ["INAT1_1"]


def test_a_byte_identical_copy_of_a_removed_file_goes_too():
    proj = project([held("XC1", "Klaus Hartmann", date="2001-01-01", lat=-30.0, lon=100.0)])
    cands = [cand("INAT1_1", "inat:u1", names=["Klaus Hartmann", "", ""], sha256="aa"),
             cand("INAT2_1", "inat:u2", sha256="aa", **far(2)), cand("INAT2_2", "inat:u2", **far(3))]
    res = run(cands, proj)
    assert rule_of(res, "INAT2_1") == "copy_of_removed" and part_of(res, "INAT2_2")


# ---------------------------------------------------------------- units and the dev draw

def many(n=600, files=2):
    return [cand(f"INAT{i}_{j}", f"inat:o{i:04d}", **far(i * files + j)) for i in range(n) for j in range(files)]


def test_about_15_percent_of_observer_units_go_to_dev_whole():
    res = run(many(), project())
    parts = {}
    for r in res["selection"]:
        parts.setdefault(r["unit"], set()).add(r["part"])
    assert all(len(p) == 1 for p in parts.values())
    share = sum(p == {"dev"} for p in parts.values()) / len(parts)
    assert 0.11 < share < 0.19
    assert len(res["selection"]) == 1200


def test_the_draw_does_not_depend_on_the_order_or_on_the_other_units():
    cands = many(200)
    a = run(cands, project())
    shuffled = list(cands)
    random.Random(3).shuffle(shuffled)
    b = run(shuffled, project())
    assert a["selection"] == b["selection"] and a["removed"] == b["removed"]
    half = run([c for c in cands if int(c["account"][-4:]) % 2 == 0], project())
    part = {r["recording_id"]: r["part"] for r in a["selection"]}
    assert all(part[r["recording_id"]] == r["part"] for r in half["selection"])


def test_observers_known_to_train_and_named_sources_are_never_dev():
    proj = project(train_rows=[train(f"XC{i}", "Nuno Falcão") for i in range(2)])
    cands = []
    for i in range(300):
        cands.append(cand(f"INAT{i}_1", f"inat:n{i:04d}", names=["Nuno Falcão", "", ""],
                          persons=["Nuno Falcão"], **far(i)))
        cands.append(cand(f"INAT{i}_2", f"inat:k{i:04d}", known="Somebody Else (unsplit)", **far(300 + i)))
        cands.append(cand(f"BA{i}", f"ba:p{i:04d}_x", be.BA, names=[f"X. P{i:04d}"], **far(600 + i)))
        cands.append(cand(f"XC9{i:04d}", f"xc:q{i:04d}", be.XC, names=[f"Q{i:04d} Person"], **far(900 + i)))
    res = run(cands, project(train_rows=proj["train"]))
    assert {r["part"] for r in res["selection"]} == {"train"} and len(res["selection"]) == 1200
    assert {r["unit"] for r in res["selection"] if r["recording_id"].endswith("_1")} == {"Nuno Falcão"}
    assert res["dev_pool"] == []


def test_accounts_that_shared_an_outing_or_a_confirmed_copy_or_a_name_share_a_part():
    cands = []
    for i in range(200):
        d = far(i)
        cands.append(cand(f"INAT{i}_1", f"inat:a{i:04d}", **d))
        cands.append(cand(f"INAT{i}_2", f"inat:b{i:04d}", lat=d["lat"] + 0.02, lon=d["lon"], date=d["date"]))
        cands.append(cand(f"INAT{i}_3", f"inat:c{i:04d}", names=[f"Dana Example{i}", "", ""],
                          persons=[f"Dana Example{i}"], **far(1000 + i)))
        cands.append(cand(f"INAT{i}_4", f"inat:d{i:04d}", names=[f"Dana Example{i}", "", ""],
                          persons=[f"Dana Example{i}"], **far(2000 + i)))
        cands.append(cand(f"INAT{i}_5", f"inat:e{i:04d}", **far(3000 + i)))
        cands.append(cand(f"INAT{i}_6", f"inat:f{i:04d}", lat=far(3000 + i)["lat"], lon=far(3000 + i)["lon"] + 0.01,
                          date=far(3000 + i)["date"], species="Oecanthus pellucens"))
        cands.append(cand(f"INAT{i}_7", f"inat:e{i:04d}", **far(4000 + i)))
        cands.append(cand(f"INAT{i}_8", f"inat:f{i:04d}", **far(5000 + i)))
    new = [(f"INAT{i}_5", f"INAT{i}_6", 0.12) for i in range(200)]      # same day and place: one recording
    res = run(cands, project(), {"new": new})
    unit = {r["recording_id"]: (r["unit"], r["part"]) for r in res["selection"]}
    for i in range(200):
        assert unit[f"INAT{i}_1"] == unit[f"INAT{i}_2"]
        assert unit[f"INAT{i}_3"] == unit[f"INAT{i}_4"]
        assert rule_of(res, f"INAT{i}_6") == "copy_of_new" and f"INAT{i}_5" in unit     # one copy stays
        assert unit[f"INAT{i}_7"] == unit[f"INAT{i}_8"]
    assert {p for _, p in unit.values()} == {"train", "dev"}


def test_a_dev_file_that_matches_a_training_file_of_another_unit_is_removed():
    cands = many(300, files=1)
    base = run(cands, project())
    dev = [r["recording_id"] for r in base["selection"] if r["part"] == "dev"]
    trn = [r["recording_id"] for r in base["selection"] if r["part"] == "train"]
    pairs = [(dev[0], trn[0], 0.2), (trn[1], dev[1], 0.2), (trn[2], trn[3], 0.2), (dev[2], dev[3], 0.2)]
    res = run(cands, project(), {"new": pairs})
    assert rule_of(res, dev[0]) == rule_of(res, dev[1]) == "dev_matches_train"
    assert all(part_of(res, i) for i in (trn[0], trn[1], trn[2], trn[3], dev[2], dev[3]))


def test_a_shared_outing_with_a_training_recording_keeps_an_account_out_of_dev():
    cands = many(300, files=1)
    proj = project(train_rows=[train(f"XC{i}", f"T{i}", date=c["date"], lat=c["place"][0], lon=c["place"][1])
                               for i, c in enumerate(cands)])
    res = run(cands, proj)
    assert {r["part"] for r in res["selection"]} == {"train"}
    assert {r["unit"] for r in res["selection"]} == {c["account"] for c in cands}    # kept apart, not renamed


# ---------------------------------------------------------------- priority

def test_priority_is_one_file_per_observer_per_round():
    cands = [cand(f"INAT1_{j}", "inat:big", **far(j)) for j in range(5)]
    cands += [cand(f"INAT2_{j}", "inat:mid", **far(10 + j)) for j in range(2)]
    cands += [cand("INAT3_1", "inat:one", **far(20)), cand("BA1", "ba:smith_j", be.BA, names=["J. Smith"], **far(30))]
    res = run(cands, project(train_rows=[train("XC1", "Known")]))
    by_cell = {}
    for r in res["selection"]:
        by_cell.setdefault((r["source"], r["part"], r["species"]), []).append(r)
    for rows in by_cell.values():                                  # each cell is numbered from 1 on its own
        rows.sort(key=lambda r: r["priority"])
        assert [r["priority"] for r in rows] == list(range(1, len(rows) + 1))
        units = [r["unit"] for r in rows]
        assert len(set(units[:len(set(units))])) == len(set(units))    # round 1: every observer once
    assert [r["priority"] for r in res["selection"] if r["source"] == be.BA] == [1]


def test_round_structure_on_one_cell():
    cands = [cand(f"INAT{u}_{j}", f"inat:u{u}", **far(u * 10 + j)) for u in range(4) for j in range(u + 1)]
    proj = project(train_rows=[train("XC1", "T", date=c["date"], lat=c["place"][0], lon=c["place"][1])
                               for c in cands])                   # every account kept out of dev
    rows = sorted(run(cands, proj)["selection"], key=lambda r: r["priority"])
    assert len(rows) == 10 and {r["part"] for r in rows} == {"train"}
    units = [r["unit"] for r in rows]
    assert len(set(units[:4])) == 4 and len(set(units[4:7])) == 3 and len(set(units[7:9])) == 2
    assert units[9] == "inat:u3"


# ---------------------------------------------------------------- temperature fields

def test_temperature_fields_and_flags():
    f, rules = be.temperature_fields({"temperature_start": "27", "temperature_end": "34", "temperature_unit": "°C",
                                      "light": "75W bench lamp + fluorescent room lights",
                                      "substrate_cage": "Small recording cage"})
    assert (f["temp_start_c"], f["temp_end_c"], f["temp_mean_c"], f["temp_parsed"]) == ("27", "34", "", 0)
    assert (f["lamp_lit"], f["sun"], f["caged"]) == (1, 0, 1) and "start and end too far apart: no mean" in rules
    f, rules = be.temperature_fields({"temperature_start": "27", "temperature_end": "32", "temperature_unit": "°C"})
    assert (f["temp_mean_c"], f["temp_parsed"]) == ("29.5", 1) and "mean of start and end" in rules    # 5 apart
    f, rules = be.temperature_fields({"temperature_start": "21.5", "temperature_end": "", "temperature_unit": "°C",
                                      "light": "Continuous sun", "substrate_cage": "On grass"})
    assert f["temp_mean_c"] == "21.5" and (f["lamp_lit"], f["sun"], f["caged"]) == (0, 1, 0)
    assert "one reading only" in rules
    assert be.temperature_fields({"light": "75"})[0]["lamp_lit"] == 1                 # a bare wattage
    assert be.temperature_fields({"light": "25W bulb close"})[0]["lamp_lit"] == 1
    assert be.temperature_fields({"light": "Clear night. Some light from streetlamp."})[0]["lamp_lit"] == 0
    assert be.temperature_fields({"light": '"No sun"'})[0]["sun"] == 0
    assert be.temperature_fields({"light": "Sunset, in shadow"})[0]["sun"] == 0
    assert be.temperature_fields({"substrate_cage": "Outside the cage in a closed room"})[0]["caged"] == 0
    assert be.temperature_fields({"light": "Dark", "temperature_where": "Thermometer in light from bench lamp"}
                                 )[0]["lamp_lit"] == 1
    empty = be.temperature_fields({})[0]
    assert set(empty.values()) == {""}
    odd = be.temperature_fields({"temperature_start": "80", "temperature_unit": "°F"})[0]
    assert odd["temp_mean_c"] == "" and odd["temp_parsed"] == 0 and f["temp_parsed"] == 1


def test_bioacoustica_rows_carry_their_temperature_fields_in_the_selection():
    row = {"temperature_start": "20", "temperature_end": "22", "temperature_unit": "°C", "light": "Sun",
           "substrate_cage": "In cage"}
    res = run([cand("BA1", "ba:smith_j", be.BA, names=["J. Smith"], row=row, lossless=False), cand("INAT1_1", **far(1))],
              project())
    ba = next(r for r in res["selection"] if r["source"] == be.BA)
    assert (ba["temp_mean_c"], ba["sun"], ba["caged"], ba["lamp_lit"], ba["lossless"]) == ("21", 1, 1, 0, 0)
    inat = next(r for r in res["selection"] if r["source"] == be.INAT)
    assert inat["temp_mean_c"] == "" and inat["sun"] == ""


# ---------------------------------------------------------------- the must-be-zero checks

def clean_case():
    proj = project([held("XC1", "Klaus Hartmann", date="2001-01-01", lat=-30.0, lon=100.0),
                    held("XC2", "Home Body", date="2002-02-02", lat=-31.0, lon=101.0, part="test")],
                   [train("XC50", "Train Person")], blocked={"XC77": "dropped"})
    cands = many(120, files=2)
    res = run(cands, proj)
    return cands, proj, res


def zeros(cands, proj, res, selection=None, matches=None):
    return be.violations(res["selection"] if selection is None else selection, cands, proj,
                         {**NO_MATCHES, **(matches or {})}, res["threshold"], res["links"])


def test_a_clean_selection_passes_every_check():
    cands, proj, res = clean_case()
    assert set(zeros(cands, proj, res)) == set(be.ZEROS)
    assert be.check(res["selection"], cands, proj, NO_MATCHES, res["threshold"], res["links"]) == {
        k: 0 for k in be.ZEROS}
    assert {r["part"] for r in res["selection"]} == {"train", "dev"}


def planted(extra, key, matches=None, row=None, edit=None, **screen_kw):
    """Put `extra` candidates into a clean case and force rows for them into the selection: the check must
    name `key`, and the screen itself must not select them."""
    cands, proj, res = clean_case()
    cands = cands + list(extra)
    sel = [dict(r) for r in res["selection"]]
    for c in extra:
        sel.append({**sel[0], "recording_id": c["id"], "source": c["source"], "species": c["species"],
                    "unit": c["account"], "part": "train", "priority": 9000 + len(sel), **(row or {})})
    if edit:
        edit(sel, cands)
    bad = zeros(cands, proj, res, sel, matches)
    assert bad[key], (key, {k: v for k, v in bad.items() if v})
    with pytest.raises(AssertionError):
        be.check(sel, cands, proj, {**NO_MATCHES, **(matches or {})}, res["threshold"], res["links"])
    again = run(cands, proj, matches)
    assert not {c["id"] for c in extra} & {r["recording_id"] for r in again["selection"]}
    be.check(again["selection"], cands, proj, {**NO_MATCHES, **(matches or {})}, again["threshold"], again["links"])
    return bad


def test_check_refuses_a_held_recordist_s_file():
    planted([cand("INAT9001_1", "inat:kh", names=["Klaus Hartmann", "", ""], **far(5000))], "rule_a")
    planted([cand("INAT9002_1", "inat:x", names=["Zoe Hartmann", "", ""], **far(5001))], "rule_a")


def test_check_refuses_a_copy_of_a_held_recording():
    planted([cand("INAT9001_1", "inat:x", **far(5000))], "rule_b", {"held": [("INAT9001_1", "XC1", 0.3)]})
    planted([cand("INAT9002_1", "inat:x", fp="too_short", **far(5001))], "rule_b")      # never screened


def test_check_refuses_a_file_from_a_held_outing_and_the_rest_of_its_account():
    bad = planted([cand("INAT9001_1", "inat:x", date="2001-01-01", lat=-30.01, lon=100.0),
                   cand("INAT9001_2", "inat:x", **far(5000))], "rule_c")
    assert bad["rule_c"] == ["INAT9001_1"] and bad["account_out"] == ["INAT9001_1", "INAT9001_2"]


def test_check_refuses_a_file_with_no_place():
    planted([cand("INAT9001_1", "inat:x", lat="", lon="", date="2015-05-05")], "rule_d")


def test_check_refuses_the_account_of_a_confirmed_copy():
    extra = [cand("INAT9001_1", "inat:x", date="2001-01-02", **{k: v for k, v in far(5000).items() if k != "date"}),
             cand("INAT9001_2", "inat:x", **far(5001))]
    bad = planted(extra, "account_out", {"held": [("INAT9001_1", "XC1", 0.3)]})
    assert "INAT9001_2" in bad["account_out"]


def test_check_refuses_val_test_dropped_and_existing_ids():
    for rid, key in (("XC1", "held_or_dropped_id"), ("XC2", "held_or_dropped_id"), ("XC77", "held_or_dropped_id"),
                     ("XC50", "id_already_in_a_set")):
        cands, proj, res = clean_case()
        cands = cands + [cand(rid, "xc:someone", be.XC, names=["Some One"], **far(5000))]
        sel = res["selection"] + [{**res["selection"][0], "recording_id": rid, "source": be.XC, "part": "train",
                                   "unit": "xc:someone"}]
        assert zeros(cands, proj, res, sel)[key] == [rid]
        with pytest.raises(AssertionError):
            be.check(sel, cands, proj, NO_MATCHES, res["threshold"], res["links"])


def test_check_refuses_a_dev_recording_that_shares_a_unit_with_training():
    cands, proj, res = clean_case()
    sel = [dict(r) for r in res["selection"]]
    dev = next(r for r in sel if r["part"] == "dev")
    trn = next(r for r in sel if r["part"] == "train")
    dev["unit"] = trn["unit"]                                       # the same unit on both sides
    assert zeros(cands, proj, res, sel)["dev_shares_a_unit_with_training"] == [dev["recording_id"]]
    sel = [dict(r) for r in res["selection"]]
    twin = next(r for r in sel if r["part"] == "dev")
    other = next(r for r in sel if r["unit"] == twin["unit"] and r["recording_id"] != twin["recording_id"])
    other["part"] = "train"                                         # one account in both parts
    bad = zeros(cands, proj, res, sel)
    assert bad["dev_account_in_both_parts"] == [twin["recording_id"]]
    sel = [dict(r) for r in res["selection"]]
    next(r for r in sel if r["part"] == "dev")["unit"] = "Train Person"     # a fold-1 train recordist
    assert zeros(cands, proj, res, sel)["dev_shares_a_unit_with_training"]
    with pytest.raises(AssertionError):
        be.check(sel, cands, proj, NO_MATCHES, res["threshold"], res["links"])


def test_check_refuses_a_dev_recording_linked_to_training():
    cands, proj, res = clean_case()
    dev = next(r for r in res["selection"] if r["part"] == "dev")
    trn = next(r for r in res["selection"] if r["part"] == "train")
    by_id = {c["id"]: c for c in cands}
    links = be.Links()
    links.join(by_id[dev["recording_id"]]["account"], by_id[trn["recording_id"]]["account"], "shared outing")
    bad = be.violations(res["selection"], cands, proj, NO_MATCHES, res["threshold"], links)
    assert dev["recording_id"] in bad["dev_linked_to_training"]
    by_id[dev["recording_id"]]["persons"] = ["Train Person"]         # the name of a training recordist
    assert dev["recording_id"] in zeros(cands, proj, res)["dev_linked_to_training"]


def test_check_refuses_a_dev_recording_that_shares_an_outing_or_a_file_with_training():
    cands, proj, res = clean_case()
    by_id = {c["id"]: c for c in cands}
    dev = by_id[next(r["recording_id"] for r in res["selection"] if r["part"] == "dev")]
    trn = by_id[next(r["recording_id"] for r in res["selection"] if r["part"] == "train")]
    trn.update(day=dev["day"], place=(dev["place"][0] + 0.01, dev["place"][1]))
    assert zeros(cands, proj, res)["dev_shares_an_outing_or_file_with_training"] == [dev["id"]]
    cands, proj, res = clean_case()
    by_id = {c["id"]: c for c in cands}
    dev = by_id[next(r["recording_id"] for r in res["selection"] if r["part"] == "dev")]
    trn = by_id[next(r["recording_id"] for r in res["selection"] if r["part"] == "train")]
    dev["sha256"] = trn["sha256"] = "same"
    assert zeros(cands, proj, res)["dev_shares_an_outing_or_file_with_training"] == [dev["id"]]


def test_check_refuses_a_dev_recording_with_a_fingerprint_match_in_training():
    cands, proj, res = clean_case()
    dev = [r["recording_id"] for r in res["selection"] if r["part"] == "dev"]
    trn = [r["recording_id"] for r in res["selection"] if r["part"] == "train"]
    bad = zeros(cands, proj, res, matches={"new": [(trn[0], dev[0], 0.2), (dev[1], dev[2], 0.9), (trn[1], dev[3], 0.01)]})
    assert bad["dev_fingerprint_match_with_training"] == [dev[0]]
    bad = zeros(cands, proj, res, matches={"train": [(dev[4], "XC50", 0.2)]})          # against fold-1 train
    assert bad["dev_fingerprint_match_with_training"] == [dev[4]]
    with pytest.raises(AssertionError):
        be.check(res["selection"], cands, proj, {**NO_MATCHES, "new": [(trn[0], dev[0], 0.2)]}, res["threshold"],
                 res["links"])


def test_check_refuses_a_unit_that_breaks_the_trainer_s_contract():
    proj = project([held("XC1", "Klaus Hartmann", date="2001-01-01", lat=-30.0, lon=100.0)],
                   [train("XC50", "Train Person")])
    cands = many(40, files=2) + [cand("INAT9001_1", "inat:tp", names=["Train Person", "", ""],
                                      persons=["Train Person"], **far(5000)),
                                 cand("INAT9002_1", "inat:k", known="Train Person (train)", **far(5001))]
    res = run(cands, proj)
    units = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert units["INAT9001_1"] == units["INAT9002_1"] == "Train Person"

    def broken(rid, unit):
        sel = [dict(r) for r in res["selection"]]
        next(r for r in sel if r["recording_id"] == rid)["unit"] = unit
        bad = be.violations(sel, cands, proj, NO_MATCHES, res["threshold"], res["links"])
        with pytest.raises(AssertionError):
            be.check(sel, cands, proj, NO_MATCHES, res["threshold"], res["links"])
        return bad
    assert broken("INAT0_0", "Klaus  HARTMANN")["unit_is_a_held_name"] == ["INAT0_0"]      # the same name key
    assert broken("INAT9001_1", "inat:tp")["unit_is_not_the_existing_person"] == ["INAT9001_1"]
    assert broken("INAT9002_1", "train person")["unit_is_not_the_existing_person"] == ["INAT9002_1"]
    assert broken("INAT1_0", "inat:someone_else")["unit_of_an_account_differs"] == ["INAT1_0", "INAT1_1"]


def test_check_refuses_rows_the_other_rules_remove():
    planted([cand("INAT9001_1", "inat:x", sample_rate=22050.0, **far(5000))], "other_rule")
    planted([cand("INAT9002_1", "inat:x", licence="cc-by-nc-nd", **far(5000))], "other_rule")
    planted([cand("INAT9003_1", "inat:x", flags=frozenset({be.ALTERED_FLAG}), **far(5000))], "other_rule")
    planted([cand("BA9004", "ba:none/BA9004", be.BA, no_person=True, **far(5000))], "other_rule")
    planted([cand("INAT9005_1", "inat:x", **far(5000))], "other_rule", {"train": [("INAT9005_1", "XC50", 0.4)]})


# ---------------------------------------------------------------- reading the inputs

def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


RECORD_COLUMNS = ["recording_id", "species", "genus", "family", "temperature_c", "recordist", "date", "lat", "lon",
                  "country", "duration_s", "eligible"]
ECO_COLUMNS = ["recording_id", "species", "genus", "temperature_c", "recordist", "date", "lat", "lon", "duration_s",
               "eco_part", "file_name", "air_c", "substrate_c"]


def project_files(tmp_path):
    records = [
        {"recording_id": "XC1", "species": SP, "recordist": "Val Person", "date": "2024-07-01", "lat": "48", "lon": "2",
         "country": "FR", "duration_s": "90", "eligible": "True", "temperature_c": "21.5"},
        {"recording_id": "XC2", "species": SP, "recordist": "Test Poveda", "date": "2024-07-02", "lat": "", "lon": "",
         "country": "ES", "duration_s": "30", "eligible": "True", "temperature_c": "22.5"},
        {"recording_id": "XC3", "species": SP, "recordist": "Trainer One", "date": "2020-05-05", "lat": "10",
         "lon": "10", "country": "DE", "duration_s": "30", "eligible": "True", "temperature_c": "19"},
        {"recording_id": "XC4", "species": SP, "recordist": "trainer one", "date": "2020-05-06", "lat": "10",
         "lon": "10", "country": "DE", "duration_s": "30", "eligible": "True", "temperature_c": "19"},
        {"recording_id": "XC5", "species": SP, "recordist": "Dropped One", "date": "2020-05-06", "lat": "10",
         "lon": "10", "country": "DE", "duration_s": "30", "eligible": "True", "temperature_c": "19"},
        {"recording_id": "XC6", "species": SP, "recordist": "A. Poveda, B. Other", "date": "2020-05-06", "lat": "",
         "lon": "", "country": "DE", "duration_s": "30", "eligible": "False", "temperature_c": ""},
        {"recording_id": "XC7", "species": SP, "recordist": "Val Person, Extra Body", "date": "2020-05-07",
         "lat": "", "lon": "", "country": "IT", "duration_s": "30", "eligible": "True", "temperature_c": "19"},
        {"recording_id": "XC8", "species": SP, "recordist": "VAL PERSON", "date": "2020-05-08", "lat": "",
         "lon": "", "country": "IT", "duration_s": "30", "eligible": "False", "temperature_c": ""}]
    for r in records:
        r["genus"], r["family"] = r["species"].split()[0], "Gryllidae"
    write(tmp_path / "records.csv", RECORD_COLUMNS, records)
    write(tmp_path / "split.csv", ["recording_id", "split", "drop_reason"],
          [{"recording_id": "XC1", "split": "val"}, {"recording_id": "XC2", "split": "test"},
           {"recording_id": "XC3", "split": "train"}, {"recording_id": "XC4", "split": "train"},
           {"recording_id": "XC5", "split": "dropped", "drop_reason": "x"},
           {"recording_id": "XC7", "split": "dropped", "drop_reason": "x"}])
    write(tmp_path / "eco.csv", ECO_COLUMNS, [
        {"recording_id": "ECO1", "species": SP, "genus": "Gryllus", "recordist": "Eco Tester", "date": "2022-07-01",
         "duration_s": "17", "eco_part": "test", "file_name": "e1.wav", "air_c": "18.5", "temperature_c": "18.5"},
        {"recording_id": "ECO2", "species": SP, "genus": "Gryllus", "recordist": "Eco Trainer", "date": "2022-07-02",
         "duration_s": "17", "eco_part": "train", "file_name": "e2.wav", "air_c": "20", "temperature_c": "20"}])
    with open(tmp_path / "eco_meta.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["recording_id", "country_code", "air_temperature"])
        w.writeheader()
        w.writerows([{"recording_id": "1", "country_code": "FR", "air_temperature": "18.5"},
                     {"recording_id": "2", "country_code": "ES", "air_temperature": "20"}])
    return be.load_project(tmp_path / "records.csv", tmp_path / "split.csv", tmp_path / "eco.csv",
                           tmp_path / "eco_meta.csv")


def test_load_project_keeps_no_temperature_of_a_held_row(tmp_path):
    proj = project_files(tmp_path)
    by = {h["id"]: h for h in proj["held"]}
    assert set(by) == {"XC1", "XC2", "ECO1"}
    for h in proj["held"]:
        assert not [k for k in h if "temp" in k or k in ("air_c", "substrate_c")]
        assert "21.5" not in map(str, h.values()) and "18.5" not in map(str, h.values())
    assert by["XC1"]["long"] and not by["XC2"]["long"] and by["XC2"]["place"] is None
    assert by["XC2"]["unit"] == "Poveda" and by["ECO1"]["country"] == "FR" and by["ECO1"]["set"] == "eco_test"
    # a held person is every name of their group: the joint credit and the other spelling carry no held row
    assert proj["held_names"] == {"Val Person", "Test Poveda", "A. Poveda, B. Other", "Eco Tester",
                                  "Val Person, Extra Body", "VAL PERSON"}
    assert proj["held_countries"] == {
        "Val Person": ["FR"], "Val Person, Extra Body": ["FR"], "VAL PERSON": ["FR"], "Test Poveda": ["ES"],
        "A. Poveda, B. Other": ["ES"], "Eco Tester": ["FR"]}
    people = {t["id"]: t["person"] for t in proj["train"]}
    assert people == {"XC3": "Trainer One", "XC4": "Trainer One", "ECO2": "Eco Trainer"}   # create_splits' label
    assert proj["blocked"] == {"XC1": "val", "XC2": "test", "XC5": "dropped", "XC7": "dropped", "ECO1": "eco_test"}
    assert {"XC3", "ECO2"} <= proj["existing"] and proj["classes"] == [SP]


def manifest_row(rid, **kw):
    r = {c: "" for c in fc.COMMON_COLUMNS}
    r.update(recording_id=rid, source="inaturalist", species_mapped=SP, genus="Gryllus", recordist="someone",
             recordist_key="inat:someone", date="2024-07-01", lat="48.0", lon="2.0", country="FR", licence="cc-by",
             rights_holder="someone", source_record_url=f"https://example.org/{rid}", status="pending",
             media_url=f"https://example.org/{rid}.wav")
    r.update(kw)
    return r


def test_a_listing_with_its_state_reads_like_the_manifest(tmp_path):
    cols = fc.COMMON_COLUMNS + ["inat_login", "inat_user_name", "obscured"]
    rows = [manifest_row("INAT1_1", inat_login="someone"), manifest_row("INAT2_1", inat_login="someone"),
            manifest_row("INAT3_1", status="held_recordist"), manifest_row("INAT4_1", species_mapped="")]
    write(tmp_path / "listing.csv", cols, rows)
    (tmp_path / "state.jsonl").write_text(json.dumps(
        {"recording_id": "INAT1_1", "file_name": "INAT1_1.m4a", "bytes": 1234, "sha256": "ab", "format": "mov,mp4",
         "codec": "aac", "sample_rate": 48000, "channels": 1, "bitrate": 64000, "duration_s": 12.5,
         "status": "ok"}) + "\n")
    got = be.inat_candidates(be.load_manifest(tmp_path / "listing.csv", tmp_path / "state.jsonl"))
    by = {c["id"]: c for c in got}
    assert set(by) == {"INAT1_1", "INAT2_1", "INAT3_1"}                      # the row off the class list is no candidate
    assert by["INAT1_1"]["status"] == "ok" and by["INAT1_1"]["bytes"] == "1234" and not by["INAT1_1"]["lossless"]
    assert by["INAT1_1"]["sample_rate"] == 48000.0 and by["INAT1_1"]["duration_s"] == 12.5
    assert by["INAT2_1"]["status"] == "pending" and by["INAT3_1"]["status"] == "held_recordist"
    write(tmp_path / "bad.csv", ["recording_id", "status"], [{"recording_id": "x"}])
    with pytest.raises(SystemExit):
        be.load_manifest(tmp_path / "bad.csv")


def test_rows_without_a_person_are_not_one_account(tmp_path):
    cols = fc.COMMON_COLUMNS + ["author"]
    rows = [manifest_row(f"BA{i}", source="bioacoustica", recordist=who, recordist_key=key, status="ok",
                         sample_rate="44100", duration_s="30", codec="pcm_s16le", file_name=f"BA{i}.wav")
            for i, (who, key) in enumerate([("", ""), ("Natural History Museum", "natural_history_museum"),
                                            ("Natural History Museum", "natural_history_museum"),
                                            ("D. R. Rolfe", "rolfe_d")])]
    write(tmp_path / "ba.csv", cols, rows)
    got = be.ba_candidates(be.load_manifest(tmp_path / "ba.csv"))
    assert [c["account"] for c in got] == ["ba:none/BA0", "ba:none/BA1", "ba:none/BA2", "ba:rolfe_d"]
    assert [c["no_person"] for c in got] == [True, True, True, False]
    for c in got:
        c["fp"] = "ok"
    got[1].update(day=be.day("2024-07-01"), place=None, country="FR")          # an outing hit by country
    got[2].update(sha256="aa", bytes="5", day=None)
    got[3].update(sha256="aa", bytes="5", day=None)                              # the same file under a person
    res = run(got, project([held("XC1", lat="", lon="")]))
    assert rule_of(res, "BA1") == "no_person" and "c_outing" in res["hits"]["BA1"]
    assert rule_of(res, "BA2") == "no_person" and "account_c_outing" not in res["hits"]["BA2"]
    assert [(r["recording_id"], r["unit"]) for r in res["selection"]] == [("BA3", "ba:rolfe_d")]


def test_bioacoustica_rows_without_a_person():
    def row(recordist, author=""):
        return {"recordist": recordist, "author": author}
    assert be.no_person(row("")) and be.no_person(row("Natural History Museum, London"))
    assert be.no_person(row("Bonnet, F.R. 1995. Guide sonore des sauterelles"))
    assert not be.no_person(row("W. J. Rushmore")) and not be.no_person(row("Fer Willemse"))


def test_an_xeno_canto_recording_counts_only_when_all_its_windows_are_stored(tmp_path):
    (tmp_path / "spectrograms").mkdir()
    np.save(tmp_path / "spectrograms" / "spec_00000.npy", np.zeros((1, 2, 2), dtype=np.float16))
    write(tmp_path / "decoded.csv", ["recording_id", "shard", "native_sr", "n_samples_44k"],
          [{"recording_id": "XC1", "shard": 0, "native_sr": 48000, "n_samples_44k": 3 * pd.WINDOW + 5},
           {"recording_id": "XC2", "shard": 0, "native_sr": 32000, "n_samples_44k": 2 * pd.WINDOW},
           {"recording_id": "XC3", "shard": 1, "native_sr": 48000, "n_samples_44k": pd.WINDOW},
           {"recording_id": "XC4", "shard": 0, "native_sr": 48000, "n_samples_44k": 100 * pd.WINDOW}])
    clips = [{"recording_id": "XC1", "shard": 0, "index": i, "start_s": 5 * i} for i in range(3)]
    clips += [{"recording_id": "XC2", "shard": 0, "index": 3, "start_s": 0}]              # one of two windows
    clips += [{"recording_id": "XC3", "shard": 1, "index": 0, "start_s": 0}]              # its shard is not there
    clips += [{"recording_id": "XC4", "shard": 0, "index": 4 + i, "start_s": 5 * i} for i in range(12)]
    write(tmp_path / "clips.csv", ["recording_id", "shard", "index", "start_s"], clips)
    done, kept, rate = be.xc_complete(tmp_path)
    assert done == {"XC1", "XC4"} and {c["recording_id"] for c in kept} == {"XC1", "XC4"} and rate["XC2"] == 32000
    rows = [{"recording_id": i, "species": SP, "recordist": "Ann Bee", "date": "2020-01-01", "lat": "1", "lon": "2",
             "country": "NL", "license": "http://creativecommons.org/licenses/by-sa/4.0/",
             "audio_format": "audio/vnd.wave", "duration_s": "20"} for i in ("XC1", "XC2")]
    got = {c["id"]: c for c in be.xc_candidates(rows, done, rate)}
    assert got["XC1"]["status"] == "ok" and got["XC2"]["status"] == "pending"
    assert got["XC1"]["licence"] == "cc-by-sa" and got["XC1"]["account"] == "xc:annbee" and got["XC1"]["lossless"]
    assert got["XC2"]["sample_rate"] == 32000


# ---------------------------------------------------------------- fingerprint stores, end to end

def song(seed, seconds=20):
    rng = np.random.default_rng(seed)
    n = int(seconds * pd.SR)
    t = np.arange(n) / pd.SR
    x = 0.01 * rng.standard_normal(n)
    at = 0.3 * rng.random()
    while at < seconds - 0.3:
        dur = 0.08 + 0.1 * rng.random()
        i0, i1 = int(at * pd.SR), int((at + dur) * pd.SR)
        x[i0:i1] += 0.3 * np.sin(2 * np.pi * 4000 * (1 + 0.1 * rng.standard_normal()) * t[i0:i1])
        at += 0.3 * (0.5 + rng.random())
    return x.astype(np.float32)


SPEC = pd.Spec(fp.SPEC_W, fp.SPEC_H)


def power(audio):
    return fp.band_power(fp.spec_windows(np.asarray(audio, dtype=np.float32), SPEC), fp.LAYOUT)


def store(path, items):
    s = fp.Store(path)
    for key, p, size in items:
        s.add(key, p, size)
    s.close()


def test_score_stores_finds_a_copy_skips_an_account_s_own_pairs_and_reuses_its_cache(tmp_path):
    a, b, c = song(1), song(2), song(3)
    trimmed = 0.5 * a[int(2.3 * pd.SR):]
    store(tmp_path / "new", [("n1.wav", power(trimmed), 10), ("n2.wav", power(b), 10), ("n3.wav", power(b), 10),
                             ("n4.wav", power(c), 10)])
    store(tmp_path / "ref", [("R1", power(a), ""), ("R2", power(song(4)), "")])
    genus = {k: "Gryllus" for k in ("n1.wav", "n2.wav", "n3.wav", "n4.wav", "R1", "R2")}
    rows = be.score_stores(tmp_path / "new", tmp_path / "ref", set(genus), set(genus), genus, genus, workers=1,
                           cache=tmp_path / "m.csv")
    assert [(q, r) for q, r, s, lag in rows] == [("n1.wav", "R1")] and rows[0][2] > 0.5
    again = be.score_stores(tmp_path / "new", tmp_path / "ref", set(genus), set(genus), genus, genus, workers=1,
                            cache=tmp_path / "m.csv")
    assert again == rows
    group = {"n1.wav": "u1", "n2.wav": "u2", "n3.wav": "u3", "n4.wav": "u4"}
    same = be.score_stores(tmp_path / "new", tmp_path / "new", set(group), set(group), genus, genus, group, group,
                           same=True, workers=1)
    assert [(q, r) for q, r, s, lag in same] == [("n2.wav", "n3.wav")]        # once, and never a file with itself
    group["n3.wav"] = "u2"
    assert be.score_stores(tmp_path / "new", tmp_path / "new", set(group), set(group), genus, genus, group, group,
                           same=True, workers=1) == []


def test_the_whole_script_twice_gives_the_same_bytes(tmp_path, capsys, monkeypatch):
    project_files(tmp_path)
    cols = fc.COMMON_COLUMNS + ["inat_login", "inat_user_name", "obscured"]

    def row(i, login, **kw):
        d = far(i)
        return manifest_row(f"INAT{i}_1", inat_login=login, recordist_key=f"inat:{login}", file_name=f"INAT{i}_1.wav",
                            bytes="10", sha256=f"{i:064d}", format="wav", codec="pcm_s16le", sample_rate="48000",
                            duration_s="20.0", status="ok", lat=str(d["lat"]), lon=str(d["lon"]), date=d["date"],
                            **kw)
    rows = rows_inat = [row(i, f"user{i}") for i in range(1, 10)]
    rows[8].update(country="ES", date="2024-07-04")                            # 2 days from XC2, which has no place
    rows[1]["inat_user_name"] = "Val Person"                                   # rule a
    rows[2].update(lat="48.01", lon="2.0", date="2024-07-01")                  # rule c against XC1
    rows[3].update(lat="", lon="")                                             # rule d
    rows[4].update(date="2024-07-02")                                          # a day from XC1: a confirmed copy
    write(tmp_path / "inat.csv", cols, rows)
    ba_cols = fc.COMMON_COLUMNS + ["author", "temperature_start", "temperature_end", "temperature_unit", "light",
                                   "substrate_cage", "temperature_where"]
    def tape(rid, who="J. Smith", key="smith_j", **kw):
        return manifest_row(rid, source="bioacoustica", recordist=who, recordist_key=key, author=who,
                            file_name=f"{rid}.wav", bytes="10", codec="pcm_s16le", sample_rate="44100",
                            duration_s="90", status="ok", lat="", lon="", country="GB", **kw)
    write(tmp_path / "ba.csv", ba_cols, [
        {**tape("BA1", date="1979-07-23"), "temperature_start": "27", "temperature_end": "29",
         "temperature_unit": "°C", "light": "75W bench lamp", "substrate_cage": "Small recording cage"},
        tape("BA2", "A. Jones", "jones_a", date="2024-07-02"),                 # a day from XC1
        tape("BA3", date="1979-07-25"), tape("BA4", date="1979-07-26")])
    # the spans that train: BA1 from the start of the tape, BA2 and BA3 from further in, BA4 not on record
    write(tmp_path / "bashards" / "spans.csv", ["recording_id", "span_start_s"],
          [{"recording_id": "BA1", "span_start_s": "0"}, {"recording_id": "BA2", "span_start_s": "20"},
           {"recording_id": "BA3", "span_start_s": "35"}])
    write(tmp_path / "xc.csv", ["recording_id", "species", "recordist", "date", "lat", "lon", "country", "license",
                                "audio_format", "duration_s"],
          [{"recording_id": "XC900", "species": SP, "recordist": "Not Yet Here", "date": "2015-03-03", "lat": "-20",
            "lon": "30", "country": "ZA", "license": "http://creativecommons.org/licenses/by-sa/4.0/",
            "audio_format": "audio/vnd.wave", "duration_s": "20"}])                  # still to be prepared
    held_audio, train_audio = song(11), song(12)
    root = tmp_path / "fp"
    store(root / "held_xc", [("XC1", power(held_audio), ""), ("XC2", power(song(13)), "")])
    store(root / "eco_test", [("e1.wav", power(song(14)), 5)])
    store(root / "xc_train", [("XC3", power(train_audio), ""), ("XC4", power(song(15)), "")])
    store(root / "eco_train", [("ECO2", power(song(16)), "")])
    new = [(f"INAT{i}_1.wav", power(song(100 + i)), 10) for i in range(1, 10)]
    new[4] = ("INAT5_1.wav", power(held_audio[int(1.7 * pd.SR):]), 10)         # rule b: a trimmed copy of XC1
    new[5] = ("INAT6_1.wav", power(0.7 * train_audio), 10)                     # a copy of training XC3
    store(root / "new_inat", new)
    store(root / "new_bioacoustica", [(f"BA{i}.wav", power(song(200 + i)), 10) for i in range(1, 5)])
    # BA2's span is a copy of the held XC1, which the first 60 s of the tape do not show; BA3's span has
    # no fingerprint yet
    store(root / be.SPAN_STORE, [("BA2@20", power(0.8 * held_audio[int(0.9 * pd.SR):]), "")])
    wide = tmp_path / "wide.json"                                              # r so low that E is above 1
    wide.write_text(json.dumps({"halving_rule": [{**GATE["halving_rule"][0], "threshold": fp.THRESHOLD, "r": 0.4}]}))
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"halving_rule": [{**GATE["halving_rule"][0], "threshold": fp.THRESHOLD}]
                                + GATE["halving_rule"][1:]}))
    low = tmp_path / "low.json"
    low.write_text(json.dumps(GATE))                                           # under what the pairs were scored at

    def go(out, gate=gate, *more):
        be.main(["--inat", str(tmp_path / "inat.csv"), "--bioacoustica", str(tmp_path / "ba.csv"),
                 "--xc", str(tmp_path / "xc.csv"), "--xc-dir", str(tmp_path / "xcdir"),
                 "--inat-audio", str(tmp_path / "none"), "--bioacoustica-audio", str(tmp_path / "none"),
                 "--bioacoustica-shards", str(tmp_path / "bashards"),
                 "--records", str(tmp_path / "records.csv"), "--split", str(tmp_path / "split.csv"),
                 "--eco-records", str(tmp_path / "eco.csv"), "--eco-meta", str(tmp_path / "eco_meta.csv"),
                 "--fp-root", str(root), "--gate", str(gate), "--work", str(tmp_path / "work"),
                 "--out", str(tmp_path / out), "--workers", "1", "--drop-ids", str(tmp_path / "no_list.txt"), *more])
        return {n: (tmp_path / out / n).read_bytes() for n in ("selection.csv", "removed.csv", "leak_report.json")}
    first, second = go("out1"), go("out2")
    assert be.TWO_HITS == "recordings"
    with pytest.raises(SystemExit):
        go("out3", low)
    assert not (tmp_path / "out3").exists()
    assert first == second
    removed = {r["recording_id"]: r["rule"] for r in csv.DictReader((tmp_path / "out1" / "removed.csv").open())}
    assert removed == {"INAT2_1": "a_name", "INAT3_1": "c_outing", "INAT4_1": "d_no_place",
                       "INAT5_1": "b_fingerprint", "INAT6_1": "copy_of_train",
                       "BA2": "b_fingerprint",          # only its span shows the copy
                       "BA3": "no_fingerprint",         # its span has no fingerprint
                       "BA4": "no_fingerprint",         # no span on record: what would train is not known
                       "XC900": "not_downloaded"}
    sel = list(csv.DictReader((tmp_path / "out1" / "selection.csv").open()))
    assert list(sel[0]) == be.SELECTION_COLUMNS
    assert {r["recording_id"] for r in sel} == {"INAT1_1", "INAT7_1", "INAT8_1", "INAT9_1", "BA1"}
    report = json.loads(first["leak_report.json"])
    cover = report["fingerprint_coverage"]
    assert cover["bioacoustica_tapes_whose_span_does_not_start_the_tape"] == 2
    assert cover["of_those_fingerprinted_on_the_span"] == 1 and cover["bioacoustica_tapes_with_no_span_on_record"] == 1
    assert [p["recording_id"] for p in cover["pairs_only_the_span_fingerprint_found"]["against_held"]] == ["BA2"]
    assert set(cover["stretch_of_audio_per_source"]) == set(be.SOURCES)
    assert not report["fingerprint"]["widened_rule_c_against_every_held_recording"]
    assert report["fingerprint"]["ceiling_looks_at"] == [be.INAT, be.BA]            # xeno-canto is not all here
    assert report["fingerprint"]["class_species_rows_still_to_arrive"][be.XC] == 1
    # a rerun that freezes the first selection and has nothing new writes the same rows
    frozen = go("out4", gate, "--freeze", str(tmp_path / "out1" / "selection.csv"),
                "--freeze-removed", str(tmp_path / "out1" / "removed.csv"))
    assert frozen["selection.csv"] == first["selection.csv"] and frozen["removed.csv"] == first["removed.csv"]
    freeze = json.loads(frozen["leak_report.json"])["freeze"]
    assert freeze["frozen_rows"] == 5
    # all but the file still to arrive and the two with no fingerprint yet, which are screened afresh
    assert freeze["removed_rows_written_back"] == len(removed) - 3 == 6
    # ... at the threshold of the frozen run, which is the default or the one named
    assert freeze["threshold_kept_from_the_frozen_run"] == be.FROZEN_THRESHOLD
    assert json.loads(frozen["leak_report.json"])["fingerprint"]["threshold_kept_from_the_frozen_run"] is True
    assert report["fingerprint"]["threshold_kept_from_the_frozen_run"] is False
    assert report["freeze"]["threshold_kept_from_the_frozen_run"] is None
    with pytest.raises(SystemExit, match="0.09 is not a step"):
        go("out6", gate, "--freeze", str(tmp_path / "out1" / "selection.csv"),
           "--freeze-removed", str(tmp_path / "out1" / "removed.csv"), "--freeze-threshold", "0.09")
    named = go("out7", gate, "--freeze", str(tmp_path / "out1" / "selection.csv"),
               "--freeze-removed", str(tmp_path / "out1" / "removed.csv"), "--freeze-threshold", "0.1")
    assert json.loads(named["leak_report.json"])["fingerprint"]["threshold"] == 0.1
    assert named["selection.csv"] == first["selection.csv"]
    # with r this low E is above 1: rule c in its widened form runs against every held recording
    widened = go("out5", wide)
    doc = json.loads(widened["leak_report.json"])
    assert doc["fingerprint"]["widened_rule_c_against_every_held_recording"]
    assert doc["fingerprint"]["E_expected_missed_copies"] > 1
    gone = {r["recording_id"]: r["rule"] for r in csv.DictReader((tmp_path / "out5" / "removed.csv").open())}
    assert gone["INAT9_1"] == "c_outing" and set(gone) == set(removed) | {"INAT9_1"}
    ba = next(r for r in sel if r["source"] == be.BA)
    assert (ba["temp_mean_c"], ba["lamp_lit"], ba["caged"], ba["unit"], ba["lossless"]) == ("28", "1", "1", "ba:smith_j", "1")
    doc = json.loads((tmp_path / "out1" / "leak_report.json").read_text())
    assert set(doc["must_be_zero"].values()) == {0}
    assert doc["sources"][be.BA]["removed_by_first_rule"] == {"no_fingerprint": 2, "b_fingerprint": 1}
    assert doc["sources"][be.INAT]["removed_by_first_rule"] == {
        "a_name": 1, "d_no_place": 1, "c_outing": 1, "b_fingerprint": 1, "copy_of_train": 1}
    text = (tmp_path / "out1" / "leak_report.json").read_text() + (tmp_path / "out1" / "selection.csv").read_text() \
        + (tmp_path / "out1" / "removed.csv").read_text()
    for held_id in ("XC1", "XC2", "ECO1"):                                          # no held id in experiments/
        assert not __import__("re").search(rf"\b{held_id}\b", text)
    assert "21.5" not in text and "18.5" not in text                                # and no held temperature
    detail = (tmp_path / "work" / "held_pairs.csv").read_text()                     # the pair itself is kept here
    assert "INAT5_1" in detail and "XC1" in detail
    pair = ("--freeze", str(tmp_path / "out1" / "selection.csv"), "--freeze-removed", str(tmp_path / "out1" / "removed.csv"))
    assert report["listed_by_hand"] == {"file": str(tmp_path / "no_list.txt"), "sha256": "", "ids_listed": 0,
                                        "rows_removed": 0, "of_those_by_no_other_rule": 0,
                                        "ids_not_among_the_candidates": 0}
    # ---- a hand list: its ids are removed, whatever the rules say
    hand = tmp_path / "hand.txt"
    hand.write_text("# found by hand\nINAT7_1\n\nINAT2_1  # removed by its name as well\nXC424242\n")
    listed = go("out8", gate, "--drop-ids", str(hand))
    rows = {r["recording_id"]: r for r in csv.DictReader((tmp_path / "out8" / "removed.csv").open())}
    assert (rows["INAT7_1"]["rule"], rows["INAT2_1"]["rule"], rows["INAT2_1"]["all_rules"]) == (
        "listed_by_hand", "a_name", "a_name;listed_by_hand")
    assert b"INAT7_1" not in listed["selection.csv"] and b"INAT8_1" in listed["selection.csv"]
    assert json.loads(listed["leak_report.json"])["listed_by_hand"] == {
        "file": str(hand), "sha256": __import__("hashlib").sha256(hand.read_bytes()).hexdigest(), "ids_listed": 3,
        "rows_removed": 2, "of_those_by_no_other_rule": 1, "ids_not_among_the_candidates": 1}
    with pytest.raises(SystemExit) as refused:                                  # a frozen row is not removed by hand
        go("out9", gate, *pair, "--drop-ids", str(hand))
    assert f"1 ids of {hand} are frozen selected rows: ['INAT7_1']" == str(refused.value)   # said before any work
    assert not (tmp_path / "out9").exists()
    both = go("out15", wide, "--drop-ids", str(hand))                           # the list holds in the widened pass too
    assert b"INAT7_1" not in both["selection.csv"] and b"INAT9_1" not in both["selection.csv"]
    assert be.parse([]).drop_ids == be.DROP == be.OUT / "drop_ids.txt"
    # ---- a freeze file with no rows stops the run
    (tmp_path / "empty.csv").write_text(",".join(be.SELECTION_COLUMNS) + "\n")
    with pytest.raises(SystemExit, match="has no rows"):
        go("out10", gate, "--freeze", str(tmp_path / "empty.csv"), "--freeze-removed", pair[3])
    assert not (tmp_path / "out10").exists()
    # ---- the checks get the frozen rows and the removed ones: a frozen selection with a row that the
    # frozen run's own evidence speaks against stops the run, and nothing is written
    seen_by_check = []
    real = be.check
    monkeypatch.setattr(be, "check", lambda *a, **k: (seen_by_check.append(a), real(*a, **k))[1])
    bad_row = {**sel[0], "recording_id": "INAT5_1", "unit": "inat:user5", "priority": "9"}     # the copy of held XC1
    write(tmp_path / "bad_selection.csv", be.SELECTION_COLUMNS, sel + [bad_row])
    write(tmp_path / "bad_removed.csv", be.REMOVED_COLUMNS,
          [r for r in csv.DictReader((tmp_path / "out1" / "removed.csv").open()) if r["recording_id"] != "INAT5_1"])
    with pytest.raises(AssertionError, match="rule_b"):
        go("out11", gate, "--freeze", str(tmp_path / "bad_selection.csv"), "--freeze-removed", str(tmp_path / "bad_removed.csv"))
    assert not (tmp_path / "out11").exists()
    args = seen_by_check[-1]
    assert set(args[7]) == {r["recording_id"] for r in sel} | {"INAT5_1"}          # frozen
    assert set(args[8]) == set(removed) - {"INAT5_1", "BA3", "BA4", "XC900"} and args[9] == set()   # gone, hand list
    # ---- the widened rule c on a frozen selection: the second pass is frozen too, at the frozen threshold,
    # with the removed rows of the frozen run. The pair of the widened run goes through unchanged
    steps = tmp_path / "steps.json"
    steps.write_text(json.dumps({"halving_rule": [{**GATE["halving_rule"][0], "threshold": fp.THRESHOLD, "r": 0.4},
                                                  {**GATE["halving_rule"][1], "r": 0.4}]}))
    marked = [dict(r, all_rules="low_rate;" + r["all_rules"], rule="low_rate") if r["recording_id"] == "INAT4_1" else r
              for r in csv.DictReader((tmp_path / "out5" / "removed.csv").open())]
    write(tmp_path / "wide_removed.csv", be.REMOVED_COLUMNS, marked)              # a row only that file can hold
    again = go("out12", steps, "--freeze", str(tmp_path / "out5" / "selection.csv"),
               "--freeze-removed", str(tmp_path / "wide_removed.csv"), "--freeze-threshold", "0.1")
    doc = json.loads(again["leak_report.json"])
    assert doc["fingerprint"]["widened_rule_c_against_every_held_recording"] and doc["fingerprint"]["threshold"] == 0.1
    assert again["selection.csv"] == widened["selection.csv"]
    assert {r["recording_id"]: r["rule"] for r in csv.DictReader((tmp_path / "out12" / "removed.csv").open())}["INAT4_1"] == "low_rate"
    # the pair of the run that was not widened holds a row the widened rule c hits: it stays, and the checks stop the run
    with pytest.raises(AssertionError) as stop:
        go("out13", wide, *pair)
    assert "rule_c" in str(stop.value) and "frozen_row_changed" not in str(stop.value)
    # ---- a late file that brings evidence against a frozen account: written, and the run ends with code 3
    capsys.readouterr()
    late = {**row(10, "user1"), "date": "2024-07-02"}                             # a day from XC1, and a copy of it
    write(tmp_path / "inat.csv", cols, rows_inat + [late])
    store(root / "new_inat", [("INAT10_1.wav", power(0.6 * held_audio[int(0.4 * pd.SR):]), 10)])
    with pytest.raises(SystemExit) as held_up:
        go("out14", gate, *pair)
    assert held_up.value.code == be.HOLD_EXIT == 3
    said = capsys.readouterr().out
    assert "exit code 3" in said and "frozen_accounts_with_evidence_from_new_files" in said
    assert "new_files_removed_as_new_row_held_hit" in said and "links_left_out" not in said
    doc = json.loads((tmp_path / "out14" / "leak_report.json").read_text())
    assert doc["freeze"]["frozen_accounts_with_evidence_from_new_files"] == [
        {"account": "inat:user1", "rules": ["account_confirmed_copy"], "frozen_rows": 1, "new_files_removed": 1}]
    assert set(doc["must_be_zero"].values()) == {0}
    assert (tmp_path / "out14" / "selection.csv").read_bytes() == first["selection.csv"]    # the frozen rows, no more
    gone14 = {r["recording_id"]: r["all_rules"] for r in csv.DictReader((tmp_path / "out14" / "removed.csv").open())}
    assert gone14["INAT10_1"] == "b_fingerprint;new_row_held_hit"


# ---------------------------------------------------------------- the name rule: initials, other scripts

HELD_FAR = {"date": "2001-01-01", "lat": -30.0, "lon": 100.0}
OTHER = "Oecanthus pellucens"


def test_a_given_name_and_a_surname_initial_take_the_account_out_by_country():
    proj = project([held("XC1", "Marta Fischer", country="FR", **HELD_FAR),
                    held("ECO5", "Tomas Vandenberg", part="eco_test", country="ES", **HELD_FAR)])
    cands = [cand("INAT1_1", "inat:marta_fp", **far(1)), cand("INAT1_2", "inat:marta_fp", country="DE", **far(2)),
             cand("INAT2_1", "inat:tomasvini", country="ES", **far(3)),
             cand("INAT3_1", "inat:tomasv", country="DE", **far(4)),                 # no file where he recorded
             cand("INAT4_1", "inat:tomas_v7", country="", **far(5)),                 # a country is not known
             cand("INAT5_1", "inat:u5", names=["Marta F.", "", ""], **far(6)),       # the display name
             cand("INAT6_1", "inat:martae", **far(7)),                               # another given name
             cand("INAT7_1", "inat:martafernandezlopez", **far(8)),                  # another surname, in full
             cand("INAT8_1", "inat:dave_f", **far(9))]
    res = run(cands, proj)
    assert {r["recording_id"] for r in res["selection"]} == {"INAT3_1", "INAT6_1", "INAT7_1", "INAT8_1"}
    for rid in ("INAT1_1", "INAT1_2", "INAT2_1", "INAT4_1", "INAT5_1"):
        assert rule_of(res, rid) == "a_name" and res["verdict"][rid][0] == "possible"
    assert res["abbreviated"]["inat:tomasv"] == {
        "held_names": ["Tomas Vandenberg"], "out": False,
        "why": "no file in a country where the held recordist has rows"}
    assert res["abbreviated"]["inat:tomas_v7"]["why"] == "a country is not known"
    assert set(res["abbreviated"]) == {"inat:marta_fp", "inat:tomasvini", "inat:tomasv", "inat:tomas_v7", "inat:u5"}
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "INAT1_2", "unit": "inat:marta_fp",
                                  "priority": 99}]
    assert be.violations(forced, cands, proj, NO_MATCHES, res["threshold"], res["links"])["rule_a"] == ["INAT1_2"]
    with pytest.raises(AssertionError):
        be.check(forced, cands, proj, NO_MATCHES, res["threshold"], res["links"])


def test_a_given_name_and_initial_with_a_copy_of_a_project_recording_takes_the_account_out():
    proj = project([held("XC1", "Marta Fischer", country="ES", **HELD_FAR)],
                   [train("XC50", "Elodie Example", **far(50))])
    cands = [cand("INAT1_1", "inat:marta_fp", **far(1)), cand("INAT1_2", "inat:marta_fp", **far(2)),
             cand("INAT2_1", "inat:marcar", **far(3)), cand("INAT2_2", "inat:marcar", **far(4))]   # nobody held
    assert len(run(cands, proj)["selection"]) == 4                       # another country: the name alone keeps it
    copy = {"train": [("INAT1_1", "XC50", 0.09), ("INAT2_1", "XC50", 0.09)]}
    res = run(cands, proj, copy)
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT1_2") == "a_name"
    assert res["abbreviated"]["inat:marta_fp"] == {
        "held_names": ["Marta Fischer"], "out": True,
        "why": "a file of the account matches a recording of the project"}
    assert rule_of(res, "INAT2_1") == "copy_of_train" and part_of(res, "INAT2_2") == "train"
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "INAT1_2", "unit": "inat:marta_fp",
                                  "priority": 99}]
    m = {**NO_MATCHES, **copy}
    assert be.violations(forced, cands, proj, m, res["threshold"], res["links"])["rule_a"] == ["INAT1_2"]
    assert be.violations(forced, cands, proj, NO_MATCHES, res["threshold"], res["links"])["rule_a"] == []


def test_cyrillic_and_greek_names_are_read_in_latin_letters():
    proj = project([held("XC1", "Timur Gavrilov", **HELD_FAR), held("XC2", "Nikos Dimas", **HELD_FAR)])
    cands = [cand("INAT1_1", "inat:u1", names=["Тимур Гаврилов", "", ""], **far(1)),
             cand("INAT2_1", "inat:u2", names=["Νίκος Δήμας", "", ""], **far(2)),
             cand("INAT3_1", "inat:u3", names=["Вера Кострова", "", ""], **far(3)),
             cand("INAT4_1", "inat:u4", names=["小菜鸟", "", ""], **far(4))]
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT2_1") == "a_name"
    assert res["verdict"]["INAT1_1"][:2] == ("held", "Timur Gavrilov")
    assert {r["recording_id"] for r in res["selection"]} == {"INAT3_1", "INAT4_1"}
    assert [be.other_script(n) for n in ("Тимур", "小菜鸟", "José", "")] == ["latin", "unread", "", ""]


def test_the_name_rule_reads_each_person_of_an_xeno_canto_joint_credit():
    proj = project([held("XC1", "K. Hartmann", **HELD_FAR)])
    cands = [cand("XC901", "xc:klaushartmannannameier", be.XC, names=["Klaus Hartmann & Anna Meier"], **far(1)),
             cand("XC902", "xc:annameier", be.XC, names=["Anna Meier"], **far(2))]
    res = run(cands, proj)
    assert rule_of(res, "XC901") == "a_name" and res["verdict"]["XC901"][0] == "held"   # only the split shows it
    assert part_of(res, "XC902") == "train"


# ---------------------------------------------------------------- rule c: the file margin, obscured places

def test_the_file_margin_of_rule_c_takes_the_file_and_leaves_the_account():
    proj = project([held("XC1", date="2024-07-01"),
                    held("ECO1", part="eco_test", date="2023-05-10", lat="", lon="", country="FR")])
    cands = [cand("INAT1_1", "inat:a", date="2024-07-04", lat=48.2, lon=2.0),        # 3 days and 22 km
             cand("INAT1_2", "inat:a", **far(1)),
             cand("INAT2_1", "inat:b", date="2024-07-05"),                            # 4 days
             cand("INAT3_1", "inat:c", date="2024-07-02", lat=48.4, lon=2.0),        # 44 km
             cand("INAT4_1", "inat:d", date="2023-05-11", lat=-10.0, lon=50.0),      # a day from the one with no place
             cand("INAT4_2", "inat:d", **far(2)),
             cand("INAT5_1", "inat:e", date="2023-05-12", lat=-10.0, lon=50.0),      # two days from it
             cand("INAT6_1", "inat:f", date="2023-05-11", lat=-10.0, lon=50.0, country="DE"),
             cand("INAT7_1", "inat:g", date="2024-07-02", species=OTHER)]
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT4_1") == "c_margin"
    assert res["m_hit"]["INAT1_1"][1] == "within 3 days and 30 km"
    assert res["m_hit"]["INAT4_1"][1] == "within 1 day, place by country"
    assert {r["recording_id"] for r in res["selection"]} == {
        "INAT1_2", "INAT2_1", "INAT3_1", "INAT4_2", "INAT5_1", "INAT6_1", "INAT7_1"}
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "INAT4_1", "unit": "inat:d", "priority": 99}]
    assert be.violations(forced, cands, proj, NO_MATCHES, res["threshold"], res["links"])["rule_c"] == ["INAT4_1"]


def test_an_obscured_inaturalist_place_gets_its_extra_distance(tmp_path):
    cols = list(dict.fromkeys(fc.COMMON_COLUMNS + ["inat_login", "inat_user_name", "obscured", "flags"]))
    rows = [manifest_row("INAT1_1", inat_login="a", recordist_key="inat:a", status="ok", lat="48.18", obscured="True"),
            manifest_row("INAT2_1", inat_login="b", recordist_key="inat:b", status="ok", lat="48.18",
                         flags="vision_id;obscured"),
            manifest_row("INAT3_1", inat_login="c", recordist_key="inat:c", status="ok", lat="48.18")]
    write(tmp_path / "m.csv", cols, rows)
    got = be.inat_candidates(be.load_manifest(tmp_path / "m.csv"))
    assert [c["obscured"] for c in got] == [True, True, False]
    for c in got:
        c["fp"] = "ok"
    res = run(got, project([held("XC1")]))                     # 20 km from the held recording, the same day
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT2_1") == "c_outing"
    assert rule_of(res, "INAT3_1") == "c_margin"


# ---------------------------------------------------------------- home range, once more

def test_a_shared_date_close_by_does_not_clear_the_home_range():
    proj = range_project()
    proj["held"].append(held("XC9", "Home Body", date="2024-08-01", lat=48.1, lon=2.0, species=OTHER))
    cands = [cand("INAT1_1", "inat:local", date="2024-08-01", lat=48.01, lon=2.0), cand("INAT2_1", "inat:away", **far(2))]
    res = run(cands, proj)
    assert res["ranges"][0]["shared_dates"] == 1 and not res["ranges"][0]["cleared"]     # 10 km apart that day
    assert res["ranges"][0]["km_apart_on_a_shared_date"] < be.WIDE_KM
    assert rule_of(res, "INAT1_1") == "account_home_range"
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "INAT1_1", "unit": "inat:local",
                                  "priority": 99}]
    bad = be.violations(forced, cands, proj, NO_MATCHES, res["threshold"], res["links"])
    assert bad["account_out"] == ["INAT1_1"] and not bad["rule_c"] and not bad["rule_b"]


# ---------------------------------------------------------------- links

def test_accounts_of_one_name_or_one_joint_credit_are_one_unit():
    cands = [cand("BA1", "ba:smith_j", be.BA, names=["John Smith"], **far(1)),
             cand("XC901", "xc:johnsmith", be.XC, names=["John SMITH"], **far(2)),           # the same name
             cand("BA2", "ba:rolfe_d+rushmore_w", be.BA, names=["D. R. Rolfe", "W. J. Rushmore"], **far(3)),
             cand("BA3", "ba:rolfe_d", be.BA, names=["Rolfe"], **far(4)),                    # only the key says who
             cand("BA4", "ba:rushmore_w", be.BA, names=["Rushmore"], **far(5)),
             cand("XC902", "xc:abeecdee", be.XC, names=["A. Bee & C. Dee"], **far(6)),
             cand("XC903", "xc:abee", be.XC, names=["A. Bee"], **far(7)),
             cand("XC904", "xc:cdee", be.XC, names=["C. Dee"], **far(8)),
             cand("XC905", "xc:zed", be.XC, names=["Zed"], **far(9))]
    res = run(cands, project())
    unit = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert unit["BA1"] == unit["XC901"] == "ba:smith_j"
    assert unit["BA2"] == unit["BA3"] == unit["BA4"] == "ba:rolfe_d"
    assert unit["XC902"] == unit["XC903"] == unit["XC904"] == "xc:abee"
    assert unit["XC905"] == "xc:zed" and len(set(unit.values())) == 4
    why = {(w[0], w[1], w[2]) for w in res["links"].why}
    assert ("same name", "ba:smith_j", "xc:johnsmith") in why
    assert ("joint credit", "ba:rolfe_d", "ba:rolfe_d+rushmore_w") in why
    assert ("joint credit", "xc:abee", "xc:abeecdee") in why
    assert not [w for w in why if w[0] == "same name" and "xc:abee" in w[1:]]         # the credit alone joins it


def test_a_link_by_fingerprint_needs_a_high_score_or_date_and_place_both():
    proj = project(train_rows=[train("XC50", "Cedric Example", date="2024-07-01", lat=48.0, lon=2.0)])
    cands = [cand("INAT1_1", "inat:dateonly", date="2024-07-01", lat=10.0, lon=10.0),   # the same day, far away
             cand("INAT1_2", "inat:dateonly", **far(1)),
             cand("INAT2_1", "inat:both", date="2024-07-02", lat=48.1, lon=2.0),         # a day and 11 km
             cand("INAT2_2", "inat:both", **far(2)),
             cand("INAT3_1", "inat:loud", **far(3)), cand("INAT3_2", "inat:loud", **far(4)),
             cand("INAT4_1", "inat:placeonly", date="2010-01-01", lat=48.0, lon=2.0),
             cand("INAT4_2", "inat:placeonly", **far(5))]
    assert be.LINK_SCORE == 0.30
    hits = {"train": [("INAT1_1", "XC50", 0.14), ("INAT2_1", "XC50", 0.12), ("INAT3_1", "XC50", 0.30),
                      ("INAT4_1", "XC50", 0.29)]}
    res = run(cands, proj, hits)
    assert all(rule_of(res, f"INAT{i}_1") == "copy_of_train" for i in (1, 2, 3, 4))
    unit = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert unit == {"INAT1_2": "inat:dateonly", "INAT2_2": "Cedric Example", "INAT3_2": "Cedric Example",
                    "INAT4_2": "inat:placeonly"}
    assert {"inat:dateonly", "inat:placeonly"} <= set(res["dev_pool"])      # drawn like any other account
    assert "INAT1_1" in res["t_confirmed"]                                  # date or place: still counted


def test_a_copy_between_two_accounts_keeps_one_file_and_links_on_strong_evidence_only():
    cands = [cand("INAT10_1", "inat:a", **far(1)), cand("INAT9_1", "inat:b", **far(2)),            # 0.5
             cand("INAT10_2", "inat:a", **far(3)), cand("INAT9_2", "inat:b", **far(4)),
             cand("INAT20_1", "inat:x0001", date="2024-07-01", lat=10.0, lon=10.0),                 # 0.14, the
             cand("INAT21_1", "inat:x0002", date="2024-07-01", lat=40.0, lon=10.0),                 # same day only
             cand("INAT22_1", "inat:e", date="2024-07-01", lat=-10.0, lon=10.0),                    # 0.1, a day
             cand("INAT23_1", "inat:f", date="2024-07-02", lat=-10.05, lon=10.0),                   # and 6 km
             cand("INAT22_2", "inat:e", **far(5)), cand("INAT23_2", "inat:f", **far(6))]
    new = {"new": [("INAT10_1", "INAT9_1", 0.5), ("INAT20_1", "INAT21_1", 0.14), ("INAT22_1", "INAT23_1", 0.1)]}
    res = run(cands, project(), new)
    assert rule_of(res, "INAT10_1") == "copy_of_new" and part_of(res, "INAT9_1")        # the lowest id stays
    assert rule_of(res, "INAT23_1") == "copy_of_new" and part_of(res, "INAT22_1")
    unit = {r["recording_id"]: r["unit"] for r in res["selection"]}
    assert unit["INAT10_2"] == unit["INAT9_2"] == "inat:a" and unit["INAT22_2"] == unit["INAT23_2"] == "inat:e"
    assert (unit["INAT20_1"], unit["INAT21_1"]) == ("inat:x0001", "inat:x0002")         # both stay, two units
    assert res["copy_pairs"] == 2
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "INAT10_1", "unit": "inat:a",
                                  "priority": 99}]
    bad = be.violations(forced, cands, project(), {**NO_MATCHES, **new}, res["threshold"], res["links"])
    assert bad["copy_between_selected_files"] == ["INAT10_1", "INAT9_1"]
    with pytest.raises(AssertionError):
        be.check(forced, cands, project(), {**NO_MATCHES, **new}, res["threshold"], res["links"])


# ---------------------------------------------------------------- what keeps an account out of the dev part

def test_a_possible_name_match_to_a_training_recordist_keeps_an_account_out_of_dev_and_apart():
    proj = project(train_rows=[train("XC50", "Sylvain Bonnet"), train("XC51", "Olivier Perrault")])
    cands = []
    for i in range(150):
        cands.append(cand(f"INAT{i}_1", f"inat:sylvainb{i}", **far(i)))                        # given name, initial
        cands.append(cand(f"INAT{i}_2", f"inat:m{i:04d}", names=["Zoe Bonnet", "", ""], **far(200 + i)))  # surname
        cands.append(cand(f"INAT{i}_3", f"inat:olivier_perrault{i}", **far(400 + i)))           # the name as a login
        cands.append(cand(f"INAT{i}_4", f"inat:p{i:04d}", **far(600 + i)))                     # nobody
    res = run(cands, proj)
    rows = {r["recording_id"]: r for r in res["selection"]}
    assert len(rows) == 600
    by_id = {c["id"]: c for c in cands}
    for rid, r in rows.items():
        assert r["unit"] == by_id[rid]["account"]                                              # never renamed
        if not rid.endswith("_4"):
            assert r["part"] == "train"
            assert res["never_dev"][r["unit"]] == {"possible name match to a training recordist"}
    assert {r["part"] for rid, r in rows.items() if rid.endswith("_4")} == {"train", "dev"}
    sel = [dict(r) for r in res["selection"]]
    next(r for r in sel if r["recording_id"] == "INAT0_1")["part"] = "dev"
    next(r for r in sel if r["recording_id"] == "INAT1_2")["part"] = "dev"
    bad = be.violations(sel, cands, proj, NO_MATCHES, res["threshold"], res["links"])
    assert bad["dev_linked_to_training"] == ["INAT0_1", "INAT1_2"]


def test_an_account_whose_files_touch_the_project_by_fingerprint_is_not_measured_on():
    two, one, lone, clean = "inat:x0000", "inat:x0009", "inat:x0016", "inat:x0027"
    assert all(be.seeded("dev", a) < be.DEV_SHARE for a in (two, one, lone, clean))
    proj = project([held("XC1", **HELD_FAR)], [train("XC50", "Tee One", **far(50)), train("XC51", "Tee Two", **far(51))])
    cands = [cand(f"INAT{n}_{k}", acc, **far(10 * n + k))
             for n, acc in enumerate((two, one, lone, clean), 1) for k in (1, 2, 3)]
    cands.append(cand("BA1", "ba:aa_a", be.BA, names=["A. Aa"], **far(60)))
    cands.append(cand("BA2", "ba:aa_a", be.BA, names=["A. Aa"], **far(61)))
    cands.append(cand("BA3", "ba:aa_a", be.BA, names=["A. Aa"], **far(62)))
    m = {"train": [("INAT1_1", "XC50", 0.12), ("INAT1_2", "XC51", 0.12),      # two files: weak, far, other days
                   ("INAT2_1", "XC50", 0.12),                                  # one file
                   ("BA1", "XC50", 0.12), ("BA2", "XC51", 0.12)],              # not an iNaturalist account
         "held": [("INAT3_1", "XC1", 0.12)]}                                   # a lone hit
    res = run(cands, proj, m, complete=())                                     # one lone hit in twelve files
    rows = {r["recording_id"]: r for r in res["selection"]}
    assert set(rows) == {"INAT1_3", "INAT2_2", "INAT2_3", "INAT3_2", "INAT3_3", "INAT4_1", "INAT4_2", "INAT4_3", "BA3"}
    assert (rows["INAT1_3"]["part"], rows["INAT1_3"]["unit"]) == ("train", two)       # its own unit, not Tee One
    assert (rows["INAT3_2"]["part"], rows["INAT3_2"]["unit"]) == ("train", lone)
    assert rows["INAT2_2"]["part"] == rows["INAT4_1"]["part"] == "dev"
    assert res["doubt"] == {two: {be.MATCHES_TRAINING}, lone: {be.LONE_HELD_HIT}}
    assert res["never_dev"][two] == {be.MATCHES_TRAINING} and res["never_dev"][lone] == {be.LONE_HELD_HIT}
    assert rule_of(res, "INAT3_1") == "b_fingerprint" and "INAT3_1" in res["lone"]
    full = {**NO_MATCHES, **m}
    assert set(be.check(res["selection"], cands, proj, full, res["threshold"], res["links"]).values()) == {0}
    for rid in ("INAT1_3", "INAT3_2"):
        sel = [dict(r) for r in res["selection"]]
        next(r for r in sel if r["recording_id"] == rid)["part"] = "dev"
        bad = be.violations(sel, cands, proj, full, res["threshold"], res["links"])
        assert bad["dev_account_with_fingerprint_doubt"] == [rid]
        with pytest.raises(AssertionError):
            be.check(sel, cands, proj, full, res["threshold"], res["links"])
    # a confirmed copy of a held recording is another matter: the whole account is out
    proj2 = project([held("XC1", date="2024-07-01", lat=48.0, lon=2.0)], proj["train"])
    near = [cand("INAT3_1", lone, date="2024-07-02", lat=40.0, lon=2.0, species=OTHER), *cands[7:9]]
    gone = run(near, proj2, {"held": [("INAT3_1", "XC1", 0.12)]}, complete=())
    assert gone["selection"] == [] and gone["doubt"] == {}


def test_no_dev_account_shares_a_date_and_place_with_a_training_recording_of_any_species():
    cands = many(300, files=1)
    proj = project(train_rows=[train(f"XC{i}", f"T{i}", species=OTHER, date=c["date"], lat=c["place"][0] + 0.02,
                                     lon=c["place"][1]) for i, c in enumerate(cands)])
    res = run(cands, proj)
    assert {r["part"] for r in res["selection"]} == {"train"} and res["dev_pool"] == []
    assert all(res["never_dev"][c["account"]] == {"same date and place as a training recording"} for c in cands)
    assert {r["unit"] for r in res["selection"]} == {c["account"] for c in cands}


def test_a_dev_unit_that_met_a_selected_training_file_moves_to_training_and_stays_its_own_unit():
    cands = []
    for i in range(300):
        d = far(i)
        cands.append(cand(f"INAT{i}_1", f"inat:a{i:04d}", **d))
        cands.append(cand(f"INAT{i}_2", f"inat:b{i:04d}", species=OTHER, lat=d["lat"] + 0.02, lon=d["lon"],
                          date=d["date"]))
    res = run(cands, project())
    rows = {r["recording_id"]: r for r in res["selection"]}
    pairs = [(rows[f"INAT{i}_1"]["part"], rows[f"INAT{i}_2"]["part"]) for i in range(300)]
    assert set(pairs) == {("dev", "dev"), ("train", "train")}              # never one of each
    assert all(rows[f"INAT{i}_1"]["unit"] != rows[f"INAT{i}_2"]["unit"] for i in range(300))

    def drawn(acc):
        return be.seeded("dev", acc) < be.DEV_SHARE
    want = {acc for i in range(300) for acc, other in ((f"inat:a{i:04d}", f"inat:b{i:04d}"),
                                                       (f"inat:b{i:04d}", f"inat:a{i:04d}"))
            if drawn(acc) and not drawn(other)}
    assert res["flipped"] == want and len(want) > 20
    be.check(res["selection"], cands, project(), NO_MATCHES, res["threshold"], res["links"])


def test_a_unit_moved_to_training_moves_the_dev_units_it_met():
    a, b, c, alone = "inat:x0000", "inat:x0009", "inat:x0001", "inat:x0016"
    assert [be.seeded("dev", x) < be.DEV_SHARE for x in (a, b, c, alone)] == [True, True, False, True]
    met = [cand("INAT1_1", a, date="2021-05-01", lat=10.0, lon=10.0),
           cand("INAT2_1", b, date="2021-05-01", lat=10.01, lon=10.0, species=OTHER)]
    rest = [cand("INAT2_2", b, date="2022-06-01", lat=20.0, lon=20.0),
            cand("INAT3_1", c, date="2022-06-01", lat=20.01, lon=20.0, species=OTHER),
            cand("INAT4_1", alone, date="2023-01-01", lat=30.0, lon=30.0)]
    assert {r["part"] for r in run(met, project())["selection"]} == {"dev"}          # two dev units may meet
    res = run(met + rest, project())
    assert {r["recording_id"]: r["part"] for r in res["selection"]} == {
        "INAT1_1": "train", "INAT2_1": "train", "INAT2_2": "train", "INAT3_1": "train", "INAT4_1": "dev"}
    assert res["flipped"] == {a, b}


def test_check_refuses_a_dev_recording_at_the_date_and_place_of_a_training_recording():
    def case():
        cands, proj, res = clean_case()
        by_id = {c["id"]: c for c in cands}
        dev = by_id[next(r["recording_id"] for r in res["selection"] if r["part"] == "dev")]
        trn = by_id[next(r["recording_id"] for r in res["selection"] if r["part"] == "train")]
        return cands, proj, res, dev, trn
    cands, proj, res, dev, trn = case()                            # a selected training file, another species
    trn.update(day=dev["day"], place=(dev["place"][0] + 0.01, dev["place"][1]), species=OTHER)
    assert zeros(cands, proj, res)["dev_shares_an_outing_or_file_with_training"] == [dev["id"]]
    cands, proj, res, dev, trn = case()                            # an existing one, another species
    proj["train"][0].update(day=dev["day"], place=dev["place"], species=OTHER)
    assert zeros(cands, proj, res)["dev_shares_an_outing_or_file_with_training"] == [dev["id"]]
    cands, proj, res, dev, trn = case()                            # an existing one with no place: the country
    proj["train"][0].update(day=dev["day"], place=None, country="FR")
    assert zeros(cands, proj, res)["dev_shares_an_outing_or_file_with_training"] == [dev["id"]]
    proj["train"][0]["country"] = "DE"
    assert zeros(cands, proj, res)["dev_shares_an_outing_or_file_with_training"] == []


def test_check_refuses_an_id_listed_twice_or_unknown_and_a_priority_used_twice():
    cands, proj, res = clean_case()
    first = res["selection"][0]
    twice = res["selection"] + [dict(first)]
    assert zeros(cands, proj, res, twice)["other_rule"] == [first["recording_id"]]
    ghost = res["selection"] + [{**first, "recording_id": "INAT_NOT_THERE", "priority": 9999}]
    assert zeros(cands, proj, res, ghost)["other_rule"] == ["INAT_NOT_THERE"]
    for sel in (twice, ghost):
        with pytest.raises(AssertionError):
            be.check(sel, cands, proj, NO_MATCHES, res["threshold"], res["links"])
    clash = [dict(r) for r in res["selection"]]
    mate = next(r for r in clash[1:] if (r["source"], r["part"], r["species"]) == (
        first["source"], first["part"], first["species"]))
    mate["priority"] = first["priority"]
    assert zeros(cands, proj, res, clash)["other_rule"] == sorted([first["recording_id"], mate["recording_id"]])


def test_the_seed_is_pinned():
    assert be.SEED == 20261209
    assert be.seeded("dev", "inat:o0001") == pytest.approx(0.6663507503444337, abs=1e-15)
    assert be.seeded("file", "INAT1_1") == pytest.approx(0.320479804310275, abs=1e-15)


# ---------------------------------------------------------------- a frozen selection

def as_csv(rows):
    """Rows as a selection.csv gives them back: every value a string."""
    return {r["recording_id"]: {k: str(r[k]) for k in be.SELECTION_COLUMNS} for r in rows}


def test_a_frozen_selection_keeps_its_rows_and_only_gains_training_rows():
    cands = many(200, files=2)
    base = run(cands, project())
    frozen = as_csv(base["selection"])
    again = run(cands, project(), frozen=frozen)
    assert as_csv(again["selection"]) == frozen and again["removed"] == base["removed"]
    assert [r["recording_id"] for r in again["selection"]] == [r["recording_id"] for r in base["selection"]]
    by_id = {c["id"]: c for c in cands}
    devs, seen = [], set()
    for r in base["selection"]:
        acc = by_id[r["recording_id"]]["account"]
        if r["part"] == "dev" and acc not in seen:
            seen.add(acc)
            devs.append(by_id[r["recording_id"]])
    d0, d1, d2 = devs[:3]
    t0 = by_id[next(r["recording_id"] for r in base["selection"] if r["part"] == "train")]
    t1 = by_id[next(r["recording_id"] for r in base["selection"]
                    if r["part"] == "train" and not r["recording_id"].startswith("INAT0_"))]
    assert be.seeded("dev", "inat:x0000") < be.DEV_SHARE
    more = [cand("INAT9001_1", t0["account"], **far(7001)),                       # a training account, one more file
            cand("INAT9002_1", d0["account"], **far(7002)),                       # a dev account, one more file
            cand("INAT9003_1", "inat:x0000", **far(7003)),                        # an account the draw would make dev
            cand("INAT9004_1", "inat:met_dev", date=d0["date"], lat=d0["place"][0] + 0.01, lon=d0["place"][1]),
            cand("INAT9004_2", "inat:met_dev", **far(7004)),                      # ... and so one unit with a dev account
            cand("INAT9005_1", "inat:other_species", species=OTHER, date=d1["date"], lat=d1["place"][0] + 0.01,
                 lon=d1["place"][1]),                                             # a dev file's date and place
            cand("INAT9005_2", "inat:other_species", **far(7005)),
            cand("INAT0_9", "inat:copy_of_train", **far(7006)),                   # a copy of a frozen file, lower id
            cand("INAT9007_1", "inat:weak_dev", **far(7007)),                     # a weak match with a dev file
            cand("XC900", "xc:newperson", be.XC, names=["New Person"], **far(7008))]
    pairs = {"new": [("INAT0_9", t1["id"], 0.9), ("INAT9007_1", d2["id"], 0.12)]}
    res = run(cands + more, project(), pairs, frozen=frozen)
    got = as_csv(res["selection"])
    assert {i: r for i, r in got.items() if i in frozen} == frozen                # not a field of them moved
    new = {i: r for i, r in got.items() if i not in frozen}
    assert set(new) == {"INAT9001_1", "INAT9003_1", "INAT9005_2", "XC900"}
    assert {r["part"] for r in new.values()} == {"train"}
    assert new["INAT9001_1"]["unit"] == frozen[t0["id"]]["unit"]
    for rid in ("INAT9002_1", "INAT9004_1", "INAT9004_2", "INAT9005_1", "INAT9007_1"):
        assert rule_of(res, rid) == "would_link_frozen_dev", rid
    assert rule_of(res, "INAT0_9") == "copy_of_new" and t1["id"] in got
    last = {}
    for r in frozen.values():
        k = (r["source"], r["part"], r["species"])
        last[k] = max(last.get(k, 0), int(r["priority"]))
    for r in new.values():
        assert int(r["priority"]) > last.get((r["source"], r["part"], r["species"]), 0)
    cells = [(r["source"], r["part"], r["species"], r["priority"]) for r in got.values()]
    assert len(cells) == len(set(cells))
    m = {**NO_MATCHES, **pairs}
    assert set(be.check(res["selection"], cands + more, project(), m, res["threshold"], res["links"],
                        frozen=frozen).values()) == {0}

    # the checks see a frozen row that moved, a frozen row that is gone, and a new row in the dev part
    def bad(sel):
        return be.violations(sel, cands + more, project(), m, res["threshold"], res["links"], frozen=frozen)
    moved = [dict(r) for r in res["selection"]]
    moved[0]["priority"] = 7777
    assert bad(moved)["frozen_row_changed"] == [moved[0]["recording_id"]]
    assert bad(res["selection"][1:])["frozen_row_changed"] == [res["selection"][0]["recording_id"]]
    newdev = [dict(r) for r in res["selection"]]
    next(r for r in newdev if r["recording_id"] == "INAT9003_1")["part"] = "dev"
    assert bad(newdev)["new_row_in_dev"] == ["INAT9003_1"]
    with pytest.raises(AssertionError):
        be.check(newdev, cands + more, project(), m, res["threshold"], res["links"], frozen=frozen)
    with pytest.raises(SystemExit):                                               # a frozen row with no candidate
        run(cands[2:], project(), frozen=frozen)

    # a leak rule that now hits a frozen row: the row stays, it is noted, and the checks stop the run
    proj = project([held("XC1", date=t0["date"], lat=t0["place"][0], lon=t0["place"][1])])
    hit = run(cands, proj, frozen=frozen)
    assert as_csv(hit["selection"]) == frozen and "c_outing" in hit["held_back"][t0["id"]]
    with pytest.raises(AssertionError):
        be.check(hit["selection"], cands, proj, NO_MATCHES, hit["threshold"], hit["links"], frozen=frozen)


def test_a_file_the_frozen_run_removed_stays_removed(tmp_path):
    dev, trn = "inat:x0000", "inat:x0001"
    assert be.seeded("dev", dev) < be.DEV_SHARE <= be.seeded("dev", trn)
    cands = [cand("INAT1_1", dev, **far(1)), cand("INAT2_1", trn, **far(2)), cand("INAT2_2", trn, **far(3)),
             cand("XC900", "xc:newperson", be.XC, names=["New Person"], status="pending", **far(4))]
    weak = {"new": [("INAT1_1", "INAT2_1", 0.12)]}                # no link: a dev file matching a training file
    base = run(cands, project(), weak)
    assert rule_of(base, "INAT1_1") == "dev_matches_train" and rule_of(base, "XC900") == "not_downloaded"
    write(tmp_path / "removed.csv", be.REMOVED_COLUMNS, base["removed"])
    gone = be.read_removed(tmp_path / "removed.csv")
    assert set(gone) == {"INAT1_1"}                                # the pending file may still arrive
    frozen = as_csv(base["selection"])
    cands[3]["status"] = "ok"
    alone = run(cands, project(), weak, frozen=frozen)
    assert part_of(alone, "INAT1_1") == "train"                    # its account has no frozen row to say dev
    res = run(cands, project(), weak, frozen=frozen, gone=gone)
    assert {r["recording_id"] for r in res["selection"]} == set(frozen) | {"XC900"}
    assert as_csv(res["selection"]).items() >= frozen.items()
    assert [r for r in res["removed"] if r["recording_id"] == "INAT1_1"] == [
        r for r in base["removed"] if r["recording_id"] == "INAT1_1"]
    assert res["hits"]["INAT1_1"] == ["removed_before"]
    m = {**NO_MATCHES, **weak}
    assert set(be.check(res["selection"], cands, project(), m, res["threshold"], res["links"], frozen=frozen,
                        gone=gone).values()) == {0}
    bad = be.violations(alone["selection"], cands, project(), m, alone["threshold"], alone["links"],
                        frozen=frozen, gone=gone)
    assert bad["removed_row_selected"] == ["INAT1_1"]
    with pytest.raises(AssertionError):
        be.check(alone["selection"], cands, project(), m, alone["threshold"], alone["links"], frozen=frozen,
                 gone=gone)
    with pytest.raises(SystemExit):                                # one id cannot be on both lists
        run(cands, project(), weak, frozen=frozen, gone={"INAT2_1": {}})
    write(tmp_path / "selection.csv", be.SELECTION_COLUMNS, base["selection"])
    nowhere = ["--records", str(tmp_path / "none.csv"), "--out", str(tmp_path / "out"), "--work", str(tmp_path / "w")]
    for one in (["--freeze", str(tmp_path / "selection.csv")], ["--freeze-removed", str(tmp_path / "removed.csv")]):
        with pytest.raises(SystemExit, match="go together"):       # the two files go together
            be.main(one + nowhere)
    assert not (tmp_path / "out").exists()


def test_the_ceiling_looks_only_at_sources_that_are_all_on_disk():
    proj = project([held(f"XC{i}", f"Held {i}", **HELD_FAR) for i in range(5)])
    cands = [cand(f"INAT{i}_1", f"inat:o{i}", **far(i)) for i in range(100)]
    weak = {"held": [(f"INAT{i}_1", f"XC{i}", 0.09) for i in range(3)]}            # 3% of the source
    assert run(cands, proj, weak)["threshold"] == 0.10
    waiting = run(cands, proj, weak, complete=(be.BA, be.XC))                      # iNaturalist still arriving
    assert waiting["threshold"] == 0.08 and waiting["complete"] == (be.BA, be.XC)
    assert all(rule_of(waiting, f"INAT{i}_1") == "b_fingerprint" for i in range(3))   # they still remove files
    rows = [cand("XC1", "xc:a", be.XC, names=["A Bee"], status="pending"),
            cand("XC2", "xc:a", be.XC, names=["A Bee"], status="failed: prepare"),
            cand("BA1", "ba:x_y", be.BA, names=["Y. X"], status="deferred_size_budget"),
            cand("BA2", "ba:x_y", be.BA, names=["Y. X"], status="deferred_size_budget", species=""),
            cand("INAT1_1", status="held_recordist"), cand("INAT2_1", status="skipped_licence")]
    assert be.still_to_arrive(rows, {SP}) == {be.XC: 1, be.BA: 1}
    xc = [{"recording_id": i, "species": SP, "recordist": "Ann Bee", "date": "2020-01-01", "lat": "1", "lon": "2",
           "country": "NL", "license": "http://creativecommons.org/licenses/by-sa/4.0/",
           "audio_format": "audio/vnd.wave", "duration_s": "20"} for i in ("XC1", "XC2", "XC3")]
    assert [c["status"] for c in be.xc_candidates(xc, {"XC1"}, {}, failed={"XC2"})] == [
        "ok", "failed: prepare", "pending"]


# ---------------------------------------------------------------- temperature, once more

def test_the_thermometer_parser_takes_celsius_between_0_and_50_only():
    def t(start, end="", unit="°C"):
        return be.temperature_fields({"temperature_start": start, "temperature_end": end, "temperature_unit": unit})[0]
    for unit in ("°F", "F", "K", ""):                           # 30 is a fine number: the unit rules it out
        assert (t("30", unit=unit)["temp_parsed"], t("30", unit=unit)["temp_mean_c"]) == (0, ""), unit
    assert t("30", unit="C")["temp_mean_c"] == "30"
    assert t("0")["temp_mean_c"] == "0" and t("50")["temp_mean_c"] == "50"
    for start, end in (("-0.5", ""), ("50.5", ""), ("20", "51")):
        f = t(start, end)
        assert (f["temp_parsed"], f["temp_mean_c"], f["temp_start_c"], f["temp_end_c"]) == (0, "", "", "")
    f = t("26", "36")                                           # no one temperature describes this recording
    assert (f["temp_parsed"], f["temp_mean_c"], f["temp_start_c"], f["temp_end_c"]) == (0, "", "26", "36")
    assert t("27", "32.1")["temp_parsed"] == 0 and t("32", "27")["temp_mean_c"] == "29.5"


def test_a_lamp_named_in_the_biotic_factors_note_counts():
    lamp = "The specimen had been receiving heat and light from a 75 W bench lamp since 0900"
    f, rules = be.temperature_fields({"light": "Through observation window", "biotic_factors": lamp})
    assert f["lamp_lit"] == 1 and "lamp: biotic-factors note names a lamp" in rules
    assert be.temperature_fields({"biotic_factors": "75W bench lamp had been used beforehand"})[0]["lamp_lit"] == 1
    assert be.temperature_fields({"biotic_factors": "Female nearby"})[0]["lamp_lit"] == ""
    assert be.temperature_fields({"light": "Dark", "biotic_factors": "Under a street lamp"})[0]["lamp_lit"] == 0


# ---------------------------------------------------------------- fingerprints of a span

def test_bioacoustica_tapes_carry_the_key_of_their_span(tmp_path):
    cols = fc.COMMON_COLUMNS + ["author"]
    rows = [manifest_row(f"BA{i}", source="bioacoustica", recordist="D. R. Rolfe", recordist_key="rolfe_d",
                         status=status, species_mapped=species)
            for i, (status, species) in enumerate([("ok", SP), ("ok", SP), ("ok", SP), ("pending", SP), ("ok", "")])]
    write(tmp_path / "ba.csv", cols, rows)
    rows = be.load_manifest(tmp_path / "ba.csv")
    got = be.ba_candidates(rows, {"BA0": "0", "BA1": "15", "BA3": "20", "BA4": "20"})
    # from the start; from further in; no span on record; not on disk; not a class species
    assert [c["span_key"] for c in got] == ["", "BA1@15", None, "", ""]
    assert [c["span_key"] for c in be.ba_candidates(rows)] == [""] * 5


def test_a_stored_fingerprint_must_be_of_this_file_and_a_moved_span_needs_its_own(tmp_path):
    def add(name, items):
        s = fp.Store(tmp_path / name)
        for key, p, size, note in items:
            s.add(key, p, size, note)
        s.close()
    none = np.zeros((0, fp.LAYOUT.n_bands), dtype=np.float32)
    add("new_inat", [("INAT1_1.wav", power(song(1)), 100, ""), ("INAT2_1.wav", power(song(2)), 99, ""),
                     ("INAT3_1.wav", none, 100, "too_short")])
    add("new_bioacoustica", [(f"BA{i}.wav", power(song(10 + i)), 100, "") for i in range(1, 6)])
    add(be.SPAN_STORE, [("BA1@15", power(song(21)), "", ""), ("BA5@40", none, "", "too_short")])
    cands = [cand("INAT1_1"), cand("INAT2_1"), cand("INAT3_1"), cand("INAT4_1"),
             cand("BA1", "ba:x", be.BA, span_key="BA1@15"), cand("BA2", "ba:x", be.BA, span_key="BA2@20"),
             cand("BA3", "ba:x", be.BA, span_key=None), cand("BA4", "ba:x", be.BA, span_key=""),
             cand("BA5", "ba:x", be.BA, span_key="BA5@40")]
    for c in cands:
        del c["fp"]
    be.fingerprint_state(cands, tmp_path)
    # ok; stored for another file size; no whole window; not stored; then the tapes: span stored, span not
    # stored, no span on record, span starts the tape, span too short
    assert [c["fp"] for c in cands] == ["ok", "none", "too_short", "none", "ok", "none", "none", "ok", "too_short"]


def test_a_tape_is_scored_through_both_of_its_fingerprints(tmp_path):
    held_audio, train_audio = song(11), song(12)
    root = tmp_path / "fp"
    store(root / "held_xc", [("XC1", power(held_audio), "")])
    store(root / "xc_train", [("XC50", power(train_audio), "")])
    store(root / "new_bioacoustica", [("BA1.wav", power(song(21)), 100), ("BA2.wav", power(0.6 * train_audio), 100),
                                      ("BA3.wav", power(song(23)), 100)])
    store(root / be.SPAN_STORE, [("BA1@20", power(held_audio[int(1.3 * pd.SR):]), ""),
                                 ("BA2@30", power(train_audio[int(0.7 * pd.SR):]), "")])
    store(root / "new_inat", [("INAT1_1.wav", power(0.5 * held_audio), 100)])
    proj = project([held("XC1", **HELD_FAR)], [train("XC50")])
    # the two copies of the held recording are dated a day or two from it: confirmed copies
    cands = [cand("BA1", "ba:aa_a", be.BA, names=["A. Aa"], span_key="BA1@20", date="2001-01-02", lat=5.0, lon=5.0),
             cand("BA2", "ba:bb_b", be.BA, names=["B. Bb"], span_key="BA2@30", **far(2)),
             cand("BA3", "ba:cc_c", be.BA, names=["C. Cc"], span_key="", **far(3)),
             cand("INAT1_1", "inat:z", date="2001-01-03", lat=6.0, lon=6.0)]
    be.fingerprint_state(cands, root)
    assert [c["fp"] for c in cands] == ["ok"] * 4
    m = be.all_matches(cands, proj, root, tmp_path / "work", workers=1)
    assert [(a, b) for a, b, s in m["held"]] == [("BA1", "XC1"), ("INAT1_1", "XC1")]
    assert [(a, b) for a, b, s in m["span_only"]["held"]] == [("BA1", "XC1")]       # the first 60 s do not show it
    assert [(a, b) for a, b, s in m["train"]] == [("BA2", "XC50")] and m["span_only"]["train"] == []
    assert [(a, b) for a, b, s in m["new"]] == [("BA1", "INAT1_1")] == [(a, b) for a, b, s in m["span_only"]["new"]]
    res = run(cands, proj, m)
    assert rule_of(res, "BA1") == rule_of(res, "INAT1_1") == "b_fingerprint" and rule_of(res, "BA2") == "copy_of_train"
    assert [r["recording_id"] for r in res["selection"]] == ["BA3"]
    assert set(be.check(res["selection"], cands, proj, m, res["threshold"], res["links"]).values()) == {0}
    forced = res["selection"] + [{**res["selection"][0], "recording_id": "BA1", "unit": "ba:aa_a", "priority": 99}]
    assert be.violations(forced, cands, proj, m, res["threshold"], res["links"])["rule_b"] == ["BA1"]


def test_score_stores_leaves_out_a_pair_of_one_account_across_two_stores(tmp_path):
    a = song(1)
    store(tmp_path / "new", [("n1.wav", power(0.5 * a[int(2.3 * pd.SR):]), 10)])
    store(tmp_path / "ref", [("R1", power(a), "")])
    genus = {"n1.wav": "Gryllus", "R1": "Gryllus"}
    args = (tmp_path / "new", tmp_path / "ref", {"n1.wav"}, {"R1"}, genus, genus)
    found = be.score_stores(*args, {"n1.wav": "u1"}, {"R1": "u2"}, workers=1)
    assert [(q, r) for q, r, s, lag in found] == [("n1.wav", "R1")]
    assert be.score_stores(*args, {"n1.wav": "u1"}, {"R1": "u1"}, workers=1) == []


# ---------------------------------------------------------------- a rerun on frozen rows: new files and the frozen ones

def rerun_inputs(res):
    """What the next rerun freezes: this run's selection and its removed rows, as read_frozen and
    read_removed give them."""
    return as_csv(res["selection"]), {r["recording_id"]: dict(r) for r in res["removed"]
                                      if r["rule"] not in be.TRANSIENT}


def passes(res, cands, proj, matches=None, **kw):
    counts = be.check(res["selection"], cands, proj, {**NO_MATCHES, **(matches or {})}, res["threshold"],
                      res["links"], **kw)
    return set(counts.values()) == {0}


def all_rules(res, rid):
    return {r["recording_id"]: r["all_rules"] for r in res["removed"]}.get(rid)


def forced_row(res, rid, account, **kw):
    """The selection with one more training row, for a file the screen removed."""
    return res["selection"] + [{**res["selection"][0], "recording_id": rid, "source": be.INAT, "species": SP,
                                "unit": account, "part": "train", "priority": 990, **kw}]


def report_of(res, cands, proj):
    seen = {s: {"path": "", "rows": 0, "downloaded": 0} for s in be.SOURCES}
    return be.report(res, cands, proj, seen, {})


def frozen_base():
    """A small published selection (one dev account, two training accounts, a removed file of each kind) and
    what the next run freezes of it."""
    dev, one, two = "inat:x0000", "inat:x0001", "inat:x0002"
    assert be.seeded("dev", dev) < be.DEV_SHARE <= min(be.seeded("dev", one), be.seeded("dev", two))
    cands = [cand("INAT1_1", dev, **far(1)), cand("INAT1_2", dev, **far(2)),
             cand("INAT1_9", dev, duration_s=2.0, **far(3)),                        # too short: removed
             cand("INAT2_1", one, **far(4)), cand("INAT2_2", one, **far(5)),
             cand("INAT2_9", one, duration_s=2.0, **{**far(6), "date": HELD_FAR["date"]}),
             cand("INAT3_1", two, **far(7))]
    base = run(cands, project())
    assert part_of(base, "INAT1_1") == part_of(base, "INAT1_2") == "dev" and part_of(base, "INAT2_1") == "train"
    assert rule_of(base, "INAT1_9") == rule_of(base, "INAT2_9") == "short" and len(base["selection"]) == 5
    return cands, *rerun_inputs(base)


def test_a_frozen_run_keeps_its_threshold_whatever_the_ceiling_says():
    proj = project([held(f"XC{i}", f"Held {i}", **HELD_FAR) for i in range(5)])
    cands = [cand(f"INAT{i}_1", f"inat:o{i}", **far(i)) for i in range(100)]
    frozen, gone = rerun_inputs(run(cands[:50], proj))
    weak = {"held": [(f"INAT{i}_1", f"XC{i % 5}", 0.09) for i in range(50, 55)]}   # 5% of the source, all new
    drawn = run(cands, proj, weak, frozen=frozen, gone=gone)
    assert drawn["threshold"] == 0.10 and part_of(drawn, "INAT50_1") == "train"    # what a moving threshold lets in
    res = run(cands, proj, weak, frozen=frozen, gone=gone, fixed=0.08)
    assert (res["threshold"], res["fixed"], res["by_ceiling"]) == (0.08, 0.08, 0.10)
    assert all(rule_of(res, f"INAT{i}_1") == "b_fingerprint" for i in range(50, 55))
    assert as_csv(res["selection"]).items() >= frozen.items() and passes(res, cands, proj, weak, frozen=frozen, gone=gone)
    told = report_of(res, cands, proj)["fingerprint"]
    assert told["threshold"] == 0.08 and told["threshold_kept_from_the_frozen_run"] is True
    assert told["threshold_the_ceiling_would_choose"] == 0.10 and told["ceiling_would_have_moved_the_threshold"] is True
    quiet = report_of(run(cands, proj, frozen=frozen, gone=gone, fixed=0.08), cands, proj)["fingerprint"]
    assert quiet["threshold_the_ceiling_would_choose"] == 0.08 and not quiet["ceiling_would_have_moved_the_threshold"]
    free = report_of(drawn, cands, proj)["fingerprint"]
    assert free["threshold_kept_from_the_frozen_run"] is False and not free["ceiling_would_have_moved_the_threshold"]
    with pytest.raises(SystemExit, match="not a step"):
        run(cands, proj, weak, frozen=frozen, gone=gone, fixed=0.09)
    assert be.FROZEN_THRESHOLD == 0.0825 == fp.THRESHOLD


def test_a_held_hit_on_a_new_file_takes_the_new_files_of_the_account_and_keeps_its_frozen_rows():
    cands, frozen, gone = frozen_base()
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    new = [cand("INAT2_7", "inat:x0001", **{**far(8), "date": HELD_FAR["date"]}),  # the date of the held recording
           cand("INAT2_8", "inat:x0001", **far(9)), cand("INAT3_8", "inat:x0002", **far(10))]
    hit = {"held": [("INAT2_7", "XC1", 0.2)]}
    kw = {"frozen": frozen, "gone": gone}
    res = run(cands + new, proj, hit, fixed=0.08, **kw)
    assert all_rules(res, "INAT2_7") == "b_fingerprint;new_row_held_hit"
    assert all_rules(res, "INAT2_8") == "new_row_held_hit" and part_of(res, "INAT3_8") == "train"
    assert {i: r for i, r in as_csv(res["selection"]).items() if i != "INAT3_8"} == frozen
    assert dict(res["news"]) == {"inat:x0001": {"account_confirmed_copy"}} and not res["held_back"]
    assert passes(res, cands + new, proj, hit, **kw)
    told = report_of(res, cands + new, proj)["freeze"]
    assert told["frozen_accounts_with_evidence_from_new_files"] == [
        {"account": "inat:x0001", "rules": ["account_confirmed_copy"], "frozen_rows": 2, "new_files_removed": 2}]
    assert told["new_files_removed_as_new_row_held_hit"] == {be.INAT: 2}
    # no new row of that account passes the checks
    bad = be.violations(forced_row(res, "INAT2_8", "inat:x0001"), cands + new, proj, {**NO_MATCHES, **hit},
                        res["threshold"], res["links"], **kw)
    assert bad["account_out"] == ["INAT2_8"]
    # the next rerun freezes this one: a file set aside says nothing against the frozen rows then either
    f2, g2 = rerun_inputs(res)
    assert "INAT2_7" not in be.settled(f2, g2) and "INAT2_9" in be.settled(f2, g2)
    again = run(cands + new, proj, hit, frozen=f2, gone=g2, fixed=0.08)
    assert again["selection"] == res["selection"] and again["removed"] == res["removed"]
    assert passes(again, cands + new, proj, hit, frozen=f2, gone=g2)
    # the same hit on a file the frozen run acted on is that run's own evidence: the rows stay, the run stops
    own = {"held": [("INAT2_9", "XC1", 0.2)]}
    stop = run(cands, proj, own, fixed=0.08, **kw)
    assert as_csv(stop["selection"]) == frozen and "account_confirmed_copy" in stop["held_back"]["INAT2_1"]
    assert not stop["news"]
    with pytest.raises(AssertionError, match="account_out"):
        be.check(stop["selection"], cands, proj, {**NO_MATCHES, **own}, stop["threshold"], stop["links"], **kw)
    # and without frozen rows the whole account goes
    plain = run(cands + new, proj, hit, complete=())
    assert rule_of(plain, "INAT2_1") == rule_of(plain, "INAT2_8") == "account_confirmed_copy"


def test_an_outing_or_a_home_range_that_new_files_bring_takes_the_new_files_only():
    cands, frozen, gone = frozen_base()
    kw = {"frozen": frozen, "gone": gone}
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    met = cand("INAT2_7", "inat:x0001", **HELD_FAR)                # the held recording's species, date and place
    res = run(cands + [met, cand("INAT2_8", "inat:x0001", **far(9))], proj, fixed=0.08, **kw)
    assert all_rules(res, "INAT2_7") == "c_outing;new_row_held_hit" and rule_of(res, "INAT2_8") == "new_row_held_hit"
    assert as_csv(res["selection"]) == frozen and dict(res["news"]) == {"inat:x0001": {"account_c_outing"}}
    assert passes(res, cands + [met, cand("INAT2_8", "inat:x0001", **far(9))], proj, **kw)
    # a home range: three held rows, each with a new file of the account beside it on another date
    rows = [held(f"XC{i}", "Home Body", species=OTHER, date=f"2003-03-0{i}", lat=-40.0 + i, lon=120.0) for i in (1, 2, 3)]
    proj = project(rows)
    new = [cand(f"INAT3_{i}", "inat:x0002", date=f"2019-05-0{i}", lat=-40.0 + i, lon=120.0) for i in (1, 2, 3)]
    new[0]["id"] = "INAT3_7"
    res = run(cands + new, proj, fixed=0.08, **kw)
    assert [rule_of(res, c["id"]) for c in new] == ["new_row_held_hit"] * 3
    assert as_csv(res["selection"]) == frozen and dict(res["news"]) == {"inat:x0002": {"account_home_range"}}
    assert passes(res, cands + new, proj, **kw)
    assert {rule_of(run(cands + new, proj), c["id"]) for c in new} == {"account_home_range"}


def test_a_name_that_only_a_new_file_makes_count_takes_the_new_files_only():
    proj = project([held("XC1", "Marta Fischer", country="FR", **HELD_FAR)])
    cands = [cand("INAT1_1", "inat:marta_fp", country="DE", **far(1)), cand("INAT2_1", "inat:x0001", **far(2))]
    base = run(cands, proj)
    assert len(base["selection"]) == 2                              # no file where she recorded: the name is not enough
    frozen, gone = rerun_inputs(base)
    new = [cand("INAT1_2", "inat:marta_fp", country="FR", **far(3)), cand("INAT1_3", "inat:marta_fp", country="DE", **far(4))]
    res = run(cands + new, proj, frozen=frozen, gone=gone, fixed=0.08)
    assert rule_of(res, "INAT1_2") == rule_of(res, "INAT1_3") == "new_row_held_hit"
    assert as_csv(res["selection"]) == frozen and dict(res["news"]) == {"inat:marta_fp": {"a_name"}}
    assert res["verdict"]["INAT1_2"][0] == "possible" and not res["verdict"]["INAT1_1"][0]
    assert passes(res, cands + new, proj, frozen=frozen, gone=gone)
    bad = be.violations(forced_row(res, "INAT1_3", "inat:marta_fp"), cands + new, proj, NO_MATCHES, res["threshold"],
                        res["links"], frozen=frozen, gone=gone)
    assert bad["rule_a"] == ["INAT1_3"]
    assert {rule_of(run(cands + new, proj), c["id"]) for c in [cands[0]] + new} == {"a_name"}


def test_a_new_file_tied_to_a_frozen_dev_unit_goes_and_the_link_is_not_made():
    cands, frozen, gone = frozen_base()
    kw = {"frozen": frozen, "gone": gone}
    d = cands[0]
    new = [cand("INAT2_7", "inat:x0001", **far(11)),                               # a copy of a dev file
           cand("INAT2_8", "inat:x0001", date=d["date"], lat=d["place"][0], lon=d["place"][1]),   # a dev file's outing
           cand("INAT3_7", "inat:x0002", **far(12)),                               # a copy of a removed file of the dev account
           cand("INAT2_6", "inat:x0001", **far(13)),                               # tied to nothing
           cand("INAT5_1", "inat:newcomer", **far(14)),                            # a copy of a dev file
           cand("INAT5_2", "inat:newcomer", **far(15))]                            # the other file of that account
    pairs = {"new": [("INAT1_1", "INAT2_7", 0.5), ("INAT1_9", "INAT3_7", 0.5), ("INAT1_2", "INAT5_1", 0.5)]}
    res = run(cands + new, project(), pairs, fixed=0.08, **kw)
    assert all_rules(res, "INAT2_7") == "copy_of_new;would_link_frozen_dev"
    assert all_rules(res, "INAT2_8") == all_rules(res, "INAT3_7") == "would_link_frozen_dev"
    assert all_rules(res, "INAT5_1") == "copy_of_new;would_link_frozen_dev"
    assert all_rules(res, "INAT5_2") == "would_link_frozen_dev"                    # no frozen row: the account goes
    got = as_csv(res["selection"])
    assert set(got) == set(frozen) | {"INAT2_6"} and got["INAT2_6"]["unit"] == "inat:x0001"
    assert {i: r for i, r in got.items() if i in frozen} == frozen
    assert {(w[0], tuple(sorted(ids))) for w, ids in res["left"].items()} == {
        ("confirmed copy between accounts", ("INAT2_7",)), ("shared outing", ("INAT2_8",)),
        ("confirmed copy between accounts", ("INAT3_7",)), ("confirmed copy between accounts", ("INAT5_1",))}
    assert passes(res, cands + new, project(), pairs, **kw)
    told = report_of(res, cands + new, project())["freeze"]
    assert told["links_left_out_because_only_new_files_carry_them"] == {
        "confirmed copy between accounts": 3, "shared outing": 1}
    assert told["new_files_removed_as_would_link_frozen_dev"] == {be.INAT: 5}
    m = {**NO_MATCHES, **pairs}
    for rid, acc in (("INAT3_7", "inat:x0002"), ("INAT5_2", "inat:newcomer")):     # the checks see such a row
        bad = be.violations(forced_row(res, rid, acc), cands + new, project(), m, res["threshold"], res["links"], **kw)
        assert bad["dev_linked_to_training"] == [rid]
    f2, g2 = rerun_inputs(res)                                                     # the next rerun agrees
    again = run(cands + new, project(), pairs, frozen=f2, gone=g2, fixed=0.08)
    assert again["selection"] == res["selection"] and again["removed"] == res["removed"]
    assert passes(again, cands + new, project(), pairs, frozen=f2, gone=g2)
    # a tie between two rows the frozen run acted on is that run's own: the link is made and the run stops
    own = {"new": [("INAT1_9", "INAT2_1", 0.5)]}
    stop = run(cands, project(), own, fixed=0.08, **kw)
    assert not stop["left"] and as_csv(stop["selection"]) == frozen
    with pytest.raises(AssertionError, match="dev_linked_to_training"):
        be.check(stop["selection"], cands, project(), {**NO_MATCHES, **own}, stop["threshold"], stop["links"], **kw)


def test_a_display_name_that_only_a_new_file_shares_with_a_frozen_dev_account_links_nothing():
    dev, one = "inat:x0000", "inat:x0001"
    who = {"names": ["Pat Quillon", "", ""], "persons": ["Pat Quillon"]}
    cands = [cand("INAT1_1", dev, **who, **far(1)), cand("INAT2_1", one, **far(2))]
    base = run(cands, project())
    assert part_of(base, "INAT1_1") == "dev" and part_of(base, "INAT2_1") == "train"
    frozen, gone = rerun_inputs(base)
    new = [cand("INAT2_2", one, **who, **far(3)), cand("INAT2_3", one, **far(4))]
    res = run(cands + new, project(), frozen=frozen, gone=gone, fixed=0.08)
    assert all_rules(res, "INAT2_2") == "would_link_frozen_dev" and part_of(res, "INAT2_3") == "train"
    assert {(w[0], tuple(ids)) for w, ids in res["left"].items()} == {("same display name", ("INAT2_2",))}
    assert res["links"].find(dev) != res["links"].find(one)
    assert as_csv(res["selection"]).items() >= frozen.items()
    assert passes(res, cands + new, project(), frozen=frozen, gone=gone)
    # two accounts whose frozen rows show one name are one unit of that run: nothing is left out
    both = [cands[0], dict(cands[1], **who)]
    base = run(both, project())
    assert len({r["unit"] for r in base["selection"]}) == 1
    frozen, gone = rerun_inputs(base)
    res = run(both + new, project(), frozen=frozen, gone=gone, fixed=0.08)
    assert not res["left"] and res["links"].find(dev) == res["links"].find(one)
    assert passes(res, both + new, project(), frozen=frozen, gone=gone)


def test_a_new_file_of_a_frozen_dev_account_is_marked_whatever_else_removes_it():
    cands, frozen, gone = frozen_base()
    kw = {"frozen": frozen, "gone": gone}
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    new = [cand("INAT1_7", "inat:x0000", **far(11))]
    hit = {"held": [("INAT1_7", "XC1", 0.2)]}                                      # a lone hit: nothing agrees
    res = run(cands + new, proj, hit, fixed=0.08, **kw)
    assert all_rules(res, "INAT1_7") == "b_fingerprint;would_link_frozen_dev" and as_csv(res["selection"]) == frozen
    assert passes(res, cands + new, proj, hit, **kw)
    f2, g2 = rerun_inputs(res)                             # set aside: the dev rows are not in doubt next time
    again = run(cands + new, proj, hit, frozen=f2, gone=g2, fixed=0.08)
    assert again["removed"] == res["removed"] and passes(again, cands + new, proj, hit, frozen=f2, gone=g2)
    own = {"held": [("INAT1_9", "XC1", 0.2)]}              # the same hit on a file the frozen run acted on
    stop = run(cands, proj, own, fixed=0.08, **kw)
    with pytest.raises(AssertionError, match="dev_account_with_fingerprint_doubt"):
        be.check(stop["selection"], cands, proj, {**NO_MATCHES, **own}, stop["threshold"], stop["links"], **kw)


def test_a_new_file_with_the_bytes_of_a_frozen_row_and_another_species_goes_alone():
    cands = [cand("INAT1_1", "inat:x0001", sha256="a" * 64, **far(1)), cand("INAT2_1", "inat:x0002", **far(2))]
    frozen, gone = rerun_inputs(run(cands, project()))
    new = [cand("INAT3_1", "inat:x0003", species=OTHER, sha256="a" * 64, **far(3))]
    res = run(cands + new, project(), frozen=frozen, gone=gone, fixed=0.08)
    assert all_rules(res, "INAT3_1") == "byte_identical_species_conflict;new_row_species_conflict"
    assert as_csv(res["selection"]) == frozen and passes(res, cands + new, project(), frozen=frozen, gone=gone)
    assert report_of(res, cands + new, project())["freeze"]["new_files_removed_as_new_row_species_conflict"] == {be.INAT: 1}
    f2, g2 = rerun_inputs(res)
    again = run(cands + new, project(), frozen=f2, gone=g2, fixed=0.08)
    assert again["removed"] == res["removed"] and passes(again, cands + new, project(), frozen=f2, gone=g2)
    # had the frozen run itself seen that file, the label of the frozen row would be in doubt: the run stops
    seen = {**gone, "INAT3_1": {"recording_id": "INAT3_1", "source": be.INAT, "account": "inat:x0003",
                                "rule": "low_rate", "all_rules": "low_rate"}}
    late = [cand("INAT4_1", "inat:x0004", sha256="a" * 64, **far(4))]             # ... and a new copy says nothing new
    stop = run(cands + new + late, project(), frozen=frozen, gone=seen, fixed=0.08)
    assert "new_row_species_conflict" not in stop["hits"]["INAT3_1"]
    assert all_rules(stop, "INAT4_1") == "byte_identical_species_conflict"
    with pytest.raises(AssertionError, match="other_rule"):
        be.check(stop["selection"], cands + new, project(), NO_MATCHES, stop["threshold"], stop["links"],
                 frozen=frozen, gone=seen)


def test_a_frozen_account_keeps_its_unit_when_new_files_link_it_to_another():
    cands = [cand("INAT1_1", "inat:x0001", **far(1)), cand("INAT2_1", "inat:x0002", **far(2))]
    base = run(cands, project())
    assert {r["unit"] for r in base["selection"]} == {"inat:x0001", "inat:x0002"}
    frozen, gone = rerun_inputs(base)
    new = [cand("INAT1_2", "inat:x0001", **far(3)), cand("INAT2_2", "inat:x0002", **far(4)),
           cand("INAT2_3", "inat:x0002", **far(5))]
    pairs = {"new": [("INAT1_2", "INAT2_2", 0.5)]}                 # one recording under two accounts: one unit now
    res = run(cands + new, project(), pairs, frozen=frozen, gone=gone, fixed=0.08)
    assert res["links"].find("inat:x0001") == res["links"].find("inat:x0002") and not res["left"]
    got = as_csv(res["selection"])
    assert rule_of(res, "INAT2_2") == "copy_of_new"
    assert got["INAT2_3"]["unit"] == got["INAT2_1"]["unit"] == "inat:x0002" and got["INAT1_2"]["unit"] == "inat:x0001"
    assert passes(res, cands + new, project(), pairs, frozen=frozen, gone=gone)


def test_a_frozen_file_stays_and_its_new_byte_identical_copy_goes_whatever_the_ids():
    cands = [cand("INAT5_1", "inat:x0001", sha256="b" * 64, **far(1))]
    frozen, gone = rerun_inputs(run(cands, project()))
    new = [cand("INAT4_1", "inat:x0001", sha256="b" * 64, **far(1))]               # a lower id than the frozen file
    res = run(cands + new, project(), frozen=frozen, gone=gone, fixed=0.08)
    assert rule_of(res, "INAT4_1") == "byte_identical_copy" and as_csv(res["selection"]) == frozen
    assert not res["held_back"]["INAT5_1"]
    plain = run(cands + new, project())
    assert rule_of(plain, "INAT5_1") == "byte_identical_copy" and part_of(plain, "INAT4_1")


# ---------------------------------------------------------------- which removed rows are settled

def test_a_file_with_a_transient_rule_is_screened_afresh(tmp_path):
    assert be.TRANSIENT == ("not_downloaded", "no_fingerprint")
    assert be.SET_ASIDE == ("new_row_held_hit", "new_row_species_conflict", "would_link_frozen_dev")
    assert set(be.TRANSIENT) | set(be.SET_ASIDE) <= set(be.RULES)
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    cands = [cand("INAT1_1", "inat:x0001", **far(1)),
             cand("INAT1_2", "inat:x0001", fp="too_short", **far(2)),              # no fingerprint yet
             cand("INAT2_1", "inat:x0002", **HELD_FAR),                            # the held outing: the account is out
             cand("INAT2_2", "inat:x0002", fp="none", **far(3)),                   # ... whatever its fingerprint
             cand("INAT3_1", "inat:x0003", status="pending", **far(4)),
             cand("INAT4_1", "inat:x0004", duration_s=2.0, fp="none", **far(5))]   # too short, whatever arrives
    base = run(cands, proj)
    write(tmp_path / "removed.csv", be.REMOVED_COLUMNS, base["removed"])
    assert {r["recording_id"]: r["all_rules"] for r in base["removed"]} == {
        "INAT1_2": "no_fingerprint", "INAT2_1": "c_outing;account_c_outing",
        "INAT2_2": "no_fingerprint;account_c_outing", "INAT3_1": "not_downloaded", "INAT4_1": "short;no_fingerprint"}
    gone = be.read_removed(tmp_path / "removed.csv")
    assert set(gone) == {"INAT2_1", "INAT4_1"}                     # the reported rule decides
    frozen = as_csv(base["selection"])
    assert be.settled(frozen, gone) == {"INAT1_1", "INAT2_1", "INAT4_1"}
    for c in cands:
        if c["id"] in ("INAT1_2", "INAT2_2", "INAT3_1"):
            c.update(fp="ok", status="ok")                         # the fingerprints and the file arrive
    res = run(cands, proj, frozen=frozen, gone=gone, fixed=0.08)
    assert set(as_csv(res["selection"])) == {"INAT1_1", "INAT1_2", "INAT3_1"}
    assert rule_of(res, "INAT2_2") == "account_c_outing"           # screened again, and out again
    assert [r for r in res["removed"] if r["recording_id"] in gone] == [r for r in base["removed"] if r["recording_id"] in gone]
    assert passes(res, cands, proj, frozen=frozen, gone=gone)
    marked = {"X1": {"all_rules": "b_fingerprint;new_row_held_hit"}, "X2": {"all_rules": "would_link_frozen_dev"},
              "X3": {"all_rules": "byte_identical_species_conflict;new_row_species_conflict"},
              "X4": {"all_rules": "short;removed_before"}}
    assert be.settled({"F1": {}}, marked) == {"F1", "X4"}


def test_the_help_and_the_docstring_say_which_pair_the_next_rerun_freezes(capsys):
    with pytest.raises(SystemExit):
        be.parse(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "freeze the selection.csv and removed.csv of the previous rerun" in text
    assert "not_downloaded or no_fingerprint is screened afresh" in text and "--freeze-threshold" in text
    doc = " ".join(be.__doc__.split())
    assert "The next rerun freezes the selection.csv and the removed.csv that the previous rerun wrote" in doc
    with pytest.raises(SystemExit, match="goes with --freeze"):
        be.main(["--freeze-threshold", "0.0825", "--records", "nowhere.csv"])


# ---------------------------------------------------------------- byte-identical files of a source with no sha256

def xc_file(rid, account="xc:annbee", name="Ann Bee", decoded="d" * 64 + ":1000", **kw):
    return cand(rid, account, be.XC, names=[name], sha256="", bytes="", decoded=decoded, **kw)


def test_xeno_canto_files_with_the_same_decoded_audio_are_one_file(tmp_path):
    cands = [xc_file("XC10", **far(1)), xc_file("XC11", **far(2)), xc_file("XC12", decoded="e" * 64 + ":1000", **far(3)),
             xc_file("XC13", decoded="", **far(4)), xc_file("XC14", decoded="", **far(5)),
             xc_file("XC20", decoded="f" * 64 + ":5", **far(6)),
             xc_file("XC21", decoded="f" * 64 + ":5", species=OTHER, **far(7))]
    res = run(cands, project())
    assert rule_of(res, "XC11") == "byte_identical_copy"
    assert rule_of(res, "XC20") == rule_of(res, "XC21") == "byte_identical_species_conflict"
    assert set(as_csv(res["selection"])) == {"XC10", "XC12", "XC13", "XC14"}       # no hash, no group
    assert passes(res, cands, project())
    twice = [dict(r) for r in res["selection"]] + [{**res["selection"][0], "recording_id": "XC21", "species": OTHER,
                                                    "priority": 77}]
    assert be.violations(twice, cands, project(), NO_MATCHES, res["threshold"], res["links"])["other_rule"] == ["XC21"]
    assert be.sha_groups(cands, decoded=False) == {} and be.mixed_species(cands) == {"XC20", "XC21"}
    # a published selection screened without the hash keeps its rows; a new copy of one of them goes
    old = [dict(c, decoded="") for c in cands]
    frozen, gone = rerun_inputs(run(old, project()))
    assert len(frozen) == 7
    new = [xc_file("XC9", **far(8)), xc_file("XC30", decoded="9" * 64 + ":7", **far(9)),
           xc_file("XC22", decoded="f" * 64 + ":5", **far(10))]                    # the audio of two frozen rows
    res = run(cands + new, project(), frozen=frozen, gone=gone, fixed=0.08)
    assert rule_of(res, "XC9") == "byte_identical_copy" and set(as_csv(res["selection"])) == set(frozen) | {"XC30"}
    assert all_rules(res, "XC22") == "byte_identical_species_conflict;new_row_species_conflict"
    assert as_csv(res["selection"]).items() >= frozen.items()
    assert passes(res, cands + new, project(), frozen=frozen, gone=gone)           # XC20 and XC21 are judged as then
    assert res["not_applied"]["same_decoded_audio"] == [["XC10", "XC11"], ["XC20", "XC21"]]
    told = report_of(res, cands + new, project())["freeze"]["not_applied_to_frozen_rows"]["same_decoded_audio"]
    assert told == {"groups": 2, "files_that_would_go": 2, "list": [["XC10", "XC11"], ["XC20", "XC21"]]}
    # the hash comes from decoded.csv, for the finished recordings; a row cut short gives none
    write(tmp_path / "decoded.csv", ["recording_id", "shard", "native_sr", "n_samples_native", "sha256_native"],
          [{"recording_id": "XC1", "shard": 0, "native_sr": 48000, "n_samples_native": 12, "sha256_native": "1" * 64},
           {"recording_id": "XC2", "shard": 0, "native_sr": 48000, "n_samples_native": 12, "sha256_native": "1" * 64},
           {"recording_id": "XC3", "shard": 0, "native_sr": 48000, "n_samples_native": 12, "sha256_native": "1" * 40}])
    hashes = be.decoded_hashes(tmp_path)
    assert hashes == {"XC1": "1" * 64 + ":12", "XC2": "1" * 64 + ":12"}
    rows = [{"recording_id": i, "species": SP, "recordist": "Ann Bee", "date": "2020-01-01", "lat": "1", "lon": "2",
             "country": "NL", "license": "http://creativecommons.org/licenses/by-sa/4.0/",
             "audio_format": "audio/vnd.wave", "duration_s": "20"} for i in ("XC1", "XC2")]
    assert [c["decoded"] for c in be.xc_candidates(rows, {"XC1"}, {}, decoded=hashes)] == ["1" * 64 + ":12", ""]
    assert be.decoded_hashes(tmp_path / "nowhere") == {}


def test_a_decoded_row_cut_short_is_not_a_finished_recording(tmp_path):
    (tmp_path / "spectrograms").mkdir()
    np.save(tmp_path / "spectrograms" / "spec_00000.npy", np.zeros((1, 2, 2), dtype=np.float16))
    (tmp_path / "decoded.csv").write_text(
        "recording_id,native_sr,n_samples_44k,shard\n"
        f"XC1,48000,{pd.WINDOW},0\n"
        f"XC2,48000,{pd.WINDOW},\n"                                 # the shard number is still to be written
        f"XC3,48000,{pd.WINDOW}")                                   # ... and here the line ends before it
    write(tmp_path / "clips.csv", ["recording_id", "shard", "index", "start_s"],
          [{"recording_id": i, "shard": 0, "index": n, "start_s": 0} for n, i in enumerate(("XC1", "XC2", "XC3"))])
    done, kept, rate = be.xc_complete(tmp_path)
    assert done == {"XC1"} and set(rate) == {"XC1"}


# ---------------------------------------------------------------- the name rule, clause by clause

def one_held(name, country="FR", **kw):
    return project([held("XC1", name, country=country, **{**HELD_FAR, **kw})])


def test_the_surname_after_a_given_name_is_the_next_word_or_the_last():
    proj = one_held("Maria Lopez Garcia")
    cands = [cand("INAT1_1", "inat:marial", **far(1)), cand("INAT2_1", "inat:mariag", **far(2)),
             cand("INAT3_1", "inat:mariat", **far(3))]
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT2_1") == "a_name" and part_of(res, "INAT3_1")
    assert be.by_given([(["maria", "lopez", "garcia"], "x")], wide=False) == {"maria": [(("lopez", "garcia"), "x")]}


def test_a_given_name_of_three_letters_counts_and_a_longer_tail_must_start_the_surname():
    proj = one_held("Tom Vandenberg")
    cands = [cand("INAT1_1", "inat:tomv", **far(1)),               # three letters and an initial
             cand("INAT2_1", "inat:tomvande", **far(2)),           # five letters after the name: the surname's start
             cand("INAT3_1", "inat:tomvinci", **far(3)),           # five letters that are another surname
             cand("INAT4_1", "inat:tovander", **far(4))]           # two letters are no given name
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT2_1") == "a_name"
    assert part_of(res, "INAT3_1") and part_of(res, "INAT4_1")
    assert be.INITIALS_MAX == 4


def test_a_held_recordist_with_a_row_of_no_country_is_possible_everywhere():
    proj = project([held("XC1", "Marta Fischer", country="", **HELD_FAR)])
    assert proj["held_countries"] == {"Marta Fischer": [""]}
    res = run([cand("INAT1_1", "inat:marta_fp", country="DE", **far(1))], proj)
    assert rule_of(res, "INAT1_1") == "a_name" and res["abbreviated"]["inat:marta_fp"]["why"] == "a country is not known"


def test_a_given_name_and_initial_with_a_file_that_matches_a_held_recording_is_out():
    proj = project([held("XC1", "Marta Fischer", country="ES", **HELD_FAR), held("XC2", "Someone Else", **HELD_FAR)])
    cands = [cand("INAT1_1", "inat:marta_fp", **far(1)), cand("INAT1_2", "inat:marta_fp", **far(2))]
    assert len(run(cands, proj)["selection"]) == 2
    hit = {"held": [("INAT1_1", "XC2", 0.2)]}                      # a lone hit, and not on her recording
    res = run(cands, proj, hit, complete=())
    assert all_rules(res, "INAT1_1") == "a_name;b_fingerprint" and rule_of(res, "INAT1_2") == "a_name"
    assert be.copied_accounts(cands, {**NO_MATCHES, **hit}) == {"inat:marta_fp"}


def test_a_held_name_in_cyrillic_is_matched_and_keeps_its_countries():
    proj = one_held("Тимур Гаврилов", country="FR")
    cands = [cand("INAT1_1", "inat:u1", names=["Timur Gavrilov", "", ""], **far(1)),
             cand("INAT2_1", "inat:timur_g", country="FR", **far(2)),       # his given name and initial, where he recorded
             cand("INAT3_1", "inat:timurg", country="DE", **far(3))]        # ... and where he did not
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == rule_of(res, "INAT2_1") == "a_name" and res["verdict"]["INAT1_1"][0] == "held"
    assert part_of(res, "INAT3_1") and res["abbreviated"]["inat:timurg"]["out"] is False
    assert {" ".join(fc.tokens(n)): v for n, v in be.held_countries(proj).items()} == {"timur gavrilov": ["FR"]}


def test_the_marked_cyrillic_letters_are_read_by_the_table_and_as_the_bare_letter():
    assert fc.tokens(be.latin("Андрей Йовков")) == ["andrey", "yovkov"]
    assert fc.tokens(be.latin("Андрей Йовков", marked=False)) == ["andrei", "iovkov"]
    apart = __import__("unicodedata").normalize("NFD", "Андрей")           # и and its mark as two characters
    assert len(apart) == 7 and fc.tokens(be.latin(apart)) == ["andrey"]
    assert [fc.tokens(r) for r in be.readings("Київ Ўзбек Фёдор")] == [
        ["kiiv", "uzbek", "fedor"], ["kiyiv", "uzbek", "fedor"]]
    assert [fc.tokens(r) for r in be.readings("Тимур Гаврилов")] == [["timur", "gavrilov"]]       # one reading: no such letter
    assert be.readings("Андрей", wide=False) == [be.latin("Андрей", marked=False)]
    assert be.latin("José Ñandú") == "José Ñandú" and be.latin("") == "" and be.readings("Ann Bee") == ["Ann Bee"]
    for spelt in ("Andrey Yovkov", "Andrei Iovkov"):                       # a held name in either Latin spelling
        res = run([cand("INAT1_1", "inat:u1", names=["Андрей Йовков", "", ""], **far(1))], one_held(spelt))
        assert rule_of(res, "INAT1_1") == "a_name" and res["verdict"]["INAT1_1"][:2] == ("held", spelt)
        legacy = be.name_verdict(cand("INAT1_1", "inat:u1", names=["Андрей Йовков", "", ""]),
                                 be.held_matcher(one_held(spelt), wide=False), wide=False)
        assert bool(legacy[0]) == (spelt == "Andrei Iovkov")               # the bare letter alone misses one of them
    for spelt in ("andrey_y", "andrei_i"):                                 # ... and a held name with the letter
        res = run([cand("INAT1_1", f"inat:{spelt}", **far(1))], one_held("Андрей Йовков"))
        assert rule_of(res, "INAT1_1") == "a_name", spelt


def test_a_held_name_written_surname_first_is_read_with_either_word_as_the_given_name():
    proj = one_held("Vandenberg Tomas", country="ES")
    cands = [cand("INAT1_1", "inat:tomasv", country="ES", **far(1)),       # Tomas V., where he recorded
             cand("INAT2_1", "inat:tomasva", country="DE", **far(2)),      # ... and where he did not
             cand("INAT3_1", "inat:tomasw", country="ES", **far(3))]
    res = run(cands, proj)
    assert rule_of(res, "INAT1_1") == "a_name" and part_of(res, "INAT2_1") and part_of(res, "INAT3_1")
    assert set(res["abbreviated"]) == {"inat:tomasv", "inat:tomasva"}
    people = be.held_matcher(proj).people
    assert be.given_and_initial("tomasv", be.by_given(people)) == ["Vandenberg Tomas"]
    assert be.given_and_initial("tomasv", be.by_given(people, wide=False), wide=False) == []
    assert be.given_and_initial("vandenbergt", be.by_given(people, wide=False), wide=False) == ["Vandenberg Tomas"]
    assert be.by_given([(["a", "bo", "carla"], "x")]) == {"carla": [(("a", "bo"), "x")]}


def test_a_name_like_that_of_a_new_named_recordist_keeps_an_account_out_of_dev():
    dev, also = "inat:x0000", "inat:x0009"
    assert max(be.seeded("dev", dev), be.seeded("dev", also)) < be.DEV_SHARE
    cands = [cand("INAT1_1", dev, names=["Jon Lindqvist", "", ""], **far(1)), cand("INAT2_1", also, **far(2)),
             cand("XC900", "xc:rtlindqvist", be.XC, names=["R. T. Lindqvist"], **far(3))]
    res = run(cands, project())
    assert part_of(res, "INAT1_1") == "train" and part_of(res, "INAT2_1") == "dev"
    assert res["never_dev"][dev] == {be.NEW_PEOPLE} and res["loose_new"] == {dev}
    assert {r["unit"] for r in res["selection"]} == {dev, also, "xc:rtlindqvist"}    # kept apart: no link
    as_dev = [dict(r, part="dev") if r["recording_id"] == "INAT1_1" else r for r in res["selection"]]
    assert be.violations(as_dev, cands, project(), NO_MATCHES, res["threshold"], res["links"])[
        "dev_linked_to_training"] == ["INAT1_1"]
    gone = [dict(c, duration_s=2.0) if c["id"] == "XC900" else c for c in cands]   # that recordist has no kept row
    assert part_of(run(gone, project()), "INAT1_1") == "dev"
    assert be.violations(as_dev[:2], gone, project(), NO_MATCHES, res["threshold"], be.Links())["dev_linked_to_training"] == []


def test_what_the_name_rule_of_today_would_change_in_frozen_rows_is_reported_and_not_applied():
    dev = "inat:x0000"
    cands = [cand("INAT1_1", dev, names=["Jon Lindqvist", "", ""], **far(1)), cand("INAT1_2", dev, **far(2)),
             cand("INAT2_1", "inat:tomasv", country="ES", **far(3)),
             cand("INAT3_1", "inat:u3", names=["Андрей Йовков", "", ""], **far(4)),
             cand("XC900", "xc:rtlindqvist", be.XC, names=["R. T. Lindqvist"], **far(5))]
    proj = project([held("XC1", "Vandenberg Tomas", country="ES", **HELD_FAR), held("XC2", "Andrey Yovkov", **HELD_FAR)])
    now = run(cands, proj)                                         # the rules of today
    assert rule_of(now, "INAT2_1") == rule_of(now, "INAT3_1") == "a_name" and part_of(now, "INAT1_1") == "train"
    # a selection published under the earlier name rule, which saw none of the three: all five rows, the
    # first account in the dev part
    unseen = [dict(c, names=["Someone Other"], persons=["Someone Other"]) if c["id"] == "XC900" else c for c in cands]
    frozen = as_csv(run(unseen, project())["selection"])
    assert len(frozen) == 5 and frozen["INAT1_1"]["part"] == "dev"
    new = [cand("INAT2_2", "inat:tomasv", country="ES", **far(6)), cand("INAT1_3", dev, **far(7))]
    res = run(cands + new, proj, frozen=frozen, gone={}, fixed=0.08)
    assert {i: r for i, r in as_csv(res["selection"]).items()} == frozen
    assert passes(res, cands + new, proj, frozen=frozen, gone={})                  # judged as they were then
    assert res["not_applied"]["a_name"] == {"inat:tomasv": 1, "inat:u3": 1}
    assert res["not_applied"]["never_dev"] == {dev: {"dev_files": 2, "why": [be.NEW_PEOPLE]}}
    assert rule_of(res, "INAT2_2") == "new_row_held_hit" and dict(res["news"]) == {"inat:tomasv": {"a_name"}}
    told = report_of(res, cands + new, proj)["freeze"]["not_applied_to_frozen_rows"]
    assert told["a_name"] == {"accounts": 2, "files": 2, "list": [{"account": "inat:tomasv", "files": 1},
                                                                  {"account": "inat:u3", "files": 1}]}
    assert told["never_dev"] == {"accounts": 1, "dev_files": 2,
                                 "list": [{"account": dev, "dev_files": 2, "why": [be.NEW_PEOPLE]}]}
    # the same rows with no frozen selection behind them are refused
    bad = be.violations(res["selection"], cands + new, proj, NO_MATCHES, res["threshold"], res["links"])
    assert bad["rule_a"] == ["INAT2_1", "INAT3_1"] and bad["dev_linked_to_training"] == ["INAT1_1", "INAT1_2"]


def test_a_training_recording_with_no_place_still_makes_a_shared_outing():
    dev = "inat:x0000"
    c = cand("INAT1_1", dev, country="DE", **far(1))
    assert part_of(run([c], project()), "INAT1_1") == "dev"
    met = train("XC50", "Train Person", date=c["date"], lat=None, lon=None)       # same species and date, same country
    res = run([c], project(train_rows=[met]))
    assert part_of(res, "INAT1_1") == "train" and res["never_dev"][dev] == {"shared outing with a training recording"}
    assert {r["unit"] for r in res["selection"]} == {dev}


# ---------------------------------------------------------------- the span fingerprint is built from the stored windows

def test_a_moved_span_is_fingerprinted_from_its_stored_windows(tmp_path):
    audio = song(31)
    windows = fp.spec_windows(audio, SPEC)
    shards = tmp_path / "bashards"
    (shards / "spectrograms").mkdir(parents=True)
    np.save(shards / "spectrograms" / "spec_00000.npy", windows)
    write(shards / "clips.csv", ["recording_id", "shard", "index", "start_s"],
          [{"recording_id": "BA3", "shard": 0, "index": i, "start_s": 35 + 5 * i} for i in range(len(windows))])
    write(shards / "decoded.csv", ["recording_id", "shard", "native_sr", "n_samples_44k"],
          [{"recording_id": "BA3", "shard": 0, "native_sr": 44100, "n_samples_44k": len(windows) * pd.WINDOW}])
    root = tmp_path / "fp"
    store(root / "new_bioacoustica", [("BA3.wav", power(song(32)), 10), ("BA4.wav", power(song(33)), 10)])
    tapes = [cand("BA3", "ba:smith_j", be.BA, names=["J. Smith"], bytes="10", span_key="BA3@35"),
             cand("BA4", "ba:smith_j", be.BA, names=["J. Smith"], bytes="10", span_key="BA4@20")]   # not stored yet
    be.update_stores(tapes, {be.INAT: tmp_path / "none", be.BA: tmp_path / "none"}, tmp_path / "xcdir", root,
                     tmp_path / "work", 1, shards)
    spans = fp.Store(root / be.SPAN_STORE)
    assert set(spans.at) == {"BA3@35"} and int(spans.rows[spans.at["BA3@35"]]["frames"]) == len(power(audio))
    be.fingerprint_state(tapes, root)
    assert [c["fp"] for c in tapes] == ["ok", "none"]


# ---------------------------------------------------------------- what a person has to look at, the hand list

def test_each_kind_of_evidence_against_a_frozen_row_puts_the_run_on_hold():
    cands, frozen, gone = frozen_base()
    kw = {"frozen": frozen, "gone": gone, "fixed": 0.08}
    quiet = run(cands + [cand("INAT3_8", "inat:x0002", **far(10))], project(), **kw)
    assert be.on_hold(report_of(quiet, cands, project())) == []
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    new = [cand("INAT2_7", "inat:x0001", **{**far(8), "date": HELD_FAR["date"]}), cand("INAT2_8", "inat:x0001", **far(9))]
    res = run(cands + new, proj, {"held": [("INAT2_7", "XC1", 0.2)]}, **kw)
    assert be.on_hold(report_of(res, cands + new, proj)) == [
        "frozen_accounts_with_evidence_from_new_files", "new_files_removed_as_new_row_held_hit"]
    new = [cand("INAT2_7", "inat:x0001", **far(11))]                               # a copy of a frozen dev file
    res = run(cands + new, project(), {"new": [("INAT1_1", "INAT2_7", 0.5)]}, **kw)
    assert be.on_hold(report_of(res, cands + new, project())) == ["links_left_out_because_only_new_files_carry_them"]
    doc = report_of(quiet, cands, project())
    for key in be.HOLD_KEYS:                                                       # each of the three on its own
        assert be.on_hold({"freeze": {**doc["freeze"], key: ["x"]}}) == [key]
    assert len(be.HOLD_KEYS) == 3 and be.HOLD_EXIT == 3


def test_an_id_of_the_hand_list_is_removed_and_a_frozen_one_stops_the_run(tmp_path):
    cands = [cand("INAT1_1", "inat:x0001", **far(1)), cand("INAT1_2", "inat:x0001", duration_s=2.0, **far(2)),
             cand("INAT2_1", "inat:x0002", **far(3))]
    plain = run(cands, project())
    assert len(plain["selection"]) == 2 and "listed_by_hand" not in plain["hits"]["INAT1_1"]
    res = run(cands, project(), drop={"INAT1_1", "INAT1_2", "INAT404_1"})
    assert all_rules(res, "INAT1_1") == "listed_by_hand" and all_rules(res, "INAT1_2") == "short;listed_by_hand"
    assert rule_of(res, "INAT1_2") == "short" and set(as_csv(res["selection"])) == {"INAT2_1"}
    assert be.RULES[-1] == "listed_by_hand" and "listed_by_hand" not in be.TRANSIENT + be.SET_ASIDE
    told = report_of(res, cands, project())["listed_by_hand"]
    assert (told["rows_removed"], told["of_those_by_no_other_rule"], told["ids_not_among_the_candidates"]) == (2, 1, 1)
    # the checks refuse a listed row, whoever put it in the selection
    bad = be.violations(plain["selection"], cands, project(), NO_MATCHES, plain["threshold"], plain["links"],
                        drop={"INAT1_1"})
    assert bad["other_rule"] == ["INAT1_1"]
    assert passes(res, cands, project(), drop={"INAT1_1", "INAT1_2"})
    # a frozen selected row is not removed by hand: the run stops and names it
    frozen, gone = rerun_inputs(plain)
    with pytest.raises(SystemExit, match="frozen selected rows.*INAT1_1"):
        run(cands, project(), frozen=frozen, gone=gone, fixed=0.08, drop={"INAT1_1"})
    # a late row in the list goes, stays removed on the next rerun, and nothing is put on hold
    new = [cand("INAT2_2", "inat:x0002", **far(4)), cand("INAT2_3", "inat:x0002", **far(5))]
    late = run(cands + new, project(), frozen=frozen, gone=gone, fixed=0.08, drop={"INAT2_2", "INAT1_2"})
    assert all_rules(late, "INAT2_2") == "listed_by_hand" and all_rules(late, "INAT1_2") == "short"   # as it was written
    assert set(as_csv(late["selection"])) == set(frozen) | {"INAT2_3"}
    assert passes(late, cands + new, project(), frozen=frozen, gone=gone, drop={"INAT2_2", "INAT1_2"})
    assert be.on_hold(report_of(late, cands + new, project())) == []
    f2, g2 = rerun_inputs(late)
    assert "INAT2_2" in g2
    again = run(cands + new, project(), frozen=f2, gone=g2, fixed=0.08)            # the list emptied since
    assert again["removed"] == late["removed"] and again["selection"] == late["selection"]
    # the file: one id per line, '#' starts a comment
    path = tmp_path / "drop_ids.txt"
    path.write_text("# what the list is\n\nXC5  # why\n  INAT7_1  \nXC5\n")
    ids, facts = be.read_drop(path)
    assert ids == {"XC5", "INAT7_1"}
    assert facts == {"file": str(path), "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(), "ids_listed": 2}
    assert be.read_drop(tmp_path / "nowhere.txt") == (set(), {"file": str(tmp_path / "nowhere.txt"), "sha256": "", "ids_listed": 0})


def test_a_freeze_file_with_no_rows_is_not_a_selection(tmp_path):
    path = tmp_path / "selection.csv"
    write(path, be.SELECTION_COLUMNS, [])
    with pytest.raises(SystemExit, match="has no rows"):
        be.read_frozen(path)
    with pytest.raises(SystemExit, match="has no rows"):
        be.main(["--freeze", str(path), "--freeze-removed", str(path)])


def test_a_late_file_inside_the_margin_of_a_held_recording_is_removed_under_freeze():
    cands, frozen, gone = frozen_base()
    kw = {"frozen": frozen, "gone": gone}
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    near = {"date": "2001-01-03", "lat": HELD_FAR["lat"] + 0.15, "lon": HELD_FAR["lon"]}      # 2 days and about 17 km away
    new = [cand("INAT9_1", "inat:late", **near), cand("INAT9_2", "inat:late", **far(20))]
    assert be.cs.km(new[0]["place"], be.place(HELD_FAR["lat"], HELD_FAR["lon"])) > be.OUTING_KM
    res = run(cands + new, proj, fixed=0.08, **kw)
    assert all_rules(res, "INAT9_1") == "c_margin" and part_of(res, "INAT9_2") == "train"      # the file, not the account
    assert as_csv(res["selection"]).items() >= frozen.items() and passes(res, cands + new, proj, **kw)
    assert be.on_hold(report_of(res, cands + new, proj)) == []
    bad = be.violations(forced_row(res, "INAT9_1", "inat:late"), cands + new, proj, NO_MATCHES, res["threshold"],
                        res["links"], **kw)
    assert bad["rule_c"] == ["INAT9_1"]


def test_the_rows_of_a_frozen_rerun_are_written_in_the_order_of_a_plain_run():
    cands = [cand("INAT1_1", "inat:x0001", **far(1)), cand("INAT2_1", "inat:x0000", **far(2)),
             cand("XC901", "xc:annbee", be.XC, names=["Ann Bee"], **far(3)),
             cand("BA1", "ba:smith_j", be.BA, names=["J. Smith"], **far(4))]
    frozen, gone = rerun_inputs(run(cands, project()))
    new = [cand("INAT1_2", "inat:x0001", species="Oecanthus pellucens", **far(5)), cand("INAT3_1", "inat:x0002", **far(6)),
           cand("BA2", "ba:smith_j", be.BA, names=["J. Smith"], **far(7))]
    res = run(cands + new, project(), frozen=frozen, gone=gone, fixed=0.08)
    order = [(r["source"], r["part"], r["species"], int(r["priority"])) for r in res["selection"]]
    assert len(order) == 7
    assert order == sorted(order, key=lambda k: (be.SOURCES.index(k[0]), k[1], k[2], k[3]))
    assert [r["recording_id"] for r in res["selection"]] == ["INAT2_1", "INAT1_1", "INAT3_1", "INAT1_2", "BA1", "BA2", "XC901"]


def test_a_copy_of_a_file_that_went_as_new_row_held_hit_goes_with_it():
    cands, frozen, gone = frozen_base()
    proj = project([held("XC1", "Held Person", **HELD_FAR)])
    new = [cand("INAT2_7", "inat:x0001", **{**far(8), "date": HELD_FAR["date"]}),
           cand("INAT2_8", "inat:x0001", sha256="c" * 64, **far(9)),               # goes with its account
           cand("INAT8_1", "inat:other", sha256="c" * 64, **far(9))]               # the same bytes under another account
    res = run(cands + new, proj, {"held": [("INAT2_7", "XC1", 0.2)]}, frozen=frozen, gone=gone, fixed=0.08)
    assert all_rules(res, "INAT2_8") == "new_row_held_hit" and "copy_of_removed" in all_rules(res, "INAT8_1")
    assert "INAT8_1" not in as_csv(res["selection"])
    assert set(be.SET_ASIDE) & set(be.LEAK_RULES) == {"new_row_held_hit"}
