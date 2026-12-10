"""data/scan_late_rows.py: every late row of a frozen rerun against every held fingerprint.

Everything here is synthetic: tiny fingerprint stores of made-up songs, no cache, no network, no real
recording, invented ids.

    uv run --offline --with pytest pytest tests/test_scan_late_rows.py -q
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import build_expansion as be  # noqa: E402
import fingerprint as fp  # noqa: E402
import prepare_data as pd  # noqa: E402
import scan_late_rows as sl  # noqa: E402

SPEC = pd.Spec(fp.SPEC_W, fp.SPEC_H)
VAL_SONG, TEST_SONG, ECO_SONG, DEV_SONG = 1, 2, 3, 4      # seeds of the reference recordings


def song(seed, seconds=20):
    """Chirps at an irregular rate over hiss: no two seeds give the same pattern."""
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


def power(audio):
    return fp.band_power(fp.spec_windows(np.asarray(audio, dtype=np.float32), SPEC), fp.LAYOUT)


def copy_of(seed):
    """The recording of that seed again: two seconds cut off the start, at half the level."""
    return power(0.5 * song(seed)[2 * pd.SR:])


def store(path, items):
    s = fp.Store(path)
    for key, p in items:
        s.add(key, p)
    s.close()


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


FROZEN = [("XC1", be.XC, "train"), ("INAT1_1", be.INAT, "dev"), ("INAT2_1", be.INAT, "train")]


def world(tmp_path, new_xc, late, frozen=FROZEN, held_extra=()):
    """The files of one scan. new_xc: the fingerprints of the store new_xc, (key, power). late: the ids the
    rerun added. The reference side is the same every time: one val, one test, one ECO-test and one frozen
    dev recording with a fingerprint, a test recording with none, and a held_xc fingerprint that the split
    file calls train. Returns the command-line arguments."""
    root = tmp_path / "fp"
    store(root / "new_xc", new_xc)
    store(root / "held_xc", [("XC900", power(song(VAL_SONG))), ("XC901", power(song(TEST_SONG))),
                             ("XC902", power(song(9))), *held_extra])
    store(root / "eco_test", [("eco_0001.wav", power(song(ECO_SONG)))])
    store(root / "new_inat", [("INAT1_1.wav", power(song(DEV_SONG))), ("INAT2_1.wav", power(song(8)))])
    write(tmp_path / "split.csv", ["recording_id", "split", "drop_reason"],
          [{"recording_id": "XC900", "split": "val"}, {"recording_id": "XC901", "split": "test"},
           {"recording_id": "XC902", "split": "train"}, {"recording_id": "XC903", "split": "test"},
           *({"recording_id": key, "split": "test"} for key, _ in held_extra)])
    write(tmp_path / "inat.csv", ["recording_id", "species_mapped", "file_name"],
          [{"recording_id": "INAT1_1", "species_mapped": "Gryllus campestris", "file_name": "INAT1_1.wav"},
           {"recording_id": "INAT2_1", "species_mapped": "Gryllus campestris", "file_name": "INAT2_1.wav"}])
    columns = ["recording_id", "source", "part", "priority"]
    rows = [{"recording_id": rid, "source": source, "part": part, "priority": 1} for rid, source, part in frozen]
    write(tmp_path / "base.csv", columns, rows)
    write(tmp_path / "selection.csv", columns,
          rows + [{"recording_id": rid, "source": be.XC, "part": "train", "priority": 2} for rid in late])
    return ["--selection", str(tmp_path / "selection.csv"), "--freeze", str(tmp_path / "base.csv"),
            "--fp-root", str(root), "--split", str(tmp_path / "split.csv"), "--inat", str(tmp_path / "inat.csv"),
            "--bioacoustica", str(tmp_path / "none.csv"), "--bioacoustica-shards", str(tmp_path / "none"),
            "--out", str(tmp_path / "scan.json"), "--workers", "1"]


def scan(tmp_path, capsys, args):
    code = sl.main(args)
    printed = capsys.readouterr().out
    return code, printed, json.loads((tmp_path / "scan.json").read_text())


def test_a_late_row_at_or_above_the_threshold_is_reported_and_the_exit_code_is_3(tmp_path, capsys):
    args = world(tmp_path, [("XC1", power(song(20))), ("XC2", copy_of(TEST_SONG)), ("XC3", power(song(21)))],
                 late=["XC2", "XC3"])
    code, printed, doc = scan(tmp_path, capsys, args)
    assert code == 3 and printed == "XC2\n"               # what drop_ids.txt takes: one id per line
    assert be.read_drop(_as_file(tmp_path, printed))[0] == {"XC2"}
    assert (doc["threshold"], doc["late_rows"], doc["late_rows_scored"]) == (0.0825, 2, 2)
    assert doc["late_rows_by_source"] == {be.XC: 2} and doc["late_rows_without_fingerprint"] == []
    assert doc["reference_fingerprints"] == {"val": 1, "test": 1, "ECO-test": 1, "frozen dev": 1}
    assert doc["held_recordings_without_fingerprint"] == {"val": 0, "test": 1}
    assert doc["held_xc_fingerprints_neither_val_nor_test_not_scored"] == 1
    assert doc["pairs_scored"] == 8                       # two late rows, four references
    [pair] = doc["pairs_at_or_above_threshold"]
    assert (pair["recording_id"], pair["reference_group"], pair["reference"]) == ("XC2", "test", sl.short("XC901"))
    assert pair["score"] > 0.5 and doc["late_ids_at_or_above_threshold"] == ["XC2"]
    assert doc["highest_scores_below_threshold"] == []    # a hit is not listed among the scores below it
    assert "XC901" not in (tmp_path / "scan.json").read_text()        # a held recording is never named by its id


def _as_file(tmp_path, text):
    path = tmp_path / "printed.txt"
    path.write_text(text)
    return path


def test_no_pair_at_the_threshold_gives_exit_code_0(tmp_path, capsys):
    args = world(tmp_path, [("XC1", power(song(20))), ("XC3", power(song(21)))], late=["XC3"])
    code, printed, doc = scan(tmp_path, capsys, args)
    assert code == 0 and printed == ""
    assert doc["pairs_at_or_above_threshold"] == [] and doc["late_ids_at_or_above_threshold"] == []
    assert (doc["late_rows"], doc["late_rows_scored"], doc["pairs_scored"]) == (1, 1, 4)


def test_frozen_rows_are_not_scored_as_late_rows(tmp_path, capsys):
    # XC1 is a copy of the val recording. As a frozen row it is no query; the same file as a late row is a hit.
    files = [("XC1", copy_of(VAL_SONG)), ("XC3", power(song(21)))]
    code, printed, doc = scan(tmp_path / "a", capsys, world(tmp_path / "a", files, late=["XC3"]))
    assert code == 0 and printed == "" and (doc["late_rows"], doc["pairs_scored"]) == (1, 4)
    args = world(tmp_path / "b", files, late=["XC1", "XC3"], frozen=FROZEN[1:])
    code, printed, doc = scan(tmp_path / "b", capsys, args)
    assert code == 3 and printed == "XC1\n" and (doc["late_rows"], doc["pairs_scored"]) == (2, 8)
    assert doc["pairs_at_or_above_threshold"][0]["reference_group"] == "val"


def test_each_reference_group_is_scored_and_a_dev_row_is_named_by_its_id(tmp_path, capsys):
    args = world(tmp_path, [("XC1", power(song(20))), ("XC4", copy_of(ECO_SONG)), ("XC5", copy_of(DEV_SONG)),
                            ("XC6", copy_of(8))], late=["XC4", "XC5", "XC6"])   # XC6: a frozen training row's song
    code, printed, doc = scan(tmp_path, capsys, args)
    assert code == 3 and printed == "XC4\nXC5\n"
    found = {(p["recording_id"], p["reference_group"], p["reference"]) for p in doc["pairs_at_or_above_threshold"]}
    assert found == {("XC4", "ECO-test", sl.short("eco_0001.wav")), ("XC5", "frozen dev", "INAT1_1")}


def test_a_late_row_with_no_fingerprint_is_listed_and_the_exit_code_is_2(tmp_path, capsys):
    files = [("XC1", power(song(20))), ("XC3", power(song(21)))]
    code, printed, doc = scan(tmp_path / "a", capsys, world(tmp_path / "a", files, late=["XC3", "XC7"]))
    assert code == 2 and printed == ""
    assert doc["late_rows_without_fingerprint"] == ["XC7"] and (doc["late_rows"], doc["late_rows_scored"]) == (2, 1)
    files.append(("XC2", copy_of(TEST_SONG)))                         # a hit is the stronger word
    code, printed, doc = scan(tmp_path / "b", capsys, world(tmp_path / "b", files, late=["XC2", "XC7"]))
    assert code == 3 and printed == "XC2\n" and doc["late_rows_without_fingerprint"] == ["XC7"]


def test_a_bioacoustica_tape_is_scored_through_both_of_its_fingerprints(tmp_path, capsys):
    args = world(tmp_path, [("XC1", power(song(20)))], late=[])
    root = tmp_path / "fp"
    store(root / "new_bioacoustica", [("BA3.wav", power(song(30))), ("BA4.wav", power(song(31))),
                                      ("BA5.wav", power(song(32)))])
    store(root / be.SPAN_STORE, [("BA3@35", copy_of(VAL_SONG))])      # the span that trains is the val recording
    write(tmp_path / "ba.csv", ["recording_id", "file_name"],
          [{"recording_id": f"BA{i}", "file_name": f"BA{i}.wav"} for i in (3, 4, 5)])
    write(tmp_path / "shards" / "spans.csv", ["recording_id", "span_start_s"],
          [{"recording_id": "BA3", "span_start_s": 35}, {"recording_id": "BA4", "span_start_s": 0},
           {"recording_id": "BA5", "span_start_s": 20}])              # BA5: its span has no fingerprint
    with open(tmp_path / "selection.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([f"BA{i}", be.BA, "train", 2] for i in (3, 4, 5))
    for flag, value in (("--bioacoustica", tmp_path / "ba.csv"), ("--bioacoustica-shards", tmp_path / "shards")):
        args[args.index(flag) + 1] = str(value)
    code, printed, doc = scan(tmp_path, capsys, args)
    assert code == 3 and printed == "BA3\n"
    assert (doc["late_rows"], doc["late_rows_scored"], doc["late_rows_without_fingerprint"]) == (3, 2, ["BA5"])
    assert doc["pairs_scored"] == 12                      # three fingerprints of two tapes, four references
    [pair] = doc["pairs_at_or_above_threshold"]
    assert (pair["recording_id"], pair["reference_group"]) == ("BA3", "val")


def test_every_pair_is_scored_where_the_candidate_search_would_score_twenty(tmp_path, capsys, monkeypatch):
    extra = [(f"XC{950 + i}", power(song(100 + i))) for i in range(30)]           # 30 more test recordings
    args = world(tmp_path, [("XC1", power(song(20))), ("XC3", power(song(21)))], late=["XC3"], held_extra=extra)
    seen = []
    scorer = fp.score_sets

    def spy(*a, pairs=None, **kw):
        seen.append(sum(len(v) for v in pairs.values()))
        return scorer(*a, pairs=pairs, **kw)
    monkeypatch.setattr(fp, "score_sets", spy)
    code, _, doc = scan(tmp_path, capsys, args)
    assert code == 0 and doc["reference_fingerprints"]["test"] == 31
    assert sum(seen) == doc["pairs_scored"] == 34         # 1 val + 31 test + 1 ECO-test + 1 frozen dev
    seen.clear()                                          # the screen's search, genus unknown: the 20 nearest
    keys = {"XC900", "XC901"} | {key for key, _ in extra}
    be.score_stores(tmp_path / "fp" / "new_xc", tmp_path / "fp" / "held_xc", {"XC3"}, keys, {}, {}, workers=1)
    capsys.readouterr()
    assert seen == [20]


def test_the_score_is_the_one_the_screen_gives_and_the_threshold_decides(tmp_path, capsys):
    files = [("XC1", power(song(20))), ("XC2", copy_of(TEST_SONG))]
    args = world(tmp_path, files, late=["XC2"])
    [(_, _, own, _)] = be.score_stores(tmp_path / "fp" / "new_xc", tmp_path / "fp" / "held_xc", {"XC2"}, {"XC901"},
                                       {"XC2": "Gryllus"}, {"XC901": "Gryllus"}, workers=1)
    code, _, doc = scan(tmp_path, capsys, args)
    assert code == 3 and doc["pairs_at_or_above_threshold"][0]["score"] == round(own, 4)
    assert own > 0.6
    above = (round(own, 4) + 1) / 2                       # a threshold over the copy's score: no hit, listed as close
    code, printed, doc = scan(tmp_path, capsys, args + ["--threshold", str(above)])
    assert code == 0 and printed == "" and doc["threshold"] == above and doc["pairs_at_or_above_threshold"] == []
    close = doc["highest_scores_below_threshold"]
    assert [(p["recording_id"], p["reference_group"]) for p in close] == [("XC2", "test")]


def test_a_missing_store_or_an_empty_selection_stops_the_scan(tmp_path):
    args = world(tmp_path, [("XC1", power(song(20))), ("XC3", power(song(21)))], late=["XC3"])
    missing = [x if x != str(tmp_path / "fp") else str(tmp_path / "nowhere") for x in args]
    with pytest.raises(SystemExit, match="no fingerprint store"):
        sl.main(missing)
    assert not (tmp_path / "nowhere").exists()            # a store that is not there is not made
    (tmp_path / "base.csv").write_text("recording_id,source,part\n")
    with pytest.raises(SystemExit, match="has no rows"):
        sl.main(args)


def test_no_table_of_the_held_sets_is_opened(tmp_path, capsys, monkeypatch):
    args = world(tmp_path, [("XC1", power(song(20))), ("XC3", power(song(21)))], late=["XC3"])
    opened = []
    real = open

    def watch(path, *a, **kw):
        opened.append(Path(str(path)).name)
        return real(path, *a, **kw)
    monkeypatch.setattr("builtins.open", watch)
    assert sl.main(args) == 0
    capsys.readouterr()
    tables = {name for name in opened if name.endswith(".csv") and name != "index.csv"}
    assert tables == {"selection.csv", "base.csv", "split.csv", "inat.csv"}
