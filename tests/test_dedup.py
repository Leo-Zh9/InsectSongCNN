"""data/dedup.py and the pass-file gate in model/cache_ext.py. Invented ids, names and places; no audio, no network.

    uv run --offline --with pytest pytest tests/test_dedup.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT))
import dedup as dd  # noqa: E402


def rec(rid, cache="held", kind="xc", species="Gryllus inventus", recordist="Mira Quell", date="2024-07-01",
        time="21:30", lat=47.0, lon=8.0, duration=60.0, store="", key="", pcm="", split="train", **text):
    m = {"recording_id": rid, "species": species, "recordist": recordist, "date": date, "time": time,
         "lat": str(lat) if lat is not None else "", "lon": str(lon) if lon is not None else "",
         "duration_s": str(duration), **text}
    return dd.make_rec(rid, cache, kind, m, store, key, pcm, split)


def test_canonical_ids_read_mirrors_and_hashes():
    ids = dd.canonical_ids("WMC77", ["copied from https://xeno-canto.org/123456 and bio.acousti.ca/node/4242",
                                     "see https://www.inaturalist.org/observations/987"], sha="ABC")
    assert {"WMC77", "XC123456", "BA4242", "INATOBS987", "SHA:abc"} <= ids
    assert "INATOBS55" in dd.canonical_ids("INAT55_9") and "GBIFOCC31" in dd.canonical_ids("GBIF31_2")


def test_a_mirror_of_a_held_file_is_a_duplicate_by_id():
    held = [rec("XC123456"), rec("BA4242", kind="ba")]
    cand = rec("GBIF9_1", cache="new", kind="gbif", recordist="Someone Else", notes="from xeno-canto XC123456")
    rows = dd.check([cand], held)
    assert rows[0]["verdict"] == "duplicate" and rows[0]["kind"] == "id" and rows[0]["held_id"] == "XC123456"


def test_the_same_file_by_hash_is_a_duplicate():
    held = [rec("INAT1_1", kind="inat", sha256="f00d")]
    cand = rec("WMC5", cache="new", kind="commons", recordist="Other Person", sha256="F00D")
    assert dd.check([cand], held)[0]["kind"] == "id"


def test_content_hits_need_d30_evidence_against_training_and_none_against_held_out():
    held = [rec("XC1", cache="xc"), rec("INAT3_1", cache="inat", kind="inat", recordist="Third One", lat=10.0),
            rec("INAT4_1", cache="inat", kind="inat", recordist="Dev One", lat=-60.0, split="dev")]
    cand = rec("GBIF2_1", cache="new", recordist="Other Person", date="2020-01-01", lat=-30.0)
    hit = lambda *c: dd.check([cand], held, content={"GBIF2_1": list(c)})[0]      # noqa: E731
    assert hit(("xc", "XC1", 0.09))["verdict"] == "pass"                      # chance: date and place disagree
    assert hit(("xc", "XC1", 0.09), ("inat", "INAT3_1", 0.31))["held_id"] == "INAT3_1"
    assert hit(("ECO-test", "ab12cd34", 0.0826))["kind"] == "content"         # a lone hit on held-out removes
    assert hit(("inat", "INAT4_1", 0.0826))["kind"] == "content"             # and on a frozen dev row
    near = rec("GBIF4_1", cache="new", recordist="Other Person", date="2024-07-03", lat=47.1)
    assert dd.check([near], held, content={"GBIF4_1": [("xc", "XC1", 0.09)]})[0]["kind"] == "content"


@pytest.mark.parametrize("change, why", [({"date": "2024-07-02", "lat": -30.0}, "dates within"),
                                         ({"date": "2019-01-01", "lat": 47.2}, "places within"),
                                         ({"date": "", "lat": 47.0}, "places within"),
                                         ({"date": "2024-06-29", "lat": None, "lon": None}, "dates within")])
def test_a_reencoded_copy_of_a_training_recording_is_refused_on_date_or_place(change, why):
    """A re-encode scores as low as 0.27, under the 0.30 bar; D30 removes it when date or place agrees."""
    held = [rec("XC1", cache="xc")]
    copy = rec("GBIF7_1", cache="new", kind="gbif", recordist="Uploader Two", **change)
    row = dd.check([copy], held, content={"GBIF7_1": [("xc", "XC1", 0.27)]})[0]
    assert row["verdict"] == "duplicate" and row["kind"] == "content" and why in row["detail"]
    apart = rec("GBIF8_1", cache="new", kind="gbif", recordist="Uploader Two", date="2019-01-01", lat=-30.0)
    assert dd.check([apart], held, content={"GBIF8_1": [("xc", "XC1", 0.27)]})[0]["verdict"] == "pass"
    obscured = dict(rec("INAT9_1", cache="new", kind="inat", recordist="Uploader Three", date="2019-01-01",
                        lat=47.4), obscured=True)                              # 45 km off, obscured: 55 km counts
    assert dd.check([obscured], held, content={"INAT9_1": [("xc", "XC1", 0.27)]})[0]["kind"] == "content"


def test_the_same_decoded_audio_is_a_duplicate_by_id_even_against_held_out():
    held = [rec("XC1", cache="xc", pcm="ab" * 32 + ":100"), rec("XC9", cache="fold1", split="test",
                                                                  species="", recordist="", date="",
                                                                  pcm="cd" * 32 + ":5")]
    same = rec("INAT11_1", cache="new", kind="inat", recordist="Other Person", date="2001-01-01",
               pcm="AB" * 32 + ":100")
    other_len = rec("INAT12_1", cache="new", kind="inat", recordist="Other Person", pcm="ab" * 32 + ":101")
    test_copy = rec("GBIF13_1", cache="new", kind="gbif", recordist="Other Person", pcm="cd" * 32 + ":5")
    rows = dd.check([same, other_len, test_copy], held)
    assert [(r["verdict"], r["held_id"]) for r in rows] == [("duplicate", "XC1"), ("pass", ""),
                                                             ("duplicate", "XC9")]


def test_one_session_uploaded_twice_is_a_duplicate():
    held = [rec("INAT10_1", kind="inat", time="21:30", duration=60)]
    twin = rec("GBIF11_1", cache="new", time="21:30", duration=61, lat=47.001, lon=8.001)
    assert dd.check([twin], held)[0]["kind"] == "session"                       # no fingerprint: same start, length
    cut = rec("GBIF15_1", cache="new", time="21:30", duration=20)
    assert dd.check([cut], held)[0]["verdict"] == "pass"                        # another cut of the evening
    assert dd.check([cut], held, score=lambda a, b: 0.6)[0]["kind"] == "session"


def test_own_source_citations_and_sibling_sounds_are_not_id_matches():
    held = [rec("XC500"), rec("INAT7_1", kind="inat", recordist="Other Person")]
    cites = rec("XC501", cache="new", kind="xc", recordist="Third One", remarks="same individual as XC500")
    sibling = rec("INAT7_2", cache="new", kind="inat", recordist="Fourth One")
    assert [r["verdict"] for r in dd.check([cites, sibling], held)] == ["pass", "pass"]
    mirror = rec("INAT9_1", cache="new", kind="inat", recordist="Fifth One", description="also on XC500")
    assert dd.check([mirror], held)[0]["kind"] == "id"


@pytest.mark.parametrize("change", [{"date": "2024-07-02"}, {"lat": 47.05}, {"species": "Tettigonia fictiva"},
                                    {"recordist": "Other Person"}, {"lat": None, "lon": None}])
def test_a_different_session_is_not_matched(change):
    held = [rec("INAT10_1", kind="inat")]
    cand = rec("GBIF12_1", cache="new", **{"time": "21:30", **change})
    assert dd.check([cand], held)[0]["verdict"] == "pass"


def test_same_session_later_clip_needs_the_fingerprint():
    held = [rec("INAT10_1", kind="inat", time="21:00", duration=60)]
    later = rec("GBIF13_1", cache="new", time="22:30", duration=60)
    assert dd.check([later], held, score=lambda a, b: 0.12)[0]["verdict"] == "pass"
    assert dd.check([later], held, score=lambda a, b: 0.5)[0]["kind"] == "session"
    untimed = rec("GBIF14_1", cache="new", time="")
    assert dd.check([untimed], held, score=lambda a, b: None)[0]["verdict"] == "pass"


def test_the_held_copy_is_kept():
    g = [("gbif", "GBIF1_1"), ("xc", "XC5"), ("inat", "INAT2_1")]
    assert dd.keep_first(g) == ("xc", "XC5")
    g2 = g + [("fold1", "XC7")]
    assert dd.keep_first(g2, {("fold1", "XC7"): "test"}) == ("fold1", "XC7")     # the held-out copy stays
    assert dd.keep_first(g, {("gbif", "GBIF1_1"): "dev"}) == ("gbif", "GBIF1_1")  # a dev row before any train row
    assert sorted(map(len, dd.group_pairs([(1, 2), (2, 3), (4, 5)]))) == [2, 3]


def test_the_audit_reads_ids_sessions_and_the_screens_match_files(tmp_path):
    recs = [rec("XC123", cache="xc", store="new_xc", key="XC123"),
            rec("WMC1", cache="gbif", kind="gbif", recordist="Other Person", notes="xeno-canto.org/123"),
            rec("INAT5_1", cache="inat", kind="inat", recordist="Third One", store="new_inat", key="INAT5_1.wav",
                date="2023-05-05"),
            rec("GBIF6_1", cache="gbif", kind="gbif", recordist="Fourth One", store="new_gbif", key="GBIF6_1.mp3",
                date="2023-05-06"),
            rec("INAT7_1", cache="inat", kind="inat", recordist="Twin", date="2022-06-06", time="20:00",
                store="new_inat", key="INAT7_1.wav", lat=10.0),
            rec("INAT8_1", cache="inat_late", kind="inat", recordist="Twin", date="2022-06-06", time="20:00",
                lat=10.0),
            rec("INAT9_1", cache="inat_late", kind="inat", recordist="Twin", date="2022-06-06", time="20:00",
                duration=10, lat=10.0)]
    with open(tmp_path / "matches_new_inat__new_gbif.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "score", "lag_s"])
        w.writerow(["INAT5_1.wav", "GBIF6_1.mp3", "0.4", "0"])
        w.writerow(["INAT5_1.wav", "GBIF6_1.mp3", "0.05", "0"])
    with open(tmp_path / "matches_new_inat__new_inat.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "score", "lag_s"])
        w.writerow(["INAT5_1.wav", "INAT7_1.wav", "0.1", "0"])
    res = dd.audit(recs, prints=None, matches=tmp_path)
    assert [(a[1], b[1]) for a, b, _ in res["id"]] == [("WMC1", "XC123")]
    assert [(a[1], b[1]) for a, b, _ in res["content"]] == [("GBIF6_1", "INAT5_1")]
    assert [(a[1], b[1]) for a, b, _ in res["session"]] == [("INAT7_1", "INAT8_1")]
    assert [(a[1], b[1]) for a, b, _ in res["content_chance"]] == [("INAT5_1", "INAT7_1")]


def test_fold1_rows_are_read_without_their_temperature(tmp_path):
    path = tmp_path / "records.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "species", "temperature_c", "recordist", "date"])
        w.writerow(["XC1", "Gryllus inventus", "21.5", "Mira Quell", "2024-01-01"])
        w.writerow(["XC2", "Gryllus inventus", "99.9", "Held Person", "2024-01-02"])
    got = dd.read_cols(path, want_ids={"XC1"})
    assert list(got) == ["XC1"] and "temperature_c" not in got["XC1"]


# ----------------------------------------------------------------------------- the pass file gate

def pass_file(tmp_path, rows):
    p = tmp_path / "pass.csv"
    dd.write_pass(p, rows, "0" * 64)
    return p


def test_require_pass_refuses_missing_unchecked_and_duplicate_rows(tmp_path):
    with pytest.raises(SystemExit, match="no pass file"):
        dd.require_pass(["A1"], None)
    p = pass_file(tmp_path, [{"recording_id": "A1", "verdict": "pass"}, {"recording_id": "A2", "verdict": "duplicate"}])
    with pytest.raises(SystemExit, match="1 ids not checked"):
        dd.require_pass(["A1", "A3"], p)
    with pytest.raises(SystemExit, match="1 duplicates"):
        dd.require_pass(["A1", "A2"], p)
    dd.require_pass(["A1"], p)


def selection(tmp_path, ids):
    p = tmp_path / "selection.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "source", "part", "priority", "species", "unit", "licence", "lossless"])
        for i in ids:
            w.writerow([i, "newsrc", "train", 0, "Gryllus inventus", "u", "cc-by", 1])
    return p


def test_cache_ext_does_not_cache_unfiltered(tmp_path, monkeypatch):
    from model import cache_ext as ce

    def no_caching(*a, **k):
        pytest.fail("caching proceeded without the duplicate filter")
    monkeypatch.setattr(ce, "build", no_caching)
    monkeypatch.setattr(ce, "class_species", lambda: ["Gryllus inventus"])
    sel = selection(tmp_path, ["A1", "A2"])
    args = ["--name", "newsrc", "--shards", str(tmp_path), "--selection", str(sel), "--out", str(tmp_path / "v4")]
    with pytest.raises(SystemExit, match="dedup"):
        ce.main(args)
    p = pass_file(tmp_path, [{"recording_id": "A1", "verdict": "pass"}, {"recording_id": "A2", "verdict": "duplicate"}])
    with pytest.raises(SystemExit, match="dedup"):
        ce.main(args + ["--dedup-pass", str(p)])


def test_cache_ext_builds_when_every_row_passed_or_the_cache_is_held(tmp_path, monkeypatch):
    from model import cache_ext as ce
    built = []
    monkeypatch.setattr(ce, "build", lambda *a, **k: built.append(a[0]) or {})
    monkeypatch.setattr(ce, "check", lambda *a, **k: None)
    monkeypatch.setattr(ce, "class_species", lambda: ["Gryllus inventus"])
    monkeypatch.setattr(ce, "split_ids", lambda: set())
    sel = selection(tmp_path, ["A1"])
    p = pass_file(tmp_path, [{"recording_id": "A1", "verdict": "pass"}])
    ce.main(["--name", "newsrc", "--shards", str(tmp_path), "--selection", str(sel), "--out", str(tmp_path / "v4"),
             "--dedup-pass", str(p)])
    held = tmp_path / "held"
    held.mkdir()
    (held / "records.csv").write_text("recording_id\nA1\n")
    ce.main(["--name", "newsrc", "--shards", str(tmp_path), "--selection", str(sel), "--out", str(held)])
    assert built == ["newsrc", "newsrc"]


def test_cache_ext_checks_rows_added_to_an_existing_cache(tmp_path, monkeypatch):
    """An --out that already holds records.csv skips the filter only when the selection is exactly its ids."""
    from model import cache_ext as ce
    built = []
    monkeypatch.setattr(ce, "check", lambda *a, **k: None)
    monkeypatch.setattr(ce, "class_species", lambda: ["Gryllus inventus"])
    monkeypatch.setattr(ce, "split_ids", lambda: set())
    held = tmp_path / "held"
    held.mkdir()
    (held / "records.csv").write_text("recording_id\nA1\n")
    sel = selection(tmp_path, ["A1", "A2"])
    args = ["--name", "newsrc", "--shards", str(tmp_path), "--selection", str(sel), "--out", str(held)]

    def no_caching(*a, **k):
        pytest.fail("a row was added to a held cache without the duplicate filter")
    monkeypatch.setattr(ce, "build", no_caching)
    with pytest.raises(SystemExit, match="dedup"):
        ce.main(args)
    dup = pass_file(tmp_path, [{"recording_id": "A2", "verdict": "duplicate"}])
    with pytest.raises(SystemExit, match="dedup"):
        ce.main(args + ["--dedup-pass", str(dup)])
    monkeypatch.setattr(ce, "build", lambda *a, **k: built.append(a[0]) or {})
    ok = pass_file(tmp_path, [{"recording_id": "A2", "verdict": "pass"}])
    ce.main(args + ["--dedup-pass", str(ok)])
    assert built == ["newsrc"]


def test_the_audit_scores_held_out_rows_and_reports_split_crossings():
    """Fold-1 x fold-1, ECO x ECO and ECO x fold-1 pairs are audited; a held-out pair needs no date or place."""
    recs = [rec("XC1", cache="fold1", kind="fold1", store="xc_train", key="XC1"),
            rec("XC2", cache="fold1", kind="fold1", split="test", species="", recordist="", date="", lat=None,
                lon=None, store="held_xc", key="XC2"),
            rec("ECO5", cache="eco", kind="eco", recordist="Eco Person", date="2010-01-01", lat=-20.0,
                store="eco_train", key="ECO5"),
            rec("ECO6", cache="eco", kind="eco", recordist="Eco Person", date="2010-01-01", lat=-20.0, time="",
                store="eco_train", key="ECO6", pcm="ef" * 32 + ":9"),
            rec("ECO7", cache="eco", kind="eco", split="ECO-test", species="", recordist="", date="", lat=None,
                lon=None, pcm="ef" * 32 + ":9")]
    by = {r["rid"]: r for r in recs}
    hits = [(by["ECO5"], by["XC2"], 0.09),                 # ECO train against fold-1 test: crosses
            (by["XC1"], by["ECO5"], 0.09)]                 # two training rows far apart: chance
    res = dd.audit(recs, hits=hits)
    assert "id" not in res                                     # ECO6/ECO7 (same decoded audio) crosses
    assert [(a[1], b[1]) for a, b, _ in res["held_out_hit"]] == [("ECO5", "XC2"), ("ECO6", "ECO7")]
    assert [(a[1], b[1]) for a, b, _ in res["content_chance"]] == [("ECO5", "XC1")]
    split = {(r["cache"], r["rid"]): r["split"] for r in recs}
    assert dd.crosses(split[("eco", "ECO5")], split[("fold1", "XC2")])
    assert not dd.crosses(split[("eco", "ECO5")], split[("fold1", "XC1")])


def test_a_locked_test_row_of_records_csv_is_never_read(tmp_path, monkeypatch):
    """read_cols refuses data/records.csv for a locked test row, and refuses it without an id list."""
    from model import baselines
    monkeypatch.setattr(baselines, "locked_test_ids", lambda: {"XC2"})
    path = tmp_path / "records.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "species"])
        w.writerows([["XC1", "Gryllus inventus"], ["XC2", "Gryllus hidden"]])
    monkeypatch.setattr(dd, "RECORDS", path)
    with pytest.raises(SystemExit, match="locked test"):
        dd.read_cols(path, want_ids={"XC2"})
    with pytest.raises(SystemExit, match="locked test"):
        dd.read_cols(path)
    assert dd.read_cols(path, want_ids={"XC1"})["XC1"]["species"] == "Gryllus inventus"
    other = tmp_path / "other.csv"
    other.write_text(path.read_text())
    assert "XC2" in dd.read_cols(other)                        # any other manifest is read as before


def test_the_guard_takes_the_lock_from_baselines():
    from model import baselines
    assert dd.locked_ids() == baselines.locked_test_ids()
    if baselines.lock_files():
        test_id = next(i for i in sorted(baselines.locked_test_ids()))
        with pytest.raises(SystemExit, match="locked test"):
            dd.read_cols(dd.RECORDS, want_ids={test_id})       # refused before the file is opened


def test_a_chain_of_pairs_does_not_pull_rows_into_the_removals():
    """xc:XC1 - inat:B - gbif:C: B goes (it copies XC1, which stays); C is linked only to B, so C stays."""
    a, b, c = ("xc", "XC1"), ("inat", "INAT2_1"), ("gbif", "GBIF3_1")
    assert dd.direct_removals([(a, b), (b, c)]) == {b: a}
    t, x = ("fold1", "XC9"), ("eco", "ECO5")                     # a held-out row stays, its direct copy goes
    assert dd.direct_removals([(x, t)], {t: "test", x: "train"}) == {x: t}
    v = ("fold1", "XC8")                                           # two held-out rows: neither is proposed
    assert dd.direct_removals([(t, v)], {t: "test", v: "val"}) == {}


def test_split_crossing_pairs_are_labelled_held_out_hits():
    recs = [rec("XC1", cache="fold1", kind="fold1"),
            rec("XC2", cache="fold1", kind="fold1", split="val", species="", recordist="", date="", lat=None,
                lon=None)]
    by = {r["rid"]: r for r in recs}
    res = dd.audit(recs, hits=[(by["XC1"], by["XC2"], 0.09)])
    assert [(a[1], b[1]) for a, b, _ in res["held_out_hit"]] == [("XC1", "XC2")] and "content" not in res
