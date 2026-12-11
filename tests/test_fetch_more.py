"""data/fetch_more.py and the second-round additions to the screen, the scan and the cache builder.

Synthetic throughout: invented names, ids and URLs; no network, no audio.

    uv run --offline --with pytest pytest tests/test_fetch_more.py -q
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT))
import build_expansion as be  # noqa: E402
import fetch_common as fc  # noqa: E402
import fetch_more as fm  # noqa: E402
import prepare_ext as px  # noqa: E402
import scan_late_rows as sl  # noqa: E402
from model import cache_ext as ce  # noqa: E402

DATASET = "cb6e66f1-3056-404d-a341-bb856762c57c"          # one of fetch_more.DATASETS
HOST = "s3.hpc.ut.ee"
CLASSES = ["Gryllus inventus", "Tettigonia fictiva"]
BY_KEY = {101: "Gryllus inventus", 102: "Tettigonia fictiva"}


def occurrence(key, species_key=101, creator="Mira Quell", licence="http://creativecommons.org/licenses/by-nc/4.0/",
               url=f"http://{HOST}/plutof-public/original/aaa", description="", recorded_by=None):
    return {"key": key, "species": BY_KEY.get(species_key, "Ignotus ignotus"), "speciesKey": species_key,
            "recordedBy": recorded_by if recorded_by is not None else creator, "eventDate": "2025-07-01T10:00Z",
            "decimalLatitude": 58.1, "decimalLongitude": 26.5, "countryCode": "EE", "genus": "Gryllus",
            "family": "Gryllidae", "occurrenceID": str(key), "basisOfRecord": "HUMAN_OBSERVATION",
            "media": [{"type": "Sound", "format": "audio/mpeg", "identifier": url, "license": licence,
                       "creator": creator, "rightsHolder": creator, "description": description},
                      {"type": "StillImage", "identifier": f"https://{HOST}/img"}]}


def rows_of(occs, held=("Held Person",), ok=True):
    return fm.gbif_rows(occs, DATASET, CLASSES, BY_KEY, fc.Held(list(held)), {}, {HOST: ok})


# ----------------------------------------------------------------------------- fetch_more

def test_licence_text_reads_urls_codes_and_the_plain_text_form():
    assert fm.licence_text("http://creativecommons.org/licenses/by-nc/4.0/") == "cc-by-nc"
    assert fm.licence_text("CC BY-NC (Attribution-Non-Commercial)") == "cc-by-nc"
    assert fm.licence_text("CC BY-NC-ND (Attribution-Non-Commercial-No Derivatives)") == "cc-by-nc-nd"
    assert fm.licence_text("Copyright Some Lab 2018") == "other"
    assert fm.licence_text("") == "none"


def test_https_url_keeps_listed_hosts_only():
    assert fm.https_url(f"http://{HOST}/a/b.mp3", (HOST,)) == f"https://{HOST}/a/b.mp3"
    assert fm.https_url("http://elsewhere.example/a.mp3", (HOST,)) == ""
    assert fm.https_url("", (HOST,)) == ""


def test_one_row_per_sound_file_with_the_file_licence_and_a_pending_status():
    rows = rows_of([occurrence(7)])
    assert len(rows) == 1                                   # the still image is not a row
    r = rows[0]
    assert r["recording_id"] == "GBIF7_1" and fc.ID_OK.match(r["recording_id"])
    assert r["status"] == "pending" and r["licence"] == "cc-by-nc"
    assert r["species_mapped"] == "Gryllus inventus" and r["species_match"] == "gbif species key"
    assert r["media_url"].startswith("https://") and r["source"] == "gbif"
    assert r["recordist_key"].startswith("gbif:cb6e66f1:")
    assert set(r) <= set(fm.GBIF_COLUMNS)                    # the download fills the rest


@pytest.mark.parametrize("change, status", [
    ({"species_key": 999}, "skipped_not_class"),
    ({"licence": "http://creativecommons.org/licenses/by-nc-nd/4.0/"}, "skipped_licence"),
    ({"url": "http://elsewhere.example/x.mp3"}, "skipped_no_file_link"),
    ({"creator": "Held Person"}, "held_recordist"),
])
def test_rows_that_are_not_fetched_say_why(change, status):
    assert rows_of([occurrence(8, **change)])[0]["status"] == status


def test_a_host_without_https_is_not_fetched():
    assert rows_of([occurrence(9)], ok=False)[0]["status"] == "skipped_http_only"


def test_a_held_name_in_recorded_by_is_held_even_when_the_creator_differs():
    r = rows_of([occurrence(10, creator="Mira Quell", recorded_by="Held Person")])[0]
    assert r["status"] == "held_recordist" and "held_recordist" in r["flags"]


def test_altered_audio_is_flagged_from_the_media_description():
    r = rows_of([occurrence(11, description="original recording 10 times slowed down")])[0]
    assert "altered_audio_mentioned" in r["flags"]
    assert "altered_audio_mentioned" not in rows_of([occurrence(12, description="500 Hz high-pass")])[0]["flags"]


# ----------------------------------------------------------------------------- the screen

def manifest_row(rid, **kw):
    r = {c: "" for c in fm.GBIF_COLUMNS}
    r.update(recording_id=rid, source="gbif", species_mapped="Gryllus inventus", date="2025-07-01", lat="58.1",
             lon="26.5", country="EE", licence="cc-by-nc", status="ok", file_name=f"{rid}.mp3", bytes="10",
             codec="mp3", sample_rate="48000", duration_s="12.0", recordist="Mira Quell",
             recordist_key="gbif:cb6e66f1:quell_m", rights_holder="Mira Quell")
    r.update(kw)
    return r


def test_gbif_is_a_login_source_with_its_own_store():
    assert be.GBIF in be.SOURCES and be.GBIF in be.LOGIN_SOURCES
    assert be.GBIF in be.COVERAGE and sl.STORE[be.GBIF] == "new_gbif"
    assert set(px.SOURCES) >= {"inat_late", "gbif_media"}
    assert px.ID_OK["gbif_media"].match("GBIF12_1") and px.ID_OK["inat_late"].match("INAT3_4")


def test_gbif_candidates_carry_the_account_the_names_and_the_store():
    c = be.gbif_candidates([manifest_row("GBIF1_1"), manifest_row("GBIF2_1", species_mapped="")])
    assert len(c) == 1                                       # a row on no class species is not a candidate
    c = c[0]
    assert c["source"] == be.GBIF and c["store"] == "new_gbif" and c["fp_key"] == "GBIF1_1.mp3"
    assert c["account"] == "gbif:cb6e66f1:quell_m" and c["has_user_name"] and c["persons"] == ["Mira Quell"]
    assert c["place"] is not None and c["day"] is not None


def test_a_platform_user_id_is_no_name_and_a_row_with_no_credit_is_its_own_account():
    c = be.gbif_candidates([manifest_row("GBIF3_1", recordist="User 12345"),
                            manifest_row("GBIF4_1", recordist="", recordist_key="")])
    assert not c[0]["has_user_name"] and c[0]["persons"] == []
    assert c[1]["account"] == "gbif:none/GBIF4_1"


def test_fingerprint_keys_of_gbif_rows_come_from_the_gbif_manifest(tmp_path):
    path = tmp_path / "gbif.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fm.GBIF_COLUMNS)
        w.writeheader()
        w.writerow(manifest_row("GBIF5_1"))
    rows = [{"recording_id": "GBIF5_1", "source": be.GBIF}]
    assert sl.fingerprints(rows, tmp_path / "none.csv", tmp_path / "none.csv", tmp_path / "none.csv", path) == \
        {"GBIF5_1": [("new_gbif", "GBIF5_1.mp3")]}
    with pytest.raises(SystemExit):
        sl.fingerprints(rows, tmp_path / "none.csv", tmp_path / "none.csv", tmp_path / "none.csv")


# ----------------------------------------------------------------------------- the cap across caches

def sel(rid, species, priority):
    return {"recording_id": rid, "source": "inaturalist", "part": "train", "priority": priority,
            "species": species}


def test_an_earlier_cache_s_used_rows_count_toward_the_cap_first():
    rows = [sel(f"INAT{i}_1", "Gryllus inventus", i) for i in range(4)] + [sel("INAT9_1", "Tettigonia fictiva", 0)]
    song = {r["recording_id"]: 2 for r in rows}
    got = {r["recording_id"]: r["reason"] for r in ce.choose(rows, song, {}, train_cap=3,
                                                              taken_before={"Gryllus inventus": 2})}
    assert [got[f"INAT{i}_1"] for i in range(4)] == [ce.USED, ce.OVER_CAP, ce.OVER_CAP, ce.OVER_CAP]
    assert got["INAT9_1"] == ce.USED
    full = ce.choose(rows, song, {}, train_cap=3, taken_before={"Gryllus inventus": 3})
    assert Counter(r["reason"] for r in full if r["species"] == "Gryllus inventus") == {ce.OVER_CAP: 4}


def test_read_cap_used_counts_used_train_rows_per_species(tmp_path):
    path = tmp_path / "used.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["recording_id", "species", "part", "used"])
        w.writeheader()
        w.writerows([{"recording_id": "a", "species": "Gryllus inventus", "part": "train", "used": "1"},
                     {"recording_id": "b", "species": "Gryllus inventus", "part": "train", "used": "0"},
                     {"recording_id": "c", "species": "Gryllus inventus", "part": "dev", "used": "1"},
                     {"recording_id": "d", "species": "Tettigonia fictiva", "part": "train", "used": "1"}])
    assert ce.read_cap_used([path]) == {"Gryllus inventus": 1, "Tettigonia fictiva": 1}
    assert ce.read_cap_used([path, path])["Gryllus inventus"] == 2
    assert ce.read_cap_used(None) == {}


# ----------------------------------------------------------------------------- attribution

def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_attribution_of_a_gbif_cache_reads_the_file_credit_and_refuses_a_key(tmp_path):
    import make_attribution_more as mam
    cache = write_rows(tmp_path / "cache.csv", [{"recording_id": "GBIF1_1", "species": "Gryllus inventus",
                                                 "source": "gbif", "part": "train"}])
    meta = write_rows(tmp_path / "meta.csv", [{"recording_id": "GBIF1_1", "licence": "cc-by-nc",
                                               "rights_holder": "Mira Quell",
                                               "source_record_url": "https://www.gbif.org/occurrence/1"}])
    cols = ["recording_id", "licence", "rights_holder", "source_record_url"]
    rows = mam.build({"gbif": ("gbif", cache, meta, cols, mam.gbif_credit)})
    assert rows == [{"recording_id": "GBIF1_1", "source": "gbif", "species": "Gryllus inventus", "licence": "cc-by-nc",
                     "rights_holder": "Mira Quell", "url": "https://www.gbif.org/occurrence/1", "part": "train"}]
    write_rows(meta, [{"recording_id": "GBIF1_1", "licence": "cc-by-nc", "rights_holder": "gbif:cb6e66f1:quell_m",
                       "source_record_url": ""}])
    with pytest.raises(ValueError):
        mam.build({"gbif": ("gbif", cache, meta, cols, mam.gbif_credit)})
    write_rows(meta, [{"recording_id": "GBIF1_1", "licence": "cc-by-nd", "rights_holder": "Mira Quell",
                       "source_record_url": ""}])
    with pytest.raises(ValueError):
        mam.build({"gbif": ("gbif", cache, meta, cols, mam.gbif_credit)})
    assert "gbif" not in __import__("make_attribution").SOURCES     # the borrowed table entry is put back


# ----------------------------------------------------------------------------- D41

def test_inat_fetching_is_refused_under_d41():
    for step in ("list", "download"):
        with pytest.raises(SystemExit, match="D41"):
            fm.main(["inat", step])
    assert not hasattr(fm, "cmd_inat_list") and not hasattr(fm, "inat_pages")     # the ungated lister is gone


def test_only_hosts_that_pass_the_check_are_fetched_from():
    import source_policy as sp
    listing = [{"status": "pending", "media_url": f"https://{HOST}/plutof-public/original/a.mp3"},
               {"status": "pending", "media_url": "https://blocked.example/a.mp3"}]
    seen = {}

    def check(host, paths):
        seen[host] = paths
        return sp.Verdict(host, host == HOST, [] if host == HOST else ["terms not read"], interval_s=3.0)
    hosts, interval = fm.allowed_hosts((HOST, "blocked.example"), listing, check=check)
    assert hosts == (HOST,) and interval == 3.0
    assert seen[HOST] == ("/plutof-public/original/a.mp3",)       # the path of a file the host serves


# ----------------------------------------------------------------------------- Wikimedia Commons

PAGE = """<html><script>RLCONF={"wgTitle":"Gryllus inventus 20190704-213015 meadow.wav","wgArticleId":4242};</script>
<a href="/wiki/Category:Audio_files_of_Gryllus_inventus">x</a>
<table><tr><td id="fileinfotpl_desc" class="fileinfo-paramfield">Description</td><td>Calling song, 21 °C</td></tr>
<tr><td id="fileinfotpl_date" class="fileinfo-paramfield">Date</td><td>4 July 2019</td></tr>
<tr><td id="fileinfotpl_src" class="fileinfo-paramfield">Source</td><td>Own work</td></tr>
<tr><td id="fileinfotpl_aut" class="fileinfo-paramfield">Author</td><td><a>Mira Quell</a></td></tr></table>
<span class="geo">x</span><a data-lat="46.5" data-lon="7.25">map</a>
<a href="https://upload.wikimedia.org/wikipedia/commons/a/ab/Gryllus_inventus.wav?utm_source=x" class="internal">f</a>
<span class="licensetpl&#95;short">CC BY-SA 4.0</span><span class="licensetpl&#95;short">GFDL</span></html>"""


def test_a_commons_page_gives_its_fields():
    p = fm.parse_commons_page(PAGE)
    assert p["title"].startswith("Gryllus inventus") and p["page_id"] == "4242"
    assert p["url"] == "https://upload.wikimedia.org/wikipedia/commons/a/ab/Gryllus_inventus.wav"
    assert (p["lat"], p["lon"]) == ("46.5", "7.25") and p["author"] == "Mira Quell" and p["origin"] == ""
    assert fm.commons_species_name(p) == "Gryllus inventus"
    assert fm.parse_date(p["date_text"], p["title"]) == ("2019-07-04", "21:30")


@pytest.mark.parametrize("names, code", [(["CC BY-SA 4.0", "GFDL"], "cc-by-sa"), (["CC BY 3.0", "CC BY-SA 3.0"], "cc-by"),
                                         (["CC BY-NC-ND 4.0"], "cc-by-nc-nd"), (["GFDL"], "none"), (["CC0"], "cc0")])
def test_commons_licence_takes_the_most_open_d5_licence(names, code):
    assert fm.commons_licence(names) == code


def commons_row(page_html=PAGE, held=("Held Person",)):
    p = fm.parse_commons_page(page_html)
    return fm.commons_rows([p], CLASSES, BY_KEY, {}, fc.Held(list(held)), {})[0]


def test_a_commons_row_is_pending_with_the_page_credit_and_a_temperature_from_the_title():
    r = commons_row(PAGE.replace("meadow.wav", "21C meadow.wav"))
    assert r["recording_id"] == "WMC4242" and fc.ID_OK.match(r["recording_id"]) and r["status"] == "pending"
    assert r["licence"] == "cc-by-sa" and r["recordist"] == "Mira Quell" and r["species_mapped"] == "Gryllus inventus"
    assert r["temperature_text"] == "21 °C" and set(r) <= set(fm.COMMONS_COLUMNS)


@pytest.mark.parametrize("change, status", [
    (("Own work", "BioAcoustica"), "skipped_copy_of_bioacoustica"),
    (("Own work", "from xeno-canto"), "skipped_copy_of_xeno_canto"),
    (("Mira Quell", "Held Person"), "held_recordist"),
    (("CC BY-SA 4.0", "CC BY-ND 4.0"), "skipped_licence"),
    (("Audio_files_of_Gryllus_inventus", "Audio_files_of_Ignotus_ignotus"), "skipped_not_class"),
])
def test_commons_rows_that_are_not_fetched_say_why(change, status):
    page = PAGE.replace(*change)
    if "Ignotus" in change[1]:
        page = page.replace("Gryllus inventus 2019", "Unknown sound 2019")
    assert commons_row(page)["status"] == status


def test_a_slowed_commons_file_is_flagged_as_altered():
    assert "altered_audio_mentioned" in commons_row(PAGE.replace("meadow.wav", "x4.wav"))["flags"]


# ----------------------------------------------------------------------------- the gate cannot be skipped

def blocking_check(calls):
    import source_policy as sp

    def check(host, paths):
        calls.append(host)
        return sp.Verdict(host, False, ["blocked by the test"])
    return check


def no_network(*a, **k):
    pytest.fail(f"a network call ran without the D41 check allowing it: {a[:2]}")


def write_listing(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "listing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fm.GBIF_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_download_asks_nothing_of_a_blocked_host(tmp_path):
    write_listing(tmp_path, [manifest_row("GBIF1_1", status="pending",
                                          media_url=f"https://{HOST}/plutof-public/original/a.mp3")])
    calls = []
    with pytest.raises(SystemExit, match="D41"):
        fm.cmd_download(tmp_path, (HOST,), fm.GBIF_COLUMNS, workers=1, interval=1.0, check=blocking_check(calls),
                        downloader=no_network)
    assert calls == [HOST]


def test_download_passes_only_allowed_hosts_and_their_rows_to_the_downloader(tmp_path):
    import source_policy as sp
    write_listing(tmp_path, [
        manifest_row("GBIF1_1", status="pending", media_url=f"https://{HOST}/plutof-public/original/a.mp3"),
        manifest_row("GBIF2_1", status="pending", media_url="https://blocked.example/b.mp3")])
    got = {}

    class Recorder:
        done = failed = bytes = 0

        def __init__(self, out, hosts, **kw):
            got["hosts"] = hosts

        def run(self, listing):
            got["ids"] = [r["recording_id"] for r in listing]

    def check(host, paths):
        return sp.Verdict(host, host == HOST, [] if host == HOST else ["blocked by the test"])
    fm.cmd_download(tmp_path, (HOST, "blocked.example"), fm.GBIF_COLUMNS, workers=1, interval=1.0, check=check,
                    downloader=Recorder)
    assert got == {"hosts": (HOST,), "ids": ["GBIF1_1"]}


def gbif_stubs(occs):
    project = lambda: (CLASSES, fc.Held(["Held Person"]), {}, BY_KEY, {})   # noqa: E731
    pages = lambda dataset, out_dir, lim: occs                                # noqa: E731
    return project, pages


def test_gbif_list_stops_before_any_request_when_the_api_host_is_blocked(tmp_path):
    calls = []
    project, _ = gbif_stubs([])
    with pytest.raises(SystemExit, match="D41 api.gbif.org"):
        fm.cmd_gbif_list(None, out=tmp_path, check=blocking_check(calls), probe=no_network, pages=no_network,
                         proj=project, datasets={DATASET: fm.DATASETS[DATASET]})
    assert calls == ["api.gbif.org"]


def test_gbif_list_never_probes_a_blocked_file_host(tmp_path):
    import source_policy as sp
    calls = []

    def check(host, paths):
        calls.append((host, paths))
        return sp.Verdict(host, host == "api.gbif.org", [] if host == "api.gbif.org" else ["blocked by the test"])
    project, pages = gbif_stubs([occurrence(21)])
    fm.cmd_gbif_list(None, out=tmp_path, check=check, probe=no_network, pages=pages, proj=project,
                     datasets={DATASET: fm.DATASETS[DATASET]})
    assert calls == [("api.gbif.org", ("/v1/occurrence/search",)), (HOST, ("/plutof-public/original/aaa",))]
    rows = fm.read_csv(tmp_path / "listing.csv")
    assert [r["status"] for r in rows] == ["skipped_d41"]


def test_gbif_list_probes_an_allowed_file_host_after_its_check(tmp_path):
    import source_policy as sp
    order = []

    def check(host, paths):
        order.append(("check", host))
        return sp.Verdict(host, True)

    def probe(host, url):
        order.append(("probe", host))
        return True
    project, pages = gbif_stubs([occurrence(22)])
    fm.cmd_gbif_list(None, out=tmp_path, check=check, probe=probe, pages=pages, proj=project,
                     datasets={DATASET: fm.DATASETS[DATASET]})
    assert order == [("check", "api.gbif.org"), ("check", HOST), ("probe", HOST)]
    assert [r["status"] for r in fm.read_csv(tmp_path / "listing.csv")] == ["pending"]
