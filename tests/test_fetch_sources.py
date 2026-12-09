"""The pure parts of data/fetch_common.py, data/fetch_inat.py and data/fetch_bioacoustica.py. No network."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import fetch_bioacoustica as ba  # noqa: E402
import fetch_common as fc  # noqa: E402
import fetch_inat as inat  # noqa: E402

HELD = fc.Held({"H.-G. Brandl", "Bram Dekkers", "Rodé Alban", "Leander", "Silas Turner", "Zoltán Bérces",
                "Lucien VASSEUR, Agnès DELORME", "CARLO_BENASSI"})


# ---------------------------------------------------------------- licences

def test_licence_codes_from_urls_and_short_codes():
    assert fc.licence_code("http://creativecommons.org/licenses/by-nc/4.0/") == "cc-by-nc"
    assert fc.licence_code("https://creativecommons.org/licenses/by-sa/4.0/legalcode") == "cc-by-sa"
    assert fc.licence_code("http://creativecommons.org/publicdomain/zero/1.0/") == "cc0"
    assert fc.licence_code("cc-by-nc-sa") == "cc-by-nc-sa"
    assert fc.licence_code("CC0") == "cc0"
    assert fc.licence_code("cc-by-nc-nd") == "cc-by-nc-nd"
    assert fc.licence_code("http://creativecommons.org/licenses/by-nd/4.0/") == "cc-by-nd"


def test_licence_missing_or_unknown_is_never_allowed():
    assert fc.licence_code("") == "none" and fc.licence_code(None) == "none"
    assert fc.licence_code("All rights reserved") == "other"
    assert fc.licence_code("Copyright Borror Lab") == "other"
    for bad in ("none", "other", "cc-by-nd", "cc-by-nc-nd"):
        assert not fc.licence_ok(bad)
    for good in ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"):
        assert fc.licence_ok(good)


# ---------------------------------------------------------------- held recordists

def test_held_by_key_tokens_subset_and_initials():
    assert HELD.match("Bram Dekkers")[0] == "held"
    assert HELD.match("zoltan berces")[0] == "held"                      # accents and case
    assert HELD.match("Hans-Georg Brandl")[:2] == ("held", "H.-G. Brandl")
    assert HELD.match("Alban Rodé Marchand")[:2] == ("held", "Rodé Alban")
    assert HELD.match("Alban Rodé")[0] == "held"                         # word order
    assert HELD.match("carlobenassi", login=True)[0] == "held"
    assert HELD.match("Agnès Delorme")[:2] == ("held", "Lucien VASSEUR, Agnès DELORME")   # joint credit


def test_another_given_name_with_a_held_surname_is_only_possible():
    verdict, name, rule = HELD.match("Wim Dekkers")
    assert (verdict, name) == ("possible", "Bram Dekkers") and "other given names" in rule


def test_possible_is_loose_and_empty_names_match_nothing():
    assert HELD.match("John Turner")[0] == "possible"
    assert HELD.match("Leander Wilson")[0] == "possible"                  # held one-word name as a token
    assert HELD.match("pageturner22", login=True)[0] == "possible"
    assert HELD.match("pageturner22")[0] == ""                            # the substring rule is for logins only
    assert HELD.match("Rupert H")[0] == ""                               # a one-letter token proves nothing
    assert HELD.match("")[0] == "" and HELD.match("   ")[0] == ""
    assert HELD.match("Derek R. Rolfe")[0] == ""


def test_given_names_compatible():
    assert fc.given_compatible(["h", "g"], ["hans", "georg"])
    assert fc.given_compatible(["s"], ["stanislas"])
    assert not fc.given_compatible(["wim"], ["bram"])
    assert not fc.given_compatible(["sam"], ["silas"])
    assert not fc.given_compatible([], ["bram"])


def test_login_that_is_a_one_word_held_name_is_only_possible_under_a_fuller_name():
    assert inat.observer_check(HELD, ["Leander Wilson"], "leander40817")[0] == "possible"
    assert inat.observer_check(HELD, ["", None], "leander")[0] == "held"
    assert inat.observer_check(HELD, ["Carlo Benassi"], "cb_sounds")[0] == "held"
    assert inat.observer_check(HELD, ["sample_user"], "sample_user")[0] == ""


def test_person_and_credit_keys():
    known = {"goranvelichkov"}
    assert fc.person_key("T. Lindholm") == fc.person_key("Thorsten Lindholm") == "lindholm_t"
    assert fc.person_key("Velichkov Goran", known) == "velichkov_g"
    assert fc.person_key("Velichkov Goran") == "goran_v"                 # without the known list it cannot tell
    assert fc.credit_key("Derek R. Rolfe; J. F. Barlow") == "barlow_j+rolfe_d"
    assert ba.recordist_key("", "Natural History Museum, London") == "org:naturalhistorymuseumlondon"
    assert ba.recordist_key("W. J. Rushmore", "Natural History Museum, London") == "rushmore_w"
    assert ba.recordist_key("", "") == ""


def test_held_check_reads_author_and_rights_holder():
    assert ba.held_check(HELD, "", "Hans-Georg Brandl")[0] == "held"
    assert ba.held_check(HELD, "W. J. Rushmore; H.-G. Brandl", "Natural History Museum, London")[0] == "held"
    assert ba.held_check(HELD, "Wim Dekkers", "Natural History Museum, London")[0] == "possible"
    assert ba.held_check(HELD, "Derek R. Rolfe", "Natural History Museum, London")[0] == ""


def test_known_match_reports_role_and_reversed_names():
    known = {"goranvelichkov": ("Goran Velichkov", "train"), "tlindholm": ("T. Lindholm", "train"),
             "hgbrandl": ("H.-G. Brandl", "held")}
    assert fc.known_match("Velichkov Goran", known) == "Goran Velichkov (train)"
    assert fc.known_match("Torsten Lindholm", known) == "T. Lindholm (train)"
    assert fc.known_match("Hans-Georg Brandl", known) == "H.-G. Brandl (held)"
    assert fc.known_match("Derek R. Rolfe", known) == ""


# ---------------------------------------------------------------- species mapping

CLASSES = {"Roeseliana roeselii", "Chorthippus brunneus"}
BY_KEY = {4402879: "Roeseliana roeselii", 1707846: "Chorthippus brunneus"}


def test_class_index_reports_unmatched_and_clashes():
    matches = {"A a": {"speciesKey": 1, "matchType": "EXACT", "order": "Orthoptera"},
               "B b": {"speciesKey": 1, "matchType": "EXACT", "order": "Orthoptera"},
               "C c": {"matchType": "NONE"},
               "D d": {"speciesKey": 9, "matchType": "HIGHERRANK"}}
    by_key, unmatched, clash = fc.class_index(["A a", "B b", "C c", "D d"], matches)
    assert by_key == {1: "A a"} and unmatched == ["C c", "D d"] and clash == [(1, "A a", "B b")]


def test_map_species_by_key_name_synonym_and_fuzzy():
    assert fc.map_species("Whatever", CLASSES, BY_KEY, species_key=4402879) == \
        ("Roeseliana roeselii", "gbif species key")
    assert fc.map_species("Chorthippus brunneus", CLASSES, BY_KEY) == ("Chorthippus brunneus", "exact name")
    syn = {"speciesKey": 4402879, "status": "SYNONYM", "matchType": "EXACT", "rank": "SPECIES"}
    assert fc.map_species("Metrioptera roeselii", CLASSES, BY_KEY, match=syn) == \
        ("Roeseliana roeselii", "gbif synonym")
    fuzzy = dict(syn, matchType="FUZZY")
    assert fc.map_species("Metrioptera roeseli", CLASSES, BY_KEY, match=fuzzy)[1] == "gbif fuzzy match"
    genus = {"speciesKey": 4402879, "status": "ACCEPTED", "matchType": "HIGHERRANK", "rank": "GENUS"}
    assert fc.map_species("Roeseliana sp.", CLASSES, BY_KEY, match=genus) == ("", "")
    assert fc.map_species("Gryllus campestris", CLASSES, BY_KEY, match={"speciesKey": 5}) == ("", "")


# ---------------------------------------------------------------- files, hosts, backoff

def test_file_names_never_come_from_the_source():
    assert fc.file_name("INAT143273969_568487", "https://static.inaturalist.org/sounds/568487.mp3?1669737704") == \
        "INAT143273969_568487.mp3"
    assert fc.file_name("BA8962", "https://files.audioblast.org/bioacoustica/a/../../x.WAV") == "BA8962.wav"
    assert fc.file_name("BA1", "https://files.audioblast.org/x.sh") == "BA1.bin"
    assert fc.file_name("BA1", "https://files.audioblast.org/x", "audio/mp4") == "BA1.m4a"
    for bad in ("../x", "BA1/2", "ba1", "BA", "INAT1_2_3", "BA1.wav"):
        try:
            fc.file_name(bad, "https://files.audioblast.org/x.wav")
        except ValueError:
            continue
        raise AssertionError(bad)


def test_host_allow_list():
    hosts = ("static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com")
    assert fc.host_ok("https://static.inaturalist.org/sounds/1.wav", hosts)
    assert fc.host_ok("https://inaturalist-open-data.s3.amazonaws.com/sounds/1.wav", hosts)
    assert not fc.host_ok("http://static.inaturalist.org/sounds/1.wav", hosts)          # https only
    assert not fc.host_ok("https://static.inaturalist.org.evil.example/1.wav", hosts)
    assert not fc.host_ok("https://evil.example/static.inaturalist.org/1.wav", hosts)
    assert not fc.host_ok("file:///etc/passwd", hosts) and not fc.host_ok("", hosts)


def test_backoff_doubles_honours_retry_after_and_is_capped():
    assert [fc.backoff_s(i) for i in range(4)] == [5, 10, 20, 40]
    assert fc.backoff_s(0, retry_after="120") == 120
    assert fc.backoff_s(3, retry_after="1") == 40
    assert fc.backoff_s(0, retry_after="soon") == 5
    assert fc.backoff_s(20) == 300
    assert fc.retryable(429) and fc.retryable(503) and not fc.retryable(404) and not fc.retryable(403)


def test_min_interval_and_byte_budget_sleep_the_right_amount():
    now, slept = [0.0], []

    def sleep(s):
        slept.append(round(s, 3))
        now[0] += s
    lim = fc.MinInterval(1.0, clock=lambda: now[0], sleep=sleep)
    lim.wait(), lim.wait(), lim.wait()
    assert slept == [1.0, 1.0]
    now[0], slept[:] = 0.0, []
    budget = fc.ByteBudget(1000, clock=lambda: now[0], sleep=sleep)
    budget.take(500)
    budget.take(1500)
    assert slept == [0.5, 1.5] and now[0] == 2.0                          # 2000 bytes took 2 s
    slept[:] = []
    fc.ByteBudget(0, clock=lambda: now[0], sleep=sleep).take(10**9)
    assert slept == []


# ---------------------------------------------------------------- ffprobe output, state, manifest

def test_parse_probe_takes_the_audio_stream():
    doc = {"format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "12.5", "bit_rate": "64000"},
           "streams": [{"codec_type": "video", "codec_name": "mjpeg"},
                       {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 1,
                        "duration": "12.493", "bit_rate": "62000"}]}
    assert fc.parse_probe(doc) == {"format": "mov,mp4,m4a,3gp,3g2,mj2", "codec": "aac", "sample_rate": 44100,
                                   "channels": 1, "bitrate": 62000, "duration_s": 12.493}
    wav = {"format": {"format_name": "wav", "duration": "3.0", "bit_rate": "705600"},
           "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "sample_rate": "44100", "channels": 1}]}
    assert fc.parse_probe(wav)["duration_s"] == 3.0 and fc.parse_probe(wav)["bitrate"] == 705600
    assert fc.parse_probe({"format": {}, "streams": [{"codec_type": "video"}]}) is None
    assert fc.parse_probe({}) is None


def test_rate_classes():
    assert fc.rate_class(22050) == "under 44.1 kHz" and fc.rate_class("44100") == "44.1 or 48 kHz"
    assert fc.rate_class(48000) == "44.1 or 48 kHz" and fc.rate_class(96000) == "higher"
    assert fc.rate_class("") == ""


def test_state_resume_and_merge(tmp_path):
    state = tmp_path / "state.jsonl"
    state.write_text('{"recording_id": "BA1", "status": "failed: HTTP 503"}\n'
                     '{"recording_id": "BA1", "status": "ok", "file_name": "BA1.wav", "bytes": 4}\n'
                     '{"recording_id": "BA2", "status": "ok", "file_name": "BA2.wav", "bytes": 4}\n'
                     '{"recording_id": "BA3", "sta')                     # a line cut off by a kill
    st = fc.load_state(state)
    assert set(st) == {"BA1", "BA2"} and st["BA1"]["status"] == "ok"      # the last line of an id wins
    (tmp_path / "BA1.wav").write_bytes(b"abcd")
    (tmp_path / "BA2.wav").write_bytes(b"ab")                             # shorter than recorded: not complete
    assert fc.complete({}, st["BA1"], tmp_path) and not fc.complete({}, st["BA2"], tmp_path)
    assert not fc.complete({}, None, tmp_path)
    row = {"recording_id": "BA1", "status": "pending", "bytes": "", "licence": "cc-by"}
    merged = fc.merge_state(row, st["BA1"])
    assert merged["status"] == "ok" and merged["bytes"] == 4 and merged["licence"] == "cc-by"
    held = {"recording_id": "BA9", "status": "held_recordist"}
    assert fc.merge_state(held, {"status": "ok", "bytes": 1}) == held     # never fetched rows keep their status
    assert fc.merge_state(row, None)["status"] == "pending"


def test_clean_text_drops_tags_and_long_dashes():
    long_dashes = f"<p>On reeds.</p>\n  two {chr(0x2014)} three {chr(0x2013)} four"
    assert fc.clean_text(long_dashes) == "On reeds. two - three - four"


# ---------------------------------------------------------------- iNaturalist rows

def occurrence(**kw):
    occ = {"key": 1, "species": "Roeseliana roeselii", "speciesKey": 4402879, "genus": "Roeseliana",
           "family": "Tettigoniidae", "recordedBy": "sample_user", "eventDate": "2022-06-28T14:10",
           "decimalLatitude": 51.2, "decimalLongitude": 12.3, "countryCode": "DE", "rightsHolder": "sample_user",
           "license": "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
           "occurrenceID": "https://www.inaturalist.org/observations/143",
           "media": [{"identifier": "https://static.inaturalist.org/sounds/9.mp3?1", "format": "audio/mpeg",
                      "license": "http://creativecommons.org/licenses/by-nc/4.0/", "rightsHolder": "sample_user",
                      "references": "https://www.inaturalist.org/sounds/9"}]}
    occ.update(kw)
    return occ


def api_obs(**kw):
    obs = {"id": 143, "quality_grade": "research", "description": "Air temp about 62 degrees. Loud.",
           "license_code": "cc-by-nc", "observed_on": "2022-06-28", "time_observed_at": "2022-06-28T14:10:00+02:00",
           "num_identification_agreements": 2, "num_identification_disagreements": 0,
           "user": {"id": 5, "login": "sample_user", "name": ""}, "taxon": {"name": "Roeseliana roeselii"},
           "ofvs": [{"name": "Recording device", "value": "phone"}], "photos": [{"id": 1}],
           "sounds": [{"id": 9, "license_code": "cc-by-nc", "file_url": "https://static.inaturalist.org/sounds/9.mp3?1",
                       "file_content_type": "audio/mpeg", "attribution": "(c) sample_user"},
                      {"id": 7, "license_code": None, "file_url": "https://static.inaturalist.org/sounds/7.wav?1",
                       "file_content_type": "audio/x-wav"}]}
    obs.update(kw)
    return obs


def inat_rows(occ, obs):
    return inat.build_rows([occ], {obs["id"]: obs} if obs else {}, CLASSES, BY_KEY, HELD, {})


def test_inat_one_row_per_sound_with_stable_ids_and_the_licence_filter():
    rows = inat_rows(occurrence(), api_obs())
    assert [r["recording_id"] for r in rows] == ["INAT143_7", "INAT143_9"]
    assert [r["media_index"] for r in rows] == [1, 2] and {r["observation_id"] for r in rows} == {143}
    unlicensed, licensed = rows
    assert unlicensed["status"] == "skipped_licence" and unlicensed["licence"] == "none"
    assert "not_in_gbif" in unlicensed["flags"].split(";")
    assert licensed["status"] == "pending" and licensed["licence"] == "cc-by-nc"
    assert licensed["species_mapped"] == "Roeseliana roeselii" and licensed["species_match"] == "gbif species key"
    assert licensed["recordist_key"] == "inat:sample_user" and licensed["rights_holder"] == "sample_user"
    flags = licensed["flags"].split(";")
    assert "quality:research" in flags and "id_agree:2" in flags and "photos:1" in flags
    assert licensed["temperature_text"] == "Air temp about 62 degrees."
    assert licensed["device_text"] == "Recording device: phone"
    assert licensed["time"] == "14:10:00+02:00" and licensed["date"] == "2022-06-28"


def test_inat_statuses_for_held_unmapped_missing_hidden_and_nd():
    held = inat_rows(occurrence(), api_obs(user={"id": 1, "login": "cb", "name": "Carlo Benassi"}))[1]
    assert held["status"] == "held_recordist" and held["held_match"].startswith("held: CARLO_BENASSI")
    possible = inat_rows(occurrence(), api_obs(user={"id": 1, "login": "jt", "name": "John Turner"}))[1]
    assert possible["status"] == "pending" and "possible_held" in possible["flags"].split(";")
    other = inat_rows(occurrence(species="Gryllus campestris", speciesKey=5), None)[0]
    assert other["status"] == "skipped_not_class" and other["species_mapped"] == ""
    held_other = inat_rows(occurrence(species="Gryllus campestris", speciesKey=5, recordedBy="Carlo Benassi"), None)[0]
    assert held_other["status"] == "held_recordist" and "held_recordist" in held_other["flags"].split(";")
    gone = inat_rows(occurrence(), None)[0]
    assert gone["status"] == "skipped_not_in_api"
    obs = api_obs()
    obs["sounds"][0].update(hidden=True)
    assert inat_rows(occurrence(), obs)[1]["status"] == "skipped_hidden"
    obs = api_obs()
    obs["sounds"][0].update(license_code="cc-by-nc-nd")
    nd = inat_rows(occurrence(), obs)[1]
    assert nd["status"] == "skipped_licence" and "licence_changed" in nd["flags"].split(";")


def test_inat_flags_text_that_says_the_audio_was_altered():
    row = inat_rows(occurrence(), api_obs(description="Pettersson D1000x, attached sound in time expansion 10x"))[1]
    assert "altered_audio_mentioned" in row["flags"].split(";")
    assert "altered_audio_mentioned" not in inat_rows(occurrence(), api_obs())[1]["flags"].split(";")


def test_inat_ids_from_gbif_media_and_api_sounds():
    assert inat.sound_id({"references": "https://www.inaturalist.org/sounds/568487"}) == 568487
    assert inat.sound_id({"identifier": "https://static.inaturalist.org/sounds/138446.wav?1601072267"}) == 138446
    assert inat.sound_id({"id": 12}) == 12 and inat.sound_id({}) is None
    assert inat.observation_id({"occurrenceID": "https://www.inaturalist.org/observations/60761748"}) == 60761748


# ---------------------------------------------------------------- BioAcoustica rows

TAXA = {
    "Orthoptera": {"taxon": "Orthoptera", "Rank": "Order", "parent_taxon": "Insecta"},
    "Acrididae": {"taxon": "Acrididae", "Rank": "Family", "parent_taxon": "Orthoptera"},
    "Chorthippus": {"taxon": "Chorthippus", "Rank": "Genus", "parent_taxon": "Acrididae"},
    "Chorthippus Glyptobothrus brunneus": {
        "taxon": "Chorthippus Glyptobothrus brunneus", "Rank": "Species", "parent_taxon": "Chorthippus",
        "Unit name 1": "Chorthippus", "Unit name 2": "Glyptobothrus", "Unit name 3": "brunneus", "Unit name 4": ""},
    "Gryllus bimaculatus": {
        "taxon": "Gryllus bimaculatus", "Rank": "Species", "parent_taxon": "Gryllus",
        "Unit name 1": "Gryllus", "Unit name 2": "bimaculatus", "Unit name 3": "", "Unit name 4": ""},
    "Gryllus": {"taxon": "Gryllus", "Rank": "Genus", "parent_taxon": "Orthoptera"},
    "Cicada orni": {"taxon": "Cicada orni", "Rank": "Species", "parent_taxon": "Hemiptera"},
}


def ba_rec(i, taxon="Chorthippus Glyptobothrus brunneus", **kw):
    r = {"id": str(i), "Title": f"tape {i}", "taxon": taxon, "file": f"https://files.audioblast.org/bioacoustica/{i}.wav",
         "author": "W. J. Rushmore", "size_raw": "100", "type": "audio/x-wav", "NonSpecimen": "", "Date": "1979-07-23",
         "Time": "1545", "Duration": "497", "lat": "", "lon": "", "license": "https://creativecommons.org/licenses/by/4.0/",
         "info_url": f"https://bio.acousti.ca/node/{i}", "device": "Nagra", "rights_holder": "Natural History Museum, London",
         "country": "GB", "locality": "", "sample_rate": "44100", "channels": "stereo"}
    r.update(kw)
    return r


def ba_rows(recs, details):
    return {r["recording_id"]: r for r in ba.build_rows(recs, details, TAXA, {}, CLASSES, BY_KEY, HELD, {})}


def test_bioacoustica_rows_statuses_and_temperature_as_given():
    details = {"1": [("temperature_start", "27", "°C"), ("temperature_end", " 34.5", "°C"),
                     ("biotic_factors", "Thermometer in light from bench lamp.", ""),
                     ("substrate_cage", "Small recording cage", ""), ("humidity_start", "50", "%")],
               "5": [("temperature_start", "25", "°C")]}
    recs = [ba_rec(1), ba_rec(2, author="", rights_holder="Hans-Georg Brandl"),
            ba_rec(3, license=""), ba_rec(4, taxon="Gryllus bimaculatus"),
            ba_rec(5, taxon="Gryllus bimaculatus"), ba_rec(6, taxon="Cicada orni"),
            ba_rec(7, author="Wim Dekkers"), ba_rec(8, file="https://example.org/8.wav")]
    rows = ba_rows(recs, details)
    assert "BA6" not in rows                                               # not Orthoptera: not listed
    one = rows["BA1"]
    assert one["status"] == "pending" and one["species_mapped"] == "Chorthippus brunneus"
    assert one["species_match"] == "exact name" and one["species_source"] == "Chorthippus Glyptobothrus brunneus"
    assert (one["temperature_start"], one["temperature_end"], one["temperature_unit"]) == ("27", " 34.5", "°C")
    assert one["temperature_where"] == "Thermometer in light from bench lamp."
    assert one["substrate_cage"] == "Small recording cage" and one["humidity_start"] == "50"
    assert one["recordist_key"] == "rushmore_w" and one["family"] == "Acrididae" and one["licence"] == "cc-by"
    assert rows["BA2"]["status"] == "held_recordist"
    assert rows["BA3"]["status"] == "skipped_licence" and rows["BA3"]["licence"] == "none"
    assert rows["BA4"]["status"] == "skipped_not_class"                    # not a class, no thermometer reading
    assert rows["BA5"]["status"] == "pending" and rows["BA5"]["species_mapped"] == ""   # kept for its temperature
    assert rows["BA7"]["status"] == "pending" and "held_surname_other_person" in rows["BA7"]["flags"]
    assert rows["BA8"]["status"].startswith("failed")
    big = ba_rows([ba_rec(9, size_raw=str(2 * 10**9)), ba_rec(10, size_raw=str(10**9))], {})
    assert big["BA9"]["status"] == "skipped_over_1gb" and big["BA10"]["status"] == "pending"


def test_bioacoustica_held_wins_over_other_reasons_and_uncertain_names_are_flagged():
    recs = [ba_rec(1, taxon="Gryllus bimaculatus", license="", rights_holder="Hans-Georg Brandl"),
            ba_rec(2, taxon="Gryllus bimaculatus", license="")]
    rows = ba_rows(recs, {"2": [("verbatim_species", "Gryllus ?bimaculatus", "")]})
    assert rows["BA1"]["status"] == "held_recordist" and "held_recordist" in rows["BA1"]["flags"].split(";")
    assert rows["BA2"]["status"] == "skipped_licence" and "uncertain_id" in rows["BA2"]["flags"].split(";")


def test_plan_takes_temperature_and_class_first_then_smallest_and_defers_the_rest():
    def row(i, size, temp, cls, status="pending"):
        return {"recording_id": f"BA{i}", "status": status, "listed_bytes": str(size),
                "flags": "temperature" if temp else "", "species_mapped": "A a" if cls else ""}
    rows = [row(1, 400, True, True), row(2, 100, True, False), row(3, 300, False, True), row(4, 50, False, True),
            row(5, 2 * 10**9, True, True), row(6, 10, True, True, status="held_recordist")]
    assert ba.plan(rows) == (["BA1", "BA2", "BA3", "BA4", "BA5"], [])
    take, defer = ba.plan(rows, 560)
    assert take == ["BA1", "BA4", "BA2"] and defer == ["BA3", "BA5"]      # BA3 would pass the budget
    take, defer = ba.plan(rows, 100)
    assert take == [] and defer == ["BA1", "BA4", "BA2", "BA3", "BA5"]    # nothing is skipped over to fit


def test_binomial_drops_subgenus_and_subspecies():
    taxa = dict(TAXA)
    taxa["Conocephalus semivittatus vittatus"] = {
        "Rank": "Subspecies", "Unit name 1": "Conocephalus", "Unit name 2": "semivittatus",
        "Unit name 3": "vittatus", "Unit name 4": "", "parent_taxon": "Conocephalus"}
    assert ba.binomial("Chorthippus Glyptobothrus brunneus", taxa) == "Chorthippus brunneus"
    assert ba.binomial("Conocephalus semivittatus vittatus", taxa) == "Conocephalus semivittatus"
    assert ba.binomial("Gryllus", taxa) == "" and ba.binomial("Unknown thing", taxa) == ""


def test_summary_counts():
    rows = [{"status": "ok", "bytes": "10", "format": "wav", "codec": "pcm_s16le", "sample_rate": "44100",
             "duration_s": "3", "licence": "cc-by", "species_mapped": "A a", "recordist_key": "x", "flags": "possible_held"},
            {"status": "ok", "bytes": "30", "format": "mp3", "codec": "mp3", "sample_rate": "22050",
             "duration_s": "90", "licence": "cc-by-nc", "species_mapped": "", "recordist_key": "y", "flags": ""},
            {"status": "failed: HTTP 404", "bytes": "", "format": "", "codec": "", "sample_rate": "",
             "duration_s": "", "licence": "cc-by", "species_mapped": "A a", "recordist_key": "x", "flags": ""},
            {"status": "skipped_licence", "bytes": "", "format": "", "codec": "", "sample_rate": "",
             "duration_s": "", "licence": "none", "species_mapped": "A a", "recordist_key": "z", "flags": ""}]
    s = fc.summarize(rows)
    assert s["listed"] == 4 and s["downloaded"] == 2 and s["bytes"] == 40
    assert s["by_status"] == {"ok": 2, "failed": 1, "skipped_licence": 1}
    assert s["duration_share_under_6s"] == 0.5 and s["duration_share_over_60s"] == 0.5
    assert s["by_rate_class"] == {"44.1 or 48 kHz": 1, "under 44.1 kHz": 1}
    assert s["species_mapped_downloaded"] == 1 and s["recordist_keys_downloaded"] == 2
    assert s["possible_held_rows"] == 1
