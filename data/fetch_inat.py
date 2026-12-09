"""Raw audio and a manifest for iNaturalist research-grade sound observations of the class species.

The listing is the GBIF copy of iNaturalist (dataset 50c9509d-22c7-4a22-a47d-8c48425ef4a7) that
data/source_survey.py cached under data/.cache/sourcing/gbif_occ/. Nothing is listed again from GBIF.

    uv run --offline python -I data/fetch_inat.py list       # GBIF cache + iNaturalist API details -> listing.csv
    uv run --offline python -I data/fetch_inat.py size       # HEAD a sample of the files, estimate the total
    uv run --offline python -I data/fetch_inat.py download   # resumable; log in data/.cache/inat/download.log
    uv run --offline python -I data/fetch_inat.py manifest   # listing.csv + state.jsonl -> records.csv
    uv run --offline python -I data/fetch_inat.py summary

Network use: api.gbif.org for 203 name matches; api.inaturalist.org/v2 for the observations of class species,
200 per request, at most one request a second (description, observation fields, login, current grade and
sound licences); the sound files from static.inaturalist.org and the open-data bucket, 4 at a time and under
a byte cap, because iNaturalist asks for media downloads to stay well under 5 GB an hour.

Rules applied here and nowhere else decided: a sound is fetched when it maps to a class species, its own
licence is CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA, it is not hidden, the observation still exists, and
the observer is not a fold-1 val or test recordist by name. Everything else is listed with the reason.
Writes only under data/.cache/inat/.
"""
import csv
import json
import random
import re
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_common as fc  # noqa: E402

DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
GBIF_PAGES = HERE / ".cache" / "sourcing" / "gbif_occ"
OUT = HERE / ".cache" / "inat"
API = "https://api.inaturalist.org/v2/observations"
API_HOSTS = ("api.inaturalist.org",)
MEDIA_HOSTS = ("static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com")
BATCH = 200
BYTES_PER_S = 4 * 10**9 // 3600          # 4 GB an hour, under the 5 GB an hour iNaturalist asks for
FIELDS = ("(id:!t,uri:!t,quality_grade:!t,description:!t,license_code:!t,observed_on:!t,time_observed_at:!t,"
          "captive:!t,obscured:!t,geoprivacy:!t,positional_accuracy:!t,num_identification_agreements:!t,"
          "num_identification_disagreements:!t,identifications_count:!t,owners_identification_from_vision:!t,"
          "tags:!t,user:(id:!t,login:!t,name:!t),taxon:(id:!t,name:!t,rank:!t),ofvs:(name:!t,value:!t),"
          "sounds:(id:!t,license_code:!t,attribution:!t,file_url:!t,file_content_type:!t,hidden:!t),"
          "photos:(id:!t),application:(id:!t,name:!t))")
TEMPERATURE = re.compile(r"temp[eé]rat|\bdegrees?\b|°|\b\d{1,3}(?:[.,]\d)?\s?(?:[CF]\b|º)", re.IGNORECASE)
ALTERED = re.compile(r"bat.?detector|heterodyn|time.?expan|frequency.?divi|slowed|slow.?down|pitch.?shift"
                     r"|\bD1000x\b|\bD240x?\b|batbox|echo meter", re.IGNORECASE)
DEVICE_FIELD = re.compile(r"device|record|micro|\bmic\b|equipment|phone|\bapp\b|detector|audiomoth|sensor",
                          re.IGNORECASE)

COLUMNS = fc.COMMON_COLUMNS + [
    "observation_id", "sound_id", "media_index", "sounds_in_observation", "inat_login", "inat_user_name",
    "inat_user_id", "attribution", "observation_licence", "licence_in_gbif", "quality_grade", "id_agreements",
    "id_disagreements", "photos", "captive", "obscured", "positional_accuracy_m", "app", "declared_type",
    "description", "observation_fields", "temperature_text", "device_text", "tags", "gbif_key",
    "gbif_species", "gbif_species_key"]


def gbif_occurrences():
    """The cached GBIF pages of the iNaturalist dataset, one dict per occurrence."""
    seen = {}
    for p in sorted(GBIF_PAGES.glob(f"{DATASET}_*.json")):
        for x in json.loads(p.read_text()):
            seen[x["key"]] = x
    return list(seen.values())


def observation_id(occ):
    m = re.search(r"/observations/(\d+)", occ.get("occurrenceID") or occ.get("references") or "")
    return int(m.group(1)) if m else int(occ["catalogNumber"])


def sound_id(media):
    """The iNaturalist sound id of a GBIF media entry or an API sound: from /sounds/<id>."""
    for k in ("references", "identifier", "file_url"):
        m = re.search(r"/sounds/(\d+)", media.get(k) or "")
        if m:
            return int(m.group(1))
    return int(media["id"]) if str(media.get("id", "")).isdigit() else None


def api_batches(ids, log=print):
    """Observation id -> API record, 200 ids per request, each response cached."""
    d = OUT / "api"
    d.mkdir(parents=True, exist_ok=True)
    lim = fc.MinInterval(1.1)
    ids = sorted(set(ids))
    out = {}
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        p = d / f"obs_{chunk[0]}_{chunk[-1]}_{len(chunk)}.json"
        if p.exists():
            res = json.loads(p.read_text())
        else:
            q = urllib.parse.urlencode({"id": ",".join(map(str, chunk)), "per_page": BATCH, "fields": FIELDS})
            res = fc.get_json(f"{API}?{q}", API_HOSTS, lim, log=log)["results"]
            p.write_text(json.dumps(res, ensure_ascii=False))
            log(f"api {min(i + BATCH, len(ids))}/{len(ids)} observations, {len(res)} returned")
        for o in res:
            out[o["id"]] = o
    return out


def text_hits(obs):
    """(observation fields as JSON, text that mentions a temperature, text that names a device)."""
    ofvs = [(fc.clean_text(str(f.get("name", ""))), fc.clean_text(str(f.get("value", ""))))
            for f in obs.get("ofvs") or []]
    desc = fc.clean_text(obs.get("description") or "")
    temp = [f"{n}: {v}" for n, v in ofvs if TEMPERATURE.search(n)]
    temp += [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n", desc) if TEMPERATURE.search(s)]
    dev = [f"{n}: {v}" for n, v in ofvs if DEVICE_FIELD.search(n)]
    return (json.dumps(dict(ofvs), ensure_ascii=False) if ofvs else "", " | ".join(temp)[:500],
            " | ".join(dev)[:500])


def observer_check(held, names, login):
    """The strongest held-recordist reading over the display names and the login. A login that equals a held
    one-word name ('leander40817' and 'Leander') is only 'possible' when the observer shows a fuller name."""
    best = ("", "", "")
    full = any(len(fc.tokens(n or "")) >= 2 for n in names)
    for n, is_login in [(x, False) for x in names] + [(login, True)]:
        m = held.match(n or "", login=is_login)
        if m[0] == "held" and is_login and full and len(fc.tokens(m[1])) == 1:
            m = ("possible", m[1], "login is a held one-word name, display name differs")
        if m[0] == "held":
            return m
        if m[0] and not best[0]:
            best = m
    return best


def build_rows(occs, api, classes, by_key, held, known):
    """One manifest row per sound file. Pure: no network, no disk."""
    rows = []
    for occ in sorted(occs, key=observation_id):
        oid = observation_id(occ)
        obs = api.get(oid)
        mapped, how = fc.map_species(occ.get("species") or "", classes, by_key, species_key=occ.get("speciesKey"))
        sounds = {}
        for m in occ.get("media") or []:
            sid = sound_id(m)
            if sid is not None:
                sounds[sid] = {"gbif": m}
        for s in (obs or {}).get("sounds") or []:
            sid = sound_id(s)
            if sid is not None:
                sounds.setdefault(sid, {})["api"] = s
        user = (obs or {}).get("user") or {}
        login = user.get("login") or ""
        display = (user.get("name") or "").strip()
        who = display or login or occ.get("recordedBy") or ""
        verdict, held_name, rule = observer_check(held, [display, occ.get("recordedBy"), occ.get("rightsHolder")],
                                                  login)
        fields, temp_text, dev_text = text_hits(obs or {})
        date, _, clock = (occ.get("eventDate") or "").partition("T")
        if obs and obs.get("time_observed_at"):
            clock = obs["time_observed_at"].partition("T")[2] or clock
        for index, sid in enumerate(sorted(sounds), 1):
            g, a = sounds[sid].get("gbif") or {}, sounds[sid].get("api") or {}
            lic_now = fc.licence_code(a.get("license_code")) if a else ""
            lic_gbif = fc.licence_code(g.get("license")) if g else ""
            lic = lic_now or lic_gbif
            url = a.get("file_url") or g.get("identifier") or ""
            ctype = a.get("file_content_type") or g.get("format") or ""
            flags = []
            if obs:
                flags.append(f"quality:{obs.get('quality_grade')}")
                flags.append(f"id_agree:{obs.get('num_identification_agreements')}")
                if obs.get("num_identification_disagreements"):
                    flags.append(f"id_disagree:{obs['num_identification_disagreements']}")
                if obs.get("photos"):
                    flags.append(f"photos:{len(obs['photos'])}")
                if obs.get("owners_identification_from_vision"):
                    flags.append("vision_id")
                if obs.get("captive"):
                    flags.append("captive")
                if ALTERED.search(obs.get("description") or ""):
                    flags.append("altered_audio_mentioned")
                if obs.get("obscured"):
                    flags.append("obscured")
                tname = (obs.get("taxon") or {}).get("name") or ""
                if tname and occ.get("species") and tname != occ["species"] and not tname.startswith(occ["species"]):
                    flags.append("taxon_differs_from_gbif")
            if g and a and lic_now != lic_gbif:
                flags.append("licence_changed")
            if a and not g:
                flags.append("not_in_gbif")
            if verdict == "held":
                status = "held_recordist"
                flags.append("held_recordist")
            elif not mapped:
                status = "skipped_not_class"
            elif obs is None:
                status = "skipped_not_in_api"
            elif not a:
                status = "skipped_sound_gone"
            elif a.get("hidden"):
                status = "skipped_hidden"
            elif not fc.licence_ok(lic):
                status = "skipped_licence"
            else:
                status = "pending"
            if verdict == "possible":
                flags.append("possible_held")
            rid = f"INAT{oid}_{sid}"
            rows.append({
                "recording_id": rid, "source": "inaturalist",
                "source_record_url": f"https://www.inaturalist.org/observations/{oid}",
                "media_url": url,
                "species_source": ((obs or {}).get("taxon") or {}).get("name") or occ.get("species") or "",
                "species_mapped": mapped, "species_match": how,
                "genus": occ.get("genus") or "", "family": occ.get("family") or "",
                "recordist": who, "recordist_key": f"inat:{login.lower()}" if login else fc.cs.name_key(who),
                "date": (obs or {}).get("observed_on") or date, "time": clock,
                "lat": occ.get("decimalLatitude", ""), "lon": occ.get("decimalLongitude", ""),
                "country": occ.get("countryCode") or "",
                "licence": lic, "licence_url": g.get("license") or "",
                "rights_holder": g.get("rightsHolder") or occ.get("rightsHolder") or who,
                "file_name": "", "bytes": "", "sha256": "", "format": "", "codec": "", "sample_rate": "",
                "channels": "", "bitrate": "", "duration_s": "",
                "status": status, "flags": ";".join(flags),
                "held_match": f"{verdict}: {held_name} ({rule})" if verdict else "",
                "known_recordist": fc.known_match(display or occ.get("recordedBy") or "", known),
                "notes": fc.clean_text(occ.get("occurrenceRemarks") or "")[:1000] if not obs else "",
                "observation_id": oid, "sound_id": sid, "media_index": index, "sounds_in_observation": len(sounds),
                "inat_login": login, "inat_user_name": display, "inat_user_id": user.get("id", ""),
                "attribution": fc.clean_text(a.get("attribution") or ""),
                "observation_licence": fc.licence_code((obs or {}).get("license_code") or occ.get("license")),
                "licence_in_gbif": lic_gbif,
                "quality_grade": (obs or {}).get("quality_grade") or "",
                "id_agreements": (obs or {}).get("num_identification_agreements", ""),
                "id_disagreements": (obs or {}).get("num_identification_disagreements", ""),
                "photos": len((obs or {}).get("photos") or []) if obs else "",
                "captive": (obs or {}).get("captive", ""), "obscured": (obs or {}).get("obscured", ""),
                "positional_accuracy_m": (obs or {}).get("positional_accuracy") or "",
                "app": ((obs or {}).get("application") or {}).get("name") or "",
                "declared_type": ctype,
                "description": fc.clean_text((obs or {}).get("description") or "")[:2000],
                "observation_fields": fields, "temperature_text": temp_text, "device_text": dev_text,
                "tags": ";".join(map(str, (obs or {}).get("tags") or [])),
                "gbif_key": occ.get("key", ""), "gbif_species": occ.get("species") or "",
                "gbif_species_key": occ.get("speciesKey") or "",
            })
    return rows


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_list():
    OUT.mkdir(parents=True, exist_ok=True)
    classes, held, known = fc.load_project()
    matches = fc.gbif_matches(classes, OUT / "gbif_match_classes.json")
    by_key, unmatched, clash = fc.class_index(classes, matches)
    print(f"classes {len(classes)}, with a backbone key {len(by_key)}, unmatched {unmatched}, clashes {clash}")
    occs = gbif_occurrences()
    ours = [o for o in occs if fc.map_species(o.get("species") or "", classes, by_key,
                                              species_key=o.get("speciesKey"))[0]]
    print(f"GBIF occurrences {len(occs)}, on class species {len(ours)}")
    api = api_batches([observation_id(o) for o in ours])
    print(f"API returned {len(api)} of {len(ours)} observations")
    rows = build_rows(occs, api, set(classes), by_key, held, known)
    fc.write_manifest(OUT / "listing.csv", COLUMNS, rows)
    print(json.dumps({"rows": len(rows), "status": Counter(r["status"] for r in rows),
                      "match": Counter(r["species_match"] for r in rows),
                      "licence_pending": Counter(r["licence"] for r in rows if r["status"] == "pending"),
                      "possible_held": sum("possible_held" in r["flags"] for r in rows)}, indent=1))


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": fc.UA})
    try:
        with fc.opener(MEDIA_HOSTS).open(req, timeout=60) as r:
            return int(r.headers.get("Content-Length") or 0)
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
        return None


def cmd_size(n=400):
    rows = [r for r in read_csv(OUT / "listing.csv") if r["status"] == "pending"]
    sample = random.Random(0).sample(rows, min(n, len(rows)))
    lim = fc.MinInterval(0.25)

    def one(r):
        lim.wait()
        return r["declared_type"], head(r["media_url"])
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, sample))
    by = defaultdict(list)
    for t, b in got:
        if b:
            by[t].append(b)
    total = 0
    counts = Counter(r["declared_type"] for r in rows)
    for t, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        est = statistics.mean(v) * counts[t]
        total += est
        print(f"{t}: sampled {len(v)}, mean {statistics.mean(v) / 1e6:.2f} MB, median "
              f"{statistics.median(v) / 1e6:.2f} MB, max {max(v) / 1e6:.1f} MB, files {counts[t]}, "
              f"estimate {est / 1e9:.2f} GB")
    print(f"pending files {len(rows)}, HEAD failures {sum(b is None for _, b in got)} of {len(got)}, "
          f"estimated total {total / 1e9:.2f} GB")


def cmd_manifest():
    listing = read_csv(OUT / "listing.csv")
    state = fc.load_state(OUT / "state.jsonl")
    rows = [fc.merge_state(r, state.get(r["recording_id"])) for r in listing]
    fc.write_manifest(OUT / "records.csv", COLUMNS, rows)
    return rows


def cmd_download():
    listing = read_csv(OUT / "listing.csv")
    dl = fc.Downloader(OUT, MEDIA_HOSTS, workers=4, bytes_per_s=BYTES_PER_S, max_bytes=10**9)
    reason = dl.run(listing)
    cmd_manifest()
    print(f"done: {dl.done} ok, {dl.failed} failed, {dl.bytes / 1e9:.2f} GB" + (f"; STOPPED: {reason}" if reason else ""))


def cmd_summary():
    print(json.dumps(fc.summarize(cmd_manifest()), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"list": cmd_list, "size": cmd_size, "download": cmd_download, "manifest": cmd_manifest,
     "summary": cmd_summary}.get(cmd, lambda: sys.exit(__doc__))()
