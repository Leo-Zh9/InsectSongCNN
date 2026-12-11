"""Raw audio and a manifest for the second sourcing round: late iNaturalist observations and GBIF sound datasets.

    uv run --offline python -I data/fetch_more.py inat manifest
    uv run --offline python -I data/fetch_more.py gbif list
    uv run --offline python -I data/fetch_more.py gbif download
    uv run --offline python -I data/fetch_more.py gbif manifest
    uv run --offline python -I data/fetch_more.py commons list
    uv run --offline python -I data/fetch_more.py commons download
    uv run --offline python -I data/fetch_more.py commons manifest

`--offline` is uv's flag (no package installs); the `list` and `download` steps use the network.

D41 (10 Dec): nothing further is fetched from inaturalist.org; the code that listed it is deleted, `inat list` and
`inat download` refuse to run, and only `inat manifest` (local) remains. Every host is checked by
data/source_policy.py before any request to it (a GBIF dataset's file host before its https probe), and a blocked
host's rows are left as they are (status skipped_d41 in a GBIF listing).

inat: iNaturalist research-grade observations with sound of the class species that the project's listing
(data/.cache/inat/listing.csv, the GBIF copy exported 23 Nov 2026) did not hold, listed from api.inaturalist.org/v1
before D41 and held in data/.cache/inat_late/ (listing.csv, state.jsonl). `inat manifest` rebuilds records.csv from
them; nothing is listed or fetched again.

gbif: every sound file of the GBIF datasets named in DATASETS on an Orthoptera occurrence (api.gbif.org,
occurrence search, today's state). One row per file: recording_id GBIF<occurrence key>_<media index>. The
licence is the file's own (D5); the species is GBIF's backbone species key (D25); held recordists are listed
and not fetched, as in fetch_inat; a media description or remark that says slowed down, time expanded,
heterodyned or bat detector flags altered audio (D19). A file whose host does not answer on https is listed
with status skipped_http_only. Writes data/.cache/gbif_media/.

commons: the audio files filed under Category:Audio_files_of_Orthoptera on Wikimedia Commons and its subcategories,
read from /wiki/ pages only (robots.txt disallows /w/ and the API to every agent). One row per file page:
recording_id WMC<page id>. The species is the page's "Audio files of Genus species" category, else a binomial
that starts the title, through the backbone match (D25). The licence is the most open D5 licence the file is
offered under. Copies of BioAcoustica, xeno-canto, iNaturalist and observation.org files are listed and not
fetched (held already, or D41). The credited author is the recordist. Writes data/.cache/commons/. Since 10 Dec
both Wikimedia hosts are blocked (their User-Agent policy asks for a contact address), so `commons list` and
`commons download` stop at the D41 check.

Not fetched, with the reason: observation.org (its file host answers with a bot check, and its robots.txt shuts
out Claude agents); xeno-canto (its robots.txt shuts out Claude agents); Borror (copyright, no open licence);
DORSA (no media licence, host down); NatureMapr, IAvH-CSA, SINP (no class species, or no licence).

Network use carries the user agent "Mozilla/5.0" and species names or public ids only; no account, key or
token; at most one request a second per host; backoff on errors (fetch_common). Downloaded files are
untrusted: names are built from our ids, only ffprobe opens them, hosts are on a list, redirects elsewhere are
refused. Run with python -I.
"""
import argparse
import csv
import hashlib
import html
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import fetch_common as fc  # noqa: E402
import fetch_inat as fi  # noqa: E402
import source_policy as sp  # noqa: E402

fc.UA = "Mozilla/5.0"                     # generic, as the brief of this round asks
CACHE = HERE / ".cache"
INAT_OUT = CACHE / "inat_late"
GBIF_OUT = CACHE / "gbif_media"
MATCHES = CACHE / "inat" / "gbif_match_classes.json"   # the backbone match of the 203 classes (read only)
FLOOR_BYTES = 16 * 10**9                   # keep at least 15 GB free
GEOCODE = "https://api.gbif.org/v1/geocode/reverse"
OCC_SEARCH = "https://api.gbif.org/v1/occurrence/search"
ORTHOPTERA = 1458                          # GBIF backbone key of the order
PAGE = 300
ALTERED = re.compile(fi.ALTERED.pattern + r"|slowed|time.?stretch|ultrasound.*(transform|convert)", re.IGNORECASE)

# dataset key -> (short name, media hosts). Only datasets with a file link and an open media licence.
DATASETS = {
    "b7ec1bf8-819b-11e2-bad2-00145eb45e9a": ("Tierstimmenarchiv (MfN Berlin)", ("www.tierstimmenarchiv.de",)),
    "20524cf7-66f8-49d2-a274-102e1090e502": ("ANSP Entomology", ("ans-images.ansp.org",)),
    "cb6e66f1-3056-404d-a341-bb856762c57c": ("PlutoF My naturesounds", ("s3.hpc.ut.ee",)),
    "ca9b1ee0-1302-43a7-b75c-fa46e1f7ab7c": ("PlutoF reference-based", ("s3.hpc.ut.ee",)),
    "f1c4df18-12d6-40cb-ab51-5bb0d7f08d6e": ("Estonian Naturalists' Society", ("s3.hpc.ut.ee",)),
    "6454fdd4-b62f-11e2-afcb-00145eb45e9a": ("IBF Monitoring of Orthoptera (SNSB)", ("media.snsb.info",)),
    "72309d40-0c1f-47d6-8008-33e687b7df7a": ("ZFMK DORSA", ("biocase.zfmk.de",)),
    "bc7c19ec-eefd-403b-931a-16a2ea1e71fc": ("ZFMK Sound Laboratory", ("biocase.zfmk.de",)),
}
GBIF_COLUMNS = fc.COMMON_COLUMNS + [
    "dataset_key", "dataset", "gbif_key", "occurrence_id", "media_index", "media_in_occurrence", "media_description",
    "recorded_by", "creator", "declared_type", "gbif_species", "gbif_species_key", "basis_of_record"]


def log(*a):
    print(*a, flush=True)


def read_csv(path):
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def project():
    """(classes, held, known, by_key, class info) with the backbone matches the first fetch cached."""
    classes, held, known = fc.load_project()
    matches = json.loads(MATCHES.read_text())
    by_key, unmatched, clash = fc.class_index(classes, matches)
    if unmatched or clash:
        raise SystemExit(f"class index: unmatched {unmatched}, clashes {clash}")
    info = {c: {"genus": (matches.get(c) or {}).get("genus") or c.split()[0],
                "family": (matches.get(c) or {}).get("family") or ""} for c in classes}
    return classes, held, known, by_key, info


def licence_text(s):
    """fetch_common.licence_code, plus the plain-text form 'CC BY-NC (Attribution-Non-Commercial)'."""
    code = fc.licence_code(s)
    if code == "other":
        m = re.match(r"\s*cc[- ]?(by(?:-(?:nc|sa|nd))*)\b", (s or "").lower())
        if m:
            code = fc.licence_code(m.group(1))
    return code


# ----------------------------------------------------------------------------- GBIF reverse geocoder

def geocode(points, cache_path, lim):
    """(lat, lon) rounded to 4 places -> ISO country code or '' (GBIF reverse geocoder, cached)."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = sorted({f"{la:.4f},{lo:.4f}" for la, lo in points} - set(cache))
    for i, key in enumerate(todo):
        la, lo = key.split(",")
        d = fc.get_json(f"{GEOCODE}?{urllib.parse.urlencode({'lat': la, 'lng': lo})}", ("api.gbif.org",), lim, log=log)
        codes = [x.get("isoCountryCode2Digit") for x in d if x.get("type") == "Political" and
                 x.get("isoCountryCode2Digit")]
        codes = codes or [x.get("isoCountryCode2Digit") for x in d if x.get("isoCountryCode2Digit")]
        cache[key] = codes[0] if codes else ""
        if i % 50 == 49 or i == len(todo) - 1:
            cache_path.write_text(json.dumps(cache, indent=0))
            log(f"geocode {i + 1}/{len(todo)}")
    return cache


def allowed_hosts(hosts, listing, check=sp.check_host):
    """D41: the hosts of `hosts` that pass source_policy.check_host for a file path they serve, and the slowest
    interval they ask for. A blocked host is logged and left out, so its rows are not fetched."""
    ok, interval = [], sp.MIN_INTERVAL_S
    for h in hosts:
        path = next((urllib.parse.urlsplit(r["media_url"]).path for r in listing if r["status"] == "pending"
                     and (urllib.parse.urlsplit(r["media_url"]).hostname or "").lower() == h), "/")
        v = check(h, (path,))
        log(f"D41 {h}: {'allowed' if v.allowed else 'BLOCKED: ' + '; '.join(v.reasons)}")
        if v.allowed:
            ok.append(h)
            interval = max(interval, v.interval_s)
    return tuple(ok), interval


def cmd_download(out, hosts, columns, workers, interval, check=sp.check_host, downloader=fc.Downloader):
    """Fetch the pending rows of out/listing.csv from the hosts that pass the D41 check; nothing is requested from
    a host before its check (check and downloader are parameters so the tests can stub the network)."""
    listing = read_csv(out / "listing.csv")
    hosts, asked = allowed_hosts(hosts, listing, check=check)
    interval = max(interval, asked)
    if not hosts:
        raise SystemExit("D41: no host of this source may be fetched from")
    listing = [r for r in listing if r["status"] != "pending"
               or (urllib.parse.urlsplit(r["media_url"]).hostname or "").lower() in hosts]
    dl = downloader(out, hosts, workers=workers, start_interval_s=interval, max_bytes=10**9,
                       floor_bytes=FLOOR_BYTES)
    reason = dl.run(listing)
    cmd_manifest(out, columns)
    log(f"done: {dl.done} ok, {dl.failed} failed, {dl.bytes / 1e9:.2f} GB, free "
        f"{shutil.disk_usage('/').free / 1e9:.1f} GB" + (f"; STOPPED: {reason}" if reason else ""))


def cmd_manifest(out, columns):
    listing = read_csv(out / "listing.csv")
    state = fc.load_state(out / "state.jsonl")
    rows = [fc.merge_state(r, state.get(r["recording_id"])) for r in listing]
    fc.write_manifest(out / "records.csv", columns, rows)
    log(f"{out / 'records.csv'}: {len(rows)} rows, " + json.dumps(Counter(r["status"] for r in rows)))
    return rows


# ----------------------------------------------------------------------------- GBIF datasets

def gbif_pages(dataset, out_dir, lim):
    """Every occurrence with sound media of the order Orthoptera in one dataset, today."""
    got, offset = [], 0
    while True:
        p = out_dir / f"occ_{dataset}_{offset}.json"
        if p.exists():
            d = json.loads(p.read_text())
        else:
            q = urllib.parse.urlencode({"datasetKey": dataset, "taxonKey": ORTHOPTERA, "mediaType": "Sound",
                                        "limit": PAGE, "offset": offset})
            d = fc.get_json(f"{OCC_SEARCH}?{q}", ("api.gbif.org",), lim, log=log)
            p.write_text(json.dumps(d, ensure_ascii=False))
        got += d.get("results") or []
        if d.get("endOfRecords", True) or not d.get("results"):
            return got
        offset += PAGE


def https_url(url, hosts):
    """The file URL on https, when its host is on the list; '' otherwise."""
    u = urllib.parse.urlsplit(url or "")
    if (u.hostname or "").lower() not in hosts:
        return ""
    return urllib.parse.urlunsplit(("https",) + tuple(u[1:]))


def gbif_rows(occs, dataset, classes, by_key, held, known, https_ok, blocked=frozenset()):
    """One manifest row per sound file. Pure: no network, no disk. https_ok: host -> whether it answers on https;
    blocked: hosts the D41 check refused (their rows are skipped_d41)."""
    name, hosts = DATASETS[dataset]
    rows = []
    for occ in sorted(occs, key=lambda o: int(o["key"])):
        media = [m for m in occ.get("media") or [] if (m.get("type") or "").lower() == "sound"]
        try:
            skey = int(occ.get("speciesKey")) if occ.get("speciesKey") not in (None, "", "None") else None
        except ValueError:
            skey = None
        mapped, how = fc.map_species(occ.get("species") or "", set(classes), by_key, species_key=skey)
        recorded = fc.clean_text(occ.get("recordedBy") or "")
        remarks = fc.clean_text(occ.get("occurrenceRemarks") or "")
        for index, m in enumerate(media, 1):
            creator = fc.clean_text(m.get("creator") or "")
            who = creator or recorded
            holder = fc.clean_text(m.get("rightsHolder") or occ.get("rightsHolder") or "") or who
            lic = licence_text(m.get("license") or "")
            desc = fc.clean_text(m.get("description") or "")
            url = https_url(m.get("identifier") or "", hosts)
            host = (urllib.parse.urlsplit(url).hostname or "").lower()
            flags = []
            verdict, held_name, rule = "", "", ""
            for n in (who, recorded, holder):
                v = held.match(n or "")
                if v[0] == "held":
                    verdict, held_name, rule = v
                    break
                if v[0] and not verdict:
                    verdict, held_name, rule = v
            if ALTERED.search(desc) or ALTERED.search(remarks):
                flags.append("altered_audio_mentioned")
            if verdict == "possible":
                flags.append("possible_held")
            if verdict == "held":
                status = "held_recordist"
                flags.append("held_recordist")
            elif not mapped:
                status = "skipped_not_class"
            elif not fc.licence_ok(lic):
                status = "skipped_licence"
            elif not url:
                status = "skipped_no_file_link"
            elif host in blocked:
                status = "skipped_d41"
            elif not https_ok.get(host, False):
                status = "skipped_http_only"
            else:
                status = "pending"
            date, _, clock = (occ.get("eventDate") or "").partition("T")
            rid = f"GBIF{occ['key']}_{index}"
            rows.append({
                "recording_id": rid, "source": "gbif",
                "source_record_url": f"https://www.gbif.org/occurrence/{occ['key']}",
                "media_url": url, "species_source": occ.get("species") or occ.get("scientificName") or "",
                "species_mapped": mapped, "species_match": how, "genus": occ.get("genus") or "",
                "family": occ.get("family") or "", "recordist": who,
                "recordist_key": f"gbif:{dataset[:8]}:{fc.credit_key(who) or fc.cs.name_key(who)}" if who else "",
                "date": date[:10], "time": clock, "lat": occ.get("decimalLatitude", ""),
                "lon": occ.get("decimalLongitude", ""), "country": occ.get("countryCode") or "",
                "licence": lic, "licence_url": m.get("license") or "", "rights_holder": holder,
                "status": status, "flags": ";".join(flags),
                "held_match": f"{verdict}: {held_name} ({rule})" if verdict else "",
                "known_recordist": fc.known_match(who, known), "notes": remarks[:1000],
                "dataset_key": dataset, "dataset": name, "gbif_key": occ["key"],
                "occurrence_id": occ.get("occurrenceID") or "", "media_index": index, "media_in_occurrence": len(media),
                "media_description": desc[:500], "recorded_by": recorded, "creator": creator,
                "declared_type": m.get("format") or "", "gbif_species": occ.get("species") or "",
                "gbif_species_key": skey or "", "basis_of_record": occ.get("basisOfRecord") or ""})
    return rows


def probe_https(host, sample_url):
    """True when a HEAD on https for one file of the host answers 200 with something that is not a web page."""
    import urllib.request
    req = urllib.request.Request(sample_url, method="HEAD", headers={"User-Agent": fc.UA})
    try:
        with fc.opener((host,)).open(req, timeout=30) as r:
            return r.status == 200 and not (r.headers.get("Content-Type") or "").startswith("text/")
    except Exception as e:                    # noqa: BLE001 - any failure means not reachable this way
        log(f"https probe {host}: {type(e).__name__} {str(e)[:80]}")
        return False


def cmd_gbif_list(a, out=None, check=sp.check_host, probe=probe_https, pages=gbif_pages, proj=project,
                  datasets=None):
    """List every dataset's sound files. api.gbif.org is checked before it is asked; each dataset's file host is
    checked before its https probe, and a blocked host is never probed (its rows are skipped_d41). The network
    calls are parameters so the tests can stub them."""
    out = out or GBIF_OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "api").mkdir(exist_ok=True)
    v = check("api.gbif.org", ("/v1/occurrence/search",))
    if not v.allowed:
        raise SystemExit(f"D41 api.gbif.org: {v.reasons}")
    classes, held, known, by_key, _ = proj()
    lim = fc.MinInterval(max(1.1, v.interval_s))
    rows, per = [], {}
    probe_lim = fc.MinInterval(1.1)
    for dataset, (name, hosts) in (datasets or DATASETS).items():
        occs = pages(dataset, out / "api", lim)
        ok, blocked, verdicts = {}, set(), {}
        for h in hosts:
            sample = next((u for o in occs for m in o.get("media") or []
                           if (m.get("type") or "").lower() == "sound"
                           for u in [https_url(m.get("identifier"), (h,))] if u), "")
            hv = check(h, (urllib.parse.urlsplit(sample).path or "/",))
            verdicts[h] = "allowed" if hv.allowed else "blocked: " + "; ".join(hv.reasons)
            if not hv.allowed:
                blocked.add(h)
                ok[h] = False
                continue
            probe_lim.wait()
            ok[h] = bool(sample) and probe(h, sample)
        got = gbif_rows(occs, dataset, classes, by_key, held, known, ok, blocked=frozenset(blocked))
        rows += got
        per[name] = {"occurrences": len(occs), "files": len(got), "d41": verdicts, "https": ok,
                     "status": dict(Counter(r["status"] for r in got))}
        log(f"{name}: {json.dumps(per[name])}")
    fc.write_manifest(out / "listing.csv", GBIF_COLUMNS, rows)
    (out / "listing_report.json").write_text(json.dumps(per, indent=1) + "\n")
    print(json.dumps({"rows": len(rows), "status": Counter(r["status"] for r in rows),
                      "licence_pending": Counter(r["licence"] for r in rows if r["status"] == "pending")},
                     indent=1))



# ----------------------------------------------------------------------------- Wikimedia Commons

COMMONS_OUT = CACHE / "commons"
COMMONS_WIKI = "https://commons.wikimedia.org/wiki/"
COMMONS_ROOT = "Category:Audio_files_of_Orthoptera"
COMMONS_HOSTS = ("upload.wikimedia.org",)
COMMONS_COLUMNS = fc.COMMON_COLUMNS + ["page_title", "page_id", "origin", "licences_offered", "description",
                                       "temperature_text", "recorded_by", "creator"]
# Commons copies of sources this project already holds or may not fetch further from (D41): left out
ORIGINS = (("bioacoustica", re.compile(r"bioacoustica", re.I)),
           ("xeno-canto", re.compile(r"xeno-?canto", re.I)),
           ("inaturalist", re.compile(r"inaturalist\.org", re.I)),
           ("observation.org", re.compile(r"observation\.org|waarneming\.nl", re.I)))
COMMONS_ALTERED = re.compile(ALTERED.pattern + r"|\b(?:x|×)\s?(?:2|4|8|10|16|20)\b|\b(?:2|4|8|10|16|20)x\b"
                             r"|expanded|ultraschall|ultrasound", re.I)
LICENCE_ORDER = ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa")
MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"), 1)}
TITLE_STAMP = re.compile(r"(?<!\d)(20\d{2}|19\d{2})(\d{2})(\d{2})[-_ ](\d{2})(\d{2})(\d{2})(?!\d)")
TITLE_TEMP = re.compile(r"(?<![\w.])(\d{1,2})\s?C(?![\w])")


def _cell(t, key):
    """The text of the table cell that follows the cell with id `key` on a Commons file page."""
    i = t.find(f'id="{key}"')
    if i < 0:
        return ""
    j = t.find("</td>", i)
    m = re.search(r"<td[^>]*>(.*?)</td>", t[j:j + 20000], re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))).strip() if m else ""


def commons_licence(short_names):
    """The most open licence of D5 among those a file is offered under, as a code, or 'none'."""
    codes = set()
    for n in short_names:
        n = n.strip().lower()
        m = re.match(r"cc[- ](by(?:[- ](?:nc|sa|nd))*)", n)
        if m:
            codes.add("cc-" + m.group(1).replace(" ", "-"))
        elif n in ("cc0", "cc-zero") or n.startswith("cc0"):
            codes.add("cc0")
    return next((c for c in LICENCE_ORDER if c in codes), sorted(codes)[0] if codes else "none")


def parse_date(text, title=""):
    """(yyyy-mm-dd or '', hh:mm or ''): an ISO date and time in the Date field, a 'd Month yyyy' date, or the
    yyyymmdd-hhmmss stamp of a recorder's file name in the title."""
    date = clock = ""
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2}))?", text)
    if m:
        date, clock = f"{m[1]}-{m[2]}-{m[3]}", f"{m[4]}:{m[5]}" if m[4] else ""
    else:
        m = re.search(r"\b(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4})\b", text, re.I)
        if m:
            date = f"{m[3]}-{MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}"
    s = TITLE_STAMP.search(title)
    if s and (not date or date == f"{s[1]}-{s[2]}-{s[3]}"):
        date, clock = date or f"{s[1]}-{s[2]}-{s[3]}", clock or f"{s[4]}:{s[5]}"
    return date, clock


def parse_commons_page(text):
    """The fields of a Commons file page (HTML) this project reads. Pure."""
    t = html.unescape(text)
    title = (re.search(r'"wgTitle":"((?:[^"\\]|\\.)*)"', t) or [None, ""])[1]
    title = json.loads(f'"{title}"') if title else ""
    pid = (re.search(r'"wgArticleId":(\d+)', t) or [None, ""])[1]
    link = r'href="(https://upload\.wikimedia\.org/wikipedia/commons/[0-9a-f]/[0-9a-f]{2}/[^"?#]+)[^"]*"'
    url = (re.search(link + r'[^>]*class="internal"', t) or re.search(r'class="internal"[^>]*' + link, t)
           or [None, ""])[1]
    geo = re.search(r'data-lat="(-?[\d.]+)"[^>]*data-lon="(-?[\d.]+)"', t)
    cats = sorted(set(re.findall(r'href="/wiki/Category:([^"#?]+)"', t)))
    lic = re.findall(r'class="licensetpl_short"[^>]*>([^<]+)<', t)
    desc = _cell(t, "fileinfotpl_desc")
    source = _cell(t, "fileinfotpl_src")
    date_text = _cell(t, "fileinfotpl_date")
    blob = " ".join([title, desc, source, " ".join(cats)])
    origin = next((name for name, rx in ORIGINS if rx.search(blob)), "")
    return {"title": title, "page_id": pid, "url": url, "lat": geo[1] if geo else "", "lon": geo[2] if geo else "",
            "categories": cats, "licences": [x.strip() for x in lic], "description": desc[:1000],
            "author": _cell(t, "fileinfotpl_aut")[:200], "source": source[:300], "date_text": date_text[:200],
            "origin": origin}


def commons_species_name(page):
    """The binomial a Commons file is filed under: its 'Audio files of Genus species' category, else the first two
    words of the title when they look like one."""
    for c in page["categories"]:
        m = re.fullmatch(r"Audio_files_of_([A-Z][a-z]+)_([a-z]+)(?:_[a-z]+)?", urllib.parse.unquote(c))
        if m:
            return f"{m[1]} {m[2]}"
    m = re.match(r"(?:Sound Recording from subspecies |Stridulation of )?([A-Z][a-z]+) ([a-z]{3,})\b", page["title"])
    return f"{m[1]} {m[2]}" if m else ""


def commons_rows(pages, classes, by_key, matches, held, known):
    """One manifest row per Commons file page (dicts from parse_commons_page). Pure."""
    rows = []
    for page in sorted(pages, key=lambda p: int(p["page_id"] or 0)):
        if not page["page_id"]:
            continue
        name = commons_species_name(page)
        mapped, how = fc.map_species(name, set(classes), by_key, match=matches.get(name))
        who = fc.clean_text(re.sub(r"\s*(Camera|Object) location.*$", "", page["author"]))
        lic = commons_licence(page["licences"])
        date, clock = parse_date(page["date_text"], page["title"])
        flags = []
        verdict, held_name, rule = held.match(who) if who else ("", "", "")
        if COMMONS_ALTERED.search(page["title"]) or COMMONS_ALTERED.search(page["description"]):
            flags.append("altered_audio_mentioned")
        if verdict == "possible":
            flags.append("possible_held")
        temp = TITLE_TEMP.search(page["title"])
        if page["origin"]:
            status = f"skipped_copy_of_{page['origin'].replace('.', '_').replace('-', '_')}"
        elif verdict == "held":
            status = "held_recordist"
            flags.append("held_recordist")
        elif not mapped:
            status = "skipped_not_class"
        elif not fc.licence_ok(lic):
            status = "skipped_licence"
        elif not page["url"]:
            status = "skipped_no_file_link"
        else:
            status = "pending"
        rows.append({
            "recording_id": f"WMC{page['page_id']}", "source": "commons",
            "source_record_url": COMMONS_WIKI + urllib.parse.quote("File:" + page["title"].replace(" ", "_")),
            "media_url": page["url"], "species_source": name, "species_mapped": mapped, "species_match": how,
            "genus": mapped.split()[0] if mapped else "", "family": "", "recordist": who,
            "recordist_key": f"commons:{fc.credit_key(who) or fc.cs.name_key(who)}" if who else "",
            "date": date, "time": clock, "lat": page["lat"], "lon": page["lon"], "country": "",
            "licence": lic, "licence_url": "", "rights_holder": who, "status": status, "flags": ";".join(flags),
            "held_match": f"{verdict}: {held_name} ({rule})" if verdict else "",
            "known_recordist": fc.known_match(who, known) if who else "", "notes": page["source"][:300],
            "page_title": page["title"], "page_id": page["page_id"], "origin": page["origin"],
            "licences_offered": "; ".join(page["licences"]), "description": page["description"],
            "temperature_text": f"{temp[1]} °C" if temp else "", "recorded_by": who, "creator": who})
    return rows


def commons_get(title, folder, lim):
    """A Commons /wiki/ page, cached under folder by the sha1 of its title (robots.txt allows /wiki/ only)."""
    path = folder / (hashlib.sha1(title.encode()).hexdigest()[:16] + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8")
    lim.wait()
    req = urllib.request.Request(COMMONS_WIKI + urllib.parse.quote(urllib.parse.unquote(title), safe=":_(),'"),
                                 headers={"User-Agent": fc.UA})
    with fc.opener(("commons.wikimedia.org",)).open(req, timeout=60) as r:
        text = r.read().decode("utf-8", "replace")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def commons_crawl(lim, max_categories=400):
    """File page titles under COMMONS_ROOT, by walking its subcategories. A category page shows its first 200
    files; the next pages are under /w/, which robots.txt disallows, so a longer category is read in part."""
    seen, files, todo, cut = set(), {}, [COMMONS_ROOT], []
    while todo and len(seen) < max_categories:
        c = todo.pop(0)
        if c in seen:
            continue
        seen.add(c)
        t = commons_get(c, COMMONS_OUT / "cats", lim)
        sub = t.split('id="mw-subcategories"')[1] if 'id="mw-subcategories"' in t else ""
        sub = sub.split('id="mw-category-media"')[0].split('id="mw-pages"')[0]
        todo += [s for s in re.findall(r'href="/wiki/(Category:[^"#?]+)"', sub) if s not in seen]
        media = t.split('id="mw-category-media"')[1] if 'id="mw-category-media"' in t else ""
        if "filefrom=" in media:
            cut.append(c)
        for f in re.findall(r'href="/wiki/(File:[^"#?]+)"', media):
            files.setdefault(html.unescape(f), c)
    return files, sorted(seen), cut


def match_names(names, cache_path, lim):
    """GBIF backbone match of each name (order Orthoptera), cached; one request a second."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keep = ("usageKey", "acceptedUsageKey", "canonicalName", "rank", "status", "confidence", "matchType",
            "order", "family", "genus", "species", "speciesKey")
    for n in sorted({n for n in names if n and n not in cache}):
        q = urllib.parse.urlencode({"name": n, "order": "Orthoptera"})
        d = fc.get_json(f"https://api.gbif.org/v1/species/match?{q}", ("api.gbif.org",), lim, log=log)
        cache[n] = {k: d[k] for k in keep if k in d}
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
    return cache


def cmd_commons_list(a):
    for host, path in (("commons.wikimedia.org", "/wiki/" + COMMONS_ROOT), ("api.gbif.org", "/v1/species/match")):
        v = sp.check_host(host, (path,))
        if not v.allowed:
            raise SystemExit(f"D41 {host}: {v.reasons}")
    classes, held, known, by_key, _ = project()
    lim = fc.MinInterval(1.2)
    files, cats, cut = commons_crawl(lim)
    log(f"categories {len(cats)}, file pages {len(files)}, categories read in part (over 200 files): {cut}")
    pages = [parse_commons_page(commons_get(f, COMMONS_OUT / "pages", lim)) for f in sorted(files)]
    matches = match_names([commons_species_name(p) for p in pages], COMMONS_OUT / "gbif_match.json",
                          fc.MinInterval(1.1))
    rows = commons_rows(pages, classes, by_key, matches, held, known)
    seen, out = set(), []
    for r in rows:                            # one row per page, whatever categories listed it
        if r["recording_id"] not in seen:
            seen.add(r["recording_id"])
            out.append(r)
    points = [(float(r["lat"]), float(r["lon"])) for r in out if r["lat"] and r["lon"]]
    countries = geocode(points, COMMONS_OUT / "geocode.json", fc.MinInterval(1.1))
    for r in out:
        if r["lat"] and r["lon"]:
            r["country"] = countries.get(f"{float(r['lat']):.4f},{float(r['lon']):.4f}", "")
    fc.write_manifest(COMMONS_OUT / "listing.csv", COMMONS_COLUMNS, out)
    print(json.dumps({"rows": len(out), "status": Counter(r["status"] for r in out),
                      "licence_pending": Counter(r["licence"] for r in out if r["status"] == "pending"),
                      "species_pending": len({r["species_mapped"] for r in out if r["status"] == "pending"}),
                      "altered": sum("altered_audio_mentioned" in r["flags"] for r in out if r["status"] == "pending")},
                     indent=1))

def gbif_hosts():
    return tuple(sorted({h for _, hosts in DATASETS.values() for h in hosts}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=("inat", "gbif", "commons"))
    ap.add_argument("step", choices=("list", "download", "manifest"))
    a = ap.parse_args(argv)
    if a.source == "inat" and a.step != "manifest":
        raise SystemExit(f"D41: {sp.shut_reason('www.inaturalist.org')}; nothing further is fetched from it")
    if a.source == "inat":
        cmd_manifest(INAT_OUT, fi.COLUMNS)
    elif a.source == "commons":
        if a.step == "list":
            cmd_commons_list(a)
        elif a.step == "download":
            cmd_download(COMMONS_OUT, COMMONS_HOSTS, COMMONS_COLUMNS, workers=1, interval=5.0)   # 429 at 1 s
        else:
            cmd_manifest(COMMONS_OUT, COMMONS_COLUMNS)
    else:
        if a.step == "list":
            cmd_gbif_list(a)
        elif a.step == "download":
            cmd_download(GBIF_OUT, gbif_hosts(), GBIF_COLUMNS, workers=1, interval=1.0)
        else:
            cmd_manifest(GBIF_OUT, GBIF_COLUMNS)


if __name__ == "__main__":
    main()
