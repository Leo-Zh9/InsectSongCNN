"""Fifth sourcing round: the hosts whose terms were unread, SINA, and out-of-class species against the class bar.

    uv run --offline python -I data/fetch_round5.py hosts          # network: robots.txt, tdmrep.json, one HEAD a host
    uv run --offline python -I data/fetch_round5.py candidates     # local: listings already held, no network

hosts: the D41 check (data/source_policy.check_host, unchanged) of each host this round reads, with the terms read
by hand this round (ROUND5_TERMS) added to source_policy.TERMS, and one more test the check does not make: a bot
filter that answers a generic agent with an AWS WAF challenge (`x-amzn-waf-action`) or a Mod_Security refusal.
The responses the check already asks for are reused, so no extra request is made. Verdicts are appended to
data/.cache/policy/verdicts.jsonl.

candidates: every out-of-class Orthoptera recording the project has listed, counted per species against the class
bar (D7 gives none, so: at least MIN_RECORDINGS recordings from at least MIN_RECORDISTS recordists). Rows come from
three listings, each row in one tier:
- fetchable: a GBIF sound file on a host that passed the check (ALLOWED_AUDIO_HOSTS);
- held: a BioAcoustica tape downloaded before its file host was blocked (the audio is on disk);
- blocked: listed only, on a host the check blocks (iNaturalist's file bucket, ZFMK, Tierstimmenarchiv).
Only rows with an open licence (D5), a binomial species name and a recordist count. A species is reported three
ways: on fetchable rows, on fetchable and held rows, and on every listed row. Writes data/.cache/expand/candidates/v1/
candidates.csv (one row per species, crickets first), summary.json (counts by family and region) and to_cache.csv
(the fetchable rows of species that meet the bar on fetchable rows alone: what a candidate cache would take).

Network use carries the user agent "Mozilla/5.0" and host names only; no account, key or token.
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_common as fc  # noqa: E402
import source_policy as sp  # noqa: E402

CACHE = HERE / ".cache"
VERDICTS = CACHE / "policy" / "verdicts.jsonl"
OUT = CACHE / "expand" / "candidates" / "v1"
GBIF_LISTING = CACHE / "gbif_media" / "listing.csv"
BA_RECORDS = CACHE / "bioacoustica" / "records.csv"
INAT_RECORDS = CACHE / "inat" / "records.csv"

MIN_RECORDINGS = 20
MIN_RECORDISTS = 3
CRICKETS = ("Gryllidae", "Trigonidiidae", "Gryllotalpidae")            # N5's headline group
CRICKET_KIN = ("Mogoplistidae", "Phalangopsidae", "Myrmecophilidae", "Nemobiidae", "Oecanthidae", "Podoscirtidae",
               "Eneopteridae")                                         # crickets in other classifications
ALLOWED_AUDIO_HOSTS = ("ans-images.ansp.org", "s3.hpc.ut.ee")          # passed the host check in the third round

# host -> (terms verdict, what was read, date): read by hand this round, added to source_policy.TERMS.
ROUND5_TERMS = {
    "figshare.com": ("forbids", "Figshare terms (figshare.com/terms, Acceptable Use): no 'manual or automated means, "
                     "including robots, scripts, or spiders, to access, monitor, crawl, scrape, spider or mine' the "
                     "service without prior written authorisation; the page itself answers a bot check and was read "
                     "through a search index copy", "2026-12-10"),
    "api.figshare.com": ("forbids", "the figshare.com terms cover the API (same Acceptable Use clause)", "2026-12-10"),
    "ndownloader.figshare.com": ("forbids", "the figshare.com terms cover file downloads (same clause)",
                                 "2026-12-10"),
    "data.mendeley.com": ("forbids", "Elsevier Mendeley terms 3.5: 'Unless you have express prior written "
                          "permission, you may not use any spider- or bot-like system' to extract data; the site "
                          "footer reserves 'text and data mining, AI training and similar technologies'",
                          "2026-12-10"),
    "songsofinsects.com": ("forbids", "site footer 'All Rights Reserved'; recordings credited (c) to the author; no "
                           "licence and no terms page", "2026-12-10"),
    "sina.orthsoc.org": ("ok", "SINA FAQ: its images and sounds may be used ('Yes!'), under the same licence as the "
                         "Orthoptera Species File, CC BY-SA 4.0; downloads of the Macaulay copies need an account",
                         "2026-12-10"),
}
HOSTS = {   # host -> path that would be fetched
    "figshare.com": "/", "api.figshare.com": "/v2/articles/search", "ndownloader.figshare.com": "/files/1",
    "dataverse.harvard.edu": "/api/search", "borealisdata.ca": "/api/search", "dataverse.nl": "/api/search",
    "dataverse.no": "/api/search", "entrepot.recherche.data.gouv.fr": "/api/search", "data.inrae.fr": "/api/search",
    "edmond.mpg.de": "/api/search", "data.mendeley.com": "/api/", "idigbio.gbif.us": "/occurrence/search",
    "api.idigbio.org": "/v2/search/media", "search.idigbio.org": "/v2/search/media",
    "songsofinsects.com": "/", "sina.orthsoc.org": "/585a.htm", "entnemdept.ufl.edu": "/walker/buzz/",
    "orthsoc.org": "/sina/",
}


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- hosts

def bot_filter_reasons(status, headers, body):
    """A bot filter (source_policy now blocks these too): an AWS WAF challenge header, or a Mod_Security refusal."""
    h = {k.lower(): v for k, v in (headers or {}).items()}
    out = []
    if (h.get("x-amzn-waf-action") or "").lower() in ("challenge", "captcha"):
        out.append(f"bot check (x-amzn-waf-action {h['x-amzn-waf-action'].lower()})")
    if status in (403, 406) and re.search(r"mod_security", body or "", re.I):
        out.append(f"bot filter (Mod_Security answers {status} to a generic agent)")
    return out


def check(host, paths, get=sp.fetch, pause=sp.MIN_INTERVAL_S, terms=None):
    """source_policy.check_host with this round's terms, plus bot_filter_reasons on the answers it already got."""
    seen = []

    def recording_get(url, method="GET", timeout=30):
        r = get(url, method=method, timeout=timeout)
        seen.append(r)
        return r
    v = sp.check_host(host, paths, get=recording_get, pause=pause, terms=terms or {**sp.TERMS, **ROUND5_TERMS})
    extra = [r for s, hd, body in seen for r in bot_filter_reasons(s, hd, body)]
    v.reasons = list(dict.fromkeys(v.reasons + extra))
    v.allowed = not v.reasons
    return v


def cmd_hosts(hosts=HOSTS, out=VERDICTS, checker=check):
    rows = []
    for host, path in hosts.items():
        v = checker(host, (path,))
        rows.append({**v.__dict__, "paths": [path], "date": time.strftime("%Y-%m-%d"), "round": 5})
        log(f"D41 {host}: {'allowed' if v.allowed else 'BLOCKED: ' + '; '.join(v.reasons)}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows


# ----------------------------------------------------------------------------- candidates

REGIONS = {
    "Europe": "AD AT BE BG CH DE EE ES FR GB GR HR HU IT ME PL PT RS RU SI SK UA",
    "Africa": "BW DZ ET KE MA ML MW NA SO SZ TN TZ ZA ZW",
    "Asia": "BD BT CN HK ID IL IN JP KH KR LA MN MY NP OM PS SG TH TR TW VN YE",
    "North and Central America": "AG BB BM CA CR GP HN KY LC MQ MX NI PA PR US VI",
    "South America": "AR BO BR CL CO EC GF PE VE",
    "Oceania": "AU FJ FM NC NF NZ PF PW SB WS",
}
REGION_OF = {c: r for r, cs in REGIONS.items() for c in cs.split()}
TEMP_NOTE = re.compile(r"\d\s*(?:°|deg|degrees?\b|º)|temperature|\btemp\b", re.I)


def region(country):
    return REGION_OF.get((country or "").upper(), "unknown")


def binomial(row):
    """The backbone species, else the first two words of the source name when they read as genus and species."""
    s = (row.get("gbif_species") or "").strip()
    if len(s.split()) >= 2:
        return " ".join(s.split()[:2])
    w = re.findall(r"[A-Za-z]+", row.get("species_source") or "")
    return f"{w[0]} {w[1]}" if len(w) >= 2 and w[0][0].isupper() and w[1].islower() else ""


def is_cricket(family):
    return family in CRICKETS


def tiered_rows(gbif, ba, inat, allowed_hosts=ALLOWED_AUDIO_HOSTS):
    """(tier, row) for every out-of-class row with an open licence. Pure."""
    out = []
    for r in gbif:
        if r.get("status") != "skipped_not_class" or not fc.licence_ok(r.get("licence")):
            continue
        host = re.sub(r"^https?://([^/]+).*$", r"\1", r.get("media_url") or "").lower()
        out.append(("fetchable" if host in allowed_hosts else "blocked", r))
    for r in ba:
        if r.get("status") == "ok" and not r.get("species_mapped") and fc.licence_ok(r.get("licence")):
            out.append(("held", r))
    for r in inat:
        if r.get("status") == "skipped_not_class" and fc.licence_ok(r.get("licence")):
            out.append(("blocked", r))
    return out


def temp_noted(row):
    return bool(row.get("temperature_start") or row.get("temperature_text")
                or TEMP_NOTE.search(row.get("notes") or ""))


def species_table(tiered, min_recordings=MIN_RECORDINGS, min_recordists=MIN_RECORDISTS):
    """One row per species with counts by tier and whether it meets the bar on fetchable, fetchable plus held, and
    every listed row. Crickets first, then by recordings. Pure."""
    acc = defaultdict(lambda: {"family": Counter(), "tiers": defaultdict(list)})
    for tier, r in tiered:
        name, who = binomial(r), (r.get("recordist_key") or r.get("recordist") or "").strip()
        if not name or not who:
            continue
        acc[name]["family"][r.get("family") or ""] += 1
        acc[name]["tiers"][tier].append((who, r.get("country") or "", temp_noted(r)))

    def meets(items):
        return len(items) >= min_recordings and len({w for w, _, _ in items}) >= min_recordists

    rows = []
    for name, a in acc.items():
        t = a["tiers"]
        fam = next((f for f, _ in a["family"].most_common() if f), "")
        f_items, h_items, b_items = t.get("fetchable", []), t.get("held", []), t.get("blocked", [])
        everything = f_items + h_items + b_items
        regions = Counter(region(c) for _, c, _ in everything)
        rows.append({
            "species": name, "family": fam, "cricket": is_cricket(fam), "cricket_kin": fam in CRICKET_KIN,
            "region": regions.most_common(1)[0][0],
            "fetchable": len(f_items), "held": len(h_items), "blocked": len(b_items),
            "recordists_fetchable": len({w for w, _, _ in f_items}),
            "recordists_fetchable_held": len({w for w, _, _ in f_items + h_items}),
            "recordists_all": len({w for w, _, _ in everything}),
            "temp_noted_fetchable_held": sum(n for _, _, n in f_items + h_items),
            "meets_fetchable": meets(f_items), "meets_fetchable_held": meets(f_items + h_items),
            "meets_all_listed": meets(everything)})
    rows.sort(key=lambda r: (not r["cricket"], not r["cricket_kin"], -(r["fetchable"] + r["held"] + r["blocked"]),
                             r["species"]))
    return rows


def summarise(table):
    """Counts of species and recordings that meet the bar, per view, by family and region, crickets first. Pure."""
    out = {}
    for view, cols in (("fetchable", ("fetchable",)), ("fetchable_held", ("fetchable", "held")),
                       ("all_listed", ("fetchable", "held", "blocked"))):
        ok = [r for r in table if r[f"meets_{view}"]]
        n = {r["species"]: sum(r[c] for c in cols) for r in ok}
        out[view] = {
            "species": len(ok), "recordings": sum(n.values()),
            "cricket_species": sum(r["cricket"] for r in ok),
            "cricket_recordings": sum(n[r["species"]] for r in ok if r["cricket"]),
            "by_family": Counter(r["family"] for r in ok).most_common(),
            "by_region": Counter(r["region"] for r in ok).most_common(),
            "cricket_by_region": Counter(r["region"] for r in ok if r["cricket"]).most_common(),
            "species_list": [r["species"] for r in ok][:200]}
    return out


def read_csv(path):
    csv.field_size_limit(sys.maxsize)
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_candidates(out=OUT, gbif=GBIF_LISTING, ba=BA_RECORDS, inat=INAT_RECORDS):
    g = read_csv(gbif)
    tiered = tiered_rows(g, read_csv(ba), read_csv(inat))
    table = species_table(tiered)
    summary = summarise(table)
    summary["rows"] = dict(Counter(t for t, _ in tiered))
    summary["bar"] = {"min_recordings": MIN_RECORDINGS, "min_recordists": MIN_RECORDISTS}
    keep = {r["species"] for r in table if r["meets_fetchable"]}
    to_cache = [r for t, r in tiered if t == "fetchable" and binomial(r) in keep]
    out.mkdir(parents=True, exist_ok=True)
    fc.write_manifest(out / "candidates.csv", list(table[0]) if table else ["species"], table)
    fc.write_manifest(out / "to_cache.csv", list(g[0]) if g else ["recording_id"], to_cache)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps({k: {kk: v[kk] for kk in ("species", "recordings", "cricket_species", "cricket_recordings")}
                    for k, v in summary.items() if isinstance(v, dict) and "species" in v}))
    log(f"to cache: {len(to_cache)} rows")
    return table, summary, to_cache


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("hosts", "candidates"))
    a = ap.parse_args(argv)
    if a.step == "hosts":
        cmd_hosts()
    else:
        cmd_candidates()


if __name__ == "__main__":
    main()
