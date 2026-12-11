"""Fourth sourcing round: listings from data repositories, every request behind the D41 gate.

    uv run --offline python -I data/fetch_round4.py dryad list        # network: datadryad.org API, metadata only
    uv run --offline python -I data/fetch_round4.py datacite list     # network: api.datacite.org, metadata only

Every request goes through Gate: the first request to a host runs data/source_policy.check_host for that host and
the path asked; a blocked host raises Blocked and nothing is requested from it. The interval between requests to a
host is the verdict's (one second, or the robots.txt Crawl-delay when longer). The check and the network call are
parameters, so the tests run with stubs and no network.

dryad: datasets that match Orthoptera song queries (API v2 search), and the file list of each dataset's latest
version. Writes data/.cache/dryad/: api/ (the pages as fetched) and datasets.csv (one row per dataset: licence,
file count, audio files and archives by name and size). Dryad publishes everything under CC0.

datacite: DOIs of resource type Sound, and of any type, that match the same queries, across every repository that
registers with DataCite. Writes data/.cache/datacite/: api/ and dois.csv (DOI, repository, licence, title, host of
the landing page). A hit is a lead only; its own host is checked before anything is fetched from it.

Network use carries the user agent "Mozilla/5.0" and search words or public ids only; no account, key or token.
"""
import argparse
import json
import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_common as fc  # noqa: E402
import source_policy as sp  # noqa: E402

fc.UA = "Mozilla/5.0"
CACHE = HERE / ".cache"
DRYAD_OUT = CACHE / "dryad"
DATACITE_OUT = CACHE / "datacite"
DRYAD = "https://datadryad.org"
DATACITE = "https://api.datacite.org"
QUERIES = (
    "cricket song", "cricket calling song", "cricket chirp", "chirp rate temperature", "tree cricket", "Oecanthus",
    "Gryllus", "Acheta", "Teleogryllus", "Gryllodes", "Gryllotalpa", "mole cricket", "katydid", "katydid song",
    "bushcricket", "bush-cricket", "Tettigoniidae", "Neoconocephalus", "Pterophylla", "Orchelimum", "Scudderia",
    "Conocephalus", "Ephippiger", "Poecilimon", "Tettigonia", "Metrioptera", "grasshopper song", "Chorthippus",
    "stridulation", "Orthoptera acoustic", "insect sound recordings", "insect acoustic", "Nemobius", "Allonemobius",
    "ground cricket", "Ensifera", "Mecopoda", "field cricket temperature", "Orthoptera song", "Gryllidae",
    "acoustic monitoring Orthoptera", "cricket audio", "insect calling song temperature", "Acrididae", "Omocestus")
AUDIO = re.compile(r"\.(wav|wave|mp3|flac|aif|aiff|ogg|m4a|wma|au|caf)$", re.I)
ARCHIVE = re.compile(r"\.(zip|tar|tgz|gz|7z|rar)$", re.I)


def log(*a):
    print(*a, flush=True)


class Blocked(RuntimeError):
    """The source_policy check refused the host."""


class Gate:
    """One source_policy check per host before its first request; requests to a blocked host raise Blocked."""

    def __init__(self, check=sp.check_host, get=fc.get_json, log=log):
        self.check, self.get, self.log = check, get, log
        self.verdicts, self.limits = {}, {}

    def verdict(self, url):
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if host not in self.verdicts:
            v = self.check(host, (urllib.parse.urlsplit(url).path or "/",))
            self.verdicts[host] = v
            self.limits[host] = fc.MinInterval(max(sp.MIN_INTERVAL_S, v.interval_s) + 0.2)
            self.log(f"D41 {host}: {'allowed' if v.allowed else 'BLOCKED: ' + '; '.join(v.reasons)}")
        return host, self.verdicts[host]

    def json(self, url):
        host, v = self.verdict(url)
        if not v.allowed:
            raise Blocked(f"D41 {host}: {'; '.join(v.reasons)}")
        return self.get(url, (host,), self.limits[host], log=self.log)


def cached(path, fetch):
    """The JSON at path, else fetch() written there."""
    if path.exists():
        return json.loads(path.read_text())
    d = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, ensure_ascii=False))
    return d


def slug(s):
    return re.sub(r"\W+", "_", s).strip("_")


# ----------------------------------------------------------------------------- Dryad

def dryad_files_row(doi, info, files):
    """One datasets.csv row from a dataset's file list. Pure."""
    aud = [f for f in files if AUDIO.search(f.get("path") or "") or (f.get("mimeType") or "").startswith("audio")]
    arc = [f for f in files if ARCHIVE.search(f.get("path") or "")]
    return {"doi": doi, "title": info.get("title") or "", "licence": info.get("license") or "",
            "queries": "; ".join(info.get("queries") or []), "n_files": len(files), "n_audio": len(aud),
            "audio_bytes": sum(f.get("size") or 0 for f in aud),
            "audio_examples": "; ".join(f["path"] for f in aud[:5]),
            "archives": "; ".join(f"{f['path']} ({f.get('size') or 0})" for f in arc[:10]),
            "archive_bytes": sum(f.get("size") or 0 for f in arc)}


DRYAD_COLUMNS = ["doi", "title", "licence", "queries", "n_files", "n_audio", "audio_bytes", "audio_examples",
                 "archives", "archive_bytes"]


def cmd_dryad_list(gate, out=DRYAD_OUT, queries=QUERIES):
    datasets = {}
    for q in queries:
        url = f"{DRYAD}/api/v2/search?{urllib.parse.urlencode({'q': q, 'per_page': 100})}"
        d = cached(out / "api" / f"q_{slug(q)}.json", lambda: gate.json(url))
        for x in (d.get("_embedded") or {}).get("stash:datasets", []):
            e = datasets.setdefault(x["identifier"], {"title": x.get("title"), "license": x.get("license"),
                                                      "version": (x["_links"].get("stash:version") or {}).get("href"),
                                                      "queries": []})
            e["queries"].append(q)
        log(f"{q}: {d.get('total')} (datasets so far {len(datasets)})")
    rows = []
    for doi, info in sorted(datasets.items()):
        if not info["version"]:
            continue

        def files(v=info["version"]):
            got, page = [], 1
            while True:
                d = gate.json(f"{DRYAD}{v}/files?page={page}&per_page=100")
                fs = (d.get("_embedded") or {}).get("stash:files", [])
                got += fs
                if len(fs) < 100 or page >= 30:
                    return {"files": got}
                page += 1
        fl = cached(out / "api" / f"files_{slug(doi)}.json", files)["files"]
        rows.append(dryad_files_row(doi, info, fl))
        if rows[-1]["n_audio"] or rows[-1]["archives"]:
            log(f"HIT {doi} audio {rows[-1]['n_audio']} archives {rows[-1]['archives'][:120]} :: {info['title'][:80]}")
    fc.write_manifest(out / "datasets.csv", DRYAD_COLUMNS, rows)
    log(json.dumps({"datasets": len(rows), "with_audio": sum(r["n_audio"] > 0 for r in rows),
                    "with_archives": sum(bool(r["archives"]) for r in rows)}))
    return rows


# ----------------------------------------------------------------------------- DataCite

DATACITE_COLUMNS = ["doi", "client", "publisher", "licence", "type", "title", "year", "url_host", "url", "queries"]


def datacite_row(item, queries):
    """One dois.csv row from a DataCite /dois item. Pure."""
    a = item.get("attributes") or {}
    rights = "; ".join(r.get("rightsIdentifier") or r.get("rights") or "" for r in a.get("rightsList") or [])
    url = a.get("url") or ""
    return {"doi": a.get("doi") or item.get("id") or "",
            "client": ((item.get("relationships") or {}).get("client") or {}).get("data", {}).get("id", ""),
            "publisher": (a.get("publisher") if isinstance(a.get("publisher"), str)
                          else (a.get("publisher") or {}).get("name", "")),
            "licence": rights, "type": (a.get("types") or {}).get("resourceTypeGeneral") or "",
            "title": ((a.get("titles") or [{}])[0].get("title") or "")[:300], "year": a.get("publicationYear") or "",
            "url_host": (urllib.parse.urlsplit(url).hostname or "").lower(), "url": url, "queries": "; ".join(queries)}


def cmd_datacite_list(gate, out=DATACITE_OUT, queries=QUERIES):
    seen = {}
    for q in queries:
        for kind in ("sound", "dataset"):
            params = {"query": q, "page[size]": 100}
            params["resource-type-id"] = kind
            url = f"{DATACITE}/dois?{urllib.parse.urlencode(params)}"
            d = cached(out / "api" / f"{kind}_{slug(q)}.json", lambda: gate.json(url))
            for item in d.get("data") or []:
                seen.setdefault(item.get("id"), [item, []])[1].append(f"{kind}:{q}")
        log(f"{q}: DOIs so far {len(seen)}")
    rows = [datacite_row(item, qs) for item, qs in seen.values()]
    rows.sort(key=lambda r: (r["url_host"], r["doi"]))
    fc.write_manifest(out / "dois.csv", DATACITE_COLUMNS, rows)
    log(json.dumps({"dois": len(rows), "by_type": Counter(r["type"] for r in rows),
                    "hosts": Counter(r["url_host"] for r in rows).most_common(25)}, default=str))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=("dryad", "datacite"))
    ap.add_argument("step", choices=("list",))
    a = ap.parse_args(argv)
    gate = Gate()
    try:
        if a.source == "dryad":
            cmd_dryad_list(gate)
        else:
            cmd_datacite_list(gate)
    except Blocked as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
