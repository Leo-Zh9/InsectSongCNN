"""Shared code of data/fetch_inat.py and data/fetch_bioacoustica.py: raw audio plus a manifest, nothing else.

What lives here:
  - the class list (species of fold-1 train rows) and the fold-1 val and test recordists, read from
    data/records.csv and data/splits/exp1_fold1.csv (only recording_id, species and recordist are used;
    temperature_c is never touched);
  - the licence filter (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA pass; everything else is skipped);
  - the held-recordist test (held: listed, not downloaded; possible: flagged, still downloaded);
  - species mapping through GBIF backbone keys (api.gbif.org/v1/species/match, cached);
  - a resumable downloader: .part files, size check, sha256, backoff on 429 and 5xx, a stop after 20
    consecutive failures, a disk floor, and ffprobe on each finished file.

Downloaded files are untrusted. They are written under data/.cache/<source>/audio/ with names built from our
own ids, they are only ever opened by ffprobe (local-file protocol only), and nothing in them is executed.
No personal detail is sent anywhere: the user agent is generic and requests carry only public ids and names.
"""
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import create_splits as cs  # noqa: E402

UA = "audio-research-fetch/1.0"
GBIF = "https://api.gbif.org/v1"
FFPROBE = "/opt/homebrew/bin/ffprobe"
POVEDA = "Poveda"                     # model/train_flagship.py `recordist`: every credit with this name is one unit
DISK_FLOOR_BYTES = 80 * 10**9         # default: stop fetching when free space on / would fall under this
MAX_CONSECUTIVE_FAILURES = 20
ALLOWED_LICENCES = ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa")
AUDIO_EXT = ("wav", "mp3", "m4a", "mp4", "aac", "ogg", "oga", "opus", "flac", "wma", "amr", "3gp", "aif",
             "aiff", "caf", "webm")
TYPE_EXT = {"audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/x-wav": "wav", "audio/wav": "wav",
            "audio/vnd.wave": "wav", "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/m4a": "m4a",
            "audio/aac": "aac", "audio/x-hx-aac-adts": "aac", "audio/ogg": "ogg", "audio/flac": "flac",
            "audio/amr": "amr", "audio/3gpp": "3gp"}
ID_OK = re.compile(r"^[A-Z]{2,6}[0-9]+(?:_[0-9]+)?$")

COMMON_COLUMNS = [
    "recording_id", "source", "source_record_url", "media_url", "species_source", "species_mapped",
    "species_match", "genus", "family", "recordist", "recordist_key", "date", "time", "lat", "lon", "country",
    "licence", "licence_url", "rights_holder", "file_name", "bytes", "sha256", "format", "codec", "sample_rate",
    "channels", "bitrate", "duration_s", "status", "flags", "held_match", "known_recordist", "notes"]


# ----------------------------------------------------------------------------- licences

def licence_code(s):
    """A short code for a licence URL or code: cc0, cc-by, cc-by-sa, cc-by-nc, cc-by-nc-sa, cc-by-nd,
    cc-by-nc-nd, 'none' when nothing is stated, 'other' for anything else (all rights reserved, a custom
    line, a public-domain mark that is not CC0)."""
    t = (s or "").strip().lower()
    if not t:
        return "none"
    if "publicdomain/zero" in t or t in ("cc0", "cc-0", "cc0-1.0"):
        return "cc0"
    m = re.search(r"creativecommons\.org/licen[sc]es/([a-z-]+)", t) or re.fullmatch(r"(?:cc[- ])?(by[a-z-]*)", t)
    if not m:
        return "other"
    parts = m.group(1).strip("-").split("-")
    if not parts or parts[0] != "by" or any(p not in ("by", "nc", "sa", "nd") for p in parts):
        return "other"
    return "cc-" + "-".join(p for p in ("by", "nc", "nd", "sa") if p in parts)


def licence_ok(code):
    return code in ALLOWED_LICENCES


# ----------------------------------------------------------------------------- names

def tokens(name):
    """Lower-case ASCII letter runs of a name: 'H.-G. Brandl' gives ['h', 'g', 'brandl']."""
    s = unicodedata.normalize("NFKD", name.translate(cs.SPELL)).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z]+", s)


def split_credit(name):
    """The people of a joint credit. create_splits.JOINT plus the semicolon BioAcoustica uses."""
    return [p.strip() for q in re.split(r"\s*;\s*", name or "") for p in cs.JOINT.split(q) if p.strip()]


def given_compatible(a, b):
    """True when two lists of given-name tokens can belong to one person: aligned from the first, each pair
    is equal or one is the initial of the other. Both lists must be non-empty."""
    if not a or not b:
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        if (len(x) == 1 or len(y) == 1) and x[0] == y[0]:
            continue
        return False
    return True


class Held:
    """The fold-1 val and test recordists, in the forms the name test needs."""

    def __init__(self, names):
        self.names = sorted(names)
        self.key = {}            # name key -> held name (full credits and each person of a joint credit)
        self.tokset = {}         # frozenset of tokens (2 or more) -> held name
        self.people = []         # (tokens, held name) for each person
        for n in self.names:
            persons = split_credit(n) or [n]
            for p in {n, *persons}:
                k = cs.name_key(p)
                if len(k) >= 2:
                    self.key.setdefault(k, n)
                t = tokens(p)
                if len(t) >= 2:
                    self.tokset.setdefault(frozenset(t), n)
            for p in persons:
                self.people.append((tokens(p), n))

    def match(self, name, login=False):
        """('held' | 'possible' | '', held name, rule) for one person's name.

        held:     the same name key; the same name tokens in any order; every token of one name present in
                  the other, two or more tokens of two or more letters ('Alban Rodé Marchand' and
                  'Rodé Alban'); or the same surname with compatible given names ('H.-G. Brandl' and
                  'Hans-Georg Brandl').
        possible: a shared first or last token of three letters or more (a surname in either position); a
                  held one-word name that is a whole token of this name; or, for a login, a held surname or
                  one-word name of six letters or more inside the login.
        """
        if not name or not name.strip():
            return "", "", ""
        k = cs.name_key(name)
        if k in self.key and len(k) >= 2:
            return "held", self.key[k], "same name key"
        t = tokens(name)
        if len(t) >= 2 and frozenset(t) in self.tokset:
            return "held", self.tokset[frozenset(t)], "same name tokens"
        possible = ("", "", "")
        for ht, hn in self.people:
            hit = ""
            if len(ht) >= 2 and len(t) >= 2:
                small, big = (ht, t) if len(ht) <= len(t) else (t, ht)
                if all(len(x) >= 2 for x in small) and set(small) <= set(big):
                    return "held", hn, "every token of one name is in the other"
                if ht[-1] == t[-1] and len(t[-1]) >= 3:
                    if given_compatible(ht[:-1], t[:-1]):
                        return "held", hn, "same surname, compatible given names"
                    hit = "same surname, other given names"
                elif (ht[0] == t[-1] and len(ht[0]) >= 3) or (ht[-1] == t[0] and len(t[0]) >= 3):
                    hit = "surname in the other position"
            elif len(ht) == 1 and len(ht[0]) >= 3 and ht[0] in t and len(t) >= 2:
                hit = "held one-word name is a token"
            elif len(ht) >= 2 and len(t) == 1 and len(t[0]) >= 5 and t[0] in (ht[0], ht[-1]):
                hit = "name is one word of a held name"
            if not hit and login:
                piece = ht[-1] if len(ht) >= 2 else "".join(ht)
                if len(piece) >= 6 and piece in k:
                    hit = "login contains a held name"
            if hit and not possible[0]:
                possible = ("possible", hn, hit)
        return possible


def person_key(name, known_keys=()):
    """A key for one person in a curated archive: surname and first initial ('lindholm_t' for 'T. Lindholm',
    'Torsten Lindholm' and 'Thorsten Lindholm'). A name written surname first is turned round when that
    makes it one of known_keys (name keys of recordists we already have). One-word names keep their key."""
    t = tokens(name)
    if len(t) < 2:
        return "".join(t)
    if known_keys and cs.name_key(name) not in known_keys and "".join(t[1:] + t[:1]) in known_keys:
        t = t[1:] + t[:1]
    return f"{t[-1]}_{t[0][0]}"


def credit_key(name, known_keys=()):
    """person_key of each person of a credit, sorted and joined with '+'."""
    return "+".join(sorted({person_key(p, known_keys) for p in split_credit(name) if tokens(p)}))


# ----------------------------------------------------------------------------- the project's own tables

def load_project():
    """The class list, the held recordists and the known recordists.

    Reads recording_id, species and recordist of data/records.csv and the split column of
    data/splits/exp1_fold1.csv. Returns (classes, held, known) where classes is the sorted species of
    fold-1 train rows, held is a Held of val and test recordist names, and known maps a name key to
    (recordist name, role) for every recordist of records.csv, role being train, held or unsplit."""
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(HERE / "splits" / "exp1_fold1.csv"))}
    classes, held_names, role = set(), set(), {}
    with open(HERE / "records.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = split.get(r["recording_id"], "")
            who = r["recordist"]
            if s == "train":
                classes.add(r["species"])
            if s in ("val", "test"):
                held_names.add(who)
            rank = {"val": 3, "test": 3, "train": 2}.get(s, 1)
            if rank > role.get(who, 0):
                role[who] = rank
    # train_flagship.recordist: every credit holding Poveda is one held unit when any of them is held
    if any(POVEDA in n for n in held_names):
        held_names |= {n for n in role if POVEDA in n}
    known = {}
    for who, rank in role.items():
        label = "held" if who in held_names else {3: "held", 2: "train", 1: "unsplit"}[rank]
        for p in [who] + split_credit(who):
            k = cs.name_key(p)
            if len(k) >= 2 and (k not in known or label == "held"):
                known[k] = (who, label)
    return sorted(classes), Held(held_names), known


def known_match(name, known):
    """'recordist name (role)' when a person of this credit has the name key (in either word order), or the
    surname and compatible given names, of a recordist already in records.csv; else ''."""
    for p in split_credit(name):
        t = tokens(p)
        for k in [cs.name_key(p)] + (["".join(t[1:] + t[:1])] if len(t) >= 2 else []):
            if k in known:
                return f"{known[k][0]} ({known[k][1]})"
    by_surname = {}
    for who, label in set(known.values()):
        for q in split_credit(who) or [who]:
            t = tokens(q)
            if len(t) >= 2:
                by_surname.setdefault(t[-1], []).append((t, who, label))
    for p in split_credit(name):
        t = tokens(p)
        if len(t) >= 2:
            for ht, who, label in sorted(by_surname.get(t[-1], []), key=lambda x: (x[2] != "held", x[1])):
                if given_compatible(ht[:-1], t[:-1]):
                    return f"{who} ({label})"
    return ""


def summarize(rows):
    """The counts the hand-over report needs, from manifest rows (dicts of strings)."""
    import statistics
    from collections import Counter
    ok = [r for r in rows if r["status"] == "ok"]
    durs = sorted(float(r["duration_s"]) for r in ok if r["duration_s"] not in ("", None))
    out = {
        "listed": len(rows),
        "by_status": dict(Counter(r["status"] if not r["status"].startswith("failed") else "failed"
                                  for r in rows).most_common()),
        "failed_reasons": dict(Counter(r["status"] for r in rows if r["status"].startswith("failed")).most_common()),
        "downloaded": len(ok),
        "bytes": sum(int(r["bytes"]) for r in ok if r["bytes"] not in ("", None)),
        "by_format": dict(Counter(f"{r['format']}/{r['codec']}" for r in ok).most_common()),
        "by_rate_class": dict(Counter(rate_class(r["sample_rate"]) for r in ok).most_common()),
        "by_sample_rate": dict(Counter(str(r["sample_rate"]) for r in ok).most_common(12)),
        "duration_median_s": round(statistics.median(durs), 1) if durs else None,
        "duration_share_under_6s": round(sum(d < 6 for d in durs) / len(durs), 3) if durs else None,
        "duration_share_over_60s": round(sum(d > 60 for d in durs) / len(durs), 3) if durs else None,
        "duration_hours": round(sum(durs) / 3600, 1),
        "by_licence_downloaded": dict(Counter(r["licence"] for r in ok).most_common()),
        "by_licence_listed": dict(Counter(r["licence"] for r in rows).most_common()),
        "species_mapped_downloaded": len({r["species_mapped"] for r in ok if r["species_mapped"]}),
        "downloaded_on_class_species": sum(bool(r["species_mapped"]) for r in ok),
        "recordist_keys_downloaded": len({r["recordist_key"] for r in ok}),
        "possible_held_rows": sum("possible_held" in r["flags"].split(";") for r in rows),
        "possible_held_downloaded": sum("possible_held" in r["flags"].split(";") for r in ok),
    }
    return out


# ----------------------------------------------------------------------------- http

class MinInterval:
    """At most one start every `seconds`, across threads."""

    def __init__(self, seconds, clock=time.monotonic, sleep=time.sleep):
        self.seconds, self.clock, self.sleep = seconds, clock, sleep
        self.lock, self.next = threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = self.clock()
            start = max(now, self.next)
            self.next = start + self.seconds
        if start > now:
            self.sleep(start - now)


class ByteBudget:
    """A cap on bytes per second averaged from the first byte on (0 means no cap)."""

    def __init__(self, bytes_per_s, clock=time.monotonic, sleep=time.sleep):
        self.rate, self.clock, self.sleep = bytes_per_s, clock, sleep
        self.lock, self.t0, self.used = threading.Lock(), None, 0

    def take(self, n):
        if not self.rate:
            return
        with self.lock:
            now = self.clock()
            if self.t0 is None:
                self.t0 = now
            self.used += n
            ahead = self.used / self.rate - (now - self.t0)
        if ahead > 0:
            self.sleep(ahead)


def backoff_s(attempt, retry_after=None, base=5.0, cap=300.0):
    """Seconds to wait before retry number `attempt` (0 for the first retry): base doubled each time, never
    under a Retry-After the server sent, never over cap."""
    wait = base * (2 ** attempt)
    try:
        wait = max(wait, float(retry_after)) if retry_after not in (None, "") else wait
    except (TypeError, ValueError):
        pass
    return min(wait, cap)


def retryable(code):
    """429 and 5xx are worth another try; other HTTP errors are final."""
    return code == 429 or 500 <= code <= 599


def host_ok(url, hosts):
    """https only, and the host is one of `hosts` or a subdomain of one."""
    u = urllib.parse.urlsplit(url or "")
    h = (u.hostname or "").lower()
    return u.scheme == "https" and any(h == a or h.endswith("." + a) for a in hosts)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, hosts):
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not host_ok(newurl, self.hosts):
            raise urllib.error.HTTPError(req.full_url, code, f"redirect to a host not on the list: {newurl[:80]}",
                                         headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener(hosts):
    """An opener with no cookies, no proxy auth, and redirects only to `hosts`."""
    return urllib.request.build_opener(_Redirects(hosts))


def get_json(url, hosts, limiter=None, tries=5, timeout=90, log=print):
    """GET a JSON document politely. Raises RuntimeError when the host keeps refusing."""
    if not host_ok(url, hosts):
        raise RuntimeError(f"host not on the list: {url[:80]}")
    op = opener(hosts)
    for i in range(tries):
        if limiter:
            limiter.wait()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with op.open(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if not retryable(e.code) or i == tries - 1:
                raise RuntimeError(f"HTTP {e.code} for {url[:120]}") from None
            wait = backoff_s(i, e.headers.get("Retry-After"))
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if i == tries - 1:
                raise RuntimeError(f"{type(e).__name__} for {url[:120]}: {e}") from None
            wait = backoff_s(i)
        log(f"retry in {wait:.0f} s: {url[:100]}")
        time.sleep(wait)


# ----------------------------------------------------------------------------- species mapping

def gbif_matches(names, cache_path, log=print):
    """GBIF backbone match of each name (order Orthoptera as a hint), cached in one JSON file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = sorted(n for n in set(names) if n and n not in cache)
    lim = MinInterval(0.34)
    keep = ("usageKey", "acceptedUsageKey", "canonicalName", "rank", "status", "confidence", "matchType",
            "order", "family", "genus", "species", "speciesKey")
    for i, n in enumerate(todo):
        q = urllib.parse.urlencode({"name": n, "order": "Orthoptera"})
        d = get_json(f"{GBIF}/species/match?{q}", ("api.gbif.org",), lim, log=log)
        cache[n] = {k: d[k] for k in keep if k in d}
        if i % 50 == 49 or i == len(todo) - 1:
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
            log(f"gbif match {i + 1}/{len(todo)}")
    return cache


def class_index(classes, matches):
    """(species key -> class name, class names with no usable backbone match, keys shared by two classes)."""
    by_key, unmatched, clash = {}, [], []
    for c in classes:
        m = matches.get(c) or {}
        k = m.get("speciesKey")
        if not k or m.get("matchType") not in ("EXACT", "FUZZY") or m.get("order", "Orthoptera") != "Orthoptera":
            unmatched.append(c)
        elif k in by_key and by_key[k] != c:
            clash.append((k, by_key[k], c))
        else:
            by_key[k] = c
    return by_key, unmatched, clash


def map_species(name, classes, by_key, match=None, species_key=None):
    """(class name or '', how). `species_key` is a backbone species key the source already carries (GBIF
    occurrences); `match` is the cached species/match result for `name` (sources that give a name only).

    how is one of: 'gbif species key' (the source's own backbone key is a class key), 'exact name',
    'gbif accepted name' (the name is the accepted name of a class key), 'gbif synonym' (the backbone lists
    the name as a synonym of a class), 'gbif fuzzy match' (spelling variant, to be checked by eye), ''."""
    if species_key and species_key in by_key:
        return by_key[species_key], "gbif species key"
    if name in classes:
        return name, "exact name"
    m = match or {}
    k = m.get("speciesKey")
    if k in by_key and m.get("rank") in ("SPECIES", "SUBSPECIES", "VARIETY", "FORM"):
        if m.get("matchType") == "EXACT":
            return by_key[k], "gbif accepted name" if m.get("status") == "ACCEPTED" else "gbif synonym"
        if m.get("matchType") == "FUZZY":
            return by_key[k], "gbif fuzzy match"
    return "", ""


# ----------------------------------------------------------------------------- files

def file_ext(url, content_type=""):
    """A safe extension for a media URL: its own when it is a known audio one, else one from the content
    type, else 'bin'. Never anything else from the source."""
    path = urllib.parse.urlsplit(url or "").path
    m = re.search(r"\.([A-Za-z0-9]{2,4})$", path)
    if m and m.group(1).lower() in AUDIO_EXT:
        return m.group(1).lower()
    return TYPE_EXT.get((content_type or "").split(";")[0].strip().lower(), "bin")


def file_name(recording_id, url, content_type=""):
    if not ID_OK.match(recording_id):
        raise ValueError(f"bad recording id {recording_id!r}")
    return f"{recording_id}.{file_ext(url, content_type)}"


def parse_probe(doc):
    """The manifest fields from `ffprobe -show_format -show_streams` JSON (first audio stream)."""
    fmt = doc.get("format") or {}
    st = next((s for s in doc.get("streams") or [] if s.get("codec_type") == "audio"), None)
    if st is None:
        return None

    def num(v, kind=float):
        try:
            return kind(float(v))
        except (TypeError, ValueError):
            return ""
    dur = num(st.get("duration")) if num(st.get("duration")) != "" else num(fmt.get("duration"))
    rate = num(st.get("bit_rate"), int) if num(st.get("bit_rate"), int) != "" else num(fmt.get("bit_rate"), int)
    return {"format": fmt.get("format_name", ""), "codec": st.get("codec_name", ""),
            "sample_rate": num(st.get("sample_rate"), int), "channels": num(st.get("channels"), int),
            "bitrate": rate, "duration_s": round(dur, 3) if dur != "" else ""}


def ffprobe(path):
    """parse_probe of one local file, or None when ffprobe finds no audio. Local-file protocol only, so a
    file that is really a playlist cannot make ffprobe fetch anything."""
    try:
        p = subprocess.run([FFPROBE, "-v", "error", "-protocol_whitelist", "file", "-print_format", "json",
                            "-show_format", "-show_streams", str(Path(path).resolve())],
                           capture_output=True, timeout=180, cwd=str(HERE), stdin=subprocess.DEVNULL)
        return parse_probe(json.loads(p.stdout or b"{}"))
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None


def rate_class(sr):
    """'under 44.1 kHz', '44.1 or 48 kHz', 'higher' or ''."""
    try:
        sr = int(sr)
    except (TypeError, ValueError):
        return ""
    return "under 44.1 kHz" if sr < 44100 else "44.1 or 48 kHz" if sr <= 48000 else "higher"


# ----------------------------------------------------------------------------- state and manifest

def load_state(path):
    """recording_id -> the last result line of the append-only state file."""
    out = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    out[d["recording_id"]] = d
                except (json.JSONDecodeError, KeyError):
                    continue          # a line cut off by a kill
    return out


def complete(row, st, audio_dir):
    """True when the file of this row is already here: state says ok and the file has the recorded size."""
    if not st or st.get("status") != "ok" or not st.get("file_name"):
        return False
    p = audio_dir / st["file_name"]
    return p.is_file() and p.stat().st_size == st.get("bytes")


def merge_state(row, st):
    """The manifest row after a download attempt. Rows that were never to be fetched keep their status."""
    out = dict(row)
    if row.get("status") != "pending" or not st:
        return out
    for k in ("file_name", "bytes", "sha256", "format", "codec", "sample_rate", "channels", "bitrate",
              "duration_s", "status"):
        if k in st:
            out[k] = st[k]
    return out


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path, columns, rows):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    tmp.replace(path)


def clean_text(s):
    """Free text for a CSV cell: tags dropped, white space folded, no dashes longer than a hyphen."""
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = s.replace(chr(0x2014), "-").replace(chr(0x2013), "-")
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------- downloader

class Stop(Exception):
    pass


class Downloader:
    """Fetch every pending row into audio_dir. Resumable: a row whose file is complete is skipped."""

    def __init__(self, source_dir, hosts, workers, start_interval_s=0.0, bytes_per_s=0, max_bytes=3 * 10**9,
                 floor_bytes=DISK_FLOOR_BYTES):
        self.dir = Path(source_dir)
        self.audio = self.dir / "audio"
        self.audio.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.jsonl"
        self.log_path = self.dir / "download.log"
        self.hosts, self.workers, self.max_bytes, self.floor = hosts, workers, max_bytes, floor_bytes
        self.starts = MinInterval(start_interval_s) if start_interval_s else None
        self.budget = ByteBudget(bytes_per_s)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.stop_reason = ""
        self.fails_in_a_row = 0
        self.done = self.failed = self.bytes = 0

    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        with self.lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def record(self, res):
        with self.lock:
            with open(self.state_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            if res["status"] == "ok":
                self.done += 1
                self.bytes += res["bytes"]
                self.fails_in_a_row = 0
            else:
                self.failed += 1
                self.fails_in_a_row += 1
                if self.fails_in_a_row >= MAX_CONSECUTIVE_FAILURES and not self.stop.is_set():
                    self.stop_reason = f"{MAX_CONSECUTIVE_FAILURES} failures in a row"
                    self.stop.set()

    def fetch_once(self, row, part):
        """One GET into `part`. Returns (bytes, sha256, content type). Raises HTTPError and friends."""
        if self.starts:
            self.starts.wait()
        req = urllib.request.Request(row["media_url"], headers={"User-Agent": UA, "Accept": "*/*"})
        h, n = hashlib.sha256(), 0
        with opener(self.hosts).open(req, timeout=120) as r:
            want = r.headers.get("Content-Length")
            want = int(want) if want and want.isdigit() else None
            if want is not None:
                if want > self.max_bytes:
                    raise Stop(f"failed: {want} bytes is over the per-file limit")
                if shutil.disk_usage("/").free - want < self.floor:
                    self.stop_reason = "free disk space would fall under the floor"
                    self.stop.set()
                    raise Stop("failed: disk floor")
            with open(part, "wb") as f:
                while True:
                    if self.stop.is_set():
                        raise Stop("failed: run stopped")
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    n += len(chunk)
                    if n > self.max_bytes:
                        raise Stop("failed: over the per-file limit")
                    f.write(chunk)
                    h.update(chunk)
                    self.budget.take(len(chunk))
            if want is not None and n != want:
                raise ConnectionError(f"got {n} of {want} bytes")
            return n, h.hexdigest(), r.headers.get("Content-Type", "")

    def one(self, row):
        if self.stop.is_set():
            return
        rid = row["recording_id"]
        res = {"recording_id": rid}
        if shutil.disk_usage("/").free < self.floor + 10**9:
            self.stop_reason = "free disk space is at the floor"
            self.stop.set()
            return
        if not host_ok(row["media_url"], self.hosts):
            res["status"] = "failed: media host not on the list"
            self.record(res)
            self.log(f"{rid} {res['status']}")
            return
        name = file_name(rid, row["media_url"], row.get("declared_type", ""))
        part = self.audio / (name + ".part")
        status = ""
        for attempt in range(5):
            try:
                n, digest, ctype = self.fetch_once(row, part)
                final = self.audio / name
                part.replace(final)
                probe = ffprobe(final)
                res.update({"file_name": name, "bytes": n, "sha256": digest, "content_type": ctype})
                if probe is None:
                    res["status"] = "failed: ffprobe finds no audio stream"
                else:
                    res.update(probe)
                    res["status"] = "ok"
                status = res["status"]
                break
            except Stop as e:
                status = str(e)
                break
            except urllib.error.HTTPError as e:
                status = f"failed: HTTP {e.code}"
                if not retryable(e.code):
                    break
                wait = backoff_s(attempt, e.headers.get("Retry-After") if e.headers else None)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                status = f"failed: {type(e).__name__} {str(e)[:80]}"
                wait = backoff_s(attempt)
            if attempt < 4 and not self.stop.is_set():
                self.log(f"{rid} {status}; retry in {wait:.0f} s")
                self.stop.wait(wait)
        if part.exists():
            part.unlink()
        if status == "failed: run stopped" or (status == "failed: disk floor"):
            self.log(f"{rid} not fetched: {status}")
            return                                  # not a verdict on the file: leave it pending
        res["status"] = status
        self.record(res)
        self.log(f"{rid} {status} {res.get('bytes', '')} {res.get('format', '')} {res.get('duration_s', '')}")

    def run(self, rows, retry_failed=True):
        state = load_state(self.state_path)
        todo = []
        for r in rows:
            if r.get("status") != "pending":
                continue
            st = state.get(r["recording_id"])
            if complete(r, st, self.audio):
                continue
            if st and st.get("status", "").startswith("failed") and not retry_failed:
                continue
            if st and re.match(r"failed: HTTP (404|410)", st.get("status", "")):
                continue                            # gone at the source: do not ask again
            todo.append(r)
        self.log(f"start: {len(todo)} to fetch, {sum(r.get('status') == 'pending' for r in rows) - len(todo)} "
                 f"already settled, workers {self.workers}")
        t0 = time.monotonic()
        with ThreadPoolExecutor(self.workers) as ex:
            for i, _ in enumerate(ex.map(self.one, todo)):
                if i % 200 == 199:
                    self.log(f"progress: {i + 1}/{len(todo)} rows, {self.done} ok, {self.failed} failed, "
                             f"{self.bytes / 1e9:.2f} GB, {time.monotonic() - t0:.0f} s")
        self.log(f"end: {self.done} ok, {self.failed} failed, {self.bytes / 1e9:.2f} GB"
                 + (f"; STOPPED: {self.stop_reason}" if self.stop_reason else ""))
        return self.stop_reason
