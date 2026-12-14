"""Whether a host may be fetched from, under DECISIONS D41: new audio only from sources that allow AI training.

    uv run --offline python -I data/source_policy.py HOST [PATH ...]     # network: robots.txt, tdmrep, one HEAD

check_host(host, paths) returns a Verdict: allowed (bool), the reasons it is blocked (empty when allowed), notes,
and the interval in seconds to keep between requests (one second, or the robots.txt Crawl-delay when longer).
data/fetch_more.py calls it before any request to a host beyond robots.txt and terms pages.

A host is blocked when any of these holds:
- it is, or is under, a domain in SHUT (inaturalist.org with its open-data bucket, xeno-canto.org,
  observation.org);
- its robots.txt disallows one of the paths for any token of AGENTS, three AI crawler user agents and `*` (RFC
  9309: the group of the agent, else `*`, an agent line matched on its product token so `ExampleBot/1.0` names
  ExampleBot; longest match wins, a tie goes to Allow; up to 5 redirects of robots.txt are followed, and one still
  unresolved blocks;
  a robots.txt that answers 4xx allows all, a 5xx or no answer blocks);
- robots.txt, a response header or a TDM reservation file reserves AI training or text and data mining: a
  Content-Signal with ai-train=no, X-Robots-Tag noai or noimageai, a tdm-reservation header or
  /.well-known/tdmrep.json entry of 1 that covers the path;
- the host answers a robots.txt or the HEAD of a path with a bot check (a challenge page or header);
- its terms have not been read, or they forbid automated download or machine-learning use (TERMS, by hand).
The licence of each file is checked per row (licence_ok), not per host.

Network use: user agent "Mozilla/5.0", nothing about the project, at most one request a second.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

UA = "Mozilla/5.0"
AGENTS = ("ClaudeBot", "Claude-Web", "anthropic-ai", "*")
SHUT = {        # nothing further from these, by any host or route
    "inaturalist.org": "D41: inaturalist.org reserves AI training (Content-Signal ai-train=no)",
    "inaturalist-open-data.s3.amazonaws.com": "D41: the iNaturalist open-data bucket",
    "xeno-canto.org": "D41: xeno-canto.org's robots.txt disallows AI crawler user agents",
    "observation.org": "D41: observation.org disallows AI crawler user agents and serves a bot check",
}
LICENCES = ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa", "public-domain")
MIN_INTERVAL_S = 1.0

# host -> (terms verdict "ok" or "forbids", what was read, date). Read by hand; a host not here is blocked.
TERMS = {
    "api.gbif.org": ("ok", "GBIF technical docs (techdocs.gbif.org/en/data-use) invite scripted API use; terms pages "
                     "on www.gbif.org sit behind a bot check and were not read; data use follows each record's "
                     "licence", "2026-12-10"),
    "s3.hpc.ut.ee": ("ok", "PlutoF (University of Tartu) offers public machine-readable web services; no terms "
                     "restrict download or ML use; files carry per-record licences", "2026-12-10"),
    "ans-images.ansp.org": ("ok", "ANSP publishes no terms of use page (404); files are published to GBIF with a "
                            "CC BY-NC media licence", "2026-12-10"),
    "upload.wikimedia.org": ("forbids", "Wikimedia's User-Agent policy asks automated clients for a contact "
                             "address, which this project does not send; a generic agent is answered 429 with "
                             "Retry-After 600 (2 files fetched of 58)", "2026-12-10"),
    "commons.wikimedia.org": ("forbids", "the Wikimedia User-Agent policy that applies to upload.wikimedia.org "
                              "applies to every Wikimedia host: automated clients must send a contact address, which "
                              "this project does not send", "2026-12-10"),
    "api.datacite.org": ("forbids", "DataCite API docs (support.datacite.org/docs/api) ask scripted clients to send a "
                         "User-Agent with a mailto contact, which this project does not send (as for Wikimedia)",
                         "2026-12-10"),
    "data.meteostat.net": ("ok", "Meteostat terms (meteostat.net/docs/terms) bar only automated account creation; "
                           "data under CC BY 4.0 with credit to Meteostat and its providers (docs/license); the AI "
                           "page states no restriction; robots.txt has no rules and no content signal; station "
                           "temperatures only, no audio", "2026-12-10"),
    "datadryad.org": ("ok", "Dryad End User Terms (20 May 2025): reuse encouraged; no bar on automated download "
                      "or ML; robots.txt Crawl-delay 5 and /downloads disallowed", "2026-12-10"),
}


@dataclass
class Verdict:
    host: str
    allowed: bool
    reasons: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    interval_s: float = MIN_INTERVAL_S


def shut_reason(host):
    host = (host or "").lower().rstrip(".")
    for d, why in SHUT.items():
        if host == d or host.endswith("." + d):
            return why
    return ""


def licence_ok(code):
    return (code or "").lower() in LICENCES


# ----------------------------------------------------------------------------- robots.txt

def agent_token(value):
    """The product token of a User-agent line in lower case: 'ExampleBot/1.0' and 'ExampleBot (+https://x)' give
    'examplebot' (RFC 9309 matches the product token, without its version)."""
    return re.split(r"[/\s(]", value.strip(), maxsplit=1)[0].lower() or value.strip().lower()


def parse_robots(text):
    """(groups, signals, delays): groups as [(agents in lower case, [(allow, pattern)])], the Content-Signal values
    anywhere in the file, and agent -> Crawl-delay seconds."""
    groups, signals, delays = [], [], {}
    agents, rules, last_ua = [], [], False
    for raw in (text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            if not last_ua and (agents or rules):
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(agent_token(value))
            last_ua = True
            continue
        last_ua = False
        if key in ("allow", "disallow"):
            if agents:
                rules.append((key == "allow", value))
        elif key == "content-signal":
            signals.append(value)
        elif key == "crawl-delay":
            try:
                for a in agents or ["*"]:
                    delays[a] = float(value)
            except ValueError:
                pass
    if agents:
        groups.append((agents, rules))
    return groups, signals, delays


def _rules_for(groups, agent):
    agent = agent.lower()
    mine = [r for a, rr in groups if agent != "*" and any(x != "*" and x == agent for x in a) for r in rr]
    if mine or (agent != "*" and any(agent in a for a, _ in groups)):
        return mine
    return [r for a, rr in groups if "*" in a for r in rr]


def _match(pattern, path):
    """Length of the match of a robots.txt pattern at the start of path, or -1."""
    if pattern == "":
        return -1
    rx = "".join(".*" if c == "*" else "$" if c == "$" and i == len(pattern) - 1 else re.escape(c)
                 for i, c in enumerate(pattern))
    return len(pattern) if re.match(rx, path) else -1


def path_allowed(groups, agent, path):
    best, allow = -1, True
    for is_allow, pattern in _rules_for(groups, agent):
        n = _match(pattern, path)
        if n > best or (n == best and n >= 0 and is_allow):
            best, allow = n, is_allow if n >= 0 else allow
    return allow


def reserved(signals):
    """The content signals that reserve AI training."""
    return [s for s in signals if re.search(r"ai-train\s*=\s*no", s, re.I)]


def robots_reasons(text, paths):
    groups, signals, delays = parse_robots(text)
    reasons = [f"robots.txt disallows {p} for {a}" for p in paths for a in AGENTS if not path_allowed(groups, a, p)]
    reasons += [f"robots.txt Content-Signal reserves AI training: {s}" for s in reserved(signals)]
    delay = max([d for a, d in delays.items() if a in [x.lower() for x in AGENTS]] or [0.0])
    return reasons, delay


# ----------------------------------------------------------------------------- headers, tdmrep, bot checks

def header_reasons(headers):
    h = {k.lower(): v for k, v in (headers or {}).items()}
    out = []
    tags = h.get("x-robots-tag", "").lower()
    for t in ("noai", "noimageai"):
        if re.search(rf"\b{t}\b", tags):
            out.append(f"X-Robots-Tag {t}")
    if reserved([h.get("content-signal", "")]):
        out.append(f"Content-Signal header {h['content-signal']}")
    if h.get("tdm-reservation", "").strip() == "1":
        out.append("tdm-reservation header 1")
    if h.get("cf-mitigated", "").lower() == "challenge":
        out.append("bot check (cf-mitigated challenge)")
    if h.get("x-amzn-waf-action", "").lower() in ("challenge", "captcha"):
        out.append(f"bot check (x-amzn-waf-action {h['x-amzn-waf-action'].lower()})")
    return out


def body_reasons(body):
    """A bot check or an AI reservation in a page."""
    text = (body or "")[:20000].lower()
    out = []
    if re.search(r"just a moment\.\.\.|checking if you are not a bot|cf-challenge|captcha|anubis|unusual traffic", text):
        out.append("bot check page")
    if re.search(r"mod_security", text):
        out.append("bot filter page (Mod_Security)")
    if re.search(r"<meta[^>]+name=[\"'](robots|ai)[\"'][^>]+content=[\"'][^\"']*\bnoai\b", text):
        out.append("meta noai")
    if re.search(r"<meta[^>]+name=[\"']tdm-reservation[\"'][^>]+content=[\"']1", text):
        out.append("meta tdm-reservation 1")
    return out


def tdmrep_reasons(doc, paths):
    """/.well-known/tdmrep.json: entries with tdm-reservation 1 whose location covers a path."""
    out = []
    for e in doc if isinstance(doc, list) else []:
        if str(e.get("tdm-reservation")) != "1":
            continue
        loc = e.get("location", "")
        rx = "^" + re.escape(loc).replace(r"\*", ".*") + ("$" if loc and not loc.endswith("*") else "")
        for p in paths:
            if re.match(rx, p) or loc in ("", "*", "/*"):
                out.append(f"tdmrep.json reserves {loc or '*'}")
                break
    return out


# ----------------------------------------------------------------------------- the check

def fetch(url, method="GET", timeout=30):
    """(status, headers, text) or (None, {}, error). Redirects are not followed."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=timeout) as r:
            body = r.read(200_000).decode("utf-8", "replace") if method == "GET" else ""
            return r.status, dict(r.headers), body
    except urllib.error.HTTPError as e:
        body = e.read(20_000).decode("utf-8", "replace") if method == "GET" else ""
        return e.code, dict(e.headers or {}), body
    except Exception as e:                    # noqa: BLE001 - any failure is reported as no answer
        return None, {}, f"{type(e).__name__}: {e}"


FILE_REFUSED = (401, 403, 406, 429)   # a file answer that refuses a generic agent: login, forbidden, not acceptable,
                                      # rate limited; the host is blocked rather than tried again in another way
MAX_REDIRECTS = 5          # RFC 9309 2.3.1.2: follow at least five consecutive redirects


def robots_answer(host, get=fetch, pause=MIN_INTERVAL_S):
    """(status, headers, body, hops): the answer to robots.txt after following up to MAX_REDIRECTS redirects,
    across hosts too. A redirect still unresolved after that, or one without a Location, comes back as its 3xx
    status, which check_host treats as a block."""
    url = f"https://{host}/robots.txt"
    status, headers, body = get(url)
    hops = 0
    while status is not None and 300 <= status < 400 and hops < MAX_REDIRECTS:
        loc = {k.lower(): v for k, v in (headers or {}).items()}.get("location", "")
        if not loc:
            break
        url = urllib.parse.urljoin(url, loc)
        hops += 1
        time.sleep(pause)
        status, headers, body = get(url)
    return status, headers, body, hops


def check_host(host, paths=("/",), get=fetch, pause=MIN_INTERVAL_S, terms=TERMS):
    """The verdict for a host and the paths to be fetched from it (robots.txt, tdmrep.json, one HEAD)."""
    host = host.lower()
    v = Verdict(host, True)
    why = shut_reason(host)
    if why:
        v.reasons.append(why)
    status, headers, body, hops = robots_answer(host, get, pause)
    if hops:
        v.notes.append(f"robots.txt followed {hops} redirect(s)")
    if status is not None and 300 <= status < 400:
        v.reasons.append(f"robots.txt redirect not resolved within {MAX_REDIRECTS} hops ({status})")
    elif status is None or status >= 500:
        v.reasons.append(f"robots.txt did not answer ({status or body[:60]})")
    elif 400 <= status < 500:
        v.reasons += [r for r in header_reasons(headers) + body_reasons(body) if "bot check" in r or "bot filter" in r]
        if status in (401, 403) and "bot check page" in v.reasons:
            v.reasons.append(f"robots.txt answers {status} with an access restriction")
        v.notes.append(f"robots.txt answers {status}: no rules")
    else:
        reasons, delay = robots_reasons(body, paths)
        v.reasons += reasons
        v.interval_s = max(MIN_INTERVAL_S, delay)
        v.reasons += header_reasons(headers) + body_reasons(body if status < 300 and "<html" in body[:500].lower()
                                                            else "")
    time.sleep(pause)
    status, headers, body = get(f"https://{host}/.well-known/tdmrep.json")
    if status == 200:
        try:
            v.reasons += tdmrep_reasons(json.loads(body), paths)
        except json.JSONDecodeError:
            v.notes.append("tdmrep.json is not JSON")
    v.reasons += [r for r in header_reasons(headers) if "bot check" in r]
    time.sleep(pause)
    status, headers, body = get(f"https://{host}{paths[0]}", method="HEAD")
    v.reasons += header_reasons(headers)
    v.notes.append(f"HEAD {paths[0]}: {status}")
    if status in FILE_REFUSED:
        v.reasons.append(f"file HEAD answers {status}")
    elif status in (405, 501) and not v.reasons:        # HEAD not served: the file is asked once with GET
        time.sleep(pause)
        status, headers, body = get(f"https://{host}{paths[0]}")
        v.reasons += header_reasons(headers)
        v.notes.append(f"GET {paths[0]}: {status}")
        if status in FILE_REFUSED:
            v.reasons.append(f"file GET answers {status}")
    t = terms.get(host)
    if t is None:
        v.reasons.append("terms not read")
    elif t[0] != "ok":
        v.reasons.append(f"terms: {t[1]}")
    else:
        v.notes.append(f"terms ({t[2]}): {t[1]}")
    v.reasons = list(dict.fromkeys(v.reasons))
    v.allowed = not v.reasons
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("host")
    ap.add_argument("paths", nargs="*", default=["/"])
    ap.add_argument("--out", type=Path, help="append the verdict as one JSON line")
    a = ap.parse_args(argv)
    v = check_host(a.host, tuple(a.paths))
    line = json.dumps({**v.__dict__, "date": time.strftime("%Y-%m-%d")})
    print(line)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")
    return 0 if v.allowed else 1


if __name__ == "__main__":
    sys.exit(main())
