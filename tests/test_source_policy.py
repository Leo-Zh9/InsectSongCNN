"""data/source_policy.py: the D41 check of a host, on invented robots.txt texts and answers. No network.

    uv run --offline --with pytest pytest tests/test_source_policy.py -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import source_policy as sp  # noqa: E402

CLEAN = """User-agent: *
Disallow: /private/
Allow: /private/sounds/
Crawl-delay: 2
"""
CLAUDE_OUT = """User-agent: ClaudeBot
User-agent: anthropic-ai
Disallow: /

User-agent: *
Disallow:
"""
SIGNAL = """User-agent: *
Content-Signal: search=yes, ai-train=no
Allow: /
"""


def answers(robots=(200, {}, CLEAN), tdm=(404, {}, ""), head=(200, {"Content-Type": "audio/mpeg"}, "")):
    def get(url, method="GET"):
        if url.endswith("/robots.txt"):
            return robots
        if url.endswith("/.well-known/tdmrep.json"):
            return tdm
        return head
    return get


def check(host="files.example.org", paths=("/sounds/a.mp3",), terms=None, **kw):
    terms = {host: ("ok", "read", "2026-12-10")} if terms is None else terms
    return sp.check_host(host, paths, get=answers(**kw), pause=0, terms=terms)


def test_a_clean_host_is_allowed_with_its_crawl_delay():
    v = check()
    assert v.allowed and v.reasons == [] and v.interval_s == 2.0


def test_claude_agents_disallowed_blocks_even_when_star_allows():
    v = check(robots=(200, {}, CLAUDE_OUT))
    assert not v.allowed
    assert any("ClaudeBot" in r for r in v.reasons) and any("anthropic-ai" in r for r in v.reasons)
    assert not any("Claude-Web" in r for r in v.reasons)          # not named, so the `*` group applies


def test_an_ai_train_no_signal_blocks():
    v = check(robots=(200, {}, SIGNAL))
    assert not v.allowed and any("ai-train=no" in r for r in v.reasons)


def test_longest_match_and_allow_on_a_tie():
    groups, _, _ = sp.parse_robots(CLEAN)
    assert sp.path_allowed(groups, "*", "/private/sounds/x.wav")
    assert not sp.path_allowed(groups, "*", "/private/notes.txt")
    tie, _, _ = sp.parse_robots("User-agent: *\nDisallow: /a\nAllow: /a\n")
    assert sp.path_allowed(tie, "ClaudeBot", "/a/b")
    wild, _, _ = sp.parse_robots("User-agent: *\nDisallow: /*.mp3$\n")
    assert not sp.path_allowed(wild, "*", "/x/y.mp3") and sp.path_allowed(wild, "*", "/x/y.mp3.txt")


def test_a_path_outside_the_disallowed_part_is_allowed():
    v = check(paths=("/public/a.wav",))
    assert v.allowed


def test_a_disallowed_path_blocks():
    v = check(paths=("/private/a.wav",))
    assert not v.allowed and any("/private/a.wav" in r for r in v.reasons)


def test_robots_4xx_allows_all_and_5xx_or_silence_blocks():
    assert check(robots=(404, {}, "not found")).allowed
    assert not check(robots=(503, {}, "")).allowed
    assert not check(robots=(None, {}, "TimeoutError")).allowed


def test_a_bot_check_blocks():
    page = "<html><head><title>Just a moment...</title></head></html>"
    assert not check(robots=(403, {"cf-mitigated": "challenge"}, page)).allowed
    assert not check(robots=(200, {}, "<html>" + page)).allowed
    limited = "<html><p>Access to this resource has been restricted due to unusual traffic.</p></html>"
    assert not check(robots=(403, {}, limited)).allowed


@pytest.mark.parametrize("headers", [{"X-Robots-Tag": "noai, noimageai"}, {"tdm-reservation": "1"},
                                     {"Content-Signal": "ai-train=no"}])
def test_reservation_headers_on_the_file_block(headers):
    v = check(head=(200, headers, ""))
    assert not v.allowed


def test_a_tdmrep_entry_that_covers_the_path_blocks():
    doc = json.dumps([{"location": "/sounds/*", "tdm-reservation": 1}])
    assert not check(tdm=(200, {}, doc)).allowed
    other = json.dumps([{"location": "/images/*", "tdm-reservation": 1}])
    assert check(tdm=(200, {}, other)).allowed


def test_unread_terms_block():
    v = check(terms={})
    assert not v.allowed and "terms not read" in v.reasons


@pytest.mark.parametrize("host", ["www.inaturalist.org", "api.inaturalist.org", "static.inaturalist.org",
                                  "inaturalist-open-data.s3.amazonaws.com", "xeno-canto.org", "observation.org"])
def test_d41_domains_are_shut_whatever_they_answer(host):
    v = check(host=host)
    assert not v.allowed and any("D41" in r for r in v.reasons)


def test_licences_allow_derivatives_only():
    assert all(sp.licence_ok(c) for c in ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa", "public-domain"))
    assert not any(sp.licence_ok(c) for c in ("cc-by-nd", "cc-by-nc-nd", "none", "", "other"))


# ----------------------------------------------------------------------------- redirects and versioned agents

def chain(answers_by_url, head=(200, {"Content-Type": "audio/mpeg"}, "")):
    """A network stub that answers each URL from a table; tdmrep.json answers 404 and anything else `head`."""
    def get(url, method="GET"):
        if url in answers_by_url:
            return answers_by_url[url]
        if url.endswith("/.well-known/tdmrep.json"):
            return (404, {}, "")
        return head
    return get


def check_chain(table, host="files.example.org"):
    return sp.check_host(host, ("/sounds/a.mp3",), get=chain(table), pause=0,
                         terms={host: ("ok", "read", "2026-12-10")})


def test_a_robots_redirect_is_followed_and_its_rules_apply():
    table = {"https://files.example.org/robots.txt": (301, {"Location": "https://www.example.org/robots.txt"}, ""),
             "https://www.example.org/robots.txt": (200, {}, CLAUDE_OUT)}
    v = check_chain(table)
    assert not v.allowed and any("ClaudeBot" in r for r in v.reasons)
    table["https://www.example.org/robots.txt"] = (200, {}, CLEAN)
    v = check_chain(table)
    assert v.allowed and v.interval_s == 2.0 and any("1 redirect" in n for n in v.notes)


def test_a_relative_robots_redirect_is_resolved_against_the_url():
    table = {"https://files.example.org/robots.txt": (302, {"location": "/static/robots.txt"}, ""),
             "https://files.example.org/static/robots.txt": (200, {}, SIGNAL)}
    assert not check_chain(table).allowed


def test_a_robots_redirect_that_does_not_resolve_blocks():
    loop = {f"https://files.example.org/r{i}": (302, {"Location": f"https://files.example.org/r{i + 1}"}, "")
            for i in range(10)}
    loop["https://files.example.org/robots.txt"] = (302, {"Location": "https://files.example.org/r0"}, "")
    v = check_chain(loop)
    assert not v.allowed and any("redirect not resolved" in r for r in v.reasons)
    v = check_chain({"https://files.example.org/robots.txt": (301, {}, "")})          # no Location
    assert not v.allowed and any("redirect not resolved" in r for r in v.reasons)
    five = {f"https://files.example.org/r{i}": (302, {"Location": f"https://files.example.org/r{i + 1}"}, "")
            for i in range(4)}
    five["https://files.example.org/robots.txt"] = (302, {"Location": "https://files.example.org/r0"}, "")
    five["https://files.example.org/r4"] = (200, {}, CLEAN)                          # the fifth hop answers
    assert check_chain(five).allowed


def test_a_redirect_to_a_dead_robots_blocks():
    table = {"https://files.example.org/robots.txt": (301, {"Location": "https://gone.example.org/robots.txt"}, ""),
             "https://gone.example.org/robots.txt": (None, {}, "TimeoutError")}
    assert not check_chain(table).allowed


@pytest.mark.parametrize("line", ["ClaudeBot/1.0", "claudebot/2.1", "ClaudeBot (+https://example.org/bot)",
                                  "anthropic-ai/1.0"])
def test_an_agent_line_with_a_version_still_names_the_agent(line):
    text = f"User-agent: {line}\nDisallow: /\n\nUser-agent: *\nAllow: /\n"
    v = check(robots=(200, {}, text))
    assert not v.allowed
    agent = "anthropic-ai" if line.startswith("anthropic") else "ClaudeBot"
    assert any(agent in r for r in v.reasons)


def test_wikimedia_hosts_are_both_blocked_by_terms():
    for host in ("commons.wikimedia.org", "upload.wikimedia.org"):
        assert sp.TERMS[host][0] == "forbids"
        v = sp.check_host(host, ("/wiki/x",), get=answers(), pause=0)
        assert not v.allowed and any(r.startswith("terms:") for r in v.reasons)


@pytest.mark.parametrize("status", [401, 403, 406, 429])
def test_a_file_head_that_refuses_a_generic_agent_blocks(status):
    v = check(head=(status, {}, ""))
    assert not v.allowed and f"file HEAD answers {status}" in v.reasons


def file_answers(head, get_answer, robots=CLEAN):
    """robots.txt clean, tdmrep.json absent, the file's HEAD and GET answered apart; records the methods asked."""
    asked = []

    def get(url, method="GET"):
        if url.endswith("/robots.txt"):
            return (200, {}, robots)
        if url.endswith("/.well-known/tdmrep.json"):
            return (404, {}, "")
        asked.append(method)
        return head if method == "HEAD" else get_answer
    return get, asked


@pytest.mark.parametrize("status", [401, 403, 406, 429])
def test_a_file_get_that_refuses_blocks_when_head_is_not_served(status):
    get, asked = file_answers((405, {}, ""), (status, {}, ""))
    v = sp.check_host("files.example.org", ("/sounds/a.mp3",), get=get, pause=0,
                      terms={"files.example.org": ("ok", "read", "2026-12-10")})
    assert asked == ["HEAD", "GET"] and not v.allowed and f"file GET answers {status}" in v.reasons


@pytest.mark.parametrize("status", [200, 206, 404])
def test_other_file_answers_do_not_block(status):
    get, asked = file_answers((405, {}, ""), (status, {}, ""))
    v = sp.check_host("files.example.org", ("/sounds/a.mp3",), get=get, pause=0,
                      terms={"files.example.org": ("ok", "read", "2026-12-10")})
    assert v.allowed and asked == ["HEAD", "GET"]
    assert check(head=(status, {}, "")).allowed


def test_no_get_of_the_file_once_the_host_is_already_blocked():
    get, asked = file_answers((405, {}, ""), (200, {}, ""), robots=CLAUDE_OUT)
    v = sp.check_host("files.example.org", ("/sounds/a.mp3",), get=get, pause=0,
                      terms={"files.example.org": ("ok", "read", "2026-12-10")})
    assert not v.allowed and asked == ["HEAD"]
