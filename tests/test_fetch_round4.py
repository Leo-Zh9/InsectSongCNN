"""data/fetch_round4.py: every request goes through the D41 gate. Invented hosts, ids and titles; no network.

    uv run --offline --with pytest pytest tests/test_fetch_round4.py -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import fetch_round4 as fr  # noqa: E402
import source_policy as sp  # noqa: E402


def no_network(*a, **k):
    pytest.fail(f"a network call ran without the D41 check allowing it: {a[:1]}")


def blocking(calls):
    def check(host, paths):
        calls.append((host, paths))
        return sp.Verdict(host, False, ["blocked by the test"])
    return check


def allowing(calls, interval=0.0):
    def check(host, paths):
        calls.append((host, paths))
        return sp.Verdict(host, True, interval_s=interval)
    return check


def test_a_blocked_host_is_never_asked(tmp_path):
    calls = []
    gate = fr.Gate(check=blocking(calls), get=no_network, log=lambda *a: None)
    with pytest.raises(fr.Blocked):
        fr.cmd_dryad_list(gate, out=tmp_path, queries=("cricket song",))
    with pytest.raises(fr.Blocked):
        fr.cmd_datacite_list(gate, out=tmp_path, queries=("cricket song",))
    assert [h for h, _ in calls] == ["datadryad.org", "api.datacite.org"]
    assert calls[0][1] == ("/api/v2/search",)


def test_the_check_runs_once_per_host_and_before_the_first_request(tmp_path):
    calls, order = [], []

    def get(url, hosts, limiter, log=None):
        order.append(("get", hosts))
        if "/search" in url:
            return {"total": 1, "_embedded": {"stash:datasets": [
                {"identifier": "doi:10.0000/fake.1", "title": "Invented cricket songs", "license": "cc0",
                 "_links": {"stash:version": {"href": "/api/v2/versions/7"}}}]}}
        return {"_embedded": {"stash:files": [{"path": "song_01.wav", "size": 10, "mimeType": "audio/wav"},
                                              {"path": "table.csv", "size": 5}]}}

    def check(host, paths):
        order.append(("check", host))
        return sp.Verdict(host, True, interval_s=0.0)
    gate = fr.Gate(check=check, get=get, log=lambda *a: None)
    rows = fr.cmd_dryad_list(gate, out=tmp_path, queries=("cricket song", "katydid"))
    assert order[0] == ("check", "datadryad.org") and [o for o in order if o[0] == "check"] == [order[0]]
    assert rows[0]["n_audio"] == 1 and rows[0]["audio_examples"] == "song_01.wav"
    # a second run reads the cached pages and asks nothing
    gate2 = fr.Gate(check=no_network, get=no_network, log=lambda *a: None)
    assert fr.cmd_dryad_list(gate2, out=tmp_path, queries=("cricket song", "katydid")) == rows


def test_datacite_rows_keep_the_landing_host_and_licence():
    item = {"id": "10.0000/fake.2", "attributes": {"doi": "10.0000/fake.2", "publisher": "Invented Repository",
            "rightsList": [{"rightsIdentifier": "cc-by-4.0"}], "types": {"resourceTypeGeneral": "Sound"},
            "titles": [{"title": "Tree cricket calls at 21 C"}], "publicationYear": 2024,
            "url": "https://repo.example.org/record/2"},
            "relationships": {"client": {"data": {"id": "repo.example"}}}}
    r = fr.datacite_row(item, ["sound:tree cricket"])
    assert r["url_host"] == "repo.example.org" and r["licence"] == "cc-by-4.0" and r["type"] == "Sound"
