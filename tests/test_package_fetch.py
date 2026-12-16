"""chirp_thermometer.fetch against a local folder served as file:// URLs: a full fetch, a file that differs from the
manifest, and a cache that already holds the files. No network."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chirp_thermometer import fetch  # noqa: E402


def source(tmp_path, files):
    src = tmp_path / "src"
    src.mkdir()
    for name, data in files.items():
        (src / name).write_bytes(data)
    manifest = {"files": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}}
    (src / "manifest.json").write_text(json.dumps(manifest))
    return src, src.as_uri() + "/"


def test_fetches_every_listed_file(tmp_path):
    src, base = source(tmp_path, {"a.pt": b"weights", "species.json": b"[]"})
    out = fetch.release_folder(tmp_path / "cache", base=base)
    assert sorted(p.name for p in out.iterdir()) == ["a.pt", "manifest.json", "species.json"]
    assert (out / "a.pt").read_bytes() == b"weights"


def test_a_file_that_differs_from_the_manifest_stops_and_is_not_kept(tmp_path):
    src, base = source(tmp_path, {"a.pt": b"weights"})
    (src / "a.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differs from the manifest"):
        fetch.release_folder(tmp_path / "cache", base=base)
    assert not (tmp_path / "cache" / "a.pt").exists()
    assert not (tmp_path / "cache" / "a.pt.part").exists()


def test_files_already_cached_are_not_fetched_again(tmp_path):
    src, base = source(tmp_path, {"a.pt": b"weights"})
    out = fetch.release_folder(tmp_path / "cache", base=base)
    (src / "a.pt").unlink()
    assert fetch.release_folder(out, base=base) == out


def test_cache_dir_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIRP_THERMOMETER_CACHE", str(tmp_path / "c"))
    assert fetch.cache_dir() == tmp_path / "c"
    monkeypatch.delenv("CHIRP_THERMOMETER_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "x"))
    assert fetch.cache_dir() == tmp_path / "x" / "chirp-thermometer" / "v1"
