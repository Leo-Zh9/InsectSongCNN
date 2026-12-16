"""The release v1 weights from Hugging Face, fetched once into a local cache and checked file by file.

release_folder() returns a folder Release can load. Files come from REPO at the fixed REVISION, so a later upload to
the model repository never changes what this package reads. manifest.json comes first; every file it lists is then
fetched unless the cache already holds it, and a fetched file whose sha256 differs from the manifest's stops the
fetch before it lands (Release checks every file again when it loads). The cache is $CHIRP_THERMOMETER_CACHE, else
$XDG_CACHE_HOME/chirp-thermometer/v1, else ~/.cache/chirp-thermometer/v1. Progress goes to stderr; only the weights' host is contacted, never with audio.
"""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = "Leo-Zh9/chirp-thermometer"
REVISION = "699cc40e76b51c42c5964a0feaf1cdbaf2044d59"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
TIMEOUT_S = 60


def cache_dir():
    if os.environ.get("CHIRP_THERMOMETER_CACHE"):
        return Path(os.environ["CHIRP_THERMOMETER_CACHE"])
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "chirp-thermometer" / "v1"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _get(name, dest, sha=None, base=BASE):
    """Fetch one file to dest through a temporary name; with sha, keep it only if it matches."""
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(base + name, timeout=TIMEOUT_S) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if sha is not None and _sha256(tmp) != sha:
        tmp.unlink()
        raise ValueError(f"{name} from {REPO} differs from the manifest; nothing kept")
    tmp.replace(dest)


def release_folder(folder=None, base=BASE):
    """The cached release folder, fetching what it lacks."""
    folder = Path(folder) if folder is not None else cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        _get("manifest.json", manifest, base=base)
    files = json.loads(manifest.read_text())["files"]
    missing = [n for n in files if not (folder / n).is_file()]
    for i, name in enumerate(missing, 1):
        print(f"chirp-thermometer: fetching {name} ({i} of {len(missing)}) from {REPO} into {folder}",
              file=sys.stderr, flush=True)
        _get(name, folder / name, files[name], base=base)
    return folder
