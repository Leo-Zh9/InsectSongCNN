"""chirp_thermometer against the reads on record, on a few recordings: tools/release_parity.py in small.

Val from the cache rows (network and read), dev from the audio files (front end, then network and read), the
high-rate and 60 s files at the window stage. The whole sets run from the command line (tools/release_parity.py).
Each test needs the release folder (tools/export_release.py) and the local caches and saved reads it compares
with, and skips without them; the dev and window tests need ffmpeg and the audio files. Reads no dev label.

The save-and-load check inside the export proves the file and the forward pass. That the BatchNorm statistics
are the ones behind the numbers of record rests on the val comparison here and in the script.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from model import paths  # noqa: E402

RELEASE = next((p for p in (paths.OWN / ".cache/release/v1", paths.CACHE / "release/v1")
                if (p / "manifest.json").exists()), paths.OWN / ".cache/release/v1")
V3 = paths.CACHE / "v3/index.csv"
INAT = paths.CACHE / "expand/inat"
VAL_NEEDS = [RELEASE / "manifest.json", V3, paths.CACHE / "analysis/temp/TW23_val.npz",
             paths.CACHE / "flagship/xd_NZ0/passes/p17_val.npz", ROOT / "experiments/temp_posterior/groups_xd_TW2.npz"]
DEV_NEEDS = [RELEASE / "manifest.json", V3, INAT / "v3/index.csv", INAT / "decoded.csv", INAT / "spectrograms",
             paths.CACHE / "analysis/geo_prior/dev_nz4.npz", paths.CACHE / "analysis/temp/dev_xd_TW2.npz"]
FILES = ["frontend.json", "norm.json", "nz0.pt", "nz1.pt", "nz2.pt", "nz3.pt", "species.json", "tw2.pt", "tw3.pt"]


def parity(needs, ffmpeg=False):
    missing = [p for p in needs if not p.exists()]
    if missing:
        pytest.skip(f"not on this machine: {'/'.join(missing[0].parts[-3:])} (data root: {paths.ENV} or data/)")
    if ffmpeg and shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not on the path")
    import release_parity
    return release_parity


def all_equal(table, stages):
    assert set(stages) <= set(table.rows), sorted(table.rows)
    for stage, (n, ok, worst) in table.rows.items():
        assert n > 0 and ok == n, (stage, n, ok, worst)


def test_val_from_the_cache():
    t = parity(VAL_NEEDS).val(limit=10)
    all_equal(t, ["nz0 logits, by recording", "nz3 logits, by recording", "species probabilities, by recording",
                  "tw2 readings of every group, by recording", "tw3 logits of every group, by recording",
                  "temperature, by recording"])
    assert t.rows["temperature, by recording"][0] == 10


def test_dev_from_audio():
    t = parity(DEV_NEEDS, ffmpeg=True).dev(limit=6)
    all_equal(t, ["decode: both hashes and the native rate", "windows: spec, env, oenv and bg at float16",
                  "song statistics: excess and silence share as the clip table writes them",
                  "song rule: every window's verdict", "cache rows: spec and env at float16",
                  "groups: spec, env, mask and cont", "nz0 logits, by recording", "tw3 temperature, by recording"])


def test_high_rate_and_60_s_windows():
    t = parity(DEV_NEEDS, ffmpeg=True).windows(limit=2)
    all_equal(t, ["above 96 kHz: windows: spec, env, oenv and bg at float16",
                  "60 s: windows: spec, env, oenv and bg at float16"])


def test_predict_on_a_dev_recording_is_the_read_on_record():
    rp = parity(DEV_NEEDS, ffmpeg=True)
    from chirp_thermometer import predict, reading
    rel = reading.load(RELEASE)
    path, p, t = rp.dev_saved(0, rel)
    out = predict(path, top=len(rel.species), release=RELEASE)
    assert "reason" not in out and abs(out["temperature_c"] - t) <= 2e-4 + 5e-5
    by_name = {s["name"]: s["probability"] for s in out["species"]}
    np.testing.assert_allclose([by_name[n] for n in rel.species], p, atol=1e-4)
    best = int(np.argmax(p))
    assert out["species"][0] == {"name": rel.species[best], "family": rel.family[best],
                                 "probability": out["species"][0]["probability"]}
    assert out["low_confidence"] is bool(p[best] < 0.5) and "ffmpeg_version_differs" not in out["warnings"]


def test_release_files_and_manifest():
    if not (RELEASE / "manifest.json").exists():
        pytest.skip("no release folder on this machine")
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    assert sorted(manifest["files"]) == FILES
    assert sorted(manifest["package"]) == ["chirp_thermometer/frontend.py", "chirp_thermometer/network.py"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in {**manifest["files"], **manifest["package"]}.values())
    place = re.compile(rb"/Users/|/home/|/private/|/Volumes/")
    for name in FILES + ["manifest.json"]:
        assert not place.search((RELEASE / name).read_bytes()), name
