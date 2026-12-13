"""chirp_thermometer.predict and python -m chirp_thermometer: the fields of a reading, each warning, each refusal.

The release is a small one with random networks (test_package_network.tiny_release) and the recordings are the
synthetic files of test_package_frontend, so nothing here needs the caches; the reading of a real recording against
the reads on record sits in test_package_parity.py. Needs ffmpeg (skipped without).
"""
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chirp_thermometer  # noqa: E402
from chirp_thermometer import __main__ as cli, frontend as fe, reading  # noqa: E402
from test_package_frontend import make, pulses, write_wav  # noqa: E402
from test_package_network import S, tiny_release, write_manifest  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on the path")
FIELDS = {"species", "temperature_c", "low_confidence", "song_windows", "read_seconds", "warnings"}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("predict_audio")
    out = make(folder)
    rng = np.random.default_rng(3)
    out["noise"] = folder / "noise.wav"
    write_wav(out["noise"], 1e-3 * rng.standard_normal(10 * 44_100), 44_100)
    out["slow"] = folder / "slow.wav"
    write_wav(out["slow"], pulses(22_050, 12.0, 5_000, rng), 22_050)
    out["text"] = folder / "notes.wav"
    out["text"].write_text("no audio here\n")
    out["fast"] = folder / "fast.wav"
    write_wav(out["fast"], np.zeros(fe.RATE_CAP_HZ // 5 + 1), fe.RATE_CAP_HZ + 1)
    for name, codec in (("tone.mp2", "mp2"), ("tone.flac", "flac")):
        out[name] = folder / name
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(out["tone_44k"]),
                        "-c:a", codec, str(out[name])], check=True)
    return out


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    folder = tmp_path_factory.mktemp("small_release")
    tiny_release(folder)
    write_manifest(folder, versions={"ffmpeg": fe.ffmpeg_version()})
    return folder


def test_the_call_takes_a_path_and_nothing_about_place_or_time():
    assert chirp_thermometer.predict is reading.predict
    assert list(inspect.signature(reading.predict).parameters) == ["path", "top", "release"]
    for top in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            reading.predict("any.wav", top=top)


def test_fields_of_a_reading(files, release):
    out = reading.predict(files["tone_44k"], release=release)
    assert set(out) == FIELDS and json.loads(json.dumps(out)) == out
    assert len(out["species"]) == 5 and all(set(s) == {"name", "family", "probability"} for s in out["species"])
    p = [s["probability"] for s in out["species"]]
    assert p == sorted(p, reverse=True) and all(0 <= x <= 1 for x in p) and sum(p) <= 1 + 1e-6
    assert out["low_confidence"] is (p[0] < reading.LOW_CONFIDENCE)
    assert isinstance(out["temperature_c"], float) and np.isfinite(out["temperature_c"])
    assert out["song_windows"] == 2 and out["read_seconds"] == 12.0 and out["warnings"] == []
    everything = reading.predict(files["tone_44k"], top=50, release=release)["species"]
    assert len(everything) == S and abs(sum(s["probability"] for s in everything) - 1) < 1e-5
    assert [s["name"] for s in everything[:5]] == [s["name"] for s in out["species"]]
    assert len(reading.predict(files["tone_44k"], top=1, release=release)["species"]) == 1


def test_a_reading_is_the_release_read_of_the_prepared_file(files, release):
    rel = reading.load(release)
    assert reading.load(release) is rel
    got = fe.prepare(files["stereo_48k"])
    want = rel.read(got["spec"], got["env"], got["mask"], got["cont"])
    out = reading.predict(files["stereo_48k"], top=S, release=release)
    by_name = {s["name"]: s["probability"] for s in out["species"]}
    np.testing.assert_allclose([by_name[n] for n in rel.species], want["probabilities"], atol=1e-6)
    assert out["temperature_c"] == round(want["temperature"], 4) and out["song_windows"] == got["song_windows"]
    assert {s["family"] for s in out["species"]} == set(rel.family)


def test_each_warning(files, release, tmp_path):
    warned = {name: reading.predict(files[name], release=release)["warnings"]
              for name in ("tone_44k", "tone.flac", "tone.mp2", "slow", "long_75s")}
    assert warned == {"tone_44k": [], "tone.flac": [], "tone.mp2": ["lossy_source"], "slow": ["rate_under_44100"],
                      "long_75s": ["first_60_s_only"]}
    assert reading.predict(files["long_75s"], release=release)["read_seconds"] == 60.0
    other = tmp_path / "other_ffmpeg"
    shutil.copytree(release, other)
    write_manifest(other, versions={"ffmpeg": "ffmpeg version 0.1"})
    assert reading.predict(files["tone.mp2"], release=other)["warnings"] == ["lossy_source", "ffmpeg_version_differs"]
    assert set(warned["tone.mp2"] + warned["slow"] + warned["long_75s"] + ["ffmpeg_version_differs"]) \
        == set(reading.WARNINGS)


def test_each_refusal(files, release, tmp_path, monkeypatch):
    cases = {"not_a_file": [tmp_path / "absent.wav", tmp_path, "https://example.org/a.wav", None],
             "unreadable": [files["text"]], "rate_above_cap": [files["fast"]], "too_short": [files["short_4s9"]],
             "no_song": [files["noise"]]}
    for reason, paths in cases.items():
        for path in paths:
            out = reading.predict(path, release=release)
            assert out == {"reading": None, "reason": reason}, path
            assert json.dumps(out) == '{"reading": null, "reason": "%s"}' % reason
    empty = tmp_path / "no_programs"
    empty.mkdir()
    with monkeypatch.context() as m:
        m.setenv("PATH", str(empty))
        fe.ffmpeg_version.cache_clear()
        assert reading.predict(files["tone_44k"], release=release) == {"reading": None, "reason": "no_ffmpeg"}
    fe.ffmpeg_version.cache_clear()
    assert set(cases) | {"no_ffmpeg"} == set(reading.REASONS)


def test_a_broken_release_stops_without_naming_a_place(files, release, tmp_path, capsys):
    lacking = tmp_path / "lacking"
    shutil.copytree(release, lacking)
    (lacking / "t1.pt").unlink()
    unlisted = tmp_path / "unlisted"
    shutil.copytree(release, unlisted)
    (unlisted / "manifest.json").write_text(json.dumps({"naming": ["n0", "n1"], "temperature": ["t0", "t1"]}))
    damaged = tmp_path / "damaged"
    shutil.copytree(release, damaged)
    (damaged / "n0.pt").write_bytes(b"no weights here")
    write_manifest(damaged, versions={"ffmpeg": fe.ffmpeg_version()})
    for folder, says in ((lacking, "lacks t1.pt"), (unlisted, "does not load"), (damaged, "does not load")):
        with pytest.raises(ValueError, match=says) as stop:
            reading.predict(files["tone_44k"], release=folder)
        assert stop.value.__suppress_context__
        with pytest.raises(SystemExit) as end:
            cli.main([str(files["tone_44k"]), "--release", str(folder)])
        printed = capsys.readouterr().err
        assert end.value.code == 2 and says in printed
        assert str(tmp_path) not in printed and str(Path.home()) not in printed and "Traceback" not in printed


def test_a_companded_file_counts_as_lossy(files, release, tmp_path):
    law = tmp_path / "tone_mulaw.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(files["tone_44k"]),
                    "-c:a", "pcm_mulaw", str(law)], check=True)
    assert reading.predict(law, release=release)["warnings"] == ["lossy_source"]


def test_command_line(files, release, tmp_path, capsys):
    assert cli.main([str(files["tone_44k"]), "--release", str(release), "--top", "3"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == FIELDS and len(out["species"]) == 3
    assert out == reading.predict(files["tone_44k"], top=3, release=release)
    assert cli.main([str(files["noise"]), "--release", str(release)]) == 1
    assert json.loads(capsys.readouterr().out) == {"reading": None, "reason": "no_song"}
    for wrong in ([str(files["tone_44k"]), "--release", str(tmp_path)], [str(files["tone_44k"]), "--top", "0"], []):
        with pytest.raises(SystemExit) as stop:
            cli.main(wrong)
        assert stop.value.code == 2
    capsys.readouterr()
    for name, status in (("stereo_48k", 0), ("short_4s9", 1)):
        run = subprocess.run([sys.executable, "-m", "chirp_thermometer", str(files[name]), "--release", str(release)],
                             cwd=ROOT, capture_output=True, text=True)
        printed = json.loads(run.stdout)
        assert run.returncode == status and ("reason" in printed) is bool(status), run.stderr[-300:]
