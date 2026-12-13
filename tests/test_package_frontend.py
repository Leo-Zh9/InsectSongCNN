"""chirp_thermometer.frontend on six synthetic recordings, written as WAV files in a temp folder.

The six: a pulsed 44.1 kHz tone; 48 kHz stereo; 96 kHz with a 30 kHz carrier; a 384 kHz sweep through the
ultrasound bands; 75 s at 44.1 kHz with clipped bursts, noise-only windows and a digitally silent window (read to
60 s, song windows with gaps); 4.9 s (refused as too short). Real files cover more rates; these cover the paths.

Two anchors, as in test_package_network.py: package_reference.json, always (per song window and channel the
mean level and the background level within 0.05 dB, the song verdicts, masks and cont exactly, the song rule's two
statistics at 4 decimals exactly for a file at 44.1 kHz or under the recorded ffmpeg, numpy and scipy, within 0.01
otherwise, and the arrays' sha256 under the recorded versions); the training code's own route
(prepare_data.decode_dual and featurise, the song rule on the clip table's text, cache_v3.recording_arrays on shard
files, flagship.Cache.raw_group on a cache of one recording), while those files are the ones
chirp_thermometer/sources.json names. Needs ffmpeg (skipped without).

    uv run --offline --with pytest python -I tests/test_package_frontend.py --record FOLDER   # temp files go there
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chirp_thermometer import frontend as fe  # noqa: E402

PACKAGE = ROOT / "chirp_thermometer"
REFERENCE = Path(__file__).with_name("package_reference.json")
SOURCES = ("data/prepare_data.py", "data/song_rule.py", "model/cache_v3.py", "model/flagship.py", "config.json")
LONG = "sssnsqsssssnsss"        # 75 s by 5 s window: song, noise only, quiet (digital silence)
NAMES = ("tone_44k", "stereo_48k", "carrier_96k", "sweep_384k", "long_75s", "short_4s9")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on the path")


def pulses(sr, seconds, hz, rng, period=0.03, duty=0.2, level=0.3, sweep=None):
    """A carrier (or a linear sweep to `sweep` Hz) in short pulses over faint noise."""
    t = np.arange(int(sr * seconds)) / sr
    phase = 2 * np.pi * (hz * t if sweep is None else hz * t + (sweep - hz) * t ** 2 / (2 * seconds))
    gate = ((t % period) < duty * period).astype(float)
    return level * np.sin(phase) * gate + 1e-3 * rng.standard_normal(len(t))


def write_wav(path, x, sr):
    x = np.atleast_2d(x.T).T if x.ndim == 2 else x[:, None]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def make(folder):
    """name -> path of the six files."""
    rng = np.random.default_rng(0)
    out = {}
    sig = {"tone_44k": (44_100, pulses(44_100, 12.0, 5_000, rng)),
           "stereo_48k": (48_000, np.stack([pulses(48_000, 17.3, 3_000, rng, sweep=8_000),
                                            0.01 * rng.standard_normal(int(48_000 * 17.3))], axis=1)),
           "carrier_96k": (96_000, pulses(96_000, 11.0, 30_000, rng) + pulses(96_000, 11.0, 6_000, rng, 0.05)),
           "sweep_384k": (384_000, pulses(384_000, 10.5, 20_000, rng, sweep=90_000)),
           "short_4s9": (44_100, pulses(44_100, 4.9, 5_000, rng))}
    parts = []
    for kind in LONG:
        x = pulses(44_100, 5.0, 4_000, rng, level=3.0) if kind == "s" else 1e-3 * rng.standard_normal(5 * 44_100)
        parts.append(np.zeros(5 * 44_100) if kind == "q" else x)
    sig["long_75s"] = (44_100, np.concatenate(parts))
    for name in NAMES:
        out[name] = folder / f"{name}.wav"
        write_wav(out[name], sig[name][1], sig[name][0])
    return out


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return make(tmp_path_factory.mktemp("package_audio"))


def package(path):
    audio, native, info = fe.decode(path)
    native_sr = info["native_sr"]
    win = fe.windows(audio, native, native_sr)
    spec, env = fe.song_arrays(win)
    return {"audio": audio, "native": native, "native_sr": native_sr, "channels": info["channels"], "info": info,
            "win": win, "spec": spec, "env": env,
            "groups": fe.groups(spec, env, np.flatnonzero(win["song"]), native_sr)}


def versions():
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    return {"ffmpeg": ffmpeg.split(" Copyright")[0], "numpy": np.__version__, "scipy": scipy.__version__}


def describe(p):
    s, e, mask, cont = p["groups"]
    return {"native_rate_hz": p["native_sr"], "channels": p["channels"], "song": p["win"]["song"].tolist(),
            "excess_p99_db": [f"{x:.4f}" for x in p["win"]["excess"]],
            "digital_silence_frac": [f"{x:.4f}" for x in p["win"]["silence"]],
            "bg_level": float(p["win"]["bg"].astype(np.float64).mean()),
            "mask": mask.tolist(), "cont": cont.tolist(),
            "spec_level": p["spec"].astype(np.float64).mean(axis=(2, 3)).tolist(),
            "env_level": p["env"].astype(np.float64).mean(axis=2).tolist(),
            "sha256": hashlib.sha256(s.tobytes() + e.tobytes()).hexdigest()}


def sources_unchanged():
    recorded = json.loads((PACKAGE / "sources.json").read_text())
    return all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == recorded[p] for p in SOURCES)


def test_recorded_reference(files):
    ref = json.loads(REFERENCE.read_text())["frontend"]
    same_build = ref["versions"] == versions()
    for name in NAMES[:-1]:
        got, want = describe(package(files[name])), ref["files"][name]
        for key in ("native_rate_hz", "channels", "song", "mask", "cont"):
            assert got[key] == want[key], (name, key)
        for key in ("spec_level", "env_level", "bg_level"):
            np.testing.assert_allclose(got[key], want[key], atol=0.05, err_msg=f"{name} {key}")
        for key in ("excess_p99_db", "digital_silence_frac"):
            if same_build or want["native_rate_hz"] == fe.SR:
                assert got[key] == want[key], (name, key)
            else:
                np.testing.assert_allclose(np.array(got[key], float), np.array(want[key], float), atol=0.01,
                                           err_msg=f"{name} {key}")
        if same_build:
            assert got["sha256"] == want["sha256"] and got["bg_level"] == want["bg_level"], name


def test_header_facts(files):
    info = package(files["tone_44k"])["info"]
    assert info["codec"] == "pcm_s16le" and abs(info["source_s"] - 12.0) < 0.01
    assert abs(package(files["long_75s"])["info"]["source_s"] - 75.0) < 0.01
    assert fe.lossless("pcm_s16le") and fe.lossless("pcm_f32le") and fe.lossless("flac")
    assert not fe.lossless("mp3") and not fe.lossless("aac") and not fe.lossless("vorbis")


def test_the_long_file_reads_60_s_and_keeps_the_gaps(files):
    p = package(files["long_75s"])
    assert len(p["audio"]) == 60 * fe.SR and p["win"]["song"].tolist() == [k == "s" for k in LONG[:12]]
    s, e, mask, cont = p["groups"]
    positions = [i for i, k in enumerate(LONG[:12]) if k == "s"]
    assert mask.sum() == len(positions) and mask.shape == (3, 4) and not mask[2, 1:].any()
    want = [b > 0 and positions[4 * a + b] == positions[4 * a + b - 1] + 1
            for a in range(3) for b in range(4) if 4 * a + b < len(positions)]
    assert cont[mask].tolist() == want and True in want and False in want[1:4]
    assert not e[:, :, 5:].any() and e[mask][:, :5].any(axis=2).all()      # 44.1 kHz holds no band past 16 kHz whole
    assert not s[~mask].any() and not e[~mask].any()


def test_bands_the_rate_holds_whole(files):
    for name, live in (("tone_44k", 5), ("stereo_48k", 5), ("carrier_96k", 6), ("sweep_384k", 8)):
        p = package(files[name])
        assert fe.available(p["native_sr"]).tolist() == [True] * live + [False] * (8 - live), name
        e, mask = p["groups"][1], p["groups"][2]
        assert e[mask][:, :live].any(axis=2).all() and not e[:, :, live:].any(), name
    assert package(files["stereo_48k"])["channels"] == 2


def test_refusals(files, tmp_path, monkeypatch):
    with pytest.raises(fe.NoReading) as short:
        fe.prepare(files["short_4s9"])
    assert short.value.reason == "too_short"
    text = tmp_path / "notes.wav"
    text.write_text("no audio here\n")
    with pytest.raises(fe.NoReading) as unreadable:
        fe.prepare(text)
    assert unreadable.value.reason == "unreadable"
    said = str(unreadable.value)
    assert "Invalid data" in said and "/" not in said and "notes" not in said and tmp_path.name not in said
    line = fe.why("[in#0 @ 0x1] header\nError opening input file file:/a/b c/d.wav, see /e/f.txt and C:\\g\\h.\n",
                  "file:/a/b c/d.wav")
    assert line == "Error opening input file the file, see (a path) and (a path)"
    for bad in (tmp_path / "absent.wav", tmp_path, "https://example.org/a.wav", "-version", None):
        with pytest.raises(fe.NoReading) as missing:
            fe.prepare(bad)
        assert missing.value.reason == "not_a_file"
    quiet = np.zeros(10 * fe.SR, np.float32)
    info = {"codec": "pcm_s16le", "native_sr": fe.SR, "channels": 1, "source_s": 10.0}
    with monkeypatch.context() as m:
        m.setattr(fe, "decode", lambda path: (quiet, quiet, info))
        with pytest.raises(fe.NoReading) as silent:
            fe.prepare("any")
    assert silent.value.reason == "no_song"
    empty = tmp_path / "no_programs"
    empty.mkdir()
    with monkeypatch.context() as m:
        m.setenv("PATH", str(empty))
        with pytest.raises(fe.NoReading) as absent:
            fe.prepare(files["tone_44k"])
        fe.ffmpeg_version.cache_clear()
        with pytest.raises(fe.NoReading) as no_version:
            fe.ffmpeg_version()
    fe.ffmpeg_version.cache_clear()
    assert absent.value.reason == no_version.value.reason == "no_ffmpeg"


def test_a_declared_rate_above_the_cap_stops_before_the_decode(tmp_path, monkeypatch):
    calls = []
    real = subprocess.Popen

    def spy(cmd, **kw):
        calls.append(cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(fe.subprocess, "Popen", spy)
    fast = tmp_path / "fast.wav"
    write_wav(fast, np.zeros(fe.RATE_CAP_HZ // 5 + 1), fe.RATE_CAP_HZ + 1)
    with pytest.raises(fe.NoReading) as refused:
        fe.decode(fast)
    assert refused.value.reason == "rate_above_cap" and len(calls) == 1 and "pipe:1" not in calls[0]
    at_cap = tmp_path / "at_cap.wav"
    write_wav(at_cap, np.zeros(fe.RATE_CAP_HZ // 5), fe.RATE_CAP_HZ)
    assert fe.decode(at_cap)[2]["native_sr"] == fe.RATE_CAP_HZ and fe.RATE_CAP_HZ == 500_000


def test_only_a_local_file_reaches_ffmpeg(files, tmp_path, monkeypatch):
    calls = []
    real = subprocess.Popen

    def spy(cmd, **kw):
        calls.append(cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(fe.subprocess, "Popen", spy)
    with pytest.raises(fe.NoReading):
        fe.decode("http://127.0.0.1:9/a.wav")
    assert not calls
    fe.decode(files["tone_44k"])
    assert len(calls) == 2          # the header, then the decode
    for cmd in calls:
        i = cmd.index("-i")
        assert cmd[i + 1] == "file:" + str(Path(files["tone_44k"]).resolve())
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file" and cmd.index("-protocol_whitelist") < i
    playlist = tmp_path / "list.m3u8"
    playlist.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:9/a.ts\n#EXT-X-ENDLIST\n")
    with pytest.raises(fe.NoReading) as refused:
        fe.decode(playlist)
    assert refused.value.reason == "unreadable"


def test_song_rule_reads_the_statistic_at_4_decimals():
    assert fe.is_song(12.99996, 0.0) and not fe.is_song(12.99994, 0.0)
    assert fe.is_song(20.0, 0.49994) and not fe.is_song(20.0, 0.49996)


def test_settings_check():
    config = json.loads((ROOT / "config.json").read_text())
    recorded = json.loads((PACKAGE / "sources.json").read_text())["config.json"]
    if hashlib.sha256((ROOT / "config.json").read_bytes()).hexdigest() == recorded:
        fe.check_settings(config)
    good = {"SR": 44100, "W": 256, "H": 64, "F": 129, "T": 3442, "window_s": 5, "max_s": 60, "floor_db": -100.0,
            "band_hz": 2000, "env_sr": 2000, "spec_dtype": "float16", "bg": "median",
            "song_rule": {"stat": "excess_p99_db", "theta_db": 13.0, "silence_max": 0.5},
            "octave": {"bands_hz": [[1000 * 2 ** k, 2000 * 2 ** k] for k in range(7)] + [[128000, 192000]],
                       "sr": 2000, "floor_db": -100.0, "eps": 1e-20, "dtype": "float16"}}
    fe.check_settings(good)
    for change in ({"H": 128}, {"song_rule": dict(good["song_rule"], theta_db=12.0)},
                   {"octave": dict(good["octave"], eps=1e-12)}):
        with pytest.raises(ValueError):
            fe.check_settings({**good, **change})


def training_route(path, folder):
    """The same file through the training code: decode, featurise, the rule on the clip table's text, the cache
    builder on shard files, the cache reader's groups."""
    sys.path.insert(0, str(ROOT / "data"))
    import prepare_data as pd
    import song_rule
    from model import cache_v3 as cv
    from model import flagship as fl
    audio, native, native_sr, channels, _ = pd.decode_dual(str(path))
    f = pd.featurise({"recording_id": "x"}, audio, native, native_sr, channels, pd.Spec(256, 64))
    rule = song_rule.load_rule()
    song = [song_rule.is_song({k: pd.fmt(k, v) for k, v in st.items()}, rule) for st in f["stats"]]
    shards, cache = folder / "spectrograms", folder / "v3"
    shards.mkdir(parents=True)
    cache.mkdir()
    for kind in ("spec", "env", "oenv"):
        np.save(shards / f"{kind}_00000.npy", f[kind])
    stored = [(0, i) for i in range(len(song))]
    picked = [x for x, ok in zip(stored, song) if ok]
    spec, env = cv.recording_arrays(shards, stored, picked)
    np.save(cache / "spec.npy", spec)
    np.save(cache / "env.npy", env)
    with open(cache / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cv.INDEX_COLUMNS)
        w.writerows([row, "x", "val", row, 0, i, len(picked), native_sr] for row, (_, i) in enumerate(picked))
    (cache / "meta.json").write_text(json.dumps({"norm": {"spec_mean": [0, 0], "spec_std": [1, 1],
                                                          "env_mean": [0] * 8, "env_std": [1] * 8}}))
    c = fl.Cache(cache)
    groups = [np.stack(x) for x in zip(*[c.raw_group(g) for g in fl.eval_groups(c.rec_rows["x"])])]
    return {"audio": audio, "native": native, "native_sr": native_sr, "channels": channels, "win": f, "pd": pd,
            "song": song, "spec": spec, "env": env, "groups": groups}


def test_same_arrays_as_the_training_route(files, tmp_path):
    if not sources_unchanged():
        pytest.skip("a file the package repeats differs from sources.json; the recorded reference holds")
    for name in NAMES[:-1]:
        own, ref = package(files[name]), training_route(files[name], tmp_path / name)
        assert np.array_equal(own["audio"], ref["audio"]) and np.array_equal(own["native"], ref["native"]), name
        assert (own["native_sr"], own["channels"]) == (ref["native_sr"], ref["channels"]), name
        for kind in ("spec", "env", "oenv", "bg"):
            assert own["win"][kind].dtype == np.float16
            assert np.array_equal(own["win"][kind], ref["win"][kind], equal_nan=True), (name, kind)
        assert own["win"]["song"].tolist() == ref["song"], name
        for key, mine in (("excess_p99_db", "excess"), ("digital_silence_frac", "silence")):
            assert [f"{x:.4f}" for x in own["win"][mine]] == [ref["pd"].fmt(key, st[key]) for st in ref["win"]["stats"]]
        assert np.array_equal(own["spec"], ref["spec"]) and np.array_equal(own["env"], ref["env"]), name
        for a, b in zip(own["groups"], ref["groups"]):
            assert a.dtype == b.dtype and np.array_equal(a, b), name


if __name__ == "__main__" and "--record" in sys.argv:
    import tempfile
    with tempfile.TemporaryDirectory(dir=sys.argv[sys.argv.index("--record") + 1]) as tmp:
        made = make(Path(tmp))
        ref = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
        ref["frontend"] = {"versions": versions(), "files": {n: describe(package(made[n])) for n in NAMES[:-1]}}
    REFERENCE.write_text(json.dumps(ref, indent=1) + "\n")
    print("recorded", REFERENCE.name)
