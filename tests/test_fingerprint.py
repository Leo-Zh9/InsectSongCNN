"""data/fingerprint.py and the pure parts of data/fingerprint_gate.py.

The synthetic tests need no cache and no network. The tests at the end read the ECO cache and the stored
fingerprints, and skip when those are absent.

    uv run --offline --with pytest pytest tests/test_fingerprint.py -q
"""
import csv
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import fingerprint as fp  # noqa: E402
import fingerprint_gate as gate  # noqa: E402
import prepare_data as pd  # noqa: E402

SR = pd.SR
SPEC = pd.Spec(fp.SPEC_W, fp.SPEC_H)
FRAME = fp.LAYOUT.frame_s


def song(seed, seconds=30, rate_hz=3.0, carrier_hz=4000.0):
    """A chirping insect over hiss: chirps at an irregular rate, each a short pulse train, plus steady noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = 0.01 * rng.standard_normal(n)
    at = 0.3 * rng.random()
    while at < seconds - 0.3:
        dur = 0.08 + 0.1 * rng.random()
        i0, i1 = int(at * SR), int((at + dur) * SR)
        f = carrier_hz * (1 + 0.1 * rng.standard_normal())
        x[i0:i1] += (0.2 + 0.3 * rng.random()) * np.sin(2 * np.pi * f * t[i0:i1]) * (np.sin(2 * np.pi * 40 * t[i0:i1]) > 0)
        at += (1 / rate_hz) * (0.5 + rng.random())
    return x.astype(np.float32)


def power(audio, layout=fp.LAYOUT):
    return fp.band_power(fp.spec_windows(np.asarray(audio, dtype=np.float32), SPEC), layout)


@pytest.fixture(scope="module")
def original():
    x = song(1)
    return x, power(x)


# ---------------------------------------------------------------- band power and fingerprint

def test_band_power_has_one_row_per_frame_and_finds_the_tone():
    t = np.arange(3 * pd.WINDOW) / SR
    hz = (fp.LAYOUT.lo_bin + 5) * fp.BIN_HZ                      # a bin centre inside the third band
    p = power(0.5 * np.sin(2 * np.pi * hz * t))
    assert p.shape == (3 * fp.BASE_PER_WINDOW // fp.LAYOUT.pool, fp.LAYOUT.n_bands) and p.dtype == np.float32
    assert set(np.argmax(p, axis=1)) == {5 // fp.LAYOUT.band_bins}
    # a sine of amplitude 0.5 is -6.02 dB; a Hann window spreads it over three bins that sum to 1.5 x the peak
    assert abs(10 * np.log10(p.sum(axis=1).mean()) - (20 * np.log10(0.5) + 10 * np.log10(1.5))) < 0.3


def test_only_whole_windows_count():
    assert len(power(song(2, seconds=4.9))) == 0
    assert len(power(song(2, seconds=14.9))) == 2 * fp.BASE_PER_WINDOW // fp.LAYOUT.pool


def test_a_coarser_layout_equals_the_fine_one_merged():
    w = fp.spec_windows(song(3, seconds=10), SPEC)
    fine = fp.band_power(w, gate.FINE)
    for name, (nb, merge) in gate.TOPS.items():
        layout = fp.Layout(lo_bin=gate.FINE.lo_bin, band_bins=gate.FINE.band_bins * merge, n_bands=nb // merge, pool=4)
        np.testing.assert_allclose(fp.band_power(w, layout), fp.coarsen(fine[:, :nb], merge, 4), rtol=1e-5, err_msg=name)


def test_fingerprint_is_signs_of_double_differences_and_ignores_gain():
    p = power(song(4, seconds=10))
    f = fp.fingerprint(p)
    assert f.shape == (len(p) - 2 * fp.SETTINGS.taps + 1, p.shape[1] - 1)
    assert set(np.unique(f)) <= {-1.0, 0.0, 1.0} and abs(f.mean()) < 0.05
    assert np.array_equal(f, fp.fingerprint(p * 0.01))
    k = fp.SETTINGS.taps
    e = 10 * np.log10(np.stack([p[i:i + k].astype(np.float64).mean(axis=0) for i in range(len(p) - k + 1)]))
    d = e[k:] - e[:-k]
    assert np.array_equal(f, np.sign(d[:, :-1] - d[:, 1:]))
    assert fp.fingerprint(p[:2 * k - 1]).shape == (0, p.shape[1] - 1)
    assert fp.score_pair(p, p * 0.01) == (1.0, 0.0)


def test_a_level_change_or_a_hum_leaves_no_mark():
    rng = np.random.default_rng(0)
    p = rng.random((400, fp.LAYOUT.n_bands)) + 0.5
    step = p * np.where(np.arange(400) < 200, 1.0, 30.0)[:, None]        # the gain jumps half way
    hum = p * np.linspace(1, 50, fp.LAYOUT.n_bands)[None, :]              # a fixed tilt across the bands
    k = fp.SETTINGS.taps
    a, b = fp.fingerprint(p), fp.fingerprint(step)
    keep = np.r_[0:200 - 2 * k, 200:len(a)]                              # frames that do not straddle the jump
    assert np.array_equal(a[keep], b[keep])
    assert np.array_equal(a, fp.fingerprint(hum))


def test_plain_fingerprint_is_energy_minus_each_bands_median():
    p = power(song(4, seconds=10))
    st = fp.Settings(taps=2, scale="db", diff="")
    f = fp.fingerprint(p, st)
    assert f.shape == (len(p) - 1, p.shape[1])
    np.testing.assert_allclose(np.median(f, axis=0), 0, atol=1e-9)
    assert fp.score_pair(p, p * 0.01, st)[0] > 0.9999
    with pytest.raises(ValueError):
        fp.fingerprint(p, fp.Settings(diff="x"))


def test_energy_scales():
    p = np.array([[1e-6, 1e-2], [1e-3, 1e-1], [1.0, 1.0]])
    np.testing.assert_allclose(fp.scale_energy(p, "db"), 10 * np.log10(p))
    np.testing.assert_allclose(fp.scale_energy(p, "pow0.5"), np.sqrt(p))
    d = fp.scale_energy(p, "dbfloor20")
    assert d.max() == 0 and d.min() == pytest.approx(np.percentile(10 * np.log10(p), 99) - 20)
    with pytest.raises(ValueError):
        fp.scale_energy(p, "mel")


# ---------------------------------------------------------------- score

def test_fft_score_equals_the_lag_by_lag_definition():
    rng = np.random.default_rng(0)
    layout = fp.Layout(n_bands=5, pool=8)                        # short arrays keep the slow version quick
    for st in (fp.Settings(taps=1, diff="tf"), fp.Settings(taps=1, diff="")):
        sc = fp.Scorer(layout, st)
        for na, nb in ((400, 400), (700, 120), (90, 500)):
            a = np.cumsum(rng.standard_normal((na, 5)), axis=0)
            b = np.cumsum(rng.standard_normal((nb, 5)), axis=0)
            if na > 300:
                b[:60] = a[200:260] * 3 + 7
            if st.diff:
                a, b = np.sign(a - a.mean()), np.sign(b - b.mean()) * (rng.random(b.shape) > 0.1)
            s, lag = sc.score(fp.Prepared(b, per_band=not st.diff), [fp.Prepared(a, per_band=not st.diff)])
            ds, dlag = fp.score_direct(a, b, st, layout)
            assert s[0] == pytest.approx(ds, abs=2e-4) and lag[0] == dlag, (st.diff, na, nb)


def test_trimmed_gained_resampled_and_noisy_copies_match(original):
    x, p = original
    rng = np.random.default_rng(5)
    low = resample_poly(resample_poly(x, 1, 2), 2, 1)            # 22.05 kHz and back
    copies = {"trimmed": (x[int(3.3 * SR):], 3.3), "gained": (0.5 * x, 0.0),
              "trimmed and gained": (0.5 * x[int(11.7 * SR):], 11.7), "resampled": (low, 0.0),
              "noisy": (x + 0.003 * rng.standard_normal(len(x)).astype(np.float32), 0.0)}
    for name, (y, at) in copies.items():
        s, lag = fp.score_pair(p, power(y))
        assert s >= max(2 * fp.THRESHOLD, 0.3), (name, s)
        assert abs(lag - at) <= FRAME, (name, lag)


def test_different_recordings_do_not_match(original):
    _, p = original
    for seed in (11, 12, 13):
        s, _ = fp.score_pair(p, power(song(seed)))
        assert s < fp.THRESHOLD, (seed, s)


def test_lag_says_where_the_query_starts_in_the_reference(original):
    x, p = original
    cut = power(x[int(7.0 * SR):int(22.0 * SR)])
    s, lag = fp.score_pair(p, cut)
    assert s > 2 * fp.THRESHOLD and abs(lag - 7.0) <= FRAME
    s2, lag2 = fp.score_pair(cut, p)
    assert s2 == pytest.approx(s, abs=1e-6) and lag2 == pytest.approx(-lag)


def test_an_overlap_under_four_seconds_is_not_scored(original):
    _, p = original
    f = int(round(1 / FRAME))                                     # frames in a second
    a = p[:10 * f]
    s, lag = fp.score_pair(a, p[5 * f:15 * f])                    # 5 s shared
    assert s > 0.99 and lag == pytest.approx(5 * f * FRAME)
    assert fp.score_pair(a, p[7 * f:17 * f])[0] < fp.THRESHOLD    # 3 s shared: no lag may use it alone
    assert fp.score_pair(a, p[:3 * f]) == (0.0, 0.0)              # a 3 s recording cannot be scored at all
    assert fp.min_frames() == int(np.ceil(4.0 / FRAME - 1e-9))


def test_silence_scores_zero():
    quiet = np.full((500, fp.LAYOUT.n_bands), 1e-10, dtype=np.float32)
    assert fp.score_pair(quiet, quiet)[0] == 0.0
    assert fp.score_pair(power(song(6, seconds=10)), quiet)[0] == 0.0


# ---------------------------------------------------------------- candidates

def spectra_set(n, seed=0, windows=3):
    """n made-up coarse spectra: a smooth random shape per recording, a little change from window to window."""
    rng = np.random.default_rng(seed)
    nb = fp.LAYOUT.n_bands
    return [-40 + np.cumsum(rng.standard_normal(nb)) * 3 + 0.3 * rng.standard_normal((windows, nb)) for _ in range(n)]


def test_candidates_are_the_genus_plus_the_nearest_spectra():
    refs = spectra_set(50)
    r_genus = ["A"] * 10 + ["B"] * 40
    queries = [refs[30][:1] + 0.01, refs[5] + 12.0, refs[44][1:2]]         # one window; louder; another window
    cand = fp.candidates(["A", "", "Z"], queries, r_genus, refs, k=3)
    assert set(range(10)) <= set(cand[0]) and 30 in cand[0] and len(cand[0]) == 13     # a wrong genus still finds row 30
    assert len(cand[1]) == 3 and 5 in cand[1]                                           # no genus: the nearest only
    assert len(cand[2]) == 3 and 44 in cand[2]                                          # a genus the references lack
    assert list(fp.nearest(queries, refs, k=3)[:, 0]) == [30, 5, 44]
    assert fp.nearest(queries, refs[:2], k=20).shape == (3, 2)


def test_nearest_uses_the_closest_pair_of_windows():
    refs = spectra_set(30, seed=1)
    odd = spectra_set(1, seed=99)[0][0]
    refs[7] = np.vstack([refs[7], odd])                          # a recording whose last 5 s sound different
    assert fp.nearest([odd[None, :] + 0.05], refs, k=1)[0, 0] == 7


def test_a_copy_that_lost_the_top_of_the_band_still_finds_its_original():
    refs = spectra_set(200, seed=2)
    layout = fp.LAYOUT
    floor_db = 10 * np.log10(layout.band_bins * 1e-10)
    steps = fp.band_steps(layout)
    assert steps[-1] == layout.n_bands and all(a < b for a, b in zip(steps, steps[1:]))
    assert fp.usable_bands(refs[3], layout) == layout.n_bands
    cut = refs[3].copy()
    cut[:, steps[-2] + 4:] = floor_db                            # nothing above a cut-off, as after a low sample rate
    used = fp.usable_bands(cut, layout)
    assert used < layout.n_bands and used in steps
    edge, width = steps[-2] + 4, layout.band_bins * fp.BIN_HZ
    assert used == max(t for t in steps if (edge - t) * width >= fp.EDGE_MARGIN_HZ)
    assert fp.nearest([cut], refs, k=1)[0, 0] == 3
    dead = np.full_like(refs[3], floor_db)
    assert fp.usable_bands(dead, layout) == steps[0]


def test_window_spectra_are_means_of_whole_five_second_stretches():
    p = power(song(7, seconds=12))
    w = fp.window_spectra(p)
    per = fp.BASE_PER_WINDOW // fp.LAYOUT.pool
    assert w.shape == (2, fp.LAYOUT.n_bands)
    np.testing.assert_allclose(w[1], 10 * np.log10(p[per:2 * per].astype(np.float64).mean(axis=0)))
    np.testing.assert_allclose(fp.window_spectra(p * 0.25), w + 10 * np.log10(0.25), atol=1e-4)


# ---------------------------------------------------------------- store, shards, command line

def write_shard(folder, recordings):
    """A one-shard spectrogram folder and its clips.csv, laid out as prepare_data writes them."""
    folder.mkdir()
    windows, rows = [], []
    for rid, audio in recordings.items():
        for i, w in enumerate(fp.spec_windows(audio, SPEC)):
            rows.append({"clip_id": f"{rid}_{i:02d}", "recording_id": rid, "shard": 0, "index": len(windows),
                         "start_s": i * pd.WINDOW_S})
            windows.append(w)
    np.save(folder / "spec_00000.npy", np.stack(windows))
    clips = folder / "clips.csv"
    with open(clips, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(reversed(rows))                              # the reader must not rely on row order
    return clips


def write_wav(path, audio):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def test_shard_reader_returns_each_recordings_windows_in_time_order(tmp_path):
    a, b = song(20, seconds=16), song(21, seconds=11)
    clips = write_shard(tmp_path / "spectro", {"R1": a, "R2": b})
    sh = fp.Shards(tmp_path / "spectro", clips)
    assert np.array_equal(sh.read("R1"), fp.spec_windows(a, SPEC)) and sh.read("R2").shape[0] == 2
    assert np.array_equal(sh.power("R2"), power(b))


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
def test_audio_file_and_its_shard_give_the_same_fingerprint(tmp_path):
    (tmp_path / "audio").mkdir()
    x = song(22, seconds=12)
    write_wav(tmp_path / "audio" / "R1.wav", x)
    decoded = fp.decode(tmp_path / "audio" / "R1.wav")
    assert len(decoded) == len(x) and np.abs(decoded - x).max() < 1e-4
    clips = write_shard(tmp_path / "spectro", {"R1": decoded})
    from_shard = fp.Shards(tmp_path / "spectro", clips).power("R1")
    from_audio = fp.power_from_audio(tmp_path / "audio" / "R1.wav")
    assert np.array_equal(from_shard, from_audio)
    assert np.array_equal(fp.fingerprint(from_shard), fp.fingerprint(from_audio))


@needs_ffmpeg
def test_decode_refuses_what_is_not_local_audio(tmp_path):
    bad = tmp_path / "list.wav"
    bad.write_text("#EXTM3U\nhttp://example.invalid/a.ts\n")
    with pytest.raises(pd.Failure):
        fp.decode(bad)


def test_store_appends_resumes_and_keeps_the_last_row_of_a_key(tmp_path):
    p1, p2 = power(song(30, seconds=10)), power(song(31, seconds=5))
    s = fp.Store(tmp_path / "st")
    s.add("a.wav", p1, size=100)
    s.add("b.wav", np.zeros((0, fp.LAYOUT.n_bands)), size=5, note="too_short")
    s.close()
    with open(tmp_path / "st" / "power.f32", "ab") as f:           # a crash after the data, before the index row
        f.write(b"\0" * 444)
    s = fp.Store(tmp_path / "st")
    assert s.has("a.wav", 100) and not s.has("a.wav", 101) and s.has("b.wav", 5) and not s.has("c.wav", 1)
    s.add("a.wav", p2, size=101)                                  # the file changed: a new row replaces the old
    s.close()
    s = fp.Store(tmp_path / "st")
    assert [s.rows[i]["key"] for i in s.live()] == ["a.wav"] and len(s) == 3
    assert np.array_equal(s.power(s.at["a.wav"]), p2) and np.array_equal(s.power(0), p1)
    np.testing.assert_allclose(s.spectra([2])[0], fp.window_spectra(p2))
    with pytest.raises(SystemExit):
        fp.Store(tmp_path / "st", fp.Layout(n_bands=7))


@needs_ffmpeg
def test_command_line_fingerprints_and_scores(tmp_path):
    x, y = song(40, seconds=26), song(41, seconds=16)
    audio = tmp_path / "audio"
    audio.mkdir()
    write_wav(audio / "copy.wav", 0.5 * x[int(6.4 * SR):])
    write_wav(audio / "other.wav", song(42, seconds=11))
    write_wav(audio / "short.wav", x[:SR])
    (audio / "half.wav.part").write_bytes(b"junk")
    (audio / "broken.wav").write_bytes(b"not audio")
    clips = write_shard(tmp_path / "spectro", {"HELD1": x, "HELD2": y})
    (tmp_path / "ids.txt").write_text("HELD1\nHELD2\n")
    fp.main(["fingerprint", "--out", str(tmp_path / "held"), "--shards", str(tmp_path / "spectro"), "--clips", str(clips),
             "--ids", str(tmp_path / "ids.txt"), "--workers", "1"])
    fp.main(["fingerprint", "--out", str(tmp_path / "new"), "--audio-dir", str(audio), "--workers", "1"])
    new = fp.Store(tmp_path / "new")
    notes = {r["key"]: r["note"] for r in new.rows}
    assert set(notes) == {"copy.wav", "other.wav", "short.wav", "broken.wav"}
    assert notes["short.wav"] == "too_short" and notes["broken.wav"].startswith("decode_error") and notes["copy.wav"] == ""
    assert new.rows[new.at["copy.wav"]]["bytes"] == str((audio / "copy.wav").stat().st_size)
    fp.main(["fingerprint", "--out", str(tmp_path / "new"), "--audio-dir", str(audio), "--workers", "1"])
    assert len(fp.Store(tmp_path / "new")) == 4                   # a second run adds nothing
    genus = tmp_path / "genus.csv"
    genus.write_text("recording_id,genus\ncopy.wav,Gryllus\nother.wav,Gryllus\nHELD1,Gryllus\nHELD2,Gryllus\n")
    fp.main(["score", "--query", str(tmp_path / "new"), "--ref", str(tmp_path / "held"), "--out", str(tmp_path / "m.csv"),
             "--query-genus", str(genus), "--ref-genus", str(genus), "--workers", "1"])
    rows = list(csv.DictReader(open(tmp_path / "m.csv")))
    assert [(r["query"], r["reference"]) for r in rows] == [("copy.wav", "HELD1")]
    assert float(rows[0]["score"]) > 2 * fp.THRESHOLD and abs(float(rows[0]["lag_s"]) - 6.4) <= FRAME + 0.01
    assert rows[0]["candidates"] == "2"


def test_a_recording_is_not_scored_against_its_own_key(tmp_path):
    p = power(song(50, seconds=10))
    s = fp.Store(tmp_path / "st")
    s.add("X", p)
    s.add("Y", p * 2)
    s.close()
    rows = fp.score_sets(tmp_path / "st", tmp_path / "st", workers=1, log=lambda *a, **k: None)
    assert sorted((a, b) for a, b, *_ in rows) == [("X", "Y"), ("Y", "X")]
    assert all(s > 0.999 and lag == 0 and n == 1 for _, _, s, lag, n in rows)


# ---------------------------------------------------------------- the gate's own arithmetic

def test_genus_is_found_by_file_name_or_by_the_name_without_its_extension(tmp_path):
    (tmp_path / "g.csv").write_text("recording_id,file_name,genus\nINAT1_2,,Gryllus\nXC5,five.wav,Oecanthus\n")
    by_id = fp.read_genus(tmp_path / "g.csv")
    assert fp.genus_of(by_id, "INAT1_2.wav") == "Gryllus" and fp.genus_of(by_id, "XC5") == "Oecanthus"
    assert fp.genus_of(by_id, "other.mp3") == ""
    by_name = fp.read_genus(tmp_path / "g.csv", "file_name")
    assert by_name == {"five.wav": "Oecanthus"} and fp.genus_of(by_name, "five.wav") == "Oecanthus"


def test_flag_threshold_is_the_lowest_score_flagging_at_most_the_rate():
    maxima = [i / 1000 for i in range(1000)]                      # best scores 0.000 .. 0.999
    thr = gate.flag_threshold(maxima, 0.01)
    assert thr == pytest.approx(0.9891) and sum(m >= thr for m in maxima) == 10
    assert sum(m >= thr - 0.0002 for m in maxima) == 11            # one step lower flags more than 1%
    assert gate.flag_threshold([0.2, 0.9], 0.01) == pytest.approx(0.9001)   # too few to allow any flag
    assert gate.flag_threshold(maxima, 0.005) > thr


def test_allocation_is_proportional_with_at_least_one_per_genus():
    sizes = {"a": 1000, "b": 100, "c": 3, "d": 1}
    got = gate.allocate(sizes, 300)
    assert sum(got.values()) == 300 and got["d"] == 1 and got["c"] >= 1 and got["a"] > 8 * got["b"]
    assert all(got[g] <= sizes[g] for g in sizes)


def test_the_four_encodings_are_the_plan_s():
    assert list(gate.ENCODINGS) == ["mp3_64k", "aac_48k", "sr22_trim3.3", "gain-6_trim11.7"]
    assert (gate.N_POS, gate.MIN_S, gate.PLANT_SHARE, gate.FLAG_RATE, gate.COPY_SCORE) == (300, 20.0, 0.10, 0.01, 0.99)


# ---------------------------------------------------------------- with the caches (skip when absent)

ECO = ROOT / "data" / ".cache" / "eco"


@needs_ffmpeg
def test_eco_audio_and_eco_shards_agree():
    if not (ECO / "records.csv").exists() or not (ECO / "spectrograms").exists():
        pytest.skip("ECO cache not on this machine")
    have = {r["recording_id"] for r in csv.DictReader(open(ECO / "decoded.csv"))}
    rows = [r for r in csv.DictReader(open(ECO / "records.csv", encoding="utf-8"))
            if r["eco_part"] == "train" and r["recording_id"] in have and Path(r["audio_url"]).exists()]
    if not rows:
        pytest.skip("ECO audio not on this machine")
    sh = fp.Shards(ECO / "spectrograms", ECO / "clips.csv")
    for r in rows[::max(1, len(rows) // 5)][:5]:
        assert np.array_equal(fp.power_from_audio(r["audio_url"]), sh.power(r["recording_id"])), r["recording_id"]


def test_settings_in_the_module_are_the_gate_s():
    if not gate.RESULT.exists():
        pytest.skip("gate not run")
    g = json.loads(gate.RESULT.read_text())
    assert g["threshold"] == fp.THRESHOLD
    assert fp.Layout(**g["layout"]) == fp.LAYOUT and fp.Settings(**g["settings"]) == fp.SETTINGS


def test_stored_sets_use_the_module_layout():
    stores = [p for p in fp.FP_ROOT.glob("*/meta.json") if p.parent.name != "gate"] if fp.FP_ROOT.exists() else []
    if not stores:
        pytest.skip("no stored fingerprints")
    for meta in stores:
        s = fp.Store(meta.parent)
        assert s.layout == fp.LAYOUT, meta.parent
        assert (meta.parent / "power.f32").stat().st_size >= sum(int(r["frames"]) for r in s.rows) * s.layout.n_bands * 4
