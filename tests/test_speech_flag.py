"""data/speech_flag.py and the span-based prepare of data/prepare_ext.py, on synthetic audio: what the speech
score answers to and what it ignores, the rule with its neighbour clause, the choice of the rule, the choice
of a 60 s span, the window drop list, and the cut that prepare reads. Needs ffmpeg for the cut tests only.

    uv run --offline --with pytest pytest tests/test_speech_flag.py
"""
import csv
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import prepare_ext as px  # noqa: E402
import speech_flag as sf  # noqa: E402

SR = sf.SR
RULE = {"threshold": 0.08, "neighbour_threshold": 0.03}
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def voice(seconds, rng, f0=(95, 150), sr=SR):
    """Something like speech: harmonics of a gliding pitch, in syllables of 0.2 s with gaps of 0.12 s."""
    t = np.arange(int(seconds * sr)) / sr
    pitch = f0[0] + (f0[1] - f0[0]) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 25))
    return x * ((t % 0.32) < 0.2) * 0.2


def hiss(seconds, rng, level=0.003, sr=SR):
    return rng.normal(0, level, int(seconds * sr))


def hum(seconds, base=50, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return sum(0.05 / k * np.sin(2 * np.pi * base * k * t) for k in range(1, 20))


def song(seconds, rng, carrier=3000, rate=40, sr=SR):
    """A pulsed song: a carrier in smooth pulses, nothing under 1 kHz."""
    t = np.arange(int(seconds * sr)) / sr
    return 0.3 * np.sin(2 * np.pi * carrier * t) * np.sin(np.pi * ((t * rate) % 1)) ** 2


def scores(x):
    return [f["score"] for f in sf.window_features(np.asarray(x, dtype=np.float32))]


def test_the_score_answers_to_a_voice_and_to_nothing_else():
    rng = np.random.default_rng(0)
    quiet = hiss(15, rng)
    assert min(scores(voice(15, rng) + quiet)) > 0.2
    assert max(scores(quiet)) == 0
    assert max(scores(song(15, rng) + quiet)) == 0                       # nothing in the band
    assert max(scores(hum(15) + quiet)) == 0                             # periodic, but level with itself
    assert max(scores(hum(15, 60) + song(15, rng) + quiet)) == 0
    both = hum(15) + quiet
    both[5 * SR:10 * SR] += voice(5, rng)
    got = scores(both)
    assert got[1] > 0.15 and got[0] < 0.03 and got[2] < 0.03             # the voice over the hum, and only there
    assert scores(voice(15, rng, f0=(180, 260)) + quiet)[1] > 0.2        # a higher voice


def test_what_lies_outside_the_band_or_holds_its_level_is_not_enough():
    rng = np.random.default_rng(1)
    t = np.arange(15 * SR) / SR
    quiet = hiss(15, rng)
    whistle = 0.2 * np.sin(2 * np.pi * (1800 + 300 * np.sin(2 * np.pi * 2 * t)) * t)   # tonal, above the band
    assert max(scores(whistle + quiet)) == 0
    chirps = song(15, rng, rate=100) * np.sin(np.pi * ((t * 2) % 1)) ** 2   # a pulse rate in the range of a pitch
    assert max(scores(chirps + quiet)) == 0
    rumble = 0.2 * np.sin(2 * np.pi * 150 * t) * ((t % 0.5) < 0.25)      # comes and goes, but under the band
    assert max(scores(rumble + quiet)) == 0
    tone = 0.05 * np.sin(2 * np.pi * 440 * t)                            # in the band, at one level throughout
    assert max(scores(tone + quiet)) == 0
    part = tone + quiet
    part[:2 * SR] = 0                                                    # digital silence is not the quiet level
    assert max(scores(part)) == 0
    silent = np.zeros(15 * SR)
    silent[:SR] = hiss(1, rng)                                           # mostly digital silence
    assert max(scores(silent)) == 0
    beeps = tone * ((t % 1.0) < 0.5) * 4                                 # a known confusion: a tone that comes and goes
    assert min(scores(beeps + quiet)) > 0.2


def test_window_features_cover_whole_windows_only():
    rng = np.random.default_rng(2)
    f = sf.window_features(hiss(12.4, rng).astype(np.float32))
    assert [r["start_s"] for r in f] == [0, 5] and set(f[0]) == {"start_s", "score", "loose", "level_db"}
    assert sf.window_features(np.zeros(SR, np.float32)) == []
    assert all(r["loose"] >= r["score"] for r in sf.window_features((voice(10, rng) + hiss(10, rng)).astype(np.float32)))


def test_in_runs_keeps_runs_of_the_length_or_longer():
    mask = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1], dtype=bool)
    kept, n = sf.in_runs(mask, 3)
    assert kept.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1] and n == 2
    assert sf.in_runs(np.zeros(4, bool), 1)[1] == 0 and sf.in_runs(np.ones(4, bool), 4)[0].all()


def feats(*pairs):
    return sf.with_near([{"start_s": 5 * i, "score": s, "loose": l} for i, (s, l) in enumerate(pairs)])


def test_the_rule_and_its_neighbour_clause():
    f = feats((0.3, 0.4), (0.01, 0.05), (0.0, 0.05), (0.0, 0.02), (0.079, 0.5), (0.08, 0.1), (0.0, 0.029))
    assert [r["near"] for r in f] == [0.01, 0.3, 0.01, 0.079, 0.08, 0.079, 0.08]
    assert [sf.flagged(r, RULE) for r in f] == [True, True, False, False, True, True, False]
    # speech running over a window edge: the loose number counts only next to a flagged window
    assert not sf.flagged({"score": 0.0, "loose": 0.9, "near": 0.07}, RULE)
    assert sf.flagged({"score": 0.0, "loose": 0.03, "near": 0.08}, RULE)
    assert sf.with_near([{"score": 0.5}])[0]["near"] == 0.0


def test_choose_rule_takes_the_fewest_errors_at_the_recall_asked():
    def row(speech, score, loose=0.0, near=0.0):
        return {"speech": speech, "score": score, "loose": loose, "near": near}
    rows = [row(True, s) for s in (0.2, 0.3, 0.4, 0.5)] + [row(False, s) for s in (0.0, 0.01, 0.02, 0.06)]
    t, t2 = sf.choose_rule(rows)
    assert 0.06 < t < 0.2 and t2 == 2.0                                  # no neighbour clause is needed
    tail = rows + [row(True, 0.0, loose=0.1, near=0.4), row(False, 0.0, loose=0.02, near=0.4)]
    t, t2 = sf.choose_rule(tail)
    assert 0.06 < t < 0.2 and 0.02 < t2 < 0.1                            # the tail of speech needs it
    assert sf.counts(tail, lambda r: sf.flagged(r, {"threshold": t, "neighbour_threshold": t2}))["fn"] == 0
    # recall first: a false positive is taken to reach it
    hard = [row(True, s) for s in (0.05, 0.3, 0.4, 0.5)] + [row(False, s) for s in (0.0, 0.1, 0.12)]
    assert sf.choose_rule(hard, min_recall=0.95)[0] < 0.05
    assert sf.choose_rule(hard, min_recall=0.7)[0] > 0.12
    # equal errors: the higher recall
    even = [row(True, s) for s in (0.05, 0.3, 0.4)] + [row(False, s) for s in (0.0, 0.1)]
    assert sf.choose_rule(even, min_recall=0.6)[0] < 0.05


def test_counts():
    rows = [{"speech": s, "f": f} for s, f in ((True, True), (True, False), (False, True), (False, False),
                                               (True, True))]
    c = sf.counts(rows, lambda r: r["f"])
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 1) and c["precision"] == 0.667 and c["recall"] == 0.667
    assert sf.counts([], lambda r: True)["precision"] is None


def test_choose_span():
    clean = [0] * 30
    assert sf.choose_span(clean) == 0
    assert sf.choose_span([1] * 7 + [0] * 23) == 7                        # the earliest span with no speech
    assert sf.choose_span([1] * 7 + [0] * 11 + [1] + [0] * 20) == 19      # 12 clean windows are needed
    assert sf.choose_span([1, 0] * 15) == 0                               # none is clean: the fewest, the earliest
    assert sf.choose_span([1, 1, 1] + [1, 0] * 6 + [0] * 5 + [1] * 5) == 8
    assert sf.choose_span([1] * 12) == 0 and sf.choose_span([1] * 5) == 0 and sf.choose_span([]) == 0
    assert sf.choose_span([1] + [0] * 12) == 1                            # 13 windows: one place to move to


def test_span_rows_and_the_drop_list():
    scores_ = [0.5] * 3 + [0.0] * 14
    by_id = {"BA2": feats(*[(s, s) for s in scores_]), "BA1": feats((0.5, 0.5), (0.0, 0.0)), "BA3": []}
    by_id["BA2"][3]["loose"] = 0.05                                       # the tail of the speech before it
    rows = sf.span_rows(by_id, RULE, {"BA1": "12.0", "BA2": "88.5", "BA3": "4.95"})
    assert [r["recording_id"] for r in rows] == ["BA1", "BA2", "BA3"]
    assert [(r["span_start_s"], r["speech_windows_tape"], r["speech_windows_span"]) for r in rows] \
        == [(0, 1, 1), (20, 4, 0), (0, 0, 0)]
    assert rows[1]["tape_s"] == "88.5" and rows[1]["windows_scanned"] == 17

    flags = sf.flag_rows(by_id, RULE, {"BA1": 0, "BA2": 20, "BA3": 0})
    mine = [r for r in flags if r["recording_id"] == "BA2"]
    assert [r["start_s"] for r in mine] == list(range(0, 60, 5))          # clips.csv's clock: from the span's start
    assert [r["tape_start_s"] for r in mine] == list(range(20, 80, 5)) and not any(r["flag"] for r in mine)
    assert [(r["start_s"], r["flag"]) for r in flags if r["recording_id"] == "BA1"] == [(0, 1), (5, 0)]
    # no span given (iNaturalist): the first 60 s as they are
    assert [(r["start_s"], r["flag"]) for r in sf.flag_rows({"BA2": by_id["BA2"]}, RULE)][:5] \
        == [(0, 1), (5, 1), (10, 1), (15, 1), (20, 0)]
    assert len(sf.flag_rows({"BA2": by_id["BA2"]}, RULE)) == 12


def test_halves_are_fixed_per_recording():
    ids = [f"BA{i}" for i in range(400)]
    halves = [sf.half(k) for k in ids]
    assert halves == [sf.half(k) for k in ids] and 150 < halves.count("fit") < 250


def test_sheet_and_tile_shapes():
    rng = np.random.default_rng(3)
    t = sf.tile(hiss(5, rng))
    assert t.dtype == np.uint8 and t.shape[1] == 311 and t.shape[0] == 2 * 81
    s = sf.sheet([t] * 4, cols=3)
    assert s.shape == (2 * (t.shape[0] + 4), 3 * (t.shape[1] + 4))


# ---------- the cut and the span-based prepare ----------

def write_wav(path, seconds, sr=44100, channels=2, width=2):
    """A wav whose frame i holds i (mod 30000) on the left and its negative on the right."""
    n = int(seconds * sr)
    ramp = (np.arange(n) % 30000).astype("<i2")
    data = np.stack([ramp, -ramp][:channels], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return data


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return (np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()),
                w.getframerate(), w.getsampwidth())


@needs_ffmpeg
def test_cut_copies_the_samples_of_the_span(tmp_path):
    data = write_wav(tmp_path / "T1.wav", 20)
    length = px.cut(tmp_path / "T1.wav", tmp_path / "cut.wav", 5, "pcm_s16le", length_s=7)
    got, sr, width = read_wav(tmp_path / "cut.wav")
    assert (sr, width, got.shape) == (44100, 2, (7 * 44100, 2)) and length == pytest.approx(7.0, abs=1e-3)
    assert np.array_equal(got, data[5 * 44100:12 * 44100])
    # a span that reaches past the end of the tape is as long as the tape allows
    assert px.cut(tmp_path / "T1.wav", tmp_path / "end.wav", 15, "pcm_s16le", length_s=62) == pytest.approx(5.0, abs=1e-3)
    assert np.array_equal(read_wav(tmp_path / "end.wav")[0], data[15 * 44100:])
    # the speech scan reads the same clock
    x = sf.decode(tmp_path / "T1.wav", 4, 5)
    assert abs(len(x) - 4 * SR) <= 2 and sf.decode(tmp_path / "missing.wav").size == 0


@needs_ffmpeg
def test_respan_cuts_prepares_and_deletes(tmp_path, monkeypatch):
    out, audio = tmp_path / "expand" / "bioacoustica", tmp_path / "bioacoustica" / "audio"
    out.mkdir(parents=True)
    audio.mkdir(parents=True)
    for k, seconds in (("BA1", 8), ("BA2", 30), ("BA3", 12), ("BA4", 9)):
        write_wav(audio / f"{k}.wav", seconds, channels=1)
    rows = [{"recording_id": k, "audio_url": str(audio / f"{k}.wav"), "audio_format": "wav", "codec": "pcm_s16le",
             "duration_s": d, "eligible": "True"} for k, d in (("BA1", "8.0"), ("BA2", "30.0"), ("BA3", "12.0"),
                                                               ("BA4", "9.0"))]
    px.write_csv(out / "records.csv", px.COLUMNS, rows)
    px.write_csv(out / "spans.csv", ["recording_id", "span_start_s"],
                 [{"recording_id": k, "span_start_s": s} for k, s in (("BA1", 0), ("BA2", 10), ("BA3", 5), ("BA4", 0))])
    px.write_csv(out / "clips.csv", ["recording_id"], [{"recording_id": "BA4"}])      # prepared already
    monkeypatch.setattr(px, "EXPAND", tmp_path / "expand")
    calls = []

    def run(cmd, check):
        ids = Path(cmd[cmd.index("--ids") + 1]).read_text().split()
        records = {r["recording_id"]: r for r in px.read_csv(out / "prepare_records.csv")}
        calls.append({"ids": ids, "cmd": cmd, "exists": {k: Path(records[k]["audio_url"]).exists() for k in ids},
                      "rows": {k: records[k] for k in ids}})
        assert check

    px.run_respan("bioacoustica", 42, batch=2, run=run)
    assert [c["ids"] for c in calls] == [["BA1", "BA2"], ["BA3"]]                      # batches, BA4 not redone
    first = calls[0]
    assert all(first["exists"].values())                                              # the cut is there when prepare runs
    assert first["rows"]["BA1"]["audio_url"] == str(audio / "BA1.wav") and first["rows"]["BA1"]["duration_s"] == "8.0"
    cut = first["rows"]["BA2"]
    assert cut["audio_url"] == str(out / "cuts" / "BA2.wav") and float(cut["duration_s"]) == pytest.approx(20.0, abs=1e-3)
    assert float(calls[1]["rows"]["BA3"]["duration_s"]) == pytest.approx(7.0, abs=1e-3)
    cmd = first["cmd"]
    assert cmd[1] == "-I" and cmd[3:5] == ["prepare", "bioacoustica"] and cmd[cmd.index("--stop-free-gb") + 1] == "42"
    assert cmd[cmd.index("--records-name") + 1] == "prepare_records.csv"
    assert not (out / "cuts").exists()                                                # cuts and their folder are gone
    kept = px.read_csv(out / "prepare_records.csv")
    assert [r["recording_id"] for r in kept] == ["BA1", "BA2", "BA3"]                 # every batch's rows stay
    # the batch's process accepts a cut under cuts/ and nothing outside the two folders
    seen = {}
    import prepare_data as pd
    monkeypatch.setattr(px, "CACHE", tmp_path)
    monkeypatch.setattr(px, "watch_disk", lambda folder, gb: None)
    monkeypatch.setattr(pd, "main", lambda: seen.update(argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x"])
    px.run_prepare("bioacoustica", 42, ["--ids", "f"], "prepare_records.csv")
    a = seen["argv"]
    assert a[a.index("--records") + 1] == str(out / "prepare_records.csv") and a[-2:] == ["--ids", "f"]
    with open(out / "prepare_records.csv", "a", newline="") as f:
        csv.DictWriter(f, fieldnames=px.COLUMNS).writerow({"recording_id": "BA9", "audio_url": str(tmp_path / "BA9.wav")})
    with pytest.raises(AssertionError):
        px.run_prepare("bioacoustica", 42, [], "prepare_records.csv")


def test_respan_needs_a_span_for_every_recording(tmp_path, monkeypatch):
    out = tmp_path / "expand" / "bioacoustica"
    out.mkdir(parents=True)
    px.write_csv(out / "records.csv", px.COLUMNS, [{"recording_id": "BA1", "audio_url": "x"}])
    px.write_csv(out / "spans.csv", ["recording_id", "span_start_s"], [])
    monkeypatch.setattr(px, "EXPAND", tmp_path / "expand")
    with pytest.raises(AssertionError, match="no row in spans.csv"):
        px.run_respan("bioacoustica", 42, run=lambda *a, **k: None)
