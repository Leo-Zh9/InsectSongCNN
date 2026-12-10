"""data/prepare_ext.py: which downloaded files reach the records file and why the others do not, the row
order, the columns prepare_data.py reads, the arguments handed to prepare_data.py, and the counts of the
report. No audio and no network.

    uv run --offline --with pytest pytest tests/test_prepare_ext.py
"""
import csv
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import prepare_data as pd  # noqa: E402
import prepare_ext as px  # noqa: E402

CLASSES = {"Aa aa", "Bb bb"}
LICENCES = ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa")
ID = re.compile(r"T[0-9]+$")
M4A = "mov,mp4,m4a,3gp,3g2,mj2"


def listing_row(rid, species="Aa aa", licence="cc-by"):
    return {"recording_id": rid, "species_mapped": species, "family": "Fam", "source": "test", "licence": licence}


def state(rid, fmt="wav", codec="pcm_s16le", sr=44100, dur=12.5, ext="wav", size=10, status="ok"):
    return {"recording_id": rid, "file_name": f"{rid}.{ext}", "bytes": size, "format": fmt, "codec": codec,
            "sample_rate": sr, "duration_s": dur, "status": status}


def make(tmp_path, cases):
    """cases: (listing row, state line or None, write the file?) -> (listing, state map, audio folder)."""
    audio = tmp_path / "audio"
    audio.mkdir(parents=True)
    listing, st = [], {}
    for row, s, on_disk in cases:
        listing.append(row)
        if s:
            st[row["recording_id"]] = s
            if on_disk:
                (audio / s["file_name"]).write_bytes(b"x" * 10)
    return listing, st, audio


def test_each_rule_and_what_is_kept(tmp_path):
    cases = [
        (listing_row("T1"), state("T1"), True),
        (listing_row("T2", "Bb bb", "cc-by-nc"), state("T2", "mp3", "mp3", 48000, 4.9, "mp3"), True),
        (listing_row("T3"), state("T3", M4A, "aac", 44100, 60.2, "m4a"), True),
        (listing_row("T4"), state("T4", "ogg", "vorbis", ext="ogg"), True),
        (listing_row("T5"), state("T5", "flac", "flac", 96000, ext="flac"), True),
        (listing_row("T10"), None, False),                                    # never downloaded
        (listing_row("T11"), state("T11", status="failed: ffprobe finds no audio stream"), True),
        (listing_row("T12"), state("T12"), False),                            # file gone
        (listing_row("T13"), state("T13", size=11), True),                    # size differs
        (listing_row("T14", "Cc cc"), state("T14"), True),
        (listing_row("T15", ""), state("T15"), True),
        (listing_row("T16", licence="cc-by-nd"), state("T16"), True),
        (listing_row("T17"), state("T17", sr=32000), True),
        (listing_row("T18"), state("T18", dur=4.89), True),
        (listing_row("T19"), state("T19", "asf", "wmav2", ext="wma"), True),
        (listing_row("T20"), state("T20", M4A, "alac", ext="m4a"), True),     # container on the list, codec not
        (listing_row("T21"), state("T21", "hls", "aac", ext="m4a"), True),    # a playlist
        (listing_row("T22"), state("T22", sr=""), True),                      # ffprobe gave no rate
        (listing_row("T23", "Cc cc", "cc-by-nd"), state("T23", sr=8000, dur=1), True),   # counted once, first rule
    ]
    listing, st, audio = make(tmp_path, cases)
    rows, rep = px.build_records(listing, st, audio, CLASSES, LICENCES, ID)
    assert sorted(r["recording_id"] for r in rows) == ["T1", "T2", "T3", "T4", "T5"]
    assert rep["downloaded"] == 17 and rep["in_records"] == 5
    assert rep["left_out"] == {"file missing or wrong size": 2, "species not in the class list": 3,
                               "licence outside D5": 1, "native rate under 44.1 kHz": 1, "under 4.9 s": 1,
                               "container or codec not on the allow-list": 4}
    assert sum(rep["left_out"].values()) + rep["in_records"] == rep["downloaded"]
    assert rep["not_on_allow_list"] == ["asf / wmav2", "hls / aac", f"{M4A} / alac"]
    by_id = {r["recording_id"]: r for r in rows}
    assert list(rows[0]) == px.COLUMNS
    # what prepare_data.py reads: the ffprobe container as the format, a local path, the probed duration
    assert by_id["T2"]["audio_format"] == "mp3" and by_id["T3"]["audio_format"] == M4A
    assert all(r["audio_format"] not in pd.SKIP_FORMATS and r["eligible"] == "True" for r in rows)
    assert by_id["T3"]["audio_url"] == str(audio / "T3.m4a") and by_id["T3"]["duration_s"] == 60.2
    assert {k: r["lossless"] for k, r in by_id.items()} == {"T1": 1, "T2": 0, "T3": 0, "T4": 0, "T5": 1}
    assert by_id["T2"]["species"] == "Bb bb" and by_id["T2"]["genus"] == "Bb" and by_id["T5"]["native_sr"] == 96000
    assert rep["windows_expected"] == 2 + 0 + 12 + 2 + 2 and rep["lossless"] == 2


def test_an_unexpected_id_or_file_name_stops_the_build(tmp_path):
    for i, (rid, name) in enumerate((("T1", "../T1.wav"), ("T1", "T2.wav"), ("T1", "T1.wav/x"), ("X1", "X1.wav"))):
        listing, st, audio = make(tmp_path / str(i), [(listing_row(rid), {**state(rid), "file_name": name}, False)])
        with pytest.raises(SystemExit):
            px.build_records(listing, st, audio, CLASSES, LICENCES, ID)


def test_rows_go_in_rounds_over_the_species():
    rows = [{"recording_id": k, "species": s} for k, s in
            (("T9", "b"), ("T1", "a"), ("T3", "a"), ("T2", "a"), ("T5", "c"), ("T4", "b"))]
    assert [r["recording_id"] for r in px.in_rounds(rows)] == ["T1", "T4", "T5", "T2", "T9", "T3"]


def test_prepare_writes_only_under_the_source_folder(tmp_path, monkeypatch):
    out = tmp_path / "expand" / "inat"
    audio = tmp_path / "inat" / "audio"
    out.mkdir(parents=True)
    audio.mkdir(parents=True)
    with open(out / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=px.COLUMNS)
        w.writeheader()
        w.writerow({"recording_id": "INAT1_2", "audio_url": str(audio.resolve() / "INAT1_2.mp3")})
    seen = {}
    monkeypatch.setattr(px, "EXPAND", tmp_path / "expand")
    monkeypatch.setattr(px, "CACHE", tmp_path)
    monkeypatch.setattr(px, "watch_disk", lambda folder, gb: seen.update(folder=folder, gb=gb))
    monkeypatch.setattr(pd, "main", lambda: seen.update(argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x"])
    px.run_prepare("inat", 45, [])
    a = seen["argv"]
    paths = {a[i]: Path(a[i + 1]) for i in range(1, len(a) - 1, 2)}
    assert set(paths) == {"--w", "--h", "--records", "--out", "--clips", "--decoded", "--failures",
                          "--failure-log", "--min-free-gb", "--workers"}
    for flag in ("--records", "--out", "--clips", "--decoded", "--failures", "--failure-log"):
        assert out in paths[flag].parents, flag                  # none of prepare_data.py's tracked defaults
    assert a[a.index("--min-free-gb") + 1] == "40" and a[a.index("--workers") + 1] == "3"
    assert (a[a.index("--w") + 1], a[a.index("--h") + 1]) == ("256", "64")
    assert seen["gb"] == 45 and seen["folder"] == out
    # a records row pointing outside the source's audio folder stops the run
    with open(out / "records.csv", "a", newline="") as f:
        csv.DictWriter(f, fieldnames=px.COLUMNS).writerow({"recording_id": "INAT3_4", "audio_url": "/tmp/INAT3_4.mp3"})
    with pytest.raises(AssertionError):
        px.run_prepare("inat", 45, [])


def test_report_counts(tmp_path):
    (tmp_path / "spectrograms").mkdir()
    (tmp_path / "spectrograms" / "spec_00000.npy").write_bytes(b"x" * 1000)
    (tmp_path / "records.csv").write_text("recording_id\nT1\nT2\nT3\nT4\nT5\n")
    head = "recording_id,shard,index,bg_index,excess_p99_db,digital_silence_frac\n"
    (tmp_path / "clips.csv").write_text(head + "T1,0,0,0,20.0,0.0\nT1,0,1,0,3.0,0.0\nT2,0,2,1,3.0,0.0\n"
                                        "T3,0,3,2,20.0,0.9\n")
    (tmp_path / "prepare_failures.csv").write_text("recording_id,reason,attempts,detail\nT4,too_short,1,4.99 s\n")
    rep = px.prepare_report(tmp_path)
    assert rep == {"in_records": 5, "prepared": 3, "failed": {"too_short": 1}, "failed_total": 1,
                   "not_attempted": 1, "no_song_window": 2, "with_song_window": 1, "windows": 4,
                   "song_windows": 1, "shard_gb": 0.0}


def test_png_and_window_image(tmp_path):
    img = px.window_image(np.random.default_rng(0).uniform(-90, -10, (129, 3442)))
    assert img.dtype == np.uint8 and img.shape == (129 * 4 + 6 + 29 * 12, 860)
    px.png(tmp_path / "a.png", img)
    b = (tmp_path / "a.png").read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n" and b[12:16] == b"IHDR"
    n = int.from_bytes(b[33:37], "big")
    assert b[37:41] == b"IDAT" and len(zlib.decompress(b[41:41 + n])) == img.shape[0] * (img.shape[1] + 1)
