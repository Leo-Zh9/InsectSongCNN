"""Records files and spectrogram shards for the downloaded sources (iNaturalist, BioAcoustica).

    uv run --offline python -I data/prepare_ext.py records bioacoustica   # write the records file
    uv run --offline python -I data/prepare_ext.py prepare bioacoustica   # spectrogram shards; rerun to resume
    uv run --offline python -I data/prepare_ext.py respan bioacoustica    # the same from each tape's chosen span
    uv run --offline python -I data/prepare_ext.py report bioacoustica    # counts of both steps
    uv run --offline python -I data/prepare_ext.py windows bioacoustica --out DIR --n 30   # first song windows as PNG

`records` reads data/.cache/<source>/listing.csv (what was listed) and state.jsonl (what was downloaded and
what ffprobe said about it) and writes data/.cache/expand/<source>/records.csv in the columns
data/prepare_data.py reads, one row per downloaded file that could be used. A file is left out, and counted
under the first rule it fails, when:

  - its file is not on disk at the downloaded size;
  - its species is not one of fold-1 train's species (DECISIONS D7);
  - its licence is not CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA (D5);
  - its native rate is under 44.1 kHz, or it lasts under 4.9 s (D15);
  - its container and codec, as ffprobe named them at download, are not on the allow-list below (a file
    with no rate or duration from ffprobe counts here too). The list also keeps out anything that is not
    plain audio (a playlist, a video-only file).

No rule about names, held recordists, copies or caps is applied here: a file that is prepared is not thereby
selected. `audio_format` holds the ffprobe container name, so mp3 and m4a files are not skipped (D6);
`audio_url` is the local path. Rows are ordered in rounds over the species (round k holds the k-th file of
each species, ids sorted), so a run that stops early has covered every species to the same depth.

`prepare` runs data/prepare_data.py as it is on that records file, with every output under
data/.cache/expand/<source>/. Rerunning `records` and then `prepare` picks up files that arrived since; a
recording that is already in clips.csv is not redone. The run ends itself when free disk space falls under
--stop-free-gb; rerunning resumes.

`respan` prepares each recording from the 60 s span that data/speech_flag.py chose for it (spans.csv in the
source's folder) instead of its first 60 s. A recording whose span starts at 0 is read from its own file.
Any other is first cut by ffmpeg, from the span's start and SPAN_S + CUT_MARGIN_S seconds long, into a wav
under <source>/cuts/ at the native rate, channel count and (for PCM) sample format, and prepare_data.py reads
the cut under the recording's own id; the cuts are made and deleted a batch at a time. The rows prepare read
are kept in prepare_records.csv (audio_url is the cut's path and duration_s its length for a cut recording).
In clips.csv, start_s then counts from the span's start.

Downloaded files are untrusted: this script reads their names and sizes only, and the audio is opened by
ffmpeg alone (in prepare_data.py). Run it with python -I.
"""
import argparse
import csv
import json
import os
import re
import shutil
import signal
import struct
import sys
import threading
import time
import zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

CACHE = HERE / ".cache"
EXPAND = CACHE / "expand"
# inat_late and gbif_media are the second sourcing round (data/fetch_more.py): their own folders, their own shards
SOURCES = ("bioacoustica", "inat", "inat_late", "gbif_media", "commons")
ID_OK = {"bioacoustica": re.compile(r"BA[0-9]+$"), "inat": re.compile(r"INAT[0-9]+_[0-9]+$"),
         "inat_late": re.compile(r"INAT[0-9]+_[0-9]+$"), "gbif_media": re.compile(r"GBIF[0-9]+_[0-9]+$"),
         "commons": re.compile(r"WMC[0-9]+$")}
MIN_SR = 44_100
MIN_DURATION_S = 4.9
PCM = ("pcm_u8", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "pcm_f64le")
# ffprobe container name -> codecs taken from it
ALLOWED = {"wav": PCM, "flac": ("flac",), "mp3": ("mp3",), "mov,mp4,m4a,3gp,3g2,mj2": ("aac",),
           "aac": ("aac",), "ogg": ("vorbis", "opus", "flac")}
LOSSLESS_CODECS = PCM + ("flac",)
COLUMNS = ["recording_id", "species", "genus", "family", "audio_url", "audio_format", "duration_s", "eligible",
           "source", "licence", "file_name", "codec", "native_sr", "lossless"]
RULES = ["file missing or wrong size", "species not in the class list", "licence outside D5",
         "native rate under 44.1 kHz", "under 4.9 s", "container or codec not on the allow-list"]
MIN_FREE_GB = 40
STOP_FREE_GB = 45
WORKERS = 3
SPAN_S = 60                   # what prepare_data.py reads of a recording
CUT_MARGIN_S = 2              # read past the span's end, so the last window is whole whatever the rounding
BATCH = 200                   # recordings cut, prepared and deleted at a time


# ---------- records ----------

def why_out(row, st, classes, licences, size):
    """The first rule a downloaded file fails, or None. row: its listing row; st: its state line; size: the
    file's size on disk, or None when it is missing."""
    if size is None or size != st.get("bytes"):
        return RULES[0]
    if row["species_mapped"] not in classes:
        return RULES[1]
    if row["licence"] not in licences:
        return RULES[2]
    try:
        sr, dur = int(st["sample_rate"]), float(st["duration_s"])
    except (KeyError, TypeError, ValueError):
        return RULES[5]
    if sr < MIN_SR:
        return RULES[3]
    if dur < MIN_DURATION_S:
        return RULES[4]
    if st.get("codec") not in ALLOWED.get(st.get("format"), ()):
        return RULES[5]
    return None


def record(row, st, path):
    species = row["species_mapped"]
    return {"recording_id": row["recording_id"], "species": species, "genus": species.split()[0],
            "family": row["family"], "audio_url": str(path), "audio_format": st["format"],
            "duration_s": st["duration_s"], "eligible": "True", "source": row["source"],
            "licence": row["licence"], "file_name": st["file_name"], "codec": st["codec"],
            "native_sr": int(st["sample_rate"]), "lossless": int(st["codec"] in LOSSLESS_CODECS)}


def in_rounds(rows):
    """Rows ordered in rounds over the species: the first of each species (ids sorted), then the second."""
    by_species = {}
    for r in sorted(rows, key=lambda r: r["recording_id"]):
        by_species.setdefault(r["species"], []).append(r)
    return [r for _, _, r in sorted((k, s, r) for s, rr in by_species.items() for k, r in enumerate(rr))]


def build_records(listing, state, audio_dir, classes, licences, id_ok):
    """(records rows, report) from listing rows and the state map. Only files whose download ended ok are
    considered."""
    kept, why, formats = [], Counter(), Counter()
    considered = 0
    for row in listing:
        st = state.get(row["recording_id"])
        if not st or st.get("status") != "ok":
            continue
        considered += 1
        formats[f"{st.get('format')} / {st.get('codec')}"] += 1
        name = st.get("file_name") or ""
        if not id_ok.match(row["recording_id"]) or not re.fullmatch(r"[a-z0-9]{2,4}", name.partition(".")[2]) \
                or name.partition(".")[0] != row["recording_id"]:
            raise SystemExit(f"unexpected id or file name: {row['recording_id']!r}, {name!r}")
        path = audio_dir / name
        size = path.stat().st_size if path.is_file() else None
        reason = why_out(row, st, classes, licences, size)
        if reason:
            why[reason] += 1
        else:
            kept.append(record(row, st, path))
    kept = in_rounds(kept)
    report = {"downloaded": considered, "left_out": {k: why.get(k, 0) for k in RULES}, "in_records": len(kept),
              "species": len({r["species"] for r in kept}),
              "lossless": sum(r["lossless"] for r in kept),
              "windows_expected": sum(int(min(float(r["duration_s"]), 60) // 5) for r in kept),
              "containers_and_codecs_downloaded": dict(sorted(formats.items())),
              "not_on_allow_list": sorted(k for k in formats
                                          if k.split(" / ")[1] not in ALLOWED.get(k.split(" / ")[0], ()))}
    return kept, report


def write_csv(path, columns, rows):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def run_records(source):
    import fetch_common as fc
    src, out = CACHE / source, EXPAND / source
    out.mkdir(parents=True, exist_ok=True)
    classes, _, _ = fc.load_project()
    with open(src / "listing.csv", newline="", encoding="utf-8") as f:
        listing = list(csv.DictReader(f))
    rows, report = build_records(listing, fc.load_state(src / "state.jsonl"), src / "audio", set(classes),
                                 fc.ALLOWED_LICENCES, ID_OK[source])
    write_csv(out / "records.csv", COLUMNS, rows)
    (out / "records_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# ---------- prepare ----------

def watch_disk(folder, stop_gb, every_s=30):
    """End the process when the disk holding `folder` has less than stop_gb free. prepare_data.py brings its
    folder back to a consistent state on the next run, so nothing finished is lost."""
    def loop():
        while True:
            free = shutil.disk_usage(folder).free / 1e9
            if free < stop_gb:
                print(f"stopped: {free:.1f} GB free, under {stop_gb} GB; rerun to resume", flush=True)
                os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(every_s)
    threading.Thread(target=loop, daemon=True).start()


def run_prepare(source, stop_gb, extra, records_name="records.csv"):
    import prepare_data as pd
    out = EXPAND / source
    records = out / records_name
    with open(records, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows, f"{records} is empty; run `records` first"
    folders = ((CACHE / source / "audio").resolve(), (out / "cuts").resolve())
    for r in rows:
        assert ID_OK[source].match(r["recording_id"]), r["recording_id"]
        assert Path(r["audio_url"]).parent in folders, r["audio_url"]
    cfg = json.loads(pd.CONFIG.read_text())
    sys.argv = ["prepare_data.py", "--w", str(cfg["W"]), "--h", str(cfg["H"]),
                "--records", str(records), "--out", str(out / "spectrograms"),
                "--clips", str(out / "clips.csv"), "--decoded", str(out / "decoded.csv"),
                "--failures", str(out / "prepare_failures.csv"),
                "--failure-log", str(out / "prepare_failures_log.csv"),
                "--min-free-gb", str(MIN_FREE_GB), "--workers", str(WORKERS), *extra]
    print(" ".join(sys.argv), flush=True)
    watch_disk(out, stop_gb)
    pd.main()


# ---------- prepare from the chosen spans ----------

def cut(src, dst, start_s, codec, length_s=SPAN_S + CUT_MARGIN_S):
    """Write length_s seconds of src from start_s to the wav dst and return its length in seconds. The rate
    and the channels are the source's; a PCM source keeps its sample format, any other is written as 32-bit
    float, so nothing is lost either way."""
    import subprocess
    out_codec = codec if codec in PCM else "pcm_f32le"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file", "-ss", str(start_s),
                    "-t", str(length_s), "-i", str(src), "-map", "0:a:0", "-map_metadata", "-1",
                    "-c:a", out_codec, "-f", "wav", str(dst)], check=True, stdin=subprocess.DEVNULL, timeout=600)
    got = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                          "format=duration", "-of", "csv=p=0", str(dst)], check=True, capture_output=True,
                         text=True, stdin=subprocess.DEVNULL, timeout=60)
    return float(got.stdout.strip())


def span_records(rows, spans, cuts):
    """The rows prepare_data.py reads for a batch: a recording whose span starts at 0 as it is, any other with
    the path of its cut (not made yet) under `cuts`. Returns (rows, [(row, source path, cut path, start)])."""
    out, todo = [], []
    for r in rows:
        start = spans[r["recording_id"]]
        if start == 0:
            out.append(dict(r))
        else:
            dst = Path(cuts) / f"{r['recording_id']}.wav"
            out.append({**r, "audio_url": str(dst), "audio_format": "wav"})
            todo.append((out[-1], r["audio_url"], dst, start))
    return out, todo


def run_respan(source, stop_gb, batch=BATCH, run=None):
    """Prepare every recording of records.csv that is not in clips.csv or prepare_failures.csv yet, from its
    span, a batch at a time: cut, prepare (a separate process, so each batch starts clean), delete the cuts."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    out = EXPAND / source
    spans = {r["recording_id"]: int(r["span_start_s"]) for r in read_csv(out / "spans.csv")}
    rows = read_csv(out / "records.csv")
    missing = [r["recording_id"] for r in rows if r["recording_id"] not in spans]
    assert not missing, f"{len(missing)} recordings have no row in spans.csv, e.g. {missing[:3]}"
    seen = {r["recording_id"] for name in ("clips.csv", "prepare_failures.csv") for r in read_csv(out / name)}
    todo = [r for r in rows if r["recording_id"] not in seen]
    cuts = out / "cuts"
    cuts.mkdir(exist_ok=True)
    kept = {r["recording_id"]: r for r in read_csv(out / "prepare_records.csv")}
    print(f"{len(seen)} recordings done, {len(todo)} to do", flush=True)
    for i in range(0, len(todo), batch):
        part, cutting = span_records(todo[i:i + batch], spans, cuts)
        with ThreadPoolExecutor(WORKERS) as ex:
            lengths = list(ex.map(lambda c: cut(c[1], c[2], c[3], c[0]["codec"]), cutting))
        for (row, *_), length in zip(cutting, lengths):
            row["duration_s"] = f"{length:.3f}"
        kept.update({r["recording_id"]: r for r in part})
        write_csv(out / "prepare_records.csv", COLUMNS, [kept[k] for k in sorted(kept)])
        ids = cuts / "ids.txt"
        ids.write_text("".join(r["recording_id"] + "\n" for r in part))
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "prepare", source, "--records-name",
               "prepare_records.csv", "--stop-free-gb", str(stop_gb), "--ids", str(ids)]
        (run or subprocess.run)(cmd, check=True)
        for _, _, dst, _ in cutting:
            dst.unlink()
        ids.unlink()
        print(f"batch of {len(part)} done ({len(cutting)} cut)", flush=True)
    if not any(cuts.iterdir()):
        cuts.rmdir()


# ---------- report ----------

def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def song_windows(clips):
    """recording_id -> [song or not for each stored window, in clips order] by the project's song rule."""
    import song_rule
    out = {}
    for r, k in zip(clips, song_rule.kinds(clips)):
        out.setdefault(r["recording_id"], []).append(k == "song")
    return out


def prepare_report(out):
    records = read_csv(out / "records.csv")
    clips = read_csv(out / "clips.csv")
    failures = read_csv(out / "prepare_failures.csv")
    ids = {r["recording_id"] for r in records}
    song = song_windows(clips)
    failed = {r["recording_id"]: r["reason"] for r in failures if r["recording_id"] not in song}
    spectro = out / "spectrograms"
    size = sum(p.stat().st_size for p in spectro.iterdir() if p.is_file()) if spectro.is_dir() else 0
    return {"in_records": len(ids), "prepared": len(set(song) & ids),
            "failed": dict(sorted(Counter(failed.values()).items())),
            "failed_total": len(failed),
            "not_attempted": len(ids - set(song) - set(failed)),
            "no_song_window": sum(not any(v) for v in song.values()),
            "with_song_window": sum(any(v) for v in song.values()),
            "windows": len(clips), "song_windows": sum(sum(v) for v in song.values()),
            "shard_gb": round(size / 1e9, 2)}


def run_report(source):
    out = EXPAND / source
    rep = json.loads((out / "records_report.json").read_text())
    print(json.dumps({"source": source, "records": rep, "prepare": prepare_report(out)}, indent=1))


# ---------- first song windows as images ----------

def png(path, grey):
    """Write a 2-D uint8 array as a greyscale PNG."""
    h, w = grey.shape
    raw = b"".join(b"\x00" + grey[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def window_image(spec_db, low_bins=29, pool=4, up=8, up_low=12):
    """One stored window (F x T dB) as an image: the whole band on top (0 Hz at the bottom of the panel),
    the lowest `low_bins` bins (0 to about 4.8 kHz, where speech lies) enlarged below. Each bin has its median
    over the window taken off, so steady hum and hiss go dark and what changes in time stays; each panel is
    then scaled from 0 dB to its own 99.5th percentile."""
    import numpy as np
    x = np.asarray(spec_db, dtype=np.float32)
    t = x.shape[1] // pool * pool
    x = x[:, :t].reshape(x.shape[0], t // pool, pool).mean(axis=2)
    x = x - np.median(x, axis=1, keepdims=True)

    def panel(a, k):
        g = np.clip(a / max(float(np.percentile(a, 99.5)), 1e-6), 0, 1)
        return np.repeat((255 * g[::-1]).astype(np.uint8), k, axis=0)
    gap = np.full((6, x.shape[1]), 255, np.uint8)
    return np.concatenate([panel(x, up // 2), gap, panel(x[:low_bins], up_low)])


def run_windows(source, out_dir, n, seed, ids=None):
    """The first song window of n recordings drawn with `seed`, or of the recordings named in `ids`."""
    import random

    import numpy as np
    out = EXPAND / source
    clips = read_csv(out / "clips.csv")
    song = song_windows(clips)
    first, pos = {}, Counter()
    for r in clips:
        k = r["recording_id"]
        if k not in first and song[k][pos[k]]:
            first[k] = r
        pos[k] += 1
    picked = random.Random(seed).sample(sorted(first), min(n, len(first))) if ids is None else \
        [k for k in ids if k in first]
    if ids is not None and len(picked) < len(ids):
        print("no song window:", sorted(set(ids) - set(picked)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in sorted(picked):
        r = first[k]
        spec = np.load(out / "spectrograms" / f"spec_{int(r['shard']):05d}.npy", mmap_mode="r")[int(r["index"])]
        name = f"{k}_start{int(float(r['start_s'])):02d}s.png"
        png(out_dir / name, window_image(spec))
        rows.append({"recording_id": k, "start_s": r["start_s"], "image": str(out_dir / name)})
    write_csv(out_dir / "windows.csv", ["recording_id", "start_s", "image"], rows)
    print(f"{len(rows)} images in {out_dir}; first song window is the recording's first window in "
          f"{sum(float(r['start_s']) == 0 for r in rows)} of them")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("records", "prepare", "respan", "report", "windows"))
    ap.add_argument("source", choices=SOURCES)
    ap.add_argument("--stop-free-gb", type=float, default=STOP_FREE_GB,
                    help="prepare: end the run when free disk space falls under this")
    ap.add_argument("--out", type=Path, help="windows: folder for the images")
    ap.add_argument("--n", type=int, default=30, help="windows: how many recordings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recordings", type=Path, help="windows: a file of recording ids to show, not a draw")
    ap.add_argument("--records-name", default="records.csv", help=argparse.SUPPRESS)    # respan's batches
    ap.add_argument("--batch", type=int, default=BATCH, help="respan: recordings per batch")
    a, extra = ap.parse_known_args(argv)
    if a.step == "records":
        run_records(a.source)
    elif a.step == "prepare":
        run_prepare(a.source, a.stop_free_gb, extra, a.records_name)
    elif a.step == "respan":
        run_respan(a.source, a.stop_free_gb, a.batch)
    elif a.step == "report":
        run_report(a.source)
    else:
        if a.out is None:
            ap.error("windows needs --out")
        ids = a.recordings.read_text().split() if a.recordings else None
        run_windows(a.source, a.out, a.n, a.seed, ids)


if __name__ == "__main__":
    main()
