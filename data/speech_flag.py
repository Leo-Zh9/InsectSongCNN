"""A speech flag per 5 s window of a recording, and what is built on it: the validation sample, the choice of
a 60 s span per BioAcoustica tape, and the window drop lists.

    uv run --offline python -I data/speech_flag.py scan bioacoustica     # features of every window (whole tape)
    uv run --offline python -I data/speech_flag.py scan inat             # features of the prepared windows
    uv run --offline python -I data/speech_flag.py sample --out DIR      # validation windows as image sheets
    uv run --offline python -I data/speech_flag.py validate              # rule chosen on half, scored on half
    uv run --offline python -I data/speech_flag.py spans                 # one 60 s span per BioAcoustica tape
    uv run --offline python -I data/speech_flag.py flags bioacoustica    # speech_windows.csv (also: inat)
    uv run --offline python -I data/speech_flag.py sample2 --out DIR     # flagged windows as image sheets
    uv run --offline python -I data/speech_flag.py sample3 --out DIR     # flagged windows of the chosen spans

The flag (experiments/expand_data/SPEECH.md has the reasons and the validation). Audio is decoded by ffmpeg
to mono at 8 kHz and band-passed to 300-1000 Hz, so nothing above about 1.2 kHz can set the flag: Orthoptera
song has almost no energy there, voiced speech always has, and mains hum is strongest below the band. In
frames of 48 ms every 16 ms, a frame is voiced when its autocorrelation has a peak at a lag of 1/300 to
1/70 s (a pitch) and its level is GATE_DB or more above the window's quiet level (the 10th percentile of its
frame levels), which leaves out steady hum however periodic it is. A window has two numbers, each the share
of its frames that lie in runs of voiced frames: `score` (peak of 0.7 or more, runs of 3 frames or more) and
`loose` (0.5, 2). The window is flagged when score reaches the rule's threshold, or when a window next to it
does and its own loose reaches the rule's neighbour threshold (speech that runs over a window edge). The
rule is experiments/expand_data/speech_rule.json, chosen on half of the hand-labelled windows.

Spans: a tape of 60 s or less keeps its start. Otherwise the 60 s span on the 5 s grid that starts earliest
among those with the fewest flagged windows, over the first SCAN_S seconds of the tape.

Downloaded files are untrusted: only ffmpeg opens them, with the file protocol alone. Run with python -I.
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import prepare_ext as px  # noqa: E402

EXPAND = px.EXPAND
DOCS = REPO / "experiments" / "expand_data"
RULE = DOCS / "speech_rule.json"
LABELS = DOCS / "speech_labels.csv"
SR = 8000
WINDOW_S = 5
WINDOW = SR * WINDOW_S
SPAN_S = 60
SCAN_S = 1200                 # a tape is scanned over its first 20 minutes
BAND_HZ = (300, 1000)
FILTER_ORDER = 10
FRAME, HOP = 384, 128         # 48 ms every 16 ms
NFFT = 1024
LAGS = (SR // 300, SR // 70)  # pitch lags, 300 down to 70 Hz
STRICT = (0.7, 3)             # autocorrelation peak, shortest run of frames: the score
LOOSE = (0.5, 2)              # the same for a window next to a flagged one
GATE_DB = 6.0
SILENT_DB = -120.0            # frames below this are digital silence and say nothing about the quiet level
WORKERS = 3
FEATURE_COLUMNS = ["recording_id", "start_s", "score", "loose", "level_db"]
SOS = butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=SR, output="sos")


# ---------- audio ----------

def decode(path, max_s=None, start_s=None):
    """Mono float32 at SR from a local file, by ffmpeg. An empty array when ffmpeg fails."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file"]
    if start_s:
        cmd += ["-ss", str(start_s)]
    if max_s:
        cmd += ["-t", str(max_s)]
    cmd += ["-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=1800, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return np.zeros(0, np.float32)
    if p.returncode != 0:
        return np.zeros(0, np.float32)
    return np.frombuffer(p.stdout[:len(p.stdout) // 4 * 4], dtype="<f4")


# ---------- the features ----------

def frame_measures(x):
    """Per frame of the band-passed signal: level in dB, the highest normalised autocorrelation over the
    pitch lags, and the lag of that peak."""
    y = sosfiltfilt(SOS, np.asarray(x, dtype=np.float64))
    n = 1 + (len(y) - FRAME) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(y, FRAME)[::HOP][:n]
    level, peak, lag = np.empty(n), np.empty(n), np.empty(n, dtype=np.int64)
    lo, hi = LAGS
    scale = FRAME / (FRAME - np.arange(lo, hi + 1))            # fewer products at longer lags
    for i in range(0, n, 4096):
        f = frames[i:i + 4096]
        f = f - f.mean(axis=1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, NFFT, axis=1)) ** 2, axis=1)[:, :hi + 1]
        r0 = ac[:, 0]
        norm = ac[:, lo:] * scale / np.maximum(r0, 1e-30)[:, None]
        level[i:i + 4096] = 10 * np.log10(np.maximum(r0 / FRAME, 1e-30))
        peak[i:i + 4096] = norm.max(axis=1)
        lag[i:i + 4096] = lo + norm.argmax(axis=1)
    return level, peak, lag


def in_runs(mask, min_run):
    """mask with every run of True shorter than min_run cleared, and the number of runs kept."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    out = np.zeros(len(mask), dtype=bool)
    kept = 0
    for s, e in zip(starts, ends):
        if e - s >= min_run:
            out[s:e] = True
            kept += 1
    return out, kept


def window_features(x):
    """One dict per whole 5 s window of x (mono at SR): score and loose (see the top of the file) and level_db
    (median band level)."""
    n_win = len(x) // WINDOW
    if n_win == 0:
        return []
    level, peak, _ = frame_measures(x[:n_win * WINDOW])
    per = WINDOW // HOP                                        # frames that start in one window
    out = []
    for w in range(n_win):
        sl = slice(w * per, min((w + 1) * per, len(level)))
        lv, pk = level[sl], peak[sl]
        live = lv > SILENT_DB
        loud = lv >= (np.percentile(lv[live], 10) if live.any() else 0.0) + GATE_DB
        share = [float(in_runs((pk >= p) & loud, run)[0].sum()) / per for p, run in (STRICT, LOOSE)]
        out.append({"start_s": w * WINDOW_S, "score": round(share[0], 4), "loose": round(share[1], 4),
                    "level_db": round(float(np.median(lv)), 1)})
    return out


# ---------- scan ----------

def records(source):
    return px.read_csv(EXPAND / source / "records.csv")


def scan_one(row, max_s):
    feats = window_features(decode(row["audio_url"], max_s))
    return [{"recording_id": row["recording_id"], **f} for f in feats]


def run_scan(source, workers):
    """speech_features.csv: one row per whole 5 s window, of the whole tape (BioAcoustica, first SCAN_S
    seconds) or of the first 60 s that prepare_data.py reads (iNaturalist). Resumes: recordings already in
    the file are not redone."""
    out = EXPAND / source / "speech_features.csv"
    max_s = SCAN_S if source == "bioacoustica" else SPAN_S
    done = {r["recording_id"] for r in px.read_csv(out)}
    todo = [r for r in records(source) if r["recording_id"] not in done]
    print(f"{len(done)} recordings done, {len(todo)} to do", flush=True)
    new = not out.exists()
    with open(out, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
        w = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        if new:
            w.writeheader()
        for i, rows in enumerate(ex.map(lambda r: scan_one(r, max_s), todo), 1):
            w.writerows(rows)
            if not rows:
                w.writerow({"recording_id": todo[i - 1]["recording_id"], "start_s": -1})   # no whole window
            if i % 200 == 0 or i == len(todo):
                f.flush()
                print(f"  {i}/{len(todo)}", flush=True)


def features(source):
    """recording_id -> its windows' feature rows in time order (numbers as float), each with `near`: the
    higher score of the windows before and after it."""
    out = {}
    for r in px.read_csv(EXPAND / source / "speech_features.csv"):
        if r["start_s"] == "-1":
            out.setdefault(r["recording_id"], [])
            continue
        out.setdefault(r["recording_id"], []).append(
            {"start_s": int(r["start_s"]), **{k: float(r[k]) for k in FEATURE_COLUMNS[2:]}})
    for rows in out.values():
        rows.sort(key=lambda r: r["start_s"])
        with_near(rows)
    return out


def with_near(rows):
    """Set `near` on each of a recording's feature rows (in time order)."""
    for i, r in enumerate(rows):
        r["near"] = max([rows[j]["score"] for j in (i - 1, i + 1) if 0 <= j < len(rows)], default=0.0)
    return rows


# ---------- the rule ----------

def load_rule(path=RULE):
    return json.loads(Path(path).read_text())


def flagged(feat, rule):
    t = rule["threshold"]
    return feat["score"] >= t or (feat["near"] >= t and feat["loose"] >= rule["neighbour_threshold"])


# ---------- spans ----------

def choose_span(flags, span=SPAN_S // WINDOW_S):
    """The index of the first window of the chosen span: 0 when the recording has `span` windows or fewer;
    else the earliest start among the spans with the fewest flagged windows."""
    n = len(flags)
    if n <= span:
        return 0
    c = np.concatenate([[0], np.cumsum(np.asarray(flags, dtype=np.int64))])
    counts = c[span:] - c[:-span]
    return int(np.argmin(counts))                              # argmin returns the first minimum


def span_rows(feats, rule, tape_s):
    """One spans.csv row per recording. feats: features(); tape_s: recording_id -> length in seconds."""
    rows = []
    for k in sorted(feats):
        flags = [flagged(f, rule) for f in feats[k]]
        start = choose_span(flags)
        rows.append({"recording_id": k, "tape_s": tape_s[k], "windows_scanned": len(flags),
                     "span_start_s": start * WINDOW_S, "speech_windows_tape": int(sum(flags)),
                     "speech_windows_span": int(sum(flags[start:start + SPAN_S // WINDOW_S]))})
    return rows


SPAN_COLUMNS = ["recording_id", "tape_s", "windows_scanned", "span_start_s", "speech_windows_tape",
                "speech_windows_span"]


def run_spans():
    source = "bioacoustica"
    rule = load_rule()
    tape_s = {r["recording_id"]: r["duration_s"] for r in records(source)}
    rows = span_rows(features(source), rule, tape_s)
    px.write_csv(EXPAND / source / "spans.csv", SPAN_COLUMNS, rows)
    moved = [r for r in rows if r["span_start_s"] > 0]
    print(json.dumps({"tapes": len(rows), "with_speech": sum(r["speech_windows_tape"] > 0 for r in rows),
                      "span_moved": len(moved), "span_with_speech_left": sum(r["speech_windows_span"] > 0 for r in rows),
                      "speech_windows_left": sum(r["speech_windows_span"] for r in rows),
                      "median_start_of_moved_s": float(np.median([r["span_start_s"] for r in moved])) if moved else 0},
                     indent=1))


# ---------- drop lists ----------

FLAG_COLUMNS = ["recording_id", "start_s", "flag", "score", "tape_start_s"]


def flag_rows(feats, rule, span_start=None):
    """speech_windows.csv rows. start_s is the window's start in the prepared audio (clips.csv's start_s):
    for a tape with a span, the tape's time minus the span's start."""
    rows = []
    for k in sorted(feats):
        s0 = (span_start or {}).get(k, 0)
        for f in feats[k]:
            t = f["start_s"] - s0
            if 0 <= t < SPAN_S:
                rows.append({"recording_id": k, "start_s": t, "flag": int(flagged(f, rule)),
                             "score": f["score"], "tape_start_s": f["start_s"]})
    return rows


def run_flags(source):
    rule = load_rule()
    span_start = None
    if source == "bioacoustica":
        span_start = {r["recording_id"]: int(r["span_start_s"]) for r in px.read_csv(EXPAND / source / "spans.csv")}
    rows = flag_rows(features(source), rule, span_start)
    px.write_csv(EXPAND / source / "speech_windows.csv", FLAG_COLUMNS, rows)
    recs = {r["recording_id"] for r in rows if r["flag"]}
    print(f"{source}: {len(rows)} windows, {sum(r['flag'] for r in rows)} flagged "
          f"({sum(r['flag'] for r in rows) / max(len(rows), 1):.2%}) in {len(recs)} recordings")


# ---------- validation sample ----------

DIGITS = {"0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
          "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
          "8": "111101111101111", "9": "111101111001111"}


def stamp(img, text, y=1, x=1, k=2):
    """Write a number into the top left corner of a uint8 image, white on black."""
    w = len(text) * 4 * k + k
    img[y:y + 5 * k + 2 * k, x:x + w] = 0
    for j, ch in enumerate(text):
        g = np.array(list(DIGITS[ch]), dtype=np.uint8).reshape(5, 3) * 255
        g = np.repeat(np.repeat(g, k, axis=0), k, axis=1)
        img[y + k:y + k + 5 * k, x + k + j * 4 * k:x + k + j * 4 * k + 3 * k] = g


def tile(x, top_hz=2500, up=2):
    """One 5 s window (mono at SR) as a narrow-band spectrogram image, 0 Hz at the bottom up to top_hz: 32 ms
    frames every 16 ms, each bin minus its median over the window (steady hum goes dark), scaled from 0 dB to
    the window's 99.5th percentile. Voiced speech shows as stacks of bending harmonics."""
    n = 256
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=np.float64), n)[::128]
    p = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2
    db = 10 * np.log10(np.maximum(p, 1e-14)).T[:int(top_hz / (SR / n)) + 1]
    db = db - np.median(db, axis=1, keepdims=True)
    g = np.clip(db / max(float(np.percentile(db, 99.5)), 6.0), 0, 1)
    return np.repeat((255 * g[::-1]).astype(np.uint8), up, axis=0)


def sheet(tiles, cols=3):
    """Tiles (equal shapes) numbered from 1, in rows of `cols`, with grey gaps."""
    h, w = tiles[0].shape
    rows = []
    for i in range(0, len(tiles), cols):
        row = []
        for j in range(cols):
            if i + j < len(tiles):
                t = tiles[i + j].copy()
                stamp(t, str(i + j + 1))
            else:
                t = np.full((h, w), 60, np.uint8)
            row += [t, np.full((h, 4), 150, np.uint8)]
        rows += [np.concatenate(row, axis=1), np.full((4, cols * (w + 4)), 150, np.uint8)]
    return np.concatenate(rows)


def draw_sample(seed=0):
    """The validation windows: (group, recording_id, start_s) drawn with a fixed seed.
    240 from 60 Natural History Museum tapes (two windows from the first 60 s and two from the rest of the
    tape), 60 from 30 tapes of the other BioAcoustica projects, 60 from 60 iNaturalist recordings."""
    rng = random.Random(seed)
    with open(px.CACHE / "bioacoustica" / "listing.csv", newline="", encoding="utf-8") as f:
        project = {r["recording_id"]: r["project"] for r in csv.DictReader(f)}
    ba = records("bioacoustica")
    nhm = sorted(r["recording_id"] for r in ba if project[r["recording_id"]].startswith("Natural History Museum"))
    other = sorted(r["recording_id"] for r in ba if not project[r["recording_id"]].startswith("Natural History Museum"))
    length = {r["recording_id"]: float(r["duration_s"]) for r in ba}
    out = []
    for k in rng.sample(nhm, 60):
        n = int(min(length[k], SCAN_S) // WINDOW_S)
        early = list(range(min(n, SPAN_S // WINDOW_S)))
        late = list(range(SPAN_S // WINDOW_S, n)) or early
        picks = rng.sample(early, min(2, len(early))) + rng.sample(late, min(2, len(late)))
        out += [("nhm", k, w * WINDOW_S) for w in sorted(set(picks))]
    for k in rng.sample(other, 30):
        n = int(min(length[k], SCAN_S) // WINDOW_S)
        out += [("ba_other", k, w * WINDOW_S) for w in sorted(rng.sample(range(n), min(2, n)))]
    inat = records("inat")
    for r in rng.sample(sorted(inat, key=lambda r: r["recording_id"]), 60):
        n = int(min(float(r["duration_s"]), SPAN_S) // WINDOW_S)
        if n:
            out.append(("inat", r["recording_id"], rng.randrange(n) * WINDOW_S))
    rng.shuffle(out)
    return out


def draw_flagged(seed=1, n_inat=60, n_tape=36):
    """A second sample, of flagged windows only, to measure precision where speech is rare: n_inat of the
    flagged iNaturalist windows, and n_tape of the flagged BioAcoustica windows that start 60 s or more into
    the tape (past the announcement). The same (group, recording_id, start_s) form as draw_sample."""
    rng = random.Random(seed)
    rule = load_rule()
    inat = sorted((k, f["start_s"]) for k, fs in features("inat").items() for f in fs
                  if f["start_s"] < SPAN_S and flagged(f, rule))
    tape = sorted((k, f["start_s"]) for k, fs in features("bioacoustica").items() for f in fs
                  if f["start_s"] >= SPAN_S and flagged(f, rule))
    out = [("inat_flagged", *w) for w in rng.sample(inat, min(n_inat, len(inat)))] + \
          [("ba_late_flagged", *w) for w in rng.sample(tape, min(n_tape, len(tape)))]
    rng.shuffle(out)
    return out


def draw_span_flagged(seed=2, n=48):
    """A third sample: n of the flagged windows inside the chosen BioAcoustica spans, the windows the drop
    list takes out of that source."""
    rows = [r for r in px.read_csv(EXPAND / "bioacoustica" / "speech_windows.csv") if r["flag"] == "1"]
    picked = random.Random(seed).sample(sorted((r["recording_id"], int(r["tape_start_s"])) for r in rows),
                                        min(n, len(rows)))
    return [("ba_span_flagged", *w) for w in picked]


def render_sheets(windows, out_dir, per_sheet=24, name="sheet"):
    """Image sheets of the given (group, recording_id, start_s) windows in order, and windows.csv naming the
    sheet and tile of each."""
    path = {}
    for source in ("bioacoustica", "inat"):
        path.update({r["recording_id"]: r["audio_url"] for r in records(source)})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(0, len(windows), per_sheet):
        tiles = []
        for j, (group, k, start) in enumerate(windows[s:s + per_sheet]):
            x = decode(path[k], WINDOW_S, start)
            x = np.pad(x, (0, max(0, WINDOW - len(x))))[:WINDOW]
            tiles.append(tile(x))
            rows.append({"sheet": s // per_sheet + 1, "tile": j + 1, "group": group, "recording_id": k,
                         "start_s": start})
        px.png(out_dir / f"{name}_{s // per_sheet + 1:02d}.png", sheet(tiles))
    px.write_csv(out_dir / "windows.csv", ["sheet", "tile", "group", "recording_id", "start_s"], rows)
    print(f"{len(rows)} windows on {(len(windows) + per_sheet - 1) // per_sheet} sheets in {out_dir}")


# ---------- validation ----------

def half(recording_id):
    """"fit" or "test", fixed per recording by a hash of its id."""
    return "fit" if zlib.crc32(recording_id.encode()) % 2 == 0 else "test"


def counts(rows, flag):
    """True and false positives and negatives of flag(row) against row["speech"]."""
    c = Counter(("t" if flag(r) == r["speech"] else "f") + ("p" if flag(r) else "n") for r in rows)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {"n": len(rows), "speech": tp + fn, "flagged": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None}


def choose_rule(rows, min_recall=0.95):
    """(threshold, neighbour threshold) with the fewest errors on rows among the pairs whose recall is
    min_recall or more (among those of the highest recall when none reaches it), and of those the pairs with
    the highest recall. Candidates are the midpoints between neighbouring values of score and of loose, and
    no neighbour rule at all (a threshold above 1). Among equally good pairs: the threshold in the middle of
    their range, then the neighbour threshold in the middle of its range."""
    def mids(key):
        v = sorted({r[key] for r in rows})
        return [round((a + b) / 2, 5) for a, b in zip(v, v[1:])]
    scored = []
    for t in mids("score"):
        for t2 in mids("loose") + [2.0]:
            c = counts(rows, lambda r: flagged(r, {"threshold": t, "neighbour_threshold": t2}))
            recall = c["recall"] or 0.0
            scored.append((min(recall, min_recall), -(c["fp"] + c["fn"]), recall, t, t2))
    top = max(s[:3] for s in scored)
    best = [s[3:] for s in scored if s[:3] == top]
    ts = sorted({t for t, _ in best})
    t = min(ts, key=lambda v: abs(v - (ts[0] + ts[-1]) / 2))
    t2s = sorted(t2 for tt, t2 in best if tt == t)
    return t, min(t2s, key=lambda v: abs(v - (t2s[0] + t2s[-1]) / 2))


def labelled(labels=LABELS):
    """The hand labels joined to the features: dicts with group, recording_id, start_s, label, speech (bool),
    note, stage, half and the features."""
    feats = {s: features(s) for s in ("bioacoustica", "inat")}
    out = []
    for r in px.read_csv(labels):
        source = "inat" if r["group"].startswith("inat") else "bioacoustica"
        f = next((f for f in feats[source].get(r["recording_id"], []) if f["start_s"] == int(r["start_s"])), None)
        if f is None:
            raise SystemExit(f"no features for {r['recording_id']} at {r['start_s']} s")
        out.append({"group": r["group"], "recording_id": r["recording_id"], "speech": r["label"] == "speech",
                    "note": r.get("note", ""), "stage": r.get("stage", "1"), "label": r["label"],
                    "half": half(r["recording_id"]), **f})
    return out


def run_validate():
    """Choose the rule on the fit half of the BioAcoustica labels of the first sample, score it on the test
    half per source, and write speech_rule.json and speech_validation.json. Windows labelled "unsure" take no
    part in the choice or the scores; how the rule treats them is listed."""
    every = [r for r in labelled() if r["stage"] == "1"]
    rows = [r for r in every if r["label"] != "unsure"]
    fit = [r for r in rows if r["half"] == "fit" and r["group"] != "inat"]
    threshold, near = choose_rule(fit)
    rule = {"threshold": threshold, "neighbour_threshold": near, "band_hz": list(BAND_HZ), "strict": list(STRICT),
            "loose": list(LOOSE), "gate_db": GATE_DB, "chosen_on": "fit half of the BioAcoustica labels"}
    flag = lambda r: flagged(r, rule)                                             # noqa: E731
    res = {"rule": rule, "fit": {}, "test": {}}
    for h in ("fit", "test"):
        for g in ("nhm", "ba_other", "inat"):
            res[h][g] = counts([r for r in rows if r["half"] == h and r["group"] == g], flag)
        res[h]["bioacoustica"] = counts([r for r in rows if r["half"] == h and r["group"] != "inat"], flag)
    show = ("group", "recording_id", "start_s", "label", "note", "score", "loose", "near", "half")
    res["errors"] = [{k: r[k] for k in show} for r in rows if flag(r) != r["speech"]]
    res["unsure"] = [{**{k: r[k] for k in show}, "flag": int(flag(r))} for r in every if r["label"] == "unsure"]
    res["flagged_sample"] = {}
    second = [r for r in labelled() if r["stage"] != "1"]
    for g in sorted({r["group"] for r in second}):
        mine = [r for r in second if r["group"] == g]
        sure = [r for r in mine if r["label"] != "unsure"]
        res["flagged_sample"][g] = {
            "n": len(mine), "speech": sum(r["speech"] for r in mine), "unsure": len(mine) - len(sure),
            "still_flagged": sum(flag(r) for r in mine),
            "precision": round(sum(r["speech"] for r in sure) / len(sure), 3) if sure else None,
            "notes": dict(Counter(r["note"] for r in mine if not r["speech"]).most_common())}
    RULE.write_text(json.dumps(rule, indent=1) + "\n")
    (DOCS / "speech_validation.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("scan", "sample", "sample2", "sample3", "validate", "spans", "flags"))
    ap.add_argument("source", nargs="?", choices=px.SOURCES)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args(argv)
    if a.step == "scan":
        run_scan(a.source, a.workers)
    elif a.step == "sample":
        render_sheets(draw_sample(), a.out)
    elif a.step == "sample2":
        render_sheets(draw_flagged(), a.out)
    elif a.step == "sample3":
        render_sheets(draw_span_flagged(), a.out)
    elif a.step == "validate":
        run_validate()
    elif a.step == "spans":
        run_spans()
    else:
        run_flags(a.source)


if __name__ == "__main__":
    main()
