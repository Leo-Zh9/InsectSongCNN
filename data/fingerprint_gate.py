"""Measure the fingerprint (data/fingerprint.py): choose its settings, fix its threshold, report its recall.

The choice and the gate use ECO-train and fold-1 train only, and no label but genus. Held recordings appear
in two places, as ids and audio only: `lists` writes their ids and file paths for data/fingerprint.py to
store, and `record` counts what was stored and checks that ECO-test audio gives its shards' fingerprint.

Positives: 300 ECO-train recordings of 20 s or more, stratified by genus, each re-encoded four ways by
ffmpeg. Half A chooses the energy scale, the top of the band and the frame length; half B gives the recall.
One positive in ten is filed under a wrong genus, so it can only be found through the coarse spectrum.
Negatives: every ECO-train recording against its candidates in fold-1 train. The threshold is the lowest
score at which 1% or less of ECO-train recordings are flagged; pairs at 0.99 or more are listed as found
copies and left out of the count, and so are pairs with the same recordist and date.

    uv run --offline python -I data/fingerprint_gate.py sample            # positives.csv, id lists
    uv run --offline python -I data/fingerprint_gate.py encode            # the four re-encodings, in gate/enc/
    uv run --offline python -I data/fingerprint_gate.py fine              # fine-grained stores for the choice
    uv run --offline python -I data/fingerprint_gate.py explore           # half A: one line per setting
    uv run --offline python -I data/fingerprint_gate.py explore --refine  # the best again, four times the negatives
    uv run --offline python -I data/fingerprint_gate.py choice            # the half-A record, into the json
    uv run --offline python -I data/fingerprint_gate.py final             # threshold, recall on half B, the json
    uv run --offline python -I data/fingerprint_gate.py record            # stored sets, a natural check, screen size
    uv run --offline python -I data/fingerprint_gate.py clean             # delete the re-encoded audio and fine stores

Working files live in data/.cache/expand/fp/gate/. The result is experiments/expand_data/fingerprint_gate.json.
"""
import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fingerprint as fp  # noqa: E402

REPO = HERE.parent
ECO = HERE / ".cache" / "eco"
GATE = fp.FP_ROOT / "gate"
ENC = GATE / "enc"
LISTS = fp.FP_ROOT / "lists"
RESULT = REPO / "experiments" / "expand_data" / "fingerprint_gate.json"
SEED = 20261209
N_POS, MIN_S, PLANT_SHARE = 300, 20.0, 0.10
FLAG_RATE, COPY_SCORE = 0.01, 0.99
ENCODINGS = {   # name: (ffmpeg output arguments, extension)
    "mp3_64k": (["-ac", "1", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "64k"], "mp3"),
    "aac_48k": (["-ac", "1", "-ar", "44100", "-c:a", "aac", "-b:a", "48k"], "m4a"),
    "sr22_trim3.3": (["-ss", "3.3", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le"], "wav"),
    "gain-6_trim11.7": (["-ss", "11.7", "-ac", "1", "-af", "volume=-6dB", "-c:a", "pcm_s16le"], "wav"),
}
ENC_INPUT_S = 75        # the fingerprint reads 60 s of a copy; the longest trim is 11.7 s
FINE = fp.Layout(lo_bin=6, band_bins=2, n_bands=44, pool=1)      # 1.0 to 16.2 kHz, 11.6 ms
TOPS = {"6k": (15, 1), "8k": (20, 1), "16k": (44, 2), "16kfine": (44, 1)}   # name: (fine bands used, bands merged)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def eco_train():
    """ECO-train rows that have shards, each with the seconds decoded for those shards (at most 60)."""
    have = {r["recording_id"]: float(r["decoded_s"]) for r in read(ECO / "decoded.csv")}
    return [dict(r, decoded_s=have[r["recording_id"]]) for r in read(ECO / "records.csv")
            if r["eco_part"] == "train" and r["recording_id"] in have]


def xc_train():
    """Fold-1 train rows of records.csv that have shards (id and genus are all that is used)."""
    have = {r["recording_id"] for r in read(HERE / "decoded.csv")}
    part = {r["recording_id"] for r in read(HERE / "splits" / "exp1_fold1.csv") if r["split"] == "train"}
    return [r for r in read(HERE / "records.csv") if r["recording_id"] in part and r["recording_id"] in have]


def lists():
    """Id and file lists for data/fingerprint.py, in data/.cache/expand/fp/lists/. The held lists carry ids
    and paths only: nothing else about a held recording is read here."""
    LISTS.mkdir(parents=True, exist_ok=True)
    have = {r["recording_id"] for r in read(HERE / "decoded.csv")}
    held = [r["recording_id"] for r in read(HERE / "splits" / "exp1_fold1.csv")
            if r["split"] in ("val", "test") and r["recording_id"] in have]
    eco_test = [r["audio_url"] for r in read(ECO / "records.csv") if r["eco_part"] == "test"]
    out = {"xc_train": [r["recording_id"] for r in xc_train()], "eco_train": [r["recording_id"] for r in eco_train()],
           "held_xc": held, "eco_test_files": eco_test}
    for name, items in out.items():
        (LISTS / f"{name}.txt").write_text("\n".join(items) + "\n")
    print({k: len(v) for k, v in out.items()}, "->", LISTS)


# ---------- sample ----------

def allocate(sizes, total):
    """Proportional shares by largest remainder, at least one per group."""
    n = sum(sizes.values())
    base = {g: max(1, int(total * s / n)) for g, s in sizes.items()}
    rest = sorted(sizes, key=lambda g: (-(total * sizes[g] / n - int(total * sizes[g] / n)), g))
    i = 0
    while sum(base.values()) < total:
        g = rest[i % len(rest)]
        if base[g] < sizes[g]:
            base[g] += 1
        i += 1
    while sum(base.values()) > total:
        g = max(base, key=lambda k: (base[k], k))
        base[g] -= 1
    return base


def sample():
    rng = random.Random(SEED)
    rows = eco_train()
    # 20 s as decoded, not the rounded length in the metadata: the shards then hold four whole windows, so
    # the copy trimmed by 11.7 s still shares a whole window with what is stored
    pool = [r for r in rows if r["decoded_s"] >= MIN_S]
    by = defaultdict(list)
    for r in sorted(pool, key=lambda r: r["recording_id"]):
        by[r["genus"]].append(r)
    take = allocate({g: len(v) for g, v in by.items()}, N_POS)
    chosen = []
    for g in sorted(by):
        chosen += rng.sample(by[g], take[g])
    genera = sorted({r["genus"] for r in rows} | {r["genus"] for r in xc_train()})
    out = []
    for i, r in enumerate(chosen):              # genus by genus, alternating halves
        out.append({"recording_id": r["recording_id"], "genus": r["genus"], "half": "AB"[i % 2], "planted_genus": "",
                    "duration_s": r["duration_s"], "native_sr": r["native_sr"], "audio": r["audio_url"]})
    for half in "AB":
        mine = [o for o in out if o["half"] == half]
        for o in rng.sample(mine, round(PLANT_SHARE * len(mine))):
            o["planted_genus"] = rng.choice([g for g in genera if g != o["genus"]])
    GATE.mkdir(parents=True, exist_ok=True)
    with open(GATE / "positives.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    lists()
    print(f"{len(out)} positives from {len(pool)} ECO-train recordings of {MIN_S:.0f} s or more in {len(by)} genera; "
          f"halves {Counter(o['half'] for o in out)}; planted {sum(bool(o['planted_genus']) for o in out)}; "
          f"{len(rows)} ECO-train and {len(xc_train())} fold-1 train recordings with shards")


# ---------- encode ----------

def enc_name(rid, enc):
    return f"{rid}__{enc}.{ENCODINGS[enc][1]}"


def encode_one(job):
    src, dst, args = job
    if dst.exists():
        return ""
    tmp = dst.with_name("tmp_" + dst.name)
    p = subprocess.run(["nice", "-n", "10", "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-t", str(ENC_INPUT_S), "-i", src, *args, str(tmp)], capture_output=True)
    if p.returncode:
        return f"{dst.name}: {p.stderr.decode('utf-8', 'replace')[-200:]}"
    tmp.replace(dst)
    return ""


def encode(workers):
    ENC.mkdir(parents=True, exist_ok=True)
    jobs = [(r["audio"], ENC / enc_name(r["recording_id"], e), ENCODINGS[e][0])
            for r in read(GATE / "positives.csv") for e in ENCODINGS]
    with ThreadPoolExecutor(workers) as ex:
        errs = [e for e in ex.map(encode_one, jobs) if e]
    print(f"{len(jobs)} re-encodings in {ENC}; {len(errs)} failed", *errs[:10], sep="\n")
    if errs:
        raise SystemExit(1)


# ---------- fine stores ----------

def fine(workers):
    t0 = time.time()
    store = fp.Store(GATE / "pos_fine", FINE)
    print("positives", fp.build(store, fp.audio_jobs(sorted(str(p) for p in ENC.iterdir() if "__" in p.name
                                                             and not p.name.startswith("tmp_"))), None, workers))
    for name, ids, shards in (("eco_train_fine", LISTS / "eco_train.txt", (str(ECO / "spectrograms"), str(ECO / "clips.csv"))),
                              ("xc_train_fine", LISTS / "xc_train.txt", (str(HERE / "spectrograms"), str(HERE / "clips.csv")))):
        store = fp.Store(GATE / name, FINE)
        print(name, fp.build(store, fp.shard_jobs(fp._lines(ids)), shards, workers), f"{time.time() - t0:.0f} s", flush=True)


# ---------- explore (half A) ----------

FRAMES = [(1, 2), (1, 4), (1, 8), (1, 16), (2, 2), (2, 4), (2, 8), (4, 2), (4, 4)]      # (pool, taps)
PLAIN_FRAMES = [(1, 2), (2, 1), (2, 4), (4, 2)]
N_NEG_EXPLORE = 150


def grid():
    """Every setting tried on half A: the three choices the plan leaves open (energy scale, top of the band,
    frame length), for the sign-of-difference fingerprint in both forms and for the plain one."""
    tops = ("6k", "8k", "16k")
    out = [{"top": t, "pool": p, "taps": k, "scale": s, "diff": "tf"} for t in tops for p, k in FRAMES
           for s in ("db", "pow0.3")]
    out += [{"top": t, "pool": p, "taps": k, "scale": "db", "diff": "t"} for t in tops for p, k in FRAMES]
    out += [{"top": t, "pool": p, "taps": k, "scale": s, "diff": ""} for t in tops for p, k in PLAIN_FRAMES
            for s in ("db", "dbfloor40", "pow0.3")]
    return out


def refine_grid():
    """The second pass: the best of the first, and the same band in finer bands, against four times as many
    negatives (the first pass allows one flagged query in 150, which one odd pair can decide)."""
    return [{"top": t, "pool": p, "taps": k, "scale": "db", "diff": "tf"} for t in ("8k", "16k", "16kfine")
            for p, k in ((1, 2), (1, 4), (2, 2), (2, 4), (4, 2))]


def cfg_name(c):
    return f"{c['top']}_pool{c['pool']}_taps{c['taps']}_{c['scale']}_{c['diff'] or 'plain'}"


def cfg_parts(c):
    nb, merge = TOPS[c["top"]]
    return (nb, merge, fp.Layout(lo_bin=FINE.lo_bin, band_bins=FINE.band_bins * merge, n_bands=nb // merge, pool=c["pool"]),
            fp.Settings(taps=c["taps"], scale=c["scale"], diff=c["diff"]))


def flag_threshold(maxima, rate=FLAG_RATE):
    """The lowest score (4 decimals, rounded up) at which `rate` or less of the queries are flagged, a query
    being flagged when its best pair scores at or above the threshold."""
    m = np.sort(np.asarray(maxima, dtype=np.float64))[::-1]
    k = int(np.floor(rate * len(m) + 1e-9))
    if k >= len(m):
        return 0.0
    return float(np.floor(m[k] * 1e4) + 1) / 1e4


_E = {}


def _explore_init(neg_n):
    eco, xc, pos = fp.Store(GATE / "eco_train_fine"), fp.Store(GATE / "xc_train_fine"), fp.Store(GATE / "pos_fine")
    rows = [r for r in read(GATE / "positives.csv") if r["half"] == "A"]
    eg = {r["recording_id"]: r["genus"] for r in eco_train()}
    xg = {r["recording_id"]: r["genus"] for r in xc_train()}
    rng = random.Random(SEED + 1)
    el, xl = eco.live(), xc.live()
    q = sorted(rng.sample(el, min(neg_n, len(el))), key=lambda i: (eg[eco.rows[i]["key"]], i))
    cand = fp.candidates([eg[eco.rows[i]["key"]] for i in q], eco.spectra(q),
                         [xg[xc.rows[i]["key"]] for i in xl], xc.spectra(xl), FINE)
    xl = np.asarray(xl)
    neg = {i: xl[c] for i, c in zip(q, cand)}
    order = sorted({int(i) for c in neg.values() for i in c}, key=lambda i: (xg[xc.rows[i]["key"]], i))
    _E.update(eco=eco, xc=xc, pos=pos, rows=rows, neg=neg, tasks=fp.blocks(neg, order))


def explore_one(c):
    nb, merge, layout, settings = cfg_parts(c)
    sc = fp.Scorer(layout, settings)
    eco, xc, pos = _E["eco"], _E["xc"], _E["pos"]

    def derive(store):
        return lambda i: fp.coarsen(store.power(i)[:, :nb], merge, c["pool"])

    out = {"cfg": c, "name": cfg_name(c), "frame_ms": 1e3 * layout.frame_s * c["taps"], "hop_ms": 1e3 * layout.frame_s,
           "band_hz": layout.band_hz, "bands": layout.n_bands,
           "pos": {e: [] for e in ENCODINGS}, "lag": {e: [] for e in ENCODINGS}}
    t0 = time.time()
    for r in _E["rows"]:
        ref = sc.prepare(derive(eco)(eco.at[r["recording_id"]]))
        for e in ENCODINGS:
            s, lag = sc.score(sc.prepare(derive(pos)(pos.at[enc_name(r["recording_id"], e)])), [ref])
            out["pos"][e].append(round(float(s[0]), 4))
            out["lag"][e].append(round(float(lag[0]) * layout.frame_s, 2))
    if c["pool"] > 1:       # the same copies cut half a stored frame later: the worst case for the lag grid
        half = c["pool"] // 2
        out["pos_half"] = {e: [] for e in ENCODINGS}
        for r in _E["rows"]:
            ref = sc.prepare(derive(eco)(eco.at[r["recording_id"]]))
            for e in ENCODINGS:
                p = pos.power(pos.at[enc_name(r["recording_id"], e)])[half:, :nb]
                s, _ = sc.score(sc.prepare(fp.coarsen(p, merge, c["pool"])), [ref])
                out["pos_half"][e].append(round(float(s[0]), 4))
    out["pos_s"] = time.time() - t0
    t0, best = time.time(), {q: 0.0 for q in _E["neg"]}
    for task in _E["tasks"]:
        for q, _, s, _ in fp.score_task(sc, derive(eco), derive(xc), task, -2.0):
            if best[q] < s < COPY_SCORE:
                best[q] = s
    out.update(neg_max=[round(v, 4) for v in best.values()], neg_pairs=sum(len(v) for v in _E["neg"].values()),
               neg_s=time.time() - t0)
    return out


def summarise(o):
    thr = flag_threshold(o["neg_max"])
    rec = {e: float(np.mean(np.asarray(o["pos"][e]) >= thr)) for e in ENCODINGS}
    worst = min(rec, key=rec.get)
    return {"name": o["name"], "frame_ms": round(o["frame_ms"], 1), "hop_ms": round(o["hop_ms"], 1), "thr": thr,
            "min_recall": rec[worst], "worst": worst, "recall": rec,
            "margin": float(np.percentile(o["pos"][worst], 5) - thr),
            "pos_p5": {e: float(np.percentile(o["pos"][e], 5)) for e in ENCODINGS},
            "half_recall": min(float(np.mean(np.asarray(v) >= thr)) for v in o["pos_half"].values()) if "pos_half" in o else None,
            "half_p5": min(float(np.percentile(v, 5)) for v in o["pos_half"].values()) if "pos_half" in o else None,
            "neg_top": sorted(o["neg_max"], reverse=True)[:6]}


def explore(workers, cfgs, neg_n, out_name):
    """Half A and a sample of negatives, for every setting not already in the output file."""
    path = GATE / out_name
    done = {json.loads(x)["name"] for x in path.read_text().splitlines()} if path.exists() else set()
    todo = [c for c in cfgs if cfg_name(c) not in done]
    print(f"{len(cfgs)} settings, {len(todo)} to run", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=_explore_init, initargs=(neg_n,)) as pool, open(path, "a") as f:
        for i, o in enumerate(pool.imap_unordered(explore_one, todo), 1):
            f.write(json.dumps(o) + "\n")
            f.flush()
            s = summarise(o)
            print(f"{i}/{len(todo)} {time.time() - t0:.0f}s {s['name']}: thr {s['thr']:.3f} min recall {s['min_recall']:.3f} "
                  f"({s['worst']}) margin {s['margin']:+.3f} [{o['pos_s']:.0f}s pos, {o['neg_s']:.0f}s neg, {o['neg_pairs']} pairs]",
                  flush=True)


def explore_table(out_name="explore.jsonl", top=25):
    rows = [summarise(json.loads(x)) for x in (GATE / out_name).read_text().splitlines()]
    rows.sort(key=lambda s: (-s["min_recall"], -s["margin"]))
    for s in rows[:top]:
        print(f"{s['name']:34s} frame {s['frame_ms']:6.1f} hop {s['hop_ms']:5.1f} thr {s['thr']:.3f} min {s['min_recall']:.3f} "
              f"margin {s['margin']:+.3f} " + " ".join(f"{e.split('_')[0]} {s['recall'][e]:.3f}" for e in ENCODINGS)
              + (f" | half-frame later: min recall {s['half_recall']:.3f} p5 {s['half_p5']:.2f}" if s["half_recall"] is not None else "")
              + f" | p5 {min(s['pos_p5'].values()):.2f} neg top {s['neg_top'][:4]}")
    return rows


# ---------- final: threshold, recall on half B, the json ----------

HALVINGS = 6
POS_Q = (0, 1, 2, 5, 10, 25, 50, 75, 90, 100)
NEG_Q = (50, 75, 90, 95, 97.5, 99, 99.5, 99.75, 99.9, 100)
ECO_SHARDS = (str(ECO / "spectrograms"), str(ECO / "clips.csv"))
XC_SHARDS = (str(HERE / "spectrograms"), str(HERE / "clips.csv"))


def quantiles(values, qs):
    v = np.asarray(values, dtype=np.float64)
    return {str(q): round(float(np.percentile(v, q)), 4) for q in qs} if len(v) else {}


def person(name):
    return " ".join(name.lower().split())


def negatives(workers):
    """Every ECO-train recording against its candidates in fold-1 train: (best score per query with the
    pair, found copies, same-session pairs, all pair scores, counts, seconds)."""
    eco_rows, xc_rows = {r["recording_id"]: r for r in eco_train()}, {r["recording_id"]: r for r in xc_train()}
    t0 = time.time()
    rows = fp.score_sets(fp.FP_ROOT / "eco_train", fp.FP_ROOT / "xc_train", {k: r["genus"] for k, r in eco_rows.items()},
                         {k: r["genus"] for k, r in xc_rows.items()}, threshold=-2.0, workers=workers)
    seconds = time.time() - t0

    def pair(q, r, s, lag):
        a, b = eco_rows[q], xc_rows[r]
        return {"eco": q, "xc": r, "score": round(s, 4), "lag_s": round(lag, 2), "species": [a["species"], b["species"]],
                "recordist": [a["recordist"], b["recordist"]], "date": [a["date"], b["date"]]}

    best, copies, sessions, scores = {q: (0.0, None) for q in fp.Store(fp.FP_ROOT / "eco_train").keys}, [], [], []
    for q, r, s, lag, _ in rows:
        a, b = eco_rows[q], xc_rows[r]
        if s >= COPY_SCORE:
            copies.append(pair(q, r, s, lag))
        elif person(a["recordist"]) == person(b["recordist"]) and a["date"] == b["date"]:
            sessions.append(pair(q, r, s, lag))
        else:
            scores.append(s)
            if s > best[q][0]:
                best[q] = (s, pair(q, r, s, lag))
    return best, copies, sessions, scores, len(rows), seconds


def positives():
    """Each re-encoded copy as a new file: is its original among its candidates (ECO-train and fold-1 train
    together, under the copy's stated genus), and what does the pair score."""
    eco, xc, pos = fp.Store(fp.FP_ROOT / "eco_train"), fp.Store(fp.FP_ROOT / "xc_train"), fp.Store(GATE / "pos")
    eg = {r["recording_id"]: r["genus"] for r in eco_train()}
    xg = {r["recording_id"]: r["genus"] for r in xc_train()}
    el, xl = eco.live(), xc.live()
    r_keys = [eco.rows[i]["key"] for i in el] + [xc.rows[i]["key"] for i in xl]
    r_genus = [eg[k] for k in r_keys[:len(el)]] + [xg[k] for k in r_keys[len(el):]]
    r_spectra = eco.spectra(el) + xc.spectra(xl)
    at = {k: i for i, k in enumerate(r_keys[:len(el)])}
    rows = read(GATE / "positives.csv")
    items = [(r, e) for r in rows for e in ENCODINGS]
    q_rows = [pos.at[enc_name(r["recording_id"], e)] for r, e in items]
    cand = fp.candidates([r["planted_genus"] or r["genus"] for r, _ in items], pos.spectra(q_rows), r_genus, r_spectra)
    sc, out = fp.Scorer(), []
    for (r, e), qi, c in zip(items, q_rows, cand):
        s, lag = sc.score(sc.prepare(pos.power(qi)), [sc.prepare(eco.power(eco.at[r["recording_id"]]))])
        trim = float(e.split("trim")[1]) if "trim" in e else 0.0
        out.append({"recording_id": r["recording_id"], "half": r["half"], "encoding": e, "planted": bool(r["planted_genus"]),
                    "in_candidates": bool(at[r["recording_id"]] in c), "candidates": int(len(c)),
                    "score": round(float(s[0]), 4), "lag_error_s": round(abs(float(lag[0]) * fp.LAYOUT.frame_s - trim), 3)})
    return out


def recall_at(pos_rows, thr):
    """Per encoding: share of copies that are among the candidates and score at or above thr."""
    out = {}
    for e in ENCODINGS:
        mine = [p for p in pos_rows if p["encoding"] == e]
        out[e] = round(sum(p["in_candidates"] and p["score"] >= thr for p in mine) / len(mine), 4)
    return out


def level(r):
    if r >= 0.99:
        return "r of 0.99 or more: the screen runs as designed"
    m = int(np.floor(r / (1 - r) - 1 + 1e-9))
    return (f"r under 0.99: the screen runs at the measured recall while confirmed copies M stay at {m} or fewer "
            f"(E = (M + 1)(1 - r) / r of 1 or less); above that, rule (c) widens to every held recording")


def final(workers):
    t0 = time.time()
    speed = {}
    for name, ids, shards in (("eco_train", LISTS / "eco_train.txt", ECO_SHARDS), ("xc_train", LISTS / "xc_train.txt", XC_SHARDS)):
        t = time.time()
        c = fp.build(fp.Store(fp.FP_ROOT / name), fp.shard_jobs(fp._lines(ids)), shards, workers)
        if c["ok"]:
            speed[f"{name}_shard_recordings_per_s"] = round(c["ok"] / (time.time() - t), 1)
    t = time.time()
    c = fp.build(fp.Store(GATE / "pos"), fp.audio_jobs(sorted(str(p) for p in ENC.iterdir() if "__" in p.name
                                                              and not p.name.startswith("tmp_"))), None, workers)
    if c["ok"]:
        speed["audio_files_per_s"] = round(c["ok"] / (time.time() - t), 1)
    best, copies, sessions, scores, n_pairs, neg_s = negatives(workers)
    speed.update(pairs_per_s=round(n_pairs / neg_s), workers=workers)
    maxima = [v[0] for v in best.values()]
    thr = flag_threshold(maxima)
    pos_rows = positives()
    half = {h: [p for p in pos_rows if p["half"] == h] for h in "AB"}
    recall = recall_at(half["B"], thr)
    r = min(recall.values())
    steps = []
    for i in range(HALVINGS):
        rate = FLAG_RATE / 2 ** i
        t_i = flag_threshold(maxima, rate)
        rec = recall_at(half["B"], t_i)
        steps.append({"flag_rate_allowed": rate, "threshold": t_i, "flagged": int(sum(m >= t_i for m in maxima)),
                      "flag_rate": round(sum(m >= t_i for m in maxima) / len(maxima), 5), "recall": rec, "r": min(rec.values())})

    def detail(rows):
        out = {}
        for e in ENCODINGS:
            mine = [p for p in rows if p["encoding"] == e]
            plain, planted = [p for p in mine if not p["planted"]], [p for p in mine if p["planted"]]
            out[e] = {"n": len(mine), "recalled": sum(p["in_candidates"] and p["score"] >= thr for p in mine),
                      "score_at_or_above_threshold": sum(p["score"] >= thr for p in mine),
                      "own_genus": {"n": len(plain), "recalled": sum(p["in_candidates"] and p["score"] >= thr for p in plain)},
                      "planted_genus": {"n": len(planted), "in_candidates": sum(p["in_candidates"] for p in planted),
                                        "recalled": sum(p["in_candidates"] and p["score"] >= thr for p in planted)},
                      "max_lag_error_s": max(p["lag_error_s"] for p in mine if p["score"] >= thr),
                      "score_quantiles": quantiles([p["score"] for p in mine], POS_Q),
                      "scores_sorted": sorted(p["score"] for p in mine),
                      "missed": [{k: p[k] for k in ("recording_id", "planted", "in_candidates", "score")}
                                 for p in mine if not (p["in_candidates"] and p["score"] >= thr)]}
        return out

    flagged = sorted((v[1] for v in best.values() if v[0] >= thr), key=lambda p: -p["score"])
    result = {
        "what": "gate of data/fingerprint.py, measured by data/fingerprint_gate.py final",
        "seed": SEED, "layout": fp.asdict(fp.LAYOUT), "settings": fp.asdict(fp.SETTINGS),
        "band_hz": [round(x) for x in fp.LAYOUT.band_hz], "hop_ms": round(1e3 * fp.LAYOUT.frame_s, 2),
        "frame_ms": round(1e3 * fp.LAYOUT.frame_s * fp.SETTINGS.taps, 2),
        "threshold": thr, "flag_rate": steps[0]["flag_rate"], "r": r, "recall": recall, "level": level(r),
        "positives": {"recordings": len(pos_rows) // len(ENCODINGS), "encodings": {e: " ".join(a) for e, (a, _) in ENCODINGS.items()},
                      "half_B": detail(half["B"]), "half_A_used_to_choose": {"recall": recall_at(half["A"], thr), "detail": detail(half["A"])}},
        "negatives": {"queries": len(maxima), "references": len(fp.Store(fp.FP_ROOT / "xc_train").live()), "pairs": n_pairs,
                      "found_copies_at_0.99_or_more": copies, "same_session_pairs_left_out": sessions,
                      "flagged_at_threshold": flagged,
                      "best_per_query_quantiles": quantiles(maxima, NEG_Q),
                      "best_per_query_top_100": sorted((round(m, 4) for m in maxima), reverse=True)[:100],
                      "pair_quantiles": quantiles(scores, NEG_Q)},
        "halving_rule": steps, "speed": speed,
    }
    old = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    for k in ("choice", "stores", "natural_positives", "screen_size"):      # written by other commands
        if k in old:
            result[k] = old[k]
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"threshold {thr}, flag rate {steps[0]['flag_rate']:.4f}, recall {recall}, r {r}; {len(copies)} found copies; "
          f"{time.time() - t0:.0f} s -> {RESULT}")
    if thr != fp.THRESHOLD:
        print(f"NOTE: fingerprint.THRESHOLD is {fp.THRESHOLD}; set it to {thr}")


def choice():
    """Put the half-A record into the json: the rule, the best settings of each kind, and what was chosen."""
    first = [summarise(json.loads(x)) for x in (GATE / "explore.jsonl").read_text().splitlines()]
    second = [summarise(json.loads(x)) for x in (GATE / "explore_refine.jsonl").read_text().splitlines()]

    def best(rows, kind, n):
        rows = sorted((r for r in rows if r["name"].endswith(kind)), key=lambda r: (-r["min_recall"], -r["margin"]))[:n]
        return [{"setting": r["name"], "frame_ms": r["frame_ms"], "hop_ms": r["hop_ms"], "threshold": r["thr"],
                 "min_recall": round(r["min_recall"], 4), "margin": round(r["margin"], 3),
                 "recall": {e: round(v, 4) for e, v in r["recall"].items()},
                 "min_recall_half_frame_later": r["half_recall"]} for r in rows]

    out = {
        "rule": "on half A only: highest lowest-per-encoding recall at the threshold that flags 1% of a sample of "
                "ECO-train queries; then the widest margin (5th percentile of the worst encoding minus the threshold)",
        "note": "the two best of the second pass differ by 0.002 in margin; the one with the 23 ms hop was taken, which "
                "halves the store and cuts the scoring work by about four tenths, after checking it with every copy cut half a hop later",
        "setting_names": "top of band _ stored frames pooled (x 11.6 ms = hop) _ frames per fingerprint frame _ energy scale "
                         "_ kind (tf: sign of time and band differences; t: time only; plain: energy minus band median)",
        "first_pass": {"negative_queries": N_NEG_EXPLORE, "settings_tried": len(first), "best_tf": best(first, "_tf", 8),
                       "best_t": best(first, "_t", 3), "best_plain": best(first, "_plain", 5)},
        "second_pass": {"negative_queries": 4 * N_NEG_EXPLORE, "settings_tried": len(second), "all": best(second, "_tf", 99)},
        "chosen": {"layout": fp.asdict(fp.LAYOUT), "settings": fp.asdict(fp.SETTINGS)},
    }
    result = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    result["choice"] = out
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(out["second_pass"]["all"][:4], indent=1))


# ---------- after the gate: what is stored, a natural check, the size of the real screen ----------

NEW = {"inat": HERE / ".cache" / "inat", "bioacoustica": HERE / ".cache" / "bioacoustica"}   # read only


def stores():
    """What each stored set holds, and whether ECO-test audio gives the fingerprint of its ECO shard."""
    out = {}
    need = fp.min_frames() + 2 * fp.SETTINGS.taps - 1
    for meta in sorted(fp.FP_ROOT.glob("*/meta.json")):
        s = fp.Store(meta.parent)
        if s.layout != fp.LAYOUT:
            continue
        live = s.live()
        blank = sum(not np.any(fp.fingerprint(s.power(i))) for i in live)
        log = [json.loads(x) for x in (meta.parent / "build.log").read_text().splitlines()] if (meta.parent / "build.log").exists() else []
        big = max(log, key=lambda x: x["added"]["ok"], default=None)
        out[meta.parent.name] = {
            "recordings": len(s.at), "with_a_fingerprint": len(live) - blank,
            "no_whole_5s_window": sum(s.rows[i]["note"] == "too_short" for i in s.at.values()),
            "failed_to_decode": sum(s.rows[i]["note"] not in ("", "too_short") for i in s.at.values()),
            "silent_in_the_band": blank,
            "too_short_to_score": sum(int(s.rows[i]["frames"]) < need for i in live),
            "megabytes": round((meta.parent / "power.f32").stat().st_size / 1e6),
            "per_second_when_built": round(sum(big["added"].values()) / big["seconds"], 1) if big and big["seconds"] else None,
            "built_from": big["kind"] if big else None, "workers": big["workers"] if big else None}
    test = fp.Store(fp.FP_ROOT / "eco_test")
    ids = {r["file_name"]: r["recording_id"] for r in read(ECO / "records.csv") if r["eco_part"] == "test"}
    shards = fp.Shards(*ECO_SHARDS)
    same = other = 0
    for i in test.live():
        ok = np.array_equal(test.power(i), shards.power(ids[test.rows[i]["key"]], fp.LAYOUT))
        same, other = same + ok, other + (not ok)
    return {"sets": out, "eco_test_audio_against_its_shards": {"identical": int(same), "different": int(other)}}


def natural(workers):
    """The downloaded BioAcoustica tapes of a recordist who is also in training, against training: the
    same tape uploaded twice should match, nothing else should."""
    listing = {r["recording_id"]: r for r in read(NEW["bioacoustica"] / "listing.csv")}
    q = fp.Store(fp.FP_ROOT / "new_bioacoustica")
    rows = [i for i in q.live() if "ingrisch" in listing.get(q.rows[i]["key"].rsplit(".", 1)[0], {}).get("recordist", "").lower()
            and listing[q.rows[i]["key"].rsplit(".", 1)[0]]["status"] == "pending"]
    genus = [listing[q.rows[i]["key"].rsplit(".", 1)[0]]["genus"] for i in rows]
    spectra, matches, n_pairs = q.spectra(rows), [], 0
    for name, meta in (("xc_train", xc_train()), ("eco_train", eco_train())):
        r = fp.Store(fp.FP_ROOT / name)
        info = {m["recording_id"]: m for m in meta}
        rl = np.asarray(r.live(), dtype=np.int64)
        cand = fp.candidates(genus, spectra, [info[r.rows[i]["key"]]["genus"] for i in rl], r.spectra(rl))
        n_pairs += sum(len(c) for c in cand)
        for qk, rk, s, lag, _ in fp.score_sets(q.path, r.path, pairs={qi: rl[c] for qi, c in zip(rows, cand)},
                                              r_genus={k: m["genus"] for k, m in info.items()}, workers=workers):
            a, b = listing[qk.rsplit(".", 1)[0]], info[rk]
            matches.append({"tape": qk, "train": rk, "score": round(s, 4), "lag_s": round(lag, 2),
                            "species": [a["species_mapped"] or a["species_source"], b["species"]],
                            "recordist": [a["recordist"], b["recordist"]], "date": [a["date"], b["date"]]})
    matches.sort(key=lambda m: -m["score"])
    return {"tapes": len(rows), "pairs_scored": n_pairs, "threshold": fp.THRESHOLD,
            "tapes_with_a_match": len({m["tape"] for m in matches}),
            "matches_with_the_same_recordist": sum("ingrisch" in m["recordist"][1].lower() for m in matches),
            "matches": matches}


def screen_size(pairs_per_s):
    """How many pairs the real screen scores, from the listings' genus counts alone (nothing is scored).
    Held genus counts are taken as training's, scaled to the held set's size, so no held label is read."""
    new = {}
    for name, root in NEW.items():
        for r in read(root / "listing.csv"):
            if r["status"] == "pending":
                new[r["genus"]] = new.get(r["genus"], 0) + 1
    for r in read(RESULT.parent / "xc_subset.csv"):
        g = r["species"].split()[0]
        new[g] = new.get(g, 0) + 1
    count = lambda rows: {g: sum(r["genus"] == g for r in rows) for g in {r["genus"] for r in rows}}
    xc, eco = count(xc_train()), count(eco_train())
    n_held_xc, n_eco_test = len(fp.Store(fp.FP_ROOT / "held_xc").live()), len(fp.Store(fp.FP_ROOT / "eco_test").live())
    n_new = sum(new.values())
    train = sum(n * (xc.get(g, 0) + eco.get(g, 0)) for g, n in new.items()) + 2 * fp.NEAREST * n_new
    held = sum(n * (xc.get(g, 0) * n_held_xc / sum(xc.values()) + eco.get(g, 0) * n_eco_test / sum(eco.values()))
               for g, n in new.items()) + 2 * fp.NEAREST * n_new
    return {"new_files_listed": n_new, "pairs_against_training": round(train), "pairs_against_held_estimate": round(held),
            "pairs_per_s_measured": pairs_per_s}


def record(workers):
    result = json.loads(RESULT.read_text())
    result["stores"] = stores()
    if (fp.FP_ROOT / "new_bioacoustica").exists():
        result["natural_positives"] = natural(workers)
    result["screen_size"] = screen_size(result["speed"]["pairs_per_s"])
    RESULT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("stores", "screen_size")}, indent=1))
    if "natural_positives" in result:
        print(json.dumps({k: v for k, v in result["natural_positives"].items() if k != "matches"}), result["natural_positives"]["matches"][:10])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["sample", "lists", "encode", "fine", "explore", "choice", "final", "record", "clean"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refine", action="store_true", help="explore: the second pass (refine_grid, 600 negatives)")
    ap.add_argument("--table", action="store_true", help="explore: print the table from saved results only")
    a = ap.parse_args(argv)
    workers = max(1, min(a.workers, 4))
    if a.cmd == "sample":
        sample()
    elif a.cmd == "encode":
        encode(workers)
    elif a.cmd == "fine":
        fine(workers)
    elif a.cmd == "explore":
        name = "explore_refine.jsonl" if a.refine else "explore.jsonl"
        if not a.table:
            explore(workers, refine_grid() if a.refine else grid(), 4 * N_NEG_EXPLORE if a.refine else N_NEG_EXPLORE, name)
        explore_table(name)
    elif a.cmd == "choice":
        choice()
    elif a.cmd == "record":
        record(workers)
    elif a.cmd == "lists":
        lists()
    elif a.cmd == "final":
        final(workers)
    elif a.cmd == "clean":
        for p in (ENC, GATE / "pos", GATE / "pos_fine", GATE / "eco_train_fine", GATE / "xc_train_fine"):
            shutil.rmtree(p, ignore_errors=True)
            print("removed", p)


if __name__ == "__main__":
    main()
