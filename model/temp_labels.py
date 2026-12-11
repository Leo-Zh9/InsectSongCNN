"""Temperature labels, within-species temperature balance and the T4 true-species read: description of
development data (fold-1 train and val). Nothing here selects a network, pass, threshold or setting, trains
anything or reads a locked test label.

    uv run --offline python -m model.temp_labels predict     # CPU inference: tm_T0 and tm_T4, T and T with true species
    uv run --offline python -m model.temp_labels read        # every table; writes experiments/temp_labels/

Part 1, labels. The label is xeno-canto's recordist-typed air temperature. Remark rules (regular expressions
below) sort every recording into a tier, highest letter wins:
  D  not a measurement: "temperature unknown", an estimate ("temp. wsch.", "approximately 22 degrees"), a bound
     or drifting value (">25°C", "T=20 dropping to 15C"), a weather-report line ("Weather: 14° C, wind ...").
  C  the label does not describe what the insect experienced: a heat source on the animal (bulb or lamp for heat,
     "na opwarmen"), cooling ("ijsblok"), or a held animal in stated sun.
  B  unusual condition, the label still describes the air around the insect: held in a cage, box or room, a
     lamp set-up with the lamp stated absent or remote, a "capt" tag in the recordist's file name, reared from
     nymphs.
  A  no caveat stated (the method is not stated either; A is "nothing said", not "verified").
The three earlier counts (lamp 402, caged 81, "Temperature unknown" 44; experiments/song_features/README.md) are
reproduced by LEGACY. Other signals: rounding class, one value over a session, same place and hour pairs
(model/song_features.py's rule), values far from other recordists' labels of the same month, latitude band and
day part, one value over a recordist's whole output. Evidence: v3_s0's and T0's val error by val-side class;
for train-side tiers the leave-own-recordist-out species-mean residual; the cost of each exclusion rule per
species.

Part 2, sampling. Per species: the fold-1 train temperature histogram in 2 °C bins, and what a within-species
temperature-balanced draw would do (the species' share of draws unchanged; a bin with probability proportional
to (its recordings) ** power, power 0 = balanced, 0.5 = tempered, 1 = today's recording-uniform draw; a
recording uniformly inside its bin).

Part 3, T4. Per-recording temperature of tm_T0, tm_T4 (from predict) and v3_s0 with the true species fed in:
where T4 with the true species beats T0 with the true species, and temperature error by naming confidence.

Rules shared with model/per_species_temp.py: recordist = person with every Poveda name as one; ranges from
N_BOOT recordist draws, paired; every read with and without Poveda. A finding needs a range excluding zero,
the same sign without Poveda and the same sign in a second network or seed; anything else is description.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from model import baselines, metrics
from model import per_species_temp as pt
from model import score_flagship as sf
from model.train_flagship import POVEDA, recordist

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / ".cache" / "analysis" / "temp_labels"
OUT = ROOT / "experiments" / "temp_labels"
FLAGSHIP = ROOT / "data" / ".cache" / "flagship"
V3_VAL = ROOT / "data" / ".cache" / "analysis" / "temp" / "v3_s0_val.npz"
SONG_EVAL = sf.CACHE / "song_eval.json"
SONG_FEATURES = sf.CACHE / "song_features.npz"
SCREEN_T4 = ROOT / "experiments" / "train_method" / "screen_T4.json"
RUNS = {"T0": ("tm_T0", "p17"), "T4": ("tm_T4", "p07")}       # run folder, final pass
N_BOOT = metrics.N_BOOT

# ---------- remark rules ----------

# the earlier counts (experiments/song_features/README.md section 4), on fold-1 train
LEGACY = {"lamp": re.compile(r"lamp|bulb", re.I), "caged": re.compile(r"cage", re.I),
          "unknown": re.compile(r"temperature unknown", re.I)}
LEGACY_COUNTS = {"lamp": 402, "caged": 81, "unknown": 44}

NUM = r"\d+(?:[.,]\d+)?"
FILE = r"original file ?name: [^,;]*"
SIGNALS = {k: re.compile(v, re.I) for k, v in {
    # D: not a measurement
    "unknown": r"temperature unknown",
    "estimated": rf"temp\.?\s*wsch|(?:approximately|approx\.?|about|around|circa|ca\.?|~)\s*{NUM}\s*(?:°|º|degrees)",
    "bound": rf"(?<![-\d])[<>]\s*{NUM}\s*°|T\s*=\s*{NUM} dropping",
    "weather_report": rf"weather:\s*{NUM}\s*°",
    # C: a heat or cold source on the animal
    "heat_word": r"bulb for heat|opwarmen|warmer door lamp",
    "lamp": r"lamp",
    "lamp_absent": r"(?:z\.\s?|zonder |geen |niet onder )lamp|bulb but sitting remote",
    "cooled": r"ijsblok",
    # B: held or indoors
    "held": r"\bcages?\b|kooi|\bbak(?:je)?\b|\bcup\b|plywood box|studio|lab room|huiskamer|at home",
    "capt_tag": FILE + r"capt",
    "reared": r"collected as nym|instar|moulted",
    # light
    "sun_word": FILE + r"-ds\d|light: sunshine|in the sun\b|\bsunny\b|\bzon\b",
    "sun_absent": r"geen zon|sunny but in shadow",
    "shade": FILE + r"-do\d|shade|shadow|schaduw|schatten|geen direct licht",
    # method stated
    "method": r"thermom|temperature taken with|temp\.?\s*op \d",
}.items()}
TEXT_TEMP = re.compile(rf"({NUM})\s*(?:°|º|degrees)")
FILE_TEMP = re.compile(r"original file ?name: [^,;]*?-(?:ds|do|n|d|c)(\d{1,2})(?:\\?_|-)", re.I)
TIER_OF = (("D", ("unknown", "estimated", "bound", "weather_report")),
           ("C", ("heat", "cooled", "held_in_sun")),
           ("B", ("held", "capt_tag", "reared", "lamp_absent")))
TIERS = ("A", "B", "C", "D")


def signals(remarks):
    """The set of signal names a remark text raises (see SIGNALS). heat: a heat word, or a lamp not stated
    absent or remote; sun: a sun word not negated; held_in_sun: sun with held or capt_tag."""
    s = remarks or ""
    hit = {k for k, rx in SIGNALS.items() if rx.search(s)}
    out = hit - {"heat_word", "lamp", "sun_word", "sun_absent"}
    if "heat_word" in hit or ("lamp" in hit and "lamp_absent" not in hit):
        out.add("heat")
    if "sun_word" in hit and "sun_absent" not in hit:
        out.add("sun")
        if out & {"held", "capt_tag"}:
            out.add("held_in_sun")
    return out


def tier(sig):
    """A to D from a signal set; the highest letter wins."""
    for t, names in TIER_OF:
        if sig & set(names):
            return t
    return "A"


def text_temperatures(remarks):
    """Temperatures the recordist wrote in the remark text or encoded in the file name (Barataud's -n25_ code)."""
    s = remarks or ""
    return [float(v.replace(",", ".")) for v in TEXT_TEMP.findall(s)] + [float(v) for v in FILE_TEMP.findall(s)]


def text_agrees(remarks, y, tol=0.05):
    """True / False when the text carries a temperature that does / does not equal the field; None without one."""
    t = text_temperatures(remarks)
    return None if not t else any(abs(v - y) <= tol for v in t)


# ---------- other label signals ----------

def rounding_class(y):
    """multiple of 5, other whole degree, half degree, or other decimal."""
    y = float(y)
    if y == round(y):
        return "mult5" if y % 5 == 0 else "whole"
    return "half" if y * 2 == round(y * 2) else "decimal"


def hour(t):
    """Clock time as hours (model/song_features.py's rule)."""
    m = re.match(r"(\d{1,2})[:h.](\d{2})", t or "")
    return int(m.group(1)) + int(m.group(2)) / 60 if m else None


SESSION_MIN_N, SESSION_MIN_HOURS = 3, 3.0


def sessions(rows):
    """recordist plus date -> row indices (rows without a date drop out)."""
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r["date"]:
            by[(r["unit"], r["date"])].append(i)
    return by


def session_flags(rows):
    """Per row: 'one_value' if its session (SESSION_MIN_N or more recordings) holds a single label, 'varied' if
    it holds several, None for smaller sessions; and whether the session's clock times span SESSION_MIN_HOURS."""
    kind, long_ = [None] * len(rows), [False] * len(rows)
    for idx in sessions(rows).values():
        if len(idx) < SESSION_MIN_N:
            continue
        k = "one_value" if len({rows[i]["y"] for i in idx}) == 1 else "varied"
        hrs = [rows[i]["hour"] for i in idx if rows[i]["hour"] is not None]
        span = (max(hrs) - min(hrs)) >= SESSION_MIN_HOURS if len(hrs) >= 2 else False
        for i in idx:
            kind[i], long_[i] = k, span
    return kind, long_


def same_hour_pairs(rows):
    """Pairs of one person at one date and place (coordinates to 0.01 degree) within 1 h, as
    model/song_features.label_audit: [(i, j, |label difference|)]."""
    near = defaultdict(list)
    for i, r in enumerate(rows):
        if r["date"] and r["time"] and r["lat"] is not None and r["lon"] is not None:
            near[(r["person"], r["date"], round(r["lat"], 2), round(r["lon"], 2))].append(i)
    out = []
    for v in near.values():
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                ta, tb = rows[v[a]]["hour"], rows[v[b]]["hour"]
                if ta is not None and tb is not None and abs(ta - tb) <= 1.0:
                    out.append((v[a], v[b], abs(rows[v[a]]["y"] - rows[v[b]]["y"])))
    return out


ABS_LIMITS = (5.0, 40.0)                 # a label under 5 or over 40 °C is listed as extreme
CELL_MIN_N, CELL_MIN_RECORDISTS = 30, 3  # reference cell: other recordists' labels (fetch_records.MIN_RECORDISTS)
CELL_MIN_GAP, CELL_MADS = 10.0, 3.0      # far = both 10 °C and 3 robust SDs from the cell median
LAT_BAND, DAY_HOURS = 5.0, (8.0, 20.0)


def cell_key(r):
    """Month (shifted six months south of the equator), latitude band and day part; None without month or
    latitude. A missing clock time is its own day part."""
    if not r["month"] or r["lat"] is None:
        return None
    m = int(r["month"])
    if r["lat"] < 0:
        m = (m + 5) % 12 + 1
    part = "unknown" if r["hour"] is None else "day" if DAY_HOURS[0] <= r["hour"] < DAY_HOURS[1] else "night"
    return m, int(np.floor(r["lat"] / LAT_BAND)), part


def plausibility(rows, ref=None):
    """Per row: (extreme, far, signed gap to the cell median or None). The cell's reference is the labels of
    OTHER recordists in ref (default: rows) in the same cell_key; a cell with fewer than CELL_MIN_N such labels
    or CELL_MIN_RECORDISTS recordists gives no far flag."""
    ref = rows if ref is None else ref
    by = defaultdict(list)
    for r in ref:
        k = cell_key(r)
        if k is not None:
            by[k].append((r["unit"], r["y"]))
    out = []
    for r in rows:
        extreme = r["y"] < ABS_LIMITS[0] or r["y"] > ABS_LIMITS[1]
        k = cell_key(r)
        other = [(u, y) for u, y in by.get(k, ()) if u != r["unit"]]
        if k is None or len(other) < CELL_MIN_N or len({u for u, _ in other}) < CELL_MIN_RECORDISTS:
            out.append((extreme, False, None))
            continue
        ys = np.array([y for _, y in other])
        med = float(np.median(ys))
        sd = 1.4826 * float(np.median(np.abs(ys - med)))
        gap = r["y"] - med
        out.append((extreme, abs(gap) >= max(CELL_MIN_GAP, CELL_MADS * sd), gap))
    return out


LORO_MIN = 3


def loro_residual(y, species, units, min_other=LORO_MIN):
    """Label minus the species' train mean computed without the recording's own recordist; NaN when fewer than
    min_other recordings of the species come from other recordists."""
    y = np.asarray(y, float)
    tot, cnt, own, own_n = defaultdict(float), defaultdict(int), defaultdict(float), defaultdict(int)
    for v, s, u in zip(y, species, units):
        tot[s] += v
        cnt[s] += 1
        own[(s, u)] += v
        own_n[(s, u)] += 1
    out = np.full(len(y), np.nan)
    for i, (v, s, u) in enumerate(zip(y, species, units)):
        n = cnt[s] - own_n[(s, u)]
        if n >= min_other:
            out[i] = v - (tot[s] - own[(s, u)]) / n
    return out


# ---------- sampling ----------

BIN_C = 2.0


def temp_bin(y, width=BIN_C):
    """Lower edge of the bin holding y: [0, 2), [2, 4), ..."""
    return float(np.floor(float(y) / width) * width)


def bin_weights(bins, power):
    """Within one species: the probability of each recording when a bin is drawn with probability proportional
    to (its recordings) ** power and a recording uniformly inside it. power 1 is the uniform draw."""
    bins = np.asarray(bins)
    _, inv, n = np.unique(bins, return_inverse=True, return_counts=True)
    w = n.astype(float) ** power
    return (w / w.sum())[inv] / n[inv]


def ess(p):
    """Kish effective sample size of a draw distribution."""
    p = np.asarray(p, float)
    return float(p.sum() ** 2 / (p ** 2).sum())


SCHEMES = {"uniform": 1.0, "tempered": 0.5, "balanced": 0.0}


def species_sampling(y, units, sess):
    """One species' train rows -> histogram, concentration and what each scheme does."""
    y = np.asarray(y, float)
    b = np.array([temp_bin(v) for v in y])
    keys, inv, n = np.unique(b, return_inverse=True, return_counts=True)
    top_rec, top_sess = [], []
    for j in range(len(keys)):
        m = inv == j
        top_rec.append(max(Counter(np.asarray(units)[m].tolist()).values()) / m.sum())
        top_sess.append(max(Counter([sess[i] for i in np.flatnonzero(m)]).values()) / m.sum())
    top_rec, top_sess = np.array(top_rec), np.array(top_sess)
    row = {"n": len(y), "recordists": len(set(units)), "min": float(y.min()), "max": float(y.max()),
           "range": round(float(y.max() - y.min()), 2), "median": float(np.median(y)),
           "bins": {f"{k:g}": int(c) for k, c in zip(keys, n)}, "occupied_bins": len(keys),
           "modal_bin": float(keys[np.argmax(n)]), "modal_share": float(n.max() / len(y)),
           "bins_one_recording": int((n == 1).sum()), "bins_one_recordist": int((top_rec == 1).sum()),
           "bins_one_session": int((top_sess == 1).sum()),
           "mean_top_recordist_share": float(top_rec.mean()), "mean_top_session_share": float(top_sess.mean())}
    for name, power in SCHEMES.items():
        p = bin_weights(b, power)
        row[name] = {"ess": ess(p), "ess_ratio": ess(p) / len(y), "max_ratio": float(p.max() * len(y)),
                     "mass_one_recordist_bins": float(p[(top_rec == 1)[inv]].sum()),
                     "mass_one_session_bins": float(p[(top_sess == 1)[inv]].sum()),
                     "mass_one_recording_bins": float(p[(n == 1)[inv]].sum())}
    return row


# ---------- val contrasts ----------

def paired_within(v, a, b, labels):
    """Mean over the labels holding rows of both classes of (mean of v in a) - (mean of v in b)."""
    v, a, b = np.asarray(v, float), np.asarray(a, bool), np.asarray(b, bool)
    _, inv = np.unique(np.asarray(labels), return_inverse=True)
    na, nb = np.bincount(inv, a), np.bincount(inv, b)
    ok = (na > 0) & (nb > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.bincount(inv, v * a)[ok] / na[ok] - np.bincount(inv, v * b)[ok] / nb[ok]))


def class_contrast(cols, a, b, units, n=N_BOOT):
    """cols: name -> per-row values. For each: the recordist-balanced mean in class a and in class b, their
    difference, and the within-recordist difference (recordists holding both classes), with recordist ranges."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)

    def fn(idx, lab):
        o = {}
        for name, v in cols.items():
            ma, mb = pt.balanced(v[idx], lab, a[idx]), pt.balanced(v[idx], lab, b[idx])
            o[f"{name} a"], o[f"{name} b"], o[f"{name} a - b"] = ma, mb, ma - mb
            o[f"{name} a - b within recordist"] = paired_within(v[idx], a[idx], b[idx], lab)
        return o
    units = np.asarray(units)
    both = sum(1 for u in set(units.tolist()) if (a & (units == u)).any() and (b & (units == u)).any())
    return {"n_a": int(a.sum()), "n_b": int(b.sum()), "recordists_a": len(set(units[a].tolist())),
            "recordists_b": len(set(units[b].tolist())), "recordists_both": both, **pt.boot(fn, units, n)}


def both_views(cols, a, b, units, n=N_BOOT):
    keep = pt.without_poveda(units)
    return {"all": class_contrast(cols, a, b, units, n),
            "without Poveda": class_contrast({k: v[keep] for k, v in cols.items()}, a[keep], b[keep],
                                             np.asarray(units)[keep], n)}


def verdict(res, key, second):
    """finding / description for res[view][key] of the first network, by the three-part rule; second is the
    same key for the second network or seed."""
    a, w = res["all"][key], res["without Poveda"][key]
    s = res["all"][second]
    same = lambda x, y: x["value"] is not None and y["value"] is not None and x["value"] * y["value"] > 0  # noqa: E731
    ok = pt.excludes_zero(a["ci"]) and same(a, w) and same(a, s)
    return {"label": "finding" if ok else "description", "range_excludes_zero": pt.excludes_zero(a["ci"]),
            "same_sign_without_poveda": same(a, w), "same_sign_second": same(a, s)}


def confidence(logits, log_prior):
    """Top probability of softmax(logits + log prior), as score_flagship.top_confidence per row."""
    z = np.asarray(logits, np.float64) + np.asarray(log_prior, np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e.max(axis=1) / e.sum(axis=1)


CONF_EDGES = (0.0, 0.3, 0.5, 0.7, 0.9, 1.0001)
CONF_SPLIT = 0.5


def conf_bin(c):
    return int(np.searchsorted(CONF_EDGES, c, side="right") - 1)


# ---------- loading ----------

def load():
    """(train rows, val rows): the scorer's populations with the records.csv remark text and the signals."""
    baselines.check_lock("val")
    records = baselines.load_rows()
    train_ids, val_ids = sf.populations(records)
    if any(records[k]["y"] is None for k in train_ids + val_ids):
        raise SystemExit("a train or val temperature is hidden; the population touches locked test rows")
    want = set(train_ids) | set(val_ids)
    remarks = {r["recording_id"]: r["remarks"] for r in csv.DictReader(open(baselines.DATA / "records.csv"))
               if r["recording_id"] in want}

    def rows(ids):
        out = []
        for k in ids:
            r = dict(records[k])
            r["unit"], r["remarks"], r["hour"] = recordist(r["person"]), remarks[k], hour(r["time"])
            r["signals"] = signals(r["remarks"])
            r["tier"] = tier(r["signals"])
            r["round"] = rounding_class(r["y"])
            r["text_agrees"] = text_agrees(r["remarks"], r["y"])
            out.append(r)
        return out
    return rows(train_ids), rows(val_ids)


def val_arrays(val):
    """Per-recording val predictions: B1, v3_s0 (seed 0), T0 and T4 (seed 1), each with the true species fed in."""
    ids = [r["recording_id"] for r in val]
    rec = {r["recording_id"]: r for r in val}
    b1 = sf.read_references(ids, rec, {"B1": (sf.BASE_PREDS, "B1")})["B1"]
    d = {"B1": np.array([b1[k] for k in ids]), "y": np.array([r["y"] for r in val]),
         "unit": np.array([r["unit"] for r in val]), "species": np.array([r["species"] for r in val])}
    for name, path in (("v3", V3_VAL), ("T0", CACHE / "tm_T0_val.npz"), ("T4", CACHE / "tm_T4_val.npz")):
        a = pt.load_arrays(path, ids, rec)
        d[name], d[f"{name}_true"] = a["T"], a["T_true"]
        d[f"{name}_conf"] = confidence(a["logits"], a["log_prior"])
        hat = np.asarray(a["species_list"])[np.argmax(a["logits"] + a["log_prior"], axis=1)]
        d[f"{name}_correct"] = hat == d["species"]
    for name, (run, pas) in RUNS.items():                       # the inference must equal the run's own final pass
        with np.load(FLAGSHIP / run / "passes" / f"{pas}_val.npz", allow_pickle=False) as z:
            gap = float(np.max(np.abs(z["T"] - d[name])))
        if gap > 0.02:
            raise SystemExit(f"{name}: CPU inference differs from the run's final pass by {gap:.3f} °C")
        d[f"{name}_pass_gap"] = gap
    return d


# ---------- part 1 ----------

def count_by(rows, key, mask=None):
    c = Counter(r[key] for i, r in enumerate(rows) if mask is None or mask[i])
    return dict(c.most_common())


def legacy_counts(train, val):
    hit = {k: np.array([bool(rx.search(r["remarks"])) for r in train]) for k, rx in LEGACY.items()}
    out = {}
    for k in LEGACY:
        out[k] = {"train": int(hit[k].sum()), "expected": LEGACY_COUNTS[k],
                  "val": int(sum(bool(LEGACY[k].search(r["remarks"])) for r in val)),
                  "val_recordists": count_by([r for r in val if LEGACY[k].search(r["remarks"])], "unit"),
                  "by_recordist": count_by(train, "unit", hit[k]), "by_species": count_by(train, "species", hit[k]),
                  "by_tier": count_by(train, "tier", hit[k])}
        if out[k]["train"] != LEGACY_COUNTS[k]:
            raise SystemExit(f"the {k} rule gives {out[k]['train']} train recordings, not {LEGACY_COUNTS[k]}")
    names = list(LEGACY)
    out["overlap"] = {f"{a} & {b}": int((hit[a] & hit[b]).sum()) for i, a in enumerate(names) for b in names[i + 1:]}
    out["overlap"]["all three"] = int((hit["lamp"] & hit["caged"] & hit["unknown"]).sum())
    out["any"] = int((hit["lamp"] | hit["caged"] | hit["unknown"]).sum())
    return out


def snippet(r, width=150):
    s = re.sub(r";? ?animal seen:\w+|;? ?playback used:\w+", "", r["remarks"]).replace("\n", " ").strip()
    return f"{r['recording_id']} ({r['unit']}, {r['y']:g} °C): {s[:width]}"


def tier_table(train, val):
    out = {"rules": {t: list(names) for t, names in TIER_OF}}
    for part, rows in (("train", train), ("val", val)):
        out[part] = {t: sum(r["tier"] == t for r in rows) for t in TIERS}
        out[f"{part}_signals"] = dict(Counter(s for r in rows for s in sorted(r["signals"])).most_common())
        out[f"{part}_by_recordist"] = {t: count_by(rows, "unit", [r["tier"] == t for r in rows]) for t in "BCD"}
    out["train_by_species"] = {t: count_by(train, "species", [r["tier"] == t for r in train]) for t in "BCD"}
    # which signal decided the tier, most specific first
    reason = Counter()
    for r in train:
        for t, names in TIER_OF:
            if r["tier"] == t:
                reason[(t, "+".join(sorted(r["signals"] & set(names))))] += 1
    out["train_reasons"] = {f"{t}: {k}": n for (t, k), n in sorted(reason.items(), key=lambda x: (x[0][0], -x[1]))}
    rng = np.random.default_rng(0)
    ex = {}
    for t in TIERS:
        pool = [r for r in train if r["tier"] == t]
        seen, picks = set(), []
        for i in rng.permutation(len(pool)):                    # one example per recordist and deciding signal first
            r = pool[i]
            key = (r["unit"], tuple(sorted(r["signals"] & {n for _, names in TIER_OF for n in names})))
            if key not in seen:
                seen.add(key)
                picks.append(r)
        ex[t] = [snippet(r) for r in picks[:8]]
    out["examples"] = ex
    out["text_temperature"] = {
        part: {"with_text": sum(r["text_agrees"] is not None for r in rows),
               "agrees": sum(r["text_agrees"] is True for r in rows),
               "disagrees": [snippet(r) for r in rows if r["text_agrees"] is False],
               "agrees_by_recordist": count_by(rows, "unit", [r["text_agrees"] is True for r in rows])}
        for part, rows in (("train", train), ("val", val))}
    out["sun_stated"] = {part: {"n": sum("sun" in r["signals"] for r in rows),
                                "by_recordist": count_by(rows, "unit", ["sun" in r["signals"] for r in rows]),
                                "by_tier": count_by(rows, "tier", ["sun" in r["signals"] for r in rows])}
                         for part, rows in (("train", train), ("val", val))}
    out["method_stated"] = {part: [snippet(r) for r in rows if "method" in r["signals"]]
                            for part, rows in (("train", train), ("val", val))}
    return out


def other_signals(train, val):
    out = {}
    for part, rows in (("train", train), ("val", val)):
        y = np.array([r["y"] for r in rows])
        kind, long_ = session_flags(rows)
        pairs = same_hour_pairs(rows)
        d = np.array([p[2] for p in pairs]) if pairs else np.zeros(0)
        pl = plausibility(rows, ref=train)
        sess = sessions(rows)
        big = [v for v in sess.values() if len(v) >= SESSION_MIN_N]
        one = [v for v in big if len({rows[i]["y"] for i in v}) == 1]
        long_s = [v for v in big if long_[v[0]]]
        by_unit = defaultdict(list)
        for i, r in enumerate(rows):
            by_unit[r["unit"]].append(i)
        whole_out = {u: len(v) for u, v in by_unit.items() if len(v) >= 5 and len({rows[i]["y"] for i in v}) == 1}
        half = {u: len(v) for u, v in by_unit.items()
                if len(v) >= 10 and max(Counter(rows[i]["y"] for i in v).values()) >= len(v) / 2}
        out[part] = {
            "n": len(rows), "recordists": len(by_unit),
            "rounding": {"whole_degree_share": float(np.mean(y == np.round(y))),
                         "multiple_of_5_share": float(np.mean(y % 5 == 0)),
                         "multiple_of_5_share_of_whole": float(np.mean(y[y == np.round(y)] % 5 == 0)),
                         "half_share": float(np.mean([r["round"] == "half" for r in rows])),
                         "classes": dict(Counter(r["round"] for r in rows))},
            "sessions": {"with_3plus": len(big), "one_value": len(one),
                         "recordings_in_3plus": int(sum(len(v) for v in big)),
                         "recordings_in_one_value": int(sum(len(v) for v in one)),
                         "spanning_3h": len(long_s),
                         "spanning_3h_one_value": int(sum(len({rows[i]["y"] for i in v}) == 1 for v in long_s)),
                         "recordings_spanning_3h_one_value": int(sum(len(v) for v in long_s
                                                                     if len({rows[i]["y"] for i in v}) == 1))},
            "same_hour_pairs": {"pairs": len(pairs), "identical_share": float(np.mean(d == 0)) if len(d) else None,
                                "mean_abs_diff": float(d.mean()) if len(d) else None,
                                "differ": int((d > 0).sum()), "differ_2C_or_more": int((d >= 2).sum()),
                                "differ_5C_or_more": int((d >= 5).sum()),
                                "recordings_in_a_5C_pair": len({i for a, b, x in pairs if x >= 5 for i in (a, b)})},
            "plausibility": {"extreme": int(sum(p[0] for p in pl)), "far": int(sum(p[1] for p in pl)),
                             "far_warm": int(sum(p[1] and p[2] > 0 for p in pl)),
                             "far_cool": int(sum(p[1] and p[2] < 0 for p in pl)),
                             "with_reference_cell": int(sum(p[2] is not None for p in pl)),
                             "far_by_tier": count_by(rows, "tier", [p[1] for p in pl]),
                             "far_by_recordist": count_by(rows, "unit", [p[1] for p in pl]),
                             "extreme_rows": [snippet(r, 60) for r, p in zip(rows, pl) if p[0]][:40]},
            "one_value_whole_output_5plus": whole_out, "one_value_half_output_10plus": half,
        }
        for r, k, lg, p in zip(rows, kind, long_, pl):
            r["session"], r["session_long"], r["extreme"], r["far"], r["cell_gap"] = k, lg, p[0], p[1], p[2]
        pair_n, pair_diff, pair5 = Counter(), Counter(), Counter()
        for a, b, x in pairs:
            pair_n[rows[a]["unit"]] += 1
            pair_diff[rows[a]["unit"]] += x > 0
            pair5[rows[a]["unit"]] += x >= 5
        table = []
        for u, v in sorted(by_unit.items(), key=lambda x: -len(x[1])):
            yy = np.array([rows[i]["y"] for i in v])
            sv = [s for (uu, _), s in sess.items() if uu == u and len(s) >= SESSION_MIN_N]
            table.append({
                "recordist": u, "n": len(v), "species": len({rows[i]["species"] for i in v}),
                "whole_share": round(float(np.mean(yy == np.round(yy))), 3),
                "mult5_share": round(float(np.mean(yy % 5 == 0)), 3),
                "distinct_values": len(set(yy.tolist())),
                "top_value_share": round(max(Counter(yy.tolist()).values()) / len(v), 3),
                "sessions_3plus": len(sv),
                "sessions_one_value": sum(len({rows[i]["y"] for i in s}) == 1 for s in sv),
                "sessions_3h": sum(long_[s[0]] for s in sv),
                "sessions_3h_one_value": sum(long_[s[0]] and len({rows[i]["y"] for i in s}) == 1 for s in sv),
                "same_hour_pairs": pair_n[u], "pairs_differ": pair_diff[u], "pairs_differ_5C": pair5[u],
                "extreme": sum(rows[i]["extreme"] for i in v), "far": sum(rows[i]["far"] for i in v),
                "text_agrees": sum(rows[i]["text_agrees"] is True for i in v),
                "sun_stated": sum("sun" in rows[i]["signals"] for i in v),
                **{f"tier_{t}": sum(rows[i]["tier"] == t for i in v) for t in TIERS}})
        out[f"{part}_by_recordist"] = table
    return out


def gate_song_eval(sig):
    """The rounding and same-hour numbers must equal the earlier label audit (data/.cache/v3/song_eval.json)."""
    old = json.loads(SONG_EVAL.read_text())["labels"]
    new = {"integer_share": sig["train"]["rounding"]["whole_degree_share"],
           "multiple_of_5_share": sig["train"]["rounding"]["multiple_of_5_share"],
           "same_hour_pairs": sig["train"]["same_hour_pairs"]["pairs"],
           "same_hour_identical_share": sig["train"]["same_hour_pairs"]["identical_share"],
           "same_hour_mean_abs_diff": sig["train"]["same_hour_pairs"]["mean_abs_diff"]}
    out = {k: {"earlier": old[k], "this_read": round(v, 3)} for k, v in new.items()}
    bad = [k for k, v in out.items() if abs(v["earlier"] - v["this_read"]) > 0.006]
    if bad:
        raise SystemExit(f"the label audit is not reproduced: {[(k, out[k]) for k in bad]}")
    return out


def summary(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "mean": round(float(v.mean()), 2), "median": round(float(np.median(v)), 2),
            "sd": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
            "mean_abs": round(float(np.abs(v).mean()), 2),
            "p10": round(float(np.percentile(v, 10)), 2), "p90": round(float(np.percentile(v, 90)), 2)}


def species_mean_ci(res, species, n=N_BOOT, seed=0):
    """Mean of per-species mean residuals with a range from draws of the species (the groups here sit inside one
    recordist, so the recordist cannot be the unit)."""
    by = defaultdict(list)
    for v, s in zip(res, species):
        if np.isfinite(v):
            by[s].append(v)
    m = np.array([np.mean(v) for v in by.values()])
    if len(m) < 2:
        return {"species": len(m), "value": pt.rnd(m.mean()) if len(m) else None, "ci": None}
    rng = np.random.default_rng(seed)
    b = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(n)]
    return {"species": len(m), "value": pt.rnd(m.mean()), "ci": pt.ci(b)}


def train_residuals(train):
    y = np.array([r["y"] for r in train])
    sp = np.array([r["species"] for r in train])
    un = np.array([r["unit"] for r in train])
    res = loro_residual(y, sp, un)
    for r, v in zip(train, res):
        r["loro"] = float(v)
    tr = np.array([r["tier"] for r in train])
    sig = lambda name: np.array([name in r["signals"] for r in train])  # noqa: E731
    groups = {f"tier {t}": tr == t for t in TIERS}
    groups.update({"heat (bulb or lamp)": sig("heat"), "cooled": sig("cooled"), "unknown": sig("unknown"),
                   "held, caged words": sig("held") & (tr == "B"), "capt tag": sig("capt_tag") & (tr == "B"),
                   "reared": sig("reared") & (tr == "B"), "sun stated": sig("sun"), "shade stated": sig("shade"),
                   "multiple of 5": np.array([r["round"] == "mult5" for r in train]),
                   "other whole": np.array([r["round"] == "whole" for r in train]),
                   "half or decimal": np.array([r["round"] in ("half", "decimal") for r in train]),
                   "one-value session": np.array([r["session"] == "one_value" for r in train]),
                   "varied session": np.array([r["session"] == "varied" for r in train]),
                   "far from cell": np.array([r["far"] for r in train])})
    out = {"min_other_recordings": LORO_MIN, "with_residual": int(np.isfinite(res).sum()),
           "groups": {k: {"recordings": int(m.sum()), **summary(res[m]),
                          "per_species_mean": species_mean_ci(res[m], sp[m])} for k, m in groups.items()}}
    # inside one recordist, per species holding both kinds: flagged minus the recordist's own unflagged rows
    within = {}
    for name, who, flag in (("Ingrisch: bulb minus no bulb", "S. Ingrisch", sig("heat")),
                            ("Odé: lamp or warmed minus other", "Baudewijn Odé", sig("heat")),
                            ("Mroczko: unknown minus other", "Cedric Mroczko", sig("unknown")),
                            ("Chobanov: caged words minus other", "Dragan Chobanov", sig("held")),
                            ("Barataud: capt tag minus other", "Julien Barataud", sig("capt_tag")),
                            ("Ingrisch: sunshine minus no light note", "S. Ingrisch", sig("sun"))):
        own = un == who
        base = own & ~flag
        if name.startswith("Ingrisch: sunshine"):
            base = own & ~flag & ~sig("heat") & ~sig("shade")
        d, n_f = [], 0
        for s in sorted(set(sp[own & flag].tolist())):
            a, b = own & flag & (sp == s), base & (sp == s)
            if a.sum() >= 2 and b.sum() >= 2:
                d.append(y[a].mean() - y[b].mean())
                n_f += int(a.sum())
        d = np.array(d)
        rng = np.random.default_rng(0)
        within[name] = {"flagged": int((own & flag).sum()), "unflagged": int(base.sum()), "species_with_both": len(d),
                        "flagged_recordings_in_those": n_f,
                        "mean_label_difference": pt.rnd(d.mean()) if len(d) else None,
                        "ci_over_species": pt.ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
                        if len(d) >= 3 else None,
                        "flagged_label_mean": pt.rnd(y[own & flag].mean()) if (own & flag).any() else None,
                        "unflagged_label_mean": pt.rnd(y[base].mean()) if base.any() else None}
    out["within_recordist"] = within
    return out


RATE_MIN_REF, RATE_MIN_RANGE = 10, 6.0


def song_rate_check(train):
    """Does a flagged recording sing faster than its label implies? Per species: log pulse rate ("fast" of
    model/song_features.py) on the label, fitted on tier A and B rows of OTHER recordists; the residual of each row
    in log units (positive = faster than the label implies). The reference slopes are far below the physiological
    one (the measured rate is noisy), so the residual is not converted to °C."""
    if not SONG_FEATURES.exists():
        return {"available": False}
    z = np.load(SONG_FEATURES, allow_pickle=False)
    col = list(z["features"]).index("fast")
    rate = dict(zip(z["ids"].tolist(), z["X"][:, col].tolist()))
    lx = np.array([rate.get(r["recording_id"], np.nan) for r in train], float)     # stored as the log of the rate
    ok = np.isfinite(lx)
    y = np.array([r["y"] for r in train])
    sp = np.array([r["species"] for r in train])
    un = np.array([r["unit"] for r in train])
    clean = np.array([r["tier"] in "AB" for r in train]) & ok
    e, slope = np.full(len(train), np.nan), np.full(len(train), np.nan)
    for s in set(sp.tolist()):
        for u in set(un[sp == s].tolist()):
            ref = clean & (sp == s) & (un != u)
            if ref.sum() < RATE_MIN_REF or np.ptp(y[ref]) < RATE_MIN_RANGE:
                continue
            b, a = np.polyfit(y[ref], lx[ref], 1)
            m = (sp == s) & (un == u) & ok
            e[m], slope[m] = lx[m] - (a + b * y[m]), b
    heat = np.array(["heat" in r["signals"] for r in train])
    unknown = np.array(["unknown" in r["signals"] for r in train])
    sun = np.array(["sun" in r["signals"] for r in train])
    out = {"available": True, "rows_with_rate": int(ok.sum()), "rows_with_reference": int(np.isfinite(e).sum()),
           "median_reference_slope_per_C": pt.rnd(np.nanmedian(slope))}
    for name, who, flag in (("Ingrisch bulb", "S. Ingrisch", heat), ("Odé lamp or warmed", "Baudewijn Odé", heat),
                            ("Mroczko unknown", "Cedric Mroczko", unknown),
                            ("Ingrisch sunshine", "S. Ingrisch", sun)):
        own = (un == who) & np.isfinite(e)
        a, b = own & flag, own & ~flag
        if name == "Ingrisch sunshine":
            b = own & ~flag & ~heat
        d = []
        for s in sorted(set(sp[a].tolist())):
            if (a & (sp == s)).sum() >= 2 and (b & (sp == s)).sum() >= 2:
                d.append(e[a & (sp == s)].mean() - e[b & (sp == s)].mean())
        d = np.array(d)
        rng = np.random.default_rng(0)
        out[name] = {"flagged_with_reference": int(a.sum()), "unflagged_with_reference": int(b.sum()),
                     "flagged_mean_log_residual": pt.rnd(e[a].mean()) if a.any() else None,
                     "unflagged_mean_log_residual": pt.rnd(e[b].mean()) if b.any() else None,
                     "species_with_both": len(d),
                     "flagged_minus_unflagged_per_species": pt.rnd(d.mean()) if len(d) else None,
                     "ci_over_species": pt.ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
                     if len(d) >= 3 else None}
    return out


def val_evidence(val, d):
    """v3_s0's and T0's val error by val-side label class."""
    cols = {"v3": np.abs(d["v3"] - d["y"]), "T0": np.abs(d["T0"] - d["y"]), "B1": np.abs(d["B1"] - d["y"]),
            "v3 - B1": np.abs(d["v3"] - d["y"]) - np.abs(d["B1"] - d["y"]),
            "T0 - B1": np.abs(d["T0"] - d["y"]) - np.abs(d["B1"] - d["y"])}
    rc = np.array([r["round"] for r in val])
    sess = np.array([r["session"] or "" for r in val])
    tr = np.array([r["tier"] for r in val])
    sun = np.array(["sun" in r["signals"] for r in val])
    text = np.array([r["text_agrees"] is True for r in val])
    far = np.array([bool(r["far"]) for r in val])
    named = {
        "multiple of 5 minus other labels": (rc == "mult5", rc != "mult5"),
        "whole degree minus half or decimal": (np.isin(rc, ("mult5", "whole")), np.isin(rc, ("half", "decimal"))),
        "one-value session minus varied session": (sess == "one_value", sess == "varied"),
        "tier B, C or D minus tier A": (tr != "A", tr == "A"),
        "sun stated minus not stated": (sun, ~sun),
        "temperature in the text minus none": (text, ~text),
        "far from cell minus not far": (far, ~far),
    }
    out = {"classes": {"rounding": dict(Counter(rc.tolist())), "session": dict(Counter(sess.tolist())),
                       "tier": dict(Counter(tr.tolist())), "sun_stated": int(sun.sum()),
                       "text_agrees": int(text.sum()), "far": int(far.sum())}, "contrasts": {}}
    for name, (a, b) in named.items():
        if a.sum() < 5 or b.sum() < 5:
            out["contrasts"][name] = {"n_a": int(a.sum()), "n_b": int(b.sum()), "skipped": "fewer than 5 recordings"}
            continue
        res = both_views(cols, a, b, d["unit"])
        res["verdict_balanced"] = verdict(res, "v3 a - b", "T0 a - b")
        res["verdict_within_recordist"] = verdict(res, "v3 a - b within recordist", "T0 a - b within recordist")
        res["verdict_vs_B1_within_recordist"] = verdict(res, "v3 - B1 a - b within recordist",
                                                        "T0 - B1 a - b within recordist")
        out["contrasts"][name] = res
    return out


EXCLUSIONS = {
    "drop D": lambda r: r["tier"] == "D",
    "drop C": lambda r: r["tier"] == "C",
    "drop C and D": lambda r: r["tier"] in "CD",
    "drop B, C and D": lambda r: r["tier"] != "A",
    "drop C, D and sun stated": lambda r: r["tier"] in "CD" or "sun" in r["signals"],
    "drop C, D and far from cell": lambda r: r["tier"] in "CD" or r["far"],
    "drop multiples of 5": lambda r: r["round"] == "mult5",
    "drop one-value sessions over 3 h": lambda r: r["session"] == "one_value" and r["session_long"],
    "earlier lamp, caged, unknown rules": lambda r: any(rx.search(r["remarks"]) for rx in LEGACY.values()),
}
COST_MIN_N = 10


def exclusion_cost(train):
    by = defaultdict(list)
    for r in train:
        by[r["species"]].append(r)
    out, table = {}, []
    for name, rule in EXCLUSIONS.items():
        drop = [rule(r) for r in train]
        rows = []
        for s, v in sorted(by.items()):
            keep = [r for r in v if not rule(r)]
            y0 = np.array([r["y"] for r in v])
            y1 = np.array([r["y"] for r in keep])
            row = {"rule": name, "species": s, "n": len(v), "n_after": len(keep),
                   "removed_share": round(1 - len(keep) / len(v), 3),
                   "range": round(float(np.ptp(y0)), 1), "range_after": round(float(np.ptp(y1)), 1) if len(keep) else 0.0,
                   "spread_10_90": round(float(np.subtract(*np.percentile(y0, (90, 10)))), 1),
                   "spread_10_90_after": round(float(np.subtract(*np.percentile(y1, (90, 10)))), 1) if len(keep) else 0.0,
                   "recordists": len({r["unit"] for r in v}), "recordists_after": len({r["unit"] for r in keep})}
            if row["n_after"] < row["n"]:
                rows.append(row)
        table += rows
        lost_half_range = [r["species"] for r in rows if r["range"] > 0 and r["range_after"] < 0.5 * r["range"]]
        out[name] = {
            "removed": int(sum(drop)), "removed_share": round(float(np.mean(drop)), 4),
            "removed_by_recordist": count_by(train, "unit", drop),
            "species_touched": len(rows),
            "species_emptied": [r["species"] for r in rows if r["n_after"] == 0],
            "species_falling_under_10": [f"{r['species']} ({r['n']} to {r['n_after']})" for r in rows
                                         if r["n"] >= COST_MIN_N > r["n_after"]],
            "species_losing_half_recordings": [f"{r['species']} ({r['n']} to {r['n_after']})" for r in rows
                                               if r["n_after"] <= 0.5 * r["n"]],
            "species_losing_half_range": [f"{r['species']} ({r['range']} to {r['range_after']} °C)" for r in rows
                                          if r["species"] in lost_half_range],
            "species_losing_quarter_range": len([r for r in rows if r["range"] > 0
                                                 and r["range_after"] < 0.75 * r["range"]]),
            "species_losing_a_recordist": len([r for r in rows if r["recordists_after"] < r["recordists"]]),
            "mean_range_loss_touched": round(float(np.mean([r["range"] - r["range_after"] for r in rows])), 2)
            if rows else 0.0,
        }
    return out, table


# ---------- part 2 ----------

def sampling(train, val, d):
    by = defaultdict(list)
    for i, r in enumerate(train):
        by[r["species"]].append(i)
    n_all = len(train)
    y = np.array([r["y"] for r in train])
    sess_of = [(r["unit"], r["date"] or r["recording_id"]) for r in train]
    per, p_all = {}, {k: np.zeros(n_all) for k in SCHEMES}
    for s, idx in sorted(by.items()):
        per[s] = species_sampling(y[idx], [train[i]["unit"] for i in idx], [sess_of[i] for i in idx])
        b = np.array([temp_bin(v) for v in y[idx]])
        for k, power in SCHEMES.items():
            p_all[k][idx] = bin_weights(b, power) * len(idx) / n_all     # the species keeps its share of draws
    tier_ = np.array([r["tier"] for r in train])
    far = np.array([bool(r["far"]) for r in train])
    heat = np.array(["heat" in r["signals"] for r in train])
    out = {"bin_width_C": BIN_C, "species": len(per), "recordings": n_all,
           "draws_per_pass": None, "schemes": {}}
    run = json.loads((FLAGSHIP / "tm_T0" / "run.json").read_text())["settings"]
    draws = run["pass_batches"] * run["batch_groups"]
    out["draws_per_pass"] = draws
    sp_rows = list(per.values())
    n_s = np.array([r["n"] for r in sp_rows])
    out["histograms"] = {
        "occupied_bins": dict(sorted(Counter(r["occupied_bins"] for r in sp_rows).items())),
        "species_under_3_bins": int(sum(r["occupied_bins"] < 3 for r in sp_rows)),
        "recordings_in_species_under_3_bins": int(sum(r["n"] for r in sp_rows if r["occupied_bins"] < 3)),
        "median_occupied_bins": float(np.median([r["occupied_bins"] for r in sp_rows])),
        "median_range_C": float(np.median([r["range"] for r in sp_rows])),
        "modal_share": summary([r["modal_share"] for r in sp_rows]),
        "modal_share_recording_weighted": round(float(np.average([r["modal_share"] for r in sp_rows], weights=n_s)), 3),
        "bins_total": int(sum(r["occupied_bins"] for r in sp_rows)),
        "bins_one_recording": int(sum(r["bins_one_recording"] for r in sp_rows)),
        "bins_one_recordist": int(sum(r["bins_one_recordist"] for r in sp_rows)),
        "bins_one_session": int(sum(r["bins_one_session"] for r in sp_rows)),
        "mean_top_recordist_share_per_bin": round(float(np.mean([r["mean_top_recordist_share"] for r in sp_rows])), 3),
        "mean_top_session_share_per_bin": round(float(np.mean([r["mean_top_session_share"] for r in sp_rows])), 3),
    }
    # how much of the temperature spread inside species lies between recordists
    ss_w = ss_b = 0.0
    for s, idx in by.items():
        ys = y[idx]
        ss_w += float(((ys - ys.mean()) ** 2).sum())
        g = defaultdict(list)
        for i in idx:
            g[train[i]["unit"]].append(y[i])
        ss_b += float(sum(len(v) * (np.mean(v) - ys.mean()) ** 2 for v in g.values()))
    out["within_species_variance_between_recordists"] = round(ss_b / ss_w, 3)
    edges = np.arange(0, 52, BIN_C)
    for k in SCHEMES:
        p = p_all[k]
        ratio = p * n_all
        order = np.argsort(y)
        cdf = np.cumsum(p[order])
        q = lambda a: float(y[order][min(np.searchsorted(cdf, a), n_all - 1)])  # noqa: E731
        mean = float((p * y).sum())
        out["schemes"][k] = {
            "ess": round(ess(p), 1), "ess_share": round(ess(p) / n_all, 3),
            "max_ratio": round(float(ratio.max()), 1),
            "max_expected_draws_per_pass": round(float(ratio.max()) * draws / n_all, 1),
            "recordings_at_5x_or_more": int((ratio >= 5).sum()), "recordings_at_10x_or_more": int((ratio >= 10).sum()),
            "recordings_under_half": int((ratio < 0.5).sum()),
            "draw_mass_top_1pct_recordings": round(float(np.sort(p)[-max(n_all // 100, 1):].sum()), 3),
            "species_ess_ratio": summary([r[k]["ess_ratio"] for r in sp_rows]),
            "species_ess_ratio_under_half": int(sum(r[k]["ess_ratio"] < 0.5 for r in sp_rows)),
            "species_max_ratio": summary([r[k]["max_ratio"] for r in sp_rows]),
            "mass_one_recording_bins": round(float(sum(r[k]["mass_one_recording_bins"] * r["n"] for r in sp_rows) / n_all), 3),
            "mass_one_recordist_bins": round(float(sum(r[k]["mass_one_recordist_bins"] * r["n"] for r in sp_rows) / n_all), 3),
            "mass_one_session_bins": round(float(sum(r[k]["mass_one_session_bins"] * r["n"] for r in sp_rows) / n_all), 3),
            "mass_tier": {t: round(float(p[tier_ == t].sum()), 4) for t in TIERS},
            "mass_heat": round(float(p[heat].sum()), 4), "mass_far_from_cell": round(float(p[far].sum()), 4),
            "pooled": {"mean": round(mean, 2), "sd": round(float(np.sqrt((p * (y - mean) ** 2).sum())), 2),
                       "p05": q(0.05), "p25": q(0.25), "p50": q(0.5), "p75": q(0.75), "p95": q(0.95),
                       "under_14": round(float(p[y < 14].sum()), 3), "14_to_30": round(float(p[(y >= 14) & (y < 30)].sum()), 3),
                       "30_or_over": round(float(p[y >= 30].sum()), 3),
                       "abs_distance_from_species_median": round(float(sum(
                           (p[idx] * np.abs(y[idx] - np.median(y[idx]))).sum() for idx in by.values())), 2)},
            "pooled_hist": {f"{e:g}": round(float(p[(y >= e) & (y < e + BIN_C)].sum()), 4) for e in edges},
        }
    out["per_species"] = per
    out["val_relation"] = val_relation(train, val, d, per, by)
    return out


def val_relation(train, val, d, per, by):
    """Where v3_s0's and T0's val error sits against the species' train histogram."""
    y = d["y"]
    med = np.array([per[s]["median"] if s in per else np.nan for s in d["species"]])
    factor = np.full(len(val), np.nan)                 # the bin's draw weight under full balancing, relative to today
    for i, r in enumerate(val):
        row = per.get(r["species"])
        if row is None:
            continue
        n_b = row["bins"].get(f"{temp_bin(r['y']):g}", 0)
        factor[i] = (row["n"] / row["occupied_bins"]) / n_b if n_b else np.inf
    dist = np.abs(y - med)
    toward = lambda p: (p - y) * np.sign(med - y)  # noqa: E731   positive: pulled toward the species' train median
    cols = {m: np.abs(d[m] - y) for m in ("v3", "T0", "B1")}
    cols.update({"v3 - B1": cols["v3"] - cols["B1"], "T0 - B1": cols["T0"] - cols["B1"],
                 "v3 pull": toward(d["v3"]), "T0 pull": toward(d["T0"]), "distance": dist})
    known = np.isfinite(med)
    out = {"val_species_without_train": int(len(set(d["species"][~known].tolist()))),
           "val_recordings_without_train_species": int((~known).sum())}

    def table(groups):
        t = {}
        for name, m in groups.items():
            m = m & known
            if not m.any():
                continue

            def fn(idx, lab, m=m):
                o = {k: pt.balanced(v[idx], lab, m[idx]) for k, v in cols.items()}
                for net in ("v3", "T0"):
                    den = cols["distance"][idx][m[idx]].sum()
                    o[f"{net} pull share"] = float(cols[f"{net} pull"][idx][m[idx]].sum() / den) if den > 0 else np.nan
                return o
            t[name] = {"n": int(m.sum()), "recordists": len(set(d["unit"][m].tolist())), **pt.boot(fn, d["unit"])}
        return t
    out["by_distance_from_train_median"] = table({
        "under 2 °C": dist < 2, "2 to 4 °C": (dist >= 2) & (dist < 4), "4 to 6 °C": (dist >= 4) & (dist < 6),
        "6 °C or more": dist >= 6})
    out["by_balanced_draw_factor"] = table({
        "bin drawn less (factor under 1)": factor < 1, "factor 1 to 2": (factor >= 1) & (factor < 2),
        "factor 2 or more": (factor >= 2) & np.isfinite(factor), "no train recording in the bin": np.isinf(factor)})
    up = (factor >= 2) & known
    down = (factor < 1) & known
    res = both_views({k: cols[k] for k in ("v3", "T0", "B1", "v3 - B1", "T0 - B1")}, up, down, d["unit"])
    res["verdict_vs_B1"] = verdict(res, "v3 - B1 a - b", "T0 - B1 a - b")
    out["upweighted minus downweighted bins"] = res
    # within-species slope by how even the species' train histogram already is (balanced-draw ESS over n)
    val_sp = sorted(set(d["species"][known].tolist()))
    ev = np.array([per[s]["balanced"]["ess_ratio"] for s in val_sp])
    cut = np.percentile(ev, (100 / 3, 200 / 3))
    which = {s: int(np.searchsorted(cut, e, side="right")) for s, e in zip(val_sp, ev)}
    tert = np.array([which.get(s, -1) for s in d["species"]])

    def slopes(idx, lab):
        o = {}
        for net in ("v3", "T0"):
            sl = [pt.centred_slope(y[idx][tert[idx] == t], d[net][idx][tert[idx] == t], d["species"][idx][tert[idx] == t])
                  for t in range(3)]
            o.update({f"{net} uneven": sl[0], f"{net} middle": sl[1], f"{net} even": sl[2],
                      f"{net} even - uneven": sl[2] - sl[0]})
        return o
    keep = pt.without_poveda(d["unit"])
    sl = {"cuts_ess_ratio": [round(float(c), 3) for c in cut],
          "n": {name: int((tert == t).sum()) for t, name in enumerate(("uneven", "middle", "even"))},
          "all": pt.boot(slopes, d["unit"])}

    def slopes_wp(idx, lab):
        return slopes(np.flatnonzero(keep)[idx], lab)
    sl["without Poveda"] = pt.boot(slopes_wp, d["unit"][keep])
    sl["verdict"] = verdict(sl, "v3 even - uneven", "T0 even - uneven")
    out["slope_by_train_evenness"] = sl
    return out


# ---------- part 3 ----------

def t4_read(val, d):
    y, units, sp = d["y"], d["unit"], d["species"]
    err = {k: np.abs(d[k] - y) for k in ("B1", "v3", "T0", "T4", "v3_true", "T0_true", "T4_true")}
    screen = json.loads(SCREEN_T4.read_text())["temperature"]
    gate = {k: {"screen": screen[k]["recordist_mae"]["value"], "this_read": pt.rnd(pt.balanced(err[k], units))}
            for k in ("T0", "T4", "T0_true", "T4_true")}
    bad = [k for k, v in gate.items() if abs(v["screen"] - v["this_read"]) > 0.01]
    if bad:
        raise SystemExit(f"the screening numbers are not reproduced: {[(k, gate[k]) for k in bad]}")
    keep = pt.without_poveda(units)
    pairs = (("T4_true", "T0_true"), ("T4_true", "v3_true"), ("T4", "T0"), ("T4", "v3"), ("T0_true", "T0"),
             ("T4_true", "T4"), ("v3_true", "v3"), ("T0_true", "v3_true"))

    def overall(idx, lab):
        o = {}
        for k, e in err.items():
            o[f"{k} recordist mae"] = pt.balanced(e[idx], lab)
            o[f"{k} pooled mae"] = float(e[idx].mean())
            o[f"{k} species mae"] = pt.balanced(e[idx], sp[idx])
            if k != "B1":
                o[f"{k} slope"] = pt.centred_slope(y[idx], d[k][idx], sp[idx])
        for a, b in pairs:
            for m in ("recordist mae", "pooled mae", "species mae", "slope"):
                o[f"{a} - {b} {m}"] = o[f"{a} {m}"] - o[f"{b} {m}"]
        return o

    def overall_wp(idx, lab):
        return overall(np.flatnonzero(keep)[idx], lab)
    out = {"gate": gate, "pass_gap_C": {k: d[f"{k}_pass_gap"] for k in RUNS},
           "overall": {"all": pt.boot(overall, units), "without Poveda": pt.boot(overall_wp, units[keep])}}
    ov = out["overall"]
    out["verdicts"] = {
        m: verdict(ov, f"T4_true - T0_true {m}", f"T4_true - v3_true {m}")
        for m in ("recordist mae", "pooled mae", "species mae", "slope")}
    # per recordist: who carries the difference
    diff = err["T4_true"] - err["T0_true"]
    diff_v3 = err["T4_true"] - err["v3_true"]
    rec = []
    for u in sorted(set(units.tolist())):
        m = units == u
        rec.append({"recordist": u, "n": int(m.sum()), "species": len(set(sp[m].tolist())),
                    "T0_true_mae": round(float(err["T0_true"][m].mean()), 2),
                    "T4_true_mae": round(float(err["T4_true"][m].mean()), 2),
                    "T4_true_minus_T0_true": round(float(diff[m].mean()), 3),
                    "T4_true_minus_v3_true": round(float(diff_v3[m].mean()), 3),
                    "T4_named": round(float(d["T4_correct"][m].mean()), 2),
                    "T0_named": round(float(d["T0_correct"][m].mean()), 2)})
    rec.sort(key=lambda r: r["T4_true_minus_T0_true"])
    per_u = np.array([r["T4_true_minus_T0_true"] for r in rec])
    n_u = np.array([r["n"] for r in rec])
    total = float(per_u.sum())
    out["recordists"] = {
        "n": len(rec), "T4_better": int((per_u < 0).sum()), "T4_worse": int((per_u > 0).sum()),
        "T4_better_vs_v3": int(sum(r["T4_true_minus_v3_true"] < 0 for r in rec)),
        "balanced_difference": round(total / len(rec), 3),
        "poveda": next(r for r in rec if r["recordist"] == POVEDA),
        "small_recordists_under_5": {"n": int((n_u < 5).sum()),
                                     "mean_difference": round(float(per_u[n_u < 5].mean()), 3),
                                     "share_of_balanced_difference": round(float(per_u[n_u < 5].sum() / total), 2)},
        "recordists_5_or_more": {"n": int((n_u >= 5).sum()), "mean_difference": round(float(per_u[n_u >= 5].mean()), 3)},
        "top5_share_of_balanced_difference": round(float(per_u[:5].sum() / total), 2),
        "leave_one_out_range": [round(float(min((total - v) / (len(rec) - 1) for v in per_u)), 3),
                                round(float(max((total - v) / (len(rec) - 1) for v in per_u)), 3)],
        "sign_test_two_sided_p": sign_p(int((per_u < 0).sum()), int((per_u > 0).sum())),
        "table": rec}
    # by naming: the four cells of (T0 named it, T4 named it)
    cells = {}
    for a in (True, False):
        for b in (True, False):
            m = (d["T0_correct"] == a) & (d["T4_correct"] == b)
            name = f"T0 {'named' if a else 'missed'}, T4 {'named' if b else 'missed'}"
            if m.sum() < 5:
                cells[name] = {"n": int(m.sum())}
                continue

            def fn(idx, lab, m=m):
                return {"T4_true - T0_true": pt.balanced(diff[idx], lab, m[idx]),
                        "T4 - T0": pt.balanced((err["T4"] - err["T0"])[idx], lab, m[idx]),
                        "T0_true": pt.balanced(err["T0_true"][idx], lab, m[idx]),
                        "T4_true": pt.balanced(err["T4_true"][idx], lab, m[idx]),
                        "pooled T4_true - T0_true": float(diff[idx][m[idx]].mean()) if m[idx].any() else np.nan}
            cells[name] = {"n": int(m.sum()), "recordists": len(set(units[m].tolist())),
                           "without_poveda_n": int((m & keep).sum()), **pt.boot(fn, units)}
    out["by_naming"] = cells
    # per species
    spt = []
    for s in sorted(set(sp.tolist())):
        m = sp == s
        u = units[m]
        row = {"species": s, "n": int(m.sum()), "recordists": len(set(u.tolist())),
               "poveda_share": round(float(np.mean(u == POVEDA)), 2),
               "T0_true_mae": round(float(err["T0_true"][m].mean()), 2),
               "T4_true_mae": round(float(err["T4_true"][m].mean()), 2),
               "v3_true_mae": round(float(err["v3_true"][m].mean()), 2),
               "T4_true_minus_T0_true": round(float(diff[m].mean()), 3),
               "T4_true_minus_v3_true": round(float(diff_v3[m].mean()), 3),
               "sum_difference": round(float(diff[m].sum()), 2),
               "T0_named": round(float(d["T0_correct"][m].mean()), 2),
               "T4_named": round(float(d["T4_correct"][m].mean()), 2),
               "ci": None}
        if pt.range_allowed(int(m.sum()), len(set(u.tolist()))):
            dm = diff[m]
            row["ci"] = pt.boot(lambda idx, lab, dm=dm: {"d": float(dm[idx].mean())}, u)["d"]["ci"]
        spt.append(row)
    spt.sort(key=lambda r: r["sum_difference"])
    sums = np.array([r["sum_difference"] for r in spt])
    out["species"] = {
        "n": len(spt), "T4_better": int((sums < 0).sum()), "T4_worse": int((sums > 0).sum()),
        "with_range": int(sum(r["ci"] is not None for r in spt)),
        "range_below_zero": [r["species"] for r in spt if r["ci"] and r["ci"][1] < 0],
        "range_above_zero": [r["species"] for r in spt if r["ci"] and r["ci"][0] > 0],
        "same_sign_vs_v3": int(sum(r["T4_true_minus_T0_true"] * r["T4_true_minus_v3_true"] > 0 for r in spt)),
        "pooled_sum": round(float(sums.sum()), 1), "sum_of_gains": round(float(sums[sums < 0].sum()), 1),
        "sum_of_losses": round(float(sums[sums > 0].sum()), 1),
        "top5_gain_share_of_gains": round(float(sums[:5].sum() / sums[sums < 0].sum()), 2),
        "table": spt}
    # species offset against spread inside species
    dec = {}
    for k in ("T0_true", "T4_true", "v3_true", "T0", "T4", "v3"):
        off, cen = [], np.zeros(len(y))
        for s in set(sp.tolist()):
            m = sp == s
            o = float((d[k][m] - y[m]).mean())
            off.append((abs(o), int(m.sum())))
            cen[m] = np.abs(d[k][m] - y[m] - o)
        dec[k] = {"species_offset_mae": round(float(np.average([a for a, _ in off], weights=[n for _, n in off])), 3),
                  "centred_mae": round(float(cen.mean()), 3),
                  "recordist_balanced_centred_mae": round(pt.balanced(cen, units), 3),
                  "bias": round(float((d[k] - y).mean()), 3),
                  "recordist_balanced_bias": round(pt.balanced(d[k] - y, units), 3)}
    out["decomposition"] = dec
    return out


def sign_p(a, b):
    """Two-sided exact sign test for a wins against b losses."""
    from math import comb
    n = a + b
    k = min(a, b)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4) if n else None


def confidence_read(val, d):
    """Temperature error by the namer's top probability, for v3_s0 (seed 0), T0 (seed 1) and T4."""
    y, units = d["y"], d["unit"]
    keep = pt.without_poveda(units)
    b1 = np.abs(d["B1"] - y)
    out = {"edges": list(CONF_EDGES[:-1]) + [1.0], "split": CONF_SPLIT}
    for net in ("v3", "T0", "T4"):
        conf = d[f"{net}_conf"]
        e, et = np.abs(d[net] - y), np.abs(d[f"{net}_true"] - y)
        bins = np.array([conf_bin(c) for c in conf])
        rows = {}
        for j in range(len(CONF_EDGES) - 1):
            m = bins == j
            if not m.any():
                continue

            def fn(idx, lab, m=m):
                return {"mae": pt.balanced(e[idx], lab, m[idx]), "mae true species": pt.balanced(et[idx], lab, m[idx]),
                        "B1 mae": pt.balanced(b1[idx], lab, m[idx]),
                        "mae - B1": pt.balanced((e - b1)[idx], lab, m[idx]),
                        "mae - mae true species": pt.balanced((e - et)[idx], lab, m[idx])}
            rows[f"{CONF_EDGES[j]:g} to {min(CONF_EDGES[j + 1], 1.0):g}"] = {
                "n": int(m.sum()), "recordists": len(set(units[m].tolist())),
                "named": round(float(d[f"{net}_correct"][m].mean()), 3),
                "pooled_mae": round(float(e[m].mean()), 2), **pt.boot(fn, units)}
        out[net] = {"bins": rows, "mean_confidence": round(float(conf.mean()), 3)}
    cols = {}
    for net in ("v3", "T0", "T4"):
        e, et = np.abs(d[net] - y), np.abs(d[f"{net}_true"] - y)
        cols.update({net: e, f"{net} - B1": e - b1, f"{net} - true species": e - et})
    for net, second in (("v3", "T0"), ("T0", "v3"), ("T4", "T0")):
        lo, hi = d[f"{net}_conf"] < CONF_SPLIT, d[f"{net}_conf"] >= CONF_SPLIT
        mine = {k: v for k, v in cols.items() if k.split(" ")[0] == net}
        res = both_views(mine, lo, hi, units)
        out[f"{net} low minus high"] = res
    # each network is split by its own confidence; the rule is read once with v3_s0 first and once with T0 first
    same = lambda p, q: p["value"] is not None and q["value"] is not None and p["value"] * q["value"] > 0  # noqa: E731
    out["verdicts"] = {}
    for first, second in (("v3", "T0"), ("T0", "v3")):
        a, s = out[f"{first} low minus high"], out[f"{second} low minus high"]
        for key in ("", " - B1", " - true species"):
            for stat in ("a - b", "a - b within recordist"):
                av, wv = a["all"][f"{first}{key} {stat}"], a["without Poveda"][f"{first}{key} {stat}"]
                sv = s["all"][f"{second}{key} {stat}"]
                ok = pt.excludes_zero(av["ci"]) and same(av, wv) and same(av, sv)
                out["verdicts"][f"{first} first: error{key}, {stat}"] = {
                    "label": "finding" if ok else "description", "range_excludes_zero": pt.excludes_zero(av["ci"]),
                    "same_sign_without_poveda": same(av, wv), "same_sign_second": same(av, sv)}
    return out


# ---------- writing ----------

def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def predict(threads=3):
    for run, _ in RUNS.values():
        pt.predict(run=FLAGSHIP / run, out_dir=CACHE, threads=threads)


def read(out_dir=OUT):
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val = load()
    d = val_arrays(val)
    res = {"population": {"train": len(train), "val": len(val),
                          "train_recordists": len({r["unit"] for r in train}),
                          "val_recordists": len({r["unit"] for r in val}),
                          "train_species": len({r["species"] for r in train})}}
    res["legacy"] = legacy_counts(train, val)
    res["tiers"] = tier_table(train, val)
    res["signals"] = other_signals(train, val)
    res["song_eval_gate"] = gate_song_eval(res["signals"])
    res["train_residuals"] = train_residuals(train)
    res["song_rate_check"] = song_rate_check(train)
    res["val_evidence"] = val_evidence(val, d)
    res["exclusion_cost"], cost_table = exclusion_cost(train)
    print("part 1 done", flush=True)
    res["sampling"] = sampling(train, val, d)
    print("part 2 done", flush=True)
    res["t4"] = t4_read(val, d)
    res["confidence"] = confidence_read(val, d)
    print("part 3 done", flush=True)

    ex = res["tiers"]["examples"]
    (out_dir / "tier_examples.md").write_text(
        "# Example remarks per tier (fold-1 train)\n\nOne per recordist and deciding signal, drawn with a fixed seed. "
        "Format: recording (recordist, label): remark text.\n\n"
        + "\n".join(f"## Tier {t}\n\n" + "\n".join(f"- {x}" for x in ex[t]) + "\n" for t in TIERS), encoding="utf-8")
    write_csv(out_dir / "recordist_signals_train.csv", res["signals"].pop("train_by_recordist"))
    write_csv(out_dir / "recordist_signals_val.csv", res["signals"].pop("val_by_recordist"))
    write_csv(out_dir / "exclusion_cost_by_species.csv", cost_table)
    by = defaultdict(lambda: Counter())
    for r in train:
        by[r["species"]][r["tier"]] += 1
    write_csv(out_dir / "tiers_by_species_train.csv",
              [{"species": s, "n": sum(c.values()), **{f"tier_{t}": c[t] for t in TIERS}} for s, c in sorted(by.items())])
    write_csv(out_dir / "tier_rows.csv",
              [{"recording_id": r["recording_id"], "part": part, "recordist": r["unit"], "species": r["species"],
                "y": r["y"], "tier": r["tier"], "signals": " ".join(sorted(r["signals"])), "rounding": r["round"],
                "session": r["session"] or "", "far": int(bool(r["far"])), "extreme": int(bool(r["extreme"]))}
               for part, rows in (("train", train), ("val", val)) for r in rows if r["tier"] != "A" or r["far"] or r["extreme"]])
    per = res["sampling"].pop("per_species")
    write_csv(out_dir / "species_sampling_train.csv", [
        {"species": s, "n": r["n"], "recordists": r["recordists"], "min": r["min"], "max": r["max"],
         "range": r["range"], "median": r["median"], "occupied_bins": r["occupied_bins"],
         "modal_bin": r["modal_bin"], "modal_share": round(r["modal_share"], 3),
         "bins_one_recording": r["bins_one_recording"], "bins_one_recordist": r["bins_one_recordist"],
         "bins_one_session": r["bins_one_session"],
         "mean_top_recordist_share": round(r["mean_top_recordist_share"], 3),
         "mean_top_session_share": round(r["mean_top_session_share"], 3),
         **{f"{k}_{m}": round(r[k][m], 3) for k in ("tempered", "balanced") for m in ("ess", "ess_ratio", "max_ratio",
                                                                                     "mass_one_recordist_bins")},
         "histogram": " ".join(f"{b}:{c}" for b, c in r["bins"].items())} for s, r in per.items()])
    write_csv(out_dir / "t4_by_species.csv", [{**r, "ci": "" if r["ci"] is None else f"{r['ci'][0]} to {r['ci'][1]}"}
                                               for r in res["t4"]["species"].pop("table")])
    write_csv(out_dir / "t4_by_recordist.csv", res["t4"]["recordists"].pop("table"))
    np.savez(CACHE / "val_rows.npz", ids=np.array([r["recording_id"] for r in val]),
             **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
             tier=np.array([r["tier"] for r in val]), rounding=np.array([r["round"] for r in val]))
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    print(f"written {out_dir / 'results.json'}", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("predict", "read"))
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args(argv)
    if a.command == "predict":
        predict(a.threads)
    else:
        read()


if __name__ == "__main__":
    main()
