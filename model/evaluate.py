"""Evaluation of the first-round models, following the plan fixed on 2 Dec before any scoring.

    uv run python model/evaluate.py predict --run data/.cache/runs/exp1_fold1_A_s0 --eval val [--stretch gate|full] [--probe] [--checkpoint last|best]
    uv run python model/evaluate.py report --eval val [--runs DIR] [--smoke]
    uv run python model/evaluate.py lists          # build the "both" lists and the judged families

predict scores one run's windows under every needed condition and writes <run>/pred_<eval>.csv,
from last.pt (the last pass) unless --checkpoint best is given.
report joins those with baselines.py's predictions and writes data/.cache/eval/<eval>/
tables.json, claims.json, exploratory.json and within_species.csv. --eval test is refused
while data/TEST_LOCK exists.

Populations: test and val = the rows marked test and val in the scored list of each
file, with a song window (as baselines.py and training). Every main table scores every model on exactly the
same recordings. The background controls and the inference-only probe are scored only on
the recordings with both song and low-song windows ("both").

Claims (fixed before scoring, judged as written):
- claim 1: paired pooled MAE, A minus B3, CI entirely below 0;
- claim 2a: paired within-cell MAE, A minus B1 and A minus B3, both CIs below 0;
- claim 2b: time stretch, per judged family, mean shift monotone over 0.9 to 1.1 in the
  expected direction and observed / expected at 1.1 within [0.5, 2] (point estimates);
- claim 2c: within-cell MAE, matched song CNN minus low-song CNN, CI below 0, on "both",
  averaged over 20 fixed window draws; it counts only if the matched CNN beats B1 there.
- a within-cell CI whose cells come from fewer than 2 bootstrap units decides nothing: 2a is
  then "not established" and 2c "inconclusive, control too small" (found in the val dry run,
  where one recordist held every exp1_fold1 cell and the CI collapsed to a point).
A gated run that is missing or has no usable checkpoint makes every claim that uses it
"not established".
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT))
from model import baselines, metrics, train  # noqa: E402
from model import data as md  # noqa: E402
from model import stretch as st  # noqa: E402
from model.cnn import ChirpCNN, EnvCNN  # noqa: E402

FILES = ("exp1_fold1", "exp1_fold2", "exp1_fold3", "exp1_fold4", "exp1_fold5",
         "exp2_draw0", "exp2_draw1", "exp2_draw2",
         "exp3_acrididae", "exp3_gryllidae", "exp3_tettigoniidae")
CONTROL_FILES = ("exp1_fold1", "exp2_draw0", "exp3_acrididae")
SEEDS = (0, 1, 2)
N_DRAWS = 20
JUDGED_MIN = 100
RATIO = (0.5, 2.0)
LABEL_ROUNDING_C = 0.25
MIN_CELL_UNITS = 2              # a within-cell CI from fewer units decides nothing
OUT = baselines.DATA / ".cache" / "eval"
SCORED = baselines.SCORED
JUDGED = SCORED / "judged_families.json"


def exp_of(name):
    return name.split("_")[0]


def units(name):
    """(pooled unit, within-cell unit), as in baselines.py."""
    return ("person", "person") if exp_of(name) == "exp1" else ("group", "cell")


# ---------- populations ----------

def population(split, part, records, wins):
    ids = [r["recording_id"] for r in csv.DictReader(open(SCORED / f"{split}.csv")) if r["split"] == part]
    return [k for k in ids if k in records and wins.get(k, {}).get("song")]


def both_ids(split, part, records, wins):
    """Population recordings with song and low-song windows. On test, the list committed at 7.8."""
    if part == "test":
        return [r["recording_id"] for r in csv.DictReader(open(SCORED / f"{split}_both.csv"))]
    return [k for k in population(split, part, records, wins) if wins[k]["low_song"]]


# ---------- runs ----------

def resolve(manifest, base, smoke=False):
    """The run that stands for `base` in the tables, or None. An _r1 replaces its original by
    rule; an unstable _r1 counts only if it saved a checkpoint, and is flagged."""
    r1, b = manifest.get(base + "_r1"), manifest.get(base)
    if r1:
        ok = r1["status"] == "done" or (r1["status"] == "unstable" and r1["best"] is not None)
        if smoke and r1["status"] == "smoke":
            ok = True
        return {"run": base + "_r1", "replaced": True, "unstable": r1["status"] == "unstable"} if ok else None
    if b and (b["status"] == "done" or (smoke and b["status"] == "smoke")):
        return {"run": base, "replaced": False, "unstable": False}
    return None


def expected_runs(name):
    """Run name stem -> table column, for one file (the training run matrix)."""
    out = {f"{name}_A_s0": "A_s0"}
    if name in CONTROL_FILES:
        out.update({f"{name}_A_s{s}": f"A_s{s}" for s in (1, 2)})
        out.update({f"{name}_B_s0": "B_s0", f"{name}_C_s0": "C_s0",
                    f"{name}_A_s0_bg": "bg", f"{name}_A_s0_matched": "matched"})
    if name == "exp1_fold1":
        out[f"{name}_A_s0_shuffled"] = "A_shuffled"
    return out


def check_live(records, infos, base_fps):
    """The report reads the live records and clips.csv; they must be what the runs and
    baselines were made from."""
    live = {"records_sha": train.records_sha(records), "clips_sha": train.file_sha(baselines.DATA / "clips.csv")}
    for k, v in live.items():
        made = {i["fingerprints"][k] for i in infos.values()} | {f[k] for f in base_fps.values()}
        if made and made != {v}:
            raise SystemExit(f"live {k} differs from the one the runs and baselines were made from; refusing")


def check_fingerprints(runs, base_fps):
    """runs: column -> run.json info; base_fps: file -> baselines fingerprints."""
    infos = list(runs.values())
    for k in ("records_sha", "clips_sha", "config_sha"):
        vals = {i["fingerprints"][k] for i in infos} | {f[k] for f in base_fps.values()}
        if len(vals) > 1:
            raise SystemExit(f"{k} differs across the runs and baselines combined; refusing")
    for k in ("epochs_cap", "patience", "lr", "batch"):
        if len({i["settings"][k] for i in infos}) > 1:
            raise SystemExit(f"training setting {k} differs across runs; refusing")
    for i in infos:
        if i["settings"]["lam"] != (train.LAM if i["model"] == "B" else None):
            raise SystemExit(f"{i['run']}: lam {i['settings']['lam']} is not the fixed value")
    by_file = defaultdict(set)
    for i in infos:
        by_file[i["split"]].add(i["fingerprints"]["split_sha"])
    for f, fp in base_fps.items():
        by_file[f].add(fp["split_sha"])
    for f, v in by_file.items():
        if len(v) > 1:
            raise SystemExit(f"split file {f} differs across runs or baselines; refusing")


# ---------- predict ----------

def conditions(model, mode):
    c = [("raw", lambda x: x)]
    if mode:
        c += [(f"time_{f}", partial(st.time, f=f)) for f in (1.0,) + st.GATE]
    if mode == "full":
        if model == "C":
            raise SystemExit("--stretch full is for the spectrogram model A only")
        c += [(f"time_{f}", partial(st.time, f=f)) for f in st.EXTRA]
        c += [(f"crop_{f}", lambda x, f=f: st.crop(st.time(x, f), round(x.shape[1] / st.CROP_TO)))
              for f in (1.0,) + st.GATE + st.EXTRA]
        c += [(f"freq_{f}", partial(st.freq, f=f)) for f in (1.0,) + st.GATE]
    return c


CHECKPOINTS = ("last", "best")


def load_weights(run, checkpoint="last"):
    """(state dict, mean, std). The default is last.pt, the last pass as trained (the v2 rule:
    last pass only); best.pt was picked on val and stays available only for old comparisons."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"checkpoint must be one of {CHECKPOINTS}")
    if checkpoint == "best":
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        return ck["model"], ck["mean"], ck["std"]
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    z = np.load(run / "norm.npz")
    return ck["model"], z["mean"], z["std"]


def predict(run, part, mode=None, probe=False, device=None, batch=64, checkpoint="last"):
    baselines.check_lock(part)
    info = json.loads((run / "run.json").read_text())
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    weights, mean, std = load_weights(run, checkpoint)
    model = EnvCNN() if info["model"] == "C" else ChirpCNN()
    model.load_state_dict(weights)
    model.to(dev).eval()
    mean, std = mean[:, None], std[:, None]
    kind = train.KIND[info["model"]]
    records = baselines.load_rows()
    wins = md.clip_windows(run / "clips.csv")
    control = info.get("control")
    both = both_ids(info["split"], part, records, wins)
    if control:
        wk = "low_song" if control == "bg" else "song"
        jobs = [(k, it, wk) for k in both for it in wins[k][wk]]
    else:
        jobs = [(k, it, "song") for k in population(info["split"], part, records, wins) for it in wins[k]["song"]]
        if probe:
            jobs += [(k, it, "low_song") for k in both for it in wins[k]["low_song"]]
    maps = md._Maps(md.SPECTRO)
    rows = []
    with torch.no_grad():
        for cname, fn in conditions(info["model"], mode):
            sel = jobs if cname == "raw" else [j for j in jobs if j[2] == "song"]
            for b in range(0, len(sel), batch):
                chunk = sel[b:b + batch]
                x = np.stack([(fn(md.INPUTS[kind](maps, it)) - mean) / std for _, it, _ in chunk]).astype(np.float32)
                x = torch.from_numpy(x)
                p = model((x[:, None] if kind == "spec" else x).to(dev)).float().cpu().numpy()
                rows += [(k, it[0], it[1], wk, cname, float(v)) for (k, it, wk), v in zip(chunk, p)]
    with open(run / f"pred_{part}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "shard", "index", "kind", "cond", "pred"])
        w.writerows(rows)
    (run / f"pred_{part}.json").write_text(json.dumps(
        {"run": info["run"], "eval": part, "stretch": mode, "probe": probe, "n_windows": len(jobs),
         "conditions": [c for c, _ in conditions(info["model"], mode)], "checkpoint": checkpoint,
         "fingerprints": info["fingerprints"]},
        indent=1))
    return len(rows)


def read_preds(run, part):
    """(cond, kind) -> recording_id -> [(shard, index, pred)] in clips order."""
    out = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(run / f"pred_{part}.csv")):
        out[(r["cond"], r["kind"])][r["recording_id"]].append((int(r["shard"]), int(r["index"]), float(r["pred"])))
    return out


def rec_mean(preds, cond="raw", kind="song", items=None):
    """recording_id -> mean prediction over its windows (or over `items` only)."""
    out = {}
    for k, v in preds[(cond, kind)].items():
        sel = [p for s, i, p in v if items is None or (s, i) in items.get(k, ())]
        if sel:
            out[k] = float(np.mean(sel))
    return out


# ---------- statistics ----------

def boot(rows, metric, models, unit, n=metrics.N_BOOT):
    return metrics.bootstrap(rows, metric, models, unit, n=n)


def below_zero(ci):
    return ci[1] < 0


def shuffled_gate(rows, unit, n=metrics.N_BOOT):
    """The shuffled-temperature gate: A_shuffled against B0 (the train mean), pooled MAE, paired.
    Beside it, report only: A_shuffled against the median of these rows' own labels, the best
    constant under MAE, so a gate fail can be told from a weak mean baseline. Decides nothing."""
    d = boot(rows, "pooled_mae", ["B0", "A_shuffled"], unit, n)["delta"]
    med = float(np.median([r["y"] for r in rows]))
    ref = [dict(r, median_ref=med) for r in rows]
    m = boot(ref, "pooled_mae", ["median_ref", "A_shuffled"], unit, n)["delta"]
    return {"delta_vs_B0": d, "pass": not below_zero(d["ci"]),
            "report_only_vs_median": {"median": med, "delta": m}}


def rec_errors(rows, m):
    """recording_id -> centred within-cell |error|; a name ending in '*' averages its draws."""
    if m.endswith("*"):
        per = [metrics.centred_errors(rows, f"{m[:-1]}{s}") for s in range(N_DRAWS)]
        return {k: float(np.mean([e[k] for e in per])) for k in per[0]}
    return metrics.centred_errors(rows, m)


def decide(rows, comparator, model, unit, delta):
    """Added after the 2 Dec code review, frozen before unlock: under SIGN_FLIP_MAX_UNITS units the exact sign-flip
    test decides whether the within-cell ΔMAE (model - comparator) is below zero; at or above
    it, the bootstrap CI does. The CI is always reported."""
    d = dict(delta)
    units_ = metrics.cell_units(rows, unit)
    if units_ < metrics.SIGN_FLIP_MAX_UNITS:
        em, ec = rec_errors(rows, model), rec_errors(rows, comparator)
        by = defaultdict(float)
        for r in rows:
            k = r["recording_id"]
            if k in em:
                by[metrics.unit_key(r, unit)] += em[k] - ec[k]
        d["sign_flip"] = metrics.sign_flip(by.values())
        d["decided_by"], d["below_zero"] = "sign flip", d["sign_flip"]["below_zero"]
    else:
        d["decided_by"], d["below_zero"] = "bootstrap CI", below_zero(d["ci"])
    return d


def is_below(d):
    """A delta dict decided by decide(), or a bare CI."""
    if isinstance(d, dict):
        return d["below_zero"] if "below_zero" in d else below_zero(d["ci"])
    return below_zero(d)


def draws_metric(rows, m):
    """Within-cell MAE; a model name ending in '*' is averaged over its N_DRAWS draw columns."""
    if m.endswith("*"):
        return float(np.mean([metrics.within_cell_mae(rows, f"{m[:-1]}{s}") for s in range(N_DRAWS)]))
    return metrics.within_cell_mae(rows, m)


def size(d, comparator_mae):
    """Practical size of a paired ΔMAE (descriptive, no pass bar): °C, % of the comparator's
    MAE, and "detectable, below label resolution" for a CI-excluding-0 gain under 0.25 °C."""
    d = dict(d)
    d["pct_of_comparator"] = 100 * d["value"] / comparator_mae if comparator_mae else None
    detectable = below_zero(d["ci"])
    d["size_note"] = ("detectable, below label resolution" if detectable and -d["value"] < LABEL_ROUNDING_C
                      else "detectable" if detectable else "not detectable")
    return d


def main_table(rows, models, name, n=metrics.N_BOOT):
    pooled_u, cell_u = units(name)
    t = {"n": len(rows), "n_cells": len(metrics.cells(rows)),
         "cell_units": metrics.cell_units(rows, cell_u), "models": {}}
    for m in models:
        e = {"pooled_mae": boot(rows, "pooled_mae", [m], pooled_u, n)[m],
             "species_mae": boot(rows, "species_mae", [m], pooled_u, n)[m],
             "within_cell_mae": boot(rows, "within_cell_mae", [m], cell_u, n)[m],
             "within_cell_slope": boot(rows, "within_cell_slope", [m], cell_u, n)[m]}
        if exp_of(name) == "exp1":
            e["recordist_mae"] = boot(rows, "recordist_mae", [m], pooled_u, n)[m]
        if m.startswith(("A", "B_", "C")):
            e["pooled_vs_B3"] = size(boot(rows, "pooled_mae", ["B3", m], pooled_u, n)["delta"],
                                     metrics.mae(rows, "B3"))
            for c in ("B1", "B3"):
                d = boot(rows, "within_cell_mae", [c, m], cell_u, n)["delta"]
                e[f"within_vs_{c}"] = size(decide(rows, c, m, cell_u, d), metrics.within_cell_mae(rows, c))
        t["models"][m] = e
    return t


def claim1(t, m):
    return "pass" if below_zero(t["models"][m]["pooled_vs_B3"]["ci"]) else "fail"


def claim2a(t, m):
    e = t["models"][m]
    if t["cell_units"] < MIN_CELL_UNITS:
        return "not established"
    return "pass" if is_below(e["within_vs_B1"]) and is_below(e["within_vs_B3"]) else "fail"


def judge_2b(shift, expected_11):
    """shift: f -> family mean shift (f = 1.0 is 0); expected_11: expected shift at f = 1.1.
    Monotone non-decreasing in f when the expected shift is positive (non-increasing when
    negative), and observed / expected at 1.1 within RATIO. Point estimates decide."""
    if not expected_11 or not np.isfinite(expected_11):
        return {"pass": False, "why": "expected shift is 0 or undefined"}
    fs = (0.9, 0.95, 1.0, 1.05, 1.1)
    v = [shift[f] for f in fs]
    sign = 1 if expected_11 > 0 else -1
    mono = all(sign * (b - a) >= 0 for a, b in zip(v, v[1:]))
    ratio = shift[1.1] / expected_11
    return {"pass": bool(mono and RATIO[0] <= ratio <= RATIO[1]), "monotone": mono, "ratio": ratio}


def verdict_2c(m_vs_b1, m_vs_bg, cell_units=MIN_CELL_UNITS):
    """Arguments: delta dicts from decide(), or bare CIs."""
    if cell_units < MIN_CELL_UNITS or not is_below(m_vs_b1):
        return "inconclusive, control too small"
    return "pass" if is_below(m_vs_bg) else "fail"


def claim2(s2a, s2b, s2c, judged):
    """Plan rule: an inconclusive 2c, or no judged family, leaves claim 2 "not established"
    on that file, neither passed nor failed, whatever 2a and 2b say."""
    if s2c.startswith("inconclusive") or not judged:
        return "not established"
    return combine([s2a, s2b, s2c])


def combine(states):
    """Several pass/fail/not established results that must all hold."""
    if any(s == "fail" for s in states):
        return "fail"
    if all(s == "pass" for s in states) and states:
        return "pass"
    return "not established"


# ---------- B2 reference slope ----------

def b2_slope_ci(split="exp1_fold1", n=metrics.N_BOOT, seed=0):
    """Exp1 B2 within-family slope with a person bootstrap CI. Rates are computed once with the
    full-train bands, then the group-demeaned family slope is refitted on each resample (an
    approximation: bands are not refitted per resample)."""
    rows = baselines.load_rows()
    windows = baselines.song_windows()
    tr_rows, _ = baselines.populations(split, rows, windows, "val")
    acs = baselines.load_acs({r["recording_id"] for r in tr_rows}, windows)
    b2 = baselines.fit_b2(tr_rows, acs, "species", baselines.fit_b1(tr_rows))
    pts = [dict(r, x=b2.banded(r)) for r in tr_rows]
    pts = [p for p in pts if p["x"] is not None]

    def slopes(rs):
        by = defaultdict(list)
        for r in rs:
            by[(r["family"], r["species"])].append((r["x"], r["y"]))
        num, den = defaultdict(float), defaultdict(float)
        for (fam, _), v in by.items():
            x, y = np.array([a for a, _ in v]), np.array([b for _, b in v])
            num[fam] += float(np.sum((x - x.mean()) * (y - y.mean())))
            den[fam] += float(np.sum((x - x.mean()) ** 2))
        return {f: num[f] / den[f] for f in den if den[f] > 1e-9}

    point = slopes(pts)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n):
        for f, v in slopes(metrics.resample(pts, "person", rng)).items():
            draws[f].append(v)
    return {f: {"value": v, "ci": [float(np.percentile(draws[f], c)) for c in metrics.CI]} for f, v in point.items()}


def judged_families(name, part, records, wins, b2):
    ids = population(name, part, records, wins)
    count = defaultdict(int)
    for k in ids:
        count[records[k]["family"]] += 1
    return sorted(f for f, c in count.items() if c >= JUDGED_MIN and f in b2 and b2[f]["ci"][0] > 0)


# ---------- report ----------

def scored_rows(name, part, records):
    path = baselines.OUT / f"{name}_{part}_predictions.csv"
    rows = []
    for r in csv.DictReader(open(path)):
        rec = records[r["recording_id"]]
        row = {k: rec[k] for k in ("recording_id", "species", "genus", "family", "person", "group", "native_sr")}
        row["y"] = float(r["y"])
        for m in baselines.MODELS:
            if r.get(m) not in (None, ""):
                row[m] = float(r[m])
        rows.append(row)
    return rows


def stretch_2b(rows, preds, family, expected_slope, b2_slope, prefix="time"):
    """Family mean shift per factor, against the processed f = 1.0, and the expected shift."""
    fam = [r for r in rows if r["family"] == family]
    ref = rec_mean(preds, f"{prefix}_1.0")
    shift = {1.0: 0.0}
    for f in st.GATE + st.EXTRA:
        if (f"{prefix}_{f}", "song") in preds:
            m = rec_mean(preds, f"{prefix}_{f}")
            shift[f] = float(np.mean([m[r["recording_id"]] - ref[r["recording_id"]] for r in fam]))
    exp = {f: expected_slope * b2_slope * math.log(f) for f in shift}
    return shift, exp


def reliability(rows, cols, preds_by_col, wins, val_std=None):
    """Exploratory, point values and n only."""
    out = {}
    for c in cols:
        rs = [r for r in rows if c in r]
        e = {}
        bins = defaultdict(list)
        for r in rs:
            bins[int(r["y"] // 5) * 5].append(abs(r[c] - r["y"]))
        e["error_by_5C"] = {f"{b} to {b + 5}": {"mae": float(np.mean(v)), "n": len(v), "flag_small": len(v) < 20}
                            for b, v in sorted(bins.items())}
        y = np.array([r["y"] for r in rs])
        p = np.array([r[c] for r in rs])
        e["slope_pred_on_truth"] = float(np.polyfit(y, p, 1)[0]) if len(rs) > 1 else None
        by_sp = defaultdict(list)
        for r in rs:
            by_sp[r["species"]].append(abs(r[c] - r["y"]))
        e["species"] = {s: {"mae": float(np.mean(v)), "n": len(v)} for s, v in by_sp.items() if len(v) >= 20}
        preds = preds_by_col.get(c)
        if preds is not None:
            per = preds[("raw", "song")]
            std = {k: float(np.std([p for _, _, p in v])) for k, v in per.items()}
            err = [abs(r[c] - r["y"]) for r in rs if r["recording_id"] in std]
            sd = [std[r["recording_id"]] for r in rs if r["recording_id"] in std]
            from scipy.stats import spearmanr
            e["consistency"] = {"median_window_std": float(np.median(sd)),
                                "spearman_std_vs_error": float(spearmanr(sd, err).statistic)}
            long = [r for r in rs if len(per.get(r["recording_id"], [])) >= 4]
            e["listening"] = {"n": len(long)}
            for k in (1, 2, 4, "all"):
                col = f"_k{k}"
                for r in long:
                    v = [p for _, _, p in per[r["recording_id"]]]
                    r[col] = float(np.mean(v if k == "all" else v[:k]))
                e["listening"][str(k)] = {"pooled_mae": metrics.mae(long, col) if long else None,
                                          "within_cell_mae": metrics.within_cell_mae(long, col) if long else None}
            if val_std is not None and c in val_std:
                th = val_std[c]
                hi = [abs(r[c] - r["y"]) for r in rs if std.get(r["recording_id"], 0) > th]
                lo = [abs(r[c] - r["y"]) for r in rs if std.get(r["recording_id"], 0) <= th]
                e["disagreement"] = {"threshold_from_val": th,
                                     "above": {"mae": float(np.mean(hi)) if hi else None, "share": len(hi) / len(rs)},
                                     "at_or_below": {"mae": float(np.mean(lo)) if lo else None}}
        out[c] = e
    out["conditions"] = condition_table(rows, cols, wins)
    return out


def condition_table(rows, cols, wins_stats):
    """Error by recording condition bins (label-free stats from clips.csv)."""
    feats = {}
    for r in rows:
        s = wins_stats.get(r["recording_id"])
        if not s:
            continue
        feats[r["recording_id"]] = {
            "native_rate": rate_bin(r["native_sr"]),
            "song_windows": ("1" if s["n"] == 1 else "2 to 3" if s["n"] <= 3 else "4 to 7" if s["n"] <= 7 else "8 and up"),
            "any_clipping": "yes" if s["clip"] > 0 else "no",
            "excess_db": s["excess"], "silence": s["silence"], "rhythm": s.get("rhythm")}
    out = {}
    for key in ("native_rate", "song_windows", "any_clipping"):
        out[key] = {}
        for c in cols:
            by = defaultdict(list)
            for r in rows:
                if c in r and r["recording_id"] in feats:
                    by[feats[r["recording_id"]][key]].append(abs(r[c] - r["y"]))
            out[key][c] = {b: {"mae": float(np.mean(v)), "n": len(v)} for b, v in sorted(by.items())}
    for key in ("excess_db", "silence", "rhythm"):
        vals = [f[key] for f in feats.values() if f[key] is not None]
        if len(vals) < 3:
            continue
        cuts = np.percentile(vals, [100 / 3, 200 / 3])
        out[key] = {"tercile_cuts": [float(x) for x in cuts]}
        for c in cols:
            by = defaultdict(list)
            for r in rows:
                f = feats.get(r["recording_id"])
                if c in r and f and f[key] is not None:
                    by[int(np.searchsorted(cuts, f[key]))].append(abs(r[c] - r["y"]))
            out[key][c] = {["low", "mid", "high"][b]: {"mae": float(np.mean(v)), "n": len(v)} for b, v in sorted(by.items())}
    return out


def rate_bin(native_sr):
    if not native_sr:
        return "unknown"
    sr = int(native_sr)
    return ("under 44.1" if sr < 44_100 else "44.1/48" if sr <= 48_000 else "above 48, under 96" if sr < 96_000
            else "96" if sr == 96_000 else "above 96, under 192" if sr < 192_000 else "192 and up")


def window_stats(clips, ids, with_rhythm=True):
    """recording_id -> mean excess dB and silence of song windows, any clipping, window count,
    and rhythm strength (median env autocorrelation peak, 2 to 300 Hz)."""
    sr = md._song_rule()
    rows = list(csv.DictReader(open(clips)))
    ids = set(ids)
    by = defaultdict(list)
    for r, k in zip(rows, sr.kinds(rows)):
        if k == "song" and r["recording_id"] in ids:
            by[r["recording_id"]].append(r)
    out = {}
    for k, v in by.items():
        out[k] = {"n": len(v), "excess": float(np.mean([float(r["excess_p99_db"]) for r in v])),
                  "silence": float(np.mean([float(r["digital_silence_frac"]) for r in v])),
                  "clip": max(float(r["clip_frac"]) for r in v)}
    if with_rhythm:
        windows = {k: [(int(r["shard"]), int(r["index"])) for r in v] for k, v in by.items()}
        acs = baselines.load_acs(set(windows), windows)
        a, b = int(baselines.ENV_SR / 300), int(baselines.ENV_SR / 2)
        for k, v in acs.items():
            if v:
                out[k]["rhythm"] = float(np.median([float(np.max(x[a:b + 1])) for x in v]))
    return out


def report(part, runs_dir, smoke=False, n_boot=metrics.N_BOOT, with_rhythm=True):
    baselines.check_lock(part)
    runs_dir = Path(runs_dir)
    manifest = train.read_manifest(runs_dir)
    records = baselines.load_rows()
    resolved, missing, infos, base_fps = {}, [], {}, {}
    for name in FILES:
        fp = baselines.OUT / f"{name}_{part}_fingerprints.json"
        if fp.exists():
            base_fps[name] = json.loads(fp.read_text())
        for stem, col in expected_runs(name).items():
            r = resolve(manifest, stem, smoke)
            if r and (runs_dir / r["run"] / f"pred_{part}.csv").exists():
                resolved[(name, col)] = r
                infos[(name, col)] = json.loads((runs_dir / r["run"] / "run.json").read_text())
            else:
                missing.append(stem)
    check_fingerprints(infos, base_fps)
    check_live(records, infos, base_fps)
    files = [f for f in FILES if f in base_fps]
    tables, claims, explore, ws_rows = {}, {}, {}, []
    rows_by_file, preds = {}, {}
    replaced = sorted(r["run"] for r in resolved.values() if r["replaced"])
    unstable = sorted(r["run"] for r in resolved.values() if r["unstable"])
    if part == "test":
        b2 = json.loads(JUDGED.read_text())["b2_reference"]
    else:
        b2 = b2_slope_ci(n=n_boot) if any(f in CONTROL_FILES for f in files) else {}

    for name in files:
        rows = scored_rows(name, part, records)
        ids = {r["recording_id"] for r in rows}
        cols = []
        for (f, col), r in resolved.items():
            if f != name or col in ("bg", "matched"):
                continue
            p = read_preds(runs_dir / r["run"], part)
            preds[(name, col)] = p
            m = rec_mean(p)
            if set(m) != ids:
                raise SystemExit(f"{r['run']} has predictions for {len(m)} recordings, the scored list has {len(ids)}")
            for row in rows:
                row[col] = m[row["recording_id"]]
            cols.append(col)
        rows_by_file[name] = rows
        models = [m for m in baselines.MODELS if rows and m in rows[0]] + sorted(c for c in cols if c != "A_shuffled")
        tables[name] = main_table(rows, models, name, n_boot)
        if "A_shuffled" in cols:
            tables[name]["shuffled_gate"] = shuffled_gate(rows, units(name)[0], n_boot)
        if name in CONTROL_FILES:
            sec = {}
            cell_u = units(name)[1]
            if "B_s0" in cols and "A_s0" in cols:
                sec["B_vs_A_within"] = boot(rows, "within_cell_mae", ["A_s0", "B_s0"], cell_u, n_boot)["delta"]
            if "C_s0" in cols and "A_s0" in cols:
                sec["C_vs_A_pooled"] = boot(rows, "pooled_mae", ["A_s0", "C_s0"], units(name)[0], n_boot)["delta"]
                sec["C_vs_A_within"] = boot(rows, "within_cell_mae", ["A_s0", "C_s0"], cell_u, n_boot)["delta"]
            tables[name]["secondary"] = sec
        wins = md.clip_windows(runs_dir / next(r["run"] for (f, _), r in resolved.items() if f == name) / "clips.csv") \
            if any(f == name for f, _ in resolved) else {}
        stats = window_stats(baselines.DATA / "clips.csv", ids, with_rhythm)
        val_std = None
        if part == "test":
            val_std = {}
            for col in cols:
                vp = runs_dir / resolved[(name, col)]["run"] / "pred_val.csv"
                if vp.exists():
                    per = read_preds(runs_dir / resolved[(name, col)]["run"], "val")[("raw", "song")]
                    val_std[col] = float(np.median([np.std([p for _, _, p in v]) for v in per.values()]))
        explore[name] = reliability(rows, [c for c in ("A_s0", "B_s0", "C_s0", "B3") if c in cols or c == "B3"],
                                    {c: preds.get((name, c)) for c in ("A_s0", "B_s0", "C_s0")}, stats, val_std)
        if name in CONTROL_FILES and "A_s0" in cols and "B_s0" in cols:
            by_sp = defaultdict(list)
            for r in rows:
                by_sp[r["species"]].append(r)
            for sp in sorted(by_sp, key=lambda s: -len(by_sp[s]))[:6]:
                ws_rows += [(name, sp, r["recording_id"], r["y"], r["A_s0"], r["B_s0"]) for r in by_sp[sp]]
        claims[name] = file_claims(name, part, rows, tables[name], cols, preds, resolved, runs_dir, records,
                                   wins, b2, n_boot)

    if all(f"exp1_fold{i}" in rows_by_file and "A_s0" in rows_by_file[f"exp1_fold{i}"][0] for i in range(1, 6)):
        pooled = []
        for i in range(1, 6):
            pooled += [dict(r, A=r["A_s0"]) for r in rows_by_file[f"exp1_fold{i}"]]
        tables["exp1_pooled"] = main_table(pooled, [m for m in baselines.MODELS if m in pooled[0]] + ["A"],
                                           "exp1_pooled", n_boot)
    claims["experiments"] = experiment_claims(tables, claims)
    practical = practical_size(records)

    out = OUT / part
    out.mkdir(parents=True, exist_ok=True)
    meta = {"eval": part, "smoke": smoke, "runs_dir": str(runs_dir), "missing_runs": missing,
            "replaced_runs": replaced, "kept_unstable_runs": unstable, "n_replaced": len(replaced),
            "label_rounding_reference_c": LABEL_ROUNDING_C,
            "label_rounding_note": "MAE added by rounding to whole degrees if rounding errors are uniform; "
                                   "a reference point, not a floor and not a test of practical size",
            "practical_size": practical, "b2_reference": b2}
    (out / "tables.json").write_text(json.dumps({"meta": meta, "tables": tables}, indent=1))
    (out / "claims.json").write_text(json.dumps({"meta": meta, "claims": claims}, indent=1))
    (out / "exploratory.json").write_text(json.dumps(
        {"note": "exploratory: point values and n only, no claims", "files": explore}, indent=1))
    with open(out / "within_species.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "species", "recording_id", "y", "A_s0", "B_s0"])
        w.writerows(ws_rows)
    return {"tables": tables, "claims": claims, "meta": meta}


def file_claims(name, part, rows, table, cols, preds, resolved, runs_dir, records, wins, b2, n_boot):
    seeds = [s for s in SEEDS if f"A_s{s}" in cols]
    need = SEEDS if (name in CONTROL_FILES) else (0,)
    c = {"seeds_present": seeds, "claim1": {}, "claim2a": {}}
    for s in need:
        col = f"A_s{s}"
        c["claim1"][col] = claim1(table, col) if col in cols else "not established"
        c["claim2a"][col] = claim2a(table, col) if col in cols else "not established"
    if name not in CONTROL_FILES:
        return c
    # 2b
    judged = (json.loads(JUDGED.read_text())["families"][name] if part == "test"
              else judged_families(name, part, records, wins, b2))
    c["claim2b"] = {"judged_families": judged, "by_seed": {}}
    for s in need:
        col = f"A_s{s}"
        p = preds.get((name, col))
        if p is None or ("time_1.0", "song") not in p:
            c["claim2b"]["by_seed"][col] = {"state": "not established", "why": "no stretch predictions"}
            continue
        fams = {}
        for fam in judged:
            fr = [r for r in rows if r["family"] == fam]
            slope = metrics.within_cell_slope(fr, col)
            shift, exp = stretch_2b(rows, p, fam, slope, b2[fam]["value"])
            fams[fam] = dict(judge_2b(shift, exp[1.1]), shift=shift, expected=exp, cnn_within_slope=slope)
            if s == 0:
                fams[fam]["controls"] = stretch_controls(rows, p, fam)
        state = ("not established" if not judged else "pass" if all(v["pass"] for v in fams.values()) else "fail")
        c["claim2b"]["by_seed"][col] = {"state": state, "families": fams}
    # 2c
    c["claim2c"] = control_2c(name, part, rows, preds, resolved, runs_dir, wins, n_boot)
    for s in need:
        col = f"A_s{s}"
        c.setdefault("claim2", {})[col] = claim2(c["claim2a"][col], c["claim2b"]["by_seed"].get(col, {}).get(
            "state", "not established"), c["claim2c"]["state"], judged)
    # C's own stretch response, reported only, never compared with A
    pc = preds.get((name, "C_s0"))
    if pc is not None and ("time_1.0", "song") in pc:
        c["C_stretch_reported_only"] = {fam: stretch_2b(rows, pc, fam, 1.0, 1.0)[0] for fam in judged}
    return c


def stretch_controls(rows, p, fam):
    fr = [r["recording_id"] for r in rows if r["family"] == fam]
    raw, ref = rec_mean(p), rec_mean(p, "time_1.0")
    out = {"processing_shift": float(np.mean([ref[k] - raw[k] for k in fr]))}
    for prefix in ("crop", "freq"):
        if (f"{prefix}_1.0", "song") in p:
            base = rec_mean(p, f"{prefix}_1.0")
            out[prefix] = {}
            for f in st.GATE + (st.EXTRA if prefix == "crop" else ()):
                m = rec_mean(p, f"{prefix}_{f}")
                out[prefix][str(f)] = float(np.mean([m[k] - base[k] for k in fr]))
    return out


def control_2c(name, part, rows, preds, resolved, runs_dir, wins, n_boot):
    res = {}
    if (name, "matched") not in resolved or (name, "bg") not in resolved:
        return {"state": "not established", "why": "control runs missing"}
    run_wins = md.clip_windows(runs_dir / resolved[(name, "matched")]["run"] / "clips.csv")
    both = set(both_ids(name, part, None, run_wins) if part == "test" else
               [k for k in (r["recording_id"] for r in rows) if run_wins[k]["low_song"]])
    mp = read_preds(runs_dir / resolved[(name, "matched")]["run"], part)
    gp = read_preds(runs_dir / resolved[(name, "bg")]["run"], part)
    ap = preds.get((name, "A_s0"))
    brows = [dict(r) for r in rows if r["recording_id"] in both]
    for s in range(N_DRAWS):
        m = md.matched({k: run_wins[k] for k in both}, seed=s)
        song = {k: {(a, b) for a, b, _ in v["song"]} for k, v in m.items()}
        low = {k: {(a, b) for a, b, _ in v["low_song"]} for k, v in m.items()}
        cols = {"M": rec_mean(mp, items=song), "G": rec_mean(gp, "raw", "low_song", items=low)}
        if ap is not None and ("raw", "low_song") in ap:
            cols["P"] = rec_mean(ap, "raw", "low_song", items=low)
            cols["S"] = rec_mean(ap, items=song)
        for r in brows:
            for c, v in cols.items():
                r[f"{c}{s}"] = v[r["recording_id"]]
    cell_u = units(name)[1]
    res["n_recordings"] = len(brows)
    res["n_cells"] = len(metrics.cells(brows))
    res["n_units"] = len({metrics.unit_key(r, cell_u) for r in brows})
    res["cell_units"] = metrics.cell_units(brows, cell_u)
    pre = boot(brows, draws_metric, ["B1", "M*"], cell_u, n_boot)
    main = boot(brows, draws_metric, ["G*", "M*"], cell_u, n_boot)
    res["matched_vs_B1"] = decide(brows, "B1", "M*", cell_u, pre["delta"])
    res["matched_vs_lowsong"] = decide(brows, "G*", "M*", cell_u, main["delta"])
    res["within_cell_mae"] = {"B1": pre["B1"], "matched": pre["M*"], "low_song_cnn": main["G*"]}
    res["state"] = verdict_2c(res["matched_vs_B1"], res["matched_vs_lowsong"], res["cell_units"])
    for k in ("matched", "bg"):
        info = json.loads((runs_dir / resolved[(name, k)]["run"] / "run.json").read_text())
        res[f"{k}_train_windows"] = info["train_windows"]
    if "P0" in (brows[0] if brows else {}):
        res["probe_A_on_low_song_reported_only"] = {
            "within_cell_mae": {m: draws_metric(brows, m) for m in ("P*", "S*", "B1")},
            "within_cell_slope": {m: float(np.mean([metrics.within_cell_slope(brows, f"{m}{s}") for s in range(N_DRAWS)]))
                                  for m in ("P", "S")},
            "low_song_minus_song": boot(brows, draws_metric, ["S*", "P*"], cell_u, n_boot)["delta"]}
    res["selection"] = {"A_s0_on_both_pooled_mae": metrics.mae(brows, "A_s0") if "A_s0" in rows[0] else None,
                        "A_s0_on_all_pooled_mae": metrics.mae(rows, "A_s0") if "A_s0" in rows[0] else None}
    return res


STATES = ("pass", "fail", "not established")


def gate_claims(out, gate):
    """The shuffled-temperature gate (exp1_fold1): a fail blocks every claim (the write-up
    stops until the leak is found); a missing gate leaves no claim passed."""
    state = "missing" if gate is None else "pass" if gate["pass"] else "fail"

    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if v in STATES:
            if state == "fail":
                return "blocked: label leak"
            if state == "missing" and v == "pass":
                return "not established"
        return v
    res = walk(out)
    res["shuffled_gate"] = state
    return res


def experiment_claims(tables, claims):
    out = {}
    if "exp1_pooled" in tables:
        t = tables["exp1_pooled"]
        f1 = claims.get("exp1_fold1", {})
        out["exp1"] = {"claim1": combine([claim1(t, "A")] + list(f1.get("claim1", {}).values())),
                       "claim2a_pooled": claim2a(t, "A"),
                       "claim2_on_exp1_fold1": combine(list(f1.get("claim2", {}).values()))}
    else:
        out["exp1"] = {"claim1": "not established", "why": "pooled table needs seed 0 of all 5 folds"}
    d0 = claims.get("exp2_draw0")
    if not d0 or "A_s0" not in tables["exp2_draw0"]["models"]:
        out["exp2"] = {"claim1": "not established", "claim2": "not established", "why": "draw 0 seed 0 missing"}
    else:
        sign0 = np.sign(tables["exp2_draw0"]["models"]["A_s0"]["pooled_vs_B3"]["value"])
        agree = [np.sign(tables[d]["models"]["A_s0"]["pooled_vs_B3"]["value"]) == sign0
                 for d in ("exp2_draw1", "exp2_draw2") if d in tables and "A_s0" in tables[d]["models"]]
        draws_ok = "pass" if len(agree) == 2 and all(agree) else "fail" if len(agree) == 2 else "not established"
        out["exp2"] = {"claim1": combine(list(d0["claim1"].values()) + [draws_ok]),
                       "draws_agree_in_sign": draws_ok,
                       "claim2": combine(list(d0.get("claim2", {}).values()))}
    out["exp3"] = {f: {"claim1": combine(list(claims[f]["claim1"].values())),
                       "claim2": combine(list(claims[f].get("claim2", {}).values())) if f in CONTROL_FILES else "n/a",
                       "weak_evidence": f == "exp3_tettigoniidae"}
                   for f in FILES if f.startswith("exp3") and f in claims}
    return gate_claims(out, tables.get("exp1_fold1", {}).get("shuffled_gate"))


def practical_size(records):
    """Median between-session spread within train cells: the std of leak-group mean
    temperatures in each (species, recordist) cell with 2 or more groups, exp1_fold1 train."""
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(md.SPLITS / "exp1_fold1.csv"))}
    rows = [records[k] for k, s in split.items() if s == "train" and k in records]
    spreads = []
    for v in metrics.cells(rows).values():
        g = defaultdict(list)
        for r in v:
            g[r["group"]].append(r["y"])
        spreads.append(float(np.std([np.mean(x) for x in g.values()])))
    return {"median_within_cell_session_spread_c": float(np.median(spreads)) if spreads else None,
            "n_cells": len(spreads)}


# ---------- evaluation lists ----------

def write_lists():
    """Label-free: the both-lists of the 3 control files and the judged families (B2 CI from
    exp1_fold1 train labels, which include some Exp2 and Exp3 test recordings: by design)."""
    records = baselines.load_rows()
    wins = md.clip_windows(baselines.DATA / "clips.csv")
    b2 = b2_slope_ci()
    judged = {}
    for name in CONTROL_FILES:
        ids = [k for k in population(name, "test", records, wins) if wins[k]["low_song"]]
        with open(SCORED / f"{name}_both.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["recording_id"])
            w.writerows([[k] for k in ids])
        judged[name] = judged_families(name, "test", records, wins, b2)
    JUDGED.write_text(json.dumps({"b2_reference": b2, "families": judged}, indent=1))
    return judged


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--run", required=True)
    p.add_argument("--eval", default="val", choices=("val", "test"))
    p.add_argument("--stretch", choices=("gate", "full"), default=None)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--checkpoint", choices=CHECKPOINTS, default="last")
    r = sub.add_parser("report")
    r.add_argument("--eval", default="val", choices=("val", "test"))
    r.add_argument("--runs", default=str(train.OUT))
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--boot", type=int, default=metrics.N_BOOT)
    sub.add_parser("lists")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        print(predict(Path(a.run), a.eval, a.stretch, a.probe, a.device, checkpoint=a.checkpoint),
              "predictions written")
    elif a.cmd == "report":
        res = report(a.eval, a.runs, a.smoke, a.boot)
        print(json.dumps(res["claims"]["experiments"], indent=1))
    else:
        print(json.dumps(write_lists(), indent=1))


if __name__ == "__main__":
    main()
