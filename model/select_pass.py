"""Checkpoint selection on a run's saved passes (train_flagship's passes/pNN_val.npz), CPU only.

    uv run --offline python -m model.select_pass data/.cache/flagship/T0 [--splits 200] [--out sel.json] \
        [--half-from data/.cache/flagship/T5]

Reads run.json, history.jsonl and every pass's val predictions, checking each file against the sha256 recorded
in history.jsonl. Labels are the ones the trainer wrote beside its predictions, from the records it trained
with, for the cache's val recordings only (the cache refuses a test part; no test row is ever read).

Primary measure, from the run's task: temperature (task both or temperature) = recordist-balanced error, lower
is better; naming = recordist-balanced top-1, higher is better (species-balanced reported alongside). A
recordist is a person, with every name holding "Poveda" counted as one (val's largest recordist).
Top-1 is the argmax of the mean logits plus the log prior, as the scorer ranks.

Frozen rule (train_method_plan.md, amendment B): trailing mean over SMOOTH_N passes that never reaches back
across a stage boundary or a learning-rate restart (it shrinks to the passes inside the current stage);
- retrospective selection: the pass with the best smoothed value over the whole run, any stage;
- live stopping, simulated: armed in the final stage only for a multi-stage schedule (patience counted from
  that stage's start), from the end of warmup (pass 0's end) for the single schedule; it stops when the
  smoothed value has not improved by MIN_DELTA for PATIENCE passes, and restores the best smoothed pass seen
  while armed. Without a stop it restores the same at the run's end.
Cross-fit: SPLITS random halvings of val's recordists. A rule chooses a pass on one half's curve and is scored
(unsmoothed) on the other half, then the halves swap. Rules: final pass, retrospective, live. Reported: the
mean score per rule, the mean gain over the final pass (positive = better), the share of choices with a gain,
and live stopping's cost against retrospective selection (positive = live is worse); the same cost on full val
in "live".

Fixed halves (for T5, whose --lr-plateau scheduler watched half A only): half A is the recordist list in run.json
(settings half_a; --half-from takes it from another run, so T0 and T1 are read on T5's own halves), half B its
complement among val's recordists. On each half: every measure at the final pass, and at the retrospective and
live passes chosen on the full val and on the other half (so a half-B read never sees half B in selection).

Writes JSON to stdout, or to --out.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from model.train_flagship import HALF_SEED, MIN_DELTA, _balanced, correct, file_sha, half_a, recordist

SMOOTH_N, PATIENCE, SPLITS = 3, 4, 200


# ---------- measures ----------

def measures(arr):
    """Full-val measures of one pass: temperature and naming, pooled, species- and recordist-balanced."""
    err = np.abs(arr["T"] - arr["y"])
    ok = correct(arr).astype(float)
    units = [recordist(p) for p in arr["person"]]
    return {"pooled_mae": float(err.mean()), "species_mae": _balanced(err, arr["species"]),
            "recordist_mae": _balanced(err, units), "top1": float(ok.mean()),
            "species_top1": _balanced(ok, arr["species"]), "recordist_top1": _balanced(ok, units)}


# ---------- the rule ----------

def smooth(curve, segment, n=SMOOTH_N):
    """Trailing mean over up to n passes, never reaching back past the start of the pass's segment."""
    out = np.empty(len(curve))
    for i in range(len(curve)):
        j = i
        while j > 0 and i - j + 1 < n and segment[j - 1] == segment[i]:
            j -= 1
        out[i] = np.mean(curve[j:i + 1])
    return out


def retrospective(sm):
    """Best smoothed pass (lower is better), earliest on ties."""
    return int(np.argmin(sm))


def live_stop(sm, armed_from, delta, patience=PATIENCE):
    """(stop pass or None, restored pass). Lower is better."""
    best, bad = np.inf, 0
    for i in range(armed_from, len(sm)):
        if sm[i] <= best - delta:
            best, bad = sm[i], 0
        else:
            bad += 1
            if bad >= patience:
                return i, armed_from + int(np.argmin(sm[armed_from:i + 1]))
    return None, armed_from + int(np.argmin(sm[armed_from:]))


def armed_start(stages, schedule):
    """Multi-stage: the final stage's first pass. Single: pass 0 (warmup is a quarter of a pass, so every pass
    ends after it)."""
    return 0 if schedule == "single" else stages.index(max(stages))


# ---------- the run ----------

def load(run):
    run = Path(run)
    info = json.loads((run / "run.json").read_text())
    hist = [json.loads(x) for x in (run / "history.jsonl").read_text().splitlines() if x.strip()]
    if hist and "val_file" not in hist[-1] and info["settings"].get("val") and len(hist) > 1:
        hist = hist[:-1]                    # a run stopped "unstable" logs its last pass without the val read
    if not hist or any("val_file" not in h for h in hist):
        raise SystemExit(f"{run}: every pass needs its saved val predictions (a run with per-pass saves)")
    arrs = []
    for h in hist:
        p = run / h["val_file"]
        if file_sha(p) != h["val_sha"]:
            raise SystemExit(f"{p} does not match the sha256 in history.jsonl")
        with np.load(p, allow_pickle=False) as z:
            arrs.append({k: z[k] for k in z.files})
    for a in arrs[1:]:
        for k in ("ids", "species", "person", "y", "species_list"):
            if not np.array_equal(a[k], arrs[0][k]):
                raise SystemExit(f"{run}: the passes' val recordings or labels differ ({k})")
    return info, hist, arrs


def unit_matrix(arrs, kind):
    """passes x recordists: each recordist's mean error or top-1 at each pass, and the recordist names."""
    units = np.array([recordist(p) for p in arrs[0]["person"]])
    names = np.unique(units)
    idx = np.searchsorted(names, units)
    cnt = np.bincount(idx, minlength=len(names))
    rows = []
    for a in arrs:
        v = np.abs(a["T"] - a["y"]) if kind == "temperature" else correct(a).astype(float)
        rows.append(np.bincount(idx, v, minlength=len(names)) / cnt)
    return np.array(rows), names, idx


def species_top1(ok, sp_idx, mask):
    n = np.bincount(sp_idx[mask])
    s = np.bincount(sp_idx[mask], ok[mask].astype(float), minlength=len(n))
    return float(np.mean(s[n > 0] / n[n > 0]))


def cross_fit(U, segment, armed_from, kind, splits=SPLITS, seed=0, ok=None, sp_idx=None, unit_idx=None):
    """U: passes x recordists (raw, natural units). Returns per rule the mean score on the scoring half, the mean
    gain over the final pass (positive = better), the share of choices with a gain; with ok (passes x recordings
    correct) also the species-balanced top-1 on the scoring half."""
    sign = 1.0 if kind == "temperature" else -1.0       # rule works on lower-is-better
    delta = MIN_DELTA[kind]
    P, n = U.shape
    if n < 2:
        raise SystemExit("the cross-fit needs at least two val recordists")
    rng = np.random.default_rng((seed, 1))
    rules = ("final", "retrospective", "live")
    score = {r: [] for r in rules}
    sp = {r: [] for r in rules}
    for _ in range(splits):
        perm = rng.permutation(n)
        halves = (perm[:n // 2], perm[n // 2:])
        for choose, judge in (halves, halves[::-1]):
            sm = smooth(sign * U[:, choose].mean(1), segment)
            pick = {"final": P - 1, "retrospective": retrospective(sm),
                    "live": live_stop(sm, armed_from, delta)[1]}
            judged = U[:, judge].mean(1)
            rows = np.isin(unit_idx, judge) if ok is not None else None
            for r in rules:
                score[r].append(judged[pick[r]])
                if ok is not None:
                    sp[r].append(species_top1(ok[pick[r]], sp_idx, rows))
    out = {}
    for r in rules:
        s = np.array(score[r])
        gain = sign * (np.array(score["final"]) - s)
        out[r] = {"score": float(s.mean()), "gain_vs_final": float(gain.mean()),
                  "share_gain_positive": float(np.mean(gain > 0))}
        if ok is not None:
            out[r]["species_top1"] = float(np.mean(sp[r]))
            out[r]["species_top1_gain_vs_final"] = float(np.mean(np.array(sp[r]) - np.array(sp["final"])))
    out["live_cost_vs_retrospective"] = float(np.mean(sign * (np.array(score["live"]) -
                                                              np.array(score["retrospective"]))))
    out["splits"] = splits
    return out


def subset(arr, units):
    """The recordings of arr whose recordist is in units."""
    m = np.isin([recordist(p) for p in arr["person"]], list(units))
    return {k: (v[m] if k in ("ids", "species", "person", "y", "T", "logits") else v) for k, v in arr.items()}


def halves(info, arrs, half_from=None):
    """(half A, half B) recordist lists: A from run.json (or half_from's run.json), B the rest of val's."""
    src = json.loads((Path(half_from) / "run.json").read_text()) if half_from else info
    a = src["settings"].get("half_a")
    if a is None:                           # a run from before the list was stored: the same seeded rule
        a = half_a(arrs[0]["person"], src["settings"].get("half_seed", HALF_SEED))
    units = {recordist(p) for p in arrs[0]["person"]}
    if not set(a) <= units:
        raise SystemExit("half A names recordists outside this run's val")
    return sorted(a), sorted(units - set(a))


def choose(arrs, kind, stages, armed):
    """(retrospective pass, live pass) chosen on these arrays."""
    sign = 1.0 if kind == "temperature" else -1.0
    sm = smooth(np.array([sign * measures(a)[_key(kind)] for a in arrs]), stages)
    return retrospective(sm), live_stop(sm, armed, MIN_DELTA[kind])[1]


def _key(kind):
    return "recordist_mae" if kind == "temperature" else "recordist_top1"


def half_report(arrs, hist, kind, stages, armed, hs):
    full = choose(arrs, kind, stages, armed)
    out = {}
    for name, units, other in (("A", hs[0], hs[1]), ("B", hs[1], hs[0])):
        sub = [subset(a, units) for a in arrs]
        on_other = choose([subset(a, other) for a in arrs], kind, stages, armed)

        def at(i):
            return {"pass_index": i, "stage": hist[i]["stage"], "pass": hist[i]["pass"], **measures(sub[i])}
        out[name] = {"recordists": list(units), "n_val": int(len(sub[0]["ids"])), "final": at(len(arrs) - 1),
                     "retrospective_on_full": at(full[0]), "live_on_full": at(full[1]),
                     "retrospective_on_other_half": at(on_other[0]), "live_on_other_half": at(on_other[1])}
    return out


def select(run, splits=SPLITS, seed=0, half_from=None):
    info, hist, arrs = load(run)
    s = info["settings"]
    kind = "naming" if s.get("task") == "naming" else "temperature"
    schedule = s.get("schedule", "stages")
    stages = [h["stage"] for h in hist]
    sign = 1.0 if kind == "temperature" else -1.0
    key = _key(kind)
    full = [measures(a) for a in arrs]
    sm = smooth(sign * np.array([m[key] for m in full]), stages)
    armed = armed_start(stages, schedule)
    retro = retrospective(sm)
    stop, live = live_stop(sm, armed, MIN_DELTA[kind])
    final = len(arrs) - 1

    def at(i):
        return {"pass_index": i, "stage": hist[i]["stage"], "pass": hist[i]["pass"], **full[i]}

    U, _, unit_idx = unit_matrix(arrs, kind)
    extra = {}
    if kind == "naming":
        names = np.unique(arrs[0]["species"])
        extra = {"ok": np.array([correct(a) for a in arrs]),
                 "sp_idx": np.searchsorted(names, arrs[0]["species"])}
    return {"run": str(run), "task": s.get("task", "both"), "primary": key, "schedule": schedule,
            "min_delta": MIN_DELTA[kind], "smooth": SMOOTH_N, "patience": PATIENCE,
            "n_val": int(len(arrs[0]["ids"])), "n_recordists": int(U.shape[1]),
            "passes": [dict(at(i), smoothed=float(sign * sm[i])) for i in range(len(arrs))],
            "final": at(final), "retrospective": at(retro),
            "live": {"armed_from": armed, "stop": stop, "restored": at(live),
                     "cost_vs_retrospective": float(sign * (full[live][key] - full[retro][key]))},
            "cross_fit": cross_fit(U, stages, armed, kind, splits, seed, unit_idx=unit_idx, **extra),
            "halves": half_report(arrs, hist, kind, stages, armed, halves(info, arrs, half_from))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--splits", type=int, default=SPLITS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--half-from", default=None, help="take half A from this run's run.json (e.g. T5's)")
    a = ap.parse_args(argv)
    res = json.dumps(select(a.run, a.splits, a.seed, a.half_from), indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(res)
    else:
        print(res)


if __name__ == "__main__":
    main()
