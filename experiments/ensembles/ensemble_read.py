"""Equal-weight ensembles of networks already trained, read on fold-1 val (no training, no inference, CPU only).

    nice -n 10 uv run --offline python -m experiments.ensembles.ensemble_read --device cpu \
        [--out experiments/ensembles/results.json]

Inputs are saved val predictions in the pass-file format of train_flagship.val_arrays (ids, species, person, y, T,
logits without the prior, log_prior, species_list): the runs' passes/pNN_val.npz (read with select_pass.load, which
checks every file against the sha256 in history.jsonl) and the files model.per_species_naming and
model.per_species_temp saved under data/.cache/analysis/. Nothing is fitted, weighted or chosen on val.

Members and methods (fixed before the read; see experiments/ensembles/README.md):
- naming: each member's species probabilities are softmax(logits + log prior) of the recording's mean logits, the
  scorer's ranking (score_flagship.true_rank on posterior logits); the ensemble's are the plain mean of the members'
  probabilities, aligned by recording id. Columns: species_s0, S1, S3 (final passes), species_s0+S1+S3, S1+S3, and
  S1 and S3 each averaged over their last 4 passes (p14 to p17).
- temperature: each member's per-recording T as saved (the mean over the recording's groups of 4 of the
  temperature read through the member's own posterior, as the scorer forms it); the ensemble's T is the plain mean.
  Columns: v3_s0 (seed 0), T0, T1, T3, T4, T5 (seed 1, final passes), B1 (species mean), the five seed-1 runs, all
  six with v3_s0, and T0 averaged over its last 4 passes (p14 to p17).
Metrics and ranges are the scorers': score_split.naming_metrics (pooled, species- and recordist-balanced top-1) and
metrics.mae / balanced_mae / within_species_slope; score_flagship.boot_table (2,000 recordist draws, seed 0, one set
of draws for every column, paired differences). Every table is read on all val and on val without Poveda.
Gate first: every single network must reproduce its reference numbers, or the read stops.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FLAGSHIP = ROOT / "data" / ".cache" / "flagship"
ANALYSIS = ROOT / "data" / ".cache" / "analysis"
CACHE_OUT = ANALYSIS / "ensembles"
RESULTS = ROOT / "experiments" / "ensembles" / "results.json"
POVEDA = "Poveda"
LAST_N = 4
LABEL_FIELDS = ("species", "person", "y")

# reference numbers on fold-1 val: naming in points, temperature recordist-balanced MAE in degC
GATE_NAMING = {"species_s0": (70.4, 60.7, 70.5), "S1": (70.7, 59.4, 71.9), "S3": (70.8, 58.9, 70.0)}
GATE_TEMP = {"v3_s0": 3.059, "T0": 3.264, "T1": 3.272, "T5": 3.402, "T4": 3.370, "T3": 3.478, "B1": 3.411}
TOL_NAMING, TOL_TEMP = 0.05, 0.0005
TEMP_RUNS = ("T0", "T1", "T3", "T4", "T5")
CAVEATS = [
    "members were picked because they exist, not on val; the brief naming them was written after the single "
    "networks' val numbers were known; equal weights, nothing tuned on val",
    "many contrasts (18 naming and 18 temperature differences for the ensembles); a range just clear of zero is weak",
    "naming members species_s0, S1, S3 are all seed 0 on the same data, differing in schedule and draw settings only",
    "the seed-1 temperature runs are mixed recipes (T3 half temperature weight, T4 shorter schedule, T1 and T5 no "
    "stage 2, T5 plateau scheduler), not seed copies",
    "pooled ranges are lopsided: Poveda holds 443 of 794 val rows; recordist-balanced MAE is primary",
    "naming ensembles average recording-level probabilities (from mean logits), as the scorer ranks one network",
    "an ensemble costs N times the inference (3x naming, 5x and 6x temperature); pass averaging 4x unless weights "
    "are averaged into one network, not tested",
    "T1 and T5 have 14 passes (schedule 4, 0, 10): their final pass is p13, taken from history.jsonl",
    "one fold, development data only; the locked test set and ECO-test were not read",
]


# ---------- alignment and the ensemble ----------

def align(arr, ids):
    """arr's per-recording fields reordered to ids (the same set of recordings, each once)."""
    own = np.asarray(arr["ids"])
    ids = np.asarray(ids)
    if len(set(own.tolist())) != len(own) or len(set(ids.tolist())) != len(ids):
        raise ValueError("duplicate recording ids")
    if set(own.tolist()) != set(ids.tolist()):
        raise ValueError("the members cover different recordings")
    pos = {k: i for i, k in enumerate(own.tolist())}
    order = np.array([pos[k] for k in ids.tolist()])
    n = len(own)
    return {k: (np.asarray(v)[order] if np.ndim(v) >= 1 and len(v) == n and k not in ("species_list", "log_prior")
                else np.asarray(v)) for k, v in arr.items()}


def posterior(arr):
    """Species probabilities as the scorer ranks: softmax of the recording's mean logits plus the log prior."""
    z = np.asarray(arr["logits"], np.float64) + np.asarray(arr["log_prior"], np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ensemble(arrs, ids=None):
    """Equal-weight ensemble of members in the pass-file format, aligned by recording id (the first member's order
    unless ids is given): T the mean of the members' T, logits the log of the mean of their probabilities (log prior
    zero, since each member's own prior is already inside its probabilities)."""
    ids = np.asarray(arrs[0]["ids"] if ids is None else ids)
    al = [align(a, ids) for a in arrs]
    for a in al[1:]:
        if not np.array_equal(a["species_list"], al[0]["species_list"]):
            raise ValueError("the members name different species lists")
        for k in LABEL_FIELDS:
            if not np.array_equal(a[k], al[0][k]):
                raise ValueError(f"the members' labels differ ({k})")
    p = np.mean([posterior(a) for a in al], axis=0)
    return {"ids": ids, "species": al[0]["species"], "person": al[0]["person"], "y": al[0]["y"],
            "T": np.mean([np.asarray(a["T"], np.float64) for a in al], axis=0),
            "logits": np.log(np.maximum(p, 1e-300)), "log_prior": np.zeros(p.shape[1]),
            "species_list": al[0]["species_list"]}


# ---------- inputs ----------

def run_passes(name):
    """(history, pass arrays) of a run, every file checked against history.jsonl by select_pass.load."""
    from model import select_pass as sp
    _, hist, arrs = sp.load(FLAGSHIP / f"tm_{name}")
    return hist, arrs


def saved(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def inputs():
    """name -> arrays for every single network and ensemble column, plus a provenance note per column."""
    singles, notes = {}, {}
    singles["species_s0"] = saved(ANALYSIS / "naming" / "species_s0_val.npz")
    notes["species_s0"] = "data/.cache/analysis/naming/species_s0_val.npz"
    singles["v3_s0"] = saved(ANALYSIS / "temp" / "v3_s0_val.npz")
    notes["v3_s0"] = "data/.cache/analysis/temp/v3_s0_val.npz"
    last = {}
    for r in ("S1", "S3") + TEMP_RUNS:
        hist, arrs = run_passes(r)
        singles[r] = arrs[-1]
        notes[r] = f"tm_{r}/{hist[-1]['val_file']} (final pass of {len(hist)})"
        last[r] = (arrs[-LAST_N:], [h["val_file"] for h in hist[-LAST_N:]])
    naming = {"species_s0": singles["species_s0"], "S1": singles["S1"], "S3": singles["S3"],
              "E_species_S1_S3": ensemble([singles["species_s0"], singles["S1"], singles["S3"]]),
              "E_S1_S3": ensemble([singles["S1"], singles["S3"]]),
              "S1_last4": ensemble(last["S1"][0]), "S3_last4": ensemble(last["S3"][0])}
    notes["S1_last4"] = "tm_S1 " + ", ".join(last["S1"][1])
    notes["S3_last4"] = "tm_S3 " + ", ".join(last["S3"][1])
    notes["T0_last4"] = "tm_T0 " + ", ".join(last["T0"][1])
    temp = {"v3_s0": singles["v3_s0"], **{r: singles[r] for r in TEMP_RUNS},
            "E_seed1_5": ensemble([singles[r] for r in TEMP_RUNS]),
            "E_all_6": ensemble([singles["v3_s0"]] + [singles[r] for r in TEMP_RUNS]),
            "T0_last4": ensemble(last["T0"][0])}
    return naming, temp, notes


# ---------- rows and tables ----------

def val_rows(ids):
    """score_flagship's population and records for exactly these ids (truth checked by the caller), with B1."""
    from model import baselines
    from model import score_flagship as sf
    baselines.check_lock("val")
    records = baselines.load_rows()
    _, val_ids = sf.populations(records)
    if sorted(val_ids) != sorted(np.asarray(ids).tolist()):
        raise SystemExit("the saved predictions do not cover exactly the scorer's val population")
    if any(records[k]["y"] is None for k in val_ids):
        raise SystemExit("a val temperature is hidden; the population touches locked test rows")
    b1 = sf.read_references(val_ids, records, {"B1": (sf.BASE_PREDS, "B1")})["B1"]
    return records, b1


def build_rows(ids, records, naming, temp, b1):
    from model import score_flagship as sf
    rows = sf.scored_rows(list(ids), records, {}, [float("nan")] * len(ids))
    for name, arr in naming.items():
        a = align(arr, ids)
        check_truth(name, a, rows)
        j = {s: i for i, s in enumerate(a["species_list"].tolist())}
        lp = np.log(np.maximum(posterior(a), 1e-300))
        for r, z in zip(rows, lp):
            r[f"rank_{name}"] = sf.true_rank(z, j.get(r["species"]))
            r[f"conf_{name}"] = float(np.exp(z.max()))
    for name, arr in temp.items():
        a = align(arr, ids)
        check_truth(name, a, rows)
        for r, t in zip(rows, a["T"]):
            r[name] = float(t)
    for r in rows:
        r["B1"] = b1[r["recording_id"]]
    return rows


def check_truth(name, a, rows):
    for r, sp, pe, y in zip(rows, a["species"], a["person"], a["y"]):
        if sp != r["species"] or pe != r["person"] or abs(float(y) - r["y"]) > 1e-6:
            raise SystemExit(f"{name}: labels for {r['recording_id']} differ from the records")


def temperature_metrics(rows, m):
    from model import metrics
    return {"recordist_mae": metrics.balanced_mae(rows, m, "person"), "pooled_mae": metrics.mae(rows, m),
            "within_species_slope": metrics.within_species_slope(rows, m)}


def naming_metrics(rows, m):
    from model import score_split
    out = score_split.naming_metrics(rows, m)
    return {k: out[k] for k in ("top1", "species_top1", "recordist_top1")}


def gate(rows):
    """Point values of every single network against its reference; a list of failures (empty = passed)."""
    fails, got = [], {}
    for name, ref in GATE_NAMING.items():
        m = naming_metrics(rows, name)
        v = tuple(round(100 * m[k], 2) for k in ("top1", "species_top1", "recordist_top1"))
        got[name] = {"top1": v[0], "species_top1": v[1], "recordist_top1": v[2], "reference": list(ref)}
        if any(abs(100 * m[k] - r) > TOL_NAMING for k, r in zip(("top1", "species_top1", "recordist_top1"), ref)):
            fails.append(f"{name} naming {v} vs {ref}")
    for name, ref in GATE_TEMP.items():
        v = temperature_metrics(rows, name)["recordist_mae"]
        got[name] = {"recordist_mae": round(v, 4), "reference": ref}
        if abs(v - ref) > TOL_TEMP:
            fails.append(f"{name} recordist MAE {v:.4f} vs {ref}")
    return fails, got


def label(delta_all, delta_nop, key, better):
    """'finding' when the paired range excludes zero in the better direction and the sign holds without Poveda;
    'worse' when the range excludes zero the other way; else 'description'."""
    v, ci = delta_all[key]["value"], delta_all[key]["ci"]
    nv = delta_nop[key]["value"]
    if ci is None or v is None or ci[0] <= 0 <= ci[1]:
        return "description"
    sign = 1 if v > 0 else -1
    if (nv is None or np.sign(nv) != sign):
        return "description (sign flips without Poveda)"
    return "finding" if sign == better else "worse (range excludes zero)"


def read(n_boot=2_000, out=RESULTS, log=print):
    from model import score_flagship as sf
    t0 = time.time()
    naming, temp, notes = inputs()
    ids = np.asarray(temp["T0"]["ids"])
    records, b1 = val_rows(ids)
    rows = build_rows(ids, records, naming, temp, b1)
    fails, got = gate(rows)
    log(json.dumps({"gate": got, "failures": fails}, indent=1))
    res = {"n_val": len(rows), "n_recordists": len({r["person"] for r in rows}), "boot": n_boot, "seed": 0,
           "inputs": notes, "gate": {"passed": not fails, "values": got, "failures": fails}}
    if fails:
        res["stopped"] = "the gate failed; no ensemble is read"
        write(res, out)
        return res
    for name, arr in {**naming, **temp}.items():
        if name.startswith("E_") or name.endswith("_last4"):
            CACHE_OUT.mkdir(parents=True, exist_ok=True)
            np.savez(CACHE_OUT / f"{name}_val.npz", **arr)
    subsets = {"all": rows, "without Poveda": [r for r in rows if POVEDA not in r["person"]]}
    nm, tm = list(naming), ["B1"] + list(temp)
    n_pairs = [("species_s0", m) for m in nm if m != "species_s0"]
    t_pairs = [("v3_s0", m) for m in tm if m != "v3_s0"] + [("T0", m) for m in tm if m not in ("T0", "v3_s0")]
    tables = {}
    for sname, sub in subsets.items():
        tables[sname] = {"n_recordings": len(sub), "n_recordists": len({r["person"] for r in sub}),
                         "naming": sf.boot_table(sub, nm, naming_metrics, n_boot, 0, n_pairs),
                         "temperature": sf.boot_table(sub, tm, temperature_metrics, n_boot, 0, t_pairs)}
        log(f"{sname} read ({time.time() - t0:.0f} s)")
    res["subsets"] = tables
    labels = {}
    for task, primary, better in (("naming", ("top1", "species_top1", "recordist_top1"), 1),
                                  ("temperature", ("recordist_mae", "pooled_mae"), -1)):
        da, dn = tables["all"][task]["delta"], tables["without Poveda"][task]["delta"]
        labels[task] = {p: {k: label(da[p], dn[p], k, better) for k in primary} for p in da}
    res["labels"] = labels
    res["label_rule"] = ("description: range includes zero (or the sign flips without Poveda); finding: range "
                         "excludes zero in the better direction and the same sign without Poveda; worse: range "
                         "excludes zero in the worse direction")
    res["caveats"] = CAVEATS
    write(res, out)
    return res


def write(res, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu"], help="nothing here runs a network; CPU only")
    ap.add_argument("--boot", type=int, default=2_000)
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args(argv)
    res = read(a.boot, a.out, log=lambda s: print(s, flush=True))
    print(f"written {a.out}; gate {'passed' if res['gate']['passed'] else 'FAILED'}")
    return 0 if res["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
