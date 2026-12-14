"""Read of the cell-pair runs: xd_TD against xd_TW at the same seed, on the held station cells and on fold-1 val.

xd_TD2 holds half A of cell_halves.json out of its pairs, xd_TD3 half B (cell_labels.py). Four reads:
- M1, held cells: the in cells of the run's held half. Each recording's temperature is read with the true species
  (the scorer's one-hot route, mean over its groups of 4 windows) and regressed on the station label inside cells,
  both centred on the cell's means. d is the run's slope minus the base's, with a range from 2,000 unit draws
  (seed 0). Beside it for each network: the held pair loss (per cell the mean over its pairs of |reading gap minus
  label gap|, then the mean over cells) and the correlation of the centred readings with the centred labels.
- H, fold-1 val through NZ4's posterior, as r22_read.py takes it: recordist-balanced MAE, d = TD minus TW, 2,000
  paired recordist draws (seed 0), with and without Poveda.
- The ends: pooled error at 28 degC or above and below 16.
- M2: the slope inside val's off-Poveda recordist-and-species cells by all_seeds.py's rule, d by cell draws and by
  recordist draws.

The rule, on unrounded values. One seed (2): second_seed_runs holds when M1's d is +0.04 or more, the run's held
pair loss is not above the base's, and H's d is under +0.15. Two seeds (2 3): M1 is pooled over both held halves,
each run on its own half against its same-seed base, one set of unit draws over the union; m1_pass needs a pooled d
of +0.07 or more, a range excluding zero and the runs' pooled pair loss not above the bases'. meets_the_rule needs
m1_pass, R20's rule on H (mean d of the two pairs -0.10 or lower, its range excluding zero, both pairs negative,
the mean d without Poveda below zero) and the codec guard with xd_TW at the same seed as comparator
(codec_guard.py TD2 TW2 TD3 TW3, run as it stands). replaces_TW23 needs that and TD23 at 2.801 or lower at three
decimals. failing names the clauses that do not hold. A one-seed read also stores m1_pass for its own half.

Beside them, under no rule, stage_1: the run's naming passes next to its base's history lines (the loss at each
pass, val top-1 at the last, the largest difference of each). Stage 1 draws no pair, so the two repeat up to what
the device repeats.

A real read refuses an xd_TD run with no last.pt or one that did not finish, one that trained on other label files
than its half's, and a groups file or kept readings older than the run's last.pt. Readings on the 688 in-cell
recordings stay in data/.cache/analysis/temp/cells_<run>.npz. Writes scores_TD_<seeds>.json. CPU, no training.

--dry proves the script on finished networks and writes no scores file: at seed 2 xd_TW3 stands in for the run and
xd_TW2 for its base, at seed 3 xd_TC3 and xd_TC2 (other seeds, so their stage 1 differs). It also prints the
same-recipe difference on the cells the unlabelled rows form alone (140 cells), which no run has drawn.

    uv run --offline python -I experiments/weather_labels/cell_read.py 2 [3] [--dry]
"""
import contextlib, hashlib, io, json, os, re, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]
GROUPS = ROOT / "experiments/temp_posterior"
RUNS = ROOT / "data/.cache/flagship"
KEPT = ROOT / "data/.cache/analysis/temp"
import cell_labels as cl

HALF = {"2": "A", "3": "B"}
N_BOOT = 2000
M1_D, M1_SECOND, H_STOP, MEAN_D, MAE_REF = 0.07, 0.04, 0.15, -0.10, 2.801
HOT, COLD = 28.0, 16.0
MIN_N, MIN_SPAN = 3, 2.0                        # val's cells, all_seeds.py
REPLACES = "TD23 reads 2.801 or lower"
CODEC = "codec guard against xd_TW at the same seed"

# ---------- M1: slope, pair loss and correlation inside cells; rows carry cell, unit, y and the columns ----------


def by_cell(rs, col):
    c = defaultdict(list)
    for r in rs:
        c[r["cell"]].append((r["y"], r[col]))
    return [np.array(v).T for v in c.values()]


def slope(rs, col):
    num = den = 0.0
    for y, p in by_cell(rs, col):
        num += float(((p - p.mean()) * (y - y.mean())).sum())
        den += float(((y - y.mean()) ** 2).sum())
    return num / den


def pair_loss(rs, col):
    out = []
    for y, p in by_cell(rs, col):
        a, b = np.triu_indices(len(y), 1)
        out.append(np.abs((p[a] - p[b]) - (y[a] - y[b])).mean())
    return float(np.mean(out))


def corr(rs, col):
    y, p = (np.concatenate(x) for x in zip(*[(y - y.mean(), p - p.mean()) for y, p in by_cell(rs, col)]))
    return float(np.corrcoef(y, p)[0, 1])


def unit_range(rs, fn, n=N_BOOT):
    """2.5th and 97.5th percentile of fn over n draws of the units; a unit drawn twice keeps its cells apart."""
    groups = defaultdict(list)
    for r in rs:
        groups[r["unit"]].append(r)
    keys, rng, out = sorted(groups), np.random.default_rng(0), []
    for _ in range(n):
        s = []
        for d, i in enumerate(rng.integers(0, len(keys), len(keys))):
            s += [dict(r, cell=(d, r["cell"])) for r in groups[keys[i]]]
        out.append(fn(s))
    return [float(np.percentile(out, q)) for q in (2.5, 97.5)]


def m1(rs, n=N_BOOT):
    """The M1 block of rows carrying the columns "arm" and "base"."""
    d = slope(rs, "arm") - slope(rs, "base")
    ci = unit_range(rs, lambda s: slope(s, "arm") - slope(s, "base"), n)
    out = {"cells": len({r["cell"] for r in rs}), "rows": len(rs), "units": len({r["unit"] for r in rs}),
           "slope": {c: slope(rs, c) for c in ("arm", "base")}, "d": {"value": d, "ci_unit_draws": ci},
           "pair_loss": {c: pair_loss(rs, c) for c in ("arm", "base")},
           "corr": {c: corr(rs, c) for c in ("arm", "base")}}
    out["pair_loss_not_above_base"] = bool(out["pair_loss"]["arm"] <= out["pair_loss"]["base"])
    out["m1_pass"] = bool(d >= M1_D and ci[0] > 0 and out["pair_loss_not_above_base"])
    return out


def cell_rows(cells, arm, base):
    """One row a recording of `cells` ((unit, species) -> rows); arm, base: recording -> reading."""
    return [{"cell": k, "unit": k[0], "y": r["y"], "arm": arm[r["recording_id"]], "base": base[r["recording_id"]]}
            for k, v in cells.items() for r in v]


def held_rows(in_cells, units, arm, base):
    """M1's rows: the in cells of `units`, the half a run holds out of its pairs."""
    return cell_rows({k: v for k, v in in_cells.items() if k[0] in units}, arm, base)


# ---------- a real read's refusals, and stage 1 ----------

def check_finished(run):
    """Stop unless the folder holds the last.pt of a finished run; the message names the run and no folder."""
    if not (run / "last.pt").exists():
        raise SystemExit(f"refused: {run.name} has no last.pt")
    from model import score_dev as sd
    try:
        sd.check_finished(run)
    except SystemExit as e:
        raise SystemExit(str(e).replace(str(run), run.name)) from None


def check_run(arm, base, half, folder):
    """Stop unless the run under RUNS finished, trained on the label files of `folder` (its half's), shares its
    base's seed and train list, and has no groups file or kept readings older than its last.pt."""
    from model import train_flagship as tf
    run = RUNS / arm
    check_finished(run)
    info, other = (json.loads((RUNS / n / "run.json").read_text()) for n in (arm, base))
    want = tf._sha(b"".join(c.encode() + (folder / c / "records.csv").read_bytes() for c in cl.CACHES))
    if info["fingerprints"].get("cell_labels_sha") != want or list(info.get("cell_labels", {})) != list(cl.CACHES):
        raise SystemExit(f"refused: {arm} did not train on the label files of half {half}")
    if info["settings"]["seed"] != other["settings"]["seed"] or info["train_ids_sha"] != other["train_ids_sha"]:
        raise SystemExit(f"refused: {arm} and {base} differ in seed or train list")
    for kept in (GROUPS / f"groups_{arm}.npz", KEPT / f"cells_{arm}.npz"):
        if kept.exists() and kept.stat().st_mtime < (run / "last.pt").stat().st_mtime:
            raise SystemExit(f"refused: {kept.name} is older than {arm}/last.pt; remove it and read again")


def stage_1(run, base):
    """Two runs' history lines at stage 1: the loss at each pass, val top-1 at the last, the largest difference."""
    loss, top1 = {}, {}
    for name, lines in (("run", run), ("base", base)):
        passes = sorted((r for r in lines if r["stage"] == 1), key=lambda r: r["pass"])
        loss[name] = [r["loss"] for r in passes]
        top1[name] = passes[-1].get("val_top1") if passes else None
    gaps = [abs(a - b) for a, b in zip(loss["run"], loss["base"])]
    return {"loss": loss, "val_top1_last": top1,
            "largest_difference": {"loss": max(gaps) if gaps else None,
                                   "val_top1": None if None in top1.values() else abs(top1["run"] - top1["base"])}}


# ---------- the rule ----------

def verdict(clauses, **more):
    return {"clauses": {k: {"holds": bool(ok), "read": v} for k, (ok, v) in clauses.items()},
            "failing": [k for k, (ok, _) in clauses.items() if not ok], **more}


def after_seed_2(one, d2):
    """one: M1's block on the held half; d2: H's d on all of val."""
    clauses = {f"M1: slope d +{M1_SECOND} or more": (one["d"]["value"] >= M1_SECOND, one["d"]["value"]),
               "M1: the run's held pair loss not above the base's": (one["pair_loss_not_above_base"], one["pair_loss"]),
               f"H: d under +{H_STOP}": (d2 < H_STOP, d2)}
    return verdict(clauses, m1_pass=one["m1_pass"], second_seed_runs=all(bool(ok) for ok, _ in clauses.values()))


def after_seed_3(pool, h_all, h_without, guard, seeds=("2", "3")):
    """pool: M1's pooled block; h_all, h_without: H's columns on all of val and without Poveda; guard: codec()."""
    mean_d, td23 = h_all["mean d"], h_all["TD23"]["value"]
    clauses = {
        f"M1: pooled slope d +{M1_D} or more": (pool["d"]["value"] >= M1_D, pool["d"]["value"]),
        "M1: range of the pooled d excludes zero, lower end above 0": (pool["d"]["ci_unit_draws"][0] > 0,
                                                                       pool["d"]["ci_unit_draws"]),
        "M1: the runs' pooled held pair loss not above the bases'": (pool["pair_loss_not_above_base"],
                                                                     pool["pair_loss"]),
        f"H: mean d of the two pairs {MEAN_D:.2f} or lower": (mean_d["value"] <= MEAN_D, mean_d["value"]),
        "H: range of mean d excludes zero, upper end below 0": (mean_d["ci"][1] < 0, mean_d["ci"]),
        "H: both pairs negative": (all(h_all[f"d {s}"]["value"] < 0 for s in seeds),
                                   {s: h_all[f"d {s}"]["value"] for s in seeds}),
        "H: mean d without Poveda below zero": (h_without["mean d"]["value"] < 0, h_without["mean d"]["value"]),
        CODEC: (guard["verdict"] == "pass", guard),
        REPLACES: (round(float(td23), 3) <= MAE_REF, td23)}
    meets = all(bool(ok) for k, (ok, _) in clauses.items() if k != REPLACES)
    return verdict(clauses, m1_pass=pool["m1_pass"], meets_the_rule=meets,
                   replaces_TW23=meets and bool(clauses[REPLACES][0]))


def codec(runs):
    """codec_guard.py's own lines for these runs: each pair against its bound, the mean and the verdict."""
    p = subprocess.run([sys.executable, "-I", str(HERE / "codec_guard.py"), *runs], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"codec_guard.py {' '.join(runs)} failed: {p.stderr.strip().splitlines()[-1:]}")
    out = {"command": f"codec_guard.py {' '.join(runs)}", "pairs": {}, "mean": None, "verdict": None}
    for line in p.stdout.splitlines():
        if x := re.fullmatch(r"(.+): ([+-][\d.]+) degC; bound ([\d.]+); (inside|outside)", line):
            got = {"value": float(x[2]), "bound": float(x[3]), "inside": x[4] == "inside"}
            if x[1] == "mean of the two":
                out["mean"] = got
            else:
                out["pairs"][x[1]] = got
        elif x := re.fullmatch(r"codec guard: (pass|fail)", line):
            out["verdict"] = x[1]
    assert len(out["pairs"]) == 2 and out["mean"] and out["verdict"], p.stdout
    return out


# ---------- val's cells (all_seeds.py) ----------

def val_cells(rs):
    by = defaultdict(list)
    for r in rs:
        by[(r["species"], r["person"])].append(r)
    keep = [v for v in by.values() if len(v) >= MIN_N and np.ptp([float(r["y"]) for r in v]) >= MIN_SPAN]
    return [r for v in keep for r in v], len(keep)


def val_slope(rs, m):
    by = defaultdict(list)
    for r in rs:
        by[(r["species"], r["person"])].append((float(r["y"]), r[m]))
    num = den = 0.0
    for v in by.values():
        y, p = np.array(v).T
        num += float(((p - p.mean()) * (y - y.mean())).sum())
        den += float(((y - y.mean()) ** 2).sum())
    return num / den


def main(argv):
    os.chdir(ROOT)
    from model import baselines, metrics, score_flagship as sf
    dry = "--dry" in argv
    seeds = [a for a in argv if a != "--dry"] or ["2"]
    if seeds not in (["2"], ["2", "3"]):
        raise SystemExit("usage: cell_read.py 2 [3] [--dry]")
    arm_run = {"2": "xd_TW3", "3": "xd_TC3"} if dry else {s: f"xd_TD{s}" for s in seeds}
    base_run = {"2": "xd_TW2", "3": "xd_TC2"} if dry else {s: f"xd_TW{s}" for s in seeds}
    halves_file = json.loads(cl.OUT.read_text())
    if not dry:                                 # before any label or network is read
        for s in seeds:
            check_run(arm_run[s], base_run[s], HALF[s], cl.CELLS / halves_file["halves"][HALF[s]]["folder"])
    for s in seeds:
        for run in (arm_run[s], base_run[s]):
            if not (GROUPS / f"groups_{run}.npz").exists():
                raise SystemExit(f"no groups_{run}.npz: nice -n 10 uv run --offline python -I "
                                 f"experiments/temp_posterior/extract.py {run}")
    baselines.check_lock("val")
    with contextlib.redirect_stdout(io.StringIO()):
        records = baselines.load_rows()
    _, ids = sf.populations(records)

    # ---------- fold-1 val through NZ4's posterior ----------
    G = {n: np.load(GROUPS / f"groups_{n}.npz") for s in seeds for n in (arm_run[s], base_run[s])}
    first = next(iter(G.values()))
    owner, species = first["owner"], first["species"].tolist()
    for n, g in G.items():
        assert np.array_equal(g["owner"], owner) and g["species"].tolist() == species, n
    assert sorted(set(owner.tolist())) == ids
    pos = {k: i for i, k in enumerate(ids)}
    gi = np.array([pos[k] for k in owner])
    n_g = np.bincount(gi, minlength=len(ids)).astype(float)

    def rec_mean(x):
        out = np.zeros(len(ids))
        np.add.at(out, gi, x)
        return out / n_g

    def softmax(z):
        z = np.asarray(z, np.float64)
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    members = []
    for k in range(4):
        z = np.load(RUNS / f"xd_NZ{k}/passes/p17_val.npz", allow_pickle=False)
        zs, zid = z["species_list"].tolist(), z["ids"].tolist()
        assert sorted(zid) == ids and set(zs) == set(species)
        o, m = np.array([zid.index(i) for i in ids]), np.array([zs.index(sp) for sp in species])
        members.append(softmax(z["logits"][o][:, m].astype(np.float64) + z["log_prior"][m].astype(np.float64)))
    p_nz4 = np.mean(members, axis=0)[gi]

    T = {}
    for s in seeds:
        for arm, run in (("TD", arm_run[s]), ("TW", base_run[s])):
            A, sl, r = (G[run][f].astype(np.float64) for f in ("A", "slope", "r"))
            T[f"{arm}{s}"] = rec_mean(p_nz4 @ A + ((p_nz4 @ sl) * r).sum(1))
    tags = list(seeds)
    if len(seeds) > 1:
        tags.append("23")
        for arm in ("TD", "TW"):
            T[f"{arm}23"] = np.mean([T[f"{arm}{s}"] for s in seeds], axis=0)
    rows = []
    for i, k in enumerate(ids):
        row = {f: records[k][f] for f in ("recording_id", "y", "person", "species", "group")}
        row.update({c: float(t[i]) for c, t in T.items()})
        rows.append(row)

    def mae(rs, m):
        return metrics.balanced_mae(rs, m, "person")

    def headline(rs, m):
        """A column's error; "d t": TD minus TW at tag t; "mean d": the mean of the per-seed differences."""
        if m == "mean d":
            return float(np.mean([mae(rs, f"TD{s}") - mae(rs, f"TW{s}") for s in seeds]))
        if m.startswith("d "):
            return mae(rs, f"TD{m[2:]}") - mae(rs, f"TW{m[2:]}")
        return mae(rs, m)

    def pooled(rs, m, lo=-np.inf, hi=np.inf):
        sub = [abs(r[m] - float(r["y"])) for r in rs if lo <= float(r["y"]) < hi]
        return {"recordings": len(sub), "mae": float(np.mean(sub))}

    subsets = {"all": rows, "without Poveda": [r for r in rows if sf.POVEDA not in r["person"]]}
    H = {}
    for name, sub in subsets.items():   # one set of recordist draws serves every column and difference
        b = metrics.bootstrap(sub, headline, [*T, *(f"d {t}" for t in tags), "mean d"], "person", N_BOOT, 0)
        H[name] = {"n_recordings": len(sub), "n_recordists": len({r["person"] for r in sub}),
                   **{m: {"value": v["value"], "ci": v["ci"]} for m, v in b.items()}}
    ends = {m: {"at_28_or_above": pooled(rows, m, HOT), "below_16": pooled(rows, m, hi=COLD)} for m in T}

    # ---------- M2: inside val's off-Poveda cells ----------
    off, n_off = val_cells(subsets["without Poveda"])
    M2 = {"cell": f"one recordist and one species, {MIN_N} or more val recordings, typed labels spanning "
                  f"{MIN_SPAN:g} degC or more, off Poveda", "recordings": len(off), "cells": n_off,
          "recordists": len({r["person"] for r in off}), "slope": {m: val_slope(off, m) for m in T}, "d": {}}
    for t in tags:
        b = {u: metrics.bootstrap(off, val_slope, [f"TW{t}", f"TD{t}"], u, N_BOOT, 0)["delta"]
             for u in ("cell", "person")}
        M2["d"][t] = {"value": b["cell"]["value"], "ci_cell_draws": b["cell"]["ci"],
                      "ci_recordist_draws": b["person"]["ci"]}

    # ---------- M1: the held station cells, true species ----------
    station = cl.station_rows()
    in_cells = cl.in_cells(station)
    split = cl.halves(station)
    for h, units in split.items():
        held = {k: v for k, v in in_cells.items() if k[0] in units}
        assert cl.count(held) == halves_file["halves"][h]["held"], f"half {h} is not the recorded one"
        for c in cl.CACHES:
            path = cl.CELLS / halves_file["halves"][h]["folder"] / c / "records.csv"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == halves_file["halves"][h]["sha256"][c], \
                f"{path} is not the recorded file"
    cell_ids = sorted(r["recording_id"] for v in in_cells.values() for r in v)

    def readings(run):
        """The run's true-species temperature of every in-cell recording, mean over its groups; read once, kept."""
        kept = KEPT / f"cells_{run}.npz"
        if kept.exists():
            k = np.load(kept, allow_pickle=False)
            assert k["ids"].tolist() == cell_ids, kept
            return dict(zip(cell_ids, k["T"].astype(np.float64)))
        import torch
        torch.set_num_threads(4)
        from model import finetune_eco as fe, flagship as fl, score_split as ss
        with contextlib.redirect_stdout(io.StringIO()), torch.backends.nnpack.flags(enabled=False):
            view = fe.Joint(fl.CACHE, None, with_eco=False, extras=[(c, cl.EXPAND / c / "wxl") for c in cl.CACHES])
            scorer = ss.load_run(RUNS / run, "cpu")
        assert all(np.array_equal(getattr(scorer, k).numpy(), np.asarray(getattr(view, k), np.float32))
                   for k in ("spec_mean", "spec_std", "env_mean", "env_std")), f"{run}: another standardisation"
        sp_i = {sp: i for i, sp in enumerate(scorer.species)}
        jobs = [(k, g) for k in cell_ids for g in fl.eval_groups(view.rec_rows[k])]
        out = defaultdict(list)
        with torch.no_grad(), torch.backends.nnpack.flags(enabled=False):
            for b in range(0, len(jobs), 8):
                chunk = jobs[b:b + 8]
                s_, e, m_, c = (torch.from_numpy(np.stack(x)) for x in zip(*[view.raw_group(g) for _, g in chunk]))
                true = torch.tensor([sp_i[view.extra_records[k]["species"]] for k, _ in chunk])
                t, _, _ = scorer(s_, e, m_, c, species=true)
                for (k, _), v in zip(chunk, t.double().numpy()):
                    out[k].append(float(v))
        t = np.array([np.mean(out[k]) for k in cell_ids])
        assert np.isfinite(t).all()
        KEPT.mkdir(parents=True, exist_ok=True)
        np.savez(kept, ids=np.array(cell_ids), T=t)
        return dict(zip(cell_ids, t))

    read = {run: readings(run) for s in seeds for run in (arm_run[s], base_run[s])}
    held = {s: held_rows(in_cells, split[HALF[s]], read[arm_run[s]], read[base_run[s]]) for s in seeds}
    M1 = {s: {"half": HALF[s], **m1(held[s])} for s in seeds}
    for s in seeds:                             # the rows of the half the run held, as cell_halves.json counts them
        assert {k: M1[s][k] for k in ("cells", "rows", "units")} == halves_file["halves"][HALF[s]]["held"], s
    if len(seeds) > 1:
        M1["pooled"] = m1([r for s in seeds for r in held[s]])
    history = lambda run: [json.loads(x) for x in (RUNS / run / "history.jsonl").read_text().splitlines()]  # noqa: E731
    S1 = {s: stage_1(history(arm_run[s]), history(base_run[s])) for s in seeds}

    out = {"seeds": seeds, "runs": {s: {"run": arm_run[s], "base": base_run[s], "held_half": HALF[s]} for s in seeds},
           "set": "fold-1 val; held station cells", "boot": N_BOOT, "posterior": "NZ4 (mean of xd_NZ0..3)",
           "d": "the run minus its same-seed base", "values": "unrounded",
           "M1": M1, "H": H, "ends": ends, "M2": M2,
           "stage_1": {"read": "the naming passes, which draw no pair; under no rule", **S1}}
    if len(seeds) == 1:
        rule = out["after_seed_2"] = after_seed_2(M1["2"], H["all"]["d 2"]["value"])
    else:
        if not dry:                             # the bases are the networks the 2.801 was read on
            assert round(H["all"]["TW23"]["value"], 3) == MAE_REF
        guard = codec([n.removeprefix("xd_") for s in seeds for n in (arm_run[s], base_run[s])])
        rule = out["after_seed_3"] = after_seed_3(M1["pooled"], H["all"], H["without Poveda"], guard, seeds)

    show = lambda v, ci: f"{v:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f})"  # noqa: E731
    if dry:                                     # the cells no run has drawn: the same-recipe read
        alone = cl.cells([r for r in station if not r["r15"]])
        print("dry: " + ", ".join(f"seed {s}: {arm_run[s]} against {base_run[s]}" for s in seeds) + "; nothing written")
        for s in seeds:
            b = m1(cell_rows(alone, read[arm_run[s]], read[base_run[s]]))
            print(f"dry, cells of unlabelled rows alone: {b['cells']} cells, {b['rows']} rows, {b['units']} units; "
                  f"slope {base_run[s]} {b['slope']['base']:.3f}, {arm_run[s]} {b['slope']['arm']:.3f}; d "
                  f"{show(b['d']['value'], b['d']['ci_unit_draws'])}; pair loss {b['pair_loss']['base']:.3f}, "
                  f"{b['pair_loss']['arm']:.3f}; corr {b['corr']['base']:.3f}, {b['corr']['arm']:.3f}")
    else:
        json.dump(out, open(HERE / f"scores_TD_{'_'.join(seeds)}.json", "w"), indent=1)

    for k, b in M1.items():
        print(f"M1 {k}: {b['cells']} cells, {b['rows']} rows, {b['units']} units; slope base {b['slope']['base']:.3f}, "
              f"run {b['slope']['arm']:.3f}; d {show(b['d']['value'], b['d']['ci_unit_draws'])}; pair loss base "
              f"{b['pair_loss']['base']:.3f}, run {b['pair_loss']['arm']:.3f}; corr base {b['corr']['base']:.3f}, run "
              f"{b['corr']['arm']:.3f}; m1_pass {b['m1_pass']}")
    for name, t in H.items():
        print(f"H {name}: " + "  ".join(f"{m} {t[m]['value']:.3f}" for m in T))
        for m in [*(f"d {x}" for x in tags), *(["mean d"] if len(seeds) > 1 else [])]:
            print(f"  {m:7s} {show(t[m]['value'], t[m]['ci'])}")
    for m, e in ends.items():
        print(f"ends {m}: 28 or above {e['at_28_or_above']['mae']:.2f} ({e['at_28_or_above']['recordings']}), below "
              f"16 {e['below_16']['mae']:.2f} ({e['below_16']['recordings']})")
    print(f"M2: {M2['recordings']} recordings, {M2['cells']} cells, {M2['recordists']} recordists; slope "
          + "  ".join(f"{m} {v:.3f}" for m, v in M2["slope"].items()))
    for t, v in M2["d"].items():
        print(f"  d {t}: {v['value']:+.3f}; cell draws {v['ci_cell_draws'][0]:+.3f} to {v['ci_cell_draws'][1]:+.3f}; "
              f"recordist draws {v['ci_recordist_draws'][0]:+.3f} to {v['ci_recordist_draws'][1]:+.3f}")
    num = lambda x, f: "none" if x is None else format(x, f)  # noqa: E731
    for s, v in S1.items():
        gap, top1 = v["largest_difference"], v["val_top1_last"]
        print(f"stage 1 {s}, under no rule: loss run " + " ".join(f"{x:.4f}" for x in v["loss"]["run"]) + ", base "
              + " ".join(f"{x:.4f}" for x in v["loss"]["base"]) + f"; val top-1 at the last {num(top1['run'], '.4f')}, "
              f"{num(top1['base'], '.4f')}; largest difference: loss {num(gap['loss'], '.2e')}, val top-1 "
              f"{num(gap['val_top1'], '.2e')}")
    for k, v in rule["clauses"].items():
        print(f"  {'holds' if v['holds'] else 'FAILS'}: {k}")
    if len(seeds) == 1:
        print("m1_pass:", rule["m1_pass"], "| second seed runs:", rule["second_seed_runs"])
    else:
        g = rule["clauses"][CODEC]["read"]
        print("  codec: " + "; ".join(f"{k} {v['value']:+.3f} (bound {v['bound']:.3f})"
                                      for k, v in {**g["pairs"], "mean": g["mean"]}.items()))
        print("m1_pass:", rule["m1_pass"], "| meets the rule:", rule["meets_the_rule"], "| replaces TW23:",
              rule["replaces_TW23"], "| failing:", "; ".join(rule["failing"]) or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
