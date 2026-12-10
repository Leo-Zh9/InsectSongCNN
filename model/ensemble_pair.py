"""Two ensembles of naming networks, matched by seed, read against each other on fold-1 val (no training, no
inference, CPU only).

    nice -n 10 uv run --offline python -m model.ensemble_pair --a species_s0,xd_C1 --b xd_N1,xd_N1b --device cpu \
        --out experiments/ensembles/pair_results.json \
        [--dev-preds experiments/expand_data/dev_scores.npz --dev-a species_s0,c1 --dev-b n1,n1b \
         --dev-prior species_s0 --dev-exclude-ids experiments/expand_data/dev_exclude_ids.txt]

Question: is the expanded data's gain still there when both sides are ensembles of the same size? --a names the
networks of one training-data condition and --b those of the other, in seed order: member i of --a and member i of
--b must carry the same settings.seed in their run.json, or the read stops (--allow-seed-mismatch reads anyway and
records it, for trial runs with other members). A single network against an ensemble mixes the gain from averaging
with the gain from data; here both sides average the same number of seeds.

Inputs are saved val predictions in the pass-file format of train_flagship.val_arrays. A member name is a run
folder under data/.cache/flagship/: its final pass is the last line of history.jsonl, read with select_pass.load
(every file checked against the sha256 in history.jsonl). species_s0 has no saved passes; its predictions are
data/.cache/analysis/naming/species_s0_val.npz, as in model.ensemble_read, and its seed and train count come from
data/.cache/flagship/species_s0/run.json.

Method, as model.ensemble_read (experiments/ensembles/README.md): a member's species probabilities are
softmax(mean logits + log prior) per recording, an ensemble's are the plain mean of its members' probabilities
aligned by recording id, each member keeping its own prior. Metrics are score_split.naming_metrics (pooled,
species- and recordist-balanced top-1, top-5); ranges are score_flagship.boot_table (2,000 recordist draws, seed 0,
one set of draws for every column, paired differences). Every table is read on all val and on val without Poveda.

Columns: every member, A and B (the two ensembles), mean_A and mean_B (the mean of the members' metrics, which is
not a network). Differences:
- B - A, the primary contrast, on species-balanced top-1;
- b[i] - a[i] for each matched seed, and mean_B - mean_A;
- each ensemble minus each of its own members (A - a[0], A - a[1], B - b[0], B - b[1]): the differences the rule
  for the naming model of record is read on (notes/DECISIONS.md R10: the ensemble against its seed-0 member, and
  against its seed-1 member);
- A - mean_A and B - mean_B, what averaging adds on average. A description; R10 is not read from these.

Checks before any number, or the read stops: all members hold the same val recordings (each once), labels and
species list, with finite logits; matched members share a seed. Gate: a run must have every pass its settings
give, and its final pass file must reproduce the val_top1 of its last history.jsonl line (the trainer's number:
argmax of the mean logits without the prior); species_s0 must reproduce its reference (ensemble_read.GATE_NAMING,
with the prior). A failed gate leaves --out alone and writes what failed to NAME.failed.json beside it.

Per-source tables are read only when the val records carry a source or origin column.

--dev-preds reads the same columns and differences on the iNaturalist dev part from the .npz model.score_dev saved
beside its --out (per-recording logits without a prior and each run's log prior; no network is loaded). --dev-a
and --dev-b give the members' names in that file, in the order of --a and --b (default: the same names). Each dev
member must carry its val member's log prior and species list, and, when score_dev's .json beside the .npz names
the run folders, the folder of that val member; so the two reads cannot be made on different networks unnoticed.
The dev file is checked before the val bootstrap. The measures and the bootstrap are score_dev's:
recordist-balanced, species-balanced and pooled top-1 on all, lossless and lossy files, draws of the observer
units shared by every column. Each read is made under the members' own priors and, per --dev-prior NAME (at least
one), with run NAME's prior applied to every member.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from model import ensemble_read as er

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "ensembles" / "pair_results.json"
SAVED = {"species_s0": er.ANALYSIS / "naming" / "species_s0_val.npz"}    # members without a passes folder
MEASURES = ("top1", "species_top1", "recordist_top1", "top5")
PRIMARY = {"contrast": "B - A", "measure": "species_top1"}
RESERVED = ("A", "B", "mean_A", "mean_B")
TOL_HISTORY = 1e-6
SOURCE_FIELDS = ("source", "origin")
MIN_SOURCE = 30             # a source with fewer recordings gets values without ranges


# ---------- members ----------

def parse_members(a, b):
    a, b = ([x.strip() for x in s.split(",") if x.strip()] for s in (a, b))
    if len(a) != len(b) or len(a) < 2:
        raise SystemExit("--a and --b take the same number of members, two or more, in seed order")
    if len(set(a + b)) != len(a + b) or set(a + b) & {*RESERVED, "delta"}:
        raise SystemExit(f"member names must be distinct and none of {(*RESERVED, 'delta')}")
    return a, b


def run_facts(name):
    """The run's seed and number of train recordings, from its run.json (None where it does not say)."""
    p = er.FLAGSHIP / name / "run.json"
    info = json.loads(p.read_text()) if p.exists() else {}
    return {"seed": info.get("settings", {}).get("seed"), "train_recordings": info.get("train_recordings")}


def load_member(name):
    """{"arr": val predictions of the member's final pass, "input": where they came from, "seed",
    "train_recordings"} plus what the gate checks: "reference" (pooled, species, recordist top-1 in points) or
    "history_top1" and "passes" (saved, due)."""
    if name in SAVED:
        return {"arr": er.saved(SAVED[name]), "input": str(SAVED[name].relative_to(ROOT)), **run_facts(name),
                "reference": er.GATE_NAMING[name]}
    from model import select_pass as sp
    run = er.FLAGSHIP / name
    if not (run / "history.jsonl").exists():
        raise SystemExit(f"{name}: no run at {run}")
    info, hist, arrs = sp.load(run)
    due = info["settings"]["passes"]
    return {"arr": arrs[-1], "input": f"{name}/{hist[-1]['val_file']} (final pass of {len(hist)})",
            **run_facts(name), "history_top1": hist[-1]["val_top1"],
            "passes": [len(hist), due if isinstance(due, int) else sum(due)]}


def check_finite(name, logits, log_prior):
    """Stop on logits that are not finite or a prior with a NaN, as score_dev.correct: NaN logits would rank the
    true species first."""
    if not np.isfinite(logits).all() or np.isnan(log_prior).any():
        raise SystemExit(f"refused: {name}'s logits are not finite; a network that returns NaN scores nothing")


def check_members(members):
    """Stop unless every member has finite logits and holds the same val recordings (each once), labels and
    species list as the first."""
    for name, m in members.items():
        ids = np.asarray(m["arr"]["ids"]).tolist()
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{name} holds a val recording more than once")
        check_finite(name, m["arr"]["logits"], m["arr"]["log_prior"])
    (first, m0), *rest = members.items()
    ids = np.asarray(m0["arr"]["ids"])
    for name, m in rest:
        a = m["arr"]
        if not np.array_equal(a["species_list"], m0["arr"]["species_list"]):
            raise SystemExit(f"{name} and {first} name different species lists "
                             f"({len(a['species_list'])} and {len(m0['arr']['species_list'])} species)")
        shared = len(set(np.asarray(a["ids"]).tolist()) & set(ids.tolist()))
        if shared != len(ids) or len(a["ids"]) != len(ids):
            raise SystemExit(f"{name} and {first} do not hold the same val recordings ({len(a['ids'])} and "
                             f"{len(ids)}, {shared} shared)")
        al = er.align(a, ids)
        for k in er.LABEL_FIELDS:
            if not np.array_equal(al[k], m0["arr"][k]):
                raise SystemExit(f"{name} and {first} carry different labels ({k})")


def check_seeds(members, a, b, allow=False):
    """Member i of a and member i of b must share the seed their run.json records. Returns what was compared."""
    pairs = [{"a": x, "b": y, "seed_a": members[x]["seed"], "seed_b": members[y]["seed"]} for x, y in zip(a, b)]
    matched = all(p["seed_a"] is not None and p["seed_a"] == p["seed_b"] for p in pairs)
    if not matched and not allow:
        bad = [f"{p['a']} (seed {p['seed_a']}) and {p['b']} (seed {p['seed_b']})" for p in pairs
               if p["seed_a"] is None or p["seed_a"] != p["seed_b"]]
        raise SystemExit(f"matched members do not share a seed: {'; '.join(bad)}. Give --a and --b in the same "
                         "seed order (--allow-seed-mismatch reads anyway and records it)")
    return {"matched": matched, "pairs": pairs}


def raw_top1(arr):
    """Pooled top-1 of the mean logits without the prior: the val_top1 the trainer writes to history.jsonl."""
    names = np.asarray(arr["species_list"])
    return float(np.mean(names[np.argmax(arr["logits"], axis=1)] == np.asarray(arr["species"])))


def gate(members, rows):
    """Every member against its own record; a list of failures (empty = passed) and the values."""
    fails, got = [], {}
    for name, m in members.items():
        g = {}
        if "passes" in m:
            g["passes"] = m["passes"]
            if m["passes"][0] != m["passes"][1]:
                fails.append(f"{name} has {m['passes'][0]} of {m['passes'][1]} passes; its final pass is not saved")
        if "history_top1" in m:
            g.update(raw_top1=round(raw_top1(m["arr"]), 6), history_top1=m["history_top1"])
            if abs(raw_top1(m["arr"]) - m["history_top1"]) > TOL_HISTORY:
                fails.append(f"{name} top-1 without the prior {g['raw_top1']} vs history.jsonl {m['history_top1']}")
        if "reference" in m:
            v = naming_metrics(rows, name)
            keys = ("top1", "species_top1", "recordist_top1")
            g.update({k: round(100 * v[k], 2) for k in keys}, reference=list(m["reference"]))
            if any(abs(100 * v[k] - r) > er.TOL_NAMING for k, r in zip(keys, m["reference"])):
                fails.append(f"{name} naming {[g[k] for k in keys]} vs {list(m['reference'])}")
        got[name] = g
    return fails, got


# ---------- metrics and tables ----------

def naming_metrics(rows, m):
    from model import score_split
    out = score_split.naming_metrics(rows, m)
    return {k: out[k] for k in MEASURES}


def column_metrics(means):
    """fn(rows, column) for score_flagship.boot_table. A column named in means ({name: member columns}) is the
    mean of its members' metrics on the same rows. Values are kept per rows object, so a member is scored once
    per draw."""
    held = {"rows": None, "vals": {}}

    def fn(rows, m):
        if held["rows"] is not rows:
            held["rows"], held["vals"] = rows, {}
        if m not in held["vals"]:
            if m in means:
                parts = [fn(rows, x) for x in means[m]]
                held["vals"][m] = {k: float(np.mean([p[k] for p in parts])) for k in MEASURES}
            else:
                held["vals"][m] = naming_metrics(rows, m)
        return held["vals"][m]
    return fn


def contrasts(a, b):
    """(x, y) pairs, each reported as y - x: B - A, the matched seeds, the means, each ensemble against each of
    its own members (R10 is read on these), and each ensemble against the mean of its members."""
    return [("A", "B"), *zip(a, b), ("mean_A", "mean_B"), *((m, "A") for m in a), *((m, "B") for m in b),
            ("mean_A", "A"), ("mean_B", "B")]


def tables(rows, a, b, n_boot):
    from model import score_flagship as sf
    models = [*a, *b, *RESERVED]
    out = {}
    for sname, sub in (("all", rows), ("without Poveda", [r for r in rows if er.POVEDA not in r["person"]])):
        out[sname] = {"n_recordings": len(sub), "n_recordists": len({r["person"] for r in sub}),
                      "naming": sf.boot_table(sub, models, column_metrics({"mean_A": a, "mean_B": b}), n_boot, 0,
                                              contrasts(a, b))}
    return out


def source_field(records, ids):
    """The source column of the val records, or None when they carry none."""
    return next((f for f in SOURCE_FIELDS if all(f in records[k] for k in ids)), None)


def by_source(rows, field, n_boot):
    """Per value of rows[field]: counts and the A and B columns with B - A; ranges from MIN_SOURCE recordings."""
    from model import score_flagship as sf
    out = {}
    for s in sorted({r[field] for r in rows}):
        sub = [r for r in rows if r[field] == s]
        out[s] = {"n_recordings": len(sub), "n_recordists": len({r["person"] for r in sub}),
                  "naming": sf.boot_table(sub, ["A", "B"], naming_metrics, n_boot if len(sub) >= MIN_SOURCE else 0,
                                          0, [("A", "B")])}
    return out


# ---------- the iNaturalist dev part ----------

def dev_load(path, members, a, b, dev_a, dev_b, priors, exclude=None):
    """The dev predictions (score_dev.load_preds, less the excluded ids) and a note of what was read, after every
    check: the files exist, every name is a run of the file, each dev member has finite logits and carries its
    val member's species list and log prior, and the folder score_dev read it from is that val member's (when
    the .json beside the .npz names the folders)."""
    from model import baselines
    from model import score_dev as sd
    baselines.check_lock("dev")
    for f in (path, exclude):
        if f and not Path(f).is_file():
            raise SystemExit(f"no file at {f}")
    preds = sd.load_preds(path)
    runs = list(preds["logits"])
    for x in [*dev_a, *dev_b, *priors]:
        if x not in runs:
            raise SystemExit(f"{x} is not one of the runs {runs} in the dev predictions")
    ids = np.asarray(preds["ids"]).tolist()
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate recording ids in the dev predictions")
    beside = Path(path).with_suffix(".json")
    folders = json.loads(beside.read_text()).get("runs") if beside.is_file() else None
    for val, dev in zip([*a, *b], [*dev_a, *dev_b]):
        arr = members[val]["arr"]
        check_finite(f"dev member {dev}", preds["logits"][dev], preds["log_prior"][dev])
        if not np.array_equal(preds["species_list"], arr["species_list"]) or \
                not np.allclose(preds["log_prior"][dev], arr["log_prior"], rtol=0, atol=1e-6):
            raise SystemExit(f"dev member {dev} does not carry the species list and log prior of val member {val}; "
                             "--dev-a and --dev-b name the networks of --a and --b, in the same order")
        if folders and Path(folders.get(dev, "")).name != val:
            raise SystemExit(f"dev member {dev} was read from {folders.get(dev)}, not from the run {val}")
    info = {"preds": str(path), "members": dict(zip([*dev_a, *dev_b], [*a, *b])),
            "tied_by": ["species list", "log prior"] + (["run folder"] if folders else [])}
    if exclude:
        preds, info["excluded"] = sd.drop_ids(preds, exclude)
    return preds, info


def dev_read(preds, a, b, priors=(), n=2_000, seed=0):
    """The same columns and differences on predictions in score_dev's format (load_preds), with score_dev's
    measures and its bootstrap over observer units: one set of draws for every column."""
    from model import score_dev as sd
    species, units = np.asarray(preds["species"]), np.asarray(preds["unit"])
    lossless = np.asarray(preds["lossless"], bool)
    sp_i = {s: i for i, s in enumerate(np.asarray(preds["species_list"]).tolist())}
    true = np.array([sp_i[s] for s in species.tolist()])
    unit_names = sorted(set(units.tolist()))
    unit_i = np.searchsorted(unit_names, units)
    masks = {"all": np.ones(len(true), bool), "lossless": lossless, "lossy": ~lossless}
    scored = {s: sd.scored_species(species[m], units[m]) for s, m in masks.items()}
    w = sd.unit_draws(len(unit_names), n, seed)
    out = {}
    for label, prior_of in [("own", None)] + [(f"prior_of_{p}", p) for p in priors]:
        ok, prob = {}, {}
        for m in [*a, *b]:
            lp = preds["log_prior"][prior_of or m]
            ok[m] = sd.correct(preds["logits"][m], lp, true)
            prob[m] = er.posterior({"logits": preds["logits"][m], "log_prior": lp})
        for e, mem in (("A", a), ("B", b)):
            p = np.mean([prob[m] for m in mem], axis=0)
            ok[e] = sd.correct(np.log(np.maximum(p, 1e-300)), np.zeros(p.shape[1]), true)
        block = {}
        for s, mask in masks.items():
            si = np.array([scored[s].index(x) if x in scored[s] else -1 for x in species[mask]], int)
            v = {c: sd.measure(ok[c][mask], unit_i[mask], len(unit_names), si, len(scored[s]), w) for c in ok}
            for e, mem in (("mean_A", a), ("mean_B", b)):
                v[e] = {k: np.mean([v[m][k] for m in mem], axis=0) for k in sd.MEASURES}
            block[s] = {c: {k: sd._cell(v[c][k]) for k in sd.MEASURES} for c in v}
            block[s]["delta"] = {f"{y} - {x}": {k: sd._cell(v[y][k] - v[x][k]) for k in sd.MEASURES}
                                 for x, y in contrasts(a, b)}
        out[label] = block
    return {"a": list(a), "b": list(b),
            "n": {"recordings": int(len(true)), "units": len(unit_names), "species": len(set(species.tolist())),
                  **{f"{s}_recordings": int(m.sum()) for s, m in masks.items()},
                  **{f"{s}_units": len(set(units[m].tolist())) for s, m in masks.items()}},
            "species_scored": scored, "boot": n, "seed": seed, "reads": out}


# ---------- the read ----------

def failed_path(out):
    out = Path(out)
    return out.with_name(out.stem + ".failed.json")


def read(a, b, n_boot=2_000, out=RESULTS, log=print, dev=None, allow_seed_mismatch=False):
    """a, b: member names in seed order. dev: None, or {"path", "a", "b", "priors", "exclude"} for the dev read.
    A failed gate is written to failed_path(out); out is written only by a read that passed."""
    t0 = time.time()
    names = [*a, *b]
    members = {n: load_member(n) for n in names}
    check_members(members)
    seeds = check_seeds(members, a, b, allow_seed_mismatch)
    dev_preds = dev and dev_load(dev["path"], members, a, b, dev["a"], dev["b"], dev["priors"], dev.get("exclude"))
    ids = np.asarray(members[names[0]]["arr"]["ids"])
    records, b1 = er.val_rows(ids)
    columns = {n: members[n]["arr"] for n in names}
    columns["A"] = er.ensemble([columns[n] for n in a], ids)
    columns["B"] = er.ensemble([columns[n] for n in b], ids)
    rows = er.build_rows(ids, records, columns, {}, b1)
    fails, got = gate(members, rows)
    log(json.dumps({"gate": got, "failures": fails}, indent=1))
    res = {"a": list(a), "b": list(b), "primary": PRIMARY, "n_val": len(rows),
           "n_recordists": len({r["person"] for r in rows}), "boot": n_boot, "seed": 0,
           "members": {n: {k: members[n][k] for k in ("input", "seed", "train_recordings")} for n in names},
           "seed_check": seeds, "gate": {"passed": not fails, "values": got, "failures": fails}}
    if fails:
        res["stopped"] = "the gate failed; no ensemble is read"
        er.write(res, failed_path(out))
        return res
    res["subsets"] = tables(rows, a, b, n_boot)
    log(f"val read ({time.time() - t0:.0f} s)")
    da, dn = (res["subsets"][s]["naming"]["delta"] for s in ("all", "without Poveda"))
    res["labels"] = {p: {k: er.label(da[p], dn[p], k, 1) for k in MEASURES} for p in da}
    res["label_rule"] = ("description: range includes zero (or the sign flips without Poveda); finding: range "
                         "excludes zero in the better direction and the same sign without Poveda; worse: range "
                         "excludes zero in the worse direction")
    field = source_field(records, ids.tolist())
    if field is None:
        res["per_source"] = {"read": False, "why": "the val records carry no source or origin column"}
    else:
        for r in rows:
            r[field] = records[r["recording_id"]][field]
        res["per_source"] = {"read": True, "field": field, "min_recordings_for_ranges": MIN_SOURCE,
                             "sources": by_source(rows, field, n_boot)}
    if dev:
        res["dev"] = {**dev_preds[1], **dev_read(dev_preds[0], dev["a"], dev["b"], dev["priors"], n_boot)}
        log(f"dev read ({time.time() - t0:.0f} s)")
    er.write(res, out)
    return res


# ---------- the printed table ----------

def cell(c, signed=False):
    if c["value"] is None:
        return "n/a"
    f = "{:+.1f}" if signed else "{:.1f}"
    v = f.format(100 * c["value"])
    return v if c["ci"] is None else f"{v} [{100 * c['ci'][0]:.1f}, {100 * c['ci'][1]:.1f}]"


def table(block, keys, heads):
    """Lines for one {column: {measure: cell}, "delta": {...}} block, in points."""
    lines = [f"{'':26}" + "".join(f"{h:<21}" for h in heads)]
    for name, m in block.items():
        if name != "delta":
            lines.append(f"{name:26}" + "".join(f"{cell(m[k]):<21}" for k in keys))
    for name, m in block.get("delta", {}).items():
        lines.append(f"{name:26}" + "".join(f"{cell(m[k], True):<21}" for k in keys))
    return lines


def render(res):
    seeds = ", ".join(f"{p['a']} {p['seed_a']} / {p['b']} {p['seed_b']}" for p in res["seed_check"]["pairs"])
    lines = [f"A = {' + '.join(res['a'])}", f"B = {' + '.join(res['b'])}",
             f"seeds {'matched' if res['seed_check']['matched'] else 'NOT MATCHED'}: {seeds}",
             "top-1 and top-5 in points [95% range]; primary: B - A, species-balanced top-1"]
    for sname, t in res["subsets"].items():
        lines += ["", f"fold-1 val, {sname}: {t['n_recordings']} recordings, {t['n_recordists']} recordists"]
        lines += table(t["naming"], MEASURES, ("pooled", "species", "recordist", "top-5"))
    p = res["per_source"]
    if p["read"]:
        for s, t in p["sources"].items():
            lines += ["", f"val source {s}: {t['n_recordings']} recordings, {t['n_recordists']} recordists"]
            lines += table(t["naming"], MEASURES, ("pooled", "species", "recordist", "top-5"))
    else:
        lines += ["", f"per source: not read ({p['why']})"]
    for label, block in res.get("dev", {}).get("reads", {}).items():
        for s in ("all", "lossless", "lossy"):
            n = res["dev"]["n"]
            head = f"iNaturalist dev, {s}, prior {label}: {n[f'{s}_recordings']} recordings, {n[f'{s}_units']} units"
            lines += ["", head]
            lines += table(block[s], ("top1", "species_top1", "recordist_top1"), ("pooled", "species", "recordist"))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="members of ensemble A, comma-separated, in seed order")
    ap.add_argument("--b", required=True, help="members of ensemble B, comma-separated, in the same seed order")
    ap.add_argument("--device", default="cpu", choices=["cpu"], help="nothing here runs a network; CPU only")
    ap.add_argument("--boot", type=int, default=2_000)
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--allow-seed-mismatch", action="store_true",
                    help="read even when a[i] and b[i] do not share a seed, and record it (trial runs only)")
    ap.add_argument("--dev-preds", default=None, help="the .npz model.score_dev saved; adds the dev read")
    ap.add_argument("--dev-a", default=None, help="A's members as named in --dev-preds, in --a's order")
    ap.add_argument("--dev-b", default=None, help="B's members as named in --dev-preds, in --b's order")
    ap.add_argument("--dev-prior", action="append", default=[],
                    help="read the dev part with this run's prior on every member too; needed with --dev-preds")
    ap.add_argument("--dev-exclude-ids", default=None, help="a file of dev recording ids to leave out of the read")
    a = ap.parse_args(argv)
    if Path(a.out).resolve() == er.RESULTS.resolve():
        ap.error("--out is the results file of model.ensemble_read; pick another file")
    ma, mb = parse_members(a.a, a.b)
    dev = None
    if a.dev_preds:
        if not a.dev_prior:
            ap.error("--dev-preds needs --dev-prior NAME: the dev read is made with one run's prior on every member")
        da, db = parse_members(a.dev_a or a.a, a.dev_b or a.b)
        if len(da) != len(ma):
            ap.error("--dev-a and --dev-b take as many members as --a and --b")
        dev = {"path": a.dev_preds, "a": da, "b": db, "priors": a.dev_prior, "exclude": a.dev_exclude_ids}
    elif a.dev_a or a.dev_b or a.dev_prior or a.dev_exclude_ids:
        ap.error("the --dev options need --dev-preds")
    res = read(ma, mb, a.boot, a.out, log=lambda s: print(s, flush=True), dev=dev,
               allow_seed_mismatch=a.allow_seed_mismatch)
    if res["gate"]["passed"]:
        print(render(res))
        print(f"written {a.out}; gate passed")
        return 0
    print(f"gate FAILED; {a.out} is not written, the failure is in {failed_path(a.out)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
