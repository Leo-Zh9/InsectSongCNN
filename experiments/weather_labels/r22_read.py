"""R22 read: xd_TL against xd_TW at the same seed on fold-1 val, every temperature through NZ4's posterior.

Readings as fresh_seeds.py takes them: per-group readings from experiments/temp_posterior/extract.py
(groups_<run>.npz); a recording's posterior is the mean over xd_NZ0..3 of softmax(logits + log prior); temperature
per group is p @ A + ((p @ slope) * r).sum(1), averaged over the recording's groups. TL23, TW23 and TC23 average an
arm's readings over seeds 2 and 3. One set of 2,000 recordist draws (seed 0) serves every column and pair.

Applies notes/DECISIONS.md R22 as written. After seed 2: d = TL2 minus TW2 of 0 or above closes the arm. With seeds
2 and 3, two outcomes: "meets_the_rule" needs R20's rule on d, the hot-end guard and the codec guard (codec_guard.py
TL2 TC2 TL3 TC3, run as it stands); "replaces_TW23" needs that and TL23 at TW23's 2.801 or lower; "failing" names
the clauses that do not hold. The stop, "both pairs negative" and the sign without Poveda read unrounded values.
Mean d meets -0.10 at three decimals, its range is the rounded one of the table, the hot end meets 4.94 at two
decimals and TL23 meets 2.801 at three. Beside, with no rule: error by true-temperature band (E6, the bands of
experiments/spread), the within-species slope, the mean signed error, the groups of scorecard.py and d against TW
warmed by 0.47. Writes scores_TL_<seeds>.json. CPU, no training.

A real read refuses an xd_TL run that did not finish and a groups file older than the run's last.pt: extract.py
reads whatever last.pt exists and skips the run from then on.

--dry proves the script on finished networks: xd_TW stands in for TL and xd_TC for TW, which gives the numbers of
scores_fresh_<seeds>.json and TW23's 2.801 and 4.69. It writes no file.

    uv run --offline python -I experiments/weather_labels/r22_read.py 2 [3] [--dry]
"""
import contextlib, csv, io, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
GROUPS = ROOT / "experiments/temp_posterior"
WORK = ROOT / "data/.cache/weather/work"
from model import baselines, metrics, score_flagship as sf

DRY = "--dry" in sys.argv
SEEDS = [a for a in sys.argv[1:] if a != "--dry"] or ["2"]
if SEEDS not in (["2"], ["2", "3"]):
    raise SystemExit("usage: r22_read.py 2 [3] [--dry]")
RUN = {"TL": "TW", "TW": "TC", "TC": "TC"} if DRY else {"TL": "TL", "TW": "TW", "TC": "TC"}
N_BOOT = 2000
WARM = 0.47                                     # TW23 minus TC23 on val
MEAN_D, HOT, HOT_REF, HOT_SLACK, MAE_REF = -0.10, 28.0, 4.69, 0.25, 2.801
BANDS = [(-50, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 99)]
CRICKETS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
REPLACES = "TL23 reads 2.801 or lower"
baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
_, ids = sf.populations(records)

if not DRY:
    from model import score_dev as sd
    for s in SEEDS:
        run, kept = ROOT / f"data/.cache/flagship/xd_TL{s}", GROUPS / f"groups_xd_TL{s}.npz"
        sd.check_finished(run)
        if kept.exists() and kept.stat().st_mtime < (run / "last.pt").stat().st_mtime:
            raise SystemExit(f"refused: {kept.name} is older than xd_TL{s}/last.pt; remove it and extract again")
for s in SEEDS:
    for run in sorted(set(RUN.values())):
        if not (GROUPS / f"groups_xd_{run}{s}.npz").exists():
            raise SystemExit(f"no groups_xd_{run}{s}.npz: nice -n 10 uv run --offline python -I "
                             f"experiments/temp_posterior/extract.py xd_{run}{s}")
G = {f"{arm}{s}": np.load(GROUPS / f"groups_xd_{RUN[arm]}{s}.npz") for s in SEEDS for arm in RUN}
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
    z = np.load(ROOT / f"data/.cache/flagship/xd_NZ{k}/passes/p17_val.npz", allow_pickle=False)
    zs, zid = z["species_list"].tolist(), z["ids"].tolist()
    assert sorted(zid) == ids and set(zs) == set(species)
    o, m = np.array([zid.index(i) for i in ids]), np.array([zs.index(s) for s in species])
    members.append(softmax(z["logits"][o][:, m].astype(np.float64) + z["log_prior"][m].astype(np.float64)))
P_NZ4 = np.mean(members, axis=0)

T = {}
for n, g in G.items():
    A, slope, r = (g[f].astype(np.float64) for f in ("A", "slope", "r"))
    p = P_NZ4[gi]
    T[n] = rec_mean(p @ A + ((p @ slope) * r).sum(1))
tags = list(SEEDS)
if len(SEEDS) > 1:
    tags.append("23")
    for arm in RUN:
        T[f"{arm}23"] = np.mean([T[f"{arm}{s}"] for s in SEEDS], axis=0)
for t in tags:
    T[f"TW{t}+{WARM}"] = T[f"TW{t}"] + WARM

rows = []
for i, k in enumerate(ids):
    row = {f: records[k][f] for f in ("recording_id", "y", "person", "species", "genus", "family")}
    row.update({c: float(t[i]) for c, t in T.items()})
    rows.append(row)


def mae(rs, m):
    return metrics.balanced_mae(rs, m, "person")


def fn(rs, m):
    if m == "mean d":
        return {"recordist_mae": float(np.mean([mae(rs, f"TL{s}") - mae(rs, f"TW{s}") for s in SEEDS]))}
    return {"recordist_mae": mae(rs, m)}


def pooled(rs, m, lo=-np.inf, hi=np.inf):
    """(recordings, recordists, mean absolute error, mean signed error) where lo <= true temperature < hi."""
    sub = [r for r in rs if lo <= float(r["y"]) < hi]
    e = np.array([r[m] - float(r["y"]) for r in sub])
    return len(sub), len({r["person"] for r in sub}), float(np.abs(e).mean()), float(e.mean())


def beside(rs, m):
    r3 = lambda x: round(float(x), 3)  # noqa: E731
    return {"pooled_mae": r3(pooled(rs, m)[2]), "mean_signed_error": r3(pooled(rs, m)[3]),
            "within_species_slope": r3(metrics.within_species_slope(rs, m)),
            "at_28_or_above": r3(pooled(rs, m, HOT)[2]), "below_16": r3(pooled(rs, m, hi=16)[2]),
            "by_true_temperature": [dict(zip(("from", "below", "recordings", "recordists", "mean_error",
                                              "mean_signed_error"), (lo, hi, n, who, r3(e), r3(s))))
                                    for lo, hi in BANDS for n, who, e, s in [pooled(rs, m, lo, hi)]]}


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
    assert len(out["pairs"]) == len(runs) // 2 and (len(runs) == 2 or out["verdict"]), p.stdout
    return out


def dev_station_rows():
    """Dev recordings with a station label on disk; build_wx.py labels part "train" only."""
    with open(ROOT / "data/.cache/expand/inat/v3/records.csv", newline="", encoding="utf-8") as f:
        dev = {r["recording_id"] for r in csv.DictReader(f) if r["part"] == "dev"}
    return sum(r["id"] in dev and r.get("label") is not None
               for name in ("wx_matched.json", "wxl_matched.json") for r in json.loads((WORK / name).read_text()))


columns = [c for c in T if "+" not in c]
models = list(T) + ["mean d"]
pairs = [(f"TW{t}", f"TL{t}") for t in tags]
warmed = [(f"TW{t}+{WARM}", f"TL{t}") for t in tags]
subsets = {"all": rows, "without Poveda": [r for r in rows if sf.POVEDA not in r["person"]]}
groups = {"crickets": [r for r in rows if r["family"] in CRICKETS],
          "tree crickets": [r for r in rows if r["genus"] == "Oecanthus"],
          "katydids": [r for r in rows if r["family"] == "Tettigoniidae"],
          "grasshoppers": [r for r in rows if r["family"] == "Acrididae"]}
out = {"decision": "R22", "seeds": SEEDS, "runs": {f"{arm}{s}": f"xd_{RUN[arm]}{s}" for s in SEEDS for arm in RUN},
       "set": "fold-1 val", "boot": N_BOOT, "boot_unit": "recordist", "metric": "recordist-balanced MAE, degC",
       "posterior": "NZ4 (mean of xd_NZ0..3)", "d": "TL minus TW at the same seed"}
for name, sub in subsets.items():
    out[name] = sf.boot_table(sub, models, fn, N_BOOT, 0, pairs + warmed)
    out[name]["n_recordings"] = len(sub)
d = {t: mae(rows, f"TL{t}") - mae(rows, f"TW{t}") for t in tags}
delta = {name: {t: out[name]["delta"][f"TL{t} - TW{t}"]["recordist_mae"] for t in tags} for name in subsets}
out["stop_after_seed_2"] = {"rule": "d of 0 or above closes this arm as built", "d": delta["all"]["2"],
                            "d_without_Poveda": delta["without Poveda"]["2"], "closed": bool(d["2"] >= 0)}

if len(SEEDS) > 1:
    mean_d, mean_wp = (out[name]["mean d"]["recordist_mae"] for name in subsets)
    hot = {m: pooled(rows, m, HOT)[2] for m in ("TL23", "TW23")}
    tl23 = out["all"]["TL23"]["recordist_mae"]["value"]
    if not DRY:                                 # the inputs are the networks R22 fixed its two figures on
        assert out["all"]["TW23"]["recordist_mae"]["value"] == MAE_REF and round(hot["TW23"], 2) == HOT_REF
    guard = codec([f"{RUN[arm]}{s}" for s in SEEDS for arm in ("TL", "TC")])
    limit = round(HOT_REF + HOT_SLACK, 2)
    clauses = {
        "mean d of the two pairs -0.10 or lower": (mean_d["value"] <= MEAN_D, mean_d),
        "range of mean d excludes zero, upper end below 0": (mean_d["ci"][1] < 0, mean_d["ci"]),
        "both pairs negative": (all(d[s] < 0 for s in SEEDS), {s: delta["all"][s]["value"] for s in SEEDS}),
        "same sign without Poveda": (float(np.mean([mae(subsets["without Poveda"], f"TL{s}")
                                                    - mae(subsets["without Poveda"], f"TW{s}") for s in SEEDS])) < 0,
                                     mean_wp),
        "hot end: TL23 at 28 degC or above at most 0.25 above TW23's 4.69":
            (round(hot["TL23"], 2) <= limit, {"TL23": round(hot["TL23"], 3), "limit": limit,
                                              "TW23": round(hot["TW23"], 3)}),
        "codec guard": (guard["verdict"] == "pass", guard),
        REPLACES: (tl23 <= MAE_REF, tl23)}
    meets = all(ok for k, (ok, _) in clauses.items() if k != REPLACES)
    out["adopt_after_seed_3"] = {"clauses": {k: {"holds": bool(ok), "read": v} for k, (ok, v) in clauses.items()},
                                 "failing": [k for k, (ok, _) in clauses.items() if not ok],
                                 "meets_the_rule": meets, "replaces_TW23": meets and clauses[REPLACES][0]}

n_dev = dev_station_rows()
out["beside_no_rule"] = {
    "columns": {m: beside(rows, m) for m in T},
    "d_against_TW_warmed": {name: {f"{b} - {a}": out[name]["delta"][f"{b} - {a}"]["recordist_mae"]
                                   for a, b in warmed} for name in subsets},
    "groups": {name: {"n_recordings": len(sub), "n_species": len({r["species"] for r in sub}),
                      "n_recordists": len({r["person"] for r in sub}),
                      **sf.boot_table(sub, columns + ["mean d"], fn, N_BOOT, 0, pairs)}
               for name, sub in groups.items()},
    "dev_station": None,
    "dev_station_reason": f"{n_dev} dev recordings carry a station label on disk and the read of them is not built"
                          if n_dev else "no dev recording has a station label on disk: build_wx.py labels part "
                          "\"train\" only (wx_matched.json and wxl_matched.json hold 0 dev rows)"}
if len(SEEDS) == 1:                             # no rule at one seed, so a failed dev read does not hold the stop up
    try:
        out["beside_no_rule"]["codec_seed_2"] = codec([f"{RUN['TL']}2", "TC2"])
    except (SystemExit, AssertionError) as e:
        out["beside_no_rule"]["codec_seed_2"] = {"error": str(e)}
if not DRY:
    json.dump(out, open(HERE / f"scores_TL_{'_'.join(SEEDS)}.json", "w"), indent=1)

if DRY:
    print("dry: " + ", ".join(f"{k} is {v}" for k, v in out["runs"].items()) + "; nothing written")
for name in subsets:
    t = out[name]
    print(name)
    for c in columns:
        print(f"  {c:6s} {t[c]['recordist_mae']['value']:.3f}")
    for k, v in t["delta"].items():
        v = v["recordist_mae"]
        print(f"  d {k:18s} {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")
    v = t["mean d"]["recordist_mae"]
    print(f"  mean d {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")
for c in columns:
    b = out["beside_no_rule"]["columns"][c]
    print(f"beside {c:6s} pooled {b['pooled_mae']:.3f}  signed {b['mean_signed_error']:+.3f}  slope "
          f"{b['within_species_slope']:.3f}  28 or above {b['at_28_or_above']:.3f}  below 16 {b['below_16']:.3f}")
s = out["stop_after_seed_2"]
print(f"stop after seed 2: d {s['d']['value']:+.3f}; {'closed' if s['closed'] else 'open: seed 3 runs'}")
if len(SEEDS) > 1:
    a = out["adopt_after_seed_3"]
    for k, v in a["clauses"].items():
        print(f"  {'holds' if v['holds'] else 'FAILS'}: {k}")
    g = a["clauses"]["codec guard"]["read"]
    print("  codec: " + "; ".join(f"{k} {v['value']:+.3f} (bound {v['bound']:.3f})"
                                  for k, v in {**g["pairs"], "mean": g["mean"]}.items()))
    print("meets the rule:", a["meets_the_rule"], "| replaces TW23:", a["replaces_TW23"],
          "| failing:", "; ".join(a["failing"]) or "none")
if n_dev:
    raise SystemExit(f"{n_dev} dev recordings carry a station label now: R22's dev read has rows and is not built")
