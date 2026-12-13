"""R20 adoption read: TW23 on the temperature scorecard, fold-1 val. CPU, no training.

TW23 is the mean of xd_TW2's and xd_TW3's readings through NZ4's posterior; TC23 is the same mean of their controls.
Both come from `fresh_seeds.py 2 3` (data/.cache/analysis/temp/TW23_val.npz). v3_s0 is its saved val predictions.
References: v1 (first CNN), B1 (species mean), B2 (chirp-rate formula). Subsets: all val, without Poveda and the
groups of experiments/scope. One set of 2,000 recordist draws serves every column and pair.

    uv run --offline python -I experiments/weather_labels/scorecard.py
"""
import contextlib, io, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
TEMP = ROOT / "data/.cache/analysis/temp"
from model import baselines, metrics, score_flagship as sf

N_BOOT = 2000
V3_GATE = 3.059
CRICKETS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
train_ids, ids = sf.populations(records)

columns = {k: v for k, v in sf.read_references(ids, records).items() if k in ("v1", "B1", "B2")}
v3, tw = np.load(TEMP / "v3_s0_val.npz"), np.load(TEMP / "TW23_val.npz")
assert sorted(v3["ids"].tolist()) == ids and tw["ids"].tolist() == ids
columns["v3_s0"] = dict(zip(v3["ids"].tolist(), v3["T"].tolist()))
columns["TC23"] = dict(zip(ids, tw["T_control"].tolist()))
columns["TW23"] = dict(zip(ids, tw["T"].tolist()))
knn = metrics.fit_knn([records[k] for k in train_ids])([records[k] for k in ids])
rows = sf.scored_rows(ids, records, columns, knn)

models = ["v1", "B2", "B1", "v3_s0", "TC23", "TW23"]
pairs = [(m, "TW23") for m in models[:-1]]
subsets = {"all": rows, "without Poveda": [r for r in rows if sf.POVEDA not in r["person"]],
           "crickets": [r for r in rows if r["family"] in CRICKETS],
           "tree crickets": [r for r in rows if r["genus"] == "Oecanthus"],
           "katydids": [r for r in rows if r["family"] == "Tettigoniidae"],
           "grasshoppers": [r for r in rows if r["family"] == "Acrididae"]}
out = {"boot": N_BOOT, "boot_unit": "recordist", "TW23": "mean of xd_TW2 and xd_TW3 through NZ4's posterior",
       "TC23": "mean of xd_TC2 and xd_TC3 through NZ4's posterior", "v3_s0": "saved val predictions, own posterior"}
for name, sub in subsets.items():
    out[name] = {"n_recordings": len(sub), "n_species": len({r["species"] for r in sub}),
                 "n_recordists": len({r["person"] for r in sub}),
                 "temperature": sf.boot_table(sub, models, sf.temperature_metrics, N_BOOT, 0, pairs)}
got = out["all"]["temperature"]
assert abs(got["v3_s0"]["recordist_mae"]["value"] - V3_GATE) < 5e-4, got["v3_s0"]["recordist_mae"]
out["replaces_v3_s0"] = bool(got["TW23"]["recordist_mae"]["value"] <= V3_GATE)
json.dump(out, open(HERE / "scores_TW23.json", "w"), indent=1)

fmt = lambda v: "   n/a" if v["value"] is None else f"{v['value']:6.3f}"  # noqa: E731
for name in subsets:
    t = out[name]["temperature"]
    print(f"{name}: {out[name]['n_recordings']} recordings, {out[name]['n_recordists']} recordists")
    for m in models:
        print(f"  {m:6s} recordist {fmt(t[m]['recordist_mae'])}  pooled {fmt(t[m]['pooled_mae'])}  "
              f"slope {fmt(t[m]['within_species_slope'])}  partial {fmt(t[m]['across_partial_knn'])}")
    for k, d in t["delta"].items():
        v = d["recordist_mae"]
        print(f"  d {k:16s} {v['value']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")
print("replaces v3_s0:", out["replaces_v3_s0"])
