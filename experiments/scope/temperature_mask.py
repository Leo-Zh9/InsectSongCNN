"""Scope study, first experiment: v3_s0's temperature readout on cricket val with its species posterior limited to
the 30 cricket classes. No training, no forward pass: v3_s0's per-group logits (log prior included), 16 readings,
A and slope are the ones experiments/temp_posterior/extract.py saved (groups_v3_s0.npz, git-ignored; rebuild with
`nice -n 10 uv run --offline python -I experiments/temp_posterior/extract.py v3_s0`, CPU, 4 threads).

Readouts, each per group of 4 song windows and then the recording mean, as v3_s0 predicts (N2):
- as_is: p = softmax(group logits);
- masked: p = softmax over the 30 cricket classes only (the other 173 set to zero, the rest renormalised);
- true: p = one-hot of the true species.
B1 = species mean (baselines). Rows: fold-1 val recordings of the 30 cricket classes (Gryllidae, Trigonidiidae,
Gryllotalpidae) as experiments/scope/analyse.py defines them, and their Oecanthus rows. Scorers are the project's:
metrics.balanced_mae by person, metrics.within_species_slope, score_flagship.boot_table (2,000 recordist draws,
seed 0, one set of draws for every column, paired differences). Locked test rows and ECO-test are not read.
Writes temperature_mask.json (counts and metrics only) next to this file.

    cd <repo> && nice -n 10 uv run --offline python -I experiments/scope/temperature_mask.py
"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
from model import baselines, metrics, score_flagship as sf  # noqa: E402

CRICKET_FAMS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
POVEDA = sf.POVEDA
COLS = ("B1", "as_is", "masked", "true")
PAIRS = [("as_is", "masked"), ("as_is", "true"), ("B1", "as_is"), ("B1", "masked"), ("B1", "true")]

baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
_, val_ids = sf.populations(records)
assert len(val_ids) == 794 and all(records[k]["y"] is not None for k in val_ids)

G = np.load(ROOT / "experiments/temp_posterior/groups_v3_s0.npz")
owner, species = G["owner"].tolist(), G["species"].tolist()
assert sorted(set(owner)) == val_ids
fam = {}
for r in records.values():
    fam.setdefault(r["species"], r["family"])
cricket = np.array([fam[s] in CRICKET_FAMS for s in species])
assert cricket.sum() == 30, cricket.sum()

pos = {k: i for i, k in enumerate(val_ids)}
gi = np.array([pos[k] for k in owner])
n_g = np.bincount(gi, minlength=len(val_ids)).astype(float)
sp_i = {s: i for i, s in enumerate(species)}
true = np.array([sp_i[records[k]["species"]] for k in val_ids])


def rec_mean(x):
    out = np.zeros(len(val_ids))
    np.add.at(out, gi, x)
    return out / n_g


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


A, slope, r = (G[k].astype(np.float64) for k in ("A", "slope", "r"))
z = G["logits"].astype(np.float64)
P = {"as_is": softmax(z), "masked": softmax(np.where(cricket, z, -np.inf)), "true": np.eye(len(species))[true[gi]]}
T = {c: rec_mean(p @ A + ((p @ slope) * r).sum(1)) for c, p in P.items()}

# gates: the rebuilt readouts against v3_s0's saved val predictions
V3 = np.load(ROOT / "data/.cache/analysis/temp/v3_s0_val.npz")
v_pos = {str(k): i for i, k in enumerate(V3["ids"])}
order = np.array([v_pos[k] for k in val_ids])
gates = {"max_abs_gap_as_is_vs_saved_T": float(np.abs(T["as_is"] - V3["T"][order]).max()),
         "max_abs_gap_true_vs_saved_T_true": float(np.abs(T["true"] - V3["T_true"][order]).max())}
assert max(gates.values()) < 1e-3, gates
b1 = sf.read_references(val_ids, records, {"B1": (sf.BASE_PREDS, "B1")})["B1"]

rows = []
for i, k in enumerate(val_ids):
    rec = records[k]
    row = {f: rec[f] for f in ("recording_id", "y", "species", "genus", "family", "person", "group")}
    row["B1"] = b1[k]
    for c in ("as_is", "masked", "true"):
        row[c] = float(T[c][i])
    rows.append(row)

# posterior mass outside the 30 classes on cricket rows (as_is, group level, then recording mean)
out_mass = rec_mean((P["as_is"] * ~cricket).sum(1))


def temp_fn(rs, m):
    return {"recordist_mae": metrics.balanced_mae(rs, m, "person"),
            "within_species_slope": metrics.within_species_slope(rs, m)}


def block(rs):
    out = {}
    for name, sub in (("all", rs), ("without Poveda", [x for x in rs if POVEDA not in x["person"]])):
        idx = np.array([pos[x["recording_id"]] for x in sub])
        out[name] = {"n": len(sub), "recordists": len({x["person"] for x in sub}),
                     "species": len({x["species"] for x in sub}),
                     "species_with_3plus": sum(sum(x["species"] == s for x in sub) >= 3 for s in {x["species"] for x in sub}),
                     "mean_posterior_mass_outside_crickets": round(float(out_mass[idx].mean()), 3),
                     "recordings_with_mass_outside_over_half": int((out_mass[idx] > 0.5).sum()),
                     "temperature": sf.boot_table(sub, list(COLS), temp_fn, metrics.N_BOOT, 0, PAIRS)}
    return out


crick_rows = [x for x in rows if x["family"] in CRICKET_FAMS]
oec_rows = [x for x in rows if x["genus"] == "Oecanthus"]
assert len(crick_rows) == 325 and len({x["person"] for x in crick_rows}) == 28, (len(crick_rows),)
assert len(oec_rows) == 57 and len({x["person"] for x in oec_rows}) == 11, (len(oec_rows),)

res = {"note": "fold-1 val only; no locked test label or ECO-test row read; recordists by count only",
       "network": "v3_s0", "posterior_level": "group of 4 song windows, then recording mean (as v3_s0 predicts)",
       "mask": "30 cricket classes (Gryllidae, Trigonidiidae, Gryllotalpidae), applied on every row read here",
       "n_boot": metrics.N_BOOT, "seed": 0, "gates": {k: float(f"{v:.2e}") for k, v in gates.items()},
       "crickets": block(crick_rows), "Oecanthus": block(oec_rows)}
json.dump(res, open(HERE / "temperature_mask.json", "w"), indent=1)

for g in ("crickets", "Oecanthus"):
    for s, b in res[g].items():
        t = b["temperature"]
        print(g, s, b["n"], b["recordists"], "mass out", b["mean_posterior_mass_outside_crickets"])
        for c in COLS:
            print(f"  {c:7s} MAE {t[c]['recordist_mae']['value']} {t[c]['recordist_mae']['ci']}"
                  f"  slope {t[c]['within_species_slope']['value']} {t[c]['within_species_slope']['ci']}")
        for d, v in t["delta"].items():
            print(f"  {d:16s} MAE {v['recordist_mae']['value']} {v['recordist_mae']['ci']}"
                  f"  slope {v['within_species_slope']['value']} {v['within_species_slope']['ci']}")
print("gates", res["gates"])
