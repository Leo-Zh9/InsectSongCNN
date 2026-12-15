"""Export the fold-1 validation temperature predictions behind the paper to paper/data/. CPU, no training.

Reads the same inputs as experiments/weather_labels/scorecard.py: TW23 and its control from
data/.cache/analysis/temp/TW23_val.npz, the combined network from v3_s0_val.npz, and the species mean (B1) and
chirp-rate formula (B2) from the baseline prediction files. Writes one row per scored recording, with recordists
replaced by codes (R01 is the largest), so make_figures.py runs from the repository alone.

    uv run --offline python -I paper/export_predictions.py
"""
import contextlib, csv, io, json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = Path(__file__).resolve().parent / "data"
TEMP = ROOT / "data/.cache/analysis/temp"
from model import baselines, paths, score_flagship as sf

baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
train_ids, ids = sf.populations(records)
refs = sf.read_references(ids, records)
v3, tw = np.load(TEMP / "v3_s0_val.npz"), np.load(TEMP / "TW23_val.npz")
assert tw["ids"].tolist() == ids and sorted(v3["ids"].tolist()) == ids
cols = {"TW23": dict(zip(ids, tw["T"].tolist())), "TC23": dict(zip(ids, tw["T_control"].tolist())),
        "v3_s0": dict(zip(v3["ids"].tolist(), v3["T"].tolist())), "B1": refs["B1"], "B2": refs["B2"]}

people = Counter(records[k]["person"] for k in ids)
code = {p: f"R{i:02d}" for i, (p, _) in enumerate(sorted(people.items(), key=lambda t: (-t[1], t[0])), 1)}
OUT.mkdir(exist_ok=True)
with open(OUT / "val_temperature.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["recording_id", "species", "genus", "family", "recordist", "y", *cols, "B2_fallback"])
    for k in ids:
        r = records[k]
        w.writerow([k, r["species"], r["genus"], r["family"], code[r["person"]], f"{r['y']:g}",
                    *(f"{cols[c][k]:.4f}" for c in cols), int(cols["B2"][k] == cols["B1"][k])])

licence = {r["recording_id"]: r["license"].rstrip("/").split("/licenses/")[-1]
           for r in csv.DictReader(open(ROOT / "data/records.csv"))}
meta = json.load(open(paths.CACHE / "baselines" / f"{sf.SPLIT}_val.json"))
json.dump({"split": meta["split"], "n_train": meta["n_train"], "n_scored": meta["n_scored"],
           "train_recordists": len({records[k]["person"] for k in train_ids}),
           "licences": {name: dict(Counter(licence[k] for k in part).most_common())
                        for name, part in (("train", train_ids), ("val", ids))},
           "B2_fallback_share": meta["b2"]["fallback_share"], "B2_family_slopes": meta["b2"]["family_slopes"]},
          open(OUT / "baselines_meta.json", "w"), indent=1)
print(f"{len(ids)} recordings, {len(people)} recordists -> {OUT / 'val_temperature.csv'}")
