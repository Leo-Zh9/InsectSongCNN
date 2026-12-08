"""Description only: naming on ECO-test for naming_s0 and species_s0 (development evidence, no rule uses it)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from model import train_flagship as tf
from model.finetune_eco import ECO_CACHE, Joint, all_records, load_v3
from model.flagship import CACHE, bn_groups, recompute_bn
from model.score_flagship import boot_table
from model.score_eco import naming

dev = torch.device("mps")
joint = Joint(CACHE, ECO_CACHE)
records = all_records()
eco_test = joint.recordings("eco_test")
F = "data/.cache/flagship/"
runs = {"naming": (F + "naming_s0/last.pt", joint._a.recordings("train")),
        "specialist": (F + "species_s0/last.pt", joint.recordings("train"))}
preds, species = {}, None
for name, (path, train) in runs.items():
    net, info = load_v3(path, dev=dev)
    recompute_bn(net, joint, bn_groups(joint, train, tf.BN_WINDOWS, 0), dev, workers=0)
    net.eval()
    p = tf.predict(net, joint, eco_test, dev, workers=0)
    lp = net.log_prior.cpu().numpy()
    preds[name] = {k: v["logits"] + lp for k, v in p.items()}
    species = info["species"]["species"]
    print(name, len(p), flush=True)
sp_i = {s: i for i, s in enumerate(species)}
rows = []
for k in eco_test:
    r = records[k]
    if r["species"] not in sp_i:
        continue
    row = {"recording_id": k, "species": r["species"], "person": r["person"]}
    for m in preds:
        lg = preds[m][k]
        row[f"rank_{m}"] = int(np.sum(lg > lg[sp_i[r["species"]]]))
    rows.append(row)
res = {"n": len(rows), "n_recordists": len({r["person"] for r in rows}),
       "eco_test_naming": boot_table(rows, list(preds), naming, 2000, 0, [("naming", "specialist")])}
out = "experiments/species_specialist/eco_test_description.json"
open(out, "w").write(json.dumps(res, indent=1))
print("written", out)
