"""Score v3, the ECO control and the ECO fine-tune together, once, on fold-1 val and ECO-test.

    uv run --offline python -m model.score_eco

Each run: EMA weights with its own species prior, BatchNorm statistics recomputed on 2,000 seeded windows of its
own train mix (v3 and the control: fold-1 train; ECO run: fold-1 train + ECO-train). Recording-level predictions
as model.train_flagship.predict (all song windows, groups of 4, mean logits and temperature); naming ranks the
logits plus the prior, as the scorer does.

Reported, with recordist-bootstrap 95% ranges shared across runs (deltas paired):
- naming on fold-1 val and on ECO-test: top-1 pooled, species-balanced and recordist-balanced, top-5;
- temperature on fold-1 val: pooled, species-balanced and recordist-balanced error, within-species slope;
- ECO-test air temperatures, per recordist, description only, beside the species average of fold-1 train;
- v3 alone on every air-labelled ECO recording (none of these people are in its training), per recordist.
Also checks that v3 here reproduces its earlier fold-1 val score (top-1 0.547, pooled error 3.38).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model import metrics
from model import train_flagship as tf
from model.finetune_eco import ECO_CACHE, Joint, all_records, load_v3
from model.flagship import CACHE, bn_groups, recompute_bn
from model.score_flagship import boot_table

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"v3": ROOT / "data/.cache/flagship/v3_s0/last.pt",
        "ctrl": ROOT / "data/.cache/flagship/eco_ctrl_s0/last.pt",
        "eco": ROOT / "data/.cache/flagship/eco_s0/last.pt"}
OUT = ROOT / "data/.cache/flagship/eco_compare.json"
V3_EXPECTED = {"top1": 0.547, "pooled_mae": 3.38}


def naming(rows, m):
    ok = defaultdict(list)
    by_p = defaultdict(list)
    for r in rows:
        ok[r["species"]].append(r[f"rank_{m}"] == 0)
        by_p[r["person"]].append(r[f"rank_{m}"] == 0)
    rank = np.array([r[f"rank_{m}"] for r in rows])
    return {"top1": float(np.mean(rank == 0)), "species_top1": float(np.mean([np.mean(v) for v in ok.values()])),
            "recordist_top1": float(np.mean([np.mean(v) for v in by_p.values()])), "top5": float(np.mean(rank < 5))}


def temperature(rows, m):
    return {"pooled_mae": metrics.mae(rows, m), "species_mae": metrics.balanced_mae(rows, m, "species"),
            "recordist_mae": metrics.balanced_mae(rows, m, "person"),
            "within_species_slope": metrics.within_species_slope(rows, m)}


def run_preds(name, path, joint, recs, dev, workers):
    net, info = load_v3(path, dev=dev)
    train = joint.recordings("train") if name == "eco" else joint._a.recordings("train")
    recompute_bn(net, joint, bn_groups(joint, train, tf.BN_WINDOWS, 0), dev, workers=workers)
    net.eval()
    pred = tf.predict(net, joint, recs, dev, workers=workers)
    lp = net.log_prior.cpu().numpy()
    return {k: {"logits": v["logits"] + lp, "T": v["T"]} for k, v in pred.items()}, info["species"]["species"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=metrics.N_BOOT)
    a = ap.parse_args(argv)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    joint = Joint(CACHE, ECO_CACHE)
    records = all_records()
    val, eco_test = joint._a.recordings("val"), joint.recordings("eco_test")
    eco_air = sorted(k for k in joint.part if k.startswith("ECO") and np.isfinite(records[k]["y"]))
    preds, species = {}, None
    for name, path in RUNS.items():
        recs = sorted(set(val + eco_test + (eco_air if name == "v3" else [])))
        preds[name], species = run_preds(name, path, joint, recs, dev, a.workers)
        print(f"{name}: predicted {len(recs)} recordings", flush=True)
    sp_i = {s: i for i, s in enumerate(species)}
    train_y = defaultdict(list)
    for k in joint._a.recordings("train"):
        train_y[records[k]["species"]].append(float(records[k]["y"]))
    sp_mean = {s: float(np.mean(v)) for s, v in train_y.items()}

    def rows_for(recs):
        out = []
        for k in recs:
            r = records[k]
            row = {"recording_id": k, "species": r["species"], "family": r["family"], "person": r["person"],
                   "y": float(r["y"]) if r["y"] is not None else float("nan"), "B1": sp_mean.get(r["species"])}
            for m in preds:
                if k in preds[m]:
                    lg = preds[m][k]["logits"]
                    row[f"rank_{m}"] = int(np.sum(lg > lg[sp_i[r["species"]]]))
                    row[m] = preds[m][k]["T"]
            out.append(row)
        return out

    models = list(RUNS)
    pairs = [("ctrl", "eco"), ("v3", "eco"), ("v3", "ctrl")]
    vr, er = rows_for(val), rows_for(eco_test)
    res = {"n": {"val": len(vr), "eco_test": len(er), "eco_test_recordists": len({r["person"] for r in er}),
                 "eco_air_all": len(eco_air)},
           "val_naming": boot_table(vr, models, naming, a.n_boot, 0, pairs),
           "val_temperature": boot_table(vr, models + ["B1"], temperature, a.n_boot, 0, pairs),
           "eco_test_naming": boot_table(er, models, naming, a.n_boot, 0, pairs)}
    v3n, v3t = res["val_naming"]["v3"]["top1"]["value"], res["val_temperature"]["v3"]["pooled_mae"]["value"]
    res["v3_reproduced"] = {"top1": v3n, "pooled_mae": v3t, "expected": V3_EXPECTED,
                            "ok": abs(v3n - V3_EXPECTED["top1"]) < 0.01 and abs(v3t - V3_EXPECTED["pooled_mae"]) < 0.03}
    by = defaultdict(list)
    for r in er:
        if np.isfinite(r["y"]):
            by[r["person"]].append(r)
    res["eco_test_air_by_recordist"] = {p: {"n": len(v), **{m: round(metrics.mae(v, m), 2) for m in models + ["B1"]}}
                                        for p, v in sorted(by.items())}
    by = defaultdict(list)
    for r in rows_for(eco_air):
        by[r["person"]].append(r)
    res["v3_on_all_eco_air_by_recordist"] = {p: {"n": len(v), "v3": round(metrics.mae(v, "v3"), 2),
                                                 "B1": round(metrics.mae(v, "B1"), 2),
                                                 "slope_v3": metrics.within_species_slope(v, "v3")}
                                             for p, v in sorted(by.items(), key=lambda x: -len(x[1]))}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("n", "v3_reproduced")}, indent=1))
    for key in ("val_naming", "eco_test_naming", "val_temperature"):
        print(key, json.dumps({m: {k: v["value"] for k, v in res[key][m].items()} for m in res[key]
                               if m != "delta"}))
        print("  delta", json.dumps({p: {k: [v["value"], v["ci"]] for k, v in d.items()}
                                     for p, d in res[key]["delta"].items()}))


if __name__ == "__main__":
    main()
