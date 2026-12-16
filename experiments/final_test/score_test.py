"""The one final read of fold-1 test: the released models (NZ4 naming, TW23 temperature) against the species mean
(B1) and the chirp-rate rule (B2), with the measures and bootstrap fixed before the lock came off (README).

    uv run --offline python -I experiments/final_test/score_test.py

Inputs: the release in data/.cache/release/v1 (the files on Hugging Face, checked against its manifest), the test
cache data/.cache/v3_test (build_test_cache.py), the baselines' test predictions from
`model/baselines.py --split exp1_fold1 --eval test`, and the records. Each recording's groups pass through
chirp_thermometer's Release.read as tools/release_parity.py passes val's. Writes scores.json and
test_predictions.csv here, recordists as codes (T01 the largest). Run it once; its outputs are the result.
"""
import contextlib, csv, io, json, os, sys
os.environ["OMP_NUM_THREADS"] = "4"
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from chirp_thermometer import network as nw  # noqa: E402
from model import baselines, flagship as fl, metrics, paths, score_flagship as sf  # noqa: E402

CACHE = paths.CACHE / "v3_test"
RELEASE = ROOT / "data/.cache/release/v1"
BASE = paths.CACHE / "baselines/exp1_fold1_test_predictions.csv"
N_BOOT, MIN_UNIT = 2000, 5
CRICKETS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
BANDS = [(-50, 12, "<12"), (12, 16, "12-16"), (16, 20, "16-20"), (20, 24, "20-24"), (24, 28, "24-28"),
         (28, 32, "28-32"), (32, 99, ">=32")]
TEMP_MODELS = ["B1", "B2", "TW23"]


def naming(rows, m="NZ4"):
    hit = [r[f"rank_{m}"] == 0 for r in rows]
    by_sp, by_rec = defaultdict(list), defaultdict(list)
    for r, h in zip(rows, hit):
        by_sp[r["species"]].append(h)
        by_rec[r["person"]].append(h)
    return {"top1": float(np.mean(hit)), "species_top1": float(np.mean([np.mean(v) for v in by_sp.values()])),
            "recordist_top1": float(np.mean([np.mean(v) for v in by_rec.values()])),
            "top5": float(np.mean([r[f"rank_{m}"] < 5 for r in rows]))}


def spread(values):
    v = np.asarray(sorted(values))
    return {"units": len(v), "best": float(v.min()), "p10": float(np.percentile(v, 10)),
            "median": float(np.median(v)), "worst": float(v.max())} if len(v) else None


def unit_errors(rows, m, key):
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(abs(r[m] - r["y"]))
    return [float(np.mean(v)) for v in by.values() if len(v) >= MIN_UNIT]


def main():
    baselines.check_lock("test")
    with contextlib.redirect_stdout(io.StringIO()):
        records = baselines.load_rows()
    train_ids, _ = sf.populations(records)
    index, _, _ = sf.read_cache(CACHE)
    groups = sf.recording_groups(index)
    base = {r["recording_id"]: r for r in csv.DictReader(open(BASE))}
    ids = sorted(k for k in groups if k in base)
    left = {"no baseline row": len(set(groups) - set(base)), "no cache row": len(set(base) - set(groups))}
    assert all(records[k]["y"] is not None for k in ids)
    for k in ids:
        assert abs(float(base[k]["y"]) - records[k]["y"]) < 1e-6, k

    rel, cache = nw.Release(RELEASE), fl.Cache(CACHE)
    sp_index = {s: i for i, s in enumerate(rel.species)}
    out = {}
    for n, k in enumerate(ids, 1):
        s, e, m, c = (np.stack(x) for x in zip(*[cache.raw_group(g) for g in groups[k]]))
        out[k] = rel.read(s, e, m, c)
        if n % 500 == 0:
            print(f"{n}/{len(ids)} recordings read", flush=True)

    columns = {"TW23": {k: float(out[k]["temperature"]) for k in ids},
               "B1": {k: float(base[k]["B1"]) for k in ids}, "B2": {k: float(base[k]["B2"]) for k in ids}}
    knn = metrics.fit_knn([records[k] for k in train_ids])([records[k] for k in ids])
    rows = sf.scored_rows(ids, records, columns, knn)
    outside = 0
    for r in rows:
        p = out[r["recording_id"]]["probabilities"]
        order = np.argsort(-p, kind="stable")
        i = sp_index.get(r["species"])
        outside += i is None
        r["rank_NZ4"] = int(np.where(order == i)[0][0]) if i is not None else len(p)
        r["top1_NZ4"], r["conf_NZ4"] = rel.species[order[0]], float(p[order[0]])

    people = Counter(r["person"] for r in rows)
    code = {p: f"T{i:02d}" for i, (p, _) in enumerate(sorted(people.items(), key=lambda t: (-t[1], t[0])), 1)}
    largest = max(people, key=people.get)
    subsets = {"all": rows, "without the largest recordist": [r for r in rows if r["person"] != largest],
               "crickets": [r for r in rows if r["family"] in CRICKETS],
               "tree crickets": [r for r in rows if r["genus"] == "Oecanthus"],
               "katydids": [r for r in rows if r["family"] == "Tettigoniidae"],
               "grasshoppers": [r for r in rows if r["family"] == "Acrididae"]}
    pairs = [("B2", "TW23"), ("B1", "TW23")]
    res = {"set": "fold-1 test, read once", "boot": N_BOOT, "boot_unit": "recordist", "left_out": left,
           "species_outside_the_203": outside, "largest_recordist_recordings": people[largest]}
    for name, sub in subsets.items():
        res[name] = {"n_recordings": len(sub), "n_species": len({r["species"] for r in sub}),
                     "n_recordists": len({r["person"] for r in sub}),
                     "temperature": sf.boot_table(sub, TEMP_MODELS, sf.temperature_metrics, N_BOOT, 0, pairs)}
        if name in ("all", "without the largest recordist"):
            res[name]["naming"] = sf.boot_table(sub, ["NZ4"], naming, N_BOOT, 0)
    sp_hits = defaultdict(list)
    for r in rows:
        sp_hits[r["species"]].append(r["rank_NZ4"] == 0)
    res["spread"] = {
        "naming_per_species_5plus": spread([np.mean(v) for v in sp_hits.values() if len(v) >= 5]),
        "naming_per_species_20plus": spread([np.mean(v) for v in sp_hits.values() if len(v) >= 20]),
        "naming_species_at_85_5plus": int(sum(np.mean(v) >= 0.85 for v in sp_hits.values() if len(v) >= 5)),
        "temperature_per_recordist_5plus": {m: spread(unit_errors(rows, m, "person")) for m in TEMP_MODELS},
        "temperature_per_species_5plus": {m: spread(unit_errors(rows, m, "species")) for m in TEMP_MODELS},
        "TW23_error_quantiles": {q: float(np.percentile([abs(r["TW23"] - r["y"]) for r in rows], q))
                                 for q in (50, 75, 90, 95, 100)},
        "bands": [{"band": lab, "recordings": len(b), "recordists": len({r["person"] for r in b}),
                   **{m: float(np.mean([abs(r[m] - r["y"]) for r in b])) for m in TEMP_MODELS},
                   "TW23_signed": float(np.mean([r["TW23"] - r["y"] for r in b]))}
                  for lo, hi, lab in BANDS if (b := [r for r in rows if lo <= r["y"] < hi])]}
    json.dump(res, open(HERE / "scores.json", "w"), indent=1)
    with open(HERE / "test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "species", "genus", "family", "recordist", "y", "TW23", "B1", "B2",
                    "NZ4_top1", "NZ4_top1_probability", "rank_true_species"])
        for r in rows:
            w.writerow([r["recording_id"], r["species"], r["genus"], r["family"], code[r["person"]], f"{r['y']:g}",
                        f"{r['TW23']:.4f}", f"{r['B1']:.4f}", f"{r['B2']:.4f}", r["top1_NZ4"],
                        f"{r['conf_NZ4']:.4f}", r["rank_NZ4"]])
    t, nm = res["all"]["temperature"], res["all"]["naming"]["NZ4"]
    print(f"{len(rows)} recordings, {res['all']['n_recordists']} recordists, {res['all']['n_species']} species")
    for m in TEMP_MODELS:
        print(f"  {m:5s} recordist MAE {t[m]['recordist_mae']}  pooled {t[m]['pooled_mae']['value']}"
              f"  slope {t[m]['within_species_slope']['value']}")
    print("  TW23 - B2 recordist:", t["delta"]["TW23 - B2"]["recordist_mae"])
    print("  naming:", {k: v["value"] for k, v in nm.items()})


if __name__ == "__main__":
    main()
