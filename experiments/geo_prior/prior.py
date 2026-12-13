"""A place-and-season prior on NZ4's posterior, scored on fold-1 val and on the iNaturalist dev set.

The prior multiplies a recording's posterior by 0.05 for every species with no training recording within 500 km and
by p(month | species) ** 0.5, then renormalises. It reads training metadata only: coordinates and dates of the
recordings xd_NZ0 trains on. A recording without coordinates or without a month keeps that factor at 1, and so does
a species with no located training recording. FIXED is the reported variant; the other nine VARIANTS serve the
cross-picked read (a variant picked on one set and judged on the other).

Val posteriors come from each run's passes/p17_val.npz. Dev logits come from one CPU read of xd_NZ0 to xd_NZ3
(model.score_dev.read_runs), kept in data/.cache/analysis/geo_prior/dev_nz4.npz; dev scoring uses species_s0's prior
and experiments/expand_data/dev_exclude_ids.txt, as R14's measure does. Ranges: paired recordist bootstrap, 2,000
draws (score_flagship.boot_table). Reads train, val and dev rows only. Writes results.json beside this file.

    nice -n 10 uv run --offline python -I experiments/geo_prior/prior.py
"""
import contextlib
import csv
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
from model import baselines, metrics  # noqa: E402
from model import finetune_eco as fe  # noqa: E402
from model import score_flagship as sf  # noqa: E402

RUNS = [ROOT / "data/.cache/flagship" / f"xd_NZ{k}" for k in range(4)]
DEV_PREDS = ROOT / "data/.cache/analysis/geo_prior/dev_nz4.npz"
DEV_PRIOR = ROOT / "data/.cache/analysis/naming/species_s0_val.npz"
DEV_EXCLUDE = ROOT / "experiments/expand_data/dev_exclude_ids.txt"
RADIUS_KM = 500.0
KERNEL_KM = 300.0
VARIANTS = [
    {"radius": 500.0, "eps": 0.05},
    {"radius": 250.0, "eps": 0.05},
    {"radius": 1000.0, "eps": 0.05},
    {"radius": 500.0, "eps": 0.2},
    {"floor": 0.01},
    {"floor": 0.05},
    {"month_pow": 1.0},
    {"month_pow": 0.5},
    {"radius": 500.0, "eps": 0.05, "month_pow": 0.5},
    {"floor": 0.05, "month_pow": 0.5},
]
FIXED = 8
N_BOOT, SEED = metrics.N_BOOT, 0


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def place(lat, lon):
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def month(date):
    m = (date or "")[5:7]
    return int(m) if m.isdigit() and 1 <= int(m) <= 12 else None


def km(lat, lon, lats, lons):
    p = np.pi / 180
    h = np.sin((lats - lat) * p / 2) ** 2 + np.cos(lat * p) * np.cos(lats * p) * np.sin((lons - lon) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.minimum(1.0, h)))


def train_meta(records, train_ids, info):
    """(species, lat, lon, date) of every recording the run trains on."""
    out = [(records[k]["species"], records[k]["lat"], records[k]["lon"], records[k]["date"]) for k in train_ids]
    eco = {r["recording_id"] for r in csv.DictReader(open(Path(info["eco_cache"]) / "index.csv"))
           if r["part"] == "train"}
    with open(fe.ECO_RECORDS, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = next(rows)
        rid, cols = head.index("recording_id"), [head.index(c) for c in ("species", "lat", "lon", "date")]
        out += [tuple(r[c] for c in cols) for r in rows if r[rid] in eco]
    for name, root in info["extra_caches"].items():
        meta = {r["recording_id"]: r for r in csv.DictReader(open(Path(root) / "meta_rows.csv", encoding="utf-8"))}
        out += [(r["species"], meta[k]["lat"], meta[k]["lon"], meta[k]["date"])
                for k, r in fe.extra_records(root, name).items() if r["part"] == "train"]
    if len(out) != info["train_recordings"]:
        raise SystemExit(f"{len(out)} train rows found, the run trains on {info['train_recordings']}")
    return out


class Prior:
    def __init__(self, train, species):
        ix = {s: i for i, s in enumerate(species)}
        loc, months = [[] for _ in species], np.zeros((len(species), 12))
        for s, lat, lon, date in train:
            if place(lat, lon):
                loc[ix[s]].append(place(lat, lon))
            if month(date):
                months[ix[s], month(date) - 1] += 1
        self.loc = [np.array(v) for v in loc]
        smooth = 0.5 * months + 0.25 * np.roll(months, 1, 1) + 0.25 * np.roll(months, -1, 1) + 0.5
        self.p_month = smooth / smooth.sum(1, keepdims=True)
        self.counts = {"recordings": len(train), "with_coordinates": int(sum(len(v) for v in loc)),
                       "with_month": int(months.sum()),
                       "species_without_located_recording": int(sum(not v for v in loc))}

    def features(self, rows):
        """rows: (lat, lon, date). Per row and species: km to the nearest training recording and a 300 km
        kernel density (NaN without coordinates on either side); per row the month index, -1 if unknown."""
        near, dens = np.full((len(rows), len(self.loc)), np.nan), np.full((len(rows), len(self.loc)), np.nan)
        mon = np.array([(month(d) or 0) - 1 for _, _, d in rows])
        for i, (lat, lon, _) in enumerate(rows):
            if place(lat, lon):
                for s, a in enumerate(self.loc):
                    if len(a):
                        d = km(*place(lat, lon), a[:, 0], a[:, 1])
                        near[i, s], dens[i, s] = d.min(), np.exp(-0.5 * (d / KERNEL_KM) ** 2).mean()
        return near, dens, mon

    def apply(self, p, feats, v):
        near, dens, mon = feats
        q = p.copy()
        if "radius" in v:
            q = np.where(near > v["radius"], q * v["eps"], q)
        if "floor" in v:
            q = q * np.where(np.isnan(dens), 1.0, dens + v["floor"])
        if "month_pow" in v:
            has = mon >= 0
            q[has] = q[has] * self.p_month[:, mon[has]].T ** v["month_pow"]
        return q / q.sum(1, keepdims=True)


def balanced(ok, keys):
    n = Counter(keys)
    hit = Counter(k for k, o in zip(keys, ok) if o)
    return 100 * float(np.mean([hit[k] / n[k] for k in n]))


def boot(person, species, ok0, ok1, second):
    """NZ4 against NZ4 with the prior: pooled top-1 and `second` (top-1 balanced over species or over persons)."""
    key = "species" if second == "species_top1" else "person"
    rows = [{"person": p, "species": s, "NZ4": bool(a), "prior": bool(b)}
            for p, s, a, b in zip(person, species, ok0, ok1)]

    def fn(rs, m):
        return {"top1": 100 * float(np.mean([r[m] for r in rs])),
                second: balanced([r[m] for r in rs], [r[key] for r in rs])}
    return sf.boot_table(rows, ["NZ4", "prior"], fn, N_BOOT, SEED, [("NZ4", "prior")])


def read_set(p, true, person, species, feats, prior, second):
    """One set's results and its per-variant correctness (variants x recordings, row 0 = NZ4 alone)."""
    ok = np.array([p.argmax(1) == true] + [prior.apply(p, feats, v).argmax(1) == true for v in VARIANTS])
    ok0, ok1 = ok[0], ok[1 + FIXED]
    near_true = feats[0][np.arange(len(true)), true]
    out = {"recordings": len(true), "recordists": len(set(person)), "species": len(set(species)),
           "without_coordinates": int(np.isnan(feats[0]).all(1).sum()), "without_month": int((feats[2] < 0).sum()),
           "fixed": int((~ok0 & ok1).sum()), "broken": int((ok0 & ~ok1).sum()),
           "all": boot(person, species, ok0, ok1, second), "by_range": {}}
    groups = {"true_species_within_500_km": near_true <= RADIUS_KM, "true_species_not_within_500_km":
              near_true > RADIUS_KM, "no_coordinates_or_no_located_training_recording": np.isnan(near_true)}
    for name, m in groups.items():
        if m.any():
            out["by_range"][name] = {"recordings": int(m.sum()), "recordists": len(set(person[m])),
                                     "top1_before": round(100 * float(ok0[m].mean()), 1),
                                     "top1_after": round(100 * float(ok1[m].mean()), 1),
                                     "fixed": int((~ok0 & ok1 & m).sum()), "broken": int((ok0 & ~ok1 & m).sum())}
    return out, ok


def units(person):
    """The row indices of each recordist's recordings."""
    by = {}
    for i, p in enumerate(person):
        by.setdefault(p, []).append(i)
    return [np.array(v) for v in by.values()]


def cross_pick(ok_val, person_val, species_val, ok_dev, unit_dev):
    """Pick the variant on a recordist draw of one set, judge it on a draw of the other, N_BOOT times. On dev the
    gain is unit-balanced top-1; on val, pooled and species-balanced top-1. Gains are over NZ4 alone (row 0)."""
    rng = np.random.default_rng(SEED)
    uv, ud = units(person_val), units(unit_dev)
    share = np.array([[o[u].mean() for u in ud] for o in ok_dev])
    sp_i = np.unique(species_val, return_inverse=True)[1]
    out = {"dev_to_val_top1": [], "dev_to_val_species_top1": [], "val_to_dev_unit_top1": []}
    picks = {"on_dev": Counter(), "on_val": Counter()}
    for _ in range(N_BOOT):
        idx = np.concatenate([uv[j] for j in rng.integers(0, len(uv), len(uv))])
        n = np.bincount(sp_i[idx], minlength=sp_i.max() + 1)
        bal = np.array([(np.bincount(sp_i[idx], weights=o[idx], minlength=len(n))[n > 0] / n[n > 0]).mean()
                        for o in ok_val])
        top = ok_val[:, idx].mean(1)
        unit = share[:, rng.integers(0, len(ud), len(ud))].mean(1)
        top, bal, unit = 100 * (top[1:] - top[0]), 100 * (bal[1:] - bal[0]), 100 * (unit[1:] - unit[0])
        i, j = int(np.argmax(unit)), int(np.argmax(bal))
        picks["on_dev"][i] += 1
        picks["on_val"][j] += 1
        out["dev_to_val_top1"].append(top[i])
        out["dev_to_val_species_top1"].append(bal[i])
        out["val_to_dev_unit_top1"].append(unit[j])
    res = {k: {"mean": round(float(np.mean(v)), 2), "ci": [round(float(np.percentile(v, c)), 2) for c in metrics.CI]}
           for k, v in out.items()}
    res["picks"] = {k: {str(i): n for i, n in sorted(c.items())} for k, c in picks.items()}
    return res


def dev_preds():
    from model import score_dev as sd
    if not DEV_PREDS.exists():
        DEV_PREDS.parent.mkdir(parents=True, exist_ok=True)
        info = json.loads((RUNS[0] / "run.json").read_text())
        sd.save_preds(sd.read_runs([(r.name, r) for r in RUNS], info["extra_caches"][sd.DEV]), DEV_PREDS)
    preds, excl = sd.drop_ids(sd.load_preds(DEV_PREDS), DEV_EXCLUDE)
    return preds, excl


def main():
    baselines.check_lock("val")
    with contextlib.redirect_stdout(io.StringIO()):
        records = baselines.load_rows()
    train_ids, _ = sf.populations(records)
    info = json.loads((RUNS[0] / "run.json").read_text())

    Z = [np.load(r / "passes/p17_val.npz", allow_pickle=False) for r in RUNS]
    ids, species = Z[0]["ids"].tolist(), Z[0]["species_list"].tolist()
    for z in Z:
        assert z["ids"].tolist() == ids and z["species_list"].tolist() == species
    prior = Prior(train_meta(records, train_ids, info), species)
    sp_i = {s: i for i, s in enumerate(species)}

    p_val = np.mean([softmax(z["logits"].astype(np.float64) + z["log_prior"]) for z in Z], 0)
    person, sp_val = np.array([records[k]["person"] for k in ids]), np.array([records[k]["species"] for k in ids])
    true = np.array([sp_i[s] for s in sp_val])
    feats = prior.features([(records[k]["lat"], records[k]["lon"], records[k]["date"]) for k in ids])
    val, ok_val = read_set(p_val, true, person, sp_val, feats, prior, "species_top1")
    keep = np.array([sf.POVEDA not in p for p in person])
    val["without_poveda"] = boot(person[keep], sp_val[keep], ok_val[0][keep], ok_val[1 + FIXED][keep], "species_top1")
    val["without_poveda"]["recordings"] = int(keep.sum())

    preds, excl = dev_preds()
    assert preds["species_list"].tolist() == species
    zp = np.load(DEV_PRIOR, allow_pickle=False)
    assert zp["species_list"].tolist() == species
    p_dev = np.mean([softmax(preds["logits"][r.name].astype(np.float64) + zp["log_prior"]) for r in RUNS], 0)
    meta = {r["recording_id"]: r for r in csv.DictReader(open(Path(info["extra_caches"]["inat"]) / "meta_rows.csv",
                                                              encoding="utf-8"))}
    true_dev = np.array([sp_i[s] for s in preds["species"]])
    feats_dev = prior.features([(meta[k]["lat"], meta[k]["lon"], meta[k]["date"]) for k in preds["ids"]])
    dev, ok_dev = read_set(p_dev, true_dev, preds["unit"], preds["species"], feats_dev, prior, "unit_top1")
    dev["prior"] = "species_s0"
    dev["excluded"] = {"file": str(DEV_EXCLUDE.relative_to(ROOT)), "sha256": excl["sha256"],
                       "removed": excl["removed"]}

    def point(ok, keys, by_species):
        if by_species:
            return [round(balanced(o, keys) - balanced(ok[0], keys), 1) for o in ok[1:]]
        return [round(100 * float(o.mean() - ok[0].mean()), 1) for o in ok[1:]]
    res = {"variant": VARIANTS[FIXED], "month_smoothing": "0.5 own month, 0.25 each neighbour, plus 0.5 per month",
           "kernel_km": KERNEL_KM, "n_boot": N_BOOT, "seed": SEED, "units": "percentage points",
           "train": prior.counts, "val": val, "dev": dev,
           "variants": [{"variant": v, "val_top1_gain": a, "val_species_top1_gain": b, "dev_unit_top1_gain": c}
                        for v, a, b, c in zip(VARIANTS, point(ok_val, sp_val, False), point(ok_val, sp_val, True),
                                              point(ok_dev, preds["unit"], True))],
           "cross_pick": cross_pick(ok_val, person, sp_val, ok_dev, preds["unit"])}
    (HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")

    def line(name, t, second):
        d = t["delta"]["prior - NZ4"]
        return (f"{name}: top-1 {t['NZ4']['top1']['value']:.1f} -> {t['prior']['top1']['value']:.1f} "
                f"({d['top1']['value']:+.1f}, {d['top1']['ci'][0]:+.1f} to {d['top1']['ci'][1]:+.1f}) | {second} "
                f"{t['NZ4'][second]['value']:.1f} -> {t['prior'][second]['value']:.1f} "
                f"({d[second]['value']:+.1f}, {d[second]['ci'][0]:+.1f} to {d[second]['ci'][1]:+.1f})")
    print("train", prior.counts)
    for name, s, second in (("val", val, "species_top1"), ("dev", dev, "unit_top1")):
        print(line(f"{name} ({s['recordings']} recordings, {s['recordists']} recordists)", s["all"], second))
        print(f"  fixed {s['fixed']} broken {s['broken']} | without coordinates {s['without_coordinates']} "
              f"| without month {s['without_month']}")
        for g, r in s["by_range"].items():
            print(f"  {g}: {r['recordings']} rows, {r['top1_before']} -> {r['top1_after']}, "
                  f"fixed {r['fixed']} broken {r['broken']}")
    print(line(f"val without Poveda ({val['without_poveda']['recordings']})", val["without_poveda"], "species_top1"))
    c = res["cross_pick"]
    for k in ("dev_to_val_top1", "dev_to_val_species_top1", "val_to_dev_unit_top1"):
        print(f"cross-picked {k}: {c[k]['mean']:+.2f} ({c[k]['ci'][0]:+.2f} to {c[k]['ci'][1]:+.2f})")
    print("picks", c["picks"])


if __name__ == "__main__":
    main()
