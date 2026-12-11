"""Temperature readings of v3_s0 and tm_T0 mixed through other networks' species posteriors, fold-1 val.
Reads groups_<run>.npz (extract.py). No training, no forward pass here. Scorers are the project's:
metrics.mae / balanced_mae / within_species_slope and score_flagship.boot_table (2,000 recordist draws, seed 0,
one set of draws for all columns, paired differences); naming by score_split.naming_metrics. Run with -I.

    nice -n 10 uv run --offline python -I analyse.py > analyse_out.txt
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
import contextlib, io, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
from model import baselines, metrics, score_flagship as sf, score_split as ss

READERS = ("v3_s0", "tm_T0")
NAMERS = ("xd_N1", "xd_N1b", "species_s0", "xd_C1", "naming_s0")
POVEDA = sf.POVEDA
N_BOOT = int(os.environ.get("N_BOOT", metrics.N_BOOT))

baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
train_ids, val_ids = sf.populations(records)
assert all(records[k]["y"] is not None for k in val_ids)

G = {n: np.load(HERE / f"groups_{n}.npz") for n in READERS + NAMERS}
owner = G["v3_s0"]["owner"]
species = G["v3_s0"]["species"].tolist()
for n, g in G.items():
    assert np.array_equal(g["owner"], owner) and g["species"].tolist() == species, n
    assert np.array_equal(g["n_windows"], G["v3_s0"]["n_windows"]), n
assert sorted(set(owner.tolist())) == val_ids
ids = val_ids
pos = {k: i for i, k in enumerate(ids)}
gi = np.array([pos[k] for k in owner])                 # group -> recording index
n_g = np.bincount(gi, minlength=len(ids)).astype(float)
S = len(species)
sp_i = {s: i for i, s in enumerate(species)}
true = np.array([sp_i[records[k]["species"]] for k in ids])   # every val species is in the list (asserted by lookup)
y = np.array([float(records[k]["y"]) for k in ids])
person = np.array([records[k]["person"] for k in ids])
is_pov = np.array([POVEDA in p for p in person])


def rec_mean(x):
    out = np.zeros((len(ids),) + x.shape[1:])
    np.add.at(out, gi, x)
    return out / n_g.reshape((-1,) + (1,) * (x.ndim - 1))


def softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# posteriors: group level (softmax of the group's logits + log prior) and recording level (softmax of the mean)
Pg = {n: softmax(g["logits"]) for n, g in G.items()}
Lr = {n: rec_mean(g["logits"].astype(np.float64)) for n, g in G.items()}
Pr = {n: softmax(Lr[n]) for n in G}
onehot = np.eye(S)[true]


def read(reader, p_group):
    """Recording T: the reader's group readings through group-level probabilities p_group, mean over groups."""
    g = G[reader]
    A, slope, r = g["A"].astype(np.float64), g["slope"].astype(np.float64), g["r"].astype(np.float64)
    return rec_mean(p_group @ A + ((p_group @ slope) * r).sum(1))


def posteriors(reader, level):
    """name -> group-aligned probabilities for this reader at this level."""
    P = Pg if level == "g" else {n: Pr[n][gi] for n in Pr}
    other = [x for x in READERS if x != reader][0]
    return {"own": P[reader], "N1": P["xd_N1"], "N1b": P["xd_N1b"], "N1+N1b": (P["xd_N1"] + P["xd_N1b"]) / 2,
            "species_s0": P["species_s0"], "C1": P["xd_C1"], "naming_s0": P["naming_s0"],
            "other_temp": P[other], "true": onehot[gi], "mix(own,N1)": (P[reader] + P["xd_N1"]) / 2}


COLS = ("own", "N1", "N1b", "N1+N1b", "species_s0", "C1", "naming_s0", "other_temp", "true", "mix(own,N1)")
T = {}
for rd in READERS:
    for lv in ("g", "r"):
        for c, p in posteriors(rd, lv).items():
            T[f"{rd}|{lv}|{c}"] = read(rd, p)

# ---------- gates ----------
print("== gates")
for rd in READERS:
    saved = rec_mean(G[rd]["T"].astype(np.float64))
    print(f" {rd}: max |T recomputed from group logits and readings - the scorer's own T| = {np.abs(T[f'{rd}|g|own'] - saved).max():.2e}")
t0 = np.load(ROOT / "data/.cache/flagship/tm_T0/passes/p17_val.npz", allow_pickle=True)
a = dict(zip(t0["ids"].tolist(), t0["T"].astype(float)))
print(f" tm_T0: max |T here - T saved by the trainer at its final pass (p17_val.npz)| = {max(abs(T['tm_T0|g|own'][pos[k]] - a[k]) for k in ids):.2e}")
v3s = json.load(open(ROOT / "data/.cache/flagship/v3_s0/score.json"))["subsets"]["all"]["temperature"]
cmb = json.load(open(ROOT / "experiments/split_networks/scores_combos.json"))["temperature"]

rows = []
for i, k in enumerate(ids):
    r = records[k]
    row = {f: r[f] for f in ("recording_id", "y", "species", "person", "group")}
    for c, t in T.items():
        row[c] = float(t[i])
    rows.append(row)
print(" val recordings", len(rows), "| recordists", len(set(person)), "| species", len(set(true)), "| groups", len(owner),
      "| Poveda rows", int(is_pov.sum()), "under", len({p for p in person if POVEDA in p}), "person label(s)")


def temp_fn(rs, m):
    return {"recordist_mae": metrics.balanced_mae(rs, m, "person"), "pooled_mae": metrics.mae(rs, m),
            "species_mae": metrics.balanced_mae(rs, m, "species"),
            "within_species_slope": metrics.within_species_slope(rs, m)}


models = list(T)
pairs = []
for rd in READERS:
    for lv in ("g", "r"):
        pairs += [(f"{rd}|{lv}|own", f"{rd}|{lv}|{c}") for c in COLS if c != "own"]
    pairs += [(f"{rd}|g|own", f"{rd}|r|own")] + [(f"{rd}|g|own", f"{rd}|r|{c}") for c in COLS if c != "own"]
subsets = {"all": rows, "without Poveda": [r for r in rows if POVEDA not in r["person"]]}
res = {"n_boot": N_BOOT, "seed": 0, "subsets": {}}
for name, sub in subsets.items():
    res["subsets"][name] = {"n": len(sub), "n_recordists": len({r["person"] for r in sub}),
                            "temperature": sf.boot_table(sub, models, temp_fn, N_BOOT, 0, pairs)}
    print(f" bootstrap done: {name} ({len(sub)} recordings)", file=sys.stderr, flush=True)

al = res["subsets"]["all"]["temperature"]
g0 = al["v3_s0|g|own"]
print(f" v3_s0 own posterior: recordist-balanced {g0['recordist_mae']['value']} {g0['recordist_mae']['ci']} (score.json {v3s['F']['recordist_mae']['value']} {v3s['F']['recordist_mae']['ci']})"
      f" | pooled {g0['pooled_mae']['value']} ({v3s['F']['pooled_mae']['value']}) | species-balanced {g0['species_mae']['value']} ({v3s['F']['species_mae']['value']})"
      f" | slope {g0['within_species_slope']['value']} ({v3s['F']['within_species_slope']['value']})")
print(f" v3_s0 true species: {al['v3_s0|g|true']['recordist_mae']['value']} (score.json {v3s['F_true_species']['recordist_mae']['value']})")
print(f" tm_T0 own posterior: recordist-balanced {al['tm_T0|g|own']['recordist_mae']['value']} (reference 3.264)")
d = al["delta"]["v3_s0|g|naming_s0 - v3_s0|g|own"]["recordist_mae"]
print(f" naming_s0 posterior into v3_s0 readings: {al['v3_s0|g|naming_s0']['recordist_mae']['value']}, difference {d['value']} {d['ci']}"
      f" (scores_combos.json {cmb['naming+v3']['recordist_mae']['value']}, {cmb['delta']['naming+v3 - v3']['recordist_mae']['value']} {cmb['delta']['naming+v3 - v3']['recordist_mae']['ci']})")

# ---------- naming of each posterior (recording level, as the scorer ranks) ----------
print("\n== naming of each posterior on val (recording level: softmax of mean logits + own log prior; points)")
PN = {**{n: Pr[n] for n in G}, "N1+N1b": (Pr["xd_N1"] + Pr["xd_N1b"]) / 2,
      "mix(v3_s0,N1)": (Pr["v3_s0"] + Pr["xd_N1"]) / 2, "mix(tm_T0,N1)": (Pr["tm_T0"] + Pr["xd_N1"]) / 2}
nrows = [{"species": records[k]["species"], "person": records[k]["person"]} for k in ids]
naming = {}
print(" posterior | top-1 pooled | species-balanced | recordist-balanced | top-5 | without Poveda: pooled, recordist-balanced | mean top confidence | mean p(true), recording | mean p(true), group level, recording mean")
for n, p in PN.items():
    rank = (p > p[np.arange(len(ids)), true][:, None]).sum(1)
    for r, rk, cf in zip(nrows, rank, p.max(1)):
        r[f"rank_{n}"], r[f"conf_{n}"] = int(rk), float(cf)
    m = ss.naming_metrics(nrows, n)
    m2 = ss.naming_metrics([r for r in nrows if POVEDA not in r["person"]], n)
    pt = float(p[np.arange(len(ids)), true].mean())
    if n in Pg:
        ptg = float(rec_mean(Pg[n][np.arange(len(gi)), true[gi]]).mean())
    else:
        ptg = float("nan")
    naming[n] = {**m, "top1_no_poveda": m2["top1"], "recordist_top1_no_poveda": m2["recordist_top1"], "p_true": pt, "p_true_group": ptg}
    print(f" {n:14s} | {100 * m['top1']:.1f} | {100 * m['species_top1']:.1f} | {100 * m['recordist_top1']:.1f} | {100 * m['top5']:.1f} | {100 * m2['top1']:.1f}, {100 * m2['recordist_top1']:.1f} | {m['mean_confidence']:.3f} | {pt:.3f} | {ptg:.3f}")
res["naming"] = naming

# ---------- tables ----------
LABEL = {"own": "1 own posterior (reference)", "N1": "2 xd_N1", "N1b": "3 xd_N1b", "N1+N1b": "4 mean of xd_N1 and xd_N1b",
         "species_s0": "5a species_s0", "C1": "5b xd_C1", "naming_s0": "   naming_s0 (fold-1 data only; gate)",
         "other_temp": "   the other temperature network's", "true": "6 true species", "mix(own,N1)": "7 mean of own and xd_N1"}
MEAS = ("recordist_mae", "pooled_mae", "species_mae", "within_species_slope")


def cell(x):
    return f"{x['value']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"


for rd in READERS:
    for lv, lvname in (("g", "group level (as v3_s0's own read; primary)"), ("r", "recording level")):
        ref = f"{rd}|{lv}|own"
        print(f"\n== {rd} readings, posterior at {lvname}")
        print(" posterior | recordist-balanced MAE | difference to own [range] | without Poveda: MAE | difference [range] | pooled MAE | difference | species-balanced MAE | difference | within-species slope | difference")
        for c in COLS:
            k = f"{rd}|{lv}|{c}"
            s = f" {LABEL[c]:38s}"
            for sub in ("all", "without Poveda"):
                t = res["subsets"][sub]["temperature"]
                s += f" | {t[k]['recordist_mae']['value']:.3f}"
                s += " | " + (cell(t["delta"][f"{k} - {ref}"]["recordist_mae"]) if c != "own" else "")
            t = al
            for m in MEAS[1:]:
                s += f" | {t[k][m]['value']:.3f} | " + (cell(t["delta"][f"{k} - {ref}"][m]) if c != "own" else "")
            print(s)
        if lv == "r":
            for sub in ("all", "without Poveda"):
                dd = res["subsets"][sub]["temperature"]["delta"]
                print(f" {sub}: recording-level own minus group-level own {cell(dd[f'{rd}|r|own - {rd}|g|own']['recordist_mae'])}"
                      f" | recording-level xd_N1 minus group-level own {cell(dd[f'{rd}|r|N1 - {rd}|g|own']['recordist_mae'])}")
    print(f"\n   {rd}, other measures without Poveda (group level): posterior | pooled | difference | species-balanced | difference | slope | difference")
    t = res["subsets"]["without Poveda"]["temperature"]
    for c in COLS:
        k = f"{rd}|g|{c}"
        print(f"   {LABEL[c]:38s}" + "".join(f" | {t[k][m]['value']:.3f} | " + (cell(t['delta'][f'{k} - {rd}|g|own'][m]) if c != 'own' else '') for m in MEAS[1:]))

# ---------- the bar ----------
print("\n== the bar (E3; fixed before the numbers): xd_N1's posterior minus own, recordist-balanced MAE, group level")
bar = {}
for lv in ("g", "r"):
    dv = res["subsets"]["all"]["temperature"]["delta"][f"v3_s0|{lv}|N1 - v3_s0|{lv}|own"]["recordist_mae"]
    dp = res["subsets"]["without Poveda"]["temperature"]["delta"][f"v3_s0|{lv}|N1 - v3_s0|{lv}|own"]["recordist_mae"]
    db = res["subsets"]["all"]["temperature"]["delta"][f"v3_s0|{lv}|N1b - v3_s0|{lv}|own"]["recordist_mae"]
    dt = res["subsets"]["all"]["temperature"]["delta"][f"tm_T0|{lv}|N1 - tm_T0|{lv}|own"]["recordist_mae"]
    neg = dv["value"] < 0
    b = {"difference": dv, "c1_at_most_minus_0.10": dv["value"] <= -0.10, "c2_range_excludes_zero": dv["ci"][1] < 0 or dv["ci"][0] > 0,
         "c3_same_sign_without_poveda": (dp["value"] < 0) == neg and dp["value"] != 0, "without_poveda": dp,
         "c4a_same_sign_xd_N1b": (db["value"] < 0) == neg and db["value"] != 0, "xd_N1b": db,
         "c4b_same_sign_tm_T0": (dt["value"] < 0) == neg and dt["value"] != 0, "tm_T0": dt}
    b["met"] = bool(neg and b["c1_at_most_minus_0.10"] and b["c2_range_excludes_zero"] and b["c3_same_sign_without_poveda"]
                    and b["c4a_same_sign_xd_N1b"] and b["c4b_same_sign_tm_T0"])
    bar["group" if lv == "g" else "recording"] = b
    print(f" {'group level (primary)' if lv == 'g' else 'recording level'}: difference {cell(dv)} | -0.10 or lower: {b['c1_at_most_minus_0.10']} | range excludes zero: {b['c2_range_excludes_zero']}"
          f" | without Poveda {cell(dp)}, same sign: {b['c3_same_sign_without_poveda']} | xd_N1b {cell(db)}, same sign: {b['c4a_same_sign_xd_N1b']}"
          f" | tm_T0 readings {cell(dt)}, same sign: {b['c4b_same_sign_tm_T0']} | BAR MET: {b['met']}")
res["bar"] = bar

# ---------- where the change sits ----------
n_of = Counter(person)
P = len(n_of)
npers = np.array([n_of[p] for p in person])
w = 1.0 / (P * npers)
top = {n: Pr[n].argmax(1) for n in Pr}


def bal(v, m):
    by = defaultdict(list)
    for x, p in zip(v[m], person[m]):
        by[p].append(x)
    return float(np.mean([np.mean(x) for x in by.values()])) if by else float("nan"), len(by)


def where(rd, col="N1", lv="g"):
    e0, e1 = np.abs(T[f"{rd}|{lv}|own"] - y), np.abs(T[f"{rd}|{lv}|{col}"] - y)
    dd = e1 - e0
    nm = "xd_N1b" if col == "N1b" else "xd_N1"      # the naming network the cells are split by
    own_ok, n1_ok = top[rd] == true, top[nm] == true
    same = top[rd] == top[nm]
    cells = [("all", np.ones(len(y), bool)),
             (f"top species the same as {nm}'s", same), ("  same and right", same & own_ok), ("  same and wrong", same & ~own_ok),
             ("top species differ", ~same), (f"  own wrong, {nm} right", ~same & ~own_ok & n1_ok), (f"  own right, {nm} wrong", ~same & own_ok & ~n1_ok),
             ("  both wrong, different species", ~same & ~own_ok & ~n1_ok),
             ("recordists with one recording", npers == 1), ("recordists with 2 to 4", (npers >= 2) & (npers <= 4)),
             ("recordists with 5 or more, not Poveda", (npers >= 5) & ~is_pov), ("Poveda", is_pov),
             ("true temperature under 15", y < 15), ("15 to 21", (y >= 15) & (y < 21)), ("21 to 30", (y >= 21) & (y < 30)), ("30 and over", y >= 30)]
    out = {}
    print(f"\n== where the change sits: {rd} readings, {col} posterior minus own, {'group' if lv == 'g' else 'recording'} level")
    print(" cell | recordings | recordists | pooled mean change | recordist-balanced inside the cell (own -> other) | part of the recordist-balanced difference | share made better / worse by 0.25 or more")
    for name, m in cells:
        b0, k = bal(e0, m)
        b1, _ = bal(e1, m)
        out[name.strip()] = {"n": int(m.sum()), "recordists": k, "pooled_change": float(dd[m].mean()) if m.any() else None,
                             "own": b0, "other": b1, "part": float((w * dd)[m].sum())}
        if m.any():
            print(f" {name:40s} | {int(m.sum())} | {k} | {dd[m].mean():+.3f} | {b0:.3f} -> {b1:.3f} ({b1 - b0:+.3f}) | {(w * dd)[m].sum():+.3f} | {np.mean(dd[m] <= -0.25):.2f} / {np.mean(dd[m] >= 0.25):.2f}")
    ww = w / w.sum()

    def slope(x):
        mx, mp = (ww * y).sum(), (ww * x).sum()
        return float((ww * (y - mx) * (x - mp)).sum() / (ww * (y - mx) ** 2).sum())
    for c in ("own", col, "true"):
        x = T[f"{rd}|{lv}|{c}"]
        print(f" recordist-weighted slope of the read on the true temperature, {c}: {slope(x):+.3f} | spread of the read {np.sqrt((ww * (x - (ww * x).sum()) ** 2).sum()):.2f} | mean signed error {(ww * (x - y)).sum():+.3f}")
    print(f" mean |T({col}) - T(own)| per recording: pooled {np.abs(T[f'{rd}|{lv}|{col}'] - T[f'{rd}|{lv}|own']).mean():.3f}, recordist-weighted {(ww * np.abs(T[f'{rd}|{lv}|{col}'] - T[f'{rd}|{lv}|own'])).sum():.3f}")
    return out


res["where"] = {f"{rd}|{c}|{lv}": where(rd, c, lv) for rd in READERS for c, lv in (("N1", "g"), ("N1", "r"))}
res["where"]["v3_s0|true|g"] = where("v3_s0", "true", "g")
res["where"]["v3_s0|N1b|g"] = where("v3_s0", "N1b", "g")
json.dump(res, open(HERE / "results.json", "w"), indent=1)
print("\nwritten results.json")
