"""Scope study: candidate species groups, their data, and current xd_N1 / v3_s0 performance inside each.
Reads train, fold-1 val and iNaturalist dev rows only (never locked test labels, never ECO-test).
Writes results.json (counts and metrics only) next to this file."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
OUT = Path(__file__).resolve().parent

from model import baselines, metrics  # noqa: E402
from model import temp_labels as tl  # noqa: E402

baselines.check_lock("val")
C = REPO / "data" / ".cache"


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def has(v):
    return v not in (None, "", "nan", "None")


def person(name):
    name = (name or "").strip()
    return "Poveda" if "Poveda" in name else name.lower()


def full_date(s):
    s = (s or "")[:10]
    return len(s) == 10 and s[4] == "-" and s[7] == "-" and s[5:7] != "00" and s[8:10] != "00"


def hour_ok(t):
    t = (t or "").strip()
    if len(t) == 4 and t.isdigit():
        t = t[:2] + ":" + t[2:]
    if "T" in t:
        t = t.split("T")[1]
    return tl.hour(t.split("+")[0].split("Z")[0][:5]) is not None


# ---------------- species list and taxonomy ----------------
P17 = np.load(C / "flagship/xd_N1/passes/p17_val.npz")
SPECIES = [str(s) for s in P17["species_list"]]
tax = {}
for p in [REPO / "data/records.csv", C / "expand/inat/records.csv", C / "expand/bioacoustica/records.csv",
          C / "expand/xc/records.csv", C / "eco/records.csv"]:
    for r in read(p):
        if r["species"] in SPECIES and r["species"] not in tax:
            tax[r["species"]] = (r["family"], r["genus"])
assert len(tax) == 203

SUBFAMILY = {}
for g in "Acheta Eugryllodes Eumodicogryllus Gryllodes Gryllodinus Gryllus Loxoblemmus Melanogryllus Svercus " \
         "Tarbinskiellus Tartarogryllus Velarifictorus".split():
    SUBFAMILY[g] = "Gryllinae"
SUBFAMILY["Oecanthus"] = "Oecanthinae"
for g in "Nemobius Polionemobius Pteronemobius".split():
    SUBFAMILY[g] = "Nemobiinae"
for g in "Homoeoxipha Natula".split():
    SUBFAMILY[g] = "Trigonidiinae"
SUBFAMILY["Gryllotalpa"] = "Gryllotalpinae"
for g in "Acrometopa Ancistrura Barbitistes Isophya Leptophyes Metaplastes Phaneroptera Poecilimon Polysarcus " \
         "Tylopsis Ducetia Odontura".split():
    SUBFAMILY[g] = "Phaneropterinae"
for g in "Cyrtaspis Meconema".split():
    SUBFAMILY[g] = "Meconematinae"
for g in "Conocephalus Ruspolia".split():
    SUBFAMILY[g] = "Conocephalinae"
SUBFAMILY["Pterophylla"] = "Pseudophyllinae"
for g in "Baetica Ephippiger Ephippigerida Lluciapomaresius Neocallicrania Parasteropleurus Steropleurus Uromenus " \
         "Sorapagus Pycnogaster".split():
    SUBFAMILY[g] = "Bradyporinae"
SUBFAMILY["Saga"] = "Saginae"
for g in "Anadrymadusa Anonconotus Antaxius Bicolorana Ctenodecticus Decticus Eupholidoptera Gampsocleis " \
         "Metrioptera Modestana Montana Pachytrachis Parnassiana Pholidoptera Platycleis Psorodonotus Pterolepis " \
         "Rhacocleis Roeseliana Sardoplatycleis Sepiana Tessellana Tettigonia Thyreonotus Vichetia Yersinella " \
         "Zeuneriana".split():
    SUBFAMILY[g] = "Tettigoniinae"
SUBFAMILY["Stethophyma"] = "Oedipodinae"
for g in "Arcyptera Chorthippus Chrysochraon Dociostaurus Euchorthippus Euthystira Gomphocerippus Gomphocerus " \
         "Myrmeleotettix Omocestus Pseudochorthippus Stauroderus Stenobothrus".split():
    SUBFAMILY[g] = "Gomphocerinae"
missing = {g for f, g in tax.values()} - set(SUBFAMILY)
assert not missing, missing

EUROPE = set("AD AL AT BA BE BG BY CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IM IT LI LT LU LV MC ME MK MT NL NO PL "
             "PT RO RS RU SE SI SK SM UA VA XK".split())
NAM = set("US CA MX BM".split())
EASIA = set("CN JP KR TW HK SG TH MY ID VN IN LK BD PH LA KH MM NP".split())


def region(cc):
    return "Europe" if cc in EUROPE else "North America" if cc in NAM else "East and South Asia" if cc in EASIA \
        else "other" if cc else "unknown"


# ---------------- rows: naming train (xd_N1's 17,576), val, dev ----------------
split = {r["recording_id"]: r["split"] for r in read(REPO / "data/splits/exp1_fold1.csv")}
xc_main = {r["recording_id"]: r for r in read(REPO / "data/records.csv") if split.get(r["recording_id"]) in ("train", "val")}
eco = {r["recording_id"]: r for r in read(C / "eco/records.csv") if r["eco_part"] == "train"}
inat_raw = {r["recording_id"]: r for r in read(C / "inat/records.csv")}
ba_raw = {r["recording_id"]: r for r in read(C / "bioacoustica/records.csv")}
xc_raw = {r["recording_id"]: r for r in read(C / "expand/xc/records.csv")}
sel = {r["recording_id"]: r for r in read(REPO / "experiments/expand_data/selection.csv")}

train_scorer, val_scorer = tl.load()          # temperature network's train (typed) and val
typed_train = {r["recording_id"]: r for r in train_scorer}

rows = []   # dict: id, src, part, species, person, cc, dtp (date+time+place), typed (bool), station (bool)
v3_train = sorted({r["recording_id"] for r in read(C / "v3/index.csv") if r["part"] == "train"})
for k in v3_train:
    m = xc_main[k]
    rows.append({"id": k, "src": "xc_fold1", "part": "train", "species": m["species"], "person": person(m["recordist"]),
                 "cc": m["country"], "typed": k in typed_train,
                 "dtp": full_date(m["date"]) and hour_ok(m["time"]) and has(m["lat"]) and has(m["lon"]),
                 "dp": full_date(m["date"]) and has(m["lat"]) and has(m["lon"])})
eco_train = sorted({r["recording_id"] for r in read(C / "eco/v3/index.csv") if r["part"] == "train"})
for k in eco_train:
    m = eco[k]
    rows.append({"id": k, "src": "eco", "part": "train", "species": m["species"], "person": person(m["recordist"]),
                 "cc": "FR" if not m.get("country") else m["country"], "typed_other": has(m["air_c"]),
                 "dtp": False, "dp": full_date(m["date"]) and has(m["lat"]) and has(m["lon"])})
for name, raw in (("inat", inat_raw), ("bioacoustica", ba_raw), ("xc", xc_raw)):
    for r in read(C / f"expand/{name}/v3/records.csv"):
        m = raw.get(r["recording_id"], {})
        if name == "inat":
            s = sel.get(r["recording_id"], {})
            t_other = has(s.get("temp_parsed")) and s.get("temp_parsed") not in ("0", "False") and \
                (has(s.get("temp_mean_c")) or has(s.get("temp_start_c")))
        elif name == "bioacoustica":
            t_other = has(r.get("temperature_c")) or has(m.get("temperature_start"))
        else:
            t_other = has(r.get("temperature_c")) or has(m.get("temperature_c"))
        rows.append({"id": r["recording_id"], "src": name, "part": r["part"], "species": r["species"],
                     "person": person(r["unit"]), "cc": m.get("country", ""), "typed_other": t_other,
                     "lossless": r["lossless"] == "1",
                     "dtp": full_date(m.get("date", "")) and hour_ok(m.get("time", "")) and has(m.get("lat")) and has(m.get("lon")),
                     "dp": full_date(m.get("date", "")) and has(m.get("lat")) and has(m.get("lon"))})
assert sum(r["part"] == "train" for r in rows) == 17576, sum(r["part"] == "train" for r in rows)

# later v4 caches (not trained on by xd_N1): meta_rows hold date, time, place
late = []
for f in ("gbif_media/v4", "inat_late/v4", "xc/v4_late"):
    recs = {r["recording_id"]: r for r in read(C / f"expand/{f}/records.csv")}
    for m in read(C / f"expand/{f}/meta_rows.csv"):
        r = recs.get(m["recording_id"])
        if r is None or r["part"] not in ("train", "dev"):
            continue
        late.append({"id": m["recording_id"], "src": f, "part": r["part"], "species": r["species"],
                     "person": person(r["unit"]), "cc": m.get("country", ""),
                     "dtp": full_date(m["date"]) and hour_ok(m["time"]) and has(m["lat"]) and has(m["lon"])})

# station-labelled rows (R15 wx caches; label set where temperature_c is filled)
wx = []
for name in ("inat", "xc"):
    for r in read(C / f"expand/{name}/wx/records.csv"):
        if r["part"] == "train" and has(r["temperature_c"]):
            wx.append({"species": r["species"], "person": person(r["unit"])})
# N4 station matches on fold-1 train and val (typed label beside an observed station hour)
matched = [m for m in json.load(open(C / "weather/work/matched.json"))
           if m.get("T") is not None and m.get("kind") == "obs"]

# val (xd_N1 final pass p17 and v3_s0 saved predictions; same 794 ids)
V3 = np.load(C / "analysis/temp/v3_s0_val.npz")
assert list(V3["ids"]) == list(P17["ids"])
b1 = {r["recording_id"]: float(r["B1"]) for r in read(C / "baselines/exp1_fold1_val_predictions.csv")}
val = []
for i, k in enumerate(P17["ids"]):
    k = str(k)
    m = xc_main[k]
    val.append({"id": k, "species": str(P17["species"][i]), "person": person(str(P17["person"][i])),
                "cc": m["country"], "y": float(V3["y"][i]), "T": float(V3["T"][i]), "T_true": float(V3["T_true"][i]),
                "B1": b1[k],
                "dtp": full_date(m["date"]) and hour_ok(m["time"]) and has(m["lat"]) and has(m["lon"])})
z = P17["logits"].astype(np.float64) + P17["log_prior"].astype(np.float64)
VAL_Z = z

# dev (iNaturalist held-out observers; xd_N1 = n1, own prior; D37 exclusions as score_dev applies them)
D = np.load(REPO / "experiments/expand_data/dev_scores3.npz")
excl = {l.strip() for l in open(REPO / "experiments/expand_data/dev_exclude_ids.txt") if l.strip() and not l.startswith("#")}
keep = np.array([str(k) not in excl for k in D["ids"]])
assert keep.sum() == 422, keep.sum()
assert [str(s) for s in D["species_list"]] == SPECIES
DEV_Z = (D["logits__n1"].astype(np.float64) + D["log_prior__n1"].astype(np.float64))[keep]
dev = []
for k, s, u in zip(D["ids"][keep], D["species"][keep], D["unit"][keep]):
    dev.append({"id": str(k), "species": str(s), "person": str(u), "cc": inat_raw.get(str(k), {}).get("country", "")})
del D  # unit keys stay in memory only

# species -> region by majority of its train + val + dev recordings with a country
sp_cc = defaultdict(Counter)
for r in rows + val:
    if r["cc"]:
        sp_cc[r["species"]][region(r["cc"])] += 1
SP_REGION = {s: (sp_cc[s].most_common(1)[0][0] if sp_cc[s] else "unknown") for s in SPECIES}

# ---------------- groups ----------------
def sp_where(f):
    return frozenset(s for s in SPECIES if f(s, *tax[s], SUBFAMILY[tax[s][1]]))


CRICKET_FAMS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
GROUPS = {
    "all 203": sp_where(lambda s, f, g, sf: True),
    "crickets (Gryllidae+Trigonidiidae+Gryllotalpidae)": sp_where(lambda s, f, g, sf: f in CRICKET_FAMS),
    "Gryllidae": sp_where(lambda s, f, g, sf: f == "Gryllidae"),
    "Gryllinae": sp_where(lambda s, f, g, sf: sf == "Gryllinae"),
    "Oecanthinae (Oecanthus)": sp_where(lambda s, f, g, sf: sf == "Oecanthinae"),
    "Gryllus": sp_where(lambda s, f, g, sf: g == "Gryllus"),
    "Trigonidiidae (Nemobiinae+Trigonidiinae)": sp_where(lambda s, f, g, sf: f == "Trigonidiidae"),
    "Gryllotalpidae": sp_where(lambda s, f, g, sf: f == "Gryllotalpidae"),
    "Tettigoniidae": sp_where(lambda s, f, g, sf: f == "Tettigoniidae"),
    "Tettigoniinae": sp_where(lambda s, f, g, sf: sf == "Tettigoniinae"),
    "Phaneropterinae": sp_where(lambda s, f, g, sf: sf == "Phaneropterinae"),
    "Bradyporinae (Ephippigerini, Pycnogaster)": sp_where(lambda s, f, g, sf: sf == "Bradyporinae"),
    "Conocephalinae": sp_where(lambda s, f, g, sf: sf == "Conocephalinae"),
    "Platycleis": sp_where(lambda s, f, g, sf: g == "Platycleis"),
    "Tettigonia": sp_where(lambda s, f, g, sf: g == "Tettigonia"),
    "Acrididae": sp_where(lambda s, f, g, sf: f == "Acrididae"),
    "Gomphocerinae": sp_where(lambda s, f, g, sf: sf == "Gomphocerinae"),
    "Chorthippus": sp_where(lambda s, f, g, sf: g == "Chorthippus"),
    "North American species (majority of recordings)": sp_where(lambda s, f, g, sf: SP_REGION[s] == "North America"),
    "North American native species (Pterophylla camellifolia, Gryllus assimilis)":
        frozenset({"Pterophylla camellifolia", "Gryllus assimilis"}),
    "crickets of North America (any class with NA recordings, cricket families)":
        frozenset(s for s in SPECIES if tax[s][0] in CRICKET_FAMS and sp_cc[s]["North America"] > 0),
    "European species (majority of recordings)": sp_where(lambda s, f, g, sf: SP_REGION[s] == "Europe"),
    "European crickets": sp_where(lambda s, f, g, sf: f in CRICKET_FAMS and SP_REGION[s] == "Europe"),
    "European Tettigoniidae": sp_where(lambda s, f, g, sf: f == "Tettigoniidae" and SP_REGION[s] == "Europe"),
    "East and South Asian species": sp_where(lambda s, f, g, sf: SP_REGION[s] == "East and South Asia"),
}
# genera outside the class list, counted for the scope question
NOT_IN_CLASSES = {"Allonemobius": 0, "Neoconocephalus": 0, "Oecanthus (Nearctic species)": 0}


# ---------------- metrics ----------------
N_BOOT = 2000


def boot(units, fn, n=N_BOOT, seed=0):
    """fn(weights per unit) -> value; percentile range over unit draws (unit index array given)."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(units))
    idx = np.array([uniq.index(u) for u in units])
    vals = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        vals.append(fn(w[idx]))
    v = np.array(vals, float)
    v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if len(v) else None


def wmean_by(keys, x, w):
    """mean over distinct keys (with weight>0) of the weighted mean of x inside the key; draws repeat a unit, which
    weights its recordings; balanced-by-key with unit weights."""
    num, den = defaultdict(float), defaultdict(float)
    for k, xi, wi in zip(keys, x, w):
        if wi > 0:
            num[k] += xi * wi
            den[k] += wi
    return float(np.mean([num[k] / den[k] for k in num])) if num else float("nan")


def naming_block(rs, Z, group, with_ci=True):
    gi = np.array([i for i, r in enumerate(rs) if r["species"] in group])
    if len(gi) == 0:
        return {"n": 0}
    sp_idx = {s: j for j, s in enumerate(SPECIES)}
    true = np.array([sp_idx[rs[i]["species"]] for i in gi])
    zz = Z[gi]
    pred = zz.argmax(1)
    ok = pred == true
    in_group = np.array([SPECIES[p] in group for p in pred])
    mask = np.array([s in group for s in SPECIES])
    zr = np.where(mask, zz, -np.inf)
    ok_restricted = zr.argmax(1) == true
    sp = [rs[i]["species"] for i in gi]
    pe = [rs[i]["person"] for i in gi]
    one = np.ones(len(gi))
    out = {"n": int(len(gi)), "recordists": len(set(pe)), "species": len(set(sp)),
           "top1": round(float(ok.mean()), 3),
           "species_top1": round(wmean_by(sp, ok, one), 3),
           "recordist_top1": round(wmean_by(pe, ok, one), 3),
           "group_level": round(float(in_group.mean()), 3),
           "restricted_top1": round(float(ok_restricted.mean()), 3),
           "restricted_species_top1": round(wmean_by(sp, ok_restricted, one), 3)}
    # out-of-group recordings that xd_N1 puts inside the group (false entries into scope)
    oi = np.array([i for i, r in enumerate(rs) if r["species"] not in group])
    if len(oi):
        po = Z[oi].argmax(1)
        out["outside_predicted_inside"] = int(sum(SPECIES[p] in group for p in po))
        out["outside_n"] = int(len(oi))
        # precision of the scope gate: of recordings predicted inside the group, share truly inside
        out["gate_precision"] = round(float(in_group.sum() / (in_group.sum() + out["outside_predicted_inside"])), 3) \
            if (in_group.sum() + out["outside_predicted_inside"]) else None
    if with_ci and len(set(pe)) >= 3:
        out["species_top1_ci"] = boot(pe, lambda w: wmean_by(sp, ok, w))
        out["recordist_top1_ci"] = boot(pe, lambda w: wmean_by(pe, ok, w))
    return out


def slope(y, p, sp, w=None, min_n=3):
    w = np.ones(len(y)) if w is None else w
    ys, ps, ws = [], [], []
    groups = defaultdict(list)
    for j, x in enumerate(sp):
        groups[x].append(j)
    for s, i in groups.items():
        i = np.array(i)
        ww = w[i]
        if ww.sum() < 1 or (ww > 0).sum() < min_n:
            continue
        yi, pi = y[i], p[i]
        ym, pm = (yi * ww).sum() / ww.sum(), (pi * ww).sum() / ww.sum()
        ys.append(yi - ym); ps.append(pi - pm); ws.append(ww)
    if not ys:
        return float("nan")
    yc, pc, wc = np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)
    den = (wc * yc * yc).sum()
    return float((wc * yc * pc).sum() / den) if den > 0 else float("nan")


def temp_block(group):
    rs = [r for r in val if r["species"] in group]
    if not rs:
        return {"n": 0}
    y = np.array([r["y"] for r in rs]); T = np.array([r["T"] for r in rs]); Tt = np.array([r["T_true"] for r in rs])
    B = np.array([r["B1"] for r in rs]); sp = [r["species"] for r in rs]; pe = [r["person"] for r in rs]
    one = np.ones(len(rs))
    e, eb = np.abs(T - y), np.abs(B - y)
    out = {"n": len(rs), "recordists": len(set(pe)), "species": len(set(sp)),
           "recordists_without_poveda": len(set(pe) - {"Poveda"}),
           "pooled_mae": round(float(e.mean()), 3), "B1_pooled_mae": round(float(eb.mean()), 3),
           "recordist_mae": round(wmean_by(pe, e, one), 3), "B1_recordist_mae": round(wmean_by(pe, eb, one), 3),
           "within_species_slope": round(slope(y, T, sp), 3),
           "within_species_slope_true_species": round(slope(y, Tt, sp), 3),
           "within_species_sd_y": round(float(np.sqrt(np.mean([np.var(y[[i for i, x in enumerate(sp) if x == s]])
                                                             for s in set(sp) if sp.count(s) >= 3]))), 2)
           if any(sp.count(s) >= 3 for s in set(sp)) else None,
           "species_with_3plus_val": sum(sp.count(s) >= 3 for s in set(sp))}
    if len(set(pe)) >= 3:
        out["recordist_mae_ci"] = boot(pe, lambda w: wmean_by(pe, e, w))
        out["v3_minus_B1_recordist_mae"] = round(out["recordist_mae"] - out["B1_recordist_mae"], 3)
        out["v3_minus_B1_ci"] = boot(pe, lambda w: wmean_by(pe, e, w) - wmean_by(pe, eb, w))
        out["slope_ci"] = boot(pe, lambda w: slope(y, T, sp, w))
    np_ = [i for i, p in enumerate(pe) if p != "Poveda"]
    if np_:
        out["without_poveda"] = {"n": len(np_), "recordist_mae": round(wmean_by([pe[i] for i in np_], e[np_], one[np_]), 3),
                                 "B1_recordist_mae": round(wmean_by([pe[i] for i in np_], eb[np_], one[np_]), 3),
                                 "slope": round(slope(y[np_], T[np_], [sp[i] for i in np_]), 3)}
    return out


def station_block(group):
    """N4 station matches inside the group: typed label against station (within-species slope of typed on W) on
    train, and val; this is how much real air-temperature signal the labels carry inside these species."""
    out = {}
    for part in ("train", "val"):
        ms = [m for m in matched if m["part"] == part and m["species"] in group and m.get("mode") == "hour"]
        if len(ms) < 10:
            out[part] = {"n": len(ms)}
            continue
        y = np.array([m["y"] for m in ms], float); W = np.array([m["T"] for m in ms], float); sp = [m["species"] for m in ms]
        out[part] = {"n": len(ms), "recordists": len({m["unit"] for m in ms}),
                     "typed_on_station_slope": round(slope(W, y, sp), 3),
                     "mae": round(float(np.abs(W - y).mean()), 2)}
    # val: station (W), N4's Wcal (typed = 8.27 + 0.627 W, fitted on train) against v3_s0 and B1, same rows
    vrow = {r["id"]: r for r in val}
    ms = [m for m in matched if m["part"] == "val" and m["species"] in group and m.get("mode") == "hour" and m["id"] in vrow]
    if len(ms) >= 10 and len({vrow[m["id"]]["person"] for m in ms}) >= 3:
        pe = [vrow[m["id"]]["person"] for m in ms]
        y = np.array([vrow[m["id"]]["y"] for m in ms]); W = np.array([m["T"] for m in ms], float)
        T = np.array([vrow[m["id"]]["T"] for m in ms]); B = np.array([vrow[m["id"]]["B1"] for m in ms])
        one = np.ones(len(ms))
        out["val_same_rows_recordist_mae"] = {"n": len(ms), "recordists": len(set(pe)),
            "W": round(wmean_by(pe, np.abs(W - y), one), 2), "Wcal": round(wmean_by(pe, np.abs(8.27 + 0.627 * W - y), one), 2),
            "v3_s0": round(wmean_by(pe, np.abs(T - y), one), 2), "B1": round(wmean_by(pe, np.abs(B - y), one), 2)}
    return out


def counts_block(group):
    tr = [r for r in rows if r["part"] == "train" and r["species"] in group]
    dv = [r for r in rows if r["part"] == "dev" and r["species"] in group and r["id"] not in excl]
    lt = [r for r in late if r["species"] in group]
    vv = [r for r in val if r["species"] in group]
    dd = [r for r in dev if r["species"] in group]
    tt = [r for r in train_scorer if r["species"] in group]
    wxg = [r for r in wx if r["species"] in group]
    per_sp = Counter(r["species"] for r in tr)
    per_sp_rec = defaultdict(set)
    for r in tr:
        per_sp_rec[r["species"]].add(r["person"])
    typed_sp = defaultdict(set)
    for r in tt:
        typed_sp[r["species"]].add(r["unit"])
    src = Counter(r["src"] for r in tr)
    return {
        "classes": len(group),
        "train_recordings": len(tr), "train_recordists": len({r["person"] for r in tr}),
        "train_by_source": dict(src),
        "train_north_america_recordings": sum(region(r["cc"]) == "North America" for r in tr),
        "classes_under_100_train": sum(per_sp[s] < 100 for s in group),
        "classes_with_5plus_train_recordists": sum(len(per_sp_rec[s]) >= 5 for s in group),
        "val_recordings": len(vv), "val_recordists": len({r["person"] for r in vv}),
        "val_species": len({r["species"] for r in vv}),
        "val_poveda": sum(r["person"] == "Poveda" for r in vv),
        "dev_recordings": len(dd), "dev_recordists": len({r["person"] for r in dd}),
        "dev_species": len({r["species"] for r in dd}),
        "typed_train_recordings": len(tt), "typed_train_recordists": len({r["unit"] for r in tt}),
        "typed_train_species_with_3plus_recordists": sum(len(v) >= 3 for v in typed_sp.values()),
        "typed_val_recordings": len(vv), "typed_val_recordists": len({r["person"] for r in vv}),
        "typed_other_train_recordings (ECO air, xc subset, BioAcoustica, iNat text)":
            sum(bool(r.get("typed_other")) for r in tr if r["src"] != "xc_fold1"),
        "station_labelled_rows_R15": len(wxg), "station_labelled_recordists_R15": len({r["person"] for r in wxg}),
        "station_matched_fold1_train": sum(1 for m in matched if m["part"] == "train" and m["species"] in group),
        "station_matched_fold1_val": sum(1 for m in matched if m["part"] == "val" and m["species"] in group),
        "date_time_place": {
            "fold1_train": sum(r["dtp"] for r in tr if r["src"] == "xc_fold1"),
            "fold1_val": sum(r["dtp"] for r in vv),
            "inat_train": sum(r["dtp"] for r in tr if r["src"] == "inat"),
            "inat_dev": sum(r["dtp"] for r in dv),
            "xc_subset": sum(r["dtp"] for r in tr if r["src"] == "xc"),
            "bioacoustica": sum(r["dtp"] for r in tr if r["src"] == "bioacoustica"),
            "eco_train (no time field)": 0,
            "v4_late_caches": sum(r["dtp"] for r in lt),
        },
        "date_time_place_total": sum(r["dtp"] for r in tr) + sum(r["dtp"] for r in vv) + sum(r["dtp"] for r in dv)
        + sum(r["dtp"] for r in lt),
        "date_time_place_recordists_total": len({r["person"] for r in tr + dv + lt if r["dtp"]} |
                                                {r["person"] for r in vv if r["dtp"]}),
        "v4_late_rows": len(lt),
    }


res = {"note": "train, fold-1 val and iNaturalist dev rows only; no locked test label read; recordists by count only",
       "species_region": dict(Counter(SP_REGION.values())),
       "subfamily_source": "genus to subfamily map written for this study (OSF-style), project has family and genus only",
       "groups": {}}
for name, g in GROUPS.items():
    res["groups"][name] = {
        "species": sorted(g) if len(g) <= 30 else None,
        "counts": counts_block(g),
        "naming_val_xd_N1_p17": naming_block(val, VAL_Z, g),
        "naming_dev_xd_N1": naming_block(dev, DEV_Z, g),
        "temperature_val_v3_s0": temp_block(g),
        "station_vs_typed": station_block(g),
    }
    print(name, len(g), flush=True)

# reproduction anchors
allg = res["groups"]["all 203"]
res["anchors"] = {"val_top1": allg["naming_val_xd_N1_p17"]["top1"], "val_species_top1": allg["naming_val_xd_N1_p17"]["species_top1"],
                  "dev_recordist_top1": allg["naming_dev_xd_N1"]["recordist_top1"],
                  "v3_recordist_mae": allg["temperature_val_v3_s0"]["recordist_mae"],
                  "v3_slope": allg["temperature_val_v3_s0"]["within_species_slope"]}

# per-species temperature detail for the cricket families and Oecanthus (val)
det = {}
for s in sorted(GROUPS["crickets (Gryllidae+Trigonidiidae+Gryllotalpidae)"]):
    rs = [r for r in val if r["species"] == s]
    tt = [r for r in train_scorer if r["species"] == s]
    if not rs and not tt:
        continue
    d = {"train_typed": len(tt), "train_typed_recordists": len({r["unit"] for r in tt}),
         "train_typed_range_p10_p90": [round(float(np.percentile([r["y"] for r in tt], q)), 1) for q in (10, 90)] if tt else None,
         "val": len(rs), "val_recordists": len({r["person"] for r in rs})}
    if len(rs) >= 3:
        y = np.array([r["y"] for r in rs]); T = np.array([r["T"] for r in rs])
        d.update({"val_mae": round(float(np.abs(T - y).mean()), 2),
                  "val_B1_mae": round(float(np.abs(np.array([r["B1"] for r in rs]) - y).mean()), 2),
                  "val_slope": round(slope(y, T, [s] * len(rs)), 2), "val_y_range": round(float(y.max() - y.min()), 1)})
    det[s] = d
res["cricket_species_temperature"] = det

# what the iNaturalist listing (metadata already on disk, audio not fetched) holds for North America
listing = Counter()
for r in inat_raw.values():
    if r.get("country") in NAM and r.get("status") == "skipped_not_class":
        listing[(r.get("family"), (r.get("species_mapped") or r.get("species_source") or "").split(" ")[0])] += 1
res["inat_listing_north_america_not_in_classes"] = {
    "rows": sum(listing.values()),
    "by_family": dict(sum((Counter({f: n}) for (f, g), n in listing.items()), Counter())),
    "genera_top": [[f"{f} {g}", n] for (f, g), n in listing.most_common(20)],
    "note": "listed by the earlier iNaturalist survey; no audio held; D41 bars further iNaturalist fetches"}

json.dump(res, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(res["anchors"]))
