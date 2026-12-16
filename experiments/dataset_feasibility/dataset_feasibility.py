"""Metadata-only dataset feasibility check. Reads ids, names, species, dates; never the study's temperature_c."""
import csv, json, os, re, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
EXT = os.environ.get("CHIRP_EXTERNAL", REPO + "/external")
sys.path.insert(0, REPO + "/data")
import create_splits as cs  # name_key, JOINT, people

FAMS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}

def sp2(s):
    t = re.split(r"[\s_]+", s.strip())
    return " ".join(t[:2]) if len(t) >= 2 else None

def keys(name):
    parts = [p for p in cs.JOINT.split(name or "") if p.strip()]
    return {cs.name_key(p) for p in parts} | ({cs.name_key(name)} if name else set())

def surname(name):
    t = re.findall(r"[^\W\d_]+", cs.name_key.__globals__["unicodedata"].normalize("NFKD", name).encode("ascii", "ignore").decode().lower())
    return t[-1] if len(t) >= 2 else None

# ---- the study's records (ids, species, recordist, date only) ----
ours = {}
for r in csv.DictReader(open(REPO + "/data/records.csv")):
    ours[r["recording_id"]] = (r["species"], r["recordist"], r["date"], r["family"])
model_sp = [str(s) for s in np.load(sys.argv[1])["species"]]
MS = set(model_sp)
fam = {v[0]: v[3] for v in ours.values()}
our_keys = set(); our_surnames = set(); seen_pdate = set()
for k, (s, p, d, f) in ours.items():
    our_keys |= keys(p)
    for part in cs.JOINT.split(p):
        sn = surname(part)
        if sn: our_surnames.add(sn)
    for kk in keys(p): seen_pdate.add((kk, d, s))
epi = defaultdict(set)
for s in MS: epi[s.split()[1]].add(s)

SYN = {}
def to_model(s):
    if not s: return None, "none"
    if s in MS: return s, "exact"
    if s in SYN: return SYN[s], "epithet"
    return None, "not ours"

def tier(name, inat=False):
    if not name.strip(): return "unverifiable"
    ks = keys(name)
    if ks & our_keys: return "known"
    sns = {surname(p) for p in cs.JOINT.split(name)} - {None}
    if sns & our_surnames: return "maybe known"
    if inat or len(re.findall(r"[^\W\d_]+", name)) < 2: return "unverifiable"
    return "new"

# recordists today per species: exp1 rows (all parts), plus per-fold train
lab = cs.people(sorted({v[1] for v in ours.values()}), quiet=True)
exp1 = {r["recording_id"]: r["split"] for r in csv.DictReader(open(REPO + "/data/splits/exp1_fold1.csv"))}
now = defaultdict(set)
for k, sp in exp1.items():
    if sp != "dropped" and ours[k][0] in MS: now[ours[k][0]].add(lab[ours[k][1]])
fold_train = defaultdict(list)
for f in range(1, 6):
    tr = defaultdict(set)
    for r in csv.DictReader(open(f"{REPO}/data/splits/exp1_fold{f}.csv")):
        if r["split"] == "train" and ours[r["recording_id"]][0] in MS:
            tr[ours[r["recording_id"]][0]].add(lab[ours[r["recording_id"]][1]])
    for s in MS: fold_train[s].append(len(tr[s]))
weak = sorted(s for s in MS if len(now[s]) <= 4)

out = {"n_model_species": len(MS), "n_weak": len(weak)}
gain_lab = defaultdict(set); gain_unlab = defaultdict(set); temps = defaultdict(lambda: defaultdict(list))
unmatched = Counter(); syn = Counter()

# ---- ECOSoundSet own recordings ----
eco = list(csv.DictReader(open(EXT + "/ecosoundset/recording_metadata.csv", encoding="utf-8-sig")))
E = Counter(); eco_auth = {}
for x in eco:
    sps = [sp2(s) for s in x["recorded_species"].split(",") if sp2(s)]
    t = tier(x["author_name"]); eco_auth[x["author_name"]] = t
    air, sub = x["air_temperature"].strip(), x["support_temperature"].strip()
    lab_ok = bool(air or sub)
    E["recordings"] += 1; E["with temperature"] += lab_ok; E["air"] += bool(air); E["substrate"] += bool(sub)
    E["single species"] += len(sps) == 1
    dup = any((kk, x["recording_date"], s) in seen_pdate for kk in keys(x["author_name"]) for s in sps)
    E["possible copy of ours (same person, date, species)"] += dup
    if dup: continue
    for s in sps:
        m, how = to_model(s)
        if how == "epithet": syn[(s, m)] += 1
        if m is None: unmatched[s] += 1; continue
        E["species-rows on our species"] += 1
        if t == "new":
            (gain_lab if lab_ok else gain_unlab)[m].add(cs.name_key(x["author_name"]))
            if lab_ok and len(sps) == 1:
                for kind, v in (("air", air), ("sub", sub)):
                    if v:
                        try: temps[kind + ":" + m][cs.name_key(x["author_name"])].append(float(v.replace(",", ".")))
                        except ValueError: pass
out["ecosoundset"] = dict(E)
out["ecosoundset_authors"] = Counter(eco_auth.values())
out["ecosoundset_known_authors"] = sorted(a for a, t in eco_auth.items() if t in ("known", "maybe known"))

# ---- ECOSoundSet online links and InsectSet459 (no new labels: xc copies or none) ----
def xcid(url):
    m = re.search(r"xeno-canto\.org/(\d+)", url or ""); return f"XC{m.group(1)}" if m else None
on = list(csv.DictReader(open(EXT + "/ecosoundset/online_recordings_metadata.csv", encoding="utf-8-sig")))
O = Counter()
for x in on:
    plat = x["online_platform"] or "?"; xi = xcid(x["download_link"])
    O[plat] += 1
    if xi and xi in ours: O["xeno-canto already in our fetch"] += 1; continue
    s = sp2(x["recorded_species"].split(",")[0]) if x["recorded_species"] else None
    m, _ = to_model(s) if s else (None, "")
    if m is None: continue
    t = tier(x["author_name"], inat=plat != "Xeno-canto")
    O[f"on our species, {t}"] += 1
    if t == "new": gain_unlab[m].add(cs.name_key(x["author_name"]))
out["ecosoundset_online"] = dict(O)

ins = list(csv.DictReader(open(EXT + "/insectset459/InsectSet459_Train_Val_Test_Annotation.csv", encoding="utf-8-sig")))
I = Counter()
for x in ins:
    xi = xcid(x["observation"]); inat = "inaturalist" in x["observation"]
    I["xeno-canto" if xi else ("iNaturalist" if inat else "other")] += 1
    if x["temperature"]: I["temperature (" + ("xc field" if xi else "other") + ")"] += 1
    if xi and xi in ours: I["xeno-canto already in our fetch"] += 1; continue
    s = sp2(x["species_name"]); m, _ = to_model(s)
    if m is None: continue
    t = tier(x["contributor"], inat=inat)
    I[f"on our species, {t}"] += 1
    if x["temperature"] and xi: I["new-to-us xc recording with temperature"] += 1
    if t == "new": gain_unlab[m].add(cs.name_key(x["contributor"]))
out["insectset459"] = dict(I)

# ---- decision tables ----
rows = []
for s in sorted(MS):
    lab_new = gain_lab[s]; all_new = gain_lab[s] | gain_unlab[s]
    rec = {}
    for kind in ("air", "sub"):
        tr = temps[kind + ":" + s]; vals = [v for vs in tr.values() for v in vs]
        rec[kind] = (len(tr), len(vals), round(max(vals) - min(vals), 1) if vals else 0)
    tr = {**{k: 1 for k in temps["air:" + s]}, **{k: 1 for k in temps["sub:" + s]}}; vals = [0]
    rows.append({"species": s, "family": fam.get(s, "?"), "recordists_now": len(now[s]),
                 "fold_train": fold_train[s], "new_labelled": len(lab_new), "new_any": len(all_new),
                 "air": rec["air"], "sub": rec["sub"],
                 "temp_recordists": max(rec["air"][0], rec["sub"][0]), "temp_n": rec["air"][1] + rec["sub"][1],
                 "temp_span": max(rec["air"][2], rec["sub"][2])})
naming_hits = [r for r in rows if r["recordists_now"] <= 4 and r["new_any"] >= 2]
temp_hits = [r for r in rows if r["air"][0] >= 3 and r["air"][2] >= 6]
sub_hits = [r for r in rows if r["sub"][0] >= 3 and r["sub"][2] >= 6]
out["substrate_bar"] = {"species": len(sub_hits), "families": Counter(r["family"] for r in sub_hits)}
out["air_hits"] = [(r["species"], r["family"], r["recordists_now"], r["air"]) for r in temp_hits]
out["naming_bar"] = {"species": len(naming_hits), "needed": 30, "met": len(naming_hits) >= 30}
out["temperature_bar"] = {"species": len(temp_hits), "needed": 10, "met": len(temp_hits) >= 10,
                          "families": Counter(r["family"] for r in temp_hits)}
out["synonyms_used"] = [f"{a} -> {b} ({n})" for (a, b), n in syn.most_common()]
out["top_unmatched"] = unmatched.most_common(15)
out["unmatched_sharing_epithet"] = [(u, n, sorted(epi[u.split()[1]])) for u, n in unmatched.most_common() if epi[u.split()[1]]]
lab_auth = Counter(x["author_name"] for x in eco if (x["air_temperature"].strip() or x["support_temperature"].strip()))
out["eco_labelled_by_author"] = [(a, n, eco_auth[a]) for a, n in lab_auth.most_common(20)]
out["eco_labelled_authors_new"] = sum(1 for a in lab_auth if eco_auth[a] == "new")
json.dump({"summary": out, "rows": rows}, open(sys.argv[2], "w"), indent=1, default=list)
print(json.dumps(out, indent=1, default=list, ensure_ascii=False))
print("\nNAMING HITS by recordists now:", Counter(r["recordists_now"] for r in naming_hits))
print("TEMP HITS:")
for r in sorted(temp_hits, key=lambda r: -r["temp_recordists"]): print(" ", r)
print("\nnear-miss temperature (>=2 recordists or span>=6, >=10 recs):")
for r in sorted(rows, key=lambda r: -r["temp_n"])[:25]:
    if r not in temp_hits and r["temp_n"]: print(" ", r)
