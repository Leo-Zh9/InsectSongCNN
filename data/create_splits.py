"""Write the fixed train/val/test splits for all three experiments.

Reads the eligible rows of data/records.csv and writes one file per variant to
data/splits/, each with columns recording_id,split (train, val, test, dropped)
and drop_reason (filled only for dropped rows).
Run from the repo root after fetch_records.py:

    python3 data/create_splits.py
"""
import csv
import math
import random
import re
import sys
from collections import Counter, defaultdict
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.csv"
OUT = HERE / "splits"

EXP1_FOLDS = 5
EXP1_VAL_CAP = 1000
EXP2_DRAWS = (0, 1, 2)
EXP3_FAMILIES = ("Tettigoniidae", "Acrididae", "Gryllidae")
VAL_SHARE = 0.15
SAME_INDIVIDUAL = re.compile(r"same individual[^.;]*", re.IGNORECASE)
XC_ID = re.compile(r"XC ?(\d+)", re.IGNORECASE)
LINK_KM = 5
OUTING_KM = 20  # one person on one day: a single outing, even if they moved between sites
# One person can appear under several recordist names: accents or capitals
# differ, or the name is part of a joint credit such as "A, B". All of these
# count as one person when splitting. Names that the spelling rule cannot catch:
SAME_PERSON = {"matthew": "matthewcalleja", "tonocanepa": "antoniocanepaoneto"}
JOINT = re.compile(r"\s*(?:&|,|/| and | y | en | und )\s*")


def load_rows():
    with open(RECORDS, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["eligible"] == "True"]
    for r in rows:
        r["temperature_c"] = float(r["temperature_c"])
    person = people({r["recordist"] for r in rows})
    for r in rows:
        r["person"] = person[r["recordist"]]
    return rows


def name_key(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub("[^a-z]", "", s)
    return SAME_PERSON.get(s, s) or name


def people(names):
    """Map each recordist name to one label per person (the alphabetically first name)."""
    parts = {n: [p for p in JOINT.split(n) if p] for n in names}
    uf = UnionFind({name_key(x) for n in names for x in [n] + parts[n]})
    for n in names:
        for p in parts[n]:
            uf.union(name_key(n), name_key(p))
    members = defaultdict(list)
    for n in names:
        members[uf.find(name_key(n))].append(n)
    label = {}
    for v in members.values():
        if len(v) > 1:
            print(f"one person: {sorted(v)}")
        for n in v:
            label[n] = min(v)
    return label


class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def link_near(uf, rows, key, radius_km, join_unlocated):
    """Join rows that share `key` and lie within radius_km of each other. Rows with no
    location are joined to each other only when join_unlocated is set."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[key(r)].append(r)
    for v in buckets.values():
        located = [r for r in v if r["lat"] != "" and r["lon"] != ""]
        unlocated = [r for r in v if r["lat"] == "" or r["lon"] == ""]
        if join_unlocated:
            for r in unlocated[1:]:
                uf.union(r["recording_id"], unlocated[0]["recording_id"])
        pts = [(float(r["lat"]), float(r["lon"])) for r in located]
        for i in range(len(located)):
            for j in range(i + 1, len(located)):
                if km(pts[i], pts[j]) <= radius_km:
                    uf.union(located[i]["recording_id"], located[j]["recording_id"])


def leak_groups(rows):
    """Map recording_id to its leak group. Joined: the same person in the same month
    within LINK_KM (all their unlocated recordings that month count as one place);
    the same person on the same date within OUTING_KM; anyone on the same date
    within LINK_KM; and "same individual ... XC<n>" links."""
    ids = {r["recording_id"] for r in rows}
    uf = UnionFind(ids)
    dated = [r for r in rows if r["date"]]
    link_near(uf, rows, lambda r: (r["person"], r["year"], r["month"]), LINK_KM, True)
    link_near(uf, dated, lambda r: (r["person"], r["date"]), OUTING_KM, False)
    link_near(uf, dated, lambda r: r["date"], LINK_KM, False)
    links = 0
    for r in rows:
        for phrase in SAME_INDIVIDUAL.findall(r["remarks"]):
            for num in XC_ID.findall(phrase):
                other = f"XC{num}"
                if other in ids and other != r["recording_id"]:
                    uf.union(r["recording_id"], other)
                    links += 1
    groups = {i: uf.find(i) for i in ids}
    print(f"leak groups: {len(set(groups.values()))}, {links} same-individual links")
    return groups


def apply_precedence(rows, split, groups, exp1=False):
    """Test beats val beats train inside a leak group. Returns {recording_id: drop reason}."""
    reasons = {}
    has = defaultdict(set)
    for r in rows:
        has[groups[r["recording_id"]]].add(split[r["recording_id"]])
    for r in rows:
        rid = r["recording_id"]
        g = has[groups[rid]]
        if split[rid] == "val" and "test" in g:
            split[rid] = "dropped"
            reasons[rid] = "val shares a leak group with test"
        elif split[rid] == "train" and ("test" in g or "val" in g):
            split[rid] = "dropped"
            reasons[rid] = "train shares a leak group with test or val"
    if exp1:
        train_species = {r["species"] for r in rows if split[r["recording_id"]] == "train"}
        for r in rows:
            rid = r["recording_id"]
            if split[rid] in ("test", "val") and r["species"] not in train_species:
                reasons[rid] = f"{split[rid]} species absent from train"
                split[rid] = "dropped"
    return reasons


def by_split(rows, split, key):
    out = defaultdict(set)
    for r in rows:
        out[split[r["recording_id"]]].add(r[key])
    return out


def check_common(name, rows, split, groups, reasons):
    assert len(split) == len(rows) == len({r["recording_id"] for r in rows}), name
    assert set(split.values()) <= {"train", "val", "test", "dropped"}, name
    kinds = defaultdict(set)
    for r in rows:
        s = split[r["recording_id"]]
        if s != "dropped":
            kinds[groups[r["recording_id"]]].add(s)
    bad = [g for g, k in kinds.items() if len(k) > 1]
    assert not bad, f"{name}: {len(bad)} leak groups span splits"
    for s in ("train", "val", "test"):
        assert any(v == s for v in split.values()), f"{name}: empty {s} split"
    assert set(reasons) == {i for i, v in split.items() if v == "dropped"}, f"{name}: drop reasons"


def write(name, rows, split, groups, reasons):
    check_common(name, rows, split, groups, reasons)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "split", "drop_reason"])
        for rid in sorted(split):
            w.writerow([rid, split[rid], reasons.get(rid, "")])
    line = []
    for s in ("train", "val", "test", "dropped"):
        R = [r for r in rows if split[r["recording_id"]] == s]
        line.append(f"{s} {len(R)} rec / {len({groups[r['recording_id']] for r in R})} groups / "
                    f"{len({r['species'] for r in R})} sp")
    print(f"{name}: " + "; ".join(line))
    for why, n in sorted(Counter(reasons.values()).items()):
        print(f"    dropped {n}: {why}")


def exp1(rows, groups):
    counts = Counter(r["person"] for r in rows)
    ranked = sorted(counts, key=lambda n: (-counts[n], n))
    top = ranked[:EXP1_FOLDS]
    others = sorted(ranked[EXP1_FOLDS:])
    random.Random(0).shuffle(others)
    for k in range(EXP1_FOLDS):
        test_rec = {top[k]} | set(others[k::EXP1_FOLDS])
        side = [r for r in rows if r["person"] not in test_rec]
        target = min(VAL_SHARE * len(side), EXP1_VAL_CAP)
        pool = sorted({r["person"] for r in side} - set(top))
        random.Random(100 + k).shuffle(pool)
        val_rec, n = set(), 0
        for name in pool:
            if n >= target:
                break
            val_rec.add(name)
            n += counts[name]
        split = {}
        for r in rows:
            rec = r["person"]
            split[r["recording_id"]] = "test" if rec in test_rec else "val" if rec in val_rec else "train"
        reasons = apply_precedence(rows, split, groups, exp1=True)
        rec = by_split(rows, split, "person")
        assert not (rec["train"] & rec["val"] or rec["train"] & rec["test"] or rec["val"] & rec["test"]), \
            f"exp1_fold{k + 1}: recordist overlap"
        write(f"exp1_fold{k + 1}", rows, split, groups, reasons)


def exp2(rows, groups):
    genus_species = defaultdict(set)
    for r in rows:
        genus_species[r["genus"]].add(r["species"])
    for s in EXP2_DRAWS:
        rng = random.Random(s)
        test_sp, val_sp = set(), set()
        for g in sorted(genus_species):
            sp = sorted(genus_species[g])
            if len(sp) >= 2:
                t = rng.choice(sp)
                test_sp.add(t)
                if len(sp) >= 4:
                    val_sp.add(rng.choice([x for x in sp if x != t]))
        split = {r["recording_id"]: "test" if r["species"] in test_sp else
                 "val" if r["species"] in val_sp else "train" for r in rows}
        reasons = apply_precedence(rows, split, groups)
        sp = by_split(rows, split, "species")
        assert not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"]), \
            f"exp2_draw{s}: species overlap"
        write(f"exp2_draw{s}", rows, split, groups, reasons)


def exp3(rows, groups):
    genus_rows = Counter(r["genus"] for r in rows)
    for fam in EXP3_FAMILIES:
        side = [r for r in rows if r["family"] != fam]
        target = VAL_SHARE * len(side)
        pool = sorted({r["genus"] for r in side})
        random.Random(0).shuffle(pool)
        val_g, n = set(), 0
        for g in pool:
            if n >= target:
                break
            val_g.add(g)
            n += genus_rows[g]
        split = {r["recording_id"]: "test" if r["family"] == fam else
                 "val" if r["genus"] in val_g else "train" for r in rows}
        reasons = apply_precedence(rows, split, groups)
        f = by_split(rows, split, "family")
        g = by_split(rows, split, "genus")
        assert not f["test"] & (f["train"] | f["val"]), f"exp3 {fam}: family overlap"
        assert not g["val"] & g["train"], f"exp3 {fam}: genus overlap between val and train"
        write(f"exp3_{fam.lower()}", rows, split, groups, reasons)


def main():
    if not RECORDS.exists():
        sys.exit("run data/fetch_records.py first")
    rows = load_rows()
    print(f"eligible: {len(rows)} recordings, {len({r['species'] for r in rows})} species")
    OUT.mkdir(exist_ok=True)
    groups = leak_groups(rows)
    exp1(rows, groups)
    exp2(rows, groups)
    exp3(rows, groups)


if __name__ == "__main__":
    main()
