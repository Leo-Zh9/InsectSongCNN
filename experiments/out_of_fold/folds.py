"""Three recordist-grouped folds over the training recordings of the xd_NZ0 recipe (notes/DECISIONS.md R21).

    uv run --offline python -m experiments.out_of_fold.folds [--refused-links] [--force]

A unit is the trainer's recordist: the person finetune_eco.link_units leaves on each recording, without the
screen's source mark (inat:, xc:, ba:), compared by unit_key. Units form one group, which never splits, when they
share a duplicate training pair (D44: data/.cache/dedup/audit/pairs.csv, kinds id and content, both rows training
recordings of the recipe in the cache the pair names) or
a link of data/.cache/out_of_fold/unit_links.csv (id_a, id_b, reason: one training recording of each unit).
--refused-links rebuilds that file from the links the expansion screen refused between two training recordists
(experiments/expand_data/leak_report.json and selection.csv, both local): D12 counts a confirmed copy for the whole
account.

Groups go to folds largest first, ties in a seeded order, each to the fold with the lowest cost: for each species
of the group (2 x its units already in the fold + 1) / its units squared, plus LOAD x the fold's recordings over a
third of all. A fold that would hold every fold-1 train recording of a species comes last.

The trainer stops on an exclusion list that leaves a species without a fold-1 train recording. A species whose
fold-1 train recordings sit in one fold therefore keeps one of them, with its duplicates, in every network: fold
PIN, on no list and never scored.

Writes under data/.cache/out_of_fold/ (--force to write over them): folds.csv (COLUMNS; units as numbers;
chance_hit marks a held-out recording with a content_chance pair in another fold or pinned), exclude_ofK.txt for
train_flagship --exclude-ids, and noise_ofK/donors.npz, the noise pool without fold K's rows and with no pinned
recording eligible (noise_mix refuses a donor outside the run's train list). Then reads the files back and stops
unless no unit, duplicate pair or link spans two lists (check). Writes folds.json beside this file: counts only.
"""
import argparse
import contextlib
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from model import paths

HERE = Path(__file__).resolve().parent
RECIPE = paths.CACHE / "flagship" / "xd_NZ0" / "run.json"
PAIRS = paths.CACHE / "dedup" / "audit" / "pairs.csv"
OUT = paths.CACHE / "out_of_fold"
TABLE = OUT / "folds.csv"
LINKS = OUT / "unit_links.csv"
LEAK = HERE.parent / "expand_data" / "leak_report.json"
SELECTION = HERE.parent / "expand_data" / "selection.csv"
SUMMARY = HERE / "folds.json"
K, SEED, PIN = 3, 0, -1
LOAD = 1.0
BASE = "v3"                             # the cache whose train recordings give the trainer its species list
DUPLICATE, CHANCE = ("id", "content"), "content_chance"
PAIR_CACHE = {"fold1": "v3", "eco": "eco", "inat": "inat", "bioacoustica": "bioacoustica", "xc": "xc"}
SOURCE = re.compile(r"^(inat|xc|ba):")  # the screen's mark on a unit that is an account of that source
ACCOUNT_SOURCE = {"inat": "inaturalist"}                # leak report account mark -> selection.csv source
REFUSED = "links_refused_because_they_would_join_two_training_recordists"
MIN_RECORDINGS, MIN_UNITS = 20, 3
COLUMNS = ("recording_id", "fold", "unit", "species", "cache", "chance_hit")


def components(pairs):
    """item -> the first item of its connected group, for every item of the pairs."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = sorted((find(a), find(b)))
        parent[rb] = ra
    return {x: find(x) for x in parent}


def groups(unit, pairs):
    """recording -> group: its unit, or the first of the units joined to it through pairs of recordings."""
    root = components([(unit[a], unit[b]) for a, b in pairs])
    return {k: root.get(u, u) for k, u in unit.items()}


def assign(group, species, base, seed=SEED, k=K, load=LOAD):
    """group -> fold, and the groups in the order placed. group, species: per recording; base: the fold-1 train
    recordings."""
    members = defaultdict(list)
    for r in sorted(group):
        members[group[r]].append(r)
    names = sorted(members)
    rank = dict(zip(names, np.random.default_rng(seed).permutation(len(names)).tolist()))
    order = sorted(names, key=lambda g: (-len(members[g]), rank[g]))
    sp_of = {g: sorted({species[r] for r in members[g]}) for g in names}
    base_of = {g: sorted({species[r] for r in members[g] if r in base}) for g in names}
    n_units = Counter(s for g in names for s in sp_of[g])
    left = Counter(s for g in names for s in base_of[g])
    base_folds, there, size, fold = defaultdict(set), [Counter() for _ in range(k)], [0] * k, {}
    for g in order:
        n = len(members[g])

        def cost(f):
            alone = sum(left[s] == 1 and base_folds[s] == {f} for s in base_of[g])
            spread = sum((2 * there[f][s] + 1) / n_units[s] ** 2 for s in sp_of[g])
            return alone, spread + load * k * (size[f] + n) / len(group), size[f], f
        f = min(range(k), key=cost)
        fold[g] = f
        size[f] += n
        there[f].update(sp_of[g])
        for s in base_of[g]:
            left[s] -= 1
            base_folds[s].add(f)
    return fold, order


def pins(fold, group, species, base, pairs):
    """Recordings every network trains on: for each species whose fold-1 train recordings sit in one fold, the
    first of them with the fewest duplicates, and those duplicates."""
    root, mates, by = components(pairs), defaultdict(set), defaultdict(list)
    for r, x in root.items():
        mates[x].add(r)
    for r in sorted(base):
        by[species[r]].append(r)
    out = set()
    for s in sorted(by):
        if len({fold[group[r]] for r in by[s]}) == 1 and not out & set(by[s]):
            r = min(by[s], key=lambda r: (len(mates[root.get(r)]), r))
            out |= {r} | mates[root.get(r)]
    return out


def table(unit, species, cache, pairs, links=(), chance=(), seed=SEED):
    """One row per recording, sorted by id: COLUMNS, with fold PIN for a pinned recording and the group's number
    (in the order placed) as its unit. pairs: duplicates; links: recordings of units that stay together; chance:
    content_chance pairs."""
    group = groups(unit, [*pairs, *links])
    base = {r for r in unit if cache[r] == BASE}
    fold, order = assign(group, species, base, seed)
    pinned = pins(fold, group, species, base, pairs)
    number = {g: f"u{i:04d}" for i, g in enumerate(order)}
    at = {r: PIN if r in pinned else fold[group[r]] for r in unit}
    hit = {x for a, b in chance if at[a] != at[b] for x in (a, b) if at[x] != PIN}
    return [{"recording_id": r, "fold": at[r], "unit": number[group[r]], "species": species[r], "cache": cache[r],
             "chance_hit": int(r in hit)} for r in sorted(unit)]


def summary(rows):
    """Counts only. A held-out recording is scored when no pinned recording has its unit and species."""
    held = [r for r in rows if r["fold"] != PIN]
    pinned = [r for r in rows if r["fold"] == PIN]
    pin_units = {r["unit"] for r in pinned}
    pin_pairs = {(r["unit"], r["species"]) for r in pinned}
    scored = [r for r in held if (r["unit"], r["species"]) not in pin_pairs]
    folds_of, recs, units = defaultdict(set), Counter(), defaultdict(set)
    for r in held:
        folds_of[r["species"]].add(r["fold"])
    for r in scored:
        recs[r["species"]] += 1
        units[r["species"]].add(r["unit"])
    return {"recordings": len(rows), "units": len({r["unit"] for r in rows}),
            "folds": [{"fold": f, "recordings": sum(r["fold"] == f for r in rows),
                       "units": len({r["unit"] for r in rows if r["fold"] == f}),
                       "species": len({r["species"] for r in rows if r["fold"] == f})}
                      for f in sorted({r["fold"] for r in held})],
            "pinned": {"recordings": len(pinned), "species": len({r["species"] for r in pinned}),
                       "units": len(pin_units),
                       "held_out_of_those_units": sum(r["unit"] in pin_units for r in held),
                       "held_out_of_those_units_and_species": len(held) - len(scored)},
            "chance_hit_recordings": sum(r["chance_hit"] for r in rows),
            "species": {"all": len({r["species"] for r in rows}),
                        "all_units_in_one_fold": sum(len(v) == 1 for v in folds_of.values()),
                        f"scored_{MIN_RECORDINGS}_from_{MIN_UNITS}_units":
                            sum(recs[s] >= MIN_RECORDINGS and len(units[s]) >= MIN_UNITS for s in recs)}}


def read_table(path=TABLE):
    with open(path, newline="", encoding="utf-8") as f:
        return [{**r, "fold": int(r["fold"]), "chance_hit": int(r["chance_hit"])} for r in csv.DictReader(f)]


def write(rows, out=OUT, donors=None, force=False):
    """folds.csv, one exclusion list per fold and, given the noise pool's arrays, each fold's donors file: the
    pool without the fold's rows, no pinned recording eligible. Stops when a file is there already, unless force.
    Returns the eligible donors each fold's run keeps."""
    folds = sorted({r["fold"] for r in rows} - {PIN})
    files = [out / TABLE.name] + [out / f"exclude_of{k}.txt" for k in folds] + \
        [out / f"noise_of{k}" / "donors.npz" for k in folds if donors is not None]
    if not force and any(p.exists() for p in files):
        raise SystemExit(f"refused: {out} already holds fold lists or noise pools; --force writes over them")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / TABLE.name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    kept = []
    for k in folds:
        held = [r["recording_id"] for r in rows if r["fold"] == k]
        (out / f"exclude_of{k}.txt").write_text("\n".join(held) + "\n", encoding="utf-8")
        if donors is not None:
            keep = ~np.isin(donors["ids"], held)
            pinned = np.isin(donors["ids"], [r["recording_id"] for r in rows if r["fold"] == PIN])
            pool = {name: v[keep] for name, v in {**donors, "eligible": donors["eligible"] & ~pinned}.items()}
            (out / f"noise_of{k}").mkdir(exist_ok=True)
            np.savez(out / f"noise_of{k}" / "donors.npz", **pool)
            kept.append(int(pool["eligible"].sum()))
    return kept


def check(out, unit, pairs, links, k=K):
    """Stop unless the files in `out` keep the relations of the sources: the table holds each recording of `unit`
    once, the lists are its folds, no unit, duplicate pair or link spans two lists, a pair is pinned whole, and no
    pool's eligible donor is on its list or pinned."""
    from model import finetune_eco as fe
    rows = read_table(out / TABLE.name)
    lists = [fe.read_ids(out / f"exclude_of{f}.txt") for f in range(k)]
    at = {r: f for f, held in enumerate(lists) for r in held}
    fold = {r["recording_id"]: r["fold"] for r in rows}
    pinned = {r for r, f in fold.items() if f == PIN}
    if len(fold) != len(rows) or set(fold) != set(unit) or sum(map(len, lists)) != len(at) \
            or {r: f for r, f in fold.items() if f != PIN} != at:
        raise SystemExit(f"refused: the lists and pins of {out} do not hold each training recording once")
    of = defaultdict(set)
    for r, f in at.items():
        of[unit[r]].add(f)
    split = sum(len(v) > 1 for v in of.values())
    apart = sum(at.get(a, PIN) != at.get(b, PIN) for a, b in pairs)
    unlinked = sum(len(of[unit[a]] | of[unit[b]]) > 1 for a, b in links)
    if split or apart or unlinked:
        raise SystemExit(f"refused: {split} units, {apart} duplicate pairs and {unlinked} links span folds")
    for f, held in enumerate(lists):
        pool = out / f"noise_of{f}" / "donors.npz"
        if pool.exists():
            z = np.load(pool, allow_pickle=False)
            if set(z["ids"][z["eligible"]].tolist()) & (set(held) | pinned):
                raise SystemExit(f"refused: {pool} keeps an eligible donor that is held out or pinned")


def refused_links(person, leak=LEAK, selection=SELECTION):
    """[(id_a, id_b, reason)]: one training recording of each end of every link the expansion screen refused
    between two training recordists. person: the trainer's person per training recording. An end is train:NAME
    (that recordist's recordings) or MARK:LOGIN (the selection rows of that rights holder)."""
    from model import finetune_eco as fe
    with open(selection, newline="", encoding="utf-8") as f:
        sel = list(csv.DictReader(f))
    out = []
    for link in json.loads(Path(leak).read_text(encoding="utf-8"))["linking"][REFUSED]:
        ends = []
        for mark, name in (link[x].split(":", 1) for x in ("a", "b")):
            if mark == "train":
                recs = [r for r, p in person.items() if fe.unit_key(p) == fe.unit_key(name)]
            else:
                recs = [r["recording_id"] for r in sel if r["source"] == ACCOUNT_SOURCE.get(mark)
                        and r["rights_holder"] == name and r["recording_id"] in person]
            if not recs:
                raise SystemExit(f"{leak}: an end of a refused link has no training recording")
            ends.append(min(recs))
        out.append((*ends, link["reason"]))
    return out


def write_links(found, path=LINKS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("id_a", "id_b", "reason"))
        w.writerows(found)


def recipe(run=RECIPE, records=None, pairs=PAIRS, links=LINKS, leak=None):
    """The recipe's training recordings as its trainer drew them: unit, species and cache per recording, the
    duplicate pairs, chance pairs and unit links among them, the keys the units have with their source marks
    (units_marked), and the run's info. leak: (leak report, selection table) to rebuild `links` from first."""
    from model import baselines
    from model import finetune_eco as fe
    info = json.loads(Path(run).read_text())
    if records is None:
        with contextlib.redirect_stdout(io.StringIO()):
            records = baselines.load_rows()
        records.update(fe.eco_records())
    view = fe.Joint(info["cache"], info.get("eco_cache"), with_eco="eco_cache" in info,
                    extras=list(info["extra_caches"].items()))
    fe.check_held_units(view, records)
    records, linked = fe.link_units(view, {**records, **view.extra_records})
    train, _ = fe.train_recordings(view, info["settings"]["task"], (), info["settings"].get("temp_lossy", False))
    if fe.ids_sha(train) != info["train_ids_sha"] or linked != info["units_linked"]:
        raise SystemExit(f"{run}: the caches no longer give this run's train list and linked units")
    person = {r: records[r]["person"] for r in train}
    cache = {r: view.cache_of[r] for r in train}
    if leak:
        write_links(refused_links(person, *leak), Path(links))
    if not Path(links).exists():
        raise SystemExit(f"{links} is missing; --refused-links builds it")
    with open(links, newline="", encoding="utf-8") as f:
        joined = [(r["id_a"], r["id_b"]) for r in csv.DictReader(f)]
    if any(r not in person for ab in joined for r in ab):
        raise SystemExit(f"{links} names a recording outside the train list")
    found = {kind: [] for kind in (*DUPLICATE, CHANCE)}
    with open(pairs, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] in found and cache.get(r["id_a"], "") == PAIR_CACHE.get(r["cache_a"]) \
                    and cache.get(r["id_b"], "") == PAIR_CACHE.get(r["cache_b"]):
                found[r["kind"]].append((r["id_a"], r["id_b"]))
    return {"unit": {r: fe.unit_key(SOURCE.sub("", p)) for r, p in person.items()},
            "species": {r: records[r]["species"] for r in train}, "cache": cache,
            "pairs": [p for kind in DUPLICATE for p in found[kind]], "chance": found[CHANCE], "links": joined,
            "units_marked": len({fe.unit_key(p) for p in person.values()}), "info": info}


def main(argv=None):
    from model import noise_mix
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true", help="write over existing fold lists and noise pools")
    ap.add_argument("--refused-links", action="store_true",
                    help=f"rebuild {LINKS.name} from the expansion screen's leak report first")
    a = ap.parse_args(argv)
    out = paths.refuse_foreign_output(OUT)
    if not a.force and (out / TABLE.name).exists():
        raise SystemExit(f"refused: {out} already holds fold lists; --force writes over them")
    r = recipe(leak=(LEAK, SELECTION) if a.refused_links else None)
    rows = table(r["unit"], r["species"], r["cache"], r["pairs"], r["links"], r["chance"], a.seed)
    donors, _, _ = noise_mix.load_donors(r["info"]["settings"]["noise_mix"]["donors"])
    kept = write(rows, out, donors, a.force)
    check(out, r["unit"], r["pairs"], r["links"])
    res = {"recipe": RECIPE.parent.name, "train_ids_sha": r["info"]["train_ids_sha"], "seed": a.seed,
           "unit_keys_with_source_marks": r["units_marked"], "unit_keys": len(set(r["unit"].values())),
           "unit_links": len(r["links"]), "duplicate_pairs": len(r["pairs"]), "chance_pairs": len(r["chance"]),
           **summary(rows), "noise_donors": kept}
    SUMMARY.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
