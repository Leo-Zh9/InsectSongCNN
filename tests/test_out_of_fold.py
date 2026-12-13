"""Synthetic checks for experiments/out_of_fold: folds never split a unit, a duplicate pair or a linked unit, repeat,
balance and leave every species a fold-1 train recording in each network; the recipe's units, pairs and links
from small caches; the check of the written files against those relations; the scorer reads exactly the held-out
fold of a run trained without it and refuses any other; the report's arithmetic against hand counts. No real data
is read."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from experiments.out_of_fold import folds, report, score  # noqa: E402
from model import finetune_eco as fe  # noqa: E402
from model import score_split as ss  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_extra_caches import TRAIN_ALL, argv, extra_cache, records  # noqa: E402
from test_extra_caches import BIO, ECO, INAT, V3  # noqa: E402
from test_finetune_eco import make_cache  # noqa: E402


# ---------- folds ----------

def invented(seed=5, n_units=45, n_species=9):
    """unit, species and cache per recording, and duplicate pairs: units of 2 to 40 recordings, a species "solo"
    with one fold-1 train unit and a unit joined to two others through duplicate pairs."""
    rng = np.random.default_rng(seed)
    unit, species, cache = {}, {}, {}
    for u in range(n_units):
        for _ in range(int(rng.integers(2, 41))):
            k = f"R{len(unit):04d}"
            unit[k] = f"recordist_{u:02d}"
            species[k] = f"sp{int(rng.integers(0, n_species))}"
            cache[k] = ("v3", "eco", "inat")[int(rng.integers(0, 3))]
    for i, (u, c) in enumerate([("recordist_00", "v3"), ("recordist_00", "v3"), ("recordist_01", "inat")]):
        k = f"S{i}"
        unit[k], species[k], cache[k] = u, "solo", c
    by = {}
    for k in sorted(unit):
        by.setdefault(unit[k], []).append(k)
    pairs = [(by["recordist_02"][0], by["recordist_03"][0]), (by["recordist_04"][0], by["recordist_03"][1]),
             (by["recordist_05"][0], by["recordist_05"][1]), ("S0", by["recordist_06"][0])]
    return unit, species, cache, pairs


def first_of(unit, name):
    return min(k for k, u in unit.items() if u == name)


@pytest.fixture(scope="module")
def made():
    unit, species, cache, pairs = invented()
    return {"unit": unit, "species": species, "cache": cache, "pairs": pairs,
            "rows": folds.table(unit, species, cache, pairs)}


def test_a_unit_and_a_duplicate_pair_stay_in_one_fold(made):
    fold = {r["recording_id"]: r["fold"] for r in made["rows"]}
    number = {r["recording_id"]: r["unit"] for r in made["rows"]}
    assert set(fold) == set(made["unit"]) and set(fold.values()) == {0, 1, 2, folds.PIN}
    for u in set(made["unit"].values()):
        mine = [k for k in fold if made["unit"][k] == u]
        assert len({fold[k] for k in mine} - {folds.PIN}) <= 1 and len({number[k] for k in mine}) == 1
    for a, b in made["pairs"]:
        assert fold[a] == fold[b] and number[a] == number[b]
    joined = {number[k] for k in fold if made["unit"][k] in ("recordist_02", "recordist_03", "recordist_04")}
    assert len(joined) == 1 and len(set(number.values())) == len(set(made["unit"].values())) - 3


def test_linked_units_stay_in_one_fold(made):
    unit, species, cache, pairs = invented()
    plain = {r["recording_id"]: r for r in made["rows"]}
    apart = [(a, b) for a in ("recordist_10", "recordist_11", "recordist_12") for b in ("recordist_20", "recordist_21")
             if plain[first_of(unit, a)]["fold"] != plain[first_of(unit, b)]["fold"]]
    a, b = apart[0]
    rows = {r["recording_id"]: r for r in folds.table(unit, species, cache, pairs, [(first_of(unit, a),
                                                                                    first_of(unit, b))])}
    mine = [r for k, r in rows.items() if unit[k] in (a, b)]
    assert len({r["fold"] for r in mine}) == 1 and len({r["unit"] for r in mine}) == 1
    assert len({r["unit"] for r in rows.values()}) == len({r["unit"] for r in plain.values()}) - 1
    assert sorted(k for k, r in rows.items() if r["fold"] == folds.PIN) == ["S1"]   # a link is not a duplicate


def test_chance_hits_mark_held_out_recordings_with_a_pair_in_another_fold(made):
    unit, species, cache, pairs = invented()
    fold = {r["recording_id"]: r["fold"] for r in made["rows"]}
    ids = sorted(k for k in fold if k[0] == "R")
    here = next((a, b) for a in ids for b in ids if a < b and fold[a] == fold[b] and unit[a] != unit[b])
    there = next((a, b) for a in ids for b in ids if fold[a] != fold[b] and not {a, b} & set(here))
    pin = ("S1", next(k for k in ids if k not in here + there))
    rows = folds.table(unit, species, cache, pairs, chance=[here, there, pin])
    assert sorted(r["recording_id"] for r in rows if r["chance_hit"]) == sorted([*there, pin[1]])
    assert [{**r, "chance_hit": 0} for r in rows] == made["rows"] and not any(r["chance_hit"] for r in made["rows"])
    assert folds.summary(rows)["chance_hit_recordings"] == 3


def test_folds_repeat_and_do_not_depend_on_input_order(made):
    unit, species, cache, pairs = invented()
    back = {k: unit[k] for k in reversed(list(unit))}
    assert folds.table(back, species, cache, pairs[::-1]) == made["rows"]
    assert folds.table(unit, species, cache, pairs, seed=1) != made["rows"]
    assert folds.table(unit, species, cache, pairs, seed=1) == folds.table(unit, species, cache, pairs, seed=1)


def test_folds_balance_recordings_and_spread_each_species(made):
    rows = [r for r in made["rows"] if r["fold"] != folds.PIN]
    sizes = [sum(r["fold"] == f for r in rows) for f in range(3)]
    assert max(sizes) - min(sizes) <= 0.05 * len(rows)
    for s in {r["species"] for r in rows} - {"solo"}:
        per_fold = [len({r["unit"] for r in rows if r["species"] == s and r["fold"] == f}) for f in range(3)]
        assert min(per_fold) >= 1 and max(per_fold) - min(per_fold) <= 0.5 * sum(per_fold)


def test_a_thin_species_spreads_where_the_load_alone_would_not():
    sizes = {"a": 10, "b": 10, "c": 10, "e": 5, "d": 4, "t1": 3, "t2": 2, "t3": 1}
    group = {f"{u}_{i}": u for u, n in sizes.items() for i in range(n)}
    species = {k: "thin" if u.startswith("t") else "common" for k, u in group.items()}
    fold, order = folds.assign(group, species, set())
    assert order[3:] == ["e", "d", "t1", "t2", "t3"] and sorted(fold[u] for u in ("t1", "t2", "t3")) == [0, 1, 2]
    by_load, _ = folds.assign(group, species, set(), load=100.0)
    assert by_load["t2"] == by_load["t1"]


def test_each_network_keeps_a_fold1_train_recording_of_every_species(made):
    rows = made["rows"]
    base = [r for r in rows if r["cache"] == folds.BASE]
    for f in range(3):
        assert {r["species"] for r in base if r["fold"] != f} == {r["species"] for r in base}
    pinned = sorted(r["recording_id"] for r in rows if r["fold"] == folds.PIN)
    assert pinned == ["S1"]                         # S0 has a duplicate; the pin takes the recording without one
    unit, species, cache, pairs = invented()
    cache["S1"] = "inat"                            # S0 is now the species' only fold-1 train recording
    rows = folds.table(unit, species, cache, pairs)
    mate = next(b for a, b in pairs if a == "S0")
    assert sorted(r["recording_id"] for r in rows if r["fold"] == folds.PIN) == sorted(["S0", mate])


def test_a_fold_holding_every_other_base_recording_of_a_species_comes_last():
    sizes = {"x": 6, "y1": 5, "y2": 5, "y3": 4, "y4": 4, "g": 1}
    group = {f"{u}_{i}": u for u, n in sizes.items() for i in range(n)}
    species = {k: "rare" for k in group}
    free, _ = folds.assign(group, species, set())
    assert free["x"] == free["g"] == 0                              # the species' fewest units and recordings
    fold, _ = folds.assign(group, species, {k for k, u in group.items() if u in ("x", "g")})
    assert fold["x"] == 0 and fold["g"] != 0 and {u: f for u, f in fold.items() if u != "g"} == \
        {u: f for u, f in free.items() if u != "g"}


def test_summary_counts():
    rows = [{"recording_id": f"K{i}", "fold": f, "unit": u, "species": s, "cache": "v3", "chance_hit": c}
            for i, (f, u, s, c) in enumerate(
                [(0, "u0", "a", 1), (0, "u0", "a", 0), (1, "u1", "a", 1), (2, "u2", "a", 0), (folds.PIN, "u0", "b", 0),
                 (0, "u0", "b", 0), (1, "u1", "c", 0), (1, "u3", "c", 0)])]
    got = folds.summary(rows)
    assert got["recordings"] == 8 and got["units"] == 4 and got["chance_hit_recordings"] == 2
    assert got["folds"] == [{"fold": 0, "recordings": 3, "units": 1, "species": 2},
                            {"fold": 1, "recordings": 3, "units": 2, "species": 2},
                            {"fold": 2, "recordings": 1, "units": 1, "species": 1}]
    assert got["pinned"] == {"recordings": 1, "species": 1, "units": 1, "held_out_of_those_units": 3,
                             "held_out_of_those_units_and_species": 1}
    assert got["species"]["all"] == 3 and got["species"]["all_units_in_one_fold"] == 2
    assert got["species"]["scored_20_from_3_units"] == 0


def pool_of(made):
    ids = np.array(sorted(made["unit"]) + ["OTHER"])
    return {"ids": ids, "eligible": np.ones(len(ids), bool), "bg": np.arange(len(ids) * 2).reshape(-1, 2)}


def test_written_lists_and_donor_files(made, tmp_path):
    donors = pool_of(made)
    ids = donors["ids"]
    kept = folds.write(made["rows"], tmp_path, donors)
    assert folds.read_table(tmp_path / "folds.csv") == made["rows"]
    with open(tmp_path / "folds.csv", newline="") as f:
        assert tuple(next(csv.reader(f))) == folds.COLUMNS
    lists = [fe.read_ids(tmp_path / f"exclude_of{k}.txt") for k in range(3)]
    for k, held in enumerate(lists):
        assert held == [r["recording_id"] for r in made["rows"] if r["fold"] == k]
        z = np.load(tmp_path / f"noise_of{k}" / "donors.npz")
        keep = ~np.isin(ids, held)
        assert z["ids"].tolist() == ids[keep].tolist() and np.array_equal(z["bg"], donors["bg"][keep])
        assert z["ids"][~z["eligible"]].tolist() == ["S1"]          # the pinned recording gives no noise
        assert kept[k] == int(keep.sum()) - 1 and "OTHER" in z["ids"]
    assert sum(len(x) for x in lists) == len(made["rows"]) - 1 and not set(lists[0]) & set(lists[1])
    assert donors["eligible"].all()


def test_written_files_stay_unless_forced(made, tmp_path):
    folds.write(made["rows"], tmp_path, pool_of(made))
    before = (tmp_path / "exclude_of0.txt").read_bytes()
    for name in ("folds.csv", "exclude_of2.txt", "noise_of1/donors.npz"):
        only = tmp_path / "only"
        (only / name).parent.mkdir(parents=True, exist_ok=True)
        (only / name).write_text("x")
        with pytest.raises(SystemExit, match="--force"):
            folds.write(made["rows"][::-1], only, pool_of(made))
        assert (only / name).read_text() == "x"
        shutil.rmtree(only)
    folds.write(made["rows"], tmp_path, force=True)
    assert (tmp_path / "exclude_of0.txt").read_bytes() == before


def test_the_check_reads_the_written_files_against_the_source_relations(made, tmp_path):
    unit, pairs = made["unit"], made["pairs"]
    fold = {r["recording_id"]: r["fold"] for r in made["rows"]}
    link = [(first_of(unit, "recordist_02"), first_of(unit, "recordist_04"))]

    def written(name, change=None, **pool):
        out = tmp_path / name
        folds.write(made["rows"], out, {**pool_of(made), **pool})
        lists = [fe.read_ids(out / f"exclude_of{k}.txt") for k in range(3)]
        for k, held in enumerate(change(lists) if change else lists):
            (out / f"exclude_of{k}.txt").write_text("\n".join(held) + "\n")
        return out

    def move(k, to):
        """The lists with recording k on list `to`, and the table saying the same."""
        def change(lists):
            return [[x for x in held if x != k] + [k] * (f == to) for f, held in enumerate(lists)]
        return change

    folds.check(written("good"), unit, pairs, link)
    lone = first_of(unit, "recordist_30")
    other = (fold[lone] + 1) % 3
    out = written("table", move(lone, other))
    with pytest.raises(SystemExit, match="each training recording once"):       # the table disagrees with the lists
        folds.check(out, unit, pairs, link)

    def retable(out, k, to):
        rows = [{**r, "fold": to} if r["recording_id"] == k else r for r in made["rows"]]
        with open(out / "folds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=folds.COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return out

    with pytest.raises(SystemExit, match="1 units, 0 duplicate pairs and 0 links span"):
        folds.check(retable(out, lone, other), unit, pairs, link)
    a, b = pairs[2]                                                             # two recordings of one unit
    with pytest.raises(SystemExit, match="1 units, 1 duplicate pairs and 0 links span"):
        folds.check(retable(written("pair", move(a, (fold[a] + 1) % 3)), a, (fold[a] + 1) % 3), unit, pairs, link)
    spanning = next((x, y) for x in sorted(fold) for y in sorted(fold)
                    if fold[x] != fold[y] and folds.PIN not in (fold[x], fold[y]))
    with pytest.raises(SystemExit, match="0 units, 1 duplicate pairs and 0 links span"):
        folds.check(tmp_path / "good", unit, pairs + [spanning], link)
    with pytest.raises(SystemExit, match="0 units, 0 duplicate pairs and 1 links span"):
        folds.check(tmp_path / "good", unit, pairs, link + [spanning])
    with pytest.raises(SystemExit, match="0 units, 1 duplicate pairs and 0 links span"):
        folds.check(tmp_path / "good", unit, pairs + [("S1", lone)], link)       # a pair pinned by half
    with pytest.raises(SystemExit, match="each training recording once"):
        folds.check(written("short", lambda lists: [lists[0][1:], lists[1], lists[2]]), unit, pairs, link)
    twice = fe.read_ids(tmp_path / "good" / "exclude_of0.txt")[0]
    out = written("twice", lambda lists: [lists[0], lists[1] + [twice], lists[2]])
    for o in (out, retable(out, twice, 1)):                                     # whichever list the table names
        with pytest.raises(SystemExit, match="each training recording once"):
            folds.check(o, unit, pairs, link)
    out = written("double")
    with open(out / "folds.csv", "a", newline="") as f:
        csv.DictWriter(f, fieldnames=folds.COLUMNS).writerow(made["rows"][0])
    with pytest.raises(SystemExit, match="each training recording once"):
        folds.check(out, unit, pairs, link)
    with pytest.raises(SystemExit, match="each training recording once"):
        folds.check(tmp_path / "good", {**unit, "NEW": "recordist_99"}, pairs, link)
    for name, bad in (("pin", "S1"), ("held", fe.read_ids(tmp_path / "good" / "exclude_of1.txt")[0])):
        out = written(name)
        z = dict(np.load(out / "noise_of1" / "donors.npz"))
        ids = z["ids"].tolist() + ([bad] if bad not in z["ids"] else [])
        np.savez(out / "noise_of1" / "donors.npz", ids=np.array(ids), eligible=np.array([k == bad for k in ids]))
        with pytest.raises(SystemExit, match="eligible donor"):
            folds.check(out, unit, pairs, link)


def test_main_writes_checks_and_does_not_write_twice(made, tmp_path, monkeypatch):
    from model import noise_mix
    r = {**{k: made[k] for k in ("unit", "species", "cache", "pairs")}, "links": [], "chance": [], "units_marked": 46,
         "info": {"train_ids_sha": "sha", "settings": {"noise_mix": {"donors": "pool"}}}}
    seen = []
    monkeypatch.setattr(folds, "OUT", tmp_path / "out")
    monkeypatch.setattr(folds, "SUMMARY", tmp_path / "folds.json")
    monkeypatch.setattr(folds, "recipe", lambda leak=None: (seen.append(leak), r)[1])
    monkeypatch.setattr(noise_mix, "load_donors", lambda path: (pool_of(made), "sha", path))
    folds.main([])
    res = json.loads((tmp_path / "folds.json").read_text())
    assert folds.read_table(tmp_path / "out" / "folds.csv") == made["rows"] and seen == [None]
    assert res["recordings"] == len(made["unit"]) and res["unit_keys"] == 45 and res["duplicate_pairs"] == 4
    assert res["unit_keys_with_source_marks"] == 46 and res["units"] == 42 and len(res["noise_donors"]) == 3
    with pytest.raises(SystemExit, match="--force"):
        folds.main([])
    assert seen == [None]                                           # refused before the links file could change
    folds.main(["--force", "--refused-links"])
    assert seen[1] == (folds.LEAK, folds.SELECTION)
    lone = first_of(made["unit"], "recordist_30")
    bad = [{**x, "fold": (x["fold"] + 1) % 3} if x["recording_id"] == lone else x for x in made["rows"]]
    monkeypatch.setattr(folds, "table", lambda *a: bad)
    with pytest.raises(SystemExit, match="1 units, 0 duplicate pairs and 0 links span"):
        folds.main(["--force"])


# ---------- the recipe's units, pairs and links ----------

# recording -> (index part, song windows, species, unit, lossless, temperature)
R_INAT = {"IN1": ("train", 2, "a", "inat:pondlogin", 1, None), "IN2": ("train", 2, "b", "Ada Marsh", 1, None),
          "IN3": ("train", 2, "c", "inat:reedy", 0, None), "IN9": ("val", 1, "a", "inat:devonly", 1, None)}
R_XC = {"XA1": ("train", 2, "a", "xc:pondlogin", 1, None), "XA2": ("train", 2, "b", "xc:solo", 1, None)}
R_PERSON = {"XC1": "Ada Marsh", "XC5": "Ada Marsh", "XC2": "Ben Reed", "XC3": "Cy Dune", "XC4": "Val Sample",
            "ECO1": "Eli Stone", "ECO2": "Ben Reed", "ECO3": "Tess Sample"}
R_TRAIN = ["ECO1", "ECO2", "IN1", "IN2", "IN3", "XA1", "XA2", "XC1", "XC2", "XC3", "XC5"]
R_PAIRS = [("id", "fold1", "train", "XC3", "eco", "train", "ECO1"),
           ("content", "inat", "train", "IN3", "xc", "train", "XA2"),
           ("content_chance", "fold1", "train", "XC1", "inat", "train", "IN3"),
           ("content", "fold1", "val", "XC4", "fold1", "train", "XC1"),
           ("held_out_hit", "fold1", "train", "XC2", "eco", "train", "ECO2"),
           ("content", "inat_late", "train", "IN1", "xc", "train", "XA2"),
           ("content", "fold1", "train", "XC2", "xc_late", "train", "XA1"),
           ("content", "fold1", "train", "XC999", "eco", "train", "ECO1")]


def recipe_records():
    out = {}
    for k, (part, _, sp) in {**V3, **ECO}.items():
        out[k] = {"recording_id": k, "species": sp, "family": "F", "person": R_PERSON[k], "y": 20.0}
        if k in ECO:
            out[k]["eco_part"] = "train" if part == "train" else "test"
    return out


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("recipe")
    caches = {"v3": make_cache(root / "v3", V3, (5.0, 6.0), 0), "eco": make_cache(root / "eco", ECO, (5.0, 6.0), 1),
              "inat": extra_cache(root / "inat", R_INAT, 2), "xc": extra_cache(root / "xc", R_XC, 3)}
    info = {"cache": str(caches["v3"]), "eco_cache": str(caches["eco"]), "settings": {"task": "naming"},
            "extra_caches": {"inat": str(caches["inat"]), "xc": str(caches["xc"])},
            "train_ids_sha": fe.ids_sha(R_TRAIN), "units_linked": {"units": 1, "recordings": 1}}
    (root / "run.json").write_text(json.dumps(info))
    with open(root / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "cache_a", "split_a", "id_a", "cache_b", "split_b", "id_b", "crosses", "detail"])
        w.writerows([(*p, 0, "") for p in R_PAIRS])
    leak = {"linking": {folds.REFUSED: [{"a": "inat:reedy", "b": "train:ELI  STONE", "reason": "confirmed copy"}]}}
    (root / "leak.json").write_text(json.dumps(leak))
    with open(root / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "source", "rights_holder"])
        w.writerows([("IN3", "inaturalist", "reedy"), ("IN1", "xeno-canto", "reedy"), ("IN0", "inaturalist", "reedy"),
                     ("IN1", "inaturalist", "pondlogin")])
    return root


def recipe_of(root, **kw):
    return folds.recipe(root / "run.json", recipe_records(), root / "pairs.csv", root / "links.csv", **kw)


def test_the_recipe_gives_the_trainers_units_pairs_and_links(sources):
    with pytest.raises(SystemExit, match="--refused-links"):
        recipe_of(sources)
    r = recipe_of(sources, leak=(sources / "leak.json", sources / "selection.csv"))
    unit = r["unit"]
    assert sorted(unit) == R_TRAIN and r["species"]["IN3"] == "c" and r["cache"]["XA1"] == "xc"
    same = [{"XC1", "XC5", "IN2"}, {"XC2", "ECO2"}, {"IN1", "XA1"}, {"XC3"}, {"ECO1"}, {"IN3"}, {"XA2"}]
    assert sorted(map(sorted, same)) == sorted(sorted(k for k in unit if unit[k] == u) for u in set(unit.values()))
    assert r["units_marked"] == 8                                   # inat:pondlogin and xc:pondlogin are two there
    assert r["pairs"] == [("XC3", "ECO1"), ("IN3", "XA2")] and r["chance"] == [("XC1", "IN3")]
    assert r["links"] == [("IN3", "ECO1")]
    assert (sources / "links.csv").read_text().splitlines() == ["id_a,id_b,reason", "IN3,ECO1,confirmed copy"]
    again = recipe_of(sources)                                       # reads the file the first call wrote
    assert again["links"] == r["links"] and again["unit"] == unit
    rows = {x["recording_id"]: x for x in folds.table(unit, r["species"], r["cache"], r["pairs"], r["links"],
                                                      r["chance"])}
    for group in same + [{"XC3", "ECO1", "IN3", "XA2"}]:            # two duplicate pairs and the link
        assert len({rows[k]["unit"] for k in group}) == 1 and len({rows[k]["fold"] for k in group} - {folds.PIN}) <= 1
    assert len({x["unit"] for x in rows.values()}) == 4


def test_the_recipe_refuses_what_it_cannot_place(sources, tmp_path):
    info = json.loads((sources / "run.json").read_text())
    for name, change in (("ids", {"train_ids_sha": fe.ids_sha(R_TRAIN[1:])}),
                         ("linked", {"units_linked": {"units": 0, "recordings": 0}})):
        (tmp_path / f"{name}.json").write_text(json.dumps({**info, **change}))
        with pytest.raises(SystemExit, match="no longer give"):
            folds.recipe(tmp_path / f"{name}.json", recipe_records(), sources / "pairs.csv", sources / "links.csv")
    (tmp_path / "links.csv").write_text("id_a,id_b,reason\nIN3,XC4,x\n")
    with pytest.raises(SystemExit, match="outside the train list"):
        folds.recipe(sources / "run.json", recipe_records(), sources / "pairs.csv", tmp_path / "links.csv")
    for end in ("inat:nobody", "xc:reedy", "train:No Such Person"):
        leak = {"linking": {folds.REFUSED: [{"a": end, "b": "train:Eli Stone", "reason": "r"}]}}
        (tmp_path / "leak.json").write_text(json.dumps(leak))
        with pytest.raises(SystemExit, match="no training recording"):
            folds.recipe(sources / "run.json", recipe_records(), sources / "pairs.csv", tmp_path / "l.csv",
                         leak=(tmp_path / "leak.json", sources / "selection.csv"))
        assert not (tmp_path / "l.csv").exists()


# ---------- the scorer ----------

# recording -> (fold, unit); XC2 and XC3 are fold-1 train's only recordings of species b and c
TABLE = {"XC5": (0, "u0"), "BA1": (0, "u1"), "IN2": (0, "u2"), "XC1": (1, "u3"), "ECO1": (1, "u4"),
         "BA2": (1, "u5"), "ECO2": (2, "u6"), "IN1": (2, "u7"), "BA3": (2, "u8"),
         "XC2": (folds.PIN, "u2"), "XC3": (folds.PIN, "u9")}
SPECIES = {k: v[2] for src in (V3, ECO, INAT, BIO) for k, v in src.items()}


def table_rows(species=None, **change):
    rows = [{"recording_id": k, "fold": f, "unit": u, "species": {**SPECIES, **(species or {})}[k], "cache": "any",
             "chance_hit": int(k == "BA1")} for k, (f, u) in sorted({**TABLE, **change}.items())]
    return [r for r in rows if r["fold"] is not None]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A naming run on the synthetic caches of test_extra_caches, trained without fold 0."""
    root = tmp_path_factory.mktemp("oof")
    caches = {"v3": make_cache(root / "v3", V3, (5.0, 6.0), 0), "eco": make_cache(root / "eco", ECO, (5.0, 6.0), 1),
              "inat": extra_cache(root / "inat", INAT, 2), "bio": extra_cache(root / "bio", BIO, 3)}
    folds.write(table_rows(), root)
    more = ["--pass-batches", "2", "--no-val", "--exclude-ids", str(root / "exclude_of0.txt")]
    assert tf.main(argv(caches, root / "of0", more=more), records=records()) == "done"
    return root


def test_the_scorer_reads_exactly_the_held_out_fold(run):
    assert sorted(TABLE) == TRAIN_ALL
    got = score.score(run / "of0", 0, run / "folds.csv")
    assert got["ids"].tolist() == ["BA1", "IN2", "XC5"] and got["species"].tolist() == ["a", "b", "a"]
    assert got["unit"].tolist() == ["u1", "u2", "u0"] and int(got["fold"]) == 0
    assert got["species_list"].tolist() == ["a", "b", "c"] and got["train_count"].tolist() == [2, 2, 4]
    assert np.allclose(np.exp(got["log_prior"]), [0.25, 0.25, 0.5])
    assert got["unit_heard"].tolist() == [0, 1, 0] and got["pair_heard"].tolist() == [0, 1, 0]
    assert got["chance_hit"].tolist() == [1, 0, 0]
    assert got["pinned"].tolist() == ["XC2", "XC3"] and str(got["recipe_sha"]) == fe.ids_sha(TRAIN_ALL)
    net, _, view, _ = ss.load_net(run / "of0", "cpu")
    want = tf.predict(net, view, ["XC5", "BA1", "IN2"], torch.device("cpu"))
    for k, row in zip(got["ids"], got["logits"]):
        assert np.allclose(row, want[k]["logits"], atol=1e-6)
    assert got["logits"].shape == (3, 3) and not np.allclose(got["logits"][0], got["logits"][2], atol=1e-4)


def test_the_scorer_refuses_a_recording_the_run_trained_on(run, tmp_path, monkeypatch):
    read = []
    monkeypatch.setattr(tf, "predict", lambda *a, **kw: read.append(a))
    with pytest.raises(SystemExit, match="exclusion list of fold 1"):
        score.score(run / "of0", 1, run / "folds.csv")
    listed = (run / "exclude_of0.txt").read_bytes()
    for name, rows, match in (
            ("moved", table_rows(XC1=(0, "u3")), "trained on 1 recordings of fold 0"),
            ("kept", table_rows(XC5=(1, "u0")), "not every recording outside fold 0"),
            ("short", table_rows(BA3=(None, "u8")), "each training recording"),
            ("held", table_rows(XC4=(2, "u8")), "each training recording"),
            ("double", table_rows() + table_rows()[-2:-1], "each training recording"),
            ("species", table_rows(species={"XC1": "b"}), "do not give the run's prior")):
        folds.write(rows, tmp_path / name)
        with pytest.raises(SystemExit, match="exclusion list of fold 0" if name in ("moved", "kept") else match):
            score.score(run / "of0", 0, tmp_path / name / "folds.csv")
        (tmp_path / name / "exclude_of0.txt").write_bytes(listed)   # the run's own list beside the changed table
        with pytest.raises(SystemExit, match=match):
            score.score(run / "of0", 0, tmp_path / name / "folds.csv")
    assert not read


def test_the_scorer_refuses_a_run_that_did_not_finish(run, tmp_path):
    shutil.copytree(run / "of0", tmp_path / "early")
    ck = torch.load(tmp_path / "early" / "last.pt", map_location="cpu", weights_only=False)
    torch.save({**ck, "stage": 2}, tmp_path / "early" / "last.pt")
    with pytest.raises(SystemExit, match="did not finish"):
        score.score(tmp_path / "early", 0, run / "folds.csv")


def test_held_out_refusals():
    rows = table_rows()
    rest = [k for k, (f, _) in TABLE.items() if f != 0]
    assert score.held_out(rows, 0, rest) == ["BA1", "IN2", "XC5"]
    with pytest.raises(SystemExit, match="trained on 1 recordings"):
        score.held_out(rows, 0, rest + ["IN2"])
    with pytest.raises(SystemExit, match="not every recording outside"):
        score.held_out(rows, 0, rest[1:])
    with pytest.raises(SystemExit, match="no fold 5"):
        score.held_out(rows, 5, rest)


# ---------- the report ----------

NAMES = ["a", "b", "c"]
# fold -> (the run's training recordings per species, its log prior,
#          [(id, species, unit, correct, pair_heard, unit_heard, chance_hit)])
PARTS = {0: ([10, 30, 250], [0.0, 0.0, 0.0],
             [("A1", "a", "u1", 1, 0, 0, 0), ("A2", "a", "u1", 1, 0, 0, 1), ("B1", "b", "u1", 1, 0, 0, 0)]),
         1: ([25, 120, 250], [0.0, -1.0, 0.0],
             [("A3", "a", "u2", "prior", 0, 0, 0), ("A4", "a", "u2", 0, 0, 0, 0), ("B2", "b", "u4", 1, 0, 0, 1),
              ("B3", "b", "u4", 1, 0, 0, 0), ("B4", "b", "u4", 1, 0, 0, 0)]),
         2: ([10, 30, 60], [0.0, 0.0, 0.0],
             [("A5", "a", "u3", 0, 0, 1, 0), ("C1", "c", "u3", 1, 0, 1, 0), ("C2", "c", "u3", 0, 0, 1, 0),
              ("C3", "c", "u5", 1, 1, 1, 0)])}
PINNED = ["P1"]


def parts(**change):
    every = sorted([r[0] for _, _, rows in PARTS.values() for r in rows] + PINNED)
    out = []
    for fold, (count, prior, rows) in PARTS.items():
        logits = np.zeros((len(rows), 3), np.float32)
        for i, (_, s, _, ok, *_) in enumerate(rows):
            true = NAMES.index(s)
            if ok == "prior":                       # wrong on the logits alone, right under this fold's own prior
                logits[i, true], logits[i, 1] = 1.0, 1.5
            else:
                logits[i, true if ok else (true + 1) % 3] = 5.0
        out.append({"ids": np.array([r[0] for r in rows]), "species": np.array([r[1] for r in rows]),
                    "unit": np.array([r[2] for r in rows]), "fold": np.int64(fold), "logits": logits,
                    "log_prior": np.array(prior, np.float32), "species_list": np.array(NAMES),
                    "train_count": np.array(count), "pair_heard": np.array([r[4] for r in rows]),
                    "unit_heard": np.array([r[5] for r in rows]), "chance_hit": np.array([r[6] for r in rows]),
                    "pinned": np.array(PINNED), "recipe_sha": np.array(fe.ids_sha(every))})
    for fold, new in change.items():
        out[int(fold[1:])].update(new)
    return out


def test_report_arithmetic(monkeypatch):
    monkeypatch.setattr(report, "MIN_RECORDINGS", 4)
    monkeypatch.setattr(report, "MIN_UNITS", 2)
    got = report.read(report.load(parts()))
    assert got["recordings"] == {"read": 11, "pinned": 1, "left_out_unit_and_species_heard": 1, "chance_hit": 2,
                                 "of_pinned_units": 3}
    assert got["min_recordings"] == 4 and got["min_units"] == 2 and got["target"] == 0.85
    half = {"worst": 0.5, "p10": 0.5, "median": 0.5, "at_target": 0, "share_at_target": 0.0}
    most = {"worst": 0.75, "p10": 0.775, "median": 0.875, "at_target": 1, "share_at_target": 0.5}
    assert got["headline"] == {
        "all": {"recordings": 11, "units": 4, "species": 3, "top1": round(8 / 11, 3),
                "unit_top1": round((1 + 0.5 + 1 / 3 + 1) / 4, 3),
                "floor": {"species": 2,
                          "top1": {"worst": 0.6, "p10": 0.64, "median": 0.8, "at_target": 1, "share_at_target": 0.5},
                          "unit_top1": {"worst": 0.5, "p10": 0.55, "median": 0.75, "at_target": 1,
                                        "share_at_target": 0.5}}},
        "without_chance_hits": {"recordings": 9, "units": 4, "species": 3, "top1": 0.667, "unit_top1": 0.708,
                                "floor": {"species": 1, "top1": half, "unit_top1": half}},
        "without_pinned_units": {"recordings": 8, "units": 3, "species": 2, "top1": 0.875, "unit_top1": 0.833,
                                 "floor": {"species": 2, "top1": most, "unit_top1": most}}}
    assert got["folds"] == [{"fold": 0, "recordings": 3, "units": 1, "top1": 1.0, "unit_top1": 1.0},
                            {"fold": 1, "recordings": 5, "units": 2, "top1": 0.8, "unit_top1": 0.75},
                            {"fold": 2, "recordings": 3, "units": 1, "top1": 0.333, "unit_top1": 0.333}]
    assert got["per_species"] == [
        {"species": "c", "recordings": 2, "units": 1, "top1": 0.5, "unit_top1": 0.5, "train_recordings": 60.0,
         "floor": False},
        {"species": "a", "recordings": 5, "units": 3, "top1": 0.6, "unit_top1": 0.5, "train_recordings": 16.0,
         "floor": True},
        {"species": "b", "recordings": 4, "units": 2, "top1": 1.0, "unit_top1": 1.0, "train_recordings": 97.5,
         "floor": True}]
    assert got["by_train_recordings"] == [
        {"train_recordings": "under 20", "species": 1, "recordings": 3, "top1": 0.667, "species_top1": 0.667},
        {"train_recordings": "20 to 49", "species": 2, "recordings": 3, "top1": 0.667, "species_top1": 0.75},
        {"train_recordings": "50 to 99", "species": 1, "recordings": 2, "top1": 0.5, "species_top1": 0.5},
        {"train_recordings": "100 to 199", "species": 1, "recordings": 3, "top1": 1.0, "species_top1": 1.0}]


def test_the_floor_takes_species_with_enough_recordings_and_units():
    n = {"wide": (20, 3), "few_units": (20, 2), "few_recordings": (19, 3)}
    species = np.array([s for s, (recs, _) in n.items() for _ in range(recs)])
    unit = np.array([f"{s}{i % units}" for s, (recs, units) in n.items() for i in range(recs)])
    rows = report.species_rows(np.ones(len(species)), species, unit, np.full(len(species), 30))
    assert {r["species"]: (r["recordings"], r["units"], r["floor"]) for r in rows} == \
        {"wide": (20, 3, True), "few_units": (20, 2, False), "few_recordings": (19, 3, False)}


def test_the_floor_counts_a_species_exactly_at_the_target():
    assert report.floor([17 / 20, 0.849, 0.9]) == {"worst": 0.849, "p10": 0.849, "median": 0.85, "at_target": 2,
                                                   "share_at_target": 0.667}


def test_the_report_refuses_folds_that_do_not_cover_each_recording_once():
    p = parts()
    for bad, match in (([p[0], p[0], p[2]], "not folds 0 to 2"), (p[:2], "not folds 0 to 2"),
                       (parts(f1={"species_list": np.array(["a", "b", "x"])}), "differ"),
                       (parts(f2={"pinned": np.array(["P2"])}), "differ"),
                       (parts(f0={"ids": np.array(["A1", "A2", "A3"])}), "each training recording once"),
                       (parts(f0={"ids": np.array(["A1", "A2", "ZZ"])}), "each training recording once")):
        with pytest.raises(SystemExit, match=match):
            report.load(bad)
