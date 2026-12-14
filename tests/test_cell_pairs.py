"""Cell pairs in the trainer (train_flagship --cell-pairs, --cell-labels, --cell-w) and their label folders
(experiments/weather_labels/cell_labels.py), on small synthetic caches.

Off: the trainer builds plain batches, calls none of the cell code and writes none of its keys. On: the ordinary
draws, the train list, the prior, the bases, the pass length and the BatchNorm windows are the flag-off run's; a
pair row reaches the cell loss and no other term; no row of a held unit is read. The last test repeats the setup
checks on the real caches and skips without them."""
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "experiments" / "weather_labels"))
import cell_labels as cl  # noqa: E402
import cell_read as cr  # noqa: E402
from model import finetune_eco as fe  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import score_split as ss  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_extra_caches import V3, argv, extra_cache, loaders, records, write_records  # noqa: E402
from test_finetune_eco import make_cache  # noqa: E402

# recording -> (index part, song windows, species, unit, lossless, wx temperature, wxl temperature)
INAT = {"S01": ("train", 3, "a", "u1", 1, 18.0, 20.1), "S02": ("train", 2, "a", "u1", 0, None, 24.1),
        "S03": ("train", 5, "a", "u1", 0, None, 27.1),                                  # one row in the train list
        "S04": ("train", 2, "b", "u2", 1, 15.0, 17.1), "S05": ("train", 3, "b", "u2", 1, 19.0, 21.1),   # all in it
        "S06": ("train", 2, "a", "u3", 0, None, 12.0), "S07": ("train", 6, "a", "u3", 0, None, 15.0),
        "S08": ("train", 2, "b", "u4", 0, None, 20.0), "S09": ("train", 3, "b", "u4", 0, None, 23.0),
        "S10": ("train", 2, "b", "u4", 0, None, 26.0),
        "S11": ("train", 2, "c", "u4", 0, None, 10.0), "S12": ("train", 2, "c", "u4", 0, None, 14.0),
        "S13": ("train", 2, "c", "u5", 0, None, 20.0), "S14": ("train", 2, "c", "u5", 0, None, 21.0),   # 1 degC
        "S15": ("train", 2, "a", "u6", 0, None, 22.0),                                  # one row
        "S16": ("train", 2, "b", "u7", 0, None, 16.0), "S17": ("train", 2, "b", "u7", 0, None, 19.5),
        "S18": ("train", 2, "c", "u8", 0, None, 25.0), "S19": ("train", 2, "c", "u8", 0, None, 30.0),
        "S20": ("val", 2, "a", "ud", 0, None, None),                                    # a dev row
        "S21": ("train", 2, "a", "u3", 0, None, None)}                                  # no label in either file
XC = {"X01": ("train", 3, "a", "u9", 1, 20.0, 22.1), "X02": ("train", 2, "a", "u9", 0, None, 26.0),
      "X03": ("train", 2, "c", "u9", 1, None, None)}
ROWS = {**INAT, **XC}
TRAIN = ["S01", "S04", "S05", "X01", "XC1", "XC2", "XC3", "XC5"]
CELLS = {("u1", "a"): ["S01", "S02", "S03"], ("u3", "a"): ["S06", "S07"], ("u4", "b"): ["S08", "S09", "S10"],
         ("u4", "c"): ["S11", "S12"], ("u7", "b"): ["S16", "S17"], ("u8", "c"): ["S18", "S19"],
         ("u9", "a"): ["X01", "X02"]}
FREE = {"u3", "u4", "u7", "u8"}
NEVER = {"S04", "S05", "S13", "S14", "S15", "S20", "S21", "X03"}
SP = {"a": 0, "b": 1, "c": 2}
NEW_KEYS = {"cell_pairs", "cell_w", "cell_rule", "cell_labels_sha", "cell_labels", "cell_counts"}


@pytest.fixture(scope="module")
def st(tmp_path_factory):
    root = tmp_path_factory.mktemp("cells")
    v3 = make_cache(root / "v3", V3, (5.0, 6.0), 0)
    for seed, (name, rows) in enumerate((("inat", INAT), ("xc", XC)), 2):
        extra_cache(root / "expand" / name / "wx", {k: v[:6] for k, v in rows.items()}, seed)
        (root / "expand" / name / "wxl").mkdir()
        write_records(root / "expand" / name / "wxl", {k: (*v[:5], v[6]) for k, v in rows.items()})
    built = cl.build(root / "expand", root / "cells")
    return {"root": root, "v3": v3, "expand": root / "expand", "cells": root / "cells", "built": built,
            "halves": cl.halves(cl.station_rows(root / "expand"))}


def args(st, out, more=(), task="both"):
    c = {"v3": st["v3"], "inat": st["expand"] / "inat" / "wx", "xc": st["expand"] / "xc" / "wx"}
    return argv(c, out, task=task, eco=False, extras=("inat", "xc"), more=more)


def folder(st, held, name):
    return st["expand"] / name / "wxl" if held is None else st["cells"] / f"held_{held}" / name


def flags(st, held="a", w="0.25", n="1"):
    """The three options; held: "a", "b", or None for wxl's own files (no unit held)."""
    return ["--cell-pairs", n, "--cell-w", w, "--cell-labels", f"inat={folder(st, held, 'inat')}",
            "--cell-labels", f"xc={folder(st, held, 'xc')}"]


def kept(held=()):
    return [v for (unit, _), v in sorted(CELLS.items()) if unit not in held]


def owners(view, batch):
    for rows, *_ in batch:
        assert len({view.row_rec[r] for r in rows}) == 1
    return [view.row_rec[item[0][0]] for item in batch]


def labels(st, held):
    out = {}
    for name in ("inat", "xc"):
        out.update({k: r["y"] for k, r in fe.extra_records(folder(st, held, name), name).items()
                    if np.isfinite(r["y"])})
    return out


# ---------- the split and the label folders ----------

def test_the_split_deals_the_free_units_into_two_disjoint_halves(st):
    rows = cl.station_rows(st["expand"])
    assert {k: sorted(r["recording_id"] for r in v) for k, v in cl.in_cells(rows).items()} == CELLS
    assert len(cl.cells(rows)) == len(CELLS) + 1                # u2's cell: every row has a wx temperature
    a, b = st["halves"]["A"], st["halves"]["B"]
    assert a and b and not a & b and a | b == FREE
    assert not (a | b) & {r["unit"] for r in rows if r["r15"]}  # no held unit has a row the base run draws
    assert sorted(len(h) for h in (a, b)) == [2, 2] and cl.halves(rows) == st["halves"]
    built = st["built"]
    assert built["in"] == {"cells": 7, "rows": 16, "units": 6, "species": 3, "lossless_rows": 2,
                           "rows_by_cache": {"inat": 14, "xc": 2}}
    assert built["cells_by_kind"] == {"wx only": 1, "wxl only": 5, "mixed": 2}
    assert built["units"] == {"free": 4, "with_a_wx_row": 2, "cells_of_units_with_a_wx_row": 2}
    for h, units in st["halves"].items():
        n = {"cells": sum(u in units for u, _ in CELLS), "rows": sum(len(v) for (u, _), v in CELLS.items()
                                                                     if u in units), "units": len(units)}
        assert built["halves"][h]["held"] == n
        assert built["halves"][h]["train"] == {"cells": 7 - n["cells"], "rows": 16 - n["rows"], "units": 6 - len(units)}


def test_a_label_folder_is_the_wxl_file_with_the_held_units_blank(st):
    for h, units in st["halves"].items():
        for name in ("inat", "xc"):
            src = st["expand"] / name / "wxl" / "records.csv"
            got = st["cells"] / f"held_{h.lower()}" / name / "records.csv"
            assert st["built"]["halves"][h]["sha256"][name] == hashlib.sha256(got.read_bytes()).hexdigest()
            a, b = (list(csv.DictReader(open(p, newline=""))) for p in (src, got))
            assert len(a) == len(b)
            for x, y in zip(a, b):
                assert y == (dict(x, temperature_c="") if x["unit"] in units else x)
            assert all(not r["temperature_c"] for r in b if r["unit"] in units)
            if not any(r["unit"] in units for r in a):
                assert got.read_bytes() == src.read_bytes()


def test_build_repeats_itself_and_refuses_to_replace_other_bytes(st, tmp_path):
    out = tmp_path / "cells"
    assert cl.build(st["expand"], out) == st["built"] == cl.build(st["expand"], out)
    path = out / "held_a" / "inat" / "records.csv"
    path.write_bytes(path.read_bytes().replace(b"24.1", b"24.6"))             # a row of no held unit
    with pytest.raises(SystemExit, match="holds other bytes"):
        cl.build(st["expand"], out)


# ---------- flag off ----------

def test_flag_off_builds_plain_batches_and_calls_no_cell_code(st, tmp_path, monkeypatch):
    def never(*a, **kw):
        raise AssertionError("cell code ran without the flag")

    for name in ("CellBatches", "cell_loss", "cell_table"):
        monkeypatch.setattr(tf, name, never)
    got, info = loaders(args(st, tmp_path / "l", more=["--pass-batches", "30"]))
    assert not NEW_KEYS & (set(info) | set(info["settings"]) | set(info["fingerprints"]))
    species = {k: ({**records(), **got[1][0].cache.extra_records})[k]["species"] for k in TRAIN}
    for stage, (ds, sampler) in got.items():
        assert type(sampler) is fl.GroupBatches and sampler.recs == TRAIN
        plain = fl.GroupBatches(ds.cache.rec_rows, TRAIN, species, 30, 2, "tempered" if stage == 1 else "recording",
                                0, stage, 0)
        assert list(sampler) == list(plain) and all(len(b) == 2 for b in sampler)
    run = args(st, tmp_path / "r", more=["--pass-batches", "2", "--no-val"])
    assert tf.main(run, records=records()) == "done"
    hist = [json.loads(x) for x in (tmp_path / "r" / "history.jsonl").read_text().splitlines()]
    assert [set(h) & {"cell_l1", "thermal", "temp_l1", "temp_true_l1"} for h in hist] == \
        [set(), {"temp_l1"}, {"temp_l1", "temp_true_l1"}]


# ---------- flag on against flag off: setup and ordinary draws ----------

def test_flag_on_changes_no_ordinary_draw_and_nothing_of_the_setup(st, tmp_path):
    off, info_off = loaders(args(st, tmp_path / "off", more=["--pass-batches", "60"]))
    on, info_on = loaders(args(st, tmp_path / "on", more=["--pass-batches", "60", *flags(st)]))
    for stage in (1, 2, 3):
        a, b = list(off[stage][1]), list(on[stage][1])
        assert len(a) == len(b) == 60 and on[stage][1].recs == off[stage][1].recs == TRAIN
        assert [x[:2] for x in b] == a                          # rows, augmentation seed and index, item for item
        assert {len(x) for x in b} == {2 if stage == 1 else 4}
        assert type(on[stage][1]) is (fl.GroupBatches if stage == 1 else tf.CellBatches)
    for k in ("prior", "species", "train_recordings", "train_windows", "train_ids_sha", "left_out", "extra_counts"):
        assert info_on[k] == info_off[k], k
    assert info_on["train_ids_sha"] == fe.ids_sha(TRAIN)
    fp_on, fp_off = info_on["fingerprints"], info_off["fingerprints"]
    assert {k: v for k, v in fp_on.items() if k != "cell_labels_sha"} == fp_off     # labels_sha among them
    s_on, s_off = info_on["settings"], info_off["settings"]
    assert {k: v for k, v in s_on.items() if k not in NEW_KEYS} == s_off
    assert (s_on["cell_pairs"], s_on["cell_w"], s_on["cell_rule"]) == (1, 0.25, {"rows": 2, "span": 2.0})
    held = st["halves"]["A"]
    n_rows = sum(len(c) for c in kept(held))
    assert info_on["cell_counts"] == {"cells": len(kept(held)), "recordings": n_rows, "persons": 6 - len(held),
                                      "in_train_list": 2}
    _, free_on = loaders(args(st, tmp_path / "n1", more=flags(st)))
    _, free_off = loaders(args(st, tmp_path / "n0"))
    assert free_on["train_windows"] == 25                       # the pair-only rows add no window
    assert free_on["settings"]["pass_batches"] == free_off["settings"]["pass_batches"] == math.ceil(25 / (fl.W * 2))


# ---------- the pair items ----------

@pytest.mark.parametrize("held", [None, "a", "b"])
def test_a_pair_is_two_recordings_of_one_kept_cell(st, tmp_path, held):
    units = set() if held is None else st["halves"][held.upper()]
    got, _ = loaders(args(st, tmp_path / "r", more=["--pass-batches", "700", *flags(st, held)]))
    y = labels(st, held)
    want = kept(units)
    for stage in (2, 3):
        ds, sampler = got[stage]
        view = ds.cache
        assert [[k for k, _ in c] for c in sampler.cells] == want
        order = sorted(k for c in want for k in c)
        assert all(i == len(TRAIN) + order.index(k) for c in sampler.cells for k, i in c)
        seen = {}
        for n, batch in enumerate(sampler):
            (a, b), (ia, ib) = owners(view, batch)[2:], [item[3] for item in batch[2:]]
            assert a != b and sorted([a, b]) in [sorted(p) for c in want for p in _pairs(c)]
            assert (ia, ib) == tuple(len(TRAIN) + order.index(k) for k in (a, b))
            assert all(k in y and view.part[k] == "train" and ROWS[k][3] not in units for k in (a, b))
            for k, item in zip((a, b), batch[2:]):                # an ordinary item: one group of the recording
                assert set(item[0]) <= set(view.rec_rows[k]) and len(item[0]) == min(len(view.rec_rows[k]), fl.W)
                assert item[2] is True and len(item) == 4
            seen[frozenset((a, b))] = seen.get(frozenset((a, b)), 0) + 1
            if n < 5:
                assert [int(ds[item][6]) for item in batch[2:]] == [ia, ib]     # the dataset hands the index on
        drawn = {k for p in seen for k in p}
        assert drawn == set(order) and not drawn & NEVER
        per_cell = [sum(n for p, n in seen.items() if p <= set(c)) for c in want]
        assert sum(per_cell) == 700 and min(per_cell) > 0.6 * 700 / len(want)   # a cell uniformly
        assert {p for p in seen} == {frozenset(p) for c in want for p in _pairs(c)}     # every pair of a cell


def _pairs(cell):
    return [(a, b) for i, a in enumerate(cell) for b in cell[i + 1:]]


def test_the_pair_stream_is_seeded_and_apart_from_the_ordinary_one(st, tmp_path):
    got, _ = loaders(args(st, tmp_path / "r", more=["--pass-batches", "30", *flags(st, None)]))
    s = got[2][1]
    species = {k: "a" for k in TRAIN}

    def make(seed=0, stage=2, pas=0, groups=2, start=0, n=1):
        return list(tf.CellBatches(s.rec_rows, TRAIN, species, 30, groups, "recording", seed, stage, pas, start=start,
                                   cells=s.cells, n_pairs=n))

    base = make()
    assert base == list(s) == make()
    tail = lambda batches, g=2: [b[g:] for b in batches]  # noqa: E731
    assert tail(make(groups=3), 3) == tail(base)                # the ordinary draws do not move the pairs
    for other in (make(seed=1), make(stage=3), make(pas=1)):
        assert tail(other) != tail(base)
    assert make(start=11) == base[11:]                          # a resumed pass draws the pairs it would have drawn
    two = make(n=2)
    assert [b[:2] for b in two] == [b[:2] for b in base] and {len(b) for b in two} == {6}
    assert [b[2:4] for b in two] != [b[4:6] for b in two]
    plain = list(fl.GroupBatches(s.rec_rows, TRAIN, species, 30, 2, "recording", 0, 2, 0))
    assert [b[:2] for b in base] == plain
    rng, want = np.random.default_rng((0, 2, 0, 2)), []         # the stream's key, replayed by hand
    for _ in base:
        cell, pair = s.cells[int(rng.integers(0, len(s.cells)))], []
        for j in rng.choice(len(cell), 2, replace=False):
            k, i = cell[j]
            pair.append((tuple(fl.group_rows(s.rec_rows[k], rng)), int(rng.integers(0, 2 ** 62)), True, i))
        want.append(pair)
    assert tail(base) == want


def test_an_excluded_recording_forms_no_pair(st, tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("S02\nS06\n")
    got, info = loaders(args(st, tmp_path / "r", more=["--exclude-ids", str(ids), "--pass-batches", "5",
                                                       *flags(st, None)]))
    cells = [[k for k, _ in c] for c in got[2][1].cells]
    assert cells == [["S01", "S03"]] + [c for c in kept() if c[0] not in ("S01", "S06")]
    assert info["cell_counts"]["cells"] == len(CELLS) - 1


def test_cells_form_on_the_linked_person(st, tmp_path):
    rec = records()
    rec["XC1"]["person"] = rec["XC5"]["person"] = "Balthasar Oré"
    rows = {"L1": ("train", 2, "a", "balthasarore", 1, 18.0, 20.1),
            "L2": ("train", 2, "a", "Balthasar Ore", 0, None, 25.0),
            "L3": ("train", 2, "b", "w", 0, None, 11.0), "L4": ("train", 2, "b", "w", 0, None, 17.0)}
    wx = extra_cache(tmp_path / "wx", {k: v[:6] for k, v in rows.items()}, 7)
    (tmp_path / "wxl").mkdir()
    write_records(tmp_path / "wxl", {k: (*v[:5], v[6]) for k, v in rows.items()})
    run = argv({"v3": st["v3"], "bio": wx}, tmp_path / "r", task="both", eco=False, extras=("bio",),
               more=["--cell-pairs", "1", "--cell-w", "0.25", "--cell-labels", f"bio={tmp_path / 'wxl'}"])
    got, info = loaders(run, rec)
    assert info["units_linked"] == {"units": 2, "recordings": 2}
    assert [[k for k, _ in c] for c in got[2][1].cells] == [["L1", "L2"], ["L3", "L4"]]     # two units, one person
    assert info["cell_counts"] == {"cells": 2, "recordings": 4, "persons": 2, "in_train_list": 1}


# ---------- the loss ----------

def net():
    torch.manual_seed(0)
    m = fl.Flagship([0, 0, 1], [21.0, 17.0, 27.0], [0.5, 0.25, 0.25], pretrained=None)
    with torch.no_grad():
        m.Boff.normal_()
        m.Bfam.normal_()
    return m


def test_cell_loss_by_hand():
    m = net()
    r = torch.randn(4, m.r.out_features, requires_grad=True)
    sp = torch.tensor([0, 0, 2, 2])
    adj = (m.slope()[sp] * r).sum(1).detach()
    y = torch.tensor([20.0, 14.0, 9.0, 12.0])
    want = (((adj[0] - adj[1]) - 6.0).abs() + ((adj[2] - adj[3]) + 3.0).abs()) / 2
    got = tf.cell_loss(m, {"r": r}, sp, y)
    assert torch.isclose(got, want) and float(want) > 0.5
    t = m.temperature(torch.nn.functional.one_hot(sp, 3).float(), r).detach()
    assert torch.allclose(t[0::2] - t[1::2], adj[0::2] - adj[1::2], atol=1e-5)  # the gap of true-species readings
    assert tf.cell_loss(m, {"r": r}, sp, adj + torch.tensor([5.0, 5.0, -7.0, -7.0])).item() < 1e-5   # gaps match
    assert torch.isclose(tf.cell_loss(m, {"r": r}, sp, y + torch.tensor([3.0, 3.0, -8.0, -8.0])), want)
    flipped = (((adj[0] - adj[1]) + 6.0).abs() + ((adj[2] - adj[3]) - 3.0).abs()) / 2
    assert torch.isclose(tf.cell_loss(m, {"r": r}, sp, y[[1, 0, 3, 2]]), flipped) and not torch.isclose(flipped, want)
    got.backward()
    assert m.A.grad is None and m.clf.weight.grad is None and m.r.weight.grad is None
    assert m.Boff.grad[1].abs().sum() == 0 and all(m.Boff.grad[i].abs().sum() > 0 for i in (0, 2))
    assert r.grad.abs().sum() > 0
    with torch.no_grad():
        m.A += 4.0
    assert torch.isclose(tf.cell_loss(m, {"r": r}, sp, y), want)                # a species base moves nothing


@pytest.fixture(scope="module")
def trained(st):
    """Two whole runs with the val read, the pairs off and on (half A held), and what each one called and read."""
    names = ("stage_loss", "cell_loss", "thermal_loss", "bn_groups", "DataLoader")
    real, real_raw = {n: getattr(tf, n) for n in names}, fl.Cache.raw_group
    out = {}
    for name, more in (("off", []), ("on", flags(st))):
        seen = {"stage": [], "cell": [], "thermal": [], "bn": [], "batches": [], "read": set(), "view": None}

        def stage_loss(model, o, stage, y, sp, *a, seen=seen, **kw):
            loss, parts = real["stage_loss"](model, o, stage, y, sp, *a, **kw)
            seen["stage"].append((stage, y.tolist(), sp.tolist(), {k: len(v) for k, v in o.items()}, loss.item()))
            return loss, parts

        def cell_loss(model, o, sp, y, seen=seen):
            value = real["cell_loss"](model, o, sp, y)
            seen["cell"].append((sp.tolist(), y.tolist(), value.item()))
            return value

        def thermal_loss(*a, seen=seen, **kw):
            seen["thermal"].append(1)
            return real["thermal_loss"](*a, **kw)

        def bn_groups(cache, recs, *a, seen=seen, **kw):
            groups = real["bn_groups"](cache, recs, *a, **kw)
            seen["bn"].append((list(recs), [list(g) for g in groups]))
            return groups

        def loader(ds, batch_sampler=None, seen=seen, **kw):
            seen["view"] = ds.cache
            seen["batches"].append((batch_sampler.key[1], list(batch_sampler)))
            return real["DataLoader"](ds, batch_sampler=batch_sampler, **kw)

        def raw(self, rows, seen=seen):
            seen["read"].update(self.row_rec[r] for r in rows)
            return real_raw(self, rows)

        for n, f in zip(names, (stage_loss, cell_loss, thermal_loss, bn_groups, loader)):
            setattr(tf, n, f)
        fl.Cache.raw_group = raw
        try:
            run = st["root"] / f"run_{name}"
            assert tf.main(args(st, run, more=["--pass-batches", "4", "--temp-w", "0.5", *more]),
                           records=records()) == "done"
        finally:
            for n in names:
                setattr(tf, n, real[n])
            fl.Cache.raw_group = real_raw
        seen["run"] = run
        seen["history"] = [json.loads(x) for x in (run / "history.jsonl").read_text().splitlines()]
        out[name] = seen
    return out


def test_pair_rows_reach_the_cell_loss_and_no_other_term(st, trained):
    t = trained["on"]
    view, y_pair = t["view"], labels(st, "a")
    y_own = {**{k: v["y"] for k, v in records().items()}, **{k: v[5] for k, v in ROWS.items() if v[5] is not None}}
    species = {**{k: v[2] for k, v in V3.items()}, **{k: v[2] for k, v in ROWS.items()}}
    steps = [(stage, batch) for stage, batches in t["batches"] for batch in batches]
    assert len(steps) == len(t["stage"]) == 12 and len(t["cell"]) == 8 and not t["thermal"]
    cell, total = iter(t["cell"]), {1: [], 2: [], 3: []}
    for (stage, batch), (s_stage, y, sp, n, loss) in zip(steps, t["stage"]):
        recs = owners(view, batch)
        assert s_stage == stage and set(n.values()) == {2}      # the stage loss sees the ordinary groups alone
        assert y == pytest.approx([y_own[k] for k in recs[:2]]) and sp == [SP[species[k]] for k in recs[:2]]
        assert set(recs[:2]) <= set(TRAIN) and len(recs) == (2 if stage == 1 else 4)
        if stage > 1:
            c_sp, c_y, value = next(cell)
            assert c_y == pytest.approx([y_pair[k] for k in recs[2:]]) and np.isfinite(c_y).all()
            assert c_sp == [SP[species[k]] for k in recs[2:]] and c_sp[0] == c_sp[1]
            loss += 0.25 * 0.5 * value                          # --cell-w x --temp-w x the term
            total[stage].append(value)
        total.setdefault(("loss", stage), []).append(loss)
    for h in t["history"]:
        stage = h["stage"]
        assert h["loss"] == pytest.approx(np.mean(total[("loss", stage)]), rel=1e-5) and h["batches"] == 4
        assert "thermal" not in h and ("cell_l1" in h) == (stage > 1)
        if stage > 1:
            assert h["cell_l1"] == pytest.approx(np.mean(total[stage]), rel=1e-5) and h["cell_l1"] > 0.1
    off = trained["off"]
    assert [x[:4] for x in off["stage"]] == [x[:4] for x in t["stage"]]     # the same ordinary rows and labels
    assert not off["cell"] and all("cell_l1" not in h for h in off["history"])
    assert off["stage"][:4] == t["stage"][:4]                   # stage 1 draws no pair: the same losses, bit for bit
    assert [h["loss"] for h in off["history"]][0] == [h["loss"] for h in t["history"]][0]


def test_bases_prior_and_batchnorm_windows_are_the_flag_off_runs(trained):
    on, off = trained["on"], trained["off"]
    a, b = (torch.load(t["run"] / "last.pt", weights_only=False) for t in (on, off))
    for k in ("A0", "log_prior", "fam"):
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["model"]["A0"].tolist() == pytest.approx(a["info"]["species"]["base"])
    assert a["info"]["species"] == b["info"]["species"] and a["info"]["prior"] == b["info"]["prior"]
    assert not torch.equal(a["model"]["r.weight"], b["model"]["r.weight"])  # the term trains
    assert on["bn"] == off["bn"] and len(on["bn"]) == 3
    view = on["view"]
    for recs, groups in on["bn"]:
        assert recs == TRAIN and {view.row_rec[r] for g in groups for r in g} <= set(TRAIN)


def test_no_row_of_a_held_unit_is_read_in_any_term(st, trained, tmp_path):
    held = {k for k, v in ROWS.items() if v[3] in st["halves"]["A"]}
    other = {k for k, v in ROWS.items() if v[3] in st["halves"]["B"] and k not in NEVER}
    assert held and other and len(held - NEVER) >= 4
    read = trained["on"]["read"]
    assert not read & held and not read & NEVER - {"S04", "S05"} and read <= set(ROWS) | set(V3)
    assert trained["off"]["read"] <= set(TRAIN) | {"XC4"}
    for half, absent, present in (("a", held, other), ("b", other, held - NEVER)):
        got, _ = loaders(args(st, tmp_path / half, more=["--pass-batches", "300", *flags(st, half)]))
        for stage, (ds, sampler) in got.items():
            drawn = {k for batch in sampler for k in owners(ds.cache, batch)}
            assert not drawn & absent and (stage == 1 or present <= drawn)


def test_load_net_gives_a_flag_on_run_the_flag_off_train_list(st, trained, monkeypatch):
    seen = set()
    real = fl.Cache.raw_group
    monkeypatch.setattr(fl.Cache, "raw_group", lambda self, rows: (seen.update(self.row_rec[r] for r in rows),
                                                                    real(self, rows))[1])
    _, info, _, train = ss.load_net(trained["on"]["run"], "cpu")
    assert train == TRAIN == ss.load_net(trained["off"]["run"], "cpu")[3]
    assert seen and seen <= set(TRAIN)                          # BatchNorm windows: no pair-only row
    assert info["settings"]["cell_w"] == 0.25


# ---------- resume ----------

def test_a_run_resumed_at_a_pass_end_repeats_an_uninterrupted_one(st, tmp_path):
    common = ["--pass-batches", "3", "--ckpt-every", "2", "--no-val", *flags(st)]
    assert tf.main(args(st, tmp_path / "a", more=common), records=records()) == "done"
    assert tf.main(args(st, tmp_path / "b", more=common + ["--stop-after", "4"]), records=records()) == "stopped"
    ck = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    assert (ck["state"]["stage"], ck["state"]["pass"], ck["state"]["batch"]) == (2, 0, 0)
    assert tf.main(args(st, tmp_path / "b", more=common + ["--resume"]), records=records()) == "done"
    a, b = (torch.load(tmp_path / x / "last.pt", weights_only=False) for x in "ab")
    for k in ("model", "ema"):
        for n in a[k]:
            assert torch.equal(a[k][n], b[k][n]), (k, n)
    ha, hb = ([{k: v for k, v in json.loads(x).items() if k != "ms_per_window"}
               for x in (tmp_path / d / "history.jsonl").read_text().splitlines()] for d in "ab")
    assert ha == hb and all("cell_l1" in h for h in ha[1:])


def test_a_run_resumed_inside_a_pass_draws_the_pairs_it_would_have_drawn(st, tmp_path, monkeypatch):
    seen = {"cell": [], "stage": [], "batches": []}
    real_cell, real_stage, real_loader = tf.cell_loss, tf.stage_loss, tf.DataLoader

    def cell_loss(model, o, sp, y):
        seen["cell"].append((sp.tolist(), y.tolist()))
        return real_cell(model, o, sp, y)

    def stage_loss(model, o, stage, y, sp, *a, **kw):
        seen["stage"].append((stage, y.tolist(), sp.tolist()))
        return real_stage(model, o, stage, y, sp, *a, **kw)

    def loader(ds, batch_sampler=None, **kw):
        seen["batches"].append((batch_sampler.key[1], batch_sampler.start, list(batch_sampler)))
        return real_loader(ds, batch_sampler=batch_sampler, **kw)

    for name, f in (("cell_loss", cell_loss), ("stage_loss", stage_loss), ("DataLoader", loader)):
        monkeypatch.setattr(tf, name, f)
    common = ["--pass-batches", "3", "--ckpt-every", "1", "--no-val", *flags(st)]
    assert tf.main(args(st, tmp_path / "a", more=common), records=records()) == "done"
    whole = {k: list(v) for k, v in seen.items()}
    assert tf.main(args(st, tmp_path / "b", more=common + ["--stop-after", "5"]), records=records()) == "stopped"
    ck = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    assert (ck["state"]["stage"], ck["state"]["pass"], ck["state"]["batch"]) == (2, 0, 2)
    assert ck["state"]["acc"]["groups"] == 4 and ck["state"]["acc"]["sums"]["cell_l1"] > 0     # the ordinary groups
    done = whole["batches"][1][2][:2]
    assert ck["state"]["acc"]["windows"] == sum(len(rows) for batch in done for rows, *_ in batch[:2])
    for v in seen.values():
        v.clear()
    assert tf.main(args(st, tmp_path / "b", more=common + ["--resume"]), records=records()) == "done"
    assert [(stage, start) for stage, start, _ in seen["batches"]] == [(2, 2), (3, 0)]
    assert seen["batches"][0][2] == whole["batches"][1][2][2:] and len(seen["batches"][0][2]) == 1
    assert seen["batches"][1][2] == whole["batches"][2][2]
    assert seen["cell"] == whole["cell"][2:] and seen["stage"] == whole["stage"][5:]    # the same rows and labels
    hist = [json.loads(x) for x in (tmp_path / "b" / "history.jsonl").read_text().splitlines()]
    assert [(h["stage"], h["batches"]) for h in hist] == [(1, 3), (2, 3), (3, 3)]


def test_resume_refuses_a_changed_label_file_or_weight(st, tmp_path):
    for name in ("inat", "xc"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "records.csv").write_bytes((folder(st, "a", name) / "records.csv").read_bytes())
    opts = ["--cell-pairs", "1", "--cell-labels", f"inat={tmp_path / 'inat'}", "--cell-labels", f"xc={tmp_path / 'xc'}"]
    common = ["--pass-batches", "2", "--ckpt-every", "1", "--no-val", *opts]
    run = args(st, tmp_path / "r", more=common + ["--cell-w", "0.25"])
    assert tf.main(run + ["--stop-after", "3"], records=records()) == "stopped"
    with pytest.raises(SystemExit, match="settings changed"):
        tf.main(args(st, tmp_path / "r", more=common + ["--cell-w", "0.5", "--resume"]), records=records())
    path = tmp_path / "inat" / "records.csv"
    path.write_bytes(path.read_bytes().replace(b"24.1", b"24.6"))
    with pytest.raises(SystemExit, match="cell_labels_sha changed"):
        tf.main(run + ["--resume"], records=records())


# ---------- refusals ----------

def test_option_refusals(st, tmp_path, capsys):
    inat, xc = (f"{name}={folder(st, 'a', name)}" for name in ("inat", "xc"))
    for more, match in (
            (["--cell-pairs", "1"], "go together"),
            (["--cell-pairs", "1", "--cell-labels", inat], "go together"),                  # no weight
            (["--cell-pairs", "1", "--cell-w", "0.25"], "go together"),
            (["--cell-labels", inat, "--cell-w", "0.25"], "go together"),
            (["--cell-w", "0.25"], "go together"),
            (["--cell-pairs", "-1", "--cell-labels", inat, "--cell-w", "0.25"], "go together"),
            (["--cell-pairs", "1", "--cell-labels", inat, "--cell-w", "-1"], "go together"),
            (["--cell-pairs", "1", "--cell-labels", "inat", "--cell-w", "0.25"], "NAME=DIR"),
            ([*flags(st), "--pairs", "1"], "no twins"),
            ([*flags(st), "--process-p", "0.5"], "no twins"),
            (["--cell-pairs", "1", "--cell-w", "0.25", "--cell-labels", inat, "--cell-labels", inat], "each once"),
            (["--cell-pairs", "1", "--cell-w", "0.25", "--cell-labels", inat.replace("inat=", "bio=")], "each once")):
        with pytest.raises(SystemExit):
            tf.main(args(st, tmp_path / "r", more=more), records=records())
        assert match in capsys.readouterr().err, more
    with pytest.raises(SystemExit):
        tf.main(args(st, tmp_path / "r", more=flags(st), task="naming"), records=records())
    assert "naming run" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


def test_label_rows_must_be_the_runs_own_train_rows(st, tmp_path):
    cols = ["recording_id", "species", "unit", "part", "source", "lossless", "temperature_c"]
    rows = {k: (*v[:5], v[6]) for k, v in INAT.items()}
    for n, (match, change) in enumerate((
            ("S20 is no train row", {"S20": {"temperature_c": "20.0"}}),                    # a labelled dev row
            ("S02 is no train row", {"S02": {"species": "b"}}),
            ("S02 is no train row", {"S02": {"unit": "u3"}}),
            ("S99 is no train row", {"S02": {"recording_id": "S99"}}),
            ("S02 is no train row", {"S02": {"part": "dev"}}),
            ("no cell meets the rule", {k: {"temperature_c": ""} for k in INAT if k not in ("S04", "S05")}))):
        d = tmp_path / f"l{n}"
        d.mkdir()
        write_records(d, rows, columns=cols, **change)
        with pytest.raises(SystemExit, match=match):
            tf.main(args(st, tmp_path / f"r{n}", more=["--cell-pairs", "1", "--cell-w", "0.25", "--cell-labels",
                                                       f"inat={d}"]), records=records())
    with pytest.raises(SystemExit, match="X01 is no train row"):                            # another cache's rows
        tf.main(args(st, tmp_path / "rx", more=["--cell-pairs", "1", "--cell-w", "0.25", "--cell-labels",
                                                f"inat={folder(st, None, 'xc')}"]), records=records())


# ---------- the read: its statistics and its rule ----------

def held(arm, units=40, noise=1.0):
    """One cell a unit, labels 3 degC wide; the base reads 0.15 of a label gap plus noise, on a level of its own."""
    rng, rows = np.random.default_rng(0), []
    for u in range(units):
        y = np.array([10.0, 11.0, 12.5, 13.0]) + u % 7
        base = 0.15 * (y - y.mean()) + rng.normal(0, noise, 4)
        for yy, b, a in zip(y, base, arm(y - y.mean(), base - base.mean(), u)):
            rows.append({"cell": (f"u{u}", "a"), "unit": f"u{u}", "y": float(yy), "base": float(b + 3 * u),
                         "arm": float(a - 2 * u)})
    return rows


def test_slope_pair_loss_and_correlation_by_hand():
    rows = [{"cell": c, "unit": c, "y": y, "p": p} for c, y, p in (
        ("k", 10.0, 1.0), ("k", 14.0, 2.0), ("m", 20.0, 5.0), ("m", 23.0, 5.0), ("m", 26.0, 8.0))]
    assert cr.slope(rows, "p") == pytest.approx(11 / 26)
    assert cr.pair_loss(rows, "p") == pytest.approx((3 + (3 + 3 + 0) / 3) / 2)      # per cell, then over cells
    assert cr.corr(rows, "p") == pytest.approx(11 / 13)
    moved = [dict(r, y=r["y"] + 7, p=r["p"] - 30) if r["cell"] == "m" else r for r in rows]
    for f in (cr.slope, cr.pair_loss, cr.corr):
        assert f(moved, "p") == pytest.approx(f(rows, "p"))     # a cell's level, in the label or the reading
    flipped = [dict(r, p=-r["p"]) for r in rows]
    assert cr.slope(flipped, "p") == pytest.approx(-11 / 26) and cr.pair_loss(flipped, "p") > cr.pair_loss(rows, "p")


def test_unit_draws_are_seeded_and_keep_a_repeated_unit_apart():
    rows = held(lambda y, b, u: b)
    n_cells = lambda s: len({r["cell"] for r in s})  # noqa: E731
    assert cr.unit_range(rows, n_cells, 50) == [40.0, 40.0]     # a unit drawn twice counts as two cells
    assert cr.unit_range(rows, lambda s: len(s), 50) == [160.0, 160.0]
    f = lambda s: cr.slope(s, "base")  # noqa: E731
    assert cr.unit_range(rows, f, 50) == cr.unit_range(rows, f, 50)
    lo, hi = cr.unit_range(rows, f, 200)
    assert lo < cr.slope(rows, "base") < hi


def test_m1_passes_on_tracking_and_not_on_scale_alone():
    track = cr.m1(held(lambda y, b, u: b + 0.3 * y), 300)          # the readings follow the labels more
    assert track["d"]["value"] == pytest.approx(0.3) and track["d"]["ci_unit_draws"][0] > 0
    assert track["pair_loss_not_above_base"] and track["m1_pass"] is True
    assert track["corr"]["arm"] > track["corr"]["base"]
    assert (track["cells"], track["rows"], track["units"]) == (40, 160, 40)
    scale = cr.m1(held(lambda y, b, u: 3 * b), 300)                # every reading gap three times as wide
    assert scale["d"]["value"] >= cr.M1_D and scale["d"]["ci_unit_draws"][0] > 0
    assert scale["corr"]["arm"] == pytest.approx(scale["corr"]["base"])
    assert scale["pair_loss"]["arm"] > scale["pair_loss"]["base"] and scale["m1_pass"] is False
    small = cr.m1(held(lambda y, b, u: b + 0.06 * y), 300)         # under +0.07
    assert small["pair_loss_not_above_base"] and small["d"]["ci_unit_draws"][0] > 0 and small["m1_pass"] is False
    few = cr.m1(held(lambda y, b, u: b + (0.08 + (0.2 if u % 2 else -0.2)) * y, units=8), 300)   # units disagree
    assert few["d"]["value"] >= cr.M1_D and few["d"]["ci_unit_draws"][0] <= 0
    assert few["pair_loss_not_above_base"] and few["m1_pass"] is False             # the range alone stops it


def one_seed(d=0.04, loss_ok=True):
    return {"d": {"value": d}, "pair_loss_not_above_base": loss_ok, "pair_loss": {}, "m1_pass": False}


def test_the_stop_after_seed_2_clause_by_clause():
    ok = cr.after_seed_2(one_seed(), 0.1499)
    assert ok["second_seed_runs"] is True and ok["failing"] == [] and ok["m1_pass"] is False
    for one, d2, failing in ((one_seed(0.0399), 0.0, "M1: slope d +0.04 or more"),
                             (one_seed(loss_ok=False), 0.0, "M1: the run's held pair loss not above the base's"),
                             (one_seed(), 0.15, "H: d under +0.15")):
        got = cr.after_seed_2(one, d2)
        assert got["second_seed_runs"] is False and got["failing"] == [failing]
    assert cr.after_seed_2(one_seed(-0.2, False), 0.3)["failing"] == list(ok["clauses"])


def two_seeds(**change):
    v = {"d": 0.07, "lo": 0.0004, "loss_ok": True, "mean": -0.10, "hi": -0.0004, "d2": -0.0004, "d3": -0.1996,
         "wp": -0.0004, "codec": "pass", "td23": 2.8014, **change}
    pool = {"d": {"value": v["d"], "ci_unit_draws": [v["lo"], 0.2]}, "pair_loss_not_above_base": v["loss_ok"],
            "pair_loss": {}, "m1_pass": v["d"] >= 0.07 and v["lo"] > 0 and v["loss_ok"]}
    h_all = {"mean d": {"value": v["mean"], "ci": [-0.3, v["hi"]]}, "d 2": {"value": v["d2"]},
             "d 3": {"value": v["d3"]}, "TD23": {"value": v["td23"]}}
    return cr.after_seed_3(pool, h_all, {"mean d": {"value": v["wp"]}}, {"verdict": v["codec"]})


def test_the_rule_after_seed_3_clause_by_clause():
    ok = two_seeds()
    assert ok["meets_the_rule"] is True and ok["replaces_TW23"] is True and ok["failing"] == [] and ok["m1_pass"]
    names = list(ok["clauses"])
    assert len(names) == 9 and names[-1] == cr.REPLACES and names[-2] == cr.CODEC
    for change, clause in (({"d": 0.0696}, 0), ({"lo": 0.0}, 1), ({"loss_ok": False}, 2), ({"mean": -0.0996}, 3),
                           ({"hi": 0.0}, 4), ({"d2": 0.0}, 5), ({"d3": 0.0004}, 5), ({"wp": 0.0}, 6),
                           ({"codec": "fail"}, 7)):
        got = two_seeds(**change)                               # unrounded: -0.0996 is not -0.10 or lower
        assert got["failing"] == [names[clause]], change
        assert got["meets_the_rule"] is False and got["replaces_TW23"] is False
        assert got["m1_pass"] is (clause > 2)
    late = two_seeds(td23=2.8016)                               # 2.802 at three decimals
    assert late["meets_the_rule"] is True and late["replaces_TW23"] is False and late["failing"] == [cr.REPLACES]
    assert two_seeds(td23=2.9, codec="fail")["failing"] == [cr.CODEC, cr.REPLACES]


# ---------- the real caches ----------

FLAGSHIP = ROOT / "data/.cache/flagship"


def test_held_rows_are_the_in_cells_of_the_held_units_and_no_other(st):
    in_cells = cl.in_cells(cl.station_rows(st["expand"]))
    arm = {k: float(i) for i, k in enumerate(sorted(ROWS))}
    base, name, wxl = {k: -v for k, v in arm.items()}, {v: k for k, v in arm.items()}, labels(st, None)
    every, seen = {k for v in CELLS.values() for k in v}, set()
    for h, units in st["halves"].items():
        rows = cr.held_rows(in_cells, units, arm, base)
        ids = [name[r["arm"]] for r in rows]
        assert sorted(ids) == sorted(k for (u, _), v in CELLS.items() if u in units for k in v)
        assert set(ids) == every - set(labels(st, h.lower()))    # the in-cell rows its run has no label for
        for k, r in zip(ids, rows):
            assert r == {"cell": (ROWS[k][3], ROWS[k][2]), "unit": ROWS[k][3], "y": wxl[k], "arm": arm[k],
                         "base": base[k]} and r["unit"] in units
        assert not seen & set(ids)
        seen |= set(ids)
    assert seen == {k for (u, _), v in CELLS.items() if u in FREE for k in v}
    assert cr.held_rows(in_cells, set(), arm, base) == []


def test_a_real_read_refuses_a_missing_an_unfinished_and_another_halfs_run(st, trained, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for n in ("groups", "kept", "runs/cut", "runs/other", "runs/empty"):
        (tmp_path / n).mkdir(parents=True)
    for n, value in (("RUNS", runs), ("GROUPS", tmp_path / "groups"), ("KEPT", tmp_path / "kept")):
        monkeypatch.setattr(cr, n, value)
    for n in ("on", "off"):
        (runs / n).symlink_to(st["root"] / f"run_{n}")
    a = st["cells"] / "held_a"
    cr.check_run("on", "off", "A", a)                           # the finished run of half A
    with pytest.raises(SystemExit, match="^refused: on did not train on the label files of half B$"):
        cr.check_run("on", "off", "B", st["cells"] / "held_b")
    with pytest.raises(SystemExit, match="^refused: off did not train on the label files of half A$"):
        cr.check_run("off", "off", "A", a)
    for missing in ("none", "empty"):                           # no folder, and a folder with no last.pt
        with pytest.raises(SystemExit) as e:
            cr.check_run(missing, "off", "A", a)
        assert str(e.value) == f"refused: {missing} has no last.pt"

    ck = torch.load(runs / "on" / "last.pt", weights_only=False)
    assert (ck["stage"], ck["pass"]) == (3, 0)
    torch.save({**ck, "stage": 2}, runs / "cut" / "last.pt")    # a run that stopped a stage early
    (runs / "cut" / "run.json").write_text((runs / "on" / "run.json").read_text())
    with pytest.raises(SystemExit) as e:
        cr.check_run("cut", "off", "A", a)
    assert str(e.value).startswith("refused: cut did not finish: last.pt is from stage 2 pass 0")
    assert str(tmp_path) not in str(e.value)
    torch.save(ck, runs / "cut" / "last.pt")
    cr.check_run("cut", "off", "A", a)

    info = json.loads((runs / "off" / "run.json").read_text())
    info["settings"]["seed"] += 1
    (runs / "other" / "run.json").write_text(json.dumps(info))
    with pytest.raises(SystemExit, match="^refused: on and other differ in seed or train list$"):
        cr.check_run("on", "other", "A", a)
    for kept in (tmp_path / "groups" / "groups_on.npz", tmp_path / "kept" / "cells_on.npz"):
        kept.write_bytes(b"")
        cr.check_run("on", "off", "A", a)                       # written after the run ended
        os.utime(kept, (0, 0))
        with pytest.raises(SystemExit, match=f"^refused: {kept.name} is older than on/last.pt"):
            cr.check_run("on", "off", "A", a)
        kept.unlink()


def test_a_real_read_stops_at_a_run_with_no_last_pt_before_it_reads_anything(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)                                 # main moves to the repository; put back after
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    for argv in (["2"], ["2", "3"]):
        with pytest.raises(SystemExit) as e:
            cr.main(argv)
        assert str(e.value) == "refused: xd_TD2 has no last.pt"
    with pytest.raises(SystemExit, match="usage"):
        cr.main(["3"])
    assert capsys.readouterr().out == ""


def test_stage_1_sets_the_naming_passes_side_by_side(st, trained):
    base = [{"stage": 1, "pass": 1, "loss": 2.0}, {"stage": 1, "pass": 0, "loss": 3.0},
            {"stage": 1, "pass": 2, "loss": 1.5, "val_top1": 0.6},
            {"stage": 2, "pass": 0, "loss": 9.0, "val_top1": 0.9}]
    assert cr.stage_1(base, base) == {"loss": {"run": [3.0, 2.0, 1.5], "base": [3.0, 2.0, 1.5]},
                                      "val_top1_last": {"run": 0.6, "base": 0.6},
                                      "largest_difference": {"loss": 0.0, "val_top1": 0.0}}
    run = [dict(r, loss=r["loss"] + {0: 0.01, 1: -0.25, 2: 0.0}[r["pass"]]) if r["stage"] == 1 else dict(r, loss=0.0)
           for r in base]
    run[2]["val_top1"] = 0.5
    got = cr.stage_1(run, base)
    assert got["loss"] == {"run": [3.01, 1.75, 1.5], "base": [3.0, 2.0, 1.5]}
    assert got["largest_difference"] == {"loss": 0.25, "val_top1": pytest.approx(0.1)}      # stage 2 takes no part
    assert cr.stage_1(base[3:], base)["largest_difference"] == {"loss": None, "val_top1": None}
    on, off = ([json.loads(x) for x in (st["root"] / f"run_{n}" / "history.jsonl").read_text().splitlines()]
               for n in ("on", "off"))
    real = cr.stage_1(on, off)                                  # stage 1 draws no pair: the run repeats its base
    assert real["largest_difference"] == {"loss": 0.0, "val_top1": 0.0} and len(real["loss"]["run"]) == 1


@pytest.mark.parametrize("half, base, seed", [("A", "xd_TW2", 2), ("B", "xd_TW3", 3)])
def test_real_caches_give_the_base_runs_train_list_and_the_recorded_cells(half, base, seed, tmp_path, monkeypatch):
    held = cl.CELLS / f"held_{half.lower()}"
    need = [fl.CACHE / "index.csv", cl.OUT, FLAGSHIP / base / "run.json",
            *(cl.EXPAND / c / t / "records.csv" for c in cl.CACHES for t in ("wx", "wxl")),
            *(held / c / "records.csv" for c in cl.CACHES)]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        pytest.skip(f"cache files absent ({missing[0]})")
    seen, real_link = {}, fe.link_units

    class Captured(Exception):
        pass

    def link(view, recs):
        seen["records"], linked = real_link(view, recs)
        return seen["records"], linked

    def loader(ds, batch_sampler=None, **kw):
        seen.update(ds=ds, sampler=batch_sampler)
        raise Captured

    monkeypatch.setattr(fe, "link_units", link)
    monkeypatch.setattr(tf, "DataLoader", loader)
    run = ["--seed", str(seed), *(x for c in cl.CACHES for x in ("--extra-cache", f"{c}={cl.EXPAND / c / 'wx'}")),
           "--cell-pairs", "1", "--cell-w", "0.25",
           *(x for c in cl.CACHES for x in ("--cell-labels", f"{c}={held / c}")), "--passes", "0,1,0",
           "--pretrained", "none", "--workers", "0", "--device", "cpu", "--out", str(tmp_path / "r")]
    with pytest.raises(Captured):
        tf.main(run)
    info, was = (json.loads((p / "run.json").read_text()) for p in (tmp_path / "r", FLAGSHIP / base))
    recorded = json.loads(cl.OUT.read_text())
    assert info["train_ids_sha"] == was["train_ids_sha"]
    assert info["settings"]["pass_batches"] == was["settings"]["pass_batches"] == 1744
    for k in ("prior", "species", "train_recordings", "train_windows", "left_out"):
        assert info[k] == was[k], k
    same = [k for k in was["fingerprints"] if k != "code_sha" and info["fingerprints"][k] == was["fingerprints"][k]]
    assert len(same) == len(was["fingerprints"]) - 1            # labels, caches and records as the base run's
    for c in cl.CACHES:
        got = hashlib.sha256((held / c / "records.csv").read_bytes()).hexdigest()
        assert got == recorded["halves"][half]["sha256"][c]
    want = recorded["halves"][half]["train"]
    counts = info["cell_counts"]
    assert (counts["cells"], counts["recordings"], counts["persons"]) == (want["cells"], want["rows"], want["units"])
    view, sampler, linked = seen["ds"].cache, seen["sampler"], seen["records"]
    rows = cl.station_rows()
    units = cl.halves(rows)[half]
    by_unit = sorted(sorted(r["recording_id"] for r in v) for (u, _), v in cl.in_cells(rows).items() if u not in units)
    same_cells = sorted([k for k, _ in c] for c in sampler.cells) == by_unit
    assert same_cells, "the trainer's cells are not the split's"
    cell_rows = [k for c in sampler.cells for k, _ in c]
    assert sum(linked[k]["person"] != view.extra_records[k]["person"] for k in cell_rows) == 0  # unit = linked person
    assert sum(view.extra_records[k]["person"] in units for k in cell_rows) == 0                # no held unit
    assert sum(r["unit"] in units and r["r15"] for r in rows) == 0
    train = set(sampler.recs)
    assert sum(view.extra_records.get(k, {}).get("person") in units for k in train) == 0
    assert counts["in_train_list"] == len(set(cell_rows) & train)
    drawn = set()
    for batch in sampler.batches():
        drawn.update(view.row_rec[item[0][0]] for item in batch)
        if len(drawn) > 2000:
            break
    assert sum(view.extra_records.get(k, {}).get("person") in units for k in drawn) == 0
