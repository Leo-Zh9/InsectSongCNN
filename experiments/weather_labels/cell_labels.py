"""Cell labels for train_flagship --cell-labels: the station cells, a seeded split of their free units into two held
halves, and one label folder per half.

Station rows: the train-part rows of expand/{inat,xc}/wxl/records.csv that carry a temperature. A cell is one unit
and one species with MIN_ROWS or more station rows spanning MIN_SPAN degC or more. A cell is "in" when one of its
rows at least has no temperature in expand/{inat,xc}/wx: the station recipe draws that row with no label. A unit is
free when none of its rows has a wx temperature. The free units of the in cells are sorted by their number of in
cells (most first, ties by a seeded draw) and dealt alternately into halves A and B (random.Random(SEED)).

Writes data/.cache/weather/cells/held_{a,b}/{inat,xc}/records.csv: wxl's file with the temperature of every row of
the half's units blank, so a run given that folder has no labelled row of a held unit. Writes cell_halves.json
beside this script: counts and sha256 only. Refuses to replace a label file with other bytes or to move recorded
counts.

    uv run --offline python -I experiments/weather_labels/cell_labels.py
"""
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXPAND = ROOT / "data/.cache/expand"
CELLS = ROOT / "data/.cache/weather/cells"
OUT = HERE / "cell_halves.json"
CACHES = ("inat", "xc")
MIN_ROWS, MIN_SPAN, SEED = 2, 2.0, 0


def read(path):
    """(columns, rows) of a records.csv, every cell as written."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def text(columns, rows):
    """The records.csv text of these rows; the rows of read() give the file back byte for byte."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def station_rows(expand=EXPAND):
    """Every labelled train-part row of the wxl files, sorted by recording: recording_id, species, unit, cache, y,
    lossless, and r15 (the wx file labels it too)."""
    out = {}
    for tag in ("wx", "wxl"):
        for c in CACHES:
            for r in read(Path(expand) / c / tag / "records.csv")[1]:
                t = (r.get("temperature_c") or "").strip()
                if r["part"] == "train" and t:
                    out.setdefault(tag, {})[r["recording_id"]] = dict(r, y=float(t), cache=c)
    wx = out.get("wx", {})
    return [dict(r, r15=k in wx) for k, r in sorted(out.get("wxl", {}).items())]


def cells(rows):
    """(unit, species) -> rows of the cells that meet the rule."""
    by = defaultdict(list)
    for r in rows:
        by[(r["unit"], r["species"])].append(r)
    return {k: v for k, v in by.items()
            if len(v) >= MIN_ROWS and max(x["y"] for x in v) - min(x["y"] for x in v) >= MIN_SPAN}


def in_cells(rows):
    """The cells with a row the wx files leave unlabelled."""
    return {k: v for k, v in cells(rows).items() if not all(r["r15"] for r in v)}


def halves(rows, seed=SEED):
    """{"A": units, "B": units}: the free units of the in cells, dealt alternately from most cells to fewest."""
    new = in_cells(rows)
    free = sorted({u for u, _ in new} - {r["unit"] for r in rows if r["r15"]})
    n_cells = defaultdict(int)
    for u, _ in new:
        n_cells[u] += 1
    rng = random.Random(seed)
    order = sorted(free, key=lambda u: (-n_cells[u], rng.random()))
    first = rng.randrange(2)
    return {"A": set(order[first::2]), "B": set(order[1 - first::2])}


def count(cs):
    return {"cells": len(cs), "rows": sum(len(v) for v in cs.values()), "units": len({u for u, _ in cs})}


def held_text(expand, cache, units):
    """wxl's records.csv of one cache with the temperature of every row of `units` blank."""
    columns, rows = read(Path(expand) / cache / "wxl" / "records.csv")
    assert text(columns, rows).encode("utf-8") == (Path(expand) / cache / "wxl" / "records.csv").read_bytes()
    return text(columns, [dict(r, temperature_c="") if r["unit"] in units else r for r in rows])


def build(expand=EXPAND, out=CELLS):
    """Write the label folders under `out`; returns the counts and fingerprints."""
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    rows = station_rows(expand)
    every, new, split = cells(rows), in_cells(rows), halves(rows)
    assert not split["A"] & split["B"] and not (split["A"] | split["B"]) & {r["unit"] for r in rows if r["r15"]}
    kind = lambda v: ("wx only" if all(r["r15"] for r in v) else "mixed" if any(r["r15"] for r in v)  # noqa: E731
                      else "wxl only")
    tied = {u for u, _ in new} - split["A"] - split["B"]
    res = {"rule": {"rows": MIN_ROWS, "span_c": MIN_SPAN, "cell": "one unit and one species"}, "seed": SEED,
           "station_rows": len(rows), "wx_rows": sum(r["r15"] for r in rows), "cells": len(every),
           "cells_by_kind": {k: sum(kind(v) == k for v in every.values()) for k in ("wx only", "wxl only", "mixed")},
           "in": {**count(new), "species": len({s for _, s in new}),
                  "lossless_rows": sum(r["lossless"] == "1" for v in new.values() for r in v),
                  "rows_by_cache": {c: sum(r["cache"] == c for v in new.values() for r in v) for c in CACHES}},
           "units": {"free": len(split["A"] | split["B"]), "with_a_wx_row": len(tied),
                     "cells_of_units_with_a_wx_row": sum(u in tied for u, _ in new)},
           "source_sha256": {f"{c}/{tag}": sha((Path(expand) / c / tag / "records.csv").read_bytes())
                             for c in CACHES for tag in ("wx", "wxl")},
           "halves": {}}
    for h, units in split.items():
        folder = Path(out) / f"held_{h.lower()}"
        files = {c: held_text(expand, c, units).encode("utf-8") for c in CACHES}
        for c, data in files.items():
            path = folder / c / "records.csv"
            if path.exists() and path.read_bytes() != data:
                raise SystemExit(f"refused: {path} holds other bytes; a run may have trained on it")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        res["halves"][h] = {"held": count({k: v for k, v in new.items() if k[0] in units}),
                            "train": count({k: v for k, v in new.items() if k[0] not in units}),
                            "folder": f"held_{h.lower()}", "sha256": {c: sha(d) for c, d in files.items()}}
    return res


if __name__ == "__main__":
    res = build()
    if OUT.exists() and json.loads(OUT.read_text()) != res:
        raise SystemExit(f"refused: {OUT.name} records other counts or files")
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "source_sha256"}, indent=1))
