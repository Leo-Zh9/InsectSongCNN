"""The flagship scorer on a tiny synthetic cache with a stub network (model/flagship.py is not needed)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import score_flagship as sf  # noqa: E402

SPECIES = ["Sp a", "Sp b", "Sp c", "Sp d", "Sp e", "Sp f", "Sp g"]
# val recordings: id -> (windows, species, person, native rate); train rows are in the cache too
VAL = {"v1": (5, "Sp a", "p1", "44100"), "v2": (4, "Sp b", "Esperanza Poveda", "96000"),
       "v3": (2, "Sp c", "p1", "192000"), "v4": (3, "Sp a", "p3", "48000")}


class Stub(torch.nn.Module):
    """temperature = masked mean of each window's first spec value (its position x 10 plus the
    recording's offset), +1000 with rhythm off, +100 x (index + 1) when the species is fed in.
    logits: the window's env[0, 0] value names the species; ultrasound off names the next one."""
    species = SPECIES

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, spec, env, mask, cont=None, rhythm=True, ultrasound=True, species=None):
        self.calls.append({"shape": tuple(spec.shape), "env": tuple(env.shape), "mask": mask.clone(),
                           "rhythm": rhythm, "ultrasound": ultrasound, "species": species})
        m = mask.float()
        t = (spec[:, :, 0, 0, 0] * m).sum(1) / m.sum(1)
        if not rhythm:
            t = t + 1000
        if species is not None:
            t = t + 100 * (species.float() + 1)
        idx = env[:, 0, 0, 0].long() + (0 if ultrasound else 1)
        logits = torch.nn.functional.one_hot(idx % len(SPECIES), len(SPECIES)).float()
        return t, logits, torch.zeros(len(t), 4)


@pytest.fixture
def cache(tmp_path):
    """index.csv (rows of a recording deliberately not in position order), spec.npy, env.npy."""
    rows, spec, env = [], [], []
    plan = [(k, n, "val", 100 * i) for i, (k, (n, *_)) in enumerate(VAL.items())] + [("t1", 3, "train", 0)]
    for k, n, part, off in plan:
        sp = VAL[k][1] if k in VAL else "Sp a"
        for pos in reversed(range(n)):
            s = np.zeros((2, 129, 430), np.float16)
            s[0, 0, 0] = off + 10 * pos
            e = np.zeros((8, 10000), np.float16)
            e[0, 0] = SPECIES.index(sp)
            rows.append({"row": len(rows), "recording_id": k, "part": part, "pos": pos, "shard": 0,
                         "idx": len(rows), "n_win": n})
            spec.append(s)
            env.append(e)
    d = tmp_path / "v3"
    d.mkdir()
    with open(d / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.save(d / "spec.npy", np.stack(spec))
    np.save(d / "env.npy", np.stack(env))
    return d


def test_groups_are_consecutive_fours_in_position_order(cache):
    index, _, _ = sf.read_cache(cache)
    g = sf.recording_groups(index)
    assert sorted(g) == sorted(VAL)
    pos = {int(r["row"]): int(r["pos"]) for r in index}
    assert [[pos[x] for x in grp] for grp in g["v1"]] == [[0, 1, 2, 3], [4]]
    assert [len(x) for x in g["v2"]] == [4] and [len(x) for x in g["v3"]] == [2]


def test_predict_averages_groups_and_passes_every_switch(cache):
    index, spec, env = sf.read_cache(cache)
    model = Stub()
    true_sp = {k: SPECIES.index(v[1]) for k, v in VAL.items()}
    p = sf.predict(model, sf.recording_groups(index), spec, env, true_sp, batch=3)
    assert p["F"]["v1"][0] == pytest.approx((15 + 40) / 2)          # mean of group means, not of windows
    assert p["F"]["v3"][0] == pytest.approx(200 + 5)                # a short group is masked, not zero-filled
    assert p["F_no_rhythm"]["v2"][0] == pytest.approx(100 + 15 + 1000)
    assert p["F_true_species"]["v2"][0] == pytest.approx(100 + 15 + 100 * 2)
    assert sf.true_rank(p["F"]["v2"][1], 1) == 0 and sf.true_rank(p["F_no_ultrasound"]["v2"][1], 1) > 0
    seen = {(c["rhythm"], c["ultrasound"], c["species"] is not None) for c in model.calls}
    assert seen == {(True, True, False), (True, False, False), (False, True, False), (True, True, True)}
    assert all(c["shape"][1:] == (4, 2, 129, 430) and c["env"][1:] == (4, 8, 10000) for c in model.calls)
    assert sum(int(c["mask"].sum()) for c in model.calls) == 4 * sum(v[0] for v in VAL.values())


def test_true_rank_and_a_species_the_model_lacks():
    assert sf.true_rank(np.array([0.1, 0.9, 0.5]), 2) == 1
    assert sf.true_rank(np.array([0.1, 0.9, 0.5]), None) == 3


def test_well_represented_counts_outings_and_range_on_train():
    rows = [{"species": "A", "person": f"p{i % 2}", "date": f"d{i}", "y": 20.0 + i} for i in range(4)]   # 4 outings, 3 C
    rows += [{"species": "B", "person": "p1", "date": f"d{i}", "y": 10.0 + 3 * i} for i in range(4)]     # 4 outings, 9 C
    rows += [{"species": "C", "person": "p1", "date": "d1", "y": 10.0 + 9 * i} for i in range(6)]        # 1 outing
    assert sf.well_represented(rows) == ["B"]


def test_rate_groups_are_the_highest_band_held_entirely():
    got = [sf.rate_group(x) for x in ("22050", "44100", "64000", "88200", "96000", "192000", "384000", "500000", "")]
    assert got == ["full band to 8 kHz", "full band to 16 kHz", "full band to 16 kHz", "full band to 32 kHz",
                   "full band to 32 kHz", "full band to 64 kHz", "full band to 128 kHz", "full band to 192 kHz",
                   "unknown"]                                  # 64 kHz cuts 16-32 at Nyquist: unavailable


def test_ece_and_confidence():
    conf = np.array([0.95, 0.95, 0.95, 0.95, 0.3, 0.3])
    correct = np.array([1, 1, 1, 0, 0, 1])
    assert sf.ece(conf, correct) == pytest.approx(4 / 6 * 0.2 + 2 / 6 * 0.2)
    assert sf.ece(np.array([1.0, 0.0]), np.array([1, 0])) == pytest.approx(0.0)   # edges fall in a bin
    assert sf.top_confidence(np.log([0.2, 0.5, 0.3])) == pytest.approx(0.5)


def test_references_must_cover_exactly_the_population(tmp_path):
    records = {k: {"y": 20.0} for k in ("a", "b")}
    path = tmp_path / "ref.csv"
    path.write_text("recording_id,y,P\na,20.0,21\n")
    with pytest.raises(SystemExit, match="population must match"):
        sf.read_references(["a", "b"], records, {"x": (path, "P")})
    path.write_text("recording_id,y,P\na,20.0,21\nb,25.0,21\n")
    with pytest.raises(SystemExit, match="truth"):
        sf.read_references(["a", "b"], records, {"x": (path, "P")})


def test_score_end_to_end_with_a_stub(cache, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    records = {}
    for i in range(40):                                              # train: 2 species well represented
        sp = SPECIES[i % 3]
        records[f"t{i}"] = {"recording_id": f"t{i}", "y": float(15 + i % 9 + (i % 3)), "species": sp,
                            "genus": "G", "family": "F", "person": f"p{i % 5}", "group": f"t{i}",
                            "date": f"2020-07-{i % 20 + 1:02d}", "lat": 45.0 + i % 4, "lon": 9.0,
                            "time": "21:00", "native_sr": "44100"}
    for i, (k, (_, sp, person, sr)) in enumerate(VAL.items()):
        records[k] = {"recording_id": k, "y": float(20 + i), "species": sp, "genus": "G", "family": "F",
                      "person": person, "group": k, "date": f"2020-08-0{i + 1}", "lat": 45.0, "lon": 9.0,
                      "time": "22:00", "native_sr": sr}
    monkeypatch.setattr(sf.baselines, "load_rows", lambda: records)
    monkeypatch.setattr(sf, "populations", lambda rec, clips: (sorted(k for k in records if k[0] == "t"), sorted(VAL)))
    ref = tmp_path / "refs.csv"
    with open(ref, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "y", "P1", "P2"])
        for k in sorted(VAL):
            w.writerow([k, records[k]["y"], records[k]["y"] + rng.normal(0, 2), 22.0])
    paths = {"v1": (ref, "P1"), "probe": (ref, "P1"), "B1": (ref, "P2"), "B2": (ref, "P2")}
    loaded = []
    res = sf.score(run=tmp_path / "run", cache=cache, n=20, ref_paths=paths,
                   load=lambda path, dev: loaded.append(path) or Stub())
    assert loaded == [tmp_path / "run" / "last.pt"]
    allv = res["subsets"]["all"]
    assert allv["n_recordings"] == 4
    temp = allv["temperature"]
    assert set(temp) == {"v1", "probe", "B1", "B2", "F", "F_no_ultrasound", "F_no_rhythm", "F_true_species", "delta"}
    assert temp["F"]["pooled_mae"]["value"] == pytest.approx(
        np.mean([abs(t - records[k]["y"]) for k, t in [("v1", 27.5), ("v2", 115), ("v3", 205), ("v4", 310)]]), abs=1e-3)
    assert "F - B1" in temp["delta"] and temp["delta"]["F - B1"]["pooled_mae"]["ci"] is not None
    assert allv["naming"]["F"]["top1"]["value"] == 1.0
    assert allv["naming"]["F_no_ultrasound"]["top1"]["value"] == 0.0
    assert allv["naming"]["F"]["mean_confidence"]["value"] == pytest.approx(1 / (1 + 6 * np.exp(-1)), abs=1e-3)
    assert allv["naming"]["F"]["ece"]["value"] == pytest.approx(1 - 1 / (1 + 6 * np.exp(-1)), abs=1e-3)
    assert set(res["subsets"]) >= {"all", "without Poveda", "well_represented", "native full band to 16 kHz",
                                   "native full band to 32 kHz", "native full band to 64 kHz"}
    assert "naming" in res["subsets"]["native full band to 64 kHz"]
    assert res["subsets"]["without Poveda"]["n_recordings"] == 3
    json.dumps(res)                                                   # the scorecard is plain JSON


def test_score_refuses_a_cache_whose_val_differs(cache, tmp_path, monkeypatch):
    records = {k: {"recording_id": k, "y": 20.0, "species": "Sp a", "genus": "G", "family": "F", "person": "p",
                   "group": k, "date": "", "lat": None, "lon": None, "time": "", "native_sr": ""}
               for k in ["t1", "v1", "v2", "v3", "v4", "v5"]}
    monkeypatch.setattr(sf.baselines, "load_rows", lambda: records)
    monkeypatch.setattr(sf, "populations", lambda rec, clips: (["t1"], ["v1", "v2", "v3", "v4", "v5"]))
    monkeypatch.setattr(sf, "read_references", lambda *a: {})
    with pytest.raises(SystemExit, match="cache holds 4 val"):
        sf.score(run=tmp_path, cache=cache, n=2, load=lambda p, d: Stub())
