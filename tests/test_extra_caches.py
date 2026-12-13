"""Extra caches in the trainer (train_flagship --extra-cache, --exclude-ids, --temp-lossy; finetune_eco.Joint), the
loader of such runs (score_split.load_net) and the dev scorer (model.score_dev), on small synthetic caches.

Held rows: no ECO-test, dev or val row is ever drawn for training; no ECO row outside ECO-train reaches a
prediction or a BatchNorm read; the dev scorer predicts iNaturalist dev recordings and nothing else."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import finetune_eco as fe  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import score_dev as sd  # noqa: E402
from model import score_split as ss  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from model.train import species_table  # noqa: E402
from test_finetune_eco import make_cache  # noqa: E402

# recording -> (index part, song windows, species)
V3 = {"XC1": ("train", 5, "a"), "XC5": ("train", 2, "a"), "XC2": ("train", 3, "b"), "XC3": ("train", 4, "c"),
      "XC4": ("val", 2, "a")}
ECO = {"ECO1": ("train", 4, "c"), "ECO2": ("train", 2, "c"), "ECO3": ("val", 3, "b")}
# recording -> (index part, song windows, species, unit, lossless, temperature)
INAT = {"IN1": ("train", 3, "a", "ua", 0, None), "IN2": ("train", 2, "b", "ub", 1, None),
        "IN3": ("val", 2, "a", "uc", 0, None), "IN4": ("val", 1, "c", "ud", 1, None),
        "IN5": ("val", 1, "a", "uc", 1, None), "IN6": ("val", 2, "b", "ue", 0, None)}
BIO = {"BA1": ("train", 3, "a", "Rolfe", 1, 22.5), "BA2": ("train", 2, "b", "Rolfe", 1, None),
       "BA3": ("train", 2, "c", "Rushmore", 0, 18.0)}
HELD = {"XC4", "ECO3", "IN3", "IN4", "IN5", "IN6"}
DEV = ["IN3", "IN4", "IN5", "IN6"]
TRAIN_ALL = sorted(k for src in (V3, ECO, INAT, BIO) for k, v in src.items() if v[0] == "train")
SPECIES = ["a", "b", "c"]


def write_records(root, recs, columns=None, **override):
    columns = columns or ["recording_id", "species", "unit", "part", "source", "lossless", "temperature_c"]
    with open(root / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for k, (part, _, sp, unit, lossless, t) in recs.items():
            row = {"recording_id": k, "species": sp, "unit": unit, "part": "train" if part == "train" else "dev",
                   "source": "synthetic", "lossless": lossless, "temperature_c": "" if t is None else t,
                   "eco_part": "train"}
            row.update(override.get(k, {}))
            w.writerow({c: row[c] for c in columns})


def extra_cache(root, recs, seed, **kw):
    make_cache(root, {k: v[:3] for k, v in recs.items()}, (50.0, 60.0), seed)
    write_records(root, recs, **kw)
    return root


def records():
    out = {}
    for k, (part, _, sp) in {**V3, **ECO}.items():
        out[k] = {"recording_id": k, "species": sp, "family": "F" if sp != "c" else "G", "person": "p" + k,
                  "y": 20.0 + len(k) + int(k[-1])}
        if k in ECO:
            out[k]["eco_part"] = "train" if part == "train" else "test"
    return out


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    root = tmp_path_factory.mktemp("caches")
    return {"v3": make_cache(root / "v3", V3, (5.0, 6.0), 0), "eco": make_cache(root / "eco", ECO, (5.0, 6.0), 1),
            "inat": extra_cache(root / "inat", INAT, 2), "bio": extra_cache(root / "bio", BIO, 3), "root": root}


def argv(c, out, task="naming", eco=True, extras=("inat", "bio"), more=()):
    a = ["--cache", str(c["v3"]), "--task", task, "--passes", "1,1,1", "--batch-groups", "2", "--workers", "0",
         "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--out", str(out)]
    if eco:
        a += ["--eco-cache", str(c["eco"])]
    for name in extras:
        a += ["--extra-cache", f"{name}={c[name]}"]
    return a + list(more)


class Stop(Exception):
    pass


def loaders(args, rec=None):
    """Run the trainer up to each stage's first DataLoader: stage -> (dataset, sampler), and the run info."""
    out, real = {}, tf.DataLoader
    for stage in (1, 2, 3):
        seen = {}

        def loader(ds, batch_sampler=None, **kw):
            seen.update(ds=ds, sampler=batch_sampler)
            raise Stop

        a = list(args)
        a[a.index("--passes") + 1] = ",".join("1" if s == stage else "0" for s in (1, 2, 3))
        tf.DataLoader = loader
        try:
            with pytest.raises(Stop):
                tf.main(a, records=rec or records())
        finally:
            tf.DataLoader = real
        out[stage] = (seen["ds"], seen["sampler"])
    info = json.loads((Path(args[args.index("--out") + 1]) / "run.json").read_text())
    return out, info


@pytest.fixture
def fetched(monkeypatch):
    """Every recording whose cache rows are read through Cache.raw_group while the test runs."""
    seen = set()
    real = fl.Cache.raw_group

    def spy(self, rows):
        seen.update(self.row_rec[r] for r in rows)
        return real(self, rows)

    monkeypatch.setattr(fl.Cache, "raw_group", spy)
    return seen


# ---------- the joint view and the cache contract ----------

def test_view_rows_parts_and_names(caches):
    a, b = fl.Cache(caches["v3"]), fl.Cache(caches["eco"])
    j = fe.Joint(a, b, extras=[("inat", caches["inat"]), ("bio", caches["bio"])])
    i, o = fl.Cache(caches["inat"]), fl.Cache(caches["bio"])
    assert j.n == a.n + b.n + i.n + o.n
    assert j.offset == {"eco": a.n, "inat": a.n + b.n, "bio": a.n + b.n + i.n}
    assert j.recordings("train") == TRAIN_ALL
    assert j.recordings("val") == ["XC4"] and j.recordings("eco_test") == ["ECO3"]
    assert j.recordings("inat_dev") == DEV and j.recordings("bio_dev") == []
    assert {j.cache_of[k] for k in ("XC1", "ECO1", "IN1", "BA1")} == {"v3", "eco", "inat", "bio"}
    assert set(j.part.values()) == {"train", "val", "eco_test", "inat_dev"}
    for cache, k in ((i, "IN3"), (o, "BA3")):
        rows = j.rec_rows[k]
        assert rows[0] == j.offset[j.cache_of[k]] + cache.rec_rows[k][0] and j.row_rec[rows[0]] == k
        got, want = j.raw_group(rows), cache.raw_group(cache.rec_rows[k])
        assert all(np.array_equal(x, y) for x, y in zip(got, want))
        spec = fl.Groups(j)[(rows, 0, False)][0]
        raw = want[0][:len(rows), :, :, fl.CENTRE:fl.CENTRE + fl.SPEC_CROP]
        assert np.allclose(spec[:len(rows)].numpy(), (raw - 5.0) / 6.0, atol=1e-4)      # v3's statistics
    assert j.extra_records["BA1"]["y"] == 22.5 and math.isnan(j.extra_records["BA2"]["y"])
    assert j.extra_records["BA3"]["lossless"] is False and j.extra_records["IN3"]["person"] == "uc"


def test_extras_leave_the_v3_and_eco_rows_as_they_were(caches):
    a, b = fl.Cache(caches["v3"]), fl.Cache(caches["eco"])
    old, new = fe.Joint(a, b), fe.Joint(a, b, extras=[("inat", caches["inat"]), ("bio", caches["bio"])])
    assert old.offset == {"eco": a.n} and old.extra_records == {}
    assert old.src[a.n:] == [(s + fe.SHARD_OFFSET, i) for s, i in b.src]
    for k in old.part:
        assert new.rec_rows[k] == old.rec_rows[k] and new.part[k] == old.part[k]
    assert new.row_rec[:old.n] == old.row_rec and new.src[:old.n] == old.src
    assert list(new.part)[:len(old.part)] == list(old.part)
    only = fe.Joint(a, with_eco=False, extras=[("bio", caches["bio"])])
    assert only.eco is None and only.offset == {"bio": a.n} and only.recordings("eco_test") == []


def test_contract_refusals(caches, tmp_path):
    v3 = fl.Cache(caches["v3"])

    def refused(match, name="inat", recs=INAT, **kw):
        root = extra_cache(tmp_path / f"c{len(list(tmp_path.iterdir()))}", recs, 5, **kw)
        with pytest.raises(SystemExit, match=match):
            fe.Joint(v3, with_eco=False, extras=[(name, root)])

    cols = ["recording_id", "species", "unit", "part", "source", "lossless", "temperature_c"]
    refused("eco_part", columns=cols + ["eco_part"])
    refused("lacks the columns", columns=[c for c in cols if c != "unit"])
    refused("only .* may hold a dev part", name="bio")                         # a dev row outside the inat cache
    refused("disagree on the part", IN3={"part": "train"})                     # index says held, records say train
    refused("disagree on the part", IN1={"part": "dev"})
    refused("malformed", IN2={"lossless": "yes"})
    refused("malformed", IN2={"part": "test"})
    refused("temperature", IN2={"temperature_c": "warm"})
    refused("different recordings", IN2={"recording_id": "IN9"})
    refused("in both caches", recs={"XC1": ("train", 1, "a", "u", 1, None)})
    for bad in ("eco", "v3", "Inat", "in-at", ""):
        refused("extra cache name", name=bad)
    with pytest.raises(SystemExit, match="extra cache name"):
        fe.Joint(v3, with_eco=False, extras=[("inat", caches["inat"]), ("inat", caches["inat"])])
    (tmp_path / "bare").mkdir()
    make_cache(tmp_path / "bare", {"IN1": ("train", 1, "a")}, (5.0, 6.0), 0)
    with pytest.raises(SystemExit, match="records.csv is missing"):
        fe.Joint(v3, with_eco=False, extras=[("inat", tmp_path / "bare")])


def test_exclusion_list_format(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("# tier D\nXC5\n\n  BA1  \n")
    assert fe.read_ids(p) == ["XC5", "BA1"]
    for bad in ("XC5\nXC5\n", "XC5,BA1\n", "XC5 BA1\n"):
        p.write_text(bad)
        with pytest.raises(SystemExit):
            fe.read_ids(p)


# ---------- what a run draws from ----------

def test_no_held_row_reaches_a_training_batch(caches, tmp_path, fetched):
    got, info = loaders(argv(caches, tmp_path / "r", more=["--pass-batches", "150", "--no-val"]))
    assert info["train_recordings"] == len(TRAIN_ALL) and info["settings"]["extra"] == ["inat", "bio"]
    for stage, (ds, sampler) in got.items():
        assert sampler.recs == TRAIN_ALL
        view, drawn = ds.cache, set()
        for n, batch in enumerate(sampler):
            for item in batch:
                rows, i = item[0], item[3]
                owners = {view.row_rec[r] for r in rows}
                assert owners == {sampler.recs[i]} and view.part[sampler.recs[i]] == "train"
                drawn |= owners
                if n < 10:
                    ds[item]
        assert drawn == set(TRAIN_ALL), stage              # every train recording is drawn, and nothing else
    assert fetched and fetched <= set(TRAIN_ALL) and not fetched & HELD


def test_prior_and_pass_length_come_from_exactly_the_training_rows(caches, tmp_path):
    _, info = loaders(argv(caches, tmp_path / "r"))
    # a: XC1 XC5 IN1 BA1; b: XC2 IN2 BA2; c: XC3 ECO1 ECO2 BA3; the dev, ECO-test and val rows count for nothing
    assert np.allclose(info["prior"], np.array([4, 3, 4]) / 11)
    windows = sum(v[1] for src in (V3, ECO, INAT, BIO) for v in src.values() if v[0] == "train")
    assert info["train_windows"] == windows == 32
    assert info["settings"]["pass_batches"] == math.ceil(windows / (fl.W * 2))
    assert info["species"]["species"] == SPECIES and info["val_recordings"] == 1
    assert info["train_ids_sha"] == fe.ids_sha(TRAIN_ALL) and info["left_out"] == {"no_temperature": 0, "lossy": 0}
    assert set(info["extra_caches"]) == {"inat", "bio"}
    assert {"inat_index_sha", "inat_records_sha", "bio_meta_sha"} <= set(info["fingerprints"])


@pytest.mark.parametrize("task", ["both", "temperature"])
def test_temperature_tasks_draw_only_labelled_lossless_extras(caches, tmp_path, task, capsys):
    got, info = loaders(argv(caches, tmp_path / "r", task=task, eco=False, extras=("bio",)))
    want = ["BA1", "XC1", "XC2", "XC3", "XC5"]                  # BA2 has no temperature, BA3 is lossy
    assert all(sampler.recs == want for _, sampler in got.values())
    assert info["train_recordings"] == 5 and info["left_out"] == {"no_temperature": 1, "lossy": 1}
    assert info["extra_counts"] == {"bio": {"used": 1, "no_temperature": 1, "lossy": 1, "excluded": 0}}
    assert "extra cache bio: 1 recordings used, 1 left out for no temperature, 1 left out as lossy" \
        in capsys.readouterr().out
    assert np.allclose(info["prior"], np.array([3, 1, 1]) / 5)
    assert info["train_windows"] == 17 and info["train_ids_sha"] == fe.ids_sha(want)
    rec = records()
    labels = [["BA1", 22.5, "a", "F"]] + [[k, rec[k]["y"], rec[k]["species"], rec[k]["family"]]
                                          for k in ("XC1", "XC2", "XC3", "XC5", "XC4")]
    assert info["fingerprints"]["labels_sha"] == tf._sha(json.dumps(labels).encode())   # BA1's own temperature


# lossy and lossless rows, each with and without a temperature
WXL = {"WL1": ("train", 3, "a", "wa", 0, 19.0), "WL2": ("train", 2, "b", "wb", 0, None),
       "WL3": ("train", 2, "c", "wc", 1, 21.0), "WL4": ("train", 1, "b", "wd", 1, None)}
V3_TRAIN = ["XC1", "XC2", "XC3", "XC5"]
WXL_OFF, WXL_ON = ["WL3"] + V3_TRAIN, ["WL1", "WL3"] + V3_TRAIN


@pytest.fixture(scope="module")
def wxl(caches):
    return dict(caches, wxl=extra_cache(caches["root"] / "wxl", WXL, 4))


def wxl_argv(wxl, out, task, more=()):
    return argv(wxl, out, task=task, eco=False, extras=("wxl",), more=more)


@pytest.mark.parametrize("task", ["both", "temperature"])
def test_temp_lossy_adds_the_lossy_extras_that_carry_a_temperature(wxl, tmp_path, task, capsys):
    got, info = loaders(wxl_argv(wxl, tmp_path / "off", task))
    assert all(sampler.recs == WXL_OFF for _, sampler in got.values())
    assert info["left_out"] == {"no_temperature": 2, "lossy": 1} and "temp_lossy" not in info["settings"]
    capsys.readouterr()
    got, info = loaders(wxl_argv(wxl, tmp_path / "on", task, ["--temp-lossy"]))
    assert all(sampler.recs == WXL_ON for _, sampler in got.values())   # WL2 is lossy too, with no temperature
    assert info["train_recordings"] == 6 and info["left_out"] == {"no_temperature": 2, "lossy": 0}
    assert info["extra_counts"] == {"wxl": {"used": 2, "no_temperature": 2, "lossy": 0, "excluded": 0}}
    assert "extra cache wxl: 2 recordings used, 2 left out for no temperature, 0 left out as lossy" \
        in capsys.readouterr().out
    assert info["settings"]["temp_lossy"] is True and info["train_ids_sha"] == fe.ids_sha(WXL_ON)
    assert np.allclose(info["prior"], np.array([3, 1, 2]) / 6) and info["train_windows"] == 19
    for more, kinds in (([], "lossless recordings"), (["--temp-lossy"], "recordings")):
        with pytest.raises(SystemExit, match=f"inat contributes no recording .* draws only {kinds} with a temp"):
            tf.main(argv(wxl, tmp_path / "e", task=task, eco=False, more=more), records=records())


def test_temp_lossy_is_off_unless_given_and_changes_no_naming_list(wxl):
    joint = fe.Joint(wxl["v3"], with_eco=False, extras=[("wxl", wxl["wxl"])])
    for task in fe.TEMPERATURE_TASKS:
        assert fe.train_recordings(joint, task)[0] == fe.train_recordings(joint, task, (), False)[0] == WXL_OFF
        assert fe.train_recordings(joint, task, ["WL1"], True)[0] == WXL_OFF
    every = sorted([*WXL, *V3_TRAIN])
    assert fe.train_recordings(joint, "naming", (), True) == fe.train_recordings(joint, "naming")
    assert fe.train_recordings(joint, "naming")[0] == every


def test_load_net_rebuilds_the_train_list_with_the_runs_own_temp_lossy(wxl, tmp_path):
    args = wxl_argv(wxl, tmp_path / "on", "temperature", ["--pass-batches", "2", "--no-val", "--temp-lossy"])
    assert tf.main(args, records=records()) == "done"
    assert ss.load_net(tmp_path / "on", "cpu")[3] == WXL_ON
    on = json.loads((tmp_path / "on" / "run.json").read_text())
    _, old = loaders(wxl_argv(wxl, tmp_path / "off", "temperature"))    # run.json as written before the option
    assert "temp_lossy" not in old["settings"]
    stripped = {**on, "settings": {k: v for k, v in on["settings"].items() if k != "temp_lossy"}}
    flipped = {**old, "settings": {**old["settings"], "temp_lossy": True}}
    for name, info, want in (("old", old, WXL_OFF), ("stripped", stripped, None), ("flipped", flipped, None)):
        copy = tmp_path / name
        copy.mkdir()
        (copy / "run.json").write_text(json.dumps(info))
        (copy / "last.pt").symlink_to(tmp_path / "on" / "last.pt")
        if want:
            assert ss.load_net(copy, "cpu")[3] == want
        else:
            with pytest.raises(SystemExit, match="no longer give the train list"):
                ss.load_net(copy, "cpu")


def test_resume_refuses_a_changed_temp_lossy(wxl, tmp_path):
    # a naming run draws the same rows either way, so only the saved setting can tell
    args = wxl_argv(wxl, tmp_path / "r", "naming", ["--pass-batches", "2", "--no-val", "--ckpt-every", "1"])
    assert tf.main(args + ["--stop-after", "1"], records=records()) == "stopped"
    with pytest.raises(SystemExit, match="settings changed"):
        tf.main(args + ["--resume", "--temp-lossy"], records=records())


def test_eco_stays_naming_only(caches, tmp_path):
    for task in ("both", "temperature"):
        with pytest.raises(SystemExit):
            tf.main(argv(caches, tmp_path / task, task=task), records=records())


def test_exclude_ids_removes_exactly_the_listed_recordings(caches, tmp_path, capsys):
    ids = tmp_path / "ids.txt"
    ids.write_text("# not measurements\nXC5\nBA1\nXC4\nZZ9\n")       # a val id and an unknown id change nothing
    got, info = loaders(argv(caches, tmp_path / "r", more=["--exclude-ids", str(ids)]))
    assert "exclusion list: 4 ids, 2 left out of training, 2 ignored (not training recordings)" \
        in capsys.readouterr().out
    want = [k for k in TRAIN_ALL if k not in ("XC5", "BA1")]
    assert all(sampler.recs == want for _, sampler in got.values())
    assert info["excluded"]["removed"] == ["BA1", "XC5"] and info["excluded"]["listed"] == 4
    assert info["train_recordings"] == len(TRAIN_ALL) - 2 and info["val_recordings"] == 1
    assert np.allclose(info["prior"], np.array([2, 3, 4]) / 9)
    assert info["train_windows"] == 32 - 2 - 3 and info["train_ids_sha"] == fe.ids_sha(want)
    rec = records()
    kept = [rec[k] for k in ("XC1", "XC2", "XC3")]                  # the species bases leave XC5's label out
    assert info["species"]["base"] == species_table(kept, {r["recording_id"]: r["y"] for r in kept})["base"]
    assert info["species"]["species"] == SPECIES and "exclude_sha" in info["settings"]


def test_exclude_ids_on_the_plain_cache(caches, tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("XC5\n")
    got, info = loaders(argv(caches, tmp_path / "r", task="both", eco=False, extras=(),
                             more=["--exclude-ids", str(ids)]))
    assert all(sampler.recs == ["XC1", "XC2", "XC3"] for _, sampler in got.values())
    assert np.allclose(info["prior"], np.array([1, 1, 1]) / 3) and info["train_windows"] == 12
    assert "extra_caches" not in info and "extra" not in info["settings"]


def test_exclusion_refusals(caches, tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("XC2\n")                                         # fold-1 train's only recording of species b
    with pytest.raises(SystemExit, match="empties"):
        tf.main(argv(caches, tmp_path / "a", more=["--exclude-ids", str(ids)]), records=records())
    ids.write_text("XC4\nZZ9\n")
    with pytest.raises(SystemExit, match="names no training recording"):
        tf.main(argv(caches, tmp_path / "b", more=["--exclude-ids", str(ids)]), records=records())


def test_runs_without_the_new_options_keep_their_run_json_keys(caches, tmp_path):
    _, info = loaders(argv(caches, tmp_path / "r", extras=()))
    assert not {"extra_caches", "excluded", "train_ids_sha", "left_out"} & set(info)
    assert not {"extra", "exclude_sha"} & set(info["settings"])
    assert set(info["fingerprints"]) == {"code_sha", "meta_sha", "index_sha", "labels_sha", "eco_meta_sha",
                                         "eco_index_sha"}


def test_eco_row_outside_eco_train_is_refused_even_if_the_index_calls_it_train(caches, tmp_path):
    rec = records()
    rec["ECO1"]["eco_part"] = "test"
    with pytest.raises(SystemExit, match="ECO1 .eco. is not a training recording"):
        tf.main(argv(caches, tmp_path / "r"), records=rec)
    with pytest.raises(SystemExit, match="not a training recording"):
        fe.check_train(fe.Joint(caches["v3"], caches["eco"]), ["ECO3"], records())
    with pytest.raises(SystemExit, match="not a training recording"):
        fe.check_train(fe.Joint(caches["v3"], with_eco=False, extras=[("inat", caches["inat"])]), ["IN3"], rec)


def test_species_outside_the_list_in_an_extra_cache_is_refused(caches, tmp_path):
    odd = extra_cache(tmp_path / "odd", {"OD1": ("train", 1, "z", "u9", 1, None)}, 7)
    a = argv(caches, tmp_path / "r", extras=()) + ["--extra-cache", f"odd={odd}"]
    with pytest.raises(SystemExit, match="outside fold-1 train"):
        tf.main(a, records=records())


# ---------- trained runs: loading and the dev scorer ----------

@pytest.fixture(scope="module")
def runs(caches):
    """x: naming on v3 + ECO + inat + bio, with the val read; c: the same without the extras."""
    root, seen = caches["root"], {"predict": [], "rows": set()}
    real_predict, real_raw = tf.predict, fl.Cache.raw_group

    def predict(model, cache, recs, *a, **kw):
        seen["predict"].append(list(recs))
        return real_predict(model, cache, recs, *a, **kw)

    def raw(self, rows):
        seen["rows"].update(self.row_rec[r] for r in rows)
        return real_raw(self, rows)

    tf.predict, fl.Cache.raw_group = predict, raw
    try:
        assert tf.main(argv(caches, root / "x", more=["--pass-batches", "2"]), records=records()) == "done"
    finally:
        tf.predict, fl.Cache.raw_group = real_predict, real_raw
    assert tf.main(argv(caches, root / "c", extras=(), more=["--pass-batches", "2", "--no-val"]),
                   records=records()) == "done"
    return {"x": root / "x", "c": root / "c", "seen": seen}


def test_training_reads_train_and_val_rows_only(runs):
    seen = runs["seen"]
    assert seen["predict"] and all(recs == ["XC4"] for recs in seen["predict"])     # the val read: fold-1 val alone
    assert seen["rows"] <= set(TRAIN_ALL) | {"XC4"} and not seen["rows"] & (HELD - {"XC4"})


def test_load_net_rebuilds_the_run_and_reads_train_rows_only(runs, fetched):
    net, info, joint, train = ss.load_net(runs["x"], "cpu")
    assert train == TRAIN_ALL and list(joint.offset) == ["eco", "inat", "bio"]
    assert np.allclose(net.log_prior.numpy(), np.log(np.array([4, 3, 4]) / 11), atol=1e-6)
    assert fetched and fetched <= set(TRAIN_ALL)                                    # BatchNorm windows
    scorer = ss.load_run(runs["x"], "cpu")
    assert scorer.species == SPECIES and not scorer.training
    assert fetched <= set(TRAIN_ALL)
    _, _, joint_c, train_c = ss.load_net(runs["c"], "cpu")
    assert train_c == [k for k in TRAIN_ALL if k[:2] in ("XC", "EC")] and list(joint_c.offset) == ["eco"]


def test_load_net_refuses_a_changed_extra_cache(runs, caches):
    path = caches["bio"] / "records.csv"
    data = path.read_bytes()
    try:
        path.write_bytes(data.replace(b"Rushmore", b"Someone"))
        with pytest.raises(SystemExit, match="bio_records_sha differs"):
            ss.load_net(runs["x"], "cpu")
    finally:
        path.write_bytes(data)
    info = json.loads((runs["x"] / "run.json").read_text())
    info["excluded"] = {"removed": ["BA1"]}
    copy = runs["x"].parent / "x_edited"
    copy.mkdir(exist_ok=True)
    (copy / "run.json").write_text(json.dumps(info))
    if not (copy / "last.pt").exists():
        (copy / "last.pt").symlink_to(runs["x"] / "last.pt")
    with pytest.raises(SystemExit, match="no longer give the train list"):
        ss.load_net(copy, "cpu")


def dev_args(runs, caches, out, more=()):
    return [f"c={runs['c']}", f"x={runs['x']}", "--dev-cache", str(caches["inat"]), "--prior", "c",
            "--pair", "c,x", "--boot", "40", "--out", str(out), *more]


def test_score_dev_reads_the_dev_part_and_nothing_else(runs, caches, tmp_path, monkeypatch, fetched):
    calls, predicted = [], []
    real_predict = tf.predict
    monkeypatch.setattr(sd.baselines, "check_lock", lambda part: calls.append(part))
    monkeypatch.setattr(tf, "predict", lambda m, c, recs, *a, **kw: predicted.append(list(recs))
                        or real_predict(m, c, recs, *a, **kw))
    res = sd.main(dev_args(runs, caches, tmp_path / "dev.json"))
    assert calls and set(calls) == {"dev"}                              # baselines.check_lock was called
    assert predicted == [DEV, DEV]                                      # one read per run, dev recordings only
    assert fetched <= set(TRAIN_ALL) | set(DEV) and set(DEV) <= fetched
    assert not fetched & {"ECO3", "XC4"}                                # no ECO-test row, no val row
    assert res["n"] == {"recordings": 4, "units": 3, "species": 3, "all_recordings": 4, "lossless_recordings": 2,
                        "lossy_recordings": 2, "all_units": 3, "lossless_units": 2, "lossy_units": 2}
    assert set(res["reads"]) == {"own", "prior_of_c"}
    for block in res["reads"].values():
        assert set(block) == {"all", "lossless", "lossy", "lossy_minus_lossless"}
        assert set(block["all"]) == {"c", "x", "delta"} and set(block["all"]["delta"]) == {"x - c"}
        assert set(block["all"]["x"]) == set(sd.MEASURES)
    saved = sd.load_preds(tmp_path / "dev.npz")
    assert list(saved["ids"]) == DEV and saved["logits"]["x"].shape == (4, 3)
    assert list(saved["unit"]) == ["uc", "ud", "uc", "ue"] and list(saved["lossless"]) == [False, True, True, False]
    prior_c = np.log(np.array([2, 1, 3]) / 6)                           # the control's own train mix
    assert np.allclose(saved["log_prior"]["c"], prior_c, atol=1e-6)
    calls.clear()
    again = sd.main(["--preds", str(tmp_path / "dev.npz"), "--prior", "c", "--pair", "c,x", "--boot", "40",
                     "--out", str(tmp_path / "again.json")])
    assert again["reads"] == res["reads"] and again["n"] == res["n"]
    assert calls == ["dev"] and predicted == [DEV, DEV]                 # the lock again, and no new network read
    with pytest.raises(SystemExit, match="holds a dev read already"):
        sd.main(dev_args(runs, caches, tmp_path / "dev.json"))
    listed = tmp_path / "leave_out.txt"                                 # an exclusion list acts on the read only
    listed.write_text(f"# too close to training\n{DEV[1]}\nNOT_A_DEV_ID\n")
    less = sd.main(["--preds", str(tmp_path / "dev.npz"), "--prior", "c", "--pair", "c,x", "--boot", "40",
                    "--exclude-ids", str(listed), "--out", str(tmp_path / "less.json")])
    assert less["n"]["recordings"] == 3 and less["excluded"]["listed"] == 2 and less["excluded"]["removed"] == 1
    assert list(sd.load_preds(tmp_path / "dev.npz")["ids"]) == DEV      # the saved predictions keep every recording
    listed.write_text("\n".join(DEV))
    with pytest.raises(SystemExit, match="removes every dev recording"):
        sd.main(["--preds", str(tmp_path / "dev.npz"), "--exclude-ids", str(listed), "--out",
                 str(tmp_path / "none.json")])


def test_score_dev_stops_at_the_lock_before_any_read(runs, caches, tmp_path, monkeypatch):
    def locked(part):
        raise SystemExit("refused: locked")

    monkeypatch.setattr(sd.baselines, "check_lock", locked)
    monkeypatch.setattr(ss, "load_net", lambda *a, **kw: pytest.fail("a network was loaded"))
    with pytest.raises(SystemExit, match="locked"):
        sd.main(dev_args(runs, caches, tmp_path / "dev.json"))
    with pytest.raises(SystemExit, match="locked"):
        sd.read_runs([("x", runs["x"])], caches["inat"])
    assert not (tmp_path / "dev.npz").exists()


def test_score_dev_refuses_a_cache_with_eco_part(runs, caches, tmp_path, monkeypatch):
    cols = ["recording_id", "species", "unit", "part", "source", "lossless", "temperature_c", "eco_part"]
    bad = extra_cache(tmp_path / "bad", INAT, 2, columns=cols)
    monkeypatch.setattr(tf, "predict", lambda *a, **kw: pytest.fail("a prediction was made"))
    with pytest.raises(SystemExit, match="eco_part"):
        sd.main([f"c={runs['c']}", "--dev-cache", str(bad), "--out", str(tmp_path / "dev.json")])
    with pytest.raises(SystemExit, match="eco_part"):
        sd.dev_view(caches["v3"], bad)
    assert not (tmp_path / "dev.npz").exists()


def test_predict_dev_refuses_everything_but_inat_dev_recordings(caches, monkeypatch):
    monkeypatch.setattr(tf, "predict", lambda *a, **kw: pytest.fail("a prediction was made"))
    view = sd.dev_view(caches["v3"], caches["inat"])
    assert sd.dev_recordings(view) == DEV
    for recs in (["IN1"], ["XC4"], ["XC1"], DEV + ["IN2"], ["ECO3"]):
        with pytest.raises(SystemExit, match="not iNaturalist dev recordings"):
            sd.predict_dev(None, view, recs)
    with_eco = fe.Joint(caches["v3"], caches["eco"], extras=[("inat", caches["inat"])])
    for recs in (DEV, ["ECO3"], ["ECO1"]):
        with pytest.raises(SystemExit, match="v3's cache and the inat cache only"):
            sd.predict_dev(None, with_eco, recs)
    with_bio = fe.Joint(caches["v3"], with_eco=False, extras=[("inat", caches["inat"]), ("bio", caches["bio"])])
    with pytest.raises(SystemExit, match="v3's cache and the inat cache only"):
        sd.predict_dev(None, with_bio, DEV)


def test_score_dev_refuses_another_build_of_the_inat_cache(runs, caches, tmp_path, monkeypatch):
    monkeypatch.setattr(tf, "predict", lambda *a, **kw: pytest.fail("a prediction was made"))
    moved = dict(INAT, IN1=("val", 3, "a", "ua", 0, None))              # a recording x trained on, now called dev
    other = extra_cache(tmp_path / "inat2", moved, 2)
    with pytest.raises(SystemExit, match="trained on 1 dev recordings"):
        sd.read_runs([("x", runs["x"])], other)
    relinked = extra_cache(tmp_path / "inat3", INAT, 2, IN3={"unit": "ud"})
    with pytest.raises(SystemExit, match="another build of the inat cache"):
        sd.read_runs([("x", runs["x"])], relinked)
    no_dev = extra_cache(tmp_path / "inat4", {k: v for k, v in INAT.items() if v[0] == "train"}, 2)
    with pytest.raises(SystemExit, match="no dev recordings"):
        sd.read_runs([("c", runs["c"])], no_dev)


# ---------- the dev measures ----------

def toy():
    """8 dev recordings of 3 units; species a has 5 recordings from 3 units, b has 3 from 2."""
    species = np.array(list("aaaaabbb"))
    unit = np.array(["u1", "u1", "u1", "u2", "u3", "u1", "u2", "u2"])
    lossless = np.array([1, 0, 0, 1, 1, 0, 1, 0], bool)
    hit = {"m": np.array([1, 1, 0, 0, 1, 0, 1, 1], bool), "k": np.array([1, 0, 0, 1, 1, 1, 0, 0], bool)}
    true = np.array([0 if s == "a" else 1 for s in species])
    logits = {n: np.where(np.arange(2)[None, :] == np.where(h, true, 1 - true)[:, None], 2.0, 0.0).astype(np.float32)
              for n, h in hit.items()}
    return {"ids": np.array([f"r{i}" for i in range(8)]), "species": species, "unit": unit, "lossless": lossless,
            "source": np.array(["s"] * 8), "species_list": np.array(["a", "b"]), "logits": logits,
            "log_prior": {"m": np.zeros(2, np.float32), "k": np.zeros(2, np.float32)}}, hit


def test_scored_species_rule():
    p, _ = toy()
    assert sd.scored_species(p["species"], p["unit"]) == ["a"]                     # b: 3 recordings, 2 units
    assert sd.scored_species(p["species"], p["unit"], 3, 2) == ["a", "b"]
    four_units = np.array(["u1", "u2", "u3", "u4", "u5", "u1", "u1", "u1"])
    assert sd.scored_species(np.array(list("aaaabbbb")), four_units) == []         # 4 recordings each
    two_units = np.array(["u1"] * 4 + ["u2"] + ["u3"] * 3)
    assert sd.scored_species(np.array(list("aaaaabbb")), two_units) == []          # a: 5 recordings, 2 units


def test_measures_by_hand():
    p, hit = toy()
    res = sd.reads(p, pairs=[("k", "m")], n=20)
    m, k = res["reads"]["own"]["all"]["m"], res["reads"]["own"]["all"]["k"]
    assert m["top1"]["value"] == 0.625 and k["top1"]["value"] == 0.5
    # units: u1 holds r0 r1 r2 r5, u2 holds r3 r6 r7, u3 holds r4
    assert m["recordist_top1"]["value"] == round((2 / 4 + 2 / 3 + 1) / 3, 4)
    assert k["recordist_top1"]["value"] == round((2 / 4 + 1 / 3 + 1) / 3, 4)
    assert m["species_top1"]["value"] == 0.6 and k["species_top1"]["value"] == 0.6    # species a alone: 3 of 5
    assert res["species_scored"] == {"all": ["a"], "lossless": [], "lossy": []}
    assert res["reads"]["own"]["all"]["delta"]["m - k"]["recordist_top1"]["value"] == round(1 / 9, 4)
    lossless = res["reads"]["own"]["lossless"]["m"]                     # r0 r3 r4 r6: u1 1/1, u2 1/2, u3 1/1
    assert lossless["recordist_top1"]["value"] == round(2.5 / 3, 4) and lossless["species_top1"]["value"] is None
    lossy = res["reads"]["own"]["lossy"]                                # r1 r2 r5 r7: u1 r1 r2 r5, u2 r7
    assert lossy["m"]["recordist_top1"]["value"] == round((1 / 3 + 1) / 2, 4)
    gap = res["reads"]["own"]["lossy_minus_lossless"]["m - k"]["recordist_top1"]["value"]
    want = ((1 / 3 + 1) / 2 - (1 / 3 + 0) / 2) - (2.5 / 3 - (1 + 1 / 2 + 1) / 3)
    assert gap == round(want, 4)
    assert res["n"]["units"] == 3 and res["n"]["lossless_recordings"] == 4 and res["boot"] == 20


def test_bootstrap_is_paired_and_matches_a_plain_resample():
    p, hit = toy()
    n, seed = 60, 3
    res = sd.reads(p, pairs=[("k", "m")], n=n, seed=seed)
    units = sorted(set(p["unit"]))
    rng = np.random.default_rng(seed)
    draws = {"m": [], "k": [], "sp": []}
    for _ in range(n):
        picked = [units[i] for i in rng.integers(0, len(units), len(units))]
        for name in ("m", "k"):
            draws[name].append(np.mean([hit[name][p["unit"] == u].mean() for u in picked]))
        ok = np.concatenate([hit["m"][(p["unit"] == u) & (p["species"] == "a")] for u in picked])
        draws["sp"].append(ok.mean() if len(ok) else np.nan)
    ci = lambda v: [round(float(np.nanpercentile(v, c)), 4) for c in (2.5, 97.5)]  # noqa: E731
    own = res["reads"]["own"]["all"]
    near = lambda a, b: a == pytest.approx(b, abs=2e-4)  # noqa: E731
    assert near(own["m"]["recordist_top1"]["ci"], ci(draws["m"]))
    assert near(own["delta"]["m - k"]["recordist_top1"]["ci"], ci(np.array(draws["m"]) - np.array(draws["k"])))
    assert near(own["m"]["species_top1"]["ci"], ci(draws["sp"]))
    two = sd.reads(p, pairs=[("k", "m"), ("m", "k")], n=n, seed=seed)["reads"]["own"]["all"]["mean_delta"]
    assert two["recordist_top1"] == {"value": 0.0, "ci": [0.0, 0.0]}       # the two pairs cancel in every draw


def test_prior_swap_changes_the_read_and_names_are_checked():
    p, _ = toy()
    p["log_prior"]["k"] = np.array([0.0, 5.0], np.float32)          # k's prior makes every recording read as b
    res = sd.reads(p, priors=["k"], n=10)
    assert set(res["reads"]) == {"own", "prior_of_k"}
    assert res["reads"]["prior_of_k"]["all"]["m"]["top1"]["value"] == 0.375          # the 3 recordings of b
    assert res["reads"]["own"]["all"]["m"]["top1"]["value"] == 0.625
    assert res["reads"]["own"]["all"]["k"] == res["reads"]["prior_of_k"]["all"]["k"]
    with pytest.raises(SystemExit):
        sd.reads(p, priors=["z"], n=10)
    with pytest.raises(SystemExit):
        sd.reads(p, pairs=[("m", "z")], n=10)
    logits = np.array([[1.0, 1.0], [0.0, 2.0]], np.float32)
    assert list(sd.correct(logits, np.zeros(2), np.array([0, 0]))) == [True, False]  # a tie counts as correct
    assert list(sd.correct(logits, np.array([3.0, 0.0]), np.array([0, 0]))) == [True, True]


# ---------- ids that belong to fold-1 or ECOSoundSet ----------

def fold1_ids(split):
    """The first id of the real fold-1 split file with this split value (ids only; no label is read)."""
    with open(ROOT / "data" / "splits" / "exp1_fold1.csv", newline="") as f:
        return next(r["recording_id"] for r in csv.DictReader(f) if r["split"] == split)


@pytest.mark.parametrize("split", ["test", "val", "dropped", "train"])
def test_a_fold1_id_in_an_extra_cache_is_refused(caches, tmp_path, split):
    k = fold1_ids(split)
    root = extra_cache(tmp_path / "xc", {k: ("train", 2, "a", "Someone", 1, None)}, 9)
    with pytest.raises(SystemExit, match=f"refused: extra cache xc .*{k}"):
        fe.Joint(caches["v3"], with_eco=False, extras=[("xc", root)])
    with pytest.raises(SystemExit, match="refused: extra cache xc"):
        tf.main(argv(caches, tmp_path / "r", eco=False, extras=()) + ["--extra-cache", f"xc={root}"],
                records=records())
    assert not (tmp_path / "r" / "run.json").exists()


def test_an_ecosoundset_id_in_an_extra_cache_is_refused(caches, tmp_path, monkeypatch):
    eco = tmp_path / "eco_records.csv"
    eco.write_text("recording_id,eco_part\nECO9,test\nECO8,train\n")
    monkeypatch.setattr(fe, "ECO_RECORDS", eco)
    for k in ("ECO9", "ECO8"):                                      # no ECO cache in the view to collide with
        root = extra_cache(tmp_path / k, {k: ("train", 2, "a", "Someone", 1, None)}, 9)
        with pytest.raises(SystemExit, match=f"refused: extra cache xc .*{k}"):
            fe.Joint(caches["v3"], with_eco=False, extras=[("xc", root)])
    fe.Joint(caches["v3"], with_eco=False, extras=[("bio", caches["bio"])])


def test_an_extra_record_never_replaces_a_record_the_trainer_already_has(caches, tmp_path):
    rec = records()
    rec["BA1"] = dict(rec["XC1"], recording_id="BA1")
    with pytest.raises(SystemExit, match="refused: .*BA1"):
        tf.main(argv(caches, tmp_path / "r"), records=rec)


# ---------- loading a run: every cache must be the one it trained on ----------

@pytest.mark.parametrize("run, cache, file, key", [
    ("c", "eco", "index.csv", "eco_index_sha"), ("c", "eco", "meta.json", "eco_meta_sha"),
    ("x", "v3", "meta.json", "meta_sha"), ("c", "v3", "index.csv", "index_sha")])
def test_load_net_refuses_a_changed_v3_or_eco_cache(runs, caches, fetched, run, cache, file, key):
    p = caches[cache] / file
    data = p.read_bytes()
    try:
        if file == "index.csv":                         # a held row is now called train
            held = b",ECO3,val," if cache == "eco" else b",XC4,val,"
            assert held in data
            p.write_bytes(data.replace(held, held.replace(b"val", b"train")))
        else:
            meta = json.loads(data)
            meta["norm"]["spec_mean"] = [50.0, 50.0]
            p.write_text(json.dumps(meta))
        with pytest.raises(SystemExit, match=f"{key} differs"):
            ss.load_net(runs[run], "cpu")
        with pytest.raises(SystemExit, match=f"{key} differs"):
            ss.load_run(runs[run], "cpu")
    finally:
        p.write_bytes(data)
    assert not fetched                                  # refused before any cache row was read
    ss.load_net(runs[run], "cpu")


@pytest.mark.parametrize("key", ["meta_sha", "index_sha", "eco_meta_sha", "eco_index_sha", "bio_records_sha"])
def test_load_net_refuses_a_run_without_a_fingerprint(runs, key):
    p = runs["x"] / "run.json"
    data = p.read_bytes()
    info = json.loads(data)
    del info["fingerprints"][key]
    try:
        p.write_text(json.dumps(info))
        with pytest.raises(SystemExit, match=f"no {key}"):
            ss.load_net(runs["x"], "cpu")
    finally:
        p.write_bytes(data)


def test_load_for_scoring_refuses_runs_that_need_their_own_train_mix(runs, caches, tmp_path, fetched):
    """flagship.load_for_scoring recomputes BatchNorm on the plain cache's train part: wrong for a run with an
    ECOSoundSet cache, extra caches or an exclusion list, which score_split.load_run loads."""
    ids = tmp_path / "ids.txt"
    ids.write_text("XC5\n")
    plain = argv(caches, tmp_path / "e", task="both", eco=False, extras=(), more=["--pass-batches", "2", "--no-val"])
    assert tf.main(plain + ["--exclude-ids", str(ids)], records=records()) == "done"
    fetched.clear()
    for folder in (runs["x"], runs["c"], tmp_path / "e"):
        with pytest.raises(SystemExit, match="score_split.load_run"):
            fl.load_for_scoring(folder / "last.pt", "cpu")
        with pytest.raises(SystemExit, match="score_split.load_run"):
            fl.load_for_scoring(folder / "last.pt", "cpu", cache=fl.Cache(caches["v3"]))
    assert not fetched                                  # refused before any BatchNorm read
    assert ss.load_run(tmp_path / "e", "cpu").species == SPECIES
    assert fetched and fetched <= {"XC1", "XC2", "XC3"} # the excluded XC5 is not in the run's train mix
    assert tf.main([a if a != str(tmp_path / "e") else str(tmp_path / "p") for a in plain],
                   records=records()) == "done"
    assert fl.load_for_scoring(tmp_path / "p" / "last.pt", "cpu").species == SPECIES   # a plain run still loads


# ---------- units: dev observers are never train recordists, and one person is one unit ----------

def test_a_dev_unit_that_is_a_train_unit_of_an_extra_cache_is_refused(caches, tmp_path):
    v3 = fl.Cache(caches["v3"])
    same = extra_cache(tmp_path / "same", INAT, 2, IN3={"unit": "ua"})              # IN1 (train) is unit ua
    other = extra_cache(tmp_path / "other", INAT, 2, IN6={"unit": "Rolfe"})         # bio's train unit Rolfe
    for extras in ([("inat", same)], [("inat", other), ("bio", caches["bio"])],
                   [("bio", caches["bio"]), ("inat", other)]):
        with pytest.raises(SystemExit, match="refused: .*dev unit"):
            fe.Joint(v3, with_eco=False, extras=extras)
    with pytest.raises(SystemExit, match="refused: .*dev unit"):
        sd.dev_view(caches["v3"], same)
    fe.Joint(v3, with_eco=False, extras=[("inat", other)])                         # no bio cache, no clash


def test_extra_units_are_compared_with_each_other_as_written(caches, tmp_path):
    """Logins that differ only by digits, case or punctuation are different people: the selection step gives one
    string per person, so one string in dev and in train is refused and anything else is accepted."""
    v3 = fl.Cache(caches["v3"])
    logins = extra_cache(tmp_path / "logins", INAT, 2, IN1={"unit": "john1"}, IN2={"unit": "john_2"},
                         IN3={"unit": "john2"}, IN4={"unit": "John1"}, IN5={"unit": "john2"}, IN6={"unit": "john"})
    j = fe.Joint(v3, with_eco=False, extras=[("inat", logins), ("bio", caches["bio"])])
    assert j.recordings("inat_dev") == DEV and sd.dev_recordings(sd.dev_view(caches["v3"], logins)) == DEV
    got, info = loaders(argv(dict(caches, inat=logins), tmp_path / "r"))
    assert info["train_recordings"] == len(TRAIN_ALL) and info["units_linked"] == {"units": 0, "recordings": 0}
    same = extra_cache(tmp_path / "same", INAT, 2, IN1={"unit": "john1"}, IN3={"unit": "john1"})
    with pytest.raises(SystemExit, match=r"refused: 1 dev units .*\['john1'\]"):
        fe.Joint(v3, with_eco=False, extras=[("inat", same)])


def test_a_dev_unit_that_is_a_train_recordist_is_refused(caches, tmp_path):
    fold1 = extra_cache(tmp_path / "fold1", INAT, 2, IN6={"unit": "ana gomez"})
    eco = extra_cache(tmp_path / "eco", INAT, 2, IN3={"unit": "ECOLOGIST"}, IN5={"unit": "ECOLOGIST"})
    rec = records()
    rec["XC2"]["person"], rec["ECO2"]["person"] = "Ana Gómez", "Ecologist"
    for root, with_eco in ((fold1, False), (fold1, True), (eco, True)):
        fe.Joint(caches["v3"], caches["eco"], with_eco=with_eco, extras=[("inat", root)])   # the view alone cannot see it
        with pytest.raises(SystemExit, match="refused: .*dev unit"):
            tf.main(argv(dict(caches, inat=root), tmp_path / "r", eco=with_eco, extras=("inat",)), records=rec)
    assert not (tmp_path / "r" / "run.json").exists()
    loaders(argv(dict(caches, inat=eco), tmp_path / "ok", eco=False, extras=("inat",)), rec)   # ECO2 not in the run


def test_an_extra_unit_that_is_a_train_recordist_is_drawn_as_that_person(caches, tmp_path):
    rec = records()
    rec["XC1"]["person"] = rec["XC5"]["person"] = "Balthasar Oré"
    rec["ECO1"]["person"] = "Rolfe"
    xc = extra_cache(tmp_path / "xc", BIO, 3, BA1={"unit": "balthasarore"}, BA2={"unit": "balthasarore"},
                     BA3={"unit": "rolfe"})
    c = dict(caches, xc=xc)
    args = argv(c, tmp_path / "r", extras=("inat", "xc"), more=["--draws", "recordist"])
    got, info = loaders(args, rec)
    assert info["units_linked"] == {"units": 2, "recordings": 3}
    sampler = got[3][1]
    assert sampler.mode == "recordist"
    groups = sorted(sorted(sampler.recs[i] for i in g) for g in sampler.sp_recs)
    assert ["BA1", "BA2", "XC1", "XC5"] in groups and ["BA3", "ECO1"] in groups    # one person, one draw unit
    assert len(groups) == 2 + len({"pXC2", "pXC3", "pECO2", "ua", "ub"})
    plain, info = loaders(argv(caches, tmp_path / "p", more=["--draws", "recordist"]), rec)
    assert info["units_linked"] == {"units": 1, "recordings": 2}                   # bio's Rolfe and ECO1's Rolfe
    assert "units_linked" not in loaders(argv(caches, tmp_path / "n", extras=()), rec)[1]


@pytest.mark.parametrize("task", ["both", "temperature"])
def test_a_temperature_run_stops_when_an_extra_cache_gives_it_nothing(caches, tmp_path, task, capsys):
    """No inat recording has a temperature, so a temperature run with the inat cache would train on none of it."""
    with pytest.raises(SystemExit, match="extra cache inat contributes no recording"):
        tf.main(argv(caches, tmp_path / "r", task=task, eco=False), records=records())
    out = capsys.readouterr().out
    assert "extra cache inat: 0 recordings used, 2 left out for no temperature, 0 left out as lossy" in out
    assert "extra cache bio: 1 recordings used" in out and not (tmp_path / "r" / "run.json").exists()
    ids = tmp_path / "ids.txt"
    ids.write_text("BA1\n")                                         # bio's only labelled lossless recording
    with pytest.raises(SystemExit, match="extra cache bio contributes no recording"):
        tf.main(argv(caches, tmp_path / "x", task=task, eco=False, extras=("bio",),
                     more=["--exclude-ids", str(ids)]), records=records())
    _, info = loaders(argv(caches, tmp_path / "n"))                  # a naming run takes every train recording
    assert info["extra_counts"] == {"inat": {"used": 2, "no_temperature": 0, "lossy": 0, "excluded": 0},
                                    "bio": {"used": 3, "no_temperature": 0, "lossy": 0, "excluded": 0}}
    assert "extra_counts" not in loaders(argv(caches, tmp_path / "p", extras=()))[1]


# ---------- what is checked when a view is built ----------

def test_cache_arrays_are_checked_against_the_index_when_the_view_is_built(caches, tmp_path, fetched):
    import shutil
    v3 = fl.Cache(caches["v3"])
    short = extra_cache(tmp_path / "short", BIO, 3)
    np.save(short / "spec.npy", np.load(short / "spec.npy")[:4])            # 7 index rows, 4 stored
    with pytest.raises(SystemExit, match="cache bio: spec.npy"):
        fe.Joint(v3, with_eco=False, extras=[("bio", short)])
    with pytest.raises(SystemExit, match="cache bio: spec.npy"):
        tf.main(argv(dict(caches, bio=short), tmp_path / "r", eco=False, extras=("bio",)), records=records())
    assert not (tmp_path / "r" / "run.json").exists()
    narrow = extra_cache(tmp_path / "narrow", BIO, 3)
    np.save(narrow / "env.npy", np.load(narrow / "env.npy")[:, :, :100])
    with pytest.raises(SystemExit, match="cache bio: env.npy"):
        fe.Joint(v3, with_eco=False, extras=[("bio", narrow)])
    for name in ("eco", "v3"):                                              # the other caches of a view too
        copy = shutil.copytree(caches[name], tmp_path / name)
        np.save(copy / "env.npy", np.load(copy / "env.npy")[:-1])
        with pytest.raises(SystemExit, match=f"cache {name}: env.npy"):
            fe.Joint(copy if name == "v3" else v3, copy if name == "eco" else caches["eco"])
    gap = extra_cache(tmp_path / "gap", BIO, 3)
    index = (gap / "index.csv").read_text().splitlines()
    (gap / "index.csv").write_text("\n".join(index[:-1] + [index[-1].replace("6,BA3", "5,BA3", 1)]) + "\n")
    with pytest.raises(SystemExit, match="cache bio: index.csv"):
        fe.Joint(v3, with_eco=False, extras=[("bio", gap)])
    assert not fetched


def test_every_extra_row_must_name_a_listed_species(caches, tmp_path):
    odd = extra_cache(tmp_path / "inat", INAT, 2, IN4={"species": "z"})     # a dev row: never drawn, still checked
    with pytest.raises(SystemExit, match=r"extra cache rows name species outside fold-1 train's list: \['z'\]"):
        tf.main(argv(dict(caches, inat=odd), tmp_path / "r"), records=records())
    assert not (tmp_path / "r" / "run.json").exists()


# ---------- the dev scorer reads finished runs with finite logits ----------

def test_score_dev_refuses_a_run_that_did_not_finish(runs, caches, tmp_path, fetched):
    import torch
    part = tmp_path / "part"
    args = argv(caches, part, extras=(), more=["--pass-batches", "2", "--no-val", "--stop-after", "3"])
    assert tf.main(args, records=records()) == "stopped"                # stopped inside stage 2
    ck = torch.load(part / "last.pt", map_location="cpu", weights_only=False)
    assert (ck["stage"], ck["pass"]) == (1, 0) and ck["info"]["settings"]["passes"] == [1, 1, 1]
    fetched.clear()
    with pytest.raises(SystemExit, match="part.* did not finish"):
        sd.read_runs([("part", part)], caches["inat"])
    with pytest.raises(SystemExit, match="did not finish"):             # checked for every run before any read
        sd.main([f"c={runs['c']}", f"part={part}", "--dev-cache", str(caches["inat"]), "--boot", "10",
                 "--out", str(tmp_path / "dev.json")])
    assert not fetched and not (tmp_path / "dev.npz").exists()
    assert sd.final_pass([4, 4, 10]) == (3, 9) and sd.final_pass([2, 3, 0]) == (2, 2)
    assert sd.final_pass(3) == (None, 2)                                # a finetune_eco run: passes, no stages
    bare = tmp_path / "bare"
    bare.mkdir()
    torch.save({k: v for k, v in ck.items() if k not in ("stage", "pass")}, bare / "last.pt")
    with pytest.raises(SystemExit, match="did not finish"):
        sd.check_finished(bare)
    sd.check_finished(runs["x"])
    sd.check_finished(runs["c"])


def test_correct_needs_finite_logits_and_ranks_as_argmax():
    true = np.array([0, 1, 2])
    with pytest.raises(SystemExit, match="not finite"):
        sd.correct(np.full((3, 4), np.nan, np.float32), np.zeros(4), true)
    bad = np.zeros((3, 4), np.float32)
    bad[1, 2] = np.inf
    with pytest.raises(SystemExit, match="not finite"):
        sd.correct(bad, np.zeros(4), true)
    logits = np.array([[1.0, 1.0, 0.0, 0.0],        # a tie between 0 and 1: the first index is the answer
                       [1.0, 1.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0, 0.0],        # all equal: species 0 is the answer, not species 2
                       [0.0, 3.0, 2.0, 0.0]], np.float32)
    true = np.array([0, 1, 2, 1])
    got = sd.correct(logits, np.zeros(4), true)
    assert list(got) == [True, False, False, True]
    arr = {"species_list": list("abcd"), "logits": logits, "log_prior": np.zeros(4),
           "species": np.array(list("abcd"))[true]}
    assert list(got) == list(tf.correct(arr))                           # the trainer's own val scorer
    assert list(sd.correct(logits, np.array([0.0, 0.5, 0.0, 0.0]), true)) == [False, True, False, True]


# ---------- smaller guards ----------

@pytest.mark.parametrize("value", ["55", "-3", "50.1", "-0.5", "nan", "inf"])
def test_an_implausible_temperature_in_an_extra_cache_is_refused(caches, tmp_path, value):
    root = extra_cache(tmp_path / "bio", BIO, 3, BA1={"temperature_c": value})
    with pytest.raises(SystemExit, match="extra cache bio: BA1 has the temperature"):
        fe.Joint(caches["v3"], with_eco=False, extras=[("bio", root)])


def test_temperatures_from_0_to_50_are_taken(caches, tmp_path):
    for n, value in enumerate(("0", "50", "22.5", " 31 ", "")):
        root = extra_cache(tmp_path / f"bio{n}", BIO, 3, BA1={"temperature_c": value})
        y = fe.Joint(caches["v3"], with_eco=False, extras=[("bio", root)]).extra_records["BA1"]["y"]
        assert math.isnan(y) if not value else y == float(value)


def test_the_code_hash_covers_the_view_and_the_data_paths(tmp_path, monkeypatch):
    assert {"model/finetune_eco.py", "model/paths.py"} <= set(tf.CODE)
    for name in tf.CODE:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    monkeypatch.setattr(tf, "ROOT", tmp_path)
    before = tf.code_sha()
    for name in ("model/finetune_eco.py", "model/paths.py"):
        with open(tmp_path / name, "a") as f:
            f.write("# changed\n")
        after = tf.code_sha()
        assert after != before
        before = after


# ---------- the last gate: no extra recording by a held recordist ----------

def test_an_extra_recording_by_a_held_recordist_is_refused(caches, tmp_path, monkeypatch):
    rec = records()
    rec["XC4"]["person"] = "Valérie Held"                           # fold-1 val, in the v3 cache
    rec["ECO3"]["person"] = "E. Tester"                             # ECO-test, in the records the trainer holds
    rec["XT1"] = dict(rec["XC1"], recording_id="XT1", person="Tess Ter", y=None)   # a fold-1 test row
    split = tmp_path / "split.csv"
    split.write_text("recording_id,split,drop_reason\nXT1,test,\nXD1,dropped,x\n")
    eco = tmp_path / "eco_records.csv"                              # ECO rows the run itself does not load
    eco.write_text("recording_id,recordist,eco_part\nECO9,Eve Outside,test\nECO8,Tom Train,train\n")
    monkeypatch.setattr(fe, "SPLIT", split)
    monkeypatch.setattr(fe, "ECO_RECORDS", eco)

    def run(name, out, eco_cache=True, **units):
        base = INAT if name == "inat" else BIO
        root = extra_cache(tmp_path / f"{name}_{out}", base, 4, **{k: {"unit": u} for k, u in units.items()})
        return tf.main(argv(dict(caches, **{name: root}), tmp_path / out, eco=eco_cache,
                            more=["--pass-batches", "1", "--no-val", "--passes", "0,0,1"]), records=rec)

    planted = [("bio", "a", True, {"BA1": "valerieheld"}),          # a train row by the val recordist
               ("bio", "b", False, {"BA2": "VALERIE HELD"}),
               ("inat", "c", True, {"IN4": "Valerie-Held"}),         # a dev row counts too
               ("bio", "d", True, {"BA3": "etester"}),               # ECO-test, from the trainer's records
               ("bio", "e", False, {"BA3": "etester"}),              # and without the ECO cache in the run
               ("bio", "f", True, {"BA1": "tesster"}),               # fold-1 test, from the split file
               ("inat", "g", False, {"IN2": "eve.outside"})]         # ECO-test, from the ECO records file
    for name, out, eco_cache, units in planted:
        with pytest.raises(SystemExit, match=f"refused: 1 extra-cache recordings are by held recordists.*{list(units)[0]}"):
            run(name, out, eco_cache, **units)
        assert not (tmp_path / out / "run.json").exists()
    assert run("bio", "ok", True, BA1="tomtrain", BA2="Someone Else") == "done"    # an ECO-train name is no held one
