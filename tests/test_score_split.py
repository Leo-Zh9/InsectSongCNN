"""score_split: a combo of a run with itself reproduces the run's own temperature; the recordist-balanced naming
top-1 weights each recordist equally."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import flagship as fl  # noqa: E402
from model import score_flagship as sf  # noqa: E402
from model import score_split as ss  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import make_cache, records  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("split")
    cache = make_cache(root / "v3")
    argv = ["--cache", str(cache), "--passes", "1,1,1", "--pass-batches", "2", "--batch-groups", "2",
            "--workers", "0", "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--no-val",
            "--out", str(root / "r")]
    assert tf.main(argv, records=records()) == "done"
    return root, cache


def test_combo_with_itself_is_the_run(run):
    root, cache = run
    scorer = fl.load_for_scoring(root / "r" / "last.pt", "cpu", cache=fl.Cache(cache))
    index, spec, env = sf.read_cache(cache)
    groups = sf.recording_groups(index)
    fc = fl.Cache(cache)
    own = sf.predict(scorer, groups, spec, env, conditions={"F": {}}, fetch=fc.raw_group)["F"]
    mixed = ss.combo(scorer, scorer, groups, fc.raw_group, "cpu")
    assert set(own) == set(mixed) and all(abs(own[k][0] - mixed[k]) < 1e-4 for k in own)


def test_recordist_balanced_top1():
    rows = [{"person": "p", "species": "a", "rank_m": 0, "conf_m": 0.9},
            {"person": "p", "species": "a", "rank_m": 0, "conf_m": 0.9},
            {"person": "p", "species": "b", "rank_m": 0, "conf_m": 0.9},
            {"person": "q", "species": "b", "rank_m": 3, "conf_m": 0.2}]
    m = ss.naming_metrics(rows, "m")
    assert m["top1"] == 0.75 and m["recordist_top1"] == 0.5


def test_parse_combo():
    assert ss.parse_combo("naming+eco") == ("naming+eco", "naming", "eco", None)
    assert ss.parse_combo("naming+temp=/x/temp_s0") == ("naming+temp", "naming", "temp", "/x/temp_s0")


def test_labels_cannot_overwrite_record_fields():
    import pytest
    from model import score_flagship as sf
    rec = {f: 0 for f in ("recording_id", "y", "species", "genus", "family", "person", "group", "date", "native_sr")}
    row = sf.scored_rows(["k"], {"k": rec}, {}, [0.0])[0]
    assert set(row) == ss.ROW_FIELDS
    with pytest.raises(SystemExit):
        ss.check_labels(["v3", "species"])
    ss.check_labels(["v3", "naming", "specialist"])
