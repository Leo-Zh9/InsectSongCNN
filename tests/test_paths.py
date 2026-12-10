"""CHIRP_DATA_ROOT: caches and spectrogram shards are read from the named data folder, the tracked inputs and the
test lock stay with the checkout, and run output inside a foreign data root is refused."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import paths  # noqa: E402

PROBE = """
import json
from model import baselines, data as md, finetune_eco as fe, flagship as fl, paths, score_flagship as sf
print(json.dumps({"v3": str(fl.CACHE), "pretrained": str(fl.PRETRAINED), "eco": str(fe.ECO_CACHE),
                  "eco_records": str(fe.ECO_RECORDS), "start": str(fe.V3), "clips": str(sf.CLIPS),
                  "shards": [str(baselines.SPECTRO), str(md.SPECTRO)], "lock": str(baselines.LOCK),
                  "root_lock": str(baselines.ROOT_LOCK),
                  "splits": [str(baselines.SPLITS), str(md.SPLITS)], "decoded": str(fl.DECODED),
                  "foreign": paths.FOREIGN}))
"""


def probe(value):
    env = {k: v for k, v in os.environ.items() if k != paths.ENV}
    if value is not None:
        env[paths.ENV] = str(value)
    done = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_default_is_the_checkouts_own_data_folder():
    got = probe(None)
    own = ROOT / "data"
    assert got["v3"] == str(own / ".cache" / "v3") and got["eco"] == str(own / ".cache" / "eco" / "v3")
    assert got["shards"] == [str(own / "spectrograms")] * 2 and got["foreign"] is False


def test_variable_moves_the_reads_and_nothing_tracked(tmp_path):
    root = tmp_path.resolve()
    got = probe(root)
    assert got["v3"] == str(root / ".cache" / "v3") and got["eco"] == str(root / ".cache" / "eco" / "v3")
    assert got["eco_records"] == str(root / ".cache" / "eco" / "records.csv")
    assert got["pretrained"].startswith(str(root)) and got["start"].startswith(str(root))
    assert got["clips"].startswith(str(root)) and got["shards"] == [str(root / "spectrograms")] * 2
    own = ROOT / "data"
    assert got["lock"] == str(own / "TEST_LOCK") and got["splits"] == [str(own / "splits")] * 2
    assert got["root_lock"] == str(root / "TEST_LOCK")              # a lock in the data root is honoured too
    assert got["decoded"] == str(own / "decoded.csv") and got["foreign"] is True


def test_output_inside_a_foreign_root_is_refused(tmp_path, monkeypatch):
    root = (tmp_path / "other" / "data").resolve()
    root.mkdir(parents=True)
    monkeypatch.setattr(paths, "DATA", root)
    monkeypatch.setattr(paths, "FOREIGN", True)
    with pytest.raises(SystemExit, match="only reads"):
        paths.refuse_foreign_output(root / ".cache" / "flagship" / "run")
    assert paths.refuse_foreign_output(tmp_path / "mine" / "run") == tmp_path / "mine" / "run"
    monkeypatch.setattr(paths, "FOREIGN", False)
    assert paths.refuse_foreign_output(root / ".cache" / "run") == root / ".cache" / "run"


def test_trainers_refuse_a_foreign_run_folder(tmp_path, monkeypatch):
    from model import finetune_eco as fe
    from model import train_flagship as tf
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setattr(paths, "DATA", root)
    monkeypatch.setattr(paths, "FOREIGN", True)
    for main in (tf.main, fe.main):
        with pytest.raises(SystemExit, match="only reads"):
            main(["--out", str(root / ".cache" / "flagship" / "run"), "--device", "cpu"])
    assert not (root / ".cache").exists()
