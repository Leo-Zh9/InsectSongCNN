"""Golden batches: the first 20 training batches of each of the three stages, for two reference configurations
of model.train_flagship, must stay exactly what they were on main at commit e8ded52 (the code the seed-1 control
of the species recipe trained on).

    species_s0:  --task naming --eco-cache <ECO v3 cache> --seed 0
    T0:          defaults, --seed 1

Each case runs train_flagship.main itself up to the first DataLoader of the stage (the loader is replaced by one
that records the dataset and the batch sampler, then stops the run), so the records, the two-cache view, the
train list, the species table and the sampler are the trainer's own. Pinned per stage:
- draws: every item of the 20 batches (cache rows, augmentation seed, index into the train list, recording id);
- aug: the integer and boolean outputs of the dataset for those items (mask, cont, crop offset, rhythm-off flag,
  recording index, warming offset);
- tensors: the float32 spectrogram and envelope tensors after augmentation and standardisation, byte for byte.
Pinned per configuration (setup): the label fingerprint over the train and val lists in order, the cache
fingerprints, the species list, the prior, the recording and window counts and the pass length.

The tensor hashes are exact float32 bytes from numpy on CPU. They repeat across processes on one machine and
numpy build; another numpy build may differ in the last bit of the gain step, in which case draws and aug still
have to match. Needs the v3 and ECO caches (skipped without them); from a worktree set CHIRP_DATA_ROOT.
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import finetune_eco as fe  # noqa: E402
from model import flagship as fl  # noqa: E402
from model import train_flagship as tf  # noqa: E402

N_BATCHES = 20
CONFIGS = {"species_s0": lambda: ["--task", "naming", "--eco-cache", str(fe.ECO_CACHE), "--seed", "0"],
           "T0": lambda: ["--seed", "1"]}
NEEDS = {"species_s0": lambda: [fl.CACHE / "index.csv", fe.ECO_CACHE / "index.csv", fe.ECO_RECORDS],
         "T0": lambda: [fl.CACHE / "index.csv"]}
SETUP_KEYS = ("train_recordings", "val_recordings", "train_windows", "val_windows", "prior")

# Recorded on main at e8ded52 (see the module docstring); never edit by hand to make a change pass.
GOLDEN = {
    "species_s0": {
        "setup": {
            "setup": "b3bcafad7293783d14b7e0aa61976681eeb88f71d56689e9bdd99605eb364e1d",
            "train_recordings": 10507,
            "pass_batches": 2247
        },
        "1": {
            "draws": "267e06ca603c597844973bb2c7d3ca39c119f95359b641cf5f1438d5e477e9b4",
            "aug": "f6d43eb5a2028116c265f30c4fd806731a5636f2c6d3a0d72bfe9dc7b57d09c5",
            "tensors": "55863f134f0f7c5a9223dd60909389adb9e4e58873d9fba844f48b8d22fdc0d2"
        },
        "2": {
            "draws": "4f19210bb23f512634802aabbb32c14c4cee08b54ef90d2c6e1cd773cdb71f76",
            "aug": "b64449974d985248242583e663120f1c531314ef4032ea99a8d09a20d82ce5d7",
            "tensors": "5d1ccd26f302e72c0dfbd89329259868157a0661cc131366944ab87eeac8d2ff"
        },
        "3": {
            "draws": "bce812ef17a9368a5a107c0e8cf7d5a2baa635850af7db72a707de220bc95e05",
            "aug": "6917466e2fc50ff8ce26ebe10a5d57ebce9b100866e8d0b30b26a492c7b42f06",
            "tensors": "5fe4e4d4e5364ed0fee11b76d2101cd09b7d14706aa74ebbea81e209dfde5125"
        }
    },
    "T0": {
        "setup": {
            "setup": "3c4ecf6ad08d6f9aa9b6614aaf8466712b107b36fd3888c0711660618f379afc",
            "train_recordings": 7594,
            "pass_batches": 1669
        },
        "1": {
            "draws": "32fae22a207c93ec284bf4615def7501f5f251ebc5ccccec1b7a7e92d63e038c",
            "aug": "bd9ce5c5d1f777395e4b87536599775ecfdd061bc319574f39f273531e329e92",
            "tensors": "a62743049eb74b3ad61012bc149fe46e24373376d4307da5378e1fdab49797e2"
        },
        "2": {
            "draws": "101d30d16aba91c9c1de34eb6cde648c894a26506eb7ae8a2d0629ca730c8460",
            "aug": "d4f62a77ff0de59fbd58c00ae9d659576cb8765cf9fed1e71944a652fb9ee3dc",
            "tensors": "35b3a91565fd1fa266bbc4ab8dec1fdd468b6389126f8440e1dbcc594f024f42"
        },
        "3": {
            "draws": "1b21f5396509234a6eb1da23596d80c379efb371fa58dbba79a4bbc8b88745b0",
            "aug": "d7f32149df03546d62a5c2f9078772c6785033693555e81e7927203436c84826",
            "tensors": "694891cdd7d77dbd23a8f3446bc503c92b6557fae1b40ed10242e40c938b2980"
        }
    }
}


class Captured(Exception):
    pass


def _sha(h, *arrays):
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())


def capture(config, stage, out):
    """Run the trainer to the first loader of `stage`; hashes of its first N_BATCHES batches and of its setup."""
    seen = {}

    def loader(ds, batch_sampler=None, **kw):
        seen.update(ds=ds, sampler=batch_sampler)
        raise Captured

    passes = ",".join("1" if s == stage else "0" for s in (1, 2, 3))
    argv = [*CONFIGS[config](), "--passes", passes, "--pretrained", "none", "--workers", "0", "--device", "cpu",
            "--out", str(out)]
    real, tf.DataLoader = tf.DataLoader, loader
    try:
        tf.main(argv)
    except Captured:
        pass
    finally:
        tf.DataLoader = real
    ds, sampler = seen["ds"], seen["sampler"]
    info = json.loads((Path(out) / "run.json").read_text())
    setup = {"fingerprints": {k: v for k, v in info["fingerprints"].items() if k != "code_sha"},
             "species": info["species"]["species"], "pass_batches": info["settings"]["pass_batches"],
             **{k: info[k] for k in SETUP_KEYS}}
    draws = [[sampler.mode, list(sampler.key), sampler.n_batches, sampler.groups, sampler.pairs, ds.process_p]]
    aug, tensors = hashlib.sha256(), hashlib.sha256()
    for batch in itertools.islice(iter(sampler), N_BATCHES):
        for item in batch:
            rows, seed, train, i = item[:4]
            draws.append([list(rows), seed, train, i, sampler.recs[i], len(item)])
            spec, env, *rest = ds[item]
            _sha(tensors, spec.numpy(), env.numpy())
            _sha(aug, *(x.numpy() for x in rest))
    return {"setup": hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest(),
            "train_recordings": info["train_recordings"], "pass_batches": info["settings"]["pass_batches"],
            "draws": hashlib.sha256(json.dumps(draws).encode()).hexdigest(),
            "aug": aug.hexdigest(), "tensors": tensors.hexdigest()}


@pytest.mark.parametrize("config,stage", [(c, s) for c in CONFIGS for s in (1, 2, 3)])
def test_first_batches_are_unchanged(config, stage, tmp_path):
    missing = [str(p) for p in NEEDS[config]() if not p.exists()]
    if missing:
        pytest.skip(f"cache files absent ({missing[0]}); set CHIRP_DATA_ROOT to a data folder that has them")
    got = capture(config, stage, tmp_path / "run")
    want = GOLDEN[config][str(stage)]
    assert {k: got[k] for k in ("setup", "train_recordings", "pass_batches")} == GOLDEN[config]["setup"]
    assert got["draws"] == want["draws"], "the draws changed"
    assert got["aug"] == want["aug"], "the augmentation draws changed"
    assert got["tensors"] == want["tensors"], "the tensors changed (same draws and augmentation parameters)"


if __name__ == "__main__":             # prints the table to paste into GOLDEN
    import tempfile
    table = {}
    for c in CONFIGS:
        table[c] = {}
        for s in (1, 2, 3):
            with tempfile.TemporaryDirectory() as d:
                got = capture(c, s, Path(d) / "run")
            setup = {k: got.pop(k) for k in ("setup", "train_recordings", "pass_batches")}
            assert table[c].setdefault("setup", setup) == setup
            table[c][str(s)] = got
    print("GOLDEN = " + json.dumps(table, indent=4))
