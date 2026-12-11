"""--init-from (notes/DECISIONS.md R16): the parameters of a passes/pNN.pt are loaded, the buffers (fam, A0,
log_prior, BatchNorm statistics) stay the run's own, the file's sha256 is in run.json, and a stage with 0 passes is
skipped. All on test_flagship's synthetic cache."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from model import flagship as fl  # noqa: E402
from model import train_flagship as tf  # noqa: E402
from test_flagship import make_cache, records  # noqa: E402


def doctored(root, pfile, out):
    """A copy of the source's pass file (and run.json) whose fam, A0 and log_prior buffers differ from the run's."""
    (out / "passes").mkdir(parents=True)
    (out / "run.json").write_text((root / "src" / "run.json").read_text())
    ck = torch.load(pfile, weights_only=False)
    ck["ema"]["fam"] = torch.tensor([1, 1, 0])
    ck["ema"]["A0"] = ck["ema"]["A0"] + 3.0
    ck["ema"]["log_prior"] = ck["ema"]["log_prior"].flip(0)
    torch.save(ck, out / "passes" / "p00.pt")
    return out / "passes" / "p00.pt"


def argv(cache, out, passes, *extra):
    return ["--cache", str(cache), "--passes", passes, "--pass-batches", "2", "--batch-groups", "2", "--workers", "0",
            "--device", "cpu", "--pretrained", "none", "--bn-windows", "8", "--out", str(out), *extra]


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    root = tmp_path_factory.mktemp("init")
    cache = make_cache(root / "v3")
    assert tf.main(argv(cache, root / "src", "1,0,0", "--seed", "0"), records=records()) == "done"
    return root, cache, root / "src" / "passes" / "p00.pt"


def start_state(monkeypatch, args, recs):
    """Run the trainer; the model's state_dict when the (last) EMA is built, i.e. the weights training starts from."""
    seen, real = [], tf.EMA

    def ema(model):
        seen.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        return real(model)

    monkeypatch.setattr(tf, "EMA", ema)
    assert tf.main(args, records=recs) == "done"
    monkeypatch.setattr(tf, "EMA", real)
    return seen[-1]


def test_parameters_from_the_file_buffers_the_runs_own(src, tmp_path, monkeypatch):
    root, cache, pfile = src
    pfile = doctored(root, pfile, tmp_path / "doc")
    file_sd = torch.load(pfile, weights_only=False)["ema"]
    got = start_state(monkeypatch, argv(cache, tmp_path / "on", "0,1,0", "--seed", "1", "--init-from", str(pfile)),
                      records())
    off = start_state(monkeypatch, argv(cache, tmp_path / "off", "0,1,0", "--seed", "1"), records())
    m = fl.Flagship([0, 0, 1], [0.0] * 3, [1 / 3] * 3, pretrained=None)
    params = {n for n, _ in m.named_parameters()}
    buffers = set(m.state_dict()) - params
    assert set(got) == params | buffers == set(file_sd)
    for n in params:
        assert torch.equal(got[n], file_sd[n]), n
    for n in buffers:
        assert torch.equal(got[n], off[n]), n
    # the test can see a loaded buffer: the file's fam, A0, log_prior and BatchNorm statistics all differ
    for n in ("fam", "A0", "log_prior", "resnet.bn1.running_mean"):
        assert not torch.equal(file_sd[n], off[n]), n
    run = json.loads((tmp_path / "on" / "run.json").read_text())
    assert run["settings"]["init_from"] == {"file": str(pfile.resolve()), "sha256": tf.file_sha(pfile)}
    assert "init_from" not in json.loads((tmp_path / "off" / "run.json").read_text())["settings"]


def test_zero_pass_stage_is_skipped(src, tmp_path):
    root, cache, pfile = src
    out = tmp_path / "z"
    assert tf.main(argv(cache, out, "0,1,1", "--init-from", str(pfile)), records=records()) == "done"
    hist = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]
    assert [(h["stage"], h["pass"], h["pass_index"]) for h in hist] == [(2, 0, 0), (3, 0, 1)]
    assert torch.load(out / "passes" / "p00.pt", weights_only=False)["stage"] == 2


@pytest.mark.parametrize("case", ["species", "base", "families", "missing", "unknown"])
def test_refuses_another_species_table_or_a_misfit_file(src, tmp_path, case):
    root, cache, pfile = src
    run = json.loads((root / "src" / "run.json").read_text())
    ck = torch.load(pfile, weights_only=False)
    t = run["species"]
    if case == "species":
        t["species"] = ["a", "c", "b"]
    elif case == "base":
        t["base"][0] += 1.0
    elif case == "families":
        t["fam_of_species"] = [0, 1, 1]
    elif case == "missing":
        del ck["ema"]["clf.weight"]
    else:
        ck["ema"]["r_extra.weight"] = torch.zeros(2)
    bad = tmp_path / "bad"
    (bad / "passes").mkdir(parents=True)
    (bad / "run.json").write_text(json.dumps(run))
    torch.save(ck, bad / "passes" / "p00.pt")
    match = "does not fit" if case in ("missing", "unknown") else "another species table"
    with pytest.raises(SystemExit, match=match):
        tf.main(argv(cache, tmp_path / "x", "0,1,0", "--init-from", str(bad / "passes" / "p00.pt")), records=records())
