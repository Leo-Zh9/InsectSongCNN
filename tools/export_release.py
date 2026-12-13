"""Writes release v1 for chirp_thermometer: six networks as plain tensors, with what inference needs beside them.

Each run loads once through model.score_split.load_net, the scorer's own route: EMA weights, the run's own species
prior, BatchNorm statistics recomputed on the run's seeded train windows. The state dict as it then stands goes to
data/.cache/release/v1/ (git-ignored):
- nz0.pt .. nz3.pt (the naming members xd_NZ0..3) and tw2.pt, tw3.pt (the temperature seeds xd_TW2, xd_TW3):
  name -> tensor, loadable with torch.load(weights_only=True);
- species.json: the 203 species in logit order and each one's family; norm.json: the per-channel train mean and
  std both arrays take; frontend.json: the front-end settings of config.json;
- manifest.json: sha256 of every file, per network its run, seed, code and train-list fingerprints and last.pt's
  sha256, the files chirp_thermometer repeats with their sha256, the sha256 of the package's network.py and
  frontend.py as they stand at the export, the commit, the library and ffmpeg versions.
No written file holds an absolute path, a run setting or a recordist name: run names and file names only.

Stops when a source file differs from chirp_thermometer/sources.json (the weights would not fit the package), when
a run did not finish or reads group readings, when the runs disagree on species or standardisation, and when a
saved file does not load into the package's network with the same output as the loaded run on 8 train groups.
That last check proves the save and the package's forward pass, not the statistics: tools/release_parity.py does,
against the saved val reads. CPU, about 1 minute a run, no training.

    nice -n 10 uv run --offline python -I tools/export_release.py
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
import hashlib, json, platform, shutil, subprocess
from pathlib import Path
import numpy as np
import scipy
import torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from chirp_thermometer import network as nw  # noqa: E402
from model import flagship as fl, paths, score_dev as sd, score_split as ss  # noqa: E402

RUNS = paths.CACHE / "flagship"
OUT = paths.OWN / ".cache" / "release" / "v1"
PACKAGE = ("chirp_thermometer/network.py", "chirp_thermometer/frontend.py")
NAMING = {f"nz{k}": f"xd_NZ{k}" for k in range(4)}
TEMPERATURE = {"tw2": "xd_TW2", "tw3": "xd_TW3"}
FRONTEND_KEYS = ("SR", "W", "H", "F", "T", "window_s", "max_s", "floor_db", "band_hz", "env_sr", "spec_dtype", "bg",
                 "song_rule", "octave")
MIN_FREE_GB = 26


def sha(path):
    return nw.sha256_file(path)


def write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def export(name, run):
    """One run -> its state dict on disk; returns (manifest entry, species table, standardisation)."""
    path = RUNS / run
    sd.check_finished(path)
    net, info, joint, train = ss.load_net(path, "cpu")
    if fl.readings_group(info) is not None:
        raise SystemExit(f"refused: {run} reads group readings; the package's network has none")
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tmp = OUT / f"{name}.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, OUT / f"{name}.pt")
    own = nw.Flagship.from_state(torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True))
    norm = {k: [float(x) for x in getattr(joint, k)] for k in ("spec_mean", "spec_std", "env_mean", "env_std")}
    groups = fl.bn_groups(joint, train, 32, 0)[:8]
    s, e, m, c = (np.stack(x) for x in zip(*[joint.raw_group(g) for g in groups]))
    scorer = fl.Scorer(net, info["species"]["species"], joint.spec_mean, joint.spec_std, joint.env_mean,
                       joint.env_std).eval()
    with torch.no_grad(), torch.backends.nnpack.flags(enabled=False):
        _, with_prior, r = scorer(*(torch.from_numpy(x) for x in (s, e, m, c)))
    logits, r_own = nw.read_groups(own, norm, s, e, m, c)
    gap = max(float(np.abs(logits + own.log_prior.numpy() - with_prior.numpy()).max()),
              float(np.abs(r_own - r.numpy()).max()))
    if gap > 1e-5:
        raise SystemExit(f"{name}: the saved network parts from the loaded run by {gap:.2e} on 8 train groups")
    t = info["species"]
    table = {"species": list(t["species"]), "family": [t["families"][f] for f in t["fam_of_species"]]}
    entry = {"run": run, "seed": info["settings"]["seed"], "code_sha": info["fingerprints"]["code_sha"],
             "train_ids_sha": info["train_ids_sha"], "last_pt_sha256": sha(path / "last.pt")}
    print(f"{name}: {run}, {len(state)} tensors, {sum(v.numel() for v in state.values()):,} values, "
          f"saved against loaded {gap:.1e}", flush=True)
    return entry, table, norm


def main():
    sources = json.loads((ROOT / "chirp_thermometer/sources.json").read_text())
    for path, recorded in sources.items():
        if sha(ROOT / path) != recorded:
            raise SystemExit(f"refused: {path} differs from the file chirp_thermometer repeats (sources.json)")
    OUT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(OUT).free / 2 ** 30
    if free < MIN_FREE_GB:
        raise SystemExit(f"refused: {free:.0f} GiB free, under {MIN_FREE_GB}")
    networks, table, norm = {}, None, None
    for name, run in {**NAMING, **TEMPERATURE}.items():
        networks[name], t, n = export(name, run)
        if (table or t) != t or (norm or n) != n:
            raise SystemExit(f"refused: {run} names other species or takes another standardisation")
        table, norm = t, n
    config = json.loads((ROOT / "config.json").read_text())
    write(OUT / "species.json", json.dumps(table, indent=1, ensure_ascii=False) + "\n")
    write(OUT / "norm.json", json.dumps(norm, indent=1) + "\n")
    write(OUT / "frontend.json", json.dumps({k: config[k] for k in FRONTEND_KEYS}, indent=1) + "\n")
    files = [f"{name}.pt" for name in networks] + ["species.json", "norm.json", "frontend.json"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    manifest = {"release": "v1", "naming": list(NAMING), "temperature": list(TEMPERATURE), "networks": networks,
                "files": {f: sha(OUT / f) for f in files}, "sources": sources,
                "package": {path: sha(ROOT / path) for path in PACKAGE},
                "commit": git("rev-parse", "HEAD"),
                "uncommitted_under_model_or_data": bool(git("status", "--porcelain", "--", "model", "data")),
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "numpy": np.__version__, "scipy": scipy.__version__,
                             "ffmpeg": ffmpeg.split(" Copyright")[0]}}
    write(OUT / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    nw.Release(OUT)
    mb = sum((OUT / f).stat().st_size for f in files) / 2 ** 20
    print(f"written {OUT.relative_to(ROOT)}: {len(files) + 1} files, {mb:.0f} MB")


if __name__ == "__main__":
    main()
