"""Forward passes of saved weights on fold-1 val (the open development set), CPU, 4 threads, no training.
For each run: the project's own scoring load (model.score_split.load_run: last.pt, EMA weights, the run's own
species prior, BatchNorm recomputed on the run's own train mix), then every val recording's song windows in
consecutive groups of 4 exactly as model.score_flagship.predict feeds them. Saved per group: the owner
recording, T (the run's own read), logits + log prior, the 16 readings r. Saved per run: A, slope, log prior,
species list. Nothing is written to the repo. Run with -I from any directory.

    nice -n 10 uv run --offline python -I extract.py [run ...]
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
import contextlib, io, json, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
RUNS = ["v3_s0", "xd_N1", "tm_T0", "xd_N1b", "species_s0", "xd_C1", "naming_s0"]

from model import baselines, flagship as fl, score_flagship as sf, score_split as ss

baselines.check_lock("val")
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
train_ids, val_ids = sf.populations(records)
assert all(records[k]["y"] is not None for k in train_ids + val_ids)
index, spec, env = sf.read_cache(sf.CACHE)
groups = sf.recording_groups(index)
assert sorted(groups) == val_ids
fcache = fl.Cache(sf.CACHE)
jobs = [(k, g) for k in sorted(groups) for g in groups[k]]
print("val recordings", len(val_ids), "groups", len(jobs), flush=True)

for name in (sys.argv[1:] or RUNS):
    out = HERE / f"groups_{name}.npz"
    if out.exists():
        print(name, "exists, skipped", flush=True); continue
    t0 = time.perf_counter()
    scorer = ss.load_run(ROOT / "data/.cache/flagship" / name, "cpu")
    t1 = time.perf_counter()
    T, L, R, owner = [], [], [], []
    with torch.no_grad():
        for b in range(0, len(jobs), 8):
            chunk = jobs[b:b + 8]
            s, e, m, c = (torch.from_numpy(np.stack(x)) for x in zip(*[fcache.raw_group(g) for _, g in chunk]))
            t, logits, r = scorer(s, e, m, c)
            T.append(t.float().numpy()); L.append(logits.float().numpy()); R.append(r.float().numpy())
            owner += [k for k, _ in chunk]
        net = scorer.net
        np.savez(out, owner=np.array(owner), n_windows=np.array([len(g) for _, g in jobs]), T=np.concatenate(T),
                 logits=np.concatenate(L), r=np.concatenate(R), A=net.A.numpy(), slope=net.slope().numpy(),
                 log_prior=net.log_prior.numpy(), species=np.array(scorer.species))
    print(name, "loaded in", round(t1 - t0), "s, read in", round(time.perf_counter() - t1), "s", flush=True)
