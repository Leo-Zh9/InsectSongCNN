"""Shared helpers for the scripts in this folder: saved predictions, ranks, balanced measures, recordist bootstrap
indices and the train table from tables.pkl. Not run on its own."""
import pickle, json, numpy as np
from pathlib import Path
from collections import Counter, defaultdict
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
RUNS = ROOT/'data/.cache/flagship'
T = pickle.load(open(HERE/'tables.pkl', 'rb'))
TRAIN, VM = T['train'], T['val_meta']
def load_pass(run, p=17):
    if run == 'species_s0':
        z = np.load(ROOT/'data/.cache/analysis/naming/species_s0_val.npz', allow_pickle=True)
    else:
        z = np.load(RUNS/run/'passes'/f'p{p:02d}_val.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}
def probs(z, prior=True, lp=None):
    x = z['logits'].astype(np.float64) + ((z['log_prior'] if lp is None else lp) if prior else 0)
    x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
def ranks(p, y):
    return (p > p[np.arange(len(y)), y][:, None]).sum(1)
def yidx(z):
    sl = list(z['species_list']); return np.array([sl.index(s) for s in z['species']])
def bal(c, keys):
    d = defaultdict(list)
    for a, k in zip(c, keys): d[k].append(a)
    return float(np.mean([np.mean(v) for v in d.values()]))
def metrics(p, z):
    y = yidx(z); r = ranks(p, y); c = r == 0
    return dict(pooled=100*c.mean(), species=100*bal(c, z['species']), recordist=100*bal(c, z['person']), top5=100*(r < 5).mean())
def boot_idx(persons, n=2000, seed=0):
    """recordist bootstrap: list of index arrays"""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for i, p in enumerate(persons): by[p].append(i)
    names = sorted(by); out = []
    for _ in range(n):
        pick = rng.integers(0, len(names), len(names))
        out.append(np.concatenate([by[names[j]] for j in pick]))
    return out
def bal_idx(c, keys, idx):
    d = defaultdict(list)
    for i in idx: d[keys[i]].append(c[i])
    return 100*float(np.mean([np.mean(v) for v in d.values()]))
def train_counts(caches=None):
    return Counter(t['species'] for t in TRAIN if caches is None or t['cache'] in caches)
