"""Does the 1 - 1/K law hold on what is on disk? Member-count curve from saved final val predictions of
the naming networks that exist besides R12's: species_s0, xd_C1, tm_S1, tm_S3 (control data) and xd_N1, xd_N1b."""
import sys, itertools; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
ref = load_pass('xd_N1'); y = yidx(ref); sp = ref['species']; per = ref['person']; ids = list(ref['ids'])
def get(run, p=17):
    z = load_pass(run, p); pos = {k: i for i, k in enumerate(z['ids'])}; j = np.array([pos[k] for k in ids]); assert (z['species'][j] == sp).all()
    x = z['logits'][j].astype(np.float64) + z['log_prior']; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
M = {'s0': get('species_s0'), 'C1': get('xd_C1'), 'S1': get('tm_S1'), 'S3': get('tm_S3'), 'N1': get('xd_N1'), 'N1b': get('xd_N1b')}
def sb(p): return 100*bal((ranks(p, y) == 0).astype(float), sp)
def pooled(p): return 100*(ranks(p, y) == 0).mean()
print('members, species-balanced / pooled:', {k: (round(sb(v), 1), round(pooled(v), 1)) for k, v in M.items()})
bi = boot_idx(per, n=1000)
def curve(names, lab):
    single = np.mean([sb(M[n]) for n in names]); out = {}; cache = {}
    for K in range(1, len(names)+1):
        subs = list(itertools.combinations(names, K)); vals = []
        for s in subs:
            p = sum(M[n] for n in s)/K; cache[s] = (ranks(p, y) == 0).astype(float); vals.append(100*bal(cache[s], sp))
        out[K] = np.mean(vals)
    g2 = out[2]-single
    print(f'\n{lab}: mean over all subsets, species-balanced')
    for K in out:
        law = 2*g2*(1-1/K)
        print(f'  K={K}: {out[K]:.2f}  gain over the mean member {out[K]-single:+.2f}  | law fitted at two members predicts {law:+.2f}' + (f'  | step from K-1: {out[K]-out[K-1]:+.2f}, law {2*g2*(1/(K-1)-1/K):+.2f}' if K > 1 else ''))
    # bootstrap sd of each step (mean over subsets of size K minus mean over subsets of size K-1)
    for K in range(2, len(names)+1):
        a = [s for s in cache if len(s) == K]; b = [s for s in cache if len(s) == K-1]
        d = [np.mean([bal_idx(cache[s], sp, ix) for s in a]) - np.mean([bal_idx(cache[s], sp, ix) for s in b]) for ix in bi]
        print(f'     step {K-1}->{K}: recordist-bootstrap sd {np.std(d):.2f}, range [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]')
    return out
curve(['s0', 'C1', 'S1', 'S3'], 'four control-data networks (two seeds of the recipe, two recipe variants at seed 1)')
curve(['s0', 'C1', 'S1', 'S3', 'N1', 'N1b'], 'all six on disk (control and expanded data mixed)')
