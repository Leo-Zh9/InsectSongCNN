"""(1) What the iNaturalist dev set can show with K pairs; (2) 4-pass networks as ADDED members, on dev and val.
Reads dev_scores.npz (species_s0, xd_C1, xd_N1, xd_N1b) and dev_p03.npz (made by l_dev_p03.py), and val passes p03/p17 of xd_N1 and xd_N1b."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True)
ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']
keep = np.array([i not in ex for i in zd['ids']]); sp = zd['species'][keep]; unit = zd['unit'][keep]; ll = zd['lossless'][keep]; sl = list(zd['species_list']); y = np.array([sl.index(q) for q in sp])
def P(l):
    x = l[keep].astype(float) + lp0; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
Q = {k: P(zd['logits__'+k]) for k in ('species_s0', 'c1', 'n1', 'n1b')}
c = {k: (v.argmax(1) == y).astype(float) for k, v in Q.items()}
print('dev recordings', keep.sum(), 'units', len(set(unit)), {k: round(100*bal(v, unit), 1) for k, v in c.items()})
bd = boot_idx(unit, n=2000)
def ud(a, b, keys=unit): return np.array([bal_idx(c[b], keys, ix) - bal_idx(c[a], keys, ix) for ix in bd])
n1, n2 = ud('n1', 'n1b'), ud('species_s0', 'c1')
print('null pairs, unit-balanced: N1b-N1 %+.1f sd %.2f; C1-s0 %+.1f sd %.2f; corr of draws %.2f' % (100*(bal(c['n1b'], unit)-bal(c['n1'], unit)), n1.std(), 100*(bal(c['c1'], unit)-bal(c['species_s0'], unit)), n2.std(), np.corrcoef(n1, n2)[0, 1]))
s = n1.std()   # the pair of networks at the current accuracy level
for rho in (0.0, 0.2, 0.5):
    print('  dev floor from sd %.2f, rho %.1f: K pairs -> (half the time, four in five):' % (s, rho), {K: (round(1.96*s*np.sqrt((1+(K-1)*rho)/K), 1), round(2.8*s*np.sqrt((1+(K-1)*rho)/K), 1)) for K in (1, 2, 3)})
n1s = ud('n1', 'n1b', sp); print('null pair N1b-N1 species-balanced on dev: sd %.2f' % n1s.std())
# recording-level view
fl = int((c['n1'] != c['n1b']).sum()); print('recordings that flip between the two seeds on dev: %d of %d; McNemar sd of pooled diff %.2f points' % (fl, len(y), 100*np.sqrt(fl)/len(y)))
# (2) added members on dev
s3 = np.load(HERE/'dev_p03.npz', allow_pickle=True)
assert (s3['ids'] == zd['ids']).all()
M = {k: P(s3[k]) for k in ('xd_N1_p03', 'xd_N1_p17', 'xd_N1b_p03', 'xd_N1b_p17')}
def acc(p): return (p.argmax(1) == y).astype(float)
def line(nm, p, ref):
    a, r = acc(p), acc(ref); d = np.array([bal_idx(a, unit, ix) - bal_idx(r, unit, ix) for ix in bd])
    print(f'  dev {nm}: unit-balanced {100*bal(a, unit):.1f}, minus reference {100*bal(a, unit)-100*bal(r, unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]; species-balanced {100*bal(a, sp):.1f}; lossless pooled {100*a[ll].mean():.1f}')
A17, A3, B17, B3 = M['xd_N1_p17'], M['xd_N1_p03'], M['xd_N1b_p17'], M['xd_N1b_p03']
print('\nadded members on the dev set (reference = the full-length network alone)')
line('N1 final alone', A17, A17); line('N1 final + N1b final (full second seed)', (A17+B17)/2, A17); line('N1 final + N1b p03 (4-pass second seed)', (A17+B3)/2, A17); line('N1 final x2 weight + N1b p03', (2*A17+B3)/3, A17)
line('N1b final alone', B17, B17); line('N1b final + N1 final', (A17+B17)/2, B17); line('N1b final + N1 p03 (4-pass second seed)', (B17+A3)/2, B17); line('N1b final x2 weight + N1 p03', (2*B17+A3)/3, B17)
print('  against the full pair:'); line('N1 final + N1b p03 minus pair of finals', (A17+B3)/2, (A17+B17)/2); line('N1b final + N1 p03 minus pair of finals', (B17+A3)/2, (A17+B17)/2); line('pair of finals + both p03 (own-run snapshots)', (A17+B17+A3+B3)/4, (A17+B17)/2)
# same on val
z = load_pass('xd_N1'); yv = yidx(z); spv = z['species']; pv = z['person']; bv = boot_idx(pv, n=2000)
V = {(r, p): probs(load_pass(r, p)) for r in ('xd_N1', 'xd_N1b') for p in (3, 17)}
def vline(nm, p, ref):
    a, r = (ranks(p, yv) == 0).astype(float), (ranks(ref, yv) == 0).astype(float); d = np.array([bal_idx(a, spv, ix) - bal_idx(r, spv, ix) for ix in bv])
    print(f'  val {nm}: species-balanced {100*bal(a, spv):.1f}, minus reference {100*bal(a, spv)-100*bal(r, spv):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]')
a17, a3, b17, b3 = V[('xd_N1', 17)], V[('xd_N1', 3)], V[('xd_N1b', 17)], V[('xd_N1b', 3)]
print('\nadded members on fold-1 val (reference = the full-length network alone)')
vline('N1 final + N1b final', (a17+b17)/2, a17); vline('N1 final + N1b p03', (a17+b3)/2, a17); vline('N1 final x2 + N1b p03', (2*a17+b3)/3, a17)
vline('N1b final + N1 final', (a17+b17)/2, b17); vline('N1b final + N1 p03', (b17+a3)/2, b17); vline('N1b final x2 + N1 p03', (2*b17+a3)/3, b17)
