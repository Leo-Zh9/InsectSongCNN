"""Reads dev_p03.npz: the dev set at the end of stage 1 against the final pass (evidence.md, section 1)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True)
ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']
s = np.load(HERE/'dev_p03.npz', allow_pickle=True); ids = s['ids']; keep = np.array([i not in ex for i in ids]); pos = {k: i for i, k in enumerate(zd['ids'])}
j = np.array([pos[k] for k in ids[keep]]); sp = zd['species'][j]; unit = zd['unit'][j]; ll = zd['lossless'][j]; sl = list(zd['species_list']); y = np.array([sl.index(q) for q in sp]); bd = boot_idx(unit)
print('dev recordings', keep.sum(), 'units', len(set(unit)))
C = {}
for run, key in [('xd_N1', 'n1'), ('xd_N1b', 'n1b')]:
    print(run, 'gate: max |logit diff| of p17 vs dev_scores.npz %.2e' % np.abs(s[run+'_p17'][keep] - zd['logits__'+key][j]).max())
    c3 = (s[run+'_p03'][keep] + lp0).argmax(1) == y; c17 = (s[run+'_p17'][keep] + lp0).argmax(1) == y; C[run] = (c3, c17)
    d = [bal_idx(c3, unit, ix) - bal_idx(c17, unit, ix) for ix in bd]; ds = [bal_idx(c3, sp, ix) - bal_idx(c17, sp, ix) for ix in bd]
    print(f'  unit-balanced p03 {100*bal(c3, unit):.1f} p17 {100*bal(c17, unit):.1f}: {100*bal(c3, unit)-100*bal(c17, unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] | species-balanced {100*bal(c3, sp):.1f} vs {100*bal(c17, sp):.1f}: {100*bal(c3, sp)-100*bal(c17, sp):+.1f} [{np.percentile(ds,2.5):+.1f},{np.percentile(ds,97.5):+.1f}] | pooled {100*c3.mean():.1f} vs {100*c17.mean():.1f} | lossless {100*c3[ll].mean():.1f} vs {100*c17[ll].mean():.1f}')
d = [np.mean([bal_idx(C[r][0], unit, ix) - bal_idx(C[r][1], unit, ix) for r in C]) for ix in bd]
print('mean of the two runs, unit-balanced p03 - p17: %+.1f [%+.1f,%+.1f]' % (np.mean([100*bal(C[r][0], unit) - 100*bal(C[r][1], unit) for r in C]), np.percentile(d, 2.5), np.percentile(d, 97.5)))
def P(l):
    x = l[keep].astype(float) + lp0; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
e3 = ((P(s['xd_N1_p03']) + P(s['xd_N1b_p03']))/2).argmax(1) == y; e17 = ((P(s['xd_N1_p17']) + P(s['xd_N1b_p17']))/2).argmax(1) == y
d = [bal_idx(e3, unit, ix) - bal_idx(e17, unit, ix) for ix in bd]
print('two-seed averages: p03 %.1f vs p17 %.1f unit-balanced: %+.1f [%+.1f,%+.1f]' % (100*bal(e3, unit), 100*bal(e17, unit), 100*bal(e3, unit)-100*bal(e17, unit), np.percentile(d, 2.5), np.percentile(d, 97.5)))
