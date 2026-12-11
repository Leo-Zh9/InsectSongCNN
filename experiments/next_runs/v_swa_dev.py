"""Averaged weights on the dev set: W5 against the final pass, and in the two-seed average (evidence.md, section 2)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True); ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']; pos = {k: i for i, k in enumerate(zd['ids'])}; sl = list(zd['species_list'])
S = {r: np.load(HERE/f'swa_{r}.npz', allow_pickle=True) for r in ['xd_N1', 'xd_N1b']}
ids = S['xd_N1']['dev_ids']; assert list(ids) == list(S['xd_N1b']['dev_ids']); keep = np.array([i not in ex for i in ids]); j = np.array([pos[k] for k in ids[keep]])
sp = zd['species'][j]; unit = zd['unit'][j]; ll = zd['lossless'][j]; y = np.array([sl.index(q) for q in sp]); bd = boot_idx(unit)
def P(l):
    x = l[keep].astype(float) + lp0; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
for name in ['W5', 'W10']:
    c = {r: ((S[r]['dev_'+name][keep] + lp0).argmax(1) == y, (S[r]['dev_p17'][keep] + lp0).argmax(1) == y) for r in S}
    for lab, key in [('unit-balanced', unit), ('species-balanced', sp)]:
        d = [np.mean([bal_idx(c[r][0], key, ix) - bal_idx(c[r][1], key, ix) for r in c]) for ix in bd]
        print(f'dev {name} minus final, mean of two runs, {lab}: {np.mean([100*bal(c[r][0], key) - 100*bal(c[r][1], key) for r in c]):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]')
    e = ((P(S['xd_N1']['dev_'+name]) + P(S['xd_N1b']['dev_'+name]))/2).argmax(1) == y; e0 = ((P(S['xd_N1']['dev_p17']) + P(S['xd_N1b']['dev_p17']))/2).argmax(1) == y
    d = [bal_idx(e, unit, ix) - bal_idx(e0, unit, ix) for ix in bd]
    print(f'dev two-seed average of {name}: {100*bal(e, unit):.1f} against {100*bal(e0, unit):.1f} unit-balanced: {100*bal(e, unit)-100*bal(e0, unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]; lossless files pooled {100*e[ll].mean():.1f} against {100*e0[ll].mean():.1f}')
