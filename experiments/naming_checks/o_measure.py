"""Contrasts of known sign (p03 minus p01) under top-1, top-3, MRR and log probability, as z against the spread over
recordist draws, to choose the most sensitive measure (evidence.md, section 5)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per, n=600); full = np.arange(len(y))
P = {r: [probs(load_pass(r, i)) for i in range(18)] for r in ['xd_N1', 'xd_N1b', 'xd_C1']}; p0 = probs(load_pass('species_s0'))
def val(pr, kind):
    r = ranks(pr, y)
    return {'top1': 100.0*(r == 0), 'mrr': 100.0/(1+r), 'top3': 100.0*(r < 3), 'logp': 10*np.log(np.clip(pr[np.arange(len(y)), y], 1e-4, 1))}[kind]
def zrow(name, a, b):
    out = []
    for kind in ['top1', 'top3', 'mrr', 'logp']:
        va, vb = val(a, kind), val(b, kind)
        d = np.array([bal_idx(vb, sp, ix)/100 - bal_idx(va, sp, ix)/100 for ix in bi]); v = bal(vb, sp) - bal(va, sp)
        out.append(f'{kind} {v:+.2f} z {v/d.std():+.2f}')
    print(name, '|', ' | '.join(out))
print('known-sign contrasts (species-balanced; z = value / sd over recordist draws)')
for r in P: zrow(f'{r} p03 - p01', P[r][1], P[r][3])
for r in P: zrow(f'{r} p02 - p01', P[r][1], P[r][2])
zrow('expanded - control seed 0', p0, P['xd_N1'][17]); zrow('expanded - control seed 1', P['xd_C1'][17], P['xd_N1b'][17])
eB = (P['xd_N1'][17] + P['xd_N1b'][17])/2; eA = (p0 + P['xd_C1'][17])/2
zrow('2-seed avg - N1', P['xd_N1'][17], eB); zrow('2-seed avg - N1b', P['xd_N1b'][17], eB); zrow('2-seed avg - s0', p0, eA); zrow('2-seed avg - C1', P['xd_C1'][17], eA)
print('null contrasts (same recipe, two seeds; z should be small)')
zrow('N1b - N1', P['xd_N1'][17], P['xd_N1b'][17]); zrow('C1 - s0', p0, P['xd_C1'][17]); zrow('N1b p03 - N1 p03', P['xd_N1'][3], P['xd_N1b'][3]); zrow('N1 p16 - p17', P['xd_N1'][17], P['xd_N1'][16]); zrow('N1b p16 - p17', P['xd_N1b'][17], P['xd_N1b'][16]); zrow('C1 p16 - p17', P['xd_C1'][17], P['xd_C1'][16])
print('stage-1 end against final on the continuous measures')
for r in P: zrow(f'{r} p03 - p17', P[r][17], P[r][3])
