"""Averages of final passes and saved passes against xd_N1's final pass on fold-1 val (evidence.md, section 2)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per, n=1000)
pov = np.array(['Poveda' in q for q in per]); full = np.arange(len(y)); npv = np.where(~pov)[0]
P = {r: [probs(load_pass(r, i)) for i in range(18)] for r in ['xd_N1', 'xd_N1b', 'xd_C1']}
p0 = probs(load_pass('species_s0'))
base = P['xd_N1'][17]
def sb(pr, ix): return bal_idx(ranks(pr, y) == 0, sp, ix)
def show(name, pr, ref=base):
    m = metrics(pr, z); d = [sb(pr, ix) - sb(ref, ix) for ix in bi]
    print(f"{name}: pooled {m['pooled']:.1f} species {m['species']:.1f} recordist {m['recordist']:.1f} top5 {m['top5']:.1f} | vs ref species {sb(pr, full)-sb(ref, full):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] noPov {sb(pr, npv)-sb(ref, npv):+.1f}")
A, B, C = P['xd_N1'], P['xd_N1b'], P['xd_C1']
print('reference = xd_N1 final')
show('N1 final', A[17]); show('N1b final', B[17])
show('2 seeds x final', (A[17]+B[17])/2)
show('2 seeds x p03', (A[3]+B[3])/2)
show('2 seeds x {p03,p17}', (A[3]+A[17]+B[3]+B[17])/4)
show('2 seeds x {p03,p07,p17}', (A[3]+A[7]+A[17]+B[3]+B[7]+B[17])/6)
show('2 seeds x last 5', (np.mean(A[13:],0)+np.mean(B[13:],0))/2)
show('2 seeds x stage 3 (10)', (np.mean(A[8:],0)+np.mean(B[8:],0))/2)
show('2 seeds x p03..p17 (15)', (np.mean(A[3:],0)+np.mean(B[3:],0))/2)
show('1 seed N1 x p03..p17', np.mean(A[3:],0)); show('1 seed N1b x p03..p17', np.mean(B[3:],0))
print('control side, reference = species_s0 final')
show('C1 x stage 3 (10)', np.mean(C[8:],0), p0); show('s0+C1 final', (p0+C[17])/2, p0)
print('\n== sensitivity of measures: known contrast (expanded minus control, mean of two pairs) and null pairs; z = value / bootstrap sd')
pairs = [(p0, A[17]), (C[17], B[17])]; nulls = [(A[17], B[17]), (p0, C[17])]
def meas(pr, ix, kind):
    r = ranks(pr, y)
    if kind == 'top1': v = (r == 0).astype(float)
    elif kind == 'top5': v = (r < 5).astype(float)
    elif kind == 'mrr': v = 1.0/(1+r)
    elif kind == 'logp': v = np.log(np.clip(pr[np.arange(len(y)), y], 1e-6, 1))/100
    elif kind == 'ptrue': v = pr[np.arange(len(y)), y]
    return bal_idx(v, sp, ix)
for kind in ['top1', 'top5', 'mrr', 'ptrue', 'logp']:
    d = np.array([np.mean([meas(b, ix, kind) - meas(a, ix, kind) for a, b in pairs]) for ix in bi[:500]])
    v = np.mean([meas(b, full, kind) - meas(a, full, kind) for a, b in pairs])
    n = [np.array([meas(b, ix, kind) - meas(a, ix, kind) for ix in bi[:500]]) for a, b in nulls]
    nv = [meas(b, full, kind) - meas(a, full, kind) for a, b in nulls]
    print(f'species-balanced {kind}: data contrast {v:+.2f} sd {d.std():.2f} z {v/d.std():.2f} | null N1b-N1 {nv[0]:+.2f} (sd {n[0].std():.2f}) null C1-s0 {nv[1]:+.2f} (sd {n[1].std():.2f})')
