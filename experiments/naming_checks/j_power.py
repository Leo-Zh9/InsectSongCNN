"""Spread of the paired species-balanced difference over recordist draws, and the projected sd for K seed pairs
(evidence.md, section 5)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per, n=2000)
A, B, C, S0 = probs(load_pass('xd_N1')), probs(load_pass('xd_N1b')), probs(load_pass('xd_C1')), probs(load_pass('species_s0'))
c = {k: ranks(v, y) == 0 for k, v in dict(A=A, B=B, C=C, S=S0).items()}
def sbd(a, b): return np.array([bal_idx(c[b], sp, ix) - bal_idx(c[a], sp, ix) for ix in bi])
d1, d2 = sbd('S', 'A'), sbd('C', 'B')
print('species-balanced: sd pair1 %.2f, sd pair2 %.2f, corr over recordist draws %.2f, sd of mean %.2f' % (d1.std(), d2.std(), np.corrcoef(d1, d2)[0, 1], ((d1+d2)/2).std()))
# cross pairs share a network, shows the common component
d3, d4 = sbd('S', 'B'), sbd('C', 'A')
print('cross pairs corr(d(S->B), d(C->A)) %.2f' % np.corrcoef(d3, d4)[0, 1])
n1, n2 = sbd('A', 'B'), sbd('S', 'C')
print('null pairs: sd %.2f and %.2f, corr %.2f' % (n1.std(), n2.std(), np.corrcoef(n1, n2)[0, 1]))
rho = np.corrcoef(d1, d2)[0, 1]; s = (d1.std() + d2.std())/2
print('projected sd of d for K pairs if draws correlate at rho between pairs: ', {K: round(float(s*np.sqrt((1+(K-1)*rho)/K)), 2) for K in (1, 2, 3, 4, 6, 8)})
print('  => smallest true effect whose 95%% range excludes zero half the time (1.96 sd) / 80%% of the time (2.8 sd):', {K: (round(float(1.96*s*np.sqrt((1+(K-1)*rho)/K)), 1), round(float(2.8*s*np.sqrt((1+(K-1)*rho)/K)), 1)) for K in (2, 3, 4, 8)})
# same for the continuous rank measure
def mrr(pr): return 1.0/(1+ranks(pr, y))
v = {k: 100*mrr(p) for k, p in dict(A=A, B=B, C=C, S=S0).items()}
def md(a, b): return np.array([bal_idx(v[b], sp, ix)/100 - bal_idx(v[a], sp, ix)/100 for ix in bi])
m1, m2_ = md('S', 'A'), md('C', 'B'); rho2 = np.corrcoef(m1, m2_)[0, 1]; s2 = (m1.std()+m2_.std())/2
print('species-balanced MRR x100: pair sds %.2f %.2f corr %.2f; values %+.2f %+.2f' % (m1.std(), m2_.std(), rho2, bal(v['A'], sp) - bal(v['S'], sp), bal(v['B'], sp) - bal(v['C'], sp)))
# recordist-balanced top1
def rbd(a, b): return np.array([bal_idx(c[b], per, ix) - bal_idx(c[a], per, ix) for ix in bi])
r1, r2 = rbd('S', 'A'), rbd('C', 'B'); print('recordist-balanced: sds %.2f %.2f corr %.2f' % (r1.std(), r2.std(), np.corrcoef(r1, r2)[0, 1]))
# graininess: weight of one-recording species
vs = Counter(sp); print('one val recording = %.2f points of species-balanced top-1 for %d species; the 22 single-recording species carry %.0f%% of the measure' % (100/len(vs), sum(n == 1 for n in vs.values()), 100*sum(n == 1 for n in vs.values())/len(vs)))
# how many recordings flip between seeds
print('recordings whose correctness differs between N1 and N1b: %d of %d; between s0 and C1: %d' % ((c['A'] != c['B']).sum(), len(y), (c['S'] != c['C']).sum()))
