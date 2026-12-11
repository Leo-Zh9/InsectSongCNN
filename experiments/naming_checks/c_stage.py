"""End of stage 1 (p03) minus the final pass (p17) on fold-1 val, paired recordist bootstrap (evidence.md, section 1)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per)
pov = np.array(['Poveda' in q for q in per])
cnt = train_counts()
def diff(pa, pb, label, keys=('species', 'pooled', 'recordist', 'top5')):
    ra, rb = ranks(pa, y), ranks(pb, y); out = []
    for k in keys:
        if k == 'species': f = lambda r, ix: bal_idx(r == 0, sp, ix)
        elif k == 'recordist': f = lambda r, ix: bal_idx(r == 0, per, ix)
        elif k == 'pooled': f = lambda r, ix: 100*(r[ix] == 0).mean()
        else: f = lambda r, ix: 100*(r[ix] < 5).mean()
        full = np.arange(len(y)); v = f(rb, full) - f(ra, full); d = [f(rb, ix) - f(ra, ix) for ix in bi]
        out.append(f'{k} {v:+.1f} [{np.percentile(d, 2.5):+.1f},{np.percentile(d, 97.5):+.1f}]')
    np_ = ~pov; print(label, ' | '.join(out), '| noPov species %+.1f' % (bal_idx(rb == 0, sp, np.where(np_)[0]) - bal_idx(ra == 0, sp, np.where(np_)[0])))
P = {r: [probs(load_pass(r, i)) for i in range(18)] for r in ['xd_N1', 'xd_N1b', 'xd_C1']}
print('== end of stage 1 (p03, 4 passes) minus final pass (p17), paired recordist bootstrap')
for r in P: diff(P[r][17], P[r][3], r + ' p03-p17:')
print('== mean over the two expanded runs: p03 minus p17 (species-balanced), bootstrap of the mean')
def sb(pr, ix): return bal_idx(ranks(pr, y) == 0, sp, ix)
d = [np.mean([sb(P[r][3], ix) - sb(P[r][17], ix) for r in ('xd_N1', 'xd_N1b')]) for ix in bi[:1000]]
print('  %+.1f [%+.1f,%+.1f]' % (np.mean([sb(P[r][3], np.arange(len(y))) - sb(P[r][17], np.arange(len(y))) for r in ('xd_N1', 'xd_N1b')]), np.percentile(d, 2.5), np.percentile(d, 97.5)))
print('== end of stage 2 (p07) minus final'); 
for r in P: diff(P[r][17], P[r][7], r + ' p07-p17:')
print('== p03 vs p17 by expanded train count of the species (species-balanced within bin), N1 / N1b / C1')
vs = Counter(sp)
for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 10**6)]:
    S = [s for s in vs if lo <= cnt[s] < hi]; row = []
    for r in P:
        a3 = np.mean([(ranks(P[r][3], y) == 0)[sp == s].mean() for s in S]); a17 = np.mean([(ranks(P[r][17], y) == 0)[sp == s].mean() for s in S]); row.append(f'{100*a3:.1f} vs {100*a17:.1f}')
    print(f'  train {lo}-{hi} ({len(S)} sp):', ' | '.join(row))
print('== snapshot ensembles within one run (cycle ends p03+p07+p17) minus final')
for r in P: diff(P[r][17], (P[r][3] + P[r][7] + P[r][17])/3, r + ' p03+p07+p17:')
for r in P: diff(P[r][17], np.mean(P[r][8:], 0), r + ' all 10 of stage 3:')
for r in P: diff(P[r][17], np.mean(P[r][3:], 0), r + ' p03..p17 (15):')
print('== cross-seed: 2 seeds x p03 only (two 4-pass networks) vs N1 final; vs two final')
e3 = (P['xd_N1'][3] + P['xd_N1b'][3])/2; e17 = (P['xd_N1'][17] + P['xd_N1b'][17])/2
print('  2x p03:', {k: round(v, 1) for k, v in metrics(e3, z).items()}, ' 2x p17:', {k: round(v, 1) for k, v in metrics(e17, z).items()})
diff(P['xd_N1'][17], e3, '2x p03 minus N1 final:'); diff(e17, e3, '2x p03 minus 2x p17:')
print('== null pairs: same recipe, two seeds (seed noise as the paired bootstrap sees it)')
z0 = load_pass('species_s0'); p0 = probs(z0)
diff(P['xd_N1'][17], P['xd_N1b'][17], 'N1b - N1 final:'); diff(p0, P['xd_C1'][17], 'C1 - s0 final:')
diff(np.mean(P['xd_N1'][13:], 0), np.mean(P['xd_N1b'][13:], 0), 'N1b - N1, last-5 mean each:')
print('== range width of d for k matched pairs (expanded minus control), species-balanced')
pairs = [(p0, P['xd_N1'][17]), (P['xd_C1'][17], P['xd_N1b'][17])]
for k, pp in [(1, pairs[:1]), (2, pairs), ('2x2 cross', pairs + [(p0, P['xd_N1b'][17]), (P['xd_C1'][17], P['xd_N1'][17])])]:
    d = [np.mean([sb(b, ix) - sb(a, ix) for a, b in pp]) for ix in bi[:1000]]
    print(f'  pairs {k}: width {np.percentile(d, 97.5) - np.percentile(d, 2.5):.1f} [{np.percentile(d, 2.5):+.1f},{np.percentile(d, 97.5):+.1f}] sd {np.std(d):.2f}')
# decomposition: how much of the bootstrap sd is Poveda / one-recording species
d1 = [sb(pairs[0][1], ix) - sb(pairs[0][0], ix) for ix in bi[:1000]]
print('  sd of one pair d over recordist draws: %.2f' % np.std(d1))
