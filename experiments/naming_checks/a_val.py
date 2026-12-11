"""Fold-1 val scores of species_s0, xd_C1, xd_N1 and xd_N1b with and without the prior, and where xd_N1's errors fall by
genus and family (evidence.md, section 3). Writes val_species.pkl for e_dev.py."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sl = list(z['species_list'])
for run in ['species_s0', 'xd_C1', 'xd_N1', 'xd_N1b']:
    zz = load_pass(run); assert (zz['ids'] == z['ids']).all()
    print(run, {k: round(v, 1) for k, v in metrics(probs(zz), zz).items()}, 'noprior', {k: round(v, 1) for k, v in metrics(probs(zz, prior=False), zz).items()})
p = probs(z); r = ranks(p, y); c = r == 0
sp = z['species']; per = z['person']
cnt_x = train_counts(); cnt_c = train_counts({'v3', 'eco'})
units = defaultdict(set)
for t in TRAIN: units[t['species']].add(t['person'])
print('\n== val shape'); vs = Counter(sp); print('species', len(vs), 'recs', len(sp), 'one-rec species', sum(v == 1 for v in vs.values()), 'species<=2', sum(v <= 2 for v in vs.values()))
pov = np.array(['Poveda' in q for q in per]); print('Poveda recs', pov.sum(), 'acc', c[pov].mean().round(3), 'others', c[~pov].mean().round(3), 'Poveda species', len(set(sp[pov])))
# per-species acc
acc = {s: c[sp == s].mean() for s in vs}
print('\n== species acc by expanded train count (species-balanced, mean of N1 and N1b too)')
zb = load_pass('xd_N1b'); cb = ranks(probs(zb), y) == 0
zc = load_pass('xd_C1'); cc = ranks(probs(zc), y) == 0
z0 = load_pass('species_s0'); c0 = ranks(probs(z0), y) == 0
r5 = r < 5
bins = [(0, 20), (20, 50), (50, 100), (100, 200), (200, 10**6)]
print('bin | n_species | n_val_recs | N1 sp-bal top1 | N1b | ctrl mean(s0,C1) | N1 top5 sp-bal | median train units | share of sp-bal error mass')
tot_err = sum(1 - acc[s] for s in vs)
for lo, hi in bins:
    S = [s for s in vs if lo <= cnt_x[s] < hi]
    m = np.isin(sp, S)
    f = lambda cx: 100*np.mean([cx[sp == s].mean() for s in S])
    print(f'{lo}-{hi} | {len(S)} | {m.sum()} | {f(c):.1f} | {f(cb):.1f} | {(f(c0)+f(cc))/2:.1f} | {f(r5):.1f} | {np.median([len(units[s]) for s in S]):.0f} | {100*sum(1-acc[s] for s in S)/tot_err:.0f}%')
print('\n== by number of val recordings of the species')
for lo, hi in [(1, 2), (2, 4), (4, 10), (10, 1000)]:
    S = [s for s in vs if lo <= vs[s] < hi]
    print(f'val n {lo}-{hi}: species {len(S)}, N1 sp-bal {100*np.mean([acc[s] for s in S]):.1f}, N1b {100*np.mean([cb[sp==s].mean() for s in S]):.1f}, median train count {np.median([cnt_x[s] for s in S]):.0f}')
print('\n== pooled vs species-balanced: where the gap is')
big = sorted(vs, key=lambda s: -vs[s])[:10]
for s in big: print(f'  {s}: val n {vs[s]}, acc {100*acc[s]:.0f}, train {cnt_x[s]}')
print('zero-acc species:', sum(acc[s] == 0 for s in vs), 'of', len(vs), '; their val recs', sum(vs[s] for s in vs if acc[s] == 0), '; with train<50:', sum(1 for s in vs if acc[s] == 0 and cnt_x[s] < 50))
print('perfect species:', sum(acc[s] == 1 for s in vs))
print('zero in both N1 and N1b:', sum(1 for s in vs if acc[s] == 0 and cb[sp == s].mean() == 0))
# errors
print('\n== errors of N1')
pred = p.argmax(1); gen = lambda s: s.split()[0]
err = ~c
same_g = np.array([gen(sl[pred[i]]) == gen(sp[i]) for i in range(len(sp))])
fam = {}
import csv
for row in csv.DictReader(open(ROOT/'data/records.csv')):
    fam.setdefault(row['species'], row['family'])
same_f = np.array([fam.get(sl[pred[i]]) == fam.get(sp[i]) for i in range(len(sp))])
print(f'errors {err.sum()} of {len(sp)}; within genus {100*same_g[err].mean():.0f}%; within family {100*same_f[err].mean():.0f}%; right species in top5 among errors {100*r5[err].mean():.0f}%; rank>=5 {(~r5).sum()}')
# species-balanced version
def spbal(mask_fn):
    return 100*np.mean([mask_fn(sp == s) for s in vs])
print('species-balanced: top1 %.1f, top5 %.1f, within-genus-or-correct %.1f, within-family-or-correct %.1f' % (spbal(lambda m: c[m].mean()), spbal(lambda m: r5[m].mean()), spbal(lambda m: (c[m] | same_g[m]).mean()), spbal(lambda m: (c[m] | same_f[m]).mean())))
# how many val species have a congener in class list
gcount = Counter(gen(s) for s in sl)
print('val species with a congener among 203 classes:', sum(gcount[gen(s)] > 1 for s in vs), 'of', len(vs))
# predicted species train count vs true
tc_true = np.array([cnt_x[s] for s in sp]); tc_pred = np.array([cnt_x[sl[i]] for i in pred])
print('among errors: predicted species has more train recs than true: %.0f%%; median true %d, median predicted %d' % (100*(tc_pred[err] > tc_true[err]).mean(), np.median(tc_true[err]), np.median(tc_pred[err])))
# confidence
conf = p.max(1)
print('mean conf correct %.2f, wrong %.2f; ECE-ish: acc %.3f conf %.3f' % (conf[c].mean(), conf[err].mean(), c.mean(), conf.mean()))
# prior variants on species-balanced
print('\n== prior strength at decision (N1, N1b): pooled / species / recordist / top5')
for run in ['xd_N1', 'xd_N1b', 'xd_C1', 'species_s0']:
    zz = load_pass(run)
    for a in [1.0, 0.5, 0.0, -0.5]:
        m = metrics(probs(zz, lp=a*zz['log_prior']), zz); print(run, a, {k: round(v, 1) for k, v in m.items()})
# short recordings / native rate
print('\n== by number of song windows (N1 pooled acc, n, N1b) ')
nw = np.array([VM[k]['n_win'] for k in z['ids']])
for lo, hi in [(1, 2), (2, 4), (4, 8), (8, 13)]:
    m = (nw >= lo) & (nw < hi); print(f'windows {lo}-{hi-1}: n {m.sum()}, acc {100*c[m].mean():.1f}, N1b {100*cb[m].mean():.1f}, top5 {100*r5[m].mean():.1f}, no-Poveda n {(m&~pov).sum()} acc {100*c[m&~pov].mean():.1f}')
sr = np.array([int(VM[k]['native_sr'] or 0) for k in z['ids']])
for lo, hi, nm in [(0, 50000, '44.1/48k'), (50000, 100000, '96k'), (100000, 10**7, '>96k')]:
    m = (sr >= lo) & (sr < hi); print(f'native {nm}: n {m.sum()}, acc {100*c[m].mean():.1f}, N1b {100*cb[m].mean():.1f}, noPov n {(m&~pov).sum()} acc {100*c[m&~pov].mean():.1f} ctrl-mean {(100*c0[m&~pov].mean()+100*cc[m&~pov].mean())/2:.1f}, recordists {len(set(per[m]))}')
# train rate mix
trsr = Counter(('44.1/48k' if int(t['native_sr'] or 0) < 50000 else '96k' if int(t['native_sr'] or 0) < 100000 else '>96k') for t in TRAIN)
print('train native-rate mix (expanded):', {k: round(v/len(TRAIN), 3) for k, v in trsr.items()})
# gain N1/N1b over controls per count gain
print('\n== change vs control by what the species gained (species level, mean of two seed pairs)')
gain = {s: cnt_x[s] - cnt_c[s] for s in vs}
d = {s: ((c[sp == s].mean() - c0[sp == s].mean()) + (cb[sp == s].mean() - cc[sp == s].mean()))/2 for s in vs}
for lo, hi in [(0, 1), (1, 20), (20, 100), (100, 10**6)]:
    S = [s for s in vs if lo <= gain[s] < hi]
    print(f'gained {lo}-{hi}: species {len(S)}, mean change {100*np.mean([d[s] for s in S]):+.1f}, ctrl acc {100*np.mean([(c0[sp==s].mean()+cc[sp==s].mean())/2 for s in S]):.1f}')
pickle.dump(dict(acc=acc, vs=vs), open(HERE/'val_species.pkl', 'wb'))
