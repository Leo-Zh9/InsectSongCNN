"""xd_N1 and xd_N1b on the iNaturalist dev set (dev_scores.npz): measures, lossless against lossy, train-count bins
and seed against seed (evidence.md, section 4)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True)
ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split())
keep = np.array([i not in ex for i in z['ids']]); print('dev', keep.sum())
sp = z['species'][keep]; unit = z['unit'][keep]; ll = z['lossless'][keep]; sl = list(z['species_list']); y = np.array([sl.index(s) for s in sp])
lp0 = z['log_prior__species_s0']
def P(run, own=False):
    x = z['logits__'+run][keep].astype(float) + (z['log_prior__'+run] if own else lp0); x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
cnt = train_counts(); vs = Counter(sp)
bi = boot_idx(unit)
for run in ['n1', 'n1b']:
    p = P(run); r = ranks(p, y); c = r == 0
    print(run, 'pooled %.1f species-bal %.1f unit-bal %.1f top5 %.1f | own prior unit-bal %.1f' % (100*c.mean(), 100*bal(c, sp), 100*bal(c, unit), 100*(r < 5).mean(), 100*bal(ranks(P(run, True), y) == 0, unit)))
    print('   lossless: n %d pooled %.1f; lossy: n %d pooled %.1f' % (ll.sum(), 100*c[ll].mean(), (~ll).sum(), 100*c[~ll].mean()))
    for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 10**6)]:
        S = [s for s in vs if lo <= cnt[s] < hi]; m = np.isin(sp, S)
        if len(S): print(f'   train {lo}-{hi}: species {len(S)}, recs {m.sum()}, species-bal top1 {100*np.mean([c[sp==s].mean() for s in S]):.1f}, pooled {100*c[m].mean():.1f}')
    err = ~c; pred = p.argmax(1); g = lambda s: s.split()[0]
    sg = np.array([g(sl[pred[i]]) == g(sp[i]) for i in range(len(sp))])
    print('   errors %d: within genus %.0f%%, right in top5 %.0f%%' % (err.sum(), 100*sg[err].mean(), 100*(r[err] < 5).mean()))
print('dev species', len(vs), 'with train>=200:', sum(cnt[s] >= 200 for s in vs), 'median train count', np.median([cnt[s] for s in vs]))
# what the dev set can detect between two expanded networks: null pair N1b - N1
def ub(c, ix): return bal_idx(c, unit, ix)
ca, cb = ranks(P('n1'), y) == 0, ranks(P('n1b'), y) == 0
d = [ub(cb, ix) - ub(ca, ix) for ix in bi]
print('null pair N1b - N1 on dev, unit-balanced: %+.1f [%+.1f,%+.1f] sd %.2f' % (100*bal(cb, unit) - 100*bal(ca, unit), np.percentile(d, 2.5), np.percentile(d, 97.5), np.std(d)))
d = [bal_idx(cb, sp, ix) - bal_idx(ca, sp, ix) for ix in bi]
print('  species-balanced: %+.1f [%+.1f,%+.1f] sd %.2f' % (100*bal(cb, sp) - 100*bal(ca, sp), np.percentile(d, 2.5), np.percentile(d, 97.5), np.std(d)))
print('agreement of top-1 between N1 and N1b on dev: %.3f' % (P('n1').argmax(1) == P('n1b').argmax(1)).mean())
pe = (P('n1') + P('n1b'))/2; ce = ranks(pe, y) == 0
print('2-seed average on dev: unit-bal %.1f species-bal %.1f' % (100*bal(ce, unit), 100*bal(ce, sp)))
# val species overlap
V = pickle.load(open(HERE/'val_species.pkl', 'rb'))
print('dev species also in fold-1 val:', len(set(vs) & set(V['vs'])), 'of', len(vs))
