"""What a codec-edge arm could be read with: the probe's effect per network, and how much it differs between two
networks of the same recipe (the null for arm against control at a matched seed)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
s = np.load(HERE/'codec_probe.npz', allow_pickle=True)
R = {}
for run in ['xd_N1', 'xd_N1b']:
    z = load_pass(run); y = yidx(z); sp = z['species']; per = z['person']; zz = dict(z); zz['logits'] = s[run+'_val_cut']
    R[run] = (ranks(probs(z), y) == 0, ranks(probs(zz), y) == 0)
bi = boot_idx(per); full = np.arange(len(y)); nop = np.where(np.array(['Poveda' not in q for q in per]))[0]
def rep(name, f):
    d = np.array([f(ix) for ix in bi]); print(f'{name}: {f(full):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] sd {d.std():.2f}; without Poveda {f(nop):+.1f}')
for run in R:
    a, b = R[run]
    rep(f'{run} edge minus plain, pooled', lambda ix: 100*(b[ix].mean() - a[ix].mean()))
    rep(f'{run} edge minus plain, recordist-balanced', lambda ix: bal_idx(b, per, ix) - bal_idx(a, per, ix))
    rep(f'{run} edge minus plain, species-balanced', lambda ix: bal_idx(b, sp, ix) - bal_idx(a, sp, ix))
(a0, b0), (a1, b1) = R['xd_N1'], R['xd_N1b']
print('null: xd_N1b minus xd_N1 (same recipe)')
rep('  accuracy with the edge, pooled', lambda ix: 100*(b1[ix].mean() - b0[ix].mean()))
rep('  accuracy with the edge, species-balanced', lambda ix: bal_idx(b1, sp, ix) - bal_idx(b0, sp, ix))
rep('  accuracy with the edge, recordist-balanced', lambda ix: bal_idx(b1, per, ix) - bal_idx(b0, per, ix))
rep('  loss from the edge (edge minus plain), pooled', lambda ix: 100*((b1[ix].mean() - a1[ix].mean()) - (b0[ix].mean() - a0[ix].mean())))
rep('  loss from the edge, species-balanced', lambda ix: (bal_idx(b1, sp, ix) - bal_idx(a1, sp, ix)) - (bal_idx(b0, sp, ix) - bal_idx(a0, sp, ix)))
rep('  loss from the edge, recordist-balanced', lambda ix: (bal_idx(b1, per, ix) - bal_idx(a1, per, ix)) - (bal_idx(b0, per, ix) - bal_idx(a0, per, ix)))
print('recordists with a changed prediction:', len(set(per[(a0 != b0)])), 'of', len(set(per)), '; share of changed recordings by the largest recordist: %.2f' % max(np.mean(per[a0 != b0] == q) for q in set(per)))
