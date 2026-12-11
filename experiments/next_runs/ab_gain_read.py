"""Reads gain_probe.npz: xd_N1 on fold-1 val and the dev set with every song turned 12 dB fainter, by song-level third
(evidence.md, section 8)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
g = np.load(HERE/'gain_probe.npz', allow_pickle=True); L = np.load(HERE/'snr.npz', allow_pickle=True)
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True); ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']; pos = {k: i for i, k in enumerate(zd['ids'])}
lev_d = dict(zip(L['dev_ids'], L['dev_level'][:, 0])); lev_v = dict(zip(L['val_ids'], L['val_level'][:, 0]))
for run, key in [('xd_N1', 'n1'), ('xd_N1b', 'n1b')]:
    if run+'_val' not in g.files: print(run, 'not ready'); continue
    z = load_pass(run); y = yidx(z); sp = z['species']; per = z['person']; assert list(g[run+'_val_ids']) == list(z['ids']); bi = boot_idx(per); full = np.arange(len(y))
    zz = dict(z); zz['logits'] = g[run+'_val']; p0, p1 = probs(z), probs(zz); c0, c1 = ranks(p0, y) == 0, ranks(p1, y) == 0; m0, m1 = metrics(p0, z), metrics(p1, zz)
    dp = [100*(c1[ix].mean() - c0[ix].mean()) for ix in bi]; ds = [bal_idx(c1, sp, ix) - bal_idx(c0, sp, ix) for ix in bi]
    npv = np.where(np.array(['Poveda' not in q for q in per]))[0]
    print(f"{run} fold-1 val, song 12 dB fainter: P/S/R/T5 {m1['pooled']:.1f}/{m1['species']:.1f}/{m1['recordist']:.1f}/{m1['top5']:.1f} against {m0['pooled']:.1f}/{m0['species']:.1f}/{m0['recordist']:.1f}/{m0['top5']:.1f}; pooled {m1['pooled']-m0['pooled']:+.1f} [{np.percentile(dp,2.5):+.1f},{np.percentile(dp,97.5):+.1f}]; species-balanced {m1['species']-m0['species']:+.1f} [{np.percentile(ds,2.5):+.1f},{np.percentile(ds,97.5):+.1f}]; without Poveda species-balanced {bal_idx(c1, sp, npv)-bal_idx(c0, sp, npv):+.1f}, pooled {100*(c1[npv].mean()-c0[npv].mean()):+.1f}; right->wrong {int((c0 & ~c1).sum())}, wrong->right {int((~c0 & c1).sum())}")
    lv = np.array([lev_v[k] for k in z['ids']]); b = np.digitize(lv, np.quantile(lv, [1/3, 2/3]))
    print('   by level third (faint, middle, loud), plain -> fainter:', [f'{100*c0[b == i].mean():.1f} -> {100*c1[b == i].mean():.1f}' for i in range(3)])
    ids = g[run+'_dev_ids']; keep = np.array([i not in ex for i in ids]); j = np.array([pos[k] for k in ids[keep]]); sl = list(zd['species_list']); dy = np.array([sl.index(q) for q in zd['species'][j]]); unit = zd['unit'][j]; bd = boot_idx(unit)
    a = (zd['logits__'+key][j] + lp0).argmax(1) == dy; f = (g[run+'_dev'][keep] + lp0).argmax(1) == dy; d = [bal_idx(f, unit, ix) - bal_idx(a, unit, ix) for ix in bd]
    lv = np.array([lev_d[k] for k in ids[keep]]); b = np.digitize(lv, np.quantile(lv, [1/3, 2/3]))
    print(f'   dev set: unit-balanced {100*bal(a, unit):.1f} -> {100*bal(f, unit):.1f}: {100*bal(f, unit)-100*bal(a, unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]; lost {int((a & ~f).sum())}, gained {int((~a & f).sum())}; by level third:', [f'{100*a[b == i].mean():.1f} -> {100*f[b == i].mean():.1f}' for i in range(3)])
