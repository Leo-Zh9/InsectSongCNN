"""Reads swa_xd_N1.npz and swa_xd_N1b.npz: networks with averaged weights against the final pass on fold-1 val
(evidence.md, section 2)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
import os
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True)
ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split())
lp0 = zd['log_prior__species_s0']
for run in ['xd_N1', 'xd_N1b', 'xd_C1']:
    f = HERE/f'swa_{run}.npz'
    if not f.exists(): print(run, 'not ready'); continue
    s = np.load(f, allow_pickle=True); z = load_pass(run); assert list(s['val_ids']) == list(z['ids'])
    y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per); pov = np.array(['Poveda' in q for q in per]); npv = np.where(~pov)[0]
    def pr(l):
        zz = dict(z); zz['logits'] = l; return probs(zz)
    base = pr(s['val_p17']); cb = ranks(base, y) == 0
    print(run, 'final (reloaded):', {k: round(v, 1) for k, v in metrics(base, z).items()})
    for name in ['p17_bn', 'W5', 'W10']:
        p = pr(s['val_'+name]); m = metrics(p, z); c = ranks(p, y) == 0
        d = [bal_idx(c, sp, ix) - bal_idx(cb, sp, ix) for ix in bi]
        print(f"  {name}: pooled {m['pooled']:.1f} species {m['species']:.1f} recordist {m['recordist']:.1f} top5 {m['top5']:.1f} | species minus final {m['species']-100*bal(cb, sp):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] noPov {bal_idx(c, sp, npv)-bal_idx(cb, sp, npv):+.1f}")
    if len(s['dev_ids']):
        ids = s['dev_ids']; keep = np.array([i not in ex for i in ids]); pos = {k: i for i, k in enumerate(zd['ids'])}
        j = np.array([pos[k] for k in ids[keep]]); dsp = zd['species'][j]; unit = zd['unit'][j]; sl = list(zd['species_list']); dy = np.array([sl.index(q) for q in dsp])
        key = {'xd_N1': 'n1', 'xd_N1b': 'n1b'}[run]
        print('  dev gate: max |logit diff| vs dev_scores.npz %.2e' % np.abs(s['dev_p17'][keep] - zd['logits__'+key][j]).max())
        bd = boot_idx(unit)
        c0 = (s['dev_p17'][keep] + lp0).argmax(1) == dy
        for name in ['W5', 'W10']:
            c = (s['dev_'+name][keep] + lp0).argmax(1) == dy; d = [bal_idx(c, unit, ix) - bal_idx(c0, unit, ix) for ix in bd]
            print(f'  dev {name}: unit-balanced {100*bal(c, unit):.1f} vs final {100*bal(c0, unit):.1f}: {100*bal(c, unit)-100*bal(c0, unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]')
