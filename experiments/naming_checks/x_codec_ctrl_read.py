"""Reads codec_ctrl.npz: the control for the band-edge probe, the same bins replaced without a codec look
(evidence.md, section 7)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
s = np.load(HERE/'codec_probe.npz', allow_pickle=True); c = np.load(HERE/'codec_ctrl.npz', allow_pickle=True)
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True); ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']; pos = {k: i for i, k in enumerate(zd['ids'])}
cnt = defaultdict(lambda: [0, 0])
for t in TRAIN:
    cnt[t['species']][0] += (not t['lossless']); cnt[t['species']][1] += 1
for run, key in [('xd_N1', 'n1'), ('xd_N1b', 'n1b')]:
    z = load_pass(run); y = yidx(z); sp = z['species']; per = z['person']; sl = list(z['species_list']); bi = boot_idx(per); full = np.arange(len(y))
    ls = np.array([cnt[q][0]/max(cnt[q][1], 1) for q in sl])
    def pr(l):
        zz = dict(z); zz['logits'] = l; return probs(zz)
    P = {'plain': probs(z), 'codec look': pr(s[run+'_val_cut']), 'mask': pr(c[run+'_val_mask'])}
    C = {k: ranks(v, y) == 0 for k, v in P.items()}
    print(run, 'fold-1 val (all lossless); true species lossy share of train recordings, mean %.0f%%' % (100*ls[y].mean()))
    for k in P:
        m = metrics(P[k], z); print(f"   {k}: P/S/R/T5 {m['pooled']:.1f}/{m['species']:.1f}/{m['recordist']:.1f}/{m['top5']:.1f}; expected lossy share of the predicted species {100*(P[k]*ls).sum(1).mean():.1f}%; top-1 on a species with lossy share over 30%: {100*np.mean(ls[P[k].argmax(1)] > 0.3):.1f}% of recordings")
    for a, b in [('codec look', 'mask'), ('codec look', 'plain'), ('mask', 'plain')]:
        dp = [C[a][ix].mean()*100 - C[b][ix].mean()*100 for ix in bi]; dsb = [bal_idx(C[a], sp, ix) - bal_idx(C[b], sp, ix) for ix in bi]
        dl = [((P[a]*ls).sum(1)[ix].mean() - (P[b]*ls).sum(1)[ix].mean())*100 for ix in bi]
        print(f"   {a} minus {b}: pooled {100*C[a].mean()-100*C[b].mean():+.1f} [{np.percentile(dp,2.5):+.1f},{np.percentile(dp,97.5):+.1f}]; species-balanced {100*bal(C[a], sp)-100*bal(C[b], sp):+.1f} [{np.percentile(dsb,2.5):+.1f},{np.percentile(dsb,97.5):+.1f}]; expected lossy share {100*((P[a]*ls).sum(1).mean()-(P[b]*ls).sum(1).mean()):+.1f} [{np.percentile(dl,2.5):+.1f},{np.percentile(dl,97.5):+.1f}]; right->wrong {int((C[b] & ~C[a]).sum())}, wrong->right {int((~C[b] & C[a]).sum())}")
    ids = s[run+'_dev_ids']; assert list(ids) == list(c[run+'_dev_ids']); keep = np.array([i not in ex for i in ids]); j = np.array([pos[k] for k in ids[keep]]); dsp = zd['species'][j]; unit = zd['unit'][j]; dy = np.array([sl.index(q) for q in dsp]); bd = boot_idx(unit)
    D = {'plain': s[run+'_dev_plain'], 'codec look': s[run+'_dev_cut'], 'mask': c[run+'_dev_mask']}; DC = {k: (v[keep] + lp0).argmax(1) == dy for k, v in D.items()}
    print('   lossless dev files (%d recordings; true species lossy share of train, mean %.0f%%): pooled' % (keep.sum(), 100*ls[dy].mean()), {k: round(100*v.mean(), 1) for k, v in DC.items()}, 'unit-balanced', {k: round(100*bal(v, unit), 1) for k, v in DC.items()})
    for a, b in [('codec look', 'mask'), ('mask', 'plain')]:
        d = [bal_idx(DC[a], unit, ix) - bal_idx(DC[b], unit, ix) for ix in bd]
        print(f"   dev {a} minus {b}: unit-balanced {100*bal(DC[a], unit)-100*bal(DC[b], unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]; lost {int((DC[b] & ~DC[a]).sum())}, gained {int((~DC[b] & DC[a]).sum())}")
