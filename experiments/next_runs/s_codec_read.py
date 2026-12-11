"""Reads codec_probe.npz: xd_N1 on fold-1 val with a 16 kHz band edge imposed, and whether changed answers move toward
species trained mostly on lossy files (evidence.md, section 7)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
s = np.load(HERE/'codec_probe.npz', allow_pickle=True)
print('cut bin', s['cut'], '= %.1f kHz' % (int(s['cut'])*22.05/128), 'template values', float(s['a0']), float(s['a1']))
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True); ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']; pos = {k: i for i, k in enumerate(zd['ids'])}
lossy_share = defaultdict(lambda: [0, 0])
for t in TRAIN:
    lossy_share[t['species']][0] += (not t['lossless']); lossy_share[t['species']][1] += 1
for run, key in [('xd_N1', 'n1'), ('xd_N1b', 'n1b')]:
    z = load_pass(run); y = yidx(z); sp = z['species']; per = z['person']; sl = list(z['species_list']); assert list(s[run+'_val_ids']) == list(z['ids'])
    ls = np.array([lossy_share[q][0]/max(lossy_share[q][1], 1) for q in sl]); heavy = ls >= 0.5
    zz = dict(z); zz['logits'] = s[run+'_val_cut']; p0, p1 = probs(z), probs(zz); bi = boot_idx(per)
    c0, c1 = ranks(p0, y) == 0, ranks(p1, y) == 0
    d = [bal_idx(c1, sp, ix) - bal_idx(c0, sp, ix) for ix in bi]; m0, m1 = metrics(p0, z), metrics(p1, zz)
    print(f"{run} fold-1 val, band edge imposed: P/S/R/T5 {m1['pooled']:.1f}/{m1['species']:.1f}/{m1['recordist']:.1f}/{m1['top5']:.1f} against {m0['pooled']:.1f}/{m0['species']:.1f}/{m0['recordist']:.1f}/{m0['top5']:.1f}; species-balanced change {m1['species']-m0['species']:+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]")
    ch = p0.argmax(1) != p1.argmax(1)
    print(f"   top-1 changes in {ch.sum()} of {len(y)} recordings; probability on species whose train recordings are half or more lossy ({heavy.sum()} classes): {100*p0[:, heavy].sum(1).mean():.1f}% -> {100*p1[:, heavy].sum(1).mean():.1f}%; of the changed, new species has the higher lossy share in {100*np.mean(ls[p1.argmax(1)[ch]] > ls[p0.argmax(1)[ch]]):.0f}%; true-species lossy share of val recordings (mean) {100*ls[y].mean():.0f}%")
    ids = s[run+'_dev_ids']; keep = np.array([i not in ex for i in ids]); j = np.array([pos[k] for k in ids[keep]]); dsp = zd['species'][j]; unit = zd['unit'][j]; dy = np.array([sl.index(q) for q in dsp]); bd = boot_idx(unit)
    print('   dev gate: max |logit diff| plain vs dev_scores.npz %.2e' % np.abs(s[run+'_dev_plain'][keep] - zd['logits__'+key][j]).max())
    a = (s[run+'_dev_plain'][keep] + lp0).argmax(1) == dy; b = (s[run+'_dev_cut'][keep] + lp0).argmax(1) == dy
    d = [bal_idx(b, unit, ix) - bal_idx(a, unit, ix) for ix in bd]
    print(f'   lossless dev files ({keep.sum()} recordings, {len(set(unit))} units): unit-balanced {100*bal(a, unit):.1f} plain, {100*bal(b, unit):.1f} with the edge: {100*bal(b, unit)-100*bal(a, unit):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]; pooled {100*a.mean():.1f} -> {100*b.mean():.1f}; recordings that change right/wrong: {int((a & ~b).sum())} lost, {int((~a & b).sum())} gained')
