"""Where do dev and val errors sit by song level? Proxy from the cache: channel 0 is dB above the recording's
background; per recording, the median over its first four windows of the 99th percentile of channel 0 (0-22 kHz).
Also window count and whether both seeds miss. CPU, saved predictions only (final passes of xd_N1, xd_N1b)."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from common import *
from model import finetune_eco as fe
path = ROOT/'data/.cache/flagship/xd_N1'; info = json.loads((path/'run.json').read_text())
joint = fe.Joint(info['cache'], info.get('eco_cache'), with_eco=True, extras=list(info['extra_caches'].items()))
def level(k):
    rows = joint.rec_rows[k][:4]; spec = joint.raw_group(list(rows))[0][:len(rows), 0]
    return float(np.median([np.percentile(w, 99) for w in spec])), len(joint.rec_rows[k])
def table(name, lev, nw, c1, c2, ce, key, extra=None):
    q = np.quantile(lev, [1/3, 2/3]); b = np.digitize(lev, q)
    print(name, 'level terciles at %.1f and %.1f dB above background' % tuple(q))
    for i, lab in enumerate(['faint third', 'middle third', 'loud third']):
        m = b == i; print(f'   {lab}: n {m.sum()}, xd_N1 {100*c1[m].mean():.1f}, xd_N1b {100*c2[m].mean():.1f}, two-seed average {100*ce[m].mean():.1f}; balanced ({key[1]}) xd_N1 {100*bal(c1[m], key[0][m]):.1f}; windows 1-3: {100*np.mean(nw[m] < 4):.0f}%')
    for lab, m in [('1 to 3 windows', nw < 4), ('4 or more windows', nw >= 4)]:
        print(f'   {lab}: n {m.sum()}, xd_N1 {100*c1[m].mean():.1f}, xd_N1b {100*c2[m].mean():.1f}, average {100*ce[m].mean():.1f}')
    both = ~c1 & ~c2; print(f'   errors: xd_N1 {int((~c1).sum())}, xd_N1b {int((~c2).sum())}, both {int(both.sum())}, the two-seed average {int((~ce).sum())}; of those both miss, faint third {100*np.mean(b[both] == 0):.0f}%, loud third {100*np.mean(b[both] == 2):.0f}%')
    return b, both
# dev
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True); ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']
keep = np.array([i not in ex for i in zd['ids']]); ids = zd['ids'][keep]; sl = list(zd['species_list']); y = np.array([sl.index(q) for q in zd['species'][keep]]); unit = zd['unit'][keep]
def P(l):
    x = l[keep].astype(float) + lp0; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
p1, p2 = P(zd['logits__n1']), P(zd['logits__n1b']); c1, c2, ce = p1.argmax(1) == y, p2.argmax(1) == y, ((p1+p2)/2).argmax(1) == y
L = np.array([level(k) for k in ids]); b, both = table('dev set (422):', L[:, 0], L[:, 1], c1, c2, ce, (unit, 'unit'))
tc = train_counts(); n_tr = np.array([tc.get(q, 0) for q in zd['species'][keep]])
print('   both miss: true species in the average\'s top 5: %.0f%%; mean probability the average gives its wrong answer %.2f; true species with 200+ train recordings: %.0f%%' % (100*np.mean(ranks((p1+p2)/2, y)[both] < 5), ((p1+p2)/2).max(1)[both].mean(), 100*np.mean(n_tr[both] >= 200)))
# val
z = load_pass('xd_N1'); z2 = load_pass('xd_N1b'); yv = yidx(z); q1, q2 = probs(z), probs(z2); d1, d2, de = ranks(q1, yv) == 0, ranks(q2, yv) == 0, ranks((q1+q2)/2, yv) == 0
Lv = np.array([level(k) for k in z['ids']]); bv, bothv = table('fold-1 val (794):', Lv[:, 0], Lv[:, 1], d1, d2, de, (z['species'], 'species'))
pov = np.array(['Poveda' in q for q in z['person']]); m = ~pov; qv = np.quantile(Lv[m, 0], [1/3, 2/3]); bb = np.digitize(Lv[:, 0], qv)
print('   without Poveda, by level third:', [(int((m & (bb == i)).sum()), round(100*d1[m & (bb == i)].mean(), 1), round(100*d2[m & (bb == i)].mean(), 1)) for i in range(3)])
np.savez(HERE/'snr.npz', dev_ids=ids, dev_level=L, val_ids=z['ids'], val_level=Lv)
