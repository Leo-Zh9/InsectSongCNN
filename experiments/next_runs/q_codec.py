"""Is a codec band edge visible in the cached input? Per-bin statistics of raw cache values (train part of the
iNaturalist cache and of v3's cache), lossy against lossless. Train rows only."""
import sys, csv; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
sys.path.insert(0, str(ROOT))
from model import flagship as fl, finetune_eco as fe
root = ROOT/'data/.cache/expand/inat/v3'
c = fl.Cache(root); er = fe.extra_records(root, 'inat'); rng = np.random.default_rng(0)
def stats(ids, n=250):
    ids = list(ids); pick = [ids[i] for i in rng.permutation(len(ids))[:n]]
    top = []; prof0 = []; prof1 = []
    for k in pick:
        r = c.rec_rows[k][0]; x = np.asarray(c.spec[r], np.float32)      # 2 x 129 x 430
        m0, m1 = x[0].mean(1), x[1].mean(1); prof0.append(m0); prof1.append(m1)
        # band edge: highest bin whose channel-1 time-mean is within 20 dB of the 2-8 kHz median level
        ref = np.median(m1[12:47]); live = np.where(m1 > ref - 25)[0]; top.append(live.max() if len(live) else 0)
    return np.array(top), np.mean(prof0, 0), np.mean(prof1, 0), np.array(prof1)
tr = [k for k, r in er.items() if r['part'] == 'train']
lossy = [k for k in tr if not er[k]['lossless']]; ll = [k for k in tr if er[k]['lossless']]
print('iNaturalist train recordings: lossy', len(lossy), 'lossless', len(ll))
hz = lambda b: round(b*22050/128)
out = {}
for name, ids in [('lossy', lossy), ('lossless', ll)]:
    top, p0, p1, P1 = stats(ids); out[name] = (top, p0, p1)
    print(name, 'highest live bin (Hz), percentiles 5/25/50/75/95:', [hz(np.percentile(top, q)) for q in (5, 25, 50, 75, 95)], '| share with edge under 20 kHz: %.2f, under 17 kHz: %.2f' % ((top < 116).mean(), (top < 99).mean()))
    print('   mean raw ch1 (window minus level, dB) at 10 / 14 / 16 / 18 / 20 / 21.5 kHz:', [round(float(p1[int(f*128/22.05)]), 1) for f in (10, 14, 16, 18, 20, 21.5)])
    print('   mean raw ch0 (window minus background) at the same:', [round(float(p0[int(f*128/22.05)]), 1) for f in (10, 14, 16, 18, 20, 21.5)])
v3 = fl.Cache(ROOT/'data/.cache/v3'); c = v3
ids = [k for k in v3.recordings('train')]
top, p0, p1, _ = stats(ids, 250)
print('fold-1 train (all lossless wav): highest live bin percentiles', [hz(np.percentile(top, q)) for q in (5, 25, 50, 75, 95)], '| edge under 20 kHz: %.2f, under 17 kHz: %.2f' % ((top < 116).mean(), (top < 99).mean()))
print('   mean raw ch1 at 10 / 14 / 16 / 18 / 20 / 21.5 kHz:', [round(float(p1[int(f*128/22.05)]), 1) for f in (10, 14, 16, 18, 20, 21.5)])
np.savez(HERE/'codec_profiles.npz', lossy_top=out['lossy'][0], lossless_top=out['lossless'][0], lossy_p1=out['lossy'][2], lossless_p1=out['lossless'][2], lossy_p0=out['lossy'][1], lossless_p0=out['lossless'][1])
