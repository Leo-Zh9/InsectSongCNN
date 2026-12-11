"""Low-song pool as the index files describe it: no shard is read. Counts only, no recordist is printed.
A pool window: a stored window of a cached training recording whose song score (excess_p99_db) is under 13
and that is not mostly digital silence. Strata as in experiments/diversity (Part 3)."""
import sys, csv, math
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, TRAIN
tr = {t['id']: t for t in TRAIN}
src = {'fold-1 train': ROOT/'data/clips.csv', 'iNaturalist': ROOT/'data/.cache/expand/inat/clips.csv',
       'xeno-canto rows': ROOT/'data/.cache/expand/xc/clips.csv'}
want = {'fold-1 train': 'v3', 'iNaturalist': 'inat', 'xeno-canto rows': 'xc'}
def eff(c):
    n = sum(c.values()); return 1/sum((v/n)**2 for v in c.values()) if n else 0
def top2(c):
    n = sum(c.values()); return 100*sum(v for _, v in c.most_common(2))/n if n else 0
rows = []
for name, f in src.items():
    for r in csv.DictReader(open(f)):
        t = tr.get(r['recording_id'])
        if t is None or t['cache'] != want[name]: continue
        if float(r['digital_silence_frac']) >= 0.5: continue
        s = float(r['excess_p99_db'])
        if s >= 13: continue
        rows.append((name, r['recording_id'], t['person'], t['species'], s, int(float(r['native_sr'])), t['lossless']))
def report(label, sel):
    w = Counter(p for _, _, p, *_ in sel); recs = {x[1] for x in sel}
    sq = Counter({p: math.sqrt(v) for p, v in w.items()})
    low = [x for x in sel if x[5] in (44100, 48000)]; wl = Counter(x[2] for x in low)
    print(f'{label:44s} windows {len(sel):6d}  recordings {len(recs):5d}  recordists {len(w):4d} (effective {eff(w):6.1f})'
          f'  top two {top2(w):4.1f}% by count, {top2(sq):4.1f}% by square-root draws (effective {eff(sq):6.1f})'
          f'  44.1/48 kHz windows {len(low):6d} from {len(wl):4d} recordists  species {len({x[3] for x in sel})}')
for lo, hi, lab in ((-99, 13, 'score under 13'), (9.5, 12, 'score 9.5 to under 12')):
    print(lab)
    for name in list(src) + ['all three']:
        sel = [x for x in rows if lo <= x[4] < hi and (name == 'all three' or x[0] == name)]
        report('  ' + name, sel)
sel = [x for x in rows if 9.5 <= x[4] < 12]
print('lossless share of 9.5 to under 12 windows, iNaturalist: %.0f%%' % (100*sum(x[6] for x in sel if x[0] == 'iNaturalist')/max(1, sum(1 for x in sel if x[0] == 'iNaturalist'))))
per = Counter(x[2] for x in sel)
v = sorted(per.values())
print('windows per recordist, 9.5 to under 12: median %d, 90th percentile %d, max %d; recordists with 5 or more: %d' % (v[len(v)//2], v[int(.9*len(v))], v[-1], sum(1 for a in v if a >= 5)))
cap = Counter({p: min(n, 30) for p, n in per.items()})
print('with at most 30 windows a recordist: %d windows, top two %.1f%%, effective %.1f' % (sum(cap.values()), top2(cap), eff(cap)))
