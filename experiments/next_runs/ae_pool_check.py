"""Why the iNaturalist pool is small: stored windows against cached song windows, per source. Index files only."""
import sys, csv
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, TRAIN
tr = {t['id']: t for t in TRAIN}
for name, f, c in (('fold-1 train', ROOT/'data/clips.csv', 'v3'), ('iNaturalist', ROOT/'data/.cache/expand/inat/clips.csv', 'inat'), ('xeno-canto rows', ROOT/'data/.cache/expand/xc/clips.csv', 'xc')):
    allw = 0; inw = 0; sc = []; sil = 0; recs = set(); allrecs = set(); nwin = Counter()
    for r in csv.DictReader(open(f)):
        allw += 1; allrecs.add(r['recording_id'])
        t = tr.get(r['recording_id'])
        if t is None or t['cache'] != c: continue
        inw += 1; recs.add(r['recording_id']); nwin[r['recording_id']] += 1
        sc.append(float(r['excess_p99_db'])); sil += float(r['digital_silence_frac']) >= 0.5
    sc = np.array(sc); cached = sum(tr[k]['n_win'] for k in recs)
    print(f'{name}: stored windows {allw} of {len(allrecs)} recordings; of cached train recordings {inw} windows, {len(recs)} recordings; cached song windows {cached}')
    print(f'   score under 13: {int((sc < 13).sum())} ({100*(sc < 13).mean():.1f}%)  13 to 16: {int(((sc >= 13) & (sc < 16)).sum())}  16 to 20: {int(((sc >= 16) & (sc < 20)).sum())}  mostly silent {sil};  score quartiles {np.percentile(sc, [5, 25, 50, 75]).round(1)}')
    v = np.array(list(nwin.values())); print(f'   stored windows per recording: median {int(np.median(v))}, max {v.max()}')
