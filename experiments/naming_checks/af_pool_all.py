"""Every stored iNaturalist window under the song rule, by what the cache build did with its recording. Counts only."""
import csv, sys
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[2]
part = {}
f = ROOT/'data/.cache/expand/inat/v3/records.csv'
rd = csv.DictReader(open(f)); cols = rd.fieldnames
for r in rd: part[r['recording_id']] = r.get('part', '?')
used = {}
f2 = ROOT/'data/.cache/expand/inat/v3/used.csv'
rd2 = csv.DictReader(open(f2)); print('used.csv columns:', [c for c in rd2.fieldnames if c not in ('person', 'login', 'observer')])
keycol = [c for c in rd2.fieldnames if 'status' in c or 'reason' in c or 'part' in c or 'used' in c]
for r in rd2: used[r['recording_id']] = '/'.join(r[c] for c in keycol)
n = Counter(); n13 = Counter(); nrec = {}
for r in csv.DictReader(open(ROOT/'data/.cache/expand/inat/clips.csv')):
    k = part.get(r['recording_id'], 'not in cache: ' + used.get(r['recording_id'], 'no row'))
    n[k] += 1
    if float(r['excess_p99_db']) < 13 and float(r['digital_silence_frac']) < 0.5:
        n13[k] += 1; nrec.setdefault(k, set()).add(r['recording_id'])
for k, v in n.most_common(): print(f'{k:60s} stored windows {v:6d}  under 13: {n13[k]:5d} from {len(nrec.get(k, ())):4d} recordings')
# the stratum of the rule (9.5 to under 12), train-side rows by status; recordists are not in the index, so recordings only
m = Counter(); mrec = {}
for r in csv.DictReader(open(ROOT/'data/.cache/expand/inat/clips.csv')):
    k = part.get(r['recording_id'], 'not in cache: ' + used.get(r['recording_id'], 'no row'))
    if 9.5 <= float(r['excess_p99_db']) < 12 and float(r['digital_silence_frac']) < 0.5:
        m[k] += 1; mrec.setdefault(k, set()).add(r['recording_id'])
print('score 9.5 to under 12:')
for k, v in m.most_common(): print(f'  {k:60s} windows {v:5d} from {len(mrec[k]):4d} recordings')
