"""Train table (expanded and control) and val meta. Reads train and val rows only; never a test row."""
import csv, json, sys, pickle
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'data'))
OUT = Path(__file__).parent
from model import baselines
from model import finetune_eco as fe
rec = baselines.load_rows()
eco = fe.eco_records()
def idx(root):
    by = defaultdict(lambda: {'n': 0})
    for r in csv.DictReader(open(Path(root)/'index.csv')):
        d = by[r['recording_id']]; d['part'] = r['part']; d['n'] += 1; d['native_sr'] = r.get('native_sr', '')
    return by
train = []
v3 = idx(ROOT/'data/.cache/v3')
val_meta = {}
for k, d in v3.items():
    if d['part'] == 'train':
        r = rec[k]; train.append(dict(id=k, species=r['species'], person=r['person'], cache='v3', n_win=d['n'], native_sr=d['native_sr'], lossless=True))
    elif d['part'] == 'val':
        r = rec[k]; val_meta[k] = dict(n_win=d['n'], native_sr=d['native_sr'], genus=r['genus'], family=r['family'], person=r['person'], species=r['species'])
ec = idx(ROOT/'data/.cache/eco/v3')
for k, d in ec.items():
    if d['part'] == 'train':
        r = eco[k]; train.append(dict(id=k, species=r['species'], person=r['person'], cache='eco', n_win=d['n'], native_sr=d['native_sr'], lossless=True))
for name in ('inat', 'bioacoustica', 'xc'):
    root = ROOT/f'data/.cache/expand/{name}/v3'
    ix = idx(root); er = fe.extra_records(root, name)
    for k, r in er.items():
        if r['part'] == 'train':
            train.append(dict(id=k, species=r['species'], person=r['person'], cache=name, n_win=ix[k]['n'], native_sr=ix[k]['native_sr'], lossless=r['lossless']))
print(Counter(t['cache'] for t in train), len(train), len(val_meta))
# duration for val from records.csv (val rows only)
dur = {}
for r in csv.DictReader(open(ROOT/'data/records.csv')):
    if r['recording_id'] in val_meta:
        val_meta[r['recording_id']]['duration_s'] = float(r['duration_s'] or 'nan'); val_meta[r['recording_id']]['device'] = r['recording_device']; val_meta[r['recording_id']]['mic'] = r['microphone']
pickle.dump(dict(train=train, val_meta=val_meta), open(OUT/'tables.pkl', 'wb'))
