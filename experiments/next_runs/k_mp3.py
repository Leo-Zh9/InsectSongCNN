"""Unused xeno-canto rows by format. Reads recordist names of held rows (to exclude them), never a test label."""
import sys, csv; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'data'))
from model import finetune_eco as fe, baselines
import create_splits as cs
z = load_pass('xd_N1'); classes = set(z['species_list']); vs = Counter(z['species']); cnt = train_counts()
split = {r['recording_id']: r['split'] for r in csv.DictReader(open(fe.SPLIT))}
rows = list(csv.DictReader(open(ROOT/'data/records.csv')))
print('records.csv rows', len(rows), 'formats', Counter(r['audio_format'] for r in rows).most_common(5))
key = fe.unit_key
# held recordist keys: persons of val/test rows of the split (names only) + ECO held
held = set()
allrows = {r['recording_id']: r for r in rows}
for k, s in split.items():
    if s in ('val', 'test') and k in allrows: held.add(key(allrows[k]['recordist']))
for r in csv.DictReader(open(fe.ECO_RECORDS)):
    if r.get('eco_part') != 'train': held.add(key(r.get('recordist') or ''))
train_people = {key(t['person']) for t in TRAIN}
used = {t['id'] for t in TRAIN}
mp3 = [r for r in rows if r['audio_format'] == 'audio/mpeg' and r['species'] in classes and r['recording_id'] not in split and r['recording_id'] not in used]
print('mp3 rows on class species, in no split part and not trained on:', len(mp3))
ok = [r for r in mp3 if key(r['recordist']) not in held and r['time_expanded_suspect'] != 'True']
nd = [r for r in ok if 'nd' in r['license']]
ok = [r for r in ok if 'nd' not in r['license']]
ok5 = [r for r in ok if float(r['duration_s'] or 0) >= 5]
print(' after dropping held recordists (name key only; no fingerprint or outing screen), altered and ND licences (%d): %d; of 5 s or more: %d' % (len(nd), len(ok), len(ok5)))
ok = ok5
pk = Counter(key(r['recordist']) for r in ok)
print(' recordists', len(pk), '; new to training', sum(1 for p in pk if p not in train_people), 'holding', sum(v for p, v in pk.items() if p not in train_people), 'rows; largest recordist', pk.most_common(1)[0][1])
sc = Counter(r['species'] for r in ok)
print(' species', len(sc), '; rows on val species', sum(v for s, v in sc.items() if s in vs), '; on val species with <100 train', sum(v for s, v in sc.items() if s in vs and cnt[s] < 100), 'over', sum(1 for s in sc if s in vs and cnt[s] < 100), 'species; rows on any class species with <100 train', sum(v for s, v in sc.items() if cnt[s] < 100))
print(' thin val species gaining >=20 rows:', sum(1 for s, v in sc.items() if s in vs and cnt[s] < 100 and v >= 20), '; >=10:', sum(1 for s, v in sc.items() if s in vs and cnt[s] < 100 and v >= 10))
print(' class species gaining >=20 rows:', sum(v >= 20 for v in sc.values()), '; rows with a temperature label:', sum(1 for r in ok if r['temperature_c']))
# wav rows still unused (D16's left-out part)
wav = [r for r in rows if r['audio_format'] != 'audio/mpeg' and r['species'] in classes and r['recording_id'] not in split and r['recording_id'] not in used and key(r['recordist']) not in held]
xs = {r['recording_id'] for r in csv.DictReader(open(ROOT/'experiments/expand_data/xc_subset.csv'))}
rest = [r for r in wav if r['recording_id'] not in xs]
pc = Counter(key(r['recordist']) for r in rest)
print('wav rows on class species, unused, not in the subset list:', len(rest), '; two largest recordists hold', sum(v for _, v in pc.most_common(2)), '; rows on thin val species', sum(1 for r in rest if r['species'] in vs and cnt[r['species']] < 100))
