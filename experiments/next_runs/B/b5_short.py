"""The unused xeno-canto wav rows that the survey's pool left out (k_mp3.out line: 5,439 rows, 1,363 on thin val species). Why are they out?"""
import sys, csv; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'data'))
from model import finetune_eco as fe
z = load_pass('xd_N1'); classes = set(z['species_list']); vs = set(z['species']); cnt = train_counts(); thinval = {s for s in vs if cnt[s] < 100}; thin = {s for s in classes if cnt.get(s, 0) < 100}
split = {r['recording_id']: r['split'] for r in csv.DictReader(open(fe.SPLIT))}
rows = list(csv.DictReader(open(ROOT/'data/records.csv'))); print('records.csv columns', list(rows[0].keys()))
key = fe.unit_key; allrows = {r['recording_id']: r for r in rows}; held = set()
for k, s in split.items():
    if s in ('val', 'test') and k in allrows: held.add(key(allrows[k]['recordist']))
for r in csv.DictReader(open(fe.ECO_RECORDS)):
    if r.get('eco_part') != 'train': held.add(key(r.get('recordist') or ''))
used = {t['id'] for t in TRAIN}; train_people = {key(t['person']) for t in TRAIN}
xs = {r['recording_id'] for r in csv.DictReader(open(ROOT/'experiments/expand_data/xc_subset.csv'))}
add = {r['recording_id'] for r in csv.DictReader(open(ROOT/'experiments/sourcing/pool_addable_ids.csv'))}
print('split values', Counter(split.values()))
wav = [r for r in rows if r['audio_format'] != 'audio/mpeg' and r['species'] in classes and r['recording_id'] not in split and r['recording_id'] not in used and key(r['recordist']) not in held and r['recording_id'] not in xs]
print('unused non-held wav rows on class species, not in the D16 subset:', len(wav), '; in the survey pool', sum(r['recording_id'] in add for r in wav))
out = [r for r in wav if r['recording_id'] not in add]
def dur(r):
    try: return float(r['duration_s'])
    except: return float('nan')
def why(r):
    d = dur(r)
    if r.get('time_expanded_suspect') == 'True': return 'altered'
    if 'nd' in r['license'].lower(): return 'no-derivatives'
    if not (d == d): return 'no duration'
    if d < 4.9: return 'under 4.9 s'
    if d < 6: return '4.9 to 6 s'
    return '6 s or more, other reason'
print('outside the pool:', len(out), Counter(why(r) for r in out).most_common())
tv = [r for r in out if r['species'] in thinval]; print(' on thin val species:', len(tv), Counter(why(r) for r in tv).most_common())
for lab in ('4.9 to 6 s', '6 s or more, other reason'):
    S = [r for r in out if why(r) == lab]; sc = Counter(r['species'] for r in S); pc = Counter(key(r['recordist']) for r in S)
    print(f'\n[{lab}] rows {len(S)}; recordist keys {len(pc)}, two largest hold {sum(v for _, v in pc.most_common(2))}; by a recordist not in training {sum(v for p, v in pc.items() if p not in train_people)}')
    print(f'   thin classes: rows {sum(v for s, v in sc.items() if s in thin)}, species >=10: {sum(v>=10 for s, v in sc.items() if s in thin)}, >=20: {sum(v>=20 for s, v in sc.items() if s in thin)} | thin VAL species: rows {sum(v for s, v in sc.items() if s in thinval)} over {sum(s in thinval for s in sc)} species, >=10: {sum(v>=10 for s, v in sc.items() if s in thinval)}, >=20: {sum(v>=20 for s, v in sc.items() if s in thinval)}')
    print('   thin val species with most (rows, expanded train count):', sorted(((v, cnt[s]) for s, v in sc.items() if s in thinval), reverse=True)[:12])
    if lab.startswith('6 s'):
        cols = [k for k in rows[0] if k not in ('recording_id', 'species', 'recordist', 'license', 'duration_s')]
        for k in ('temperature_c', 'quality', 'sound_type', 'recording_method', 'life_stage', 'sex'):
            if k in rows[0]: print('   ', k, Counter((r[k] or 'empty')[:25] for r in S).most_common(5))
# training-set view: how many train recordings are 5 to 6 s, i.e. is a one-window recording a normal training row?
print('\ntrain recordings by song windows:', Counter(min(t['n_win'], 4) for t in TRAIN).most_common())
