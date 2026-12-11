"""Re-derive what DORSA / ZFMK list for thin classes, and the 345 late rows. Metadata on disk only."""
import sys, csv; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
cnt = train_counts(); z = load_pass('xd_N1'); vs = set(z['species']); classes = list(z['species_list'])
thin = {s for s in classes if cnt.get(s, 0) < 100}; thinval = thin & vs
print('classes', len(classes), 'thin (<100 expanded train)', len(thin), 'thin val', len(thinval))
S = ROOT/'experiments/sourcing'
per = list(csv.DictReader(open(S/'gbif_sound_per_species.csv'))); new = list(csv.DictReader(open(S/'gbif_new_recordists_per_species.csv')))
ds = sorted({r['dataset'] for r in per}); 
for name in ('DORSA - German Orthoptera Collections', 'ZFMK DORSA', 'ZFMK Sound Laboratory', 'Observation.org, Nature data from around the World'):
    a = {r['species']: int(r['sound_records']) for r in per if r['dataset'] == name and r['species'] in classes}
    b = {r['species']: int(r['records_by_new_recordist_names']) for r in new if r['dataset'] == name and r['species'] in classes}
    print(f'\n{name}')
    print('  ALL records: class species %d rows %d | thin classes: species %d rows %d, >=10: %d, >=20: %d | thin val: rows %d, species>=10: %d, >=20: %d' % (len(a), sum(a.values()), sum(s in thin for s in a), sum(v for s, v in a.items() if s in thin), sum(v >= 10 for s, v in a.items() if s in thin), sum(v >= 20 for s, v in a.items() if s in thin), sum(v for s, v in a.items() if s in thinval), sum(v >= 10 for s, v in a.items() if s in thinval), sum(v >= 20 for s, v in a.items() if s in thinval)))
    print('  NEW-NAME records only: class species %d rows %d | thin classes: species %d rows %d, >=10: %d, >=20: %d | thin val: rows %d, species>=10: %d, >=20: %d' % (len(b), sum(b.values()), sum(s in thin for s in b), sum(v for s, v in b.items() if s in thin), sum(v >= 10 for s, v in b.items() if s in thin), sum(v >= 20 for s, v in b.items() if s in thin), sum(v for s, v in b.items() if s in thinval), sum(v >= 10 for s, v in b.items() if s in thinval), sum(v >= 20 for s, v in b.items() if s in thinval)))
    if b: print('  new-name rows: distinct-name count per species (max) %s; lossless rows %d' % (max(int(r['new_recordist_names']) for r in new if r['dataset'] == name), sum(int(r['lossless']) for r in new if r['dataset'] == name and r['species'] in classes)))
# union over the three DORSA listings, new names only, taking the max per species (the ZFMK copy is the same archive)
u = defaultdict(int); tot = defaultdict(int)
for r in new:
    if r['dataset'] in ('DORSA - German Orthoptera Collections', 'ZFMK DORSA', 'ZFMK Sound Laboratory') and r['species'] in classes:
        u[r['species']] = max(u[r['species']], int(r['records_by_new_recordist_names'])); tot[r['species']] += int(r['records_by_new_recordist_names'])
for nm, d in (('max per species (if ZFMK DORSA repeats DORSA)', u), ('sum over listings', tot)):
    print(f'\nthree listings, new names, {nm}: thin classes rows %d; thin classes >=10: %d, >=20: %d; thin VAL species rows %d, >=10: %d, >=20: %d' % (sum(v for s, v in d.items() if s in thin), sum(v >= 10 for s, v in d.items() if s in thin), sum(v >= 20 for s, v in d.items() if s in thin), sum(v for s, v in d.items() if s in thinval), sum(v >= 10 for s, v in d.items() if s in thinval), sum(v >= 20 for s, v in d.items() if s in thinval)))
# the 345 late rows
sub = list(csv.DictReader(open(ROOT/'experiments/expand_data/xc_subset.csv')))
rem = {r['recording_id']: r['rule'] for r in csv.DictReader(open(ROOT/'experiments/expand_data/removed.csv'))}
sel = {r['recording_id'] for r in csv.DictReader(open(ROOT/'experiments/expand_data/selection.csv'))}
ids = {r['recording_id'] for r in sub}
print('\nxc_subset', len(sub), 'selected', len(ids & sel), 'removed', len(ids & set(rem)), 'rules', Counter(rem[i] for i in ids if i in rem).most_common(6))
late = [r for r in sub if rem.get(r['recording_id']) == 'not_downloaded' or (r['recording_id'] not in sel and r['recording_id'] not in rem)]
lc = Counter(r['species'] for r in late); rk = Counter(r['recordist_key'] for r in late)
print('late rows', len(late), 'species', len(lc), '| on thin val species: rows %d species %d, species gaining >=10: %d, >=20: %d | two largest recordist keys hold %d' % (sum(v for s, v in lc.items() if s in thinval), sum(s in thinval for s in lc), sum(v >= 10 for s, v in lc.items() if s in thinval), sum(v >= 20 for s, v in lc.items() if s in thinval), sum(v for _, v in rk.most_common(2))))
