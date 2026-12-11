"""Upper bound for the DORSA and ZFMK listings: every listed record on thin classes and thin val species, with no
screen (evidence.md, section 6)."""
import sys, csv; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
cnt = train_counts(); z = load_pass('xd_N1'); vs = set(z['species']); classes = list(z['species_list'])
thin = {s for s in classes if cnt.get(s, 0) < 100}; thinval = thin & vs
S = ROOT/'experiments/sourcing'; per = list(csv.DictReader(open(S/'gbif_sound_per_species.csv'))); new = list(csv.DictReader(open(S/'gbif_new_recordists_per_species.csv')))
names = ('DORSA - German Orthoptera Collections', 'ZFMK DORSA', 'ZFMK Sound Laboratory')
for lab, rows, col in (('ALL listed records, no screen (upper bound; includes held and train recordists)', per, 'sound_records'), ('records by names new to the project', new, 'records_by_new_recordist_names')):
    tot = defaultdict(int)
    for r in rows:
        if r['dataset'] in names and r['species'] in classes: tot[r['species']] += int(r[col])
    print(lab); print('  summed over the three listings: thin classes with any %d, >=10: %d, >=20: %d of %d | thin VAL species with any %d, >=10: %d, >=20: %d of %d' % (sum(s in thin for s in tot), sum(v >= 10 for s, v in tot.items() if s in thin), sum(v >= 20 for s, v in tot.items() if s in thin), len(thin), sum(s in thinval for s in tot), sum(v >= 10 for s, v in tot.items() if s in thinval), sum(v >= 20 for s, v in tot.items() if s in thinval), len(thinval)))
    print('  expected d by the formula of evidence section 6 (thin val species gaining 20+ x 7 / 91): %+.2f' % (sum(v >= 20 for s, v in tot.items() if s in thinval)*7/91))
# observation.org with derivatives allowed, from the combined table
comb = list(csv.DictReader(open(S/'combined_per_species.csv')))
o = {r['species']: int(r['observation_org_derivatives_allowed'] or 0) for r in comb}; oa = {r['species']: int(r['observation_org_records'] or 0) for r in comb}
print('observation.org, derivatives allowed: thin classes rows %d, >=10: %d, >=20: %d | thin val rows %d, >=10: %d, >=20: %d' % (sum(v for s, v in o.items() if s in thin), sum(v >= 10 for s, v in o.items() if s in thin), sum(v >= 20 for s, v in o.items() if s in thin), sum(v for s, v in o.items() if s in thinval), sum(v >= 10 for s, v in o.items() if s in thinval), sum(v >= 20 for s, v in o.items() if s in thinval)))
print('observation.org, every licence: thin val rows %d, >=20: %d' % (sum(v for s, v in oa.items() if s in thinval), sum(v >= 20 for s, v in oa.items() if s in thinval)))
