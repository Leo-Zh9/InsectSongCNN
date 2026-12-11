"""Fold-1 val by native sample rate: the above-96 kHz group against the rest, expanded against control networks
(evidence.md, section 3)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
import csv
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; sl = list(z['species_list'])
pov = np.array(['Poveda' in q for q in per])
c = {r: ranks(probs(load_pass(r)), y) == 0 for r in ['xd_N1', 'xd_N1b', 'xd_C1', 'species_s0']}
r5 = ranks(probs(z), y) < 5
sr = np.array([int(VM[k]['native_sr'] or 0) for k in z['ids']]); hi = sr > 100000
fam = np.array([VM[k]['family'] for k in z['ids']])
cnt = train_counts()
print('== >96 kHz val recordings:', hi.sum(), 'recordists', len(set(per[hi])), 'species', len(set(sp[hi])), 'families', Counter(fam[hi]))
print('largest recordist share of the group: %d' % Counter(per[hi]).most_common(1)[0][1])
print('expanded/control mean acc: hi %.1f / %.1f ; rest-nonPoveda %.1f / %.1f' % (100*(c['xd_N1'][hi].mean()+c['xd_N1b'][hi].mean())/2, 100*(c['xd_C1'][hi].mean()+c['species_s0'][hi].mean())/2, 100*(c['xd_N1'][~hi&~pov].mean()+c['xd_N1b'][~hi&~pov].mean())/2, 100*(c['xd_C1'][~hi&~pov].mean()+c['species_s0'][~hi&~pov].mean())/2))
print('top5 N1: hi %.1f rest-nonPov %.1f' % (100*r5[hi].mean(), 100*r5[~hi&~pov].mean()))
# species-controlled: by train-count bin and family, hi vs rest
print('by expanded train count of the species: hi-rate n, acc (mean N1,N1b) | other rates n, acc')
m2 = (c['xd_N1'].astype(float)+c['xd_N1b'])/2
for lo, hi_ in [(0, 50), (50, 100), (100, 200), (200, 10**6)]:
    b = np.array([lo <= cnt[s] < hi_ for s in sp])
    print(f'  train {lo}-{hi_}: hi n {(b&hi).sum()} acc {100*m2[b&hi].mean():.1f} | other n {(b&~hi).sum()} acc {100*m2[b&~hi].mean():.1f} | other nonPov n {(b&~hi&~pov).sum()} acc {100*m2[b&~hi&~pov].mean():.1f}')
print('Tettigoniidae only: hi n %d acc %.1f | other n %d acc %.1f' % ((hi&(fam=='Tettigoniidae')).sum(), 100*m2[hi&(fam=='Tettigoniidae')].mean(), (~hi&(fam=='Tettigoniidae')).sum(), 100*m2[~hi&(fam=='Tettigoniidae')].mean()))
# same species recorded at both rates
both = [s for s in set(sp[hi]) if (sp[~hi] == s).any()]
a = np.isin(sp, both)
print('species with val recordings at both rate groups: %d; hi n %d acc %.1f | other n %d acc %.1f' % (len(both), (a&hi).sum(), 100*m2[a&hi].mean(), (a&~hi).sum(), 100*m2[a&~hi].mean()))
# share of training for those species that is >96k
trhi = Counter(t['species'] for t in TRAIN if int(t['native_sr'] or 0) > 100000)
S = sorted(set(sp[hi]))
print('for the %d species in the hi group: median share of their train recordings that is >96k: %.2f; median train count %d' % (len(S), np.median([trhi[s]/max(cnt[s], 1) for s in S]), np.median([cnt[s] for s in S])))
# per-recordist acc in hi group
by = defaultdict(list)
for i in np.where(hi)[0]: by[per[i]].append(m2[i])
print('per-recordist acc in hi group (n, acc):', sorted([(len(v), round(100*np.mean(v))) for v in by.values()], reverse=True))
print('\n== family table (N1/N1b mean), all val: family n species acc species-balanced')
for f in sorted(set(fam)):
    m = fam == f; S = set(sp[m]); print(f'  {f}: n {m.sum()}, species {len(S)}, pooled {100*m2[m].mean():.1f}, species-bal {100*np.mean([m2[sp==s].mean() for s in S]):.1f}, median train {np.median([cnt[s] for s in S]):.0f}')
print('\n== late xeno-canto rows not in any cache')
xs = list(csv.DictReader(open(ROOT/'experiments/expand_data/xc_subset.csv')))
print('xc_subset rows', len(xs), 'cols', list(xs[0])[:12])
incache = {t['id'] for t in TRAIN if t['cache'] == 'xc'}
