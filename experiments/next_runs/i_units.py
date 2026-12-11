"""Regression over the 91 val species of two-seed accuracy on train count, effective recordists and Tettigoniidae,
plus the train sources of thin val species and the late xeno-canto rows (evidence.md, section 3). Its output is not
kept: one line prints recording ids."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
import csv
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']
m2 = ((ranks(probs(load_pass('xd_N1')), y) == 0).astype(float) + (ranks(probs(load_pass('xd_N1b')), y) == 0))/2
fam = np.array([VM[k]['family'] for k in z['ids']]); cnt = train_counts(); vs = Counter(sp)
by = defaultdict(Counter)
for t in TRAIN: by[t['species']][t['person']] += 1
def eff(c):
    p = np.array(list(c.values()), float); p /= p.sum(); return 1/np.sum(p**2)
S = sorted(vs); acc = np.array([m2[sp == s].mean() for s in S]); n = np.array([cnt[s] for s in S]); u = np.array([len(by[s]) for s in S]); e = np.array([eff(by[s]) if by[s] else 0 for s in S]); tet = np.array([fam[sp == s][0] == 'Tettigoniidae' for s in S], float)
w = np.ones(len(S))
X = np.c_[np.ones(len(S)), np.log2(n+1), np.log2(e+1), tet]
b, *_ = np.linalg.lstsq(X, acc, rcond=None)
print('OLS over 91 val species: acc = %.2f + %.3f*log2(count) + %.3f*log2(effective recordists) + %.3f*Tettigoniidae' % tuple(b))
rng = np.random.default_rng(0); B = []
for _ in range(2000):
    ix = rng.integers(0, len(S), len(S)); bb, *_ = np.linalg.lstsq(X[ix], acc[ix], rcond=None); B.append(bb)
B = np.array(B); print('species-bootstrap ranges:', [(round(np.percentile(B[:, j], 2.5), 3), round(np.percentile(B[:, j], 97.5), 3)) for j in range(4)])
print('corr log count vs log eff recordists: %.2f' % np.corrcoef(np.log2(n+1), np.log2(e+1))[0, 1])
print('median effective recordists by count bin:', [(lo, round(float(np.median(e[(n >= lo) & (n < hi)])), 1)) for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 10**6)]])
# thin species: sources of their train recordings
src = defaultdict(Counter)
for t in TRAIN: src[t['species']][t['cache']] += 1
thin = [s for s in S if cnt[s] < 100]
tot = Counter()
for s in thin: tot.update(src[s])
print('thin val species (<100 train):', len(thin), 'their train recordings by cache:', dict(tot))
print('thin val species with zero iNaturalist train recordings:', sum(src[s]['inat'] == 0 for s in thin), '; with <10:', sum(src[s]['inat'] < 10 for s in thin))
# late xc rows
xs = list(csv.DictReader(open(ROOT/'experiments/expand_data/xc_subset.csv')))
used = {t['id'] for t in TRAIN if t['cache'] == 'xc'}
sel = {r['recording_id'] for r in csv.DictReader(open(ROOT/'data/.cache/expand/snap/selection_for_N1.csv'))} if (ROOT/'data/.cache/expand/snap/selection_for_N1.csv').exists() else set()
rem = {r['recording_id'] for r in csv.DictReader(open(ROOT/'data/.cache/expand/snap/removed_for_N1.csv'))}
ids = [r for r in xs]
late = [r for r in xs if r['recording_id'] not in sel and r['recording_id'] not in rem and ('XC'+r['recording_id'].lstrip('XC')) not in sel]
print('xc_subset', len(xs), 'used in cache', len(used), 'in selection_for_N1', len(sel & {r["recording_id"] for r in xs}), 'in removed_for_N1', len(rem & {r["recording_id"] for r in xs}), 'neither (late)', len(late))
print(' id forms:', xs[0]['recording_id'], list(used)[:2], list(sel)[:2])
lc = Counter(r['species'] for r in late)
print(' late rows: species', len(lc), '; on val species', sum(v for s, v in lc.items() if s in vs), '; on thin val species (<100)', sum(v for s, v in lc.items() if s in vs and cnt[s] < 100), '; on species with <50 train (any)', sum(v for s, v in lc.items() if cnt[s] < 50))
print(' late rows: recordist keys', len(set(r['recordist_key'] for r in late)), 'largest two hold', sum(v for _, v in Counter(r['recordist_key'] for r in late).most_common(2)))
print(' clause', Counter(r['clause'] for r in late))
print(' mean relative increase for the species that gain: median +%.0f%%, max rows for one species %d' % (100*np.median([v/max(cnt[s], 1) for s, v in lc.items()]), max(lc.values())))
