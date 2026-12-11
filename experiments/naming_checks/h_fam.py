"""Fold-1 val accuracy by family inside each rate group, and by val recordings and windows per species (evidence.md,
section 3)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']
pov = np.array(['Poveda' in q for q in per])
m2 = ((ranks(probs(load_pass('xd_N1')), y) == 0).astype(float) + (ranks(probs(load_pass('xd_N1b')), y) == 0))/2
mc = ((ranks(probs(load_pass('xd_C1')), y) == 0).astype(float) + (ranks(probs(load_pass('species_s0')), y) == 0))/2
sr = np.array([int(VM[k]['native_sr'] or 0) for k in z['ids']]); hi = sr > 100000
fam = np.array([VM[k]['family'] for k in z['ids']]); cnt = train_counts()
print('family within rate group (n, expanded acc, control acc):')
for f in ['Tettigoniidae', 'Acrididae', 'Gryllidae', 'Trigonidiidae']:
    a = (fam == f) & hi; b = (fam == f) & ~hi
    print(f'  {f}: >96k n {a.sum()} {100*m2[a].mean():.1f} / {100*mc[a].mean():.1f} | other n {b.sum()} {100*m2[b].mean():.1f} / {100*mc[b].mean():.1f}')
print('species-balanced by train count: Tettigoniidae vs other families (species, acc expanded)')
vs = Counter(sp); fs = {s: fam[sp == s][0] for s in vs}
for lo, hi_ in [(0, 50), (50, 100), (100, 200), (200, 10**6)]:
    T = [s for s in vs if lo <= cnt[s] < hi_ and fs[s] == 'Tettigoniidae']; O = [s for s in vs if lo <= cnt[s] < hi_ and fs[s] != 'Tettigoniidae']
    f = lambda S: 100*np.mean([m2[sp == s].mean() for s in S]) if S else float('nan')
    print(f'  train {lo}-{hi_}: Tettigoniidae {len(T)} sp {f(T):.1f} | others {len(O)} sp {f(O):.1f}')
# top two hi-rate recordists: their species and counts
top = [p for p, _ in Counter(per[hi]).most_common(2)]
for i, p in enumerate(top):
    m = per == p; print(f'hi-rate recordist #{i+1}: n {m.sum()}, species {len(set(sp[m]))}, families {dict(Counter(fam[m]))}, median train count of their species {np.median([cnt[s] for s in sp[m]]):.0f}, expanded {100*m2[m].mean():.1f} control {100*mc[m].mean():.1f}, native rates {dict(Counter(sr[m]))}')
# one-recording species
one = [s for s in vs if vs[s] == 1]
print('one-recording val species: %d; expanded acc %.1f; of them Tettigoniidae %d; median train %d' % (len(one), 100*np.mean([m2[sp == s].mean() for s in one]), sum(fs[s] == 'Tettigoniidae' for s in one), np.median([cnt[s] for s in one])))
# single-recordist species
sr1 = [s for s in vs if len(set(per[sp == s])) == 1]; print('val species with one recordist:', len(sr1))
# short recordings by species count control
nw = np.array([VM[k]['n_win'] for k in z['ids']])
for lo, hi_ in [(0, 100), (100, 10**6)]:
    b = np.array([lo <= cnt[s] < hi_ for s in sp])
    print(f'train {lo}-{hi_}: 1-3 windows n {(b&(nw<4)).sum()} acc {100*m2[b&(nw<4)].mean():.1f} | 4+ windows n {(b&(nw>=4)).sum()} acc {100*m2[b&(nw>=4)].mean():.1f}')
