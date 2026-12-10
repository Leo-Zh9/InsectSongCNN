"""Re-derivation, as a saved script, of the concentrated-species figure (evidence section 3): val species under 100
train recordings, split by whether one recordist unit holds over half of the species' train recordings. Accuracy is
the mean of xd_N1 and xd_N1b (final passes), species as the unit."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']
m2 = ((ranks(probs(load_pass('xd_N1')), y) == 0).astype(float) + (ranks(probs(load_pass('xd_N1b')), y) == 0))/2
cnt = train_counts(); by = defaultdict(Counter)
for t in TRAIN: by[t['species']][t['person']] += 1
S = sorted(set(sp)); thin = [s for s in S if cnt[s] < 100]
top = {s: max(by[s].values())/sum(by[s].values()) for s in thin}
a = np.array([m2[sp == s].mean() for s in thin]); conc = np.array([top[s] > 0.5 for s in thin]); n = np.array([cnt[s] for s in thin]); u = np.array([len(by[s]) for s in thin])
print('thin val species', len(thin), '| one unit over half:', conc.sum(), 'accuracy %.1f' % (100*a[conc].mean()), '| others:', (~conc).sum(), 'accuracy %.1f' % (100*a[~conc].mean()))
print('median train recordings: %.0f against %.0f; median recordist units: %.0f against %.0f' % (np.median(n[conc]), np.median(n[~conc]), np.median(u[conc]), np.median(u[~conc])))
rng = np.random.default_rng(0); d = []
for _ in range(2000):
    ix = rng.integers(0, len(thin), len(thin)); c = conc[ix]
    if c.sum() and (~c).sum(): d.append(100*(a[ix][c].mean() - a[ix][~c].mean()))
print('difference %.1f, species-bootstrap range %.1f to %.1f' % (100*(a[conc].mean() - a[~conc].mean()), np.percentile(d, 2.5), np.percentile(d, 97.5)))
allc = [s for s in by if sum(by[s].values()) < 100]; print('classes under 100 train recordings:', len(allc), '; with one unit over half:', sum(max(by[s].values())/sum(by[s].values()) > 0.5 for s in allc), '; all classes with one unit over half:', sum(max(by[s].values())/sum(by[s].values()) > 0.5 for s in by), 'of', len(by))
