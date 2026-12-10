"""Can 'R12's form against the seed-0 member' fail for a larger average? Analogs on disk. And the dev read of a mixed average."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
ref = load_pass('xd_N1'); y = yidx(ref); sp = ref['species']; per = ref['person']; ids = list(ref['ids']); pov = np.array(['oveda' in p for p in per])
def get(run):
    z = load_pass(run); pos = {k: i for i, k in enumerate(z['ids'])}; j = np.array([pos[k] for k in ids])
    x = z['logits'][j].astype(np.float64) + z['log_prior']; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
M = {'s0': get('species_s0'), 'C1': get('xd_C1'), 'S1': get('tm_S1'), 'S3': get('tm_S3'), 'N1': get('xd_N1'), 'N1b': get('xd_N1b')}
bi = boot_idx(per, n=2000)
def line(lab, names, refn):
    a = (ranks(sum(M[n] for n in names)/len(names), y) == 0).astype(float); r = (ranks(M[refn], y) == 0).astype(float)
    d = np.array([bal_idx(a, sp, ix) - bal_idx(r, sp, ix) for ix in bi]); v = 100*bal(a, sp) - 100*bal(r, sp)
    print(f'{lab}: {100*bal(a, sp):.1f} against {100*bal(r, sp):.1f}: {v:+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] sd {d.std():.2f}; without Poveda {100*bal(a[~pov], sp[~pov]) - 100*bal(r[~pov], sp[~pov]):+.1f}; bar (+2.0, range excluding zero, sign without Poveda): {"met" if v >= 2 and np.percentile(d,2.5) > 0 and 100*bal(a[~pov], sp[~pov]) - 100*bal(r[~pov], sp[~pov]) > 0 else "NOT met"}')
line('two control seeds against species_s0 (R10)', ['s0', 'C1'], 's0')
line('three control-data networks against species_s0', ['s0', 'C1', 'S1'], 's0'); line('three (s0, C1, S3)', ['s0', 'C1', 'S3'], 's0')
line('four control-data networks against species_s0', ['s0', 'C1', 'S1', 'S3'], 's0')
line('two expanded seeds against xd_N1 (R10)', ['N1', 'N1b'], 'N1')
line('all six on disk against xd_N1', list(M), 'N1')
# dev: what a mixed average does there
zd = np.load(ROOT/'experiments/expand_data/dev_scores.npz', allow_pickle=True); ex = set(open(ROOT/'experiments/expand_data/dev_exclude_ids.txt').read().split()); lp0 = zd['log_prior__species_s0']
keep = np.array([i not in ex for i in zd['ids']]); unit = zd['unit'][keep]; sl = list(zd['species_list']); yd = np.array([sl.index(q) for q in zd['species'][keep]])
def P(k):
    x = zd['logits__'+k][keep].astype(float) + lp0; x -= x.max(1, keepdims=True); e = np.exp(x); return e/e.sum(1, keepdims=True)
D = {k: P(k) for k in ('n1', 'n1b', 'species_s0', 'c1')}
for lab, ks in (('xd_N1', ['n1']), ('two expanded seeds', ['n1', 'n1b']), ('two expanded + two control seeds', ['n1', 'n1b', 'species_s0', 'c1'])):
    print('dev unit-balanced,', lab, ': %.1f' % (100*bal((sum(D[k] for k in ks).argmax(1) == yd).astype(float), unit)))
