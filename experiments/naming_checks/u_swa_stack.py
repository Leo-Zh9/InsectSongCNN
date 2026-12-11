"""Do averaged weights add to a two-seed average? Same sets as d_swa.py (W10 = weights of p08..p17, W5 = p13..p17)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
S = {r: np.load(HERE/f'swa_{r}.npz', allow_pickle=True) for r in ['xd_N1', 'xd_N1b']}
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per); full = np.arange(len(y))
def pr(run, name):
    zz = dict(load_pass(run)); zz['logits'] = S[run]['val_'+name]; return probs(zz)
def sb(p, ix): return bal_idx(ranks(p, y) == 0, sp, ix)
e17 = (pr('xd_N1', 'p17') + pr('xd_N1b', 'p17'))/2; m = metrics(e17, z)
print(f"2 x final: P/S/R/T5 {m['pooled']:.1f}/{m['species']:.1f}/{m['recordist']:.1f}/{m['top5']:.1f}")
for name in ['W5', 'W10']:
    e = (pr('xd_N1', name) + pr('xd_N1b', name))/2; m = metrics(e, z); d = np.array([sb(e, ix) - sb(e17, ix) for ix in bi])
    print(f"2 x {name}: P/S/R/T5 {m['pooled']:.1f}/{m['species']:.1f}/{m['recordist']:.1f}/{m['top5']:.1f} | minus 2 x final {sb(e, full)-sb(e17, full):+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]")
    d = np.array([(sb(pr('xd_N1', name), ix) - sb(pr('xd_N1', 'p17'), ix) + sb(pr('xd_N1b', name), ix) - sb(pr('xd_N1b', 'p17'), ix))/2 for ix in bi[:500]])
    print(f"   mean of the two runs, {name} minus final: {d.mean():+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}]")
