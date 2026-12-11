"""Stage-end snapshots as members, and a 4-pass member inside an average of full-length members. Sets fixed here:
stage ends are p03, p07, p17 (the last pass of each stage)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
z = load_pass('xd_N1'); y = yidx(z); sp = z['species']; per = z['person']; bi = boot_idx(per); full = np.arange(len(y))
P = {r: {i: probs(load_pass(r, i)) for i in (3, 7, 17)} for r in ['xd_N1', 'xd_N1b', 'xd_C1']}
def sb(p, ix): return bal_idx(ranks(p, y) == 0, sp, ix)
def line(name, a, b, extra=''):
    d = np.array([sb(a, ix) - sb(b, ix) for ix in bi]); m = metrics(a, z)
    ia = np.where(np.array(['Poveda' not in q for q in per]))[0]
    v = sb(a, full) - sb(b, full); vn = sb(a, ia) - sb(b, ia)
    print(f"{name}: P/S/R/T5 {m['pooled']:.1f}/{m['species']:.1f}/{m['recordist']:.1f}/{m['top5']:.1f} | minus reference {v:+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] sd {d.std():.2f} noPov {vn:+.1f} {extra}")
print('per run: average of the three stage-end passes against the final pass')
for r in P:
    line(f'{r} p03+p07+p17', (P[r][3]+P[r][7]+P[r][17])/3, P[r][17]); line(f'{r} p03+p17', (P[r][3]+P[r][17])/2, P[r][17]); line(f'{r} p07', P[r][7], P[r][17])
A, B = P['xd_N1'], P['xd_N1b']
e17 = (A[17]+B[17])/2
print('two expanded seeds')
line('2 x p17 (reference: xd_N1 p17)', e17, A[17])
line('2 x p03 against 2 x p17', (A[3]+B[3])/2, e17)
line('N1 p17 + N1b p03 against 2 x p17', (A[17]+B[3])/2, e17)
line('N1 p03 + N1b p17 against 2 x p17', (A[3]+B[17])/2, e17)
line('2 x (p03+p17) against 2 x p17', (A[3]+B[3]+A[17]+B[17])/4, e17)
line('2 x (p03+p07+p17) against 2 x p17', (A[3]+B[3]+A[7]+B[7]+A[17]+B[17])/6, e17)
line('2 x (p03+p17) against xd_N1', (A[3]+B[3]+A[17]+B[17])/4, A[17])
line('2 x (p03+p07+p17) against xd_N1', (A[3]+B[3]+A[7]+B[7]+A[17]+B[17])/6, A[17])
