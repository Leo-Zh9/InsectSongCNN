"""Description only: which recordists carry the xd_N1-minus-own difference (no names printed, only sizes), and how
steady the mean change of the 28 one-recording recordists is. Reads groups_*.npz. Run with -I."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "4"
import contextlib, io
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
from model import baselines, score_flagship as sf
with contextlib.redirect_stdout(io.StringIO()):
    records = baselines.load_rows()
_, ids = sf.populations(records)
G = {n: np.load(HERE / f"groups_{n}.npz") for n in ("v3_s0", "tm_T0", "xd_N1", "xd_N1b")}
pos = {k: i for i, k in enumerate(ids)}; gi = np.array([pos[k] for k in G["v3_s0"]["owner"]]); ng = np.bincount(gi).astype(float)
def rm(x):
    o = np.zeros(len(ids)); np.add.at(o, gi, x); return o / ng
def sm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
y = np.array([float(records[k]["y"]) for k in ids]); person = np.array([records[k]["person"] for k in ids])
sp = G["v3_s0"]["species"].tolist(); true = np.array([sp.index(records[k]["species"]) for k in ids])
n_of = Counter(person); npers = np.array([n_of[p] for p in person]); P = len(n_of); w = 1 / (P * npers)
def read(rd, p):
    g = G[rd]; return rm(p @ g["A"].astype(float) + ((p @ g["slope"].astype(float)) * g["r"].astype(float)).sum(1))
for rd in ("v3_s0", "tm_T0"):
    for nm in ("xd_N1", "xd_N1b"):
        own, oth = read(rd, sm(G[rd]["logits"])), read(rd, sm(G[nm]["logits"]))
        d = np.abs(oth - y) - np.abs(own - y)
        per = sorted(((float((w * d)[person == p].sum()), n_of[p]) for p in n_of), reverse=True)
        tot = sum(c for c, _ in per)
        print(f"{rd} readings, {nm} posterior minus own: total {tot:+.3f} over {P} recordists; {sum(c > 0 for c, _ in per)} recordists worse, {sum(c < 0 for c, _ in per)} better")
        print("  five largest worsenings (part of the difference, recordings of that recordist):", [(round(c, 3), n) for c, n in per[:5]])
        print("  five largest improvements:", [(round(c, 3), n) for c, n in per[-5:]])
        print(f"  without the single most-worsened recordist the total is {tot - per[0][0]:+.3f}; without the two most-worsened {tot - per[0][0] - per[1][0]:+.3f}")
        s = d[npers == 1]
        print(f"  28 one-recording recordists: mean change {s.mean():+.3f}, sd {s.std(ddof=1):.2f}, standard error {s.std(ddof=1) / np.sqrt(len(s)):.2f}, median {np.median(s):+.3f}")
        own_wrong = np.array([sm(np.vstack([G[rd]["logits"][gi == i].mean(0)]))[0].argmax() != true[i] for i in range(len(ids))])
        n1_right = np.array([G[nm]["logits"][gi == i].mean(0).argmax() == true[i] for i in range(len(ids))])
        m = own_wrong & n1_right; pov = np.array(["Poveda" in p for p in person])
        print(f"  own top-1 wrong and {nm} right: n={int(m.sum())}; Poveda n={int((m & pov).sum())} mean change {d[m & pov].mean():+.3f}; others n={int((m & ~pov).sum())} mean change {d[m & ~pov].mean():+.3f}; one-recording recordists among them n={int((m & (npers == 1)).sum())} mean change {d[m & (npers == 1)].mean():+.3f}")
