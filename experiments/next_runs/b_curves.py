import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import *
import json
print('== per-pass: stage, lr_last, train_top1, loss | val with prior: pooled / species-bal / recordist / top5')
for run in ['xd_N1', 'xd_N1b', 'xd_C1']:
    H = [json.loads(l) for l in open(RUNS/run/'history.jsonl')]
    print(run)
    for i, h in enumerate(H):
        z = load_pass(run, i); m = metrics(probs(z), z)
        print(f"  p{i:02d} st{h['stage']} lr {h['lr_last']:.1e} train {100*h['train_top1']:.1f} loss {h['loss']:.3f} | {m['pooled']:.1f} {m['species']:.1f} {m['recordist']:.1f} {m['top5']:.1f}")
H = [json.loads(l) for l in open(RUNS/'species_s0'/'history.jsonl')]
print('species_s0 (trainer read, no prior): ', [round(100*h['val_top1'], 1) for h in H], 'train', [round(100*h['train_top1'], 1) for h in H])
try:
    H = [json.loads(l) for l in open(RUNS/'xd_N1c'/'history.jsonl')]
    print('xd_N1c so far (trainer read, no prior):', [round(100*h['val_top1'], 1) for h in H])
except Exception as e: print(e)
print('\n== pass averaging inside one run (probabilities of the last k passes, with prior) vs final pass')
z17 = load_pass('xd_N1'); bi = boot_idx(z17['person'])
for run in ['xd_N1', 'xd_N1b', 'xd_C1']:
    Z = [load_pass(run, i) for i in range(18)]; y = yidx(Z[17]); sp = Z[17]['species']; per = Z[17]['person']
    P = [probs(z) for z in Z]
    base = ranks(P[17], y) == 0
    for k in [2, 3, 5, 8, 10]:
        pa = np.mean(P[18-k:], 0); m = metrics(pa, Z[17]); c = ranks(pa, y) == 0
        d = [bal_idx(c, sp, ix) - bal_idx(base, sp, ix) for ix in bi[:1000]]
        mb = metrics(P[17], Z[17])
        print(f"{run} last {k}: pooled {m['pooled']:.1f} ({m['pooled']-mb['pooled']:+.1f}) species {m['species']:.1f} ({m['species']-mb['species']:+.1f}) [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] recordist {m['recordist']:.1f} ({m['recordist']-mb['recordist']:+.1f}) top5 {m['top5']:.1f} ({m['top5']-mb['top5']:+.1f})")
    # logit averaging
    la = dict(Z[17]); la['logits'] = np.mean([z['logits'] for z in Z[13:]], 0); m = metrics(probs(la), Z[17]); print(f"{run} mean logits last 5: {m['pooled']:.1f} {m['species']:.1f} {m['recordist']:.1f} {m['top5']:.1f}")
print('\n== pass-to-pass spread of the last stage (species-balanced, with prior): shows the noise of one final pass')
for run in ['xd_N1', 'xd_N1b', 'xd_C1']:
    v = []
    for i in range(8, 18):
        z = load_pass(run, i); v.append(metrics(probs(z), z)['species'])
    print(run, [round(x, 1) for x in v], 'sd last 5: %.2f' % np.std(v[-5:], ddof=1))
print('\n== seed ensembles and seed x pass ensembles (expanded)')
Za = [load_pass('xd_N1', i) for i in range(18)]; Zb = [load_pass('xd_N1b', i) for i in range(18)]
Pa = [probs(z) for z in Za]; Pb = [probs(z) for z in Zb]
for name, pa in [('N1+N1b final', (Pa[17]+Pb[17])/2), ('N1+N1b last5 each', (np.mean(Pa[13:], 0)+np.mean(Pb[13:], 0))/2), ('N1 last5', np.mean(Pa[13:], 0)), ('N1b last5', np.mean(Pb[13:], 0))]:
    m = metrics(pa, Za[17]); print(name, {k: round(v, 1) for k, v in m.items()})
# agreement between seeds and between passes
ya = Pa[17].argmax(1); yb = Pb[17].argmax(1)
print('top-1 agreement N1 vs N1b final: %.3f; N1 p17 vs p16: %.3f; N1 p17 vs p12: %.3f' % ((ya == yb).mean(), (ya == Pa[16].argmax(1)).mean(), (ya == Pa[12].argmax(1)).mean()))
