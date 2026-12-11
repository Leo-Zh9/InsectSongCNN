"""CPU probe of D6's guard: does xd_N1 use the codec band edge? A band edge like that of the lossy iNaturalist train
files is imposed, at scoring only, on lossless recordings (all of fold-1 val; the lossless files of the dev part):
bins from CUT upward get the values lossy cut files have there. Fixed before the read: the template (medians over
the lossy train files whose band ends under 17 kHz), CUT = their median edge, the two networks (final passes).
Information is only removed, so a rise in accuracy on the lossless dev files can only come from the cue."""
import sys, json, copy
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); HERE = Path(__file__).parent
from model import finetune_eco as fe, flagship as fl, train_flagship as tf
root = ROOT/'data/.cache/expand/inat/v3'; c = fl.Cache(root); er = fe.extra_records(root, 'inat'); rng = np.random.default_rng(1)
lossy = [k for k, r in er.items() if r['part'] == 'train' and not r['lossless']]
edges, a0, a1 = [], [], []
for k in [lossy[i] for i in rng.permutation(len(lossy))[:600]]:
    x = np.asarray(c.spec[c.rec_rows[k][0]], np.float32); m1 = x[1].mean(1); ref = np.median(m1[12:47]); live = np.where(m1 > ref - 25)[0]
    e = int(live.max()) if len(live) else 0
    if 40 < e < 99:
        edges.append(e); a0.append(float(np.median(x[0][e+3:]))); a1.append(float(np.median(x[1][e+3:]))) 
CUT = int(np.median(edges)); A0, A1 = float(np.median(a0)), float(np.median(a1))
print('template from', len(edges), 'cut files of 600 lossy: CUT bin', CUT, '= %.1f kHz; ch0 value %.1f, ch1 value %.1f' % (CUT*22.05/128, A0, A1), flush=True)
out = {'cut': CUT, 'a0': A0, 'a1': A1}
for run in ['xd_N1', 'xd_N1b']:
    path = ROOT/'data/.cache/flagship'/run; info = json.loads((path/'run.json').read_text())
    joint = fe.Joint(info['cache'], info.get('eco_cache'), with_eco=True, extras=list(info['extra_caches'].items()))
    net, ck = fe.load_v3(path/'last.pt', dev='cpu')
    net.load_state_dict(torch.load(path/'passes'/'p17.pt', map_location='cpu', weights_only=False)['ema']); net.eval()
    val = joint.recordings('val'); dev = [k for k in joint.recordings('inat_dev') if joint.extra_records[k]['lossless']]
    orig = joint.raw_group
    def cut_group(rows, orig=orig):
        spec, env, mask, cont = orig(rows); n = len(rows)
        spec[:n, 0, CUT:, :] = A0; spec[:n, 1, CUT:, :] = A1
        return spec, env, mask, cont
    with torch.no_grad():
        d0 = tf.predict(net, joint, dev, 'cpu')
        joint.raw_group = cut_group
        d1 = tf.predict(net, joint, dev, 'cpu'); v1 = tf.predict(net, joint, val, 'cpu')
        joint.raw_group = orig
    out[run+'_dev_ids'] = np.array(dev); out[run+'_dev_plain'] = np.stack([d0[k]['logits'] for k in dev]); out[run+'_dev_cut'] = np.stack([d1[k]['logits'] for k in dev])
    out[run+'_val_ids'] = np.array(val); out[run+'_val_cut'] = np.stack([v1[k]['logits'] for k in val])
    print(run, 'done', flush=True)
np.savez(HERE/'codec_probe.npz', **out)
