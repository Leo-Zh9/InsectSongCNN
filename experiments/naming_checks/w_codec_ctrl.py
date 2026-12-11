"""Control for r_codec_probe.py: the same bins (CUT upward) replaced by the value the training-time frequency mask
uses (standardised 0, i.e. the cache mean of each channel). Same information removed, without the look of a codec
edge. Fixed before the read: same CUT (bin 93), same networks, same recordings."""
import sys, json
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); HERE = Path(__file__).parent
from model import finetune_eco as fe, flagship as fl, train_flagship as tf
CUT = int(np.load(HERE/'codec_probe.npz')['cut']); out = {}
for run in ['xd_N1', 'xd_N1b']:
    path = ROOT/'data/.cache/flagship'/run; info = json.loads((path/'run.json').read_text())
    joint = fe.Joint(info['cache'], info.get('eco_cache'), with_eco=True, extras=list(info['extra_caches'].items()))
    net, ck = fe.load_v3(path/'last.pt', dev='cpu')
    net.load_state_dict(torch.load(path/'passes'/'p17.pt', map_location='cpu', weights_only=False)['ema']); net.eval()
    val = joint.recordings('val'); dev = [k for k in joint.recordings('inat_dev') if joint.extra_records[k]['lossless']]
    m0, m1 = float(joint.spec_mean[0]), float(joint.spec_mean[1]); print(run, 'mask values (raw)', m0, m1, flush=True)
    orig = joint.raw_group
    def mask_group(rows, orig=orig):
        spec, env, mask, cont = orig(rows); n = len(rows)
        spec[:n, 0, CUT:, :] = m0; spec[:n, 1, CUT:, :] = m1
        return spec, env, mask, cont
    joint.raw_group = mask_group
    with torch.no_grad():
        d1 = tf.predict(net, joint, dev, 'cpu'); v1 = tf.predict(net, joint, val, 'cpu')
    joint.raw_group = orig
    out[run+'_dev_ids'] = np.array(dev); out[run+'_dev_mask'] = np.stack([d1[k]['logits'] for k in dev]); out[run+'_val_ids'] = np.array(val); out[run+'_val_mask'] = np.stack([v1[k]['logits'] for k in val])
    print(run, 'done', flush=True)
np.savez(HERE/'codec_ctrl.npz', **out)
