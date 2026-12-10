"""CPU probe: is song level itself what the network is sensitive to? At scoring, channel 0 (dB above background)
of every window gets the trainer's own song gain at -12 dB (flagship.gain), i.e. the song 12 dB closer to the
background; nothing else changes. Fixed before the read: -12 dB, final passes of xd_N1 and xd_N1b, all of fold-1
val and the dev part. Training used -6 to +6 dB on this channel."""
import sys, json
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); HERE = Path(__file__).parent
from model import finetune_eco as fe, flagship as fl, train_flagship as tf
G = 10 ** (-12 / 10); out = {}
for run in ['xd_N1', 'xd_N1b']:
    path = ROOT/'data/.cache/flagship'/run; info = json.loads((path/'run.json').read_text())
    joint = fe.Joint(info['cache'], info.get('eco_cache'), with_eco=True, extras=list(info['extra_caches'].items()))
    net, ck = fe.load_v3(path/'last.pt', dev='cpu')
    net.load_state_dict(torch.load(path/'passes'/'p17.pt', map_location='cpu', weights_only=False)['ema']); net.eval()
    val = joint.recordings('val'); dev = joint.recordings('inat_dev'); orig = joint.raw_group
    def faint(rows, orig=orig):
        spec, env, mask, cont = orig(rows); n = len(rows); spec[:n, 0] = fl.gain(spec[:n, 0], G); return spec, env, mask, cont
    joint.raw_group = faint
    with torch.no_grad():
        d1 = tf.predict(net, joint, dev, 'cpu'); print(run, 'dev done', flush=True); v1 = tf.predict(net, joint, val, 'cpu')
    joint.raw_group = orig
    out[run+'_dev_ids'] = np.array(dev); out[run+'_dev'] = np.stack([d1[k]['logits'] for k in dev]); out[run+'_val_ids'] = np.array(val); out[run+'_val'] = np.stack([v1[k]['logits'] for k in val])
    print(run, 'done', flush=True); np.savez(HERE/'gain_probe.npz', **out)
