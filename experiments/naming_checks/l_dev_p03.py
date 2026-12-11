"""CPU read: the iNaturalist dev part at the end of stage 1 (p03) and at the final pass (p17) of xd_N1 and xd_N1b.
Pass files carry recomputed BatchNorm, so they are loaded as saved. species_s0's prior on every network, as E5 reads."""
import sys, json, copy
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
HERE = Path(__file__).parent
from model import finetune_eco as fe, train_flagship as tf
out = {}
for run in ['xd_N1', 'xd_N1b']:
    path = ROOT/'data/.cache/flagship'/run; info = json.loads((path/'run.json').read_text())
    joint = fe.Joint(info['cache'], info.get('eco_cache'), with_eco=True, extras=list(info['extra_caches'].items()))
    net, ck = fe.load_v3(path/'last.pt', dev='cpu'); dev = joint.recordings('inat_dev')
    for p in (3, 17):
        m = copy.deepcopy(net); m.load_state_dict(torch.load(path/'passes'/f'p{p:02d}.pt', map_location='cpu', weights_only=False)['ema']); m.eval()
        with torch.no_grad(): pd = tf.predict(m, joint, dev, 'cpu')
        out[f'{run}_p{p:02d}'] = np.stack([pd[k]['logits'] for k in dev]); print(run, p, 'done', flush=True)
    out['ids'] = np.array(dev)
np.savez(HERE/'dev_p03.npz', **out)
