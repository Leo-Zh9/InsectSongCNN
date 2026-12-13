"""CPU read: one network with averaged weights (R10's reopen clause). Reads train (BN statistics), fold-1 val and
the iNaturalist dev part only. Writes swa_RUN.npz beside this file. Sets fixed before the read: W10 = mean of the 10
stage-3 passes (p08..p17), W5 = mean of the last 5 (p13..p17). Gate: p17.pt alone must reproduce p17_val.npz."""
import sys, json, copy
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
HERE = Path(__file__).parent
from model import finetune_eco as fe, flagship as fl, train_flagship as tf
run = sys.argv[1]; path = ROOT/'data/.cache/flagship'/run
info = json.loads((path/'run.json').read_text()); s = info['settings']
joint = fe.Joint(info['cache'], info.get('eco_cache'), with_eco='eco_cache' in info, extras=list(info.get('extra_caches', {}).items()))
train, _ = fe.train_recordings(joint, s.get('task', 'both'), (), s.get('temp_lossy', False))
assert fe.ids_sha(train) == info['train_ids_sha']
net, ck = fe.load_v3(path/'last.pt', dev='cpu')
val = joint.recordings('val'); dev = joint.recordings('inat_dev') if 'inat' in info.get('extra_caches', {}) else []
sd = lambda i: torch.load(path/'passes'/f'p{i:02d}.pt', map_location='cpu', weights_only=False)['ema']
def avg(idx):
    sds = [sd(i) for i in idx]; out = {}
    for k, v in sds[0].items():
        out[k] = torch.stack([x[k].double() for x in sds]).mean(0).to(v.dtype) if v.is_floating_point() else v.clone()
    return out
def read(state, bn):
    m = copy.deepcopy(net); lp = m.log_prior.clone() if hasattr(m, 'log_prior') else None
    m.load_state_dict(state); m.eval()
    if bn: fl.recompute_bn(m, joint, fl.bn_groups(joint, train, s['bn_windows'], s['seed']), 'cpu')
    with torch.no_grad():
        pv = tf.predict(m, joint, val, 'cpu'); pd = tf.predict(m, joint, dev, 'cpu') if dev else {}
    return np.stack([pv[k]['logits'] for k in val]), (np.stack([pd[k]['logits'] for k in dev]) if dev else np.zeros((0, 203)))
out = {'val_ids': np.array(val), 'dev_ids': np.array(dev)}
lv, ld = read(sd(17), False)
ref = np.load(path/'passes'/'p17_val.npz', allow_pickle=True)
assert list(ref['ids']) == list(val)
err = float(np.abs(lv - ref['logits']).max()); agree = float((lv.argmax(1) == ref['logits'].argmax(1)).mean())
print(run, 'gate: max |logit diff| vs p17_val.npz', err, 'argmax agreement', agree, flush=True)
out['val_p17'], out['dev_p17'] = lv, ld
lv, ld = read(sd(17), True); print(run, 'p17 with BN recomputed here: argmax agreement with saved', float((lv.argmax(1) == ref['logits'].argmax(1)).mean()), flush=True)
out['val_p17_bn'], out['dev_p17_bn'] = lv, ld
for name, idx in [('W10', range(8, 18)), ('W5', range(13, 18))]:
    lv, ld = read(avg(idx), True); out['val_'+name], out['dev_'+name] = lv, ld
    print(run, name, 'done', flush=True)
np.savez(HERE/f'swa_{run}.npz', **out)
