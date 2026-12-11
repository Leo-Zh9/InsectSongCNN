"""Convert the PANNs Cnn14 checkpoint (an untrusted pickle) into a plain .npz of numeric arrays.

    uv run --offline python -I experiments/pretrained_probe/panns_convert.py <in.pth> <out.npz>

The only place the downloaded file is unpickled, and only with weights_only=True (tensors and plain containers;
no code is run from the file). If that refuses the file, the script stops: there is no fallback. The output is
written with np.savez (no pickle) and holds the state dict under its own keys, plus `__meta__sha256` and
`__meta__bytes` of the input file as arrays. experiments/pretrained_probe/pretrained_probe.py reads only the .npz, with
allow_pickle=False.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch


def main(src, dst):
    src, dst = Path(src), Path(dst)
    raw = src.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    ck = torch.load(src, map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    out = {}
    for k, v in sd.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise SystemExit(f"state dict entry {k!r} is not a named tensor")
        a = v.detach().cpu().numpy()
        if a.dtype.kind not in "fi":
            raise SystemExit(f"{k} has dtype {a.dtype}; only float and integer arrays are kept")
        out[k] = a
    other = sorted(k for k in ck if k != "model") if isinstance(ck, dict) and "model" in ck else []
    out["__meta__sha256"] = np.frombuffer(bytes.fromhex(sha), dtype=np.uint8)
    out["__meta__bytes"] = np.array(len(raw), dtype=np.int64)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(dst)
    print(f"sha256 {sha}  bytes {len(raw)}")
    print(f"{len(out) - 2} arrays written to {dst}; checkpoint keys besides 'model' (not kept): {other}")
    for k, a in out.items():
        print(f"  {k}  {a.dtype}  {tuple(a.shape)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
