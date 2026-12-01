"""Step 9 pulse-preservation gate ("V1 additions"): can model A's network read a pulse rate?

Synthetic 5 s calls: an 8 kHz carrier gated into pulses at rates log-uniform over 20 to
200 Hz, duty cycle drawn from 20 to 50% (so pulse length does not give the rate away), each
period jittered 3%, at a random level, plus white noise at a random SNR of 10 to 30 dB.
They go through the real prepare_data path (Spec 256/64, features(), background, the same
background subtraction and per-bin standardisation as training).

ChirpCNN is trained for 40 epochs to predict log rate (standardised for training only). The
checkpoint is chosen by error on 500 validation calls; 500 test calls are scored once, on
that checkpoint. Pass: mean |ln predicted rate - ln true rate| on the test calls < 0.05.
Failing stops step 9 and goes back to Leo; the next step would be a comparison with a
version of A that pools less in time.

This design was fixed on 1 Dec after the first build failed (800 calls, fixed 30% duty, 25
epochs, no epoch selection: 0.085; kept in data/.cache/pulse_check_first_try.json). The seeds
are new, so none of these calls were seen before.

    uv run python model/pulse_check.py
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT))
import prepare_data as pd  # noqa: E402
from model.cnn import ChirpCNN  # noqa: E402

OUT = ROOT / "data" / ".cache" / "pulse_check.json"
N = {"train": 3_000, "val": 500, "test": 500}
SEEDS = {"train": 101, "val": 102, "test": 103}
EPOCHS, BATCH, PASS = 40, 32, 0.05


def call(rate, duty, rng):
    n = pd.WINDOW
    t = np.arange(n) / pd.SR
    gate = np.zeros(n)
    pos = rng.uniform(0, pd.SR / rate)
    while pos < n:
        period = pd.SR / rate * (1 + 0.03 * rng.standard_normal())
        a = int(pos)
        gate[a:a + max(1, int(duty * period))] = 1.0
        pos += period
    level = 10 ** (rng.uniform(-30, -6) / 20)
    sig = level * gate * np.sin(2 * np.pi * 8000 * t + rng.uniform(0, 2 * np.pi))
    noise = level / 10 ** (rng.uniform(10, 30) / 20) * rng.standard_normal(n)
    return (sig + noise).astype(np.float32)


def make(part):
    rng = np.random.default_rng(SEEDS[part])
    spec = pd.Spec(256, 64)
    xs = np.empty((N[part], spec.f, spec.t), np.float16)
    rates = np.empty(N[part], np.float32)
    for i in range(N[part]):
        rate = float(np.exp(rng.uniform(np.log(20), np.log(200))))
        specs, _, bg, _ = pd.features(call(rate, rng.uniform(0.2, 0.5), rng), spec)
        xs[i] = specs[0] - bg[:, None]
        rates[i] = rate
    return xs, np.log(rates)


def predict(model, x, mean, std, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            b = (x[i:i + 64].astype(np.float32) - mean) / std
            out.append(model(torch.from_numpy(b[:, None]).to(dev)).cpu())
    return torch.cat(out).numpy()


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    data = {p: make(p) for p in N}
    print(f"made {sum(N.values())} calls in {time.time() - t0:.0f} s", flush=True)
    xtr, ytr = data["train"]
    sample = xtr[:500].astype(np.float32)
    mean, std = sample.mean(axis=(0, 2))[:, None], sample.std(axis=(0, 2))[:, None] + 1e-6
    ym, ys = float(ytr.mean()), float(ytr.std())
    torch.manual_seed(0)
    model = ChirpCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    best, history = None, []
    for e in range(EPOCHS):
        model.train()
        for b in np.array_split(rng.permutation(N["train"]), N["train"] // BATCH):
            x = torch.from_numpy(((xtr[b].astype(np.float32) - mean) / std)[:, None]).to(dev)
            y = torch.from_numpy((ytr[b] - ym) / ys).to(dev)
            opt.zero_grad()
            (model(x) - y).abs().mean().backward()
            opt.step()
        pv = predict(model, data["val"][0], mean, std, dev) * ys + ym
        val_err = float(np.mean(np.abs(pv - data["val"][1])))
        history.append(round(val_err, 4))
        print(f"epoch {e} val {val_err:.4f}", flush=True)
        if best is None or val_err < best[0]:
            best = (val_err, e, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    pt = predict(model, data["test"][0], mean, std, dev) * ys + ym
    err = np.abs(pt - data["test"][1])
    rates = np.exp(data["test"][1])
    res = {"test_mean_abs_ln_error": float(err.mean()), "bar": PASS, "pass": bool(err.mean() < PASS),
           "chosen_epoch": best[1], "val_error_at_choice": best[0], "val_by_epoch": history,
           "test_error_by_rate_band": {f"{lo}-{hi} Hz": float(err[(rates >= lo) & (rates < hi)].mean())
                                       for lo, hi in ((20, 50), (50, 100), (100, 200))},
           "n": N, "seeds": SEEDS, "epochs": EPOCHS, "minutes": round((time.time() - t0) / 60, 1)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
