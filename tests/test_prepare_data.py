"""Checks prepare_data.py's maths on synthetic audio with known answers.

    uv run python tests/test_prepare_data.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import prepare_data as pd  # noqa: E402

SR = pd.SR
t = np.arange(pd.WINDOW * 3) / SR   # 15 s, three windows
rng = np.random.default_rng(0)


def pulses(rate_hz, duty=0.3, carrier_hz=8000, amp=0.5):
    gate = ((t * rate_hz) % 1) < duty
    return amp * gate * np.sin(2 * np.pi * carrier_hz * t)


def modulation_db(spec_db, spec, carrier_hz=8000):
    """Peak-to-trough depth of the carrier's band over time, in dB."""
    row = spec_db[np.argmin(np.abs(np.fft.rfftfreq(spec.w, 1 / SR) - carrier_hz))]
    return float(np.percentile(row, 95) - np.percentile(row, 5))


def test_shapes():
    for w, h, f, T in [(512, 128, 257, 1719), (256, 64, 129, 3442)]:
        s = pd.Spec(w, h)
        assert (s.f, s.t) == (f, T), (w, h, s.f, s.t)
        specs, env, bg, stats = pd.features(0.1 * np.sin(2 * np.pi * 3000 * t), s)
        assert specs.shape == (3, f, T) and env.shape == (3, pd.ENV_LEN) and bg.shape == (f,)
        assert len(stats) == 3
    print("shapes: F x T match the plan for 512/128 and 256/64")


def test_tone_level_and_bin():
    s = pd.Spec(512, 128)
    amp = 10 ** (-6 / 20)                       # -6 dB below full scale
    freq = 58 * SR / 512                        # exactly on bin 58 (4996 Hz)
    specs, _, _, stats = pd.features(amp * np.sin(2 * np.pi * freq * t), s)
    col = specs[1][:, 100]
    assert int(np.argmax(col)) == 58, int(np.argmax(col))
    assert abs(col[58] - (-6.0)) < 0.1, col[58]
    # A full-band 4996 Hz tone sits above 2 kHz, so the band level is the tone level.
    assert abs(stats[1]["med_db"] - (-6.0)) < 0.2, stats[1]
    # A 1 kHz tone is below the 2 kHz band: the loudness statistics must ignore it.
    _, _, _, low = pd.features(amp * np.sin(2 * np.pi * 1000 * t), s)
    assert low[1]["med_db"] < -60, low[1]
    print(f"tone: peak in bin 58 at {col[58]:.2f} dB (expected -6.00); 1 kHz tone reads "
          f"{low[1]['med_db']:.1f} dB in the 2 kHz+ band")


def test_silence():
    s = pd.Spec(512, 128)
    specs, env, bg, stats = pd.features(np.zeros_like(t), s)
    assert (specs == pd.FLOOR_DB).all() and (bg == pd.FLOOR_DB).all()
    assert all(st["digital_silence_frac"] == 1.0 for st in stats)
    assert np.abs(env).max() < 1e-9
    print("silence: every value at the -100 dB floor, silence fraction 1.0")


def test_envelope_rate():
    s = pd.Spec(512, 128)
    for rate in (20, 80, 200):
        _, env, _, _ = pd.features(pulses(rate), s)
        e = env[1] - env[1].mean()
        freqs = np.fft.rfftfreq(len(e), 1 / pd.ENV_SR)
        mag = np.abs(np.fft.rfft(e))
        peak = freqs[1 + np.argmax(mag[1:])]
        assert abs(peak - rate) < 0.5, (rate, peak)
    print("envelope: strongest rhythm at 20, 80 and 200 Hz for pulse trains at those rates")


def test_background():
    """The background is each bin's median over the recording, so it ignores song
    that is absent most of the time, but absorbs a song that never stops. The
    pilot has to check continuous singers for this."""
    s = pd.Spec(512, 128)
    noise = 10 ** (-50 / 20) * rng.standard_normal(len(t))
    phrase = (t % 5) < 1                       # 1 s of song in every 5 s
    row = int(round(8000 / (SR / 512)))
    _, _, bg_noise, _ = pd.features(noise, s)
    _, _, bg_phrase, _ = pd.features(noise + phrase * pulses(30), s)
    _, _, bg_cont, _ = pd.features(noise + pulses(30), s)
    d_phrase = float(bg_phrase[row] - bg_noise[row])
    d_cont = float(bg_cont[row] - bg_noise[row])
    assert abs(d_phrase) < 1, d_phrase
    assert d_cont > 20, d_cont
    print(f"background at 8 kHz: song 1 s in 5 moves it {d_phrase:+.2f} dB; "
          f"a song that never stops moves it {d_cont:+.1f} dB (known limit, pilot checks it)")


def test_time_resolution():
    """The plan's claim: short windows keep fast pulses that long windows blur."""
    out = {}
    for w, h in [(512, 128), (256, 64)]:
        s = pd.Spec(w, h)
        for rate in (80, 200):
            specs, _, _, _ = pd.features(pulses(rate), s)
            out[(w, rate)] = modulation_db(specs[1], s)
    assert out[(256, 200)] > out[(512, 200)] + 5
    assert out[(256, 80)] > out[(512, 80)]
    print("modulation kept (dB):", ", ".join(f"W={w} at {r} Hz: {v:.0f}" for (w, r), v in out.items()))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all passed")
