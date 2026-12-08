# Flagship CNN v3: design (7 Dec, for Leo's one approval; revised after one review)

Goal: from audio alone, name the species (soft: a probability for every trained species) and predict air
temperature through that naming. Research target under 2 °C MAE, not promised. Test stays locked.
Supersedes FLAGSHIP_DESIGN.md and PRETRAINED_PLAN.md where they differ.

## Data pipeline (CPU, about 1.5 to 2 h, one pass over the stored shards)

Nothing in data/spectrograms, prepare_data.py or song_rule.py changes. A new script writes a cache to
`data/.cache/v3/` for fold-1 train and val recordings only (67,193 windows; no test windows).

| Change | Why (audit evidence) | Detail |
|---|---|---|
| p10 background replaces the median | preprocessing 2: continuous singers' song sits 9.9 dB above the median background but 27.3 dB above a p10 floor; continuous Acrididae 5.8 vs 19.4 dB | per recording, the 10th percentile of each frequency bin over its live frames (frames above the floor in some bin, the same mask the stored median uses), across all stored windows. The song detector keeps the median, untouched |
| Spectrogram pooled 8x in time (1.45 to 11.6 ms steps) | naming does not need 1.45 ms (published insect classifiers use about 10 ms); fast timing moves to the envelope branch | mean of dB over 8 frames: 129 x 430 per window |
| Envelopes, level made relative | review 2: env and oenv are stored in absolute dB, and absolute level follows recorder gain, so the recordist | each envelope channel minus its recording's own p10 over live samples, like the spectrogram |
| Ultrasound and low bands added | preprocessing 1: 23% of train recordings sing above 22 kHz (Tettigoniidae 30%), lost today; preprocessing 5: mole crickets sing at 1 to 2 kHz | oenv bands 1-2 to 8-16 kHz (with broadband env) go to the rhythm branch; bands 16-32, 32-64, 64-128 kHz go to a naming-only branch (see network). Bands a native rate cannot hold are filled at the floor |
| Cache layout | training read 45 GB a pass from 0.85 MB windows | spec 111 KB + envelopes 160 KB per window, float16, about 18 GB; 319 GB free |

Kept as is: 5 s windows, 60 s cap (re-download not justified), song detector, recording-balanced draws.

## Network: one CNN, two outputs, both see sound and rhythm

```
spectrogram 1x129x430 -> ResNet-18 (ImageNet start) -> attention over frequency rows,
                                                       mean+std over time --------------> sound summary (1024)
env + bands 1-16 kHz, 5x10000 -> 1D CNN to 1 ms steps -> 16 learned traces -> autocorrelation:
        1 ms steps for lags 1-100 ms (100 lags), log-spaced bins for 100 ms-2.5 s (40) -> rhythm summary (2240)
bands 16-128 kHz, 3x10000 -> small 1D CNN, pooled ----------------------------------------> ultrasound summary (64)

[sound, rhythm, ultrasound] -> species logits (203)        trained with logit-adjusted cross-entropy
[sound, rhythm]             -> shared layer (512) -> K = 4 readings r
p = softmax(logits + log train share)                       (the real posterior; no label smoothing here)
temperature = sum_s p_s x (A_s + slope_s . r)               (slope_s = family slope + penalised species offset)
```

- Naming sees pitch, rhythm and ultrasound. Temperature sees the full sound and rhythm summary through the
  readings r, but only through each species' own rule: there is no free side path (review 3), so "temperature
  through naming" stays testable.
- Ultrasound reaches temperature only by changing which species is named. Its presence pattern reveals the
  recorder's sample rate (61% of val is native 44.1 kHz; native rate was worth 3 to 6 °C in the baselines), so
  it is kept out of the readings, trained with random cut-offs at 16, 32 or 64 kHz in 30% of draws, and scored
  both with and without it, within native-rate groups.
- Rhythm resolution: 1 ms lag steps up to 100 ms resolve pulse periods of 10 ms (100 pulses/s) to within 10%,
  and slower ones better; v1's last layer could not read above 21.5/s at all (model audit 1). The 5 s window
  holds 2.5 cycles of a 2 s chirp, the slowest case; recording-level averaging covers the rest.
- ResNet-18 from ImageNet: the only clean pretrained option (PRETRAINED_PLAN.md: Perch 2.0, BirdNET and
  BioLingual trained on Xeno-canto insects; InsectSet459 contains our val and test recordings; InsectEffNet and
  ECOSoundSet publish no weights). Its colour filters are summed into one input channel. At 129 x 430 its last
  map is 5 x 14. Download: `resnet18-f37072fd.pth`, 44.7 MB, https://download.pytorch.org/models/resnet18-f37072fd.pth.
- Rare species lean on the family slope; baselines start at the species train mean shrunk toward the family
  with 5 pseudo-recordings.

## Training

| Item | Setting | Why |
|---|---|---|
| Loss | L1 temperature + 1.0 x species cross-entropy (logit-adjusted, smoothing 0.1 on the naming loss only) | naming is a goal; draws weight species up to 224:1 while scoring is species-balanced (training audit) |
| Draws | one train recording uniformly, then one window, 53,401 draws a pass | as v1 |
| Augmentation | time shift (crop 410 of 430 steps at random, envelopes shifted to match; centre at scoring); song gain ±6 dB applied in power above the background only; up to 2 frequency masks of 8 bins or fewer; ultrasound cut-offs as above; rhythm branch zeroed in 10% of draws so "rhythm off" at scoring is not out of distribution | shift sensitivity (model audit 4); reviews 1, 6, 8 |
| Not used | time stretch, pitch shift, mixup, a separate within-species loss, per-recordist bias | stretch and pitch change the true temperature; model B's pair loss made things worse (3.16 vs 3.10 with the formula); the bias term could not be attributed |
| Optimiser | AdamW, ResNet at 1e-4, everything else at 1e-3, weight decay 1e-4, warmup over the first quarter pass, cosine to 1/100, batch 32 | |
| Length | 12 passes, set by the smoke run so the run fits 8 h; never fewer than 8 passes | review 9: compute is about 1.3x v1 at 129 x 430 (about 2.5x at 129 x 860) |
| Stability | weight average (EMA 0.999), scored after recomputing BatchNorm statistics on 2,000 train windows | v1's val swung 3.64 to 4.46 between passes |
| Saving | mid-pass checkpoint every 200 batches; the last pass is the result, never "best" | |

## Code fixes before any training (from the audits)

evaluate.py builds any model from run.json and scores last.pt only; test temperatures blanked in every loader
while data/TEST_LOCK exists; B3's broken partial-correlation control replaced by the kNN place/day/hour
control; instability check on the temperature loss alone; species list saved with every checkpoint and
checked on load. Unit tests for the cache, each branch (shapes, a hand-checked autocorrelation, a synthetic
pulse train read at the right rate), and a tiny overfit test of the whole network.

## Scoring (fold-1 val, last pass, recording level, read once)

- Naming: top-1, species-balanced top-1, top-5, against today's 19.5% / 13-14% / 41%; with and without
  ultrasound, within native-rate groups.
- Temperature: MAE pooled, species-balanced and recordist-balanced; within-species slope (today 0.09 °C per
  true °C) and across-outing partial correlation with the kNN control.
- Free diagnostics in the same read: temperature with the true species fed in (splits error into naming
  versus reading); rhythm branch off; the well-represented species (at least 4 independent outings and a 6 °C
  range, fixed from train counts before scoring).
- Every number with a recordist-bootstrap 95% range; a gain counts only if its range excludes zero.

## Compute and order of work

| Work | Where | Time |
|---|---|---|
| Code fixes, cache script, network, tests | CPU | about 2 to 3 h of writing |
| Build the cache | CPU, overlapped with writing | 1.5 to 2 h |
| Smoke run: 200 batches, measure speed and memory | GPU | 10 min |
| Flagship: 12 passes (8 to 12, fixed by the smoke run) | GPU | at most 8 h |
| Score and report | CPU | 15 min |

Total from approval to results: about 10 to 12 h, unattended. Commits go to main with short lowercase
messages, pushed as each piece passes its tests.

Review record: one round (about 104k tokens). It caught 9 problems, all accepted: ultrasound still revealed
the recorder's sample rate; absolute envelope loudness revealed the recorder; a free term let temperature
bypass naming; label smoothing pulled temperatures toward the mean; the fast-rhythm resolution was overstated;
rhythm-off was untrained; silent frames would break the p10 floor; the gain augmentation was unrealistic;
compute was underestimated 2.5x.
