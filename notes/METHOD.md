# Flagship CNN v3: design and results

The combined network v3_s0, still the temperature network (naming has since moved to xd_N1 and then
NZ4, `notes/DECISIONS.md` D40, R19), scores once on fold-1 validation (794 recordings, 91 species, 59 recordists) at the last pass,
recording level. The test set stays locked. Every number has a 95% recordist-bootstrap range, and a difference
counts only if its range excludes zero. Raw scores: `data/.cache/flagship/v3_s0/score.json`. The reasons behind
each design choice are at the end.

## Final architecture

- Input per window: two spectrogram channels (background-removed with a p10 floor, and the original with only
  whole-recording level removed), 129 x 430 at 11.6 ms steps, plus 8 loudness traces (broadband and octave
  bands 1 to 128 kHz), each relative to the recording's own quiet level.
- Sound branch: ResNet-18 from ImageNet, every stage pooled (early stages keep frequency position). Weights:
  `resnet18-f37072fd.pth` (44.7 MB, https://download.pytorch.org/models/resnet18-f37072fd.pth), read from
  `data/.cache/pretrained/` (`model/flagship.py`).
- Rhythm branch: 1D CNN to 1 ms steps, 16 learned traces, autocorrelation at 1 to 100 ms in 1 ms steps plus
  40 log bins to 2.5 s, stitched across consecutive windows (up to about 20 s of song).
- Ultrasound branch (16 to 128 kHz): feeds naming only and blanks bands the recorder cannot hold.
- Recording context: groups of up to 4 consecutive windows, a 2-layer transformer, then the mean.
- Output: species probabilities p, and temperature = sum over species of p x (species base + species slope
  x 16 learned readings), slopes shared within a family. Temperature can only pass through the naming.
- 22.1M parameters. Training: 4 passes naming, 4 passes temperature with the true species fed in, 10 passes
  both together; EMA weights.

## Changes from v1 (beyond the network)

The lock blanks test labels; scoring from the last pass only; a place/day/hour nearest-neighbour control in
place of the broken partial-correlation control; a new cache with the p10 background, relative loudness,
ultrasound and low bands; augmentation (time shift, song gain, frequency masks, ultrasound cut-offs, rhythm-off).

## Results

The within-species slope is the prediction change per true degree, over species with 3 or more recordings.
Calibration reads the softmax of the recording's mean logits; expected calibration error uses 15 equal-width
confidence bins. The subset without Poveda, val's largest recordist, serves as a second development view, since a
new recordist-disjoint dev split would need its own training run. Well-represented species, fixed from train before
scoring, have at least 4 independent outings (person plus date) and at least a 6 °C range. A full-band group is the
highest octave band the native rate (`data/decoded.csv`) holds entirely; a band that Nyquist cuts counts as
unavailable.

### Naming (big gain)

| | v1 | Flagship | Flagship, no ultrasound | Flagship, rhythm off |
|---|---|---|---|---|
| Top-1 | 19.5% | **54.7%** [48.7, 66.7] | 55.3% | 38.0% |
| Species-balanced top-1 | 13-14% | **44.4%** [39.4, 55.1] | 45.1% | 32.6% |
| Top-5 | 41% | **78.6%** [72.7, 86.2] | 79.0% | 65.6% |
| Calibration error | | 0.05 (confidence 54% vs accuracy 55%) | | |

With the rhythm branch switched off, this network loses a third of its naming. Switching ultrasound off changes
nothing on this val set, where 71% of recordings are at 44.1 or 48 kHz (`experiments/cheap_reads/README.md`) and
cannot fill the ultrasound channels.

### Temperature (mixed)

| Mean error, °C | v1 | Probe | Chirp formula (B2) | Flagship | Flagship, true species |
|---|---|---|---|---|---|
| Pooled | 3.62 | 3.44 | 3.35 | **3.38** [2.96, 3.58] | 3.22 |
| Species-balanced | 3.58 | 3.46 | 3.54 | 3.60 | 3.48 |
| Recordist-balanced | 3.67 | 3.42 | 3.48 | **3.06** [2.50, 3.70] | 3.18 |
| Within-species slope | 0.09 | 0.16 | 0.10 | **0.23** [0.11, 0.29] | 0.25 |
| Partial correlation (place/day/hour removed) | 0.11 | 0.20 | 0.10 | **0.30** [0.17, 0.41] | 0.31 |

Differences whose range excludes zero:
- vs v1: recordist-balanced error -0.61 °C; within-species slope +0.13; partial correlation +0.19.
- vs the chirp formula: slope +0.13; partial correlation +0.20. Pooled error is a tie (+0.04, range -0.63 to +0.25).
- vs the probe: partial correlation +0.10. Error is a tie.
- Rhythm off costs 0.23 °C pooled and 0.32 °C recordist-balanced.

Without the largest validation recordist (351 recordings left): 3.22 °C, a tie with v1 (3.26) and the probe (3.21).

## What the diagnostics say

- **True species.** Feeding this network the true species barely moves its temperature error. The pooled error improves by
  only 0.17 °C (range includes zero), to about 3.2 °C, and the recordist-balanced error does not improve (3.06
  to 3.18). So naming mistakes aren't what limits this network's temperature. A network trained with better
  naming, or a reader trained on other probabilities, could still do differently.
- **Within a species.** This network reads temperature weakly within a species. The flagship hears temperature
  within a species 2.4 times better than v1 (slope 0.23 vs 0.09), and this survives removing place, day and hour.
  But a slope of 0.23 means a recording 10 °C warmer moves the prediction by only 2.3 °C; the network pulls the
  rest toward each species' typical temperature. What limits the slope stays unmeasured.
- **Overfitting.** The network overfits its training recordings. Train error falls to 0.89 °C (naming 95%) while
  val stays at 3.4 °C. Val naming peaks at 58% after the naming stage and slips once temperature training begins.
- **Recorder confounding.** Lower, not higher: recordist-balanced error improves most, and dropping ultrasound
  changes nothing (0.00 °C), so the design closes the recorder-rate shortcut.

## Remaining limitations

- Few independent outings per species (7,594 train recordings over about 200 species, many from the same
  recordist and day): possibly too few for a network to learn each species' own slope without overfitting
  (untested).
- Labels are air temperature typed by the recordist into xeno-canto (method unknown; weather-service look-ups
  excluded), not the insect's body temperature (shade, sun, microhabitat).
- One split. A second seed of the same recipe (T0) scores 3.26 °C recordist-balanced against 3.06 (seed gap
  0.21 °C, `experiments/train_method/seed_gap_temp.json`). Ranges are wide (about 1 °C on pooled error).
- With the true species fed in, this network reaches 3.2 °C. That's a limit of this network, not of the data;
  the under-2 °C target stays open.

## What followed

A synthetic warming and cooling run gives no gain on real recordings (`experiments/warming_twins/README.md`).
Nothing tests species templates. No training run tries a bigger network, gradient balancing or an audio-pretrained
backbone; `experiments/pretrained_probe/` holds a frozen-feature probe of an AudioSet backbone.

## Design reasons

These choices predate training. Where the original plan differs from "Final architecture" above (one
spectrogram channel, K = 4 readings, 12 passes, no transformer over windows), the final architecture is what runs.

- Background: a per-recording p10 floor replaces the median. Continuous singers' song sits 9.9 dB above the
  median background but 27.3 dB above a p10 floor (continuous Acrididae 5.8 vs 19.4 dB). The song detector keeps
  the median.
- Loudness traces sit relative to the recording's own quiet level, because absolute level follows recorder gain
  and so identifies the recordist.
- Ultrasound and low bands join the input: 23% of train recordings sing above 22 kHz (Tettigoniidae 30%), and mole
  crickets sing at 1 to 2 kHz.
- Ultrasound reaches temperature only by changing the named species. Its presence pattern reveals the recorder's
  sample rate (61% of val is native 44.1 kHz; native rate is worth 3 to 6 °C in the baselines), so the readings
  leave it out, training applies random cut-offs at 16, 32 or 64 kHz in 30% of draws, and scoring runs with and
  without it, within native-rate groups.
- Temperature has no free side path: it passes only through each species' own rule, so "temperature through
  naming" stays testable.
- Label smoothing (0.1) applies to the naming loss only; on the temperature path it would pull temperatures toward
  the mean.
- Training zeroes the rhythm branch in 10% of draws, so scoring with rhythm off is not out of distribution.
- A song rate is the largest autocorrelation peak (`model/baselines.py`). On a strictly periodic signal every
  multiple of the period peaks almost as high, so a rate can come out divided by a whole number; real songs jitter,
  which favours the period. A near-tie rule (the shortest of the peaks within 10% of the largest) passes one fewer
  pilot hand-check window (16 of 20 against 17 of 20).
- Not used: time stretch and pitch shift (they change the true temperature), mixup, a separate within-species loss
  (model B's pair loss makes things worse, 3.16 vs 3.10 with the formula), a per-recordist bias (attributing it is
  not possible).
- Stability: EMA weights (0.999), scored after recomputing BatchNorm statistics on 2,000 train windows, because
  v1's val swings 3.64 to 4.46 °C between passes. The last pass is the result, never "best".

Code fixes before any training: evaluate.py builds any model from run.json and scores last.pt only; every loader
blanks test temperatures while data/TEST_LOCK exists; the kNN place/day/hour control replaces B3's broken
partial-correlation control; the instability check uses the temperature loss alone; every checkpoint saves the
species list, and loading checks it. Unit tests cover the cache, each branch (shapes, a
hand-checked autocorrelation, a synthetic pulse train recovered at the right rate), and a tiny overfit test of the
whole network.
