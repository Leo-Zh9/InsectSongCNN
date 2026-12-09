# Flagship CNN v3: results (7 Dec 2026)

One read of fold-1 val (794 recordings, 91 species, 59 recordists), last pass, recording level. Test stayed
locked. Every number has a recordist-bootstrap 95% range; a difference counts only if its range excludes zero.
Raw scores: `data/.cache/flagship/v3_s0/score.json`. Design: FLAGSHIP_V3.md, with the amendments below.

## Final architecture

- Input per window: two spectrogram channels (background-removed with a p10 floor, and the original with only
  whole-recording level removed), 129 x 430 at 11.6 ms steps, plus 8 loudness traces (broadband and octave
  bands 1 to 128 kHz), each relative to the recording's own quiet level.
- Sound branch: ResNet-18 from ImageNet, every stage pooled (early stages keep frequency position).
- Rhythm branch: 1D CNN to 1 ms steps, 16 learned traces, autocorrelation at 1 to 100 ms in 1 ms steps plus
  40 log bins to 2.5 s, stitched across consecutive windows (up to about 20 s of song).
- Ultrasound branch (16 to 128 kHz): feeds naming only; bands the recorder cannot hold are blanked.
- Recording context: groups of up to 4 consecutive windows, a 2-layer transformer, then the mean.
- Output: species probabilities p, and temperature = sum over species of p x (species base + species slope
  x 16 learned readings), slopes shared within a family. Temperature can only pass through the naming.
- 22.1M parameters. Training: 4 passes naming, 4 passes temperature with the true species fed in, 10 passes
  both together; EMA weights.

## Changes from v1 (beyond the network)

Test labels blanked under the lock; scoring from the last pass only; the broken partial-correlation control
replaced by a place/day/hour nearest-neighbour control; a new cache with the p10 background, relative
loudness, ultrasound and low bands; augmentation (time shift, song gain, frequency masks, ultrasound cut-offs,
rhythm-off).

## Results

### Naming (big gain)

| | v1 | Flagship | Flagship, no ultrasound | Flagship, rhythm off |
|---|---|---|---|---|
| Top-1 | 19.5% | **54.7%** [48.7, 66.7] | 55.3% | 38.0% |
| Species-balanced top-1 | 13-14% | **44.4%** [39.4, 55.1] | 45.1% | 32.6% |
| Top-5 | 41% | **78.6%** [72.7, 86.2] | 79.0% | 65.6% |
| Calibration error | | 0.05 (confidence 54% vs accuracy 55%) | | |

With the rhythm branch switched off, this network loses a third of its naming. Switching ultrasound off changes
nothing on this val set, where 71% of recordings are at 44.1 or 48 kHz (`experiments/cheap_reads/README.md`) and
cannot fill the ultrasound channels. (Scope added 9 Dec 2026.)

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

Without Poveda (351 recordings): 3.22 °C, a tie with v1 (3.26) and the probe (3.21).

## What the diagnostics say

1. **Feeding this network the true species barely moves its temperature error.** The pooled error improves by
   only 0.17 °C (range includes zero), to about 3.2 °C, and the recordist-balanced error does not improve (3.06
   to 3.18). That is this network's readout with the true species fed in. It shows that naming mistakes are not
   what limits this readout; it does not show what a network trained with better naming, or a reader trained on
   other probabilities, would reach. (Corrected 9 Dec 2026: an earlier version said naming is not what holds
   temperature back.)
2. **This network reads temperature weakly within a species.** The flagship hears temperature
   within a species 2.4 times better than v1 (slope 0.23 vs 0.09), and this survives removing place, day
   and hour. But a slope of 0.23 means a recording 10 °C warmer moves the prediction by only 2.3 °C; the
   rest is pulled toward each species' typical temperature. (Corrected 9 Dec 2026: an earlier version called
   this the bottleneck; the weak slope is measured, what limits it is not.)
3. **The network overfits its training recordings.** Train error fell to 0.89 °C (naming 95%) while val stayed
   at 3.4 °C: it fits train recordings far better than new ones; what it stores about them was not measured.
   Val naming peaked at 58% after the naming stage and slipped once temperature training began. (Corrected
   wording: an earlier version said "memorises".)
4. **Recorder confounding is lower, not higher.** Recordist-balanced error improved most, and dropping
   ultrasound changes nothing (0.00 °C), so the recorder-rate shortcut was closed.

## Remaining limitations

- Few independent outings per species (7,594 train recordings over about 200 species, many from the same
  recordist and day): possibly too few for a network to learn each species' own slope without overfitting
  (not tested; corrected from "memorising").
- Labels are air temperature typed by the recordist into xeno-canto (method unknown; weather-service look-ups excluded), not the insect's body temperature (shade, sun, microhabitat).
- One seed, one split. Ranges are wide (about 1 °C on pooled error).
- With the true species fed in, this trained network reads 3.2 °C. That bounds this network under that
  intervention, not the data or every model; the under-2 °C target stays open.

## Recommended next steps (picked by the diagnostics, as agreed beforehand)

The reading is weak and the naming is not, so:

1. **Artificial warming and cooling (first).** Speed the same recording up or slow it down by a known
   amount and require the predicted temperature to move in the right direction, by about the expected size.
   This teaches the slope directly from every recording, which is exactly what is weak (0.23) and what
   fitting individual train recordings cannot supply. It needs one more training run, same code with one added loss.
2. **Species templates (second).** Give each species a learned "song at its typical temperature" and read
   temperature from how far a recording's rhythm sits from that template. Only if warming and cooling helps
   but stalls.
3. **Not chosen now:** a bigger network (reason given: it already overfits; no other network size was run),
   better naming for temperature's sake (the true species moved this network's pooled error by 0.17 °C, range
   includes zero), ultrasound work (switching it off changed nothing on this val set), gradient balancing
   methods. These are reasons given at the time, not tests. The backbone itself, an ImageNet ResNet-18, has
   never been varied, and no audio-pretrained backbone has been tried.
   (Corrected 9 Dec 2026: an earlier version called these not worth doing.)
