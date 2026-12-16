# Noise mixing at seed 0 (xd_NZ0)

xd_NZ0 is xd_N1c's launch line at seed 0 with stationary noise mixed into training windows (D9: `--noise-mix`, P_MIX
0.35, target song level 14.7 to 23.0 dB). Read it against xd_N1 under R14's seed-0 gate. **Verdict: STOP.** The
difference on the iNaturalist development set (dev) is +0.9 points, under the +1.0 the gate needs.

## Result

**Verdict: ADOPT** under R19, and the four-seed noise-mix average replaces xd_N1 under R14's third bullet. The deciding
pair (xd_NZ3 against xd_N1d, seed 3) has val (fold-1 validation) species-balanced d +1.2 points (range -3.3
to +4.4), +0.1 without Poveda: above zero, same sign. The E5 mean of seeds 1 to 3 is +3.4 (range +0.2 to +5.4),
past +2.0 with a range excluding zero. The four-seed average scores 72.6 species-balanced on val against
xd_N1's 63.6, and 89.3 unit-balanced on dev against 86.1. Seed 3 shows the smallest val gain of the four seeds and
the largest dev gain. Details: "Seed 3 and the R19 verdict" below.

## Rule (notes/DECISIONS.md R14)

- Dev: unit-balanced top-1 (score_dev's `recordist_top1`) on the iNaturalist dev part, species_s0's prior on both
  networks, D37's exclude list. d = xd_NZ0 minus xd_N1, paired observer-unit bootstrap, 2,000 draws.
- Val: fold-1 val species-balanced top-1, d = xd_NZ0 minus xd_N1, paired recordist bootstrap, 2,000 draws (E5).
- Seed 0 continues only if dev d is +1.0 or more and the val range is not wholly below zero.

## Dev (422 recordings, 203 units, 52 species)

xd_N1's and species_s0's per-recording logits come from `experiments/expand_data/dev_scores6.npz` (same last.pt, same
inat cache fingerprints). Read xd_NZ0 once with `model/score_dev.py` on CPU, join it to them after a check that ids,
labels, units and species list match, and score with `--preds --prior species_s0 --pair n1,nz0 --exclude-ids
experiments/expand_data/dev_exclude_ids.txt`. xd_N1 reproduces its 86.1 (R12).

| species_s0's prior | xd_N1 | xd_NZ0 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 86.1 | 87.0 | **+0.9** | -2.9 to +4.8 |
| Lossless (141 recordings, 58 units) | 84.5 | 84.6 | +0.1 | -9.4 to +10.1 |
| Lossy (281 recordings, 159 units) | 86.1 | 87.8 | +1.6 | -2.4 to +5.6 |
| Species-balanced, all files | 86.4 | 87.8 | +1.4 | -2.5 to +5.4 |
| Pooled, all files | 84.8 | 84.8 | 0.0 | -3.0 to +3.0 |

## Val (794 recordings, 59 recordists)

Final pass of each run (`passes/p17_val.npz`), read with `experiments/ensembles/ensemble_pair.py`'s loading, checks
and gate (one member a side; both reproduce their history.jsonl top-1) and `score_flagship.boot_table`. xd_N1
reproduces 63.6 (R12).

| Top-1 | xd_N1 | xd_NZ0 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 63.6 | 71.8 | **+8.3** | +2.2 to +10.3 | +8.6 (+1.1 to +11.3) |
| Pooled | 73.2 | 75.6 | +2.4 | -0.6 to +5.8 | +2.3 (-1.7 to +7.0) |
| Recordist-balanced | 78.8 | 80.7 | +1.9 | -5.5 to +9.5 | +1.9 (-6.0 to +10.0) |

## Verdict

- Dev d +0.9 (range -2.9 to +4.8): under +1.0. Not met.
- Val d +8.3 (range +2.2 to +10.3), +8.6 without Poveda: not wholly below zero. Met.
- R14 stops the variant at seed 0. Seeds 1 and 2 do not run. The val gain is one seed pair on the main measure
  and is description only (E3): R14 judges a recipe variant on the dev set.

## Seed 1 under R18 (xd_NZ1)

xd_NZ1 is xd_N1b's launch line at seed 1 plus `--noise-mix data/.cache/noise_d9`; the two run.json settings differ
in the noise mix alone. R18 reads it against xd_N1b with the methods above. **Verdict: CONTINUE** to xd_NZ2 (seed 2,
against xd_N1c).

### Val (794 recordings, 59 recordists)

Both runs reproduce their history.jsonl top-1, and xd_N1b its 73.6 pooled and 64.6 species-balanced.

| Top-1 | xd_N1b | xd_NZ1 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 64.6 | 69.7 | **+5.0** | +0.9 to +8.5 | +7.4 (+1.8 to +9.3) |
| Pooled | 73.6 | 74.8 | +1.3 | -0.4 to +6.6 | +3.7 (0.0 to +7.9) |
| Recordist-balanced | 74.8 | 80.1 | +5.3 | +0.7 to +11.5 | +5.4 (+0.7 to +11.4) |

### Dev (422 recordings, 203 units, 52 species)

xd_N1b's and species_s0's logits come from `experiments/expand_data/dev_scores6.npz` (same last.pt, same inat cache
fingerprints as the xd_NZ1 read). The join check passes and the two runs' log priors match exactly.

| species_s0's prior | xd_N1b | xd_NZ1 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 85.9 | 86.8 | **+0.9** | -1.7 to +3.5 |
| Lossless (141 recordings, 58 units) | 81.0 | 84.6 | +3.6 | -3.2 to +10.8 |
| Lossy (281 recordings, 159 units) | 87.1 | 87.3 | +0.2 | -2.8 to +3.3 |
| Species-balanced, all files | 86.2 | 87.5 | +1.2 | -2.2 to +4.5 |
| Pooled, all files | 83.7 | 85.1 | +1.4 | -1.0 to +3.9 |

### R18 conditions

- Val species-balanced d +5.0 (range +0.9 to +8.5), +7.4 without Poveda: +2.0 or more, range excluding zero, same
  sign. Met.
- Val pooled d +1.3 (-0.4 to +6.6) and recordist-balanced d +5.3 (+0.7 to +11.5): neither range lies wholly below
  zero. Met.
- Dev d +0.9 (-1.7 to +3.5): the range does not lie wholly below zero. Met.
- All three hold, so xd_NZ2 runs next. Adoption rests on the E5 mean of seeds 1 and 2 (R18): mean d +2.0 or more,
  range excluding zero, both pairs positive. R18 leaves seed 0 out of the pool.

## Seed 2 and the R18 adoption read (xd_NZ2)

xd_NZ2 is xd_N1c's launch line (seed 2) plus `--noise-mix data/.cache/noise_d9`; the run.json settings differ from
xd_N1c's in the noise mix alone. **Verdict: ADOPT** on R18's bar, the E5 mean of seeds 1 and 2. Seed 2 alone misses
the seed-1 conditions' species-balanced range by 0.4 points (below).

### Seed-2 pair, read as xd_NZ1

Val (794 recordings, 59 recordists; both runs reproduce their history.jsonl top-1, xd_N1c its 65.7):

| Top-1 | xd_N1c | xd_NZ2 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 65.7 | 69.6 | **+3.9** | -0.4 to +6.5 | +3.2 (-1.4 to +7.4) |
| Pooled | 75.6 | 78.3 | +2.8 | +1.2 to +5.7 | +3.4 (+0.4 to +6.3) |
| Recordist-balanced | 76.4 | 83.0 | +6.5 | +1.2 to +12.7 | +6.6 (+1.2 to +13.5) |

Dev (422 recordings, 203 units; species_s0's prior). xd_N1c's logits come from
`experiments/expand_data/dev_scores6.npz`: its last.pt predates the file, the inat cache fingerprints of the xd_NZ2
read match the file's, and the two runs' log priors match exactly.

| species_s0's prior | xd_N1c | xd_NZ2 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 87.0 | 88.8 | **+1.8** | -1.4 to +5.3 |
| Lossless (141 recordings, 58 units) | 85.0 | 84.8 | -0.2 | -8.8 to +9.0 |
| Lossy (281 recordings, 159 units) | 87.5 | 90.0 | +2.5 | -0.7 to +6.1 |

Against the seed-1 conditions: the species-balanced range includes zero (not met); pooled and recordist-balanced
ranges do not lie wholly below zero (met); the dev range does not lie wholly below zero (met).

### E5 mean of seeds 1 and 2

`experiments/ensembles/ensemble_pair.py` with `--a xd_N1b,xd_N1c --b xd_NZ1,xd_NZ2`, as for the three pairs of
`pair_results3.json`: one set of 2,000 recordist draws scores every column, and d is mean_B minus mean_A, the mean of
the two pair differences. The dev read uses the same columns with score_dev's observer-unit draws, species_s0's prior
and D37's exclude list.

| Measure | Seed 1 | Seed 2 | Mean d | range | without Poveda |
|---|---|---|---|---|---|
| Val species-balanced | +5.0 | +3.9 | **+4.4** | +0.7 to +7.1 | +5.3 (+0.9 to +7.6) |
| Val pooled | +1.3 | +2.8 | +2.0 | +0.8 to +5.9 | +3.6 (+0.7 to +6.8) |
| Val recordist-balanced | +5.3 | +6.5 | +5.9 | +2.1 to +10.4 | +6.0 (+2.2 to +10.7) |
| Dev unit-balanced | +0.9 | +1.8 | +1.3 | -0.6 to +3.5 | |

- E5's "shown better": mean d +4.4, past +2.0; range excluding zero; both pairs positive; +5.3 without Poveda.
  Every condition holds.
- R18's text runs xd_NZ2 "under the same conditions" as seed 1, and its stated rate (seeds 1 and 2 together about
  0.1% with no effect, the square of seed 1's 3%) assumes each seed counts alone. Seed 2 alone does not count: its
  species-balanced range reaches -0.4. The adoption bullet sets the mean as the bar, and the mean meets it.

### Replacement (R14, third bullet)

R18 names R14's third bullet for replacement: "An adopted variant's three-seed average replaces the current model only
if it is not lower in point value on dev and on val (R10's method); otherwise the model stays until the variant has
as many seeds as the model has members." The current model is xd_N1 (D40, R12). The three-seed average of xd_NZ0,
xd_NZ1 and xd_NZ2 (the plain mean of probabilities, `ensemble_pair.py --a xd_N1,xd_N1b,xd_N1c --b
xd_NZ0,xd_NZ1,xd_NZ2`):

| | xd_N1 | Expanded three-seed average | Noise-mix three-seed average |
|---|---|---|---|
| Val species-balanced top-1 | 63.6 | 67.8 | **72.0** |
| Val species-balanced, without Poveda | 62.0 | 63.9 | 70.0 |
| Dev unit-balanced top-1 | 86.1 | 86.9 | **89.5** |

The noise-mix average is not lower on val or on dev. It replaces xd_N1 only if R19's deciding seed counts. Against
the expanded three-seed average it gains +4.2 species-balanced on val (range +0.9 to +7.4) and +2.6 unit-balanced on
dev (range -0.3 to +5.5). The average of xd_NZ1 and xd_NZ2 alone scores 71.4 on val and 88.2 on dev, also above
xd_N1.

## Seed 3 and the R19 verdict (xd_NZ3)

xd_N1d is xd_N1b's launch line at seed 3; xd_NZ3 is the same line plus `--noise-mix data/.cache/noise_d9`. The two
run.json settings differ in the noise mix alone, and both runs share one code_sha. R19 fixes the bar before the runs:
adopt if seed 3's val species-balanced d is above zero with the same sign without Poveda, and the E5 mean of seeds 1
to 3 is +2.0 or more with a range excluding zero. **Verdict: ADOPT.**

### Seed-3 pair, read as xd_NZ2

Val (794 recordings, 59 recordists; xd_N1d reproduces its history.jsonl top-1 of 72.4, xd_NZ3 its 74.6):

| Top-1 | xd_N1d | xd_NZ3 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 66.9 | 68.1 | **+1.2** | -3.3 to +4.4 | +0.1 (-4.4 to +4.2) |
| Pooled | 74.3 | 74.6 | +0.3 | -3.0 to +2.0 | -0.9 (-3.7 to +2.6) |
| Recordist-balanced | 79.8 | 82.4 | +2.6 | -3.6 to +8.9 | +2.7 (-3.8 to +10.0) |

Unrounded, the species-balanced d is +1.18 points, and +0.11 without Poveda.

Dev (422 recordings, 203 units; species_s0's prior). One CPU read of `model/score_dev.py` covers both networks; its
inat cache fingerprints match `experiments/expand_data/dev_scores6.npz`, and the two runs' log priors match exactly.

| species_s0's prior | xd_N1d | xd_NZ3 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 84.3 | 88.3 | **+4.0** | +0.6 to +7.6 |
| Lossless (141 recordings, 58 units) | 81.5 | 81.5 | 0.0 | -6.9 to +7.1 |
| Lossy (281 recordings, 159 units) | 84.8 | 90.7 | +5.9 | +2.2 to +10.1 |

xd_N1d scores the lowest dev value of the four controls (xd_N1 86.1, xd_N1b 85.9, xd_N1c 87.0).

### E5 mean of seeds 1 to 3

`experiments/ensembles/ensemble_pair.py` with `--a xd_N1b,xd_N1c,xd_N1d --b xd_NZ1,xd_NZ2,xd_NZ3`, as the two-pair
read: one set of 2,000 recordist draws, d is mean_B minus mean_A. The dev read joins `dev_scores6.npz` (species_s0,
xd_N1, xd_N1b, xd_N1c), the earlier xd_NZ0 to xd_NZ2 reads and the fresh xd_N1d and xd_NZ3 read, after checks that
ids, labels, units, species list and run folders match.

| Measure | Seed 1 | Seed 2 | Seed 3 | Mean d | range | without Poveda |
|---|---|---|---|---|---|---|
| Val species-balanced | +5.0 | +3.9 | +1.2 | **+3.4** | +0.2 to +5.4 | +3.6 (-0.1 to +5.9) |
| Val pooled | +1.3 | +2.8 | +0.3 | +1.4 | +0.5 to +3.7 | +2.1 (+0.1 to +4.2) |
| Val recordist-balanced | +5.3 | +6.5 | +2.6 | +4.8 | +1.3 to +9.1 | +4.9 (+1.3 to +9.5) |
| Dev unit-balanced | +0.9 | +1.8 | +4.0 | +2.2 | +0.3 to +4.4 | |

- Seed 3: d +1.2, above zero; +0.1 without Poveda, the same sign. Met.
- Mean of seeds 1 to 3: +3.4, past +2.0; the range (+0.2 to +5.4) excludes zero. Met.
- Both hold, so R19 adopts noise mixing. The val gain shrinks seed by seed (+5.0, +3.9, +1.2), and the mean's range
  without Poveda reaches -0.1; R19 reads neither.

### Replacement (R14, third bullet)

The four-seed average of xd_NZ0 to xd_NZ3 (the plain mean of probabilities, `ensemble_pair.py --a
xd_N1,xd_N1b,xd_N1c,xd_N1d --b xd_NZ0,xd_NZ1,xd_NZ2,xd_NZ3`) against xd_N1. A wrapper adds one contrast to the
script's list, the average minus xd_N1, from the same draws.

| | xd_N1 | Expanded four-seed average | Noise-mix four-seed average | d against xd_N1 | range |
|---|---|---|---|---|---|
| Val species-balanced top-1 | 63.6 | 69.0 | **72.6** | +9.0 | +3.8 to +10.9 |
| Val pooled top-1 | 73.2 | 77.2 | 78.8 | +5.7 | +2.6 to +9.9 |
| Val top-5 | 87.9 | 91.3 | 92.6 | +4.7 | +2.4 to +7.5 |
| Val recordist-balanced top-1 | 78.8 | 79.0 | 84.8 | +6.0 | +1.3 to +12.1 |
| Dev unit-balanced top-1 | 86.1 | 87.9 | **89.3** | +3.2 | -0.0 to +6.7 |

- Not lower than xd_N1 on val or on dev, so the noise-mix four-seed average replaces xd_N1 as the current naming model.
- Without Poveda the average scores 70.9 species-balanced against xd_N1's 62.0 (+8.8, range +2.4 to +11.6).
- Against the expanded four-seed average it gains +3.6 species-balanced on val (range -0.1 to +7.2) and +1.4
  unit-balanced on dev (range -1.1 to +4.2).

## Mixing code

`model/noise_mix.py` implements the mix; its module docstring gives the draws and the arithmetic.

### Donors and noise

- Donors: cached train rows of fold-1, iNaturalist and the added xeno-canto rows whose background prominence is
  under 6 dB (`data/noise_pool.py`).
- Noise: fresh white Gaussian noise for every window, shaped to the donor's background and read through the
  study's spectrogram and envelope code, so the spectrogram matches the probe's stationary noise
  (`experiments/naming_checks/noise_probe.py`) and the envelope channels fluctuate as a background's do. No noise
  window repeats. The probe gives the envelope channels a constant at the donor's median band levels, flat at or near
  0 after the background subtraction.
- Ultrasound: a mixed group's env channels 6 and 7 (32 to 128 kHz) go to 0 before normalisation, with no flag, as
  the trainer's 32 kHz cut-off sets them. The donors' backgrounds stop at 22 kHz, so without the blanking a mixed
  group's audible band turns faint while its ultrasound still carries the loud song: channel 6's 99th percentile
  reads 27.2 dB in mixed groups against 9.2 in clean faint ones. Dev recordings never have those channels.
- Envelope offsets: donors.npz gives each recording's offsets exactly for fold-1, iNaturalist and xeno-canto train
  rows. For the rest (ECO-train, whose shards no longer exist, and BioAcoustica) the code estimates them from the
  background: channels 0 to 5 from the band power plus a constant (kappa, the median residual over donors.npz rows),
  channels 6 and 7 from the channel-4 estimate plus the median of d_c - d_4 (omega).

### The two numbers

Both come from measured backgrounds only, fixed before any training run, with no val or dev score read.

- LEVEL_DB = (14.7, 23.0) dB: the 5th and 33.3rd percentiles of the song levels of 6,000 training groups drawn as
  stages 2 and 3 draw them (recording-uniform, consecutive windows) from xd_N1c's five caches (bootstrap sd 0.11 and
  0.17 dB). The upper end marks the top of the training set's own faint third and equals D9's dev cut, 23 dB, to
  0.03 dB; the lower end keeps a mixed window above the song rule's 13 dB, where the training set has few groups.
  The probe's target, 19.44 dB, lies inside.
- P_MIX = 0.35: with tau uniform on LEVEL_DB, noise acts on a drawn group with probability q = 0.815 (its own level
  above tau); f = 0.333 of groups are in the faint third with their own background, and r = 0.148 are in it and
  above a drawn tau. P_MIX = f / (q + r) = 0.346 gives a pass's faint range as many groups with a donor's
  background as with their own. Mixed groups then make up 0.285 of a pass, about 7,500 of xd_N1c's 26,376; the
  most likely donor recording (a recordist with one eligible recording, probability 1 / 1,190.5) comes up about 6.3
  times a pass, under D9's limit of 14 draws of one item a pass (R6's pass length).

### Check against the probe's pipeline

The arithmetic differs from the probe's in two ways: it mixes pooled frames, not full-resolution frames before
pooling, and it models the backgrounds (`p10_of_sum`; a power sum of the two 10th percentiles for the envelope)
instead of recomputing them over every stored window of the recording (the cache holds song windows only). On 60
iNaturalist train recordings, against the probe's own pipeline fed the same synthesised signals (shards, same donor,
same absolute gain):

- cached values differ by 0.53 dB (median absolute, channel 0) and 1.0 dB (envelope, mostly a constant: the
  envelope's std agrees to 0.01 dB);
- at a common gain the song level here is 0.03 dB above the probe's at the median (10th to 90th percentile -1.3
  to +1.3 dB);
- the gain solved for tau differs by 0.1 dB (10th to 90th percentile -4.2 to +2.8).

Absolute levels never enter: a gain common to a recording leaves the cached representation as it is, so only the
noise's spectral shape and its level relative to the recording matter.

### Envelope statistics

First four windows; median over recordings, in dB, of the 99th percentile of broadband channel 0, its std over time,
and the std of the 1-2 kHz channel. No set holds exact zeros. Stationary noise fluctuates less than real
backgrounds do, so some gap remains.

| Windows | Channel 0 p99 | Channel 0 std | 1-2 kHz std |
|---|---|---|---|
| Real faint dev recordings | 17.9 | 5.6 | 6.8 |
| Clean faint training groups | 16.5 | 4.6 | 6.0 |
| Loud dev third brought to the faint median by the code | 14.5 | 3.6 | 5.4 |
| The same with the first version's constant envelope | 8.4 | 1.9 | 0.3 |
| Mixed training groups | 13.5 | 3.4 | 5.4 |

### Cost

Synthesis (STFT, envelope, octave bands at 44.1 kHz) takes about 45 ms a window. A batch of 8 groups takes about
610 ms of one worker's time with mixing against 15 to 30 ms without, so 6 workers supply a batch every 100 ms or so
against a GPU step of about 300 ms.

## Files

- `scores_NZ0.json`: counts, measures and ranges for both reads, the gate values and the verdict.
- `scores_NZ1.json`: the same for xd_NZ1 against xd_N1b, with R18's three conditions.
- `scores_NZ2.json`: the same for xd_NZ2 against xd_N1c.
- `scores_NZ3.json`: the same for xd_NZ3 against xd_N1d, with R19's seed-3 condition and the unrounded d.
- `scores_NZ_pairs.json`: the three-pair adoption read and R19's conditions, the four-seed replacement read, and
  under `r18` the two-pair adoption read and three-seed replacement read.
