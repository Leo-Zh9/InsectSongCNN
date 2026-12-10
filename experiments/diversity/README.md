# Diversity analysis: recording quantity against recordist diversity, hierarchical sampling, noise sources

No training and no network inference: saved val predictions, the split and metadata tables, and about 600 stored
spectrogram windows. Nothing here selects a model, pass, threshold or sampling setting.
Code: `model/diversity_read.py` (tests: `tests/test_diversity_read.py`). Numbers: `results.json` (headline block
under `summary`). Full tables: `tables.md`. Run logs: `logs/`.

Question: does a species' naming accuracy on new recordists depend on how many recordings it has, or on how many
different recordists made them? Short answer: with these data the two cannot be separated. The one finding is the
recording count, and even that is marginal. The recordist-diversity effect is not clear, because its ranges
include zero. Two further parts describe sampling schemes and noise sources: only the tempered middle
scheme adds recordist diversity without extreme repetition.

It extends `experiments/per_species/naming/`, which found that val species with 100+ train recordings score far
above species with under 20, and left the recordist count as description, not separated from the recording count.

## Questions

1. Can the number of train recordings behind a species be separated from the diversity of its recordists, as
   predictors of val naming?
2. What would species-then-recordist-then-recording sampling do to how often each train recording is drawn?
3. What in the existing data could serve as noise for background-mixing augmentation, how clean and how diverse is
   it, and what does mixing need?

## Populations

- Combined train set (what species_s0 saw): fold-1 train plus ECO-train, 10,507 recordings, 203 species, 60
  recordists (26 and 34, none shared), 71,891 song windows, 31.1% of recordings at 44.1 or 48 kHz.
- Fold-1 train alone (what naming_s0 saw): 7,594 recordings, 26 recordists, 15.5% at 44.1 or 48 kHz. Its five
  largest recordists hold 96.9% of the recordings (73.9% in the combined set).
- ECO-train: 2,913 recordings, 99 species, 34 recordists, 71.6% at 44.1 or 48 kHz.
- Fold-1 val: 794 recordings, 91 species, 59 recordists, 71.0% at 44.1 or 48 kHz. No val recordist is in either
  train set (checked on every run). Without Poveda: 351 recordings, 76 species, 58 recordists.
- ECO rows are used only where `eco_part == train`. Fold-1 test and ECO-test are never used.

## Rules (fixed before the analysis)

- A recordist is a person; every name holding "Poveda" counts as one.
- Effective number of recordists of a species: the inverse Simpson index of its recordings per recordist. Five
  recordists with equal shares give 5; one recordist holding nearly everything gives about 1.
- Native-rate class: "low" is 44.1 or 48 kHz, "high" is anything above. A site is a latitude and longitude rounded
  to 0.01 degree; recordings without usable coordinates (353 in fold-1 train, 1,059 in ECO-train) have no site.
- species_s0 is compared with the combined train set, naming_s0 (the second network) against fold-1 train.
- Contrast D (diversity at fixed quantity): inside each band of train recordings (<20, 20-49, 50-99, 100+), the
  val species strictly above the band's median effective recordists minus the rest; D is the mean of the band
  differences. Contrast Q (quantity at fixed diversity): the same inside tertile bands of effective recordists,
  splitting at the band's median train recordings. Each cell's value is recordist-balanced top-1 over its val
  recordings, all 91 species. A second version keeps only species with at least 5 val recordings and 2 val
  recordists (30 species) and averages per-species top-1.
- Logistic model, one row per val recording: named correctly on log2 train recordings, log2 effective recordists
  and rate_common (1 when at least half of the species' train recordings are in the val recording's native-rate
  class). Coefficients are log-odds per doubling. A second fit weighs every recordist equally.
- Ranges: 95%, 2,000 recordist-bootstrap draws (seed 0), on all val and on val without Poveda.
- A result is a **finding** only if its range excludes zero, it has the same sign without Poveda, and it has the
  same sign in the second network. Anything else is **description**.

## Part 1: quantity against diversity

Per-species coverage (recordings, recordists, effective recordists, top recordist's share, dates, sites, native-rate
mix, share at 44.1 or 48 kHz) is in `results.json` under `species_profiles` for all 203 species and both train
sets, and in `tables.md` for the 91 val species.

Over the 91 val species, combined train set (fold-1 alone in brackets): median 60 (44) train recordings, 6 (3)
recordists, 2.75 (1.98) effective recordists; the largest effective number is 7.08 (3.90).

**The two cannot be separated with these data, and collinearity is not the reason.**

- The predictors are only moderately tied: over the val species the correlation of log recordings with log
  effective recordists is 0.53 (combined) and 0.25 (fold-1); with the raw recordist count it is 0.77 and 0.58,
  which is why the earlier analysis could not split them. A median split leaves both off-diagonal cells filled
  (30 / 15 / 15 / 31 species). Variance inflation over val recordings is 1.57.
- The limit is val. It has 59 recordists, 48 of its 91 species have one val recordist, and a stratified cell
  holds 6 to 40 val recordists, so the ranges are about as wide as the estimates.

| result (species_s0) | all val | without Poveda | naming_s0 | label |
|---|---|---|---|---|
| D: more effective recordists at fixed recordings, points | +13.4 [-1.4, +31.9] | +13.7 [-3.5, +34.1] | +15.5 [+1.5, +30.9] | description (range includes zero) |
| Q: more recordings at fixed effective recordists, points | +15.7 [-0.5, +32.7] | +19.0 [-0.1, +35.9] | +24.3 [+6.2, +41.4] | description (range includes zero) |
| D, 30 eligible species, species-balanced | +2.3 [-10.4, +24.3] | +1.8 [-15.3, +30.2] | +13.3 [-2.1, +36.3] | description |
| Q, 30 eligible species, species-balanced | +12.0 [-0.9, +28.1] | +21.6 [+5.0, +31.4] | +52.5 [+24.9, +61.1] | description |
| logistic, train recordings, per doubling | +0.29 [+0.06, +0.75] | +0.32 [-0.02, +0.84] | +0.38 [+0.06, +0.67] | **finding** |
| logistic, effective recordists, per doubling | +0.05 [-0.34, +0.67] | -0.03 [-0.49, +0.77] | -0.01 [-0.26, +1.32] | description (all three conditions fail) |
| logistic, rate_common | -0.18 [-0.69, +0.35] | -0.39 [-0.80, +0.51] | -0.33 [-0.92, +0.17] | description |
| recordist-balanced logistic, train recordings | +0.42 [-0.10, +0.95] | +0.43 [-0.09, +0.98] | +0.36 [-0.10, +0.79] | description |
| recordist-balanced logistic, effective recordists | +0.76 [-0.04, +1.76] | +0.80 [-0.02, +1.79] | +0.88 [-0.19, +2.11] | description |
| unstratified: top minus bottom tertile of effective recordists | +45.8 [+20.8, +69.2] | +47.2 [+20.7, +71.3] | +26.7 [+3.8, +50.5] | finding, confounded with quantity |
| unstratified: recordings 100+ minus <20 | +47.0 [+15.7, +77.5] | +51.3 [+16.4, +80.2] | +38.7 [+11.0, +66.1] | finding, confounded with diversity |

- The stratification worked as intended: D compares 1.07 doublings of effective recordists at 0.13 doubling of
  recordings; Q compares 1.93 doublings of recordings at 0.08 doubling of effective recordists. Per doubling that
  is about 12.5 points for diversity and about 8 for quantity, neither with a range that excludes zero.
- The one finding is the recording count in the recording-weighted logistic model (odds of a correct name times
  1.33 per doubling of train recordings, at fixed effective recordists). It is marginal: its range without
  Poveda and its recordist-balanced version both include zero.
- For diversity the answer depends on the weighting. Weighted by recording (Poveda holds 56% of val) the
  coefficient is zero. Weighted by recordist, the stratified contrast and the balanced logistic are positive in
  all eight readings (both networks, with and without Poveda), but every species_s0 range includes zero.
- D rests mostly on one band (20-49 train recordings: +43.5 [+16.0, +74.8]; the other three: -5.5, +3.1, +12.4),
  and Q on the middle band of effective recordists (+34.5 [+8.6, +59.2]; the others +11.0 and +1.5). Each
  unstratified contrast is about 46 points and each stratified one about 14: most of the raw gap is shared.
- Native rate (description): recordist-balanced top-1 on val recordings at 44.1 or 48 kHz is 68.9 [56.6, 81.1]
  for species_s0 against 72.7 [57.8, 85.9] above 48 kHz, a difference of +3.8 [-14.0, +21.6]; for naming_s0 it
  is 73.5 against 59.0, -14.5 [-33.3, +4.1]. Neither network shows low-rate val recordings to be harder, and
  rate_common has a negative point estimate in the recording-weighted model.

## Part 2: species-then-recordist-then-recording sampling

Closed-form draw probabilities on the combined train set. A pass is 17,976 draws (2,247 batches of 8 groups, as
`train_flagship` sets it), 1.71 per recording under recording-uniform draws. "Small recordist" means the
recordist has under 5 recordings of that species: 971 recordings, 9.2% of the set. Counts of recordings "drawn
over 5 / 10 times" are means over 200 simulated passes; chance alone gives 87 over 5 under uniform draws.

| draws | per recording, relative to uniform: median / 95th / max | max draws per pass | recordings drawn over 5 / over 10 times | recordings seen in a pass | effective recordings | draw share to small recordists (mean draws each) | recordists per batch of 8 | effective recordists inside a val species (median) |
|---|---|---|---|---|---|---|---|---|
| recording-uniform (stages 2 and 3 now) | 1.00 / 1.00 / 1.0 | 1.7 | 87 / 0 | 81.9% | 10,507 | 9.2% (1.7) | 5.04 | 2.75 |
| species n^0.5, recording uniform (stage 1 now) | 0.90 / 2.17 / 8.2 | 14.0 | 301 / 11 | 76.5% | 8,085 | 12.6% (2.3) | 4.93 | 2.75 |
| species n^0.5, recordist m^0.5 (tempered middle) | 0.75 / 2.55 / 8.2 | 14.0 | 472 / 38 | 71.7% | 6,523 | 24.3% (4.5) | 5.46 | 4.65 |
| species n^0.5, recordist uniform | 0.48 / 3.62 / 28.7 | 49.1 | 734 / 247 | 57.5% | 2,788 | 43.9% (8.1) | 6.05 | 6.00 |
| species uniform, recording uniform | 0.62 / 3.62 / 51.8 | 88.5 | 689 / 178 | 62.4% | 2,976 | 19.0% (3.5) | 4.75 | 2.75 |
| species uniform, recordist m^0.5 | 0.51 / 3.64 / 51.8 | 88.5 | 744 / 199 | 59.1% | 2,722 | 29.4% (5.5) | 5.15 | 4.65 |
| species uniform, recordist uniform | 0.32 / 4.31 / 51.8 | 88.5 | 854 / 302 | 48.7% | 1,798 | 45.8% (8.5) | 5.61 | 6.00 |
| recordist n^0.5, recording uniform (the existing "recordist" mode) | 0.52 / 2.56 / 24.6 | 42.0 | 437 / 178 | 69.0% | 3,048 | 29.5% (5.5) | 6.64 | 3.87 |

- Recordist-uniform draws inside a species raise the effective recordists behind a val species from 2.75 to 6.00,
  but 240 recordings have an expected count above 10 per pass (up to 49), the 9.2% of small-recordist recordings
  take 43.9% of all draws, and a pass sees 57.5% of the recordings. That is the repetition the existing
  "recordist" mode was set aside for.
- Species-uniform draws put 88.5 draws per pass on each single-recording species whatever the recordist rule.
- The tempered middle (species n^0.5, recordist weight m^0.5) keeps the largest count at the 14.0 the tempered
  stage already has, has 24 recordings with an expected count above 10 (2 under tempered draws now), and sees
  71.7% of the recordings in a pass. It raises effective recordists inside a val species from 2.75 to 4.65 and
  recordists per batch from 5.04 to 5.46.
- The gain per batch is small under every version (at most 5.04 to 6.05 without leaving the species hierarchy)
  because five recordists hold 73.9% of the combined set: the diversity gained is inside species, not per batch.
- For comparison with the earlier figure (12.5 draws per small-recordist recording against 1.76): the existing
  recordist mode on fold-1 train gives 13.0 for recordings of recordists with under 100 recordings and 28.1 for
  those with under 10; on the combined set 10.0 and 20.3. The earlier definition of "small" is not recorded.
- Conclusion: of these versions only the tempered middle adds recordist diversity without extreme repetition.
  This is sampling arithmetic; it says nothing about whether accuracy follows.

## Part 3: noise sources for background mixing

### What exists

- `bg_NNNNN.npy` (fold-1 in `data/spectrograms/`, ECO in `data/.cache/eco/spectrograms/`): one vector per
  recording, 129 bins from 0 to 22.05 kHz (172 Hz each), dB relative to full scale, float16: each bin's median
  over the recording's live frames. It is the song rule's reference. It has no time axis.
- The v3 cache's own background (10th percentile per bin over the live frames of all the recording's stored
  windows) and its level scalar are computed during the cache build and not stored. Channel 1 minus channel 0 of
  a cached window is that background minus the level (checked on 76 recordings: constant over time within
  0.015 dB, mean over bins within 0.002 dB), so the cache holds the background's shape but no absolute level.
- Low-song windows: stored windows that fail the song rule (`excess_p99_db` under 13) and are not mostly digital
  silence. Full spectrograms (129 x 3,442, dB), envelopes and octave-band traces are in the shards; the caches
  hold song windows only.

| pool (score under 13) | windows | recordings (without any song window) | recordists (effective) | windows at 44.1 or 48 kHz | recordists with such windows (effective) |
|---|---|---|---|---|---|
| fold-1 train | 8,072 | 1,789 (60) | 13 of 26 (2.65) | 2,252 (28%) | 9 (1.05) |
| ECO-train | 768 | 307 (38) | 18 of 36 (4.35) | 640 (83%) | 10 (3.49) |
| both | 8,840 | 2,096 (98) | 31 (3.16) | 2,892 (33%) | 19 (1.69) |

- Fold-1's pool is two recordists: the 2nd-largest train recordist 3,720 windows and the 3rd-largest 3,179, 85%
  together. Its largest train recordist (3,137 recordings) supplies 475 windows.
- 44.1 and 48 kHz are present by count but not by recordist: 2,195 of fold-1's 2,252 low-rate windows are one
  recordist's. ECO-train adds 640 low-rate windows from 10 recordists.
- By native rate, both sets: 44.1 kHz 2,437, 48 kHz 455, 96 kHz 4,272, 192 kHz 911, 384 kHz 539, others 226.
- 171 of the 203 train species have pool windows in their own recordings, 120 from two or more recordists.
- Size if cached: 7.9 GB at full resolution, 1.0 GB pooled 8x in time (float16, one channel).

### Contamination

- The rule's score has a floor: a stationary background reads about 10.8 dB (white noise through the same
  transform), because the score takes the loudest of 117 bins. The pool's median is 10.7 dB and 73% of it lies
  between 9.5 and 12. The rule's 13 dB sits about 2 dB above that floor.
- A stricter threshold therefore does not mean a cleaner window. Scores under 9.5 dB (1,369 windows, 79% from one
  recordist) are windows quieter than their recording's median background, which happens when something louder,
  often the song, fills most of the recording.

| windows kept | windows | recordings | recordists (effective) | recordists with 44.1 or 48 kHz windows |
|---|---|---|---|---|
| score under 13 (the rule) | 8,840 | 2,096 | 31 (3.16) | 19 |
| score under 12 | 7,810 | 1,852 | 25 (2.89) | 14 |
| score under 11 | 6,175 | 1,557 | 17 (2.59) | 7 |
| 9.5 to under 12 | 6,441 | 1,598 | 24 (2.95) | 14 |

- The score cannot see a steady song: a carrier present through the whole recording is in the median it is
  measured against. A second measure, narrow-band prominence, was computed on 400 sampled pool windows (one per
  recording): the window's time-median spectrum above its own running median over about 2 kHz, taken above 2 kHz.
  18% of pool windows reach 6 dB and 10% reach 10 dB, against 34% and 18% of 200 song windows. Pool windows scoring 12 to
  13: 31% and 21%, the same as song windows. Scoring 9.5 to 12: 16% and 9%. Under 9.5: 6% and 2%.
- So about one pool window in six carries a steady narrow-band component above 2 kHz (a continuous song or a
  tonal interference; not checked by ear), and dropping the 12 to 13 dB stratum removes the most song-like part
  at a cost of 6 recordists. Every pool window comes from a recording with a species label, so the label of any
  faint song in it is known.

### Mixing in the network's input space

- The input is two dB channels, 8x mean-pooled in time: channel 0 is the window minus the recording's background
  per bin, channel 1 the window minus the recording's level. Adding noise as power needs both terms on one
  absolute scale, and the cache has no absolute level. Two routes: mix the full-resolution dB spectrograms from
  the shards, or store each recording's background and level beside the cache (one pass over the shards, as the
  cache build does) and mix the pooled values.
- Mixing pooled dB values instead of full-resolution ones is close: on 200 train song windows the mean absolute
  error is 0.2 to 0.5 dB at signal-to-noise ratios from 30 to -10 dB (95th percentile up to 1.6 dB), biased low
  by the same 0.2 to 0.5 dB. The gain augmentation already spans 6 dB either way.
- Both normalisers move when noise is added: a noisier recording has a higher background and level. The
  simulation uses the power sum of the song recording's background and the scaled noise spectrum.
- The eight envelope channels are a second input and need the same noise, or the two branches see different
  recordings. A noise window from a 44.1 or 48 kHz recording has no content in the 32-64k and 64-128k channels.
- Sanity bound from the song rule, 200 train song windows each mixed with a pool window of another recordist
  (signal-to-noise ratio: mean power above 2 kHz of the song window over that of the scaled noise window):

| signal-to-noise ratio, dB | 30 | 20 | 15 | 10 | 5 | 0 | -5 | -10 |
|---|---|---|---|---|---|---|---|---|
| still song by the rule | 100% | 99.5% | 98.5% | 98.5% | 98.0% | 95.5% | 88.5% | 68.5% |
| weaker half of the windows | 100% | 99% | 97% | 97% | 96% | 92% | 80% | 51% |
| noise over the recording's own background, dB (median) | -21.7 | -11.7 | -6.7 | -1.7 | +3.3 | +8.3 | +13.3 | +18.3 |

  At 10 dB the added noise is about as loud as the recording's own background; at 5 dB and above 98% of windows
  are still song; below 0 dB the weaker songs start to fail the rule.

### What already simulates a low-rate recorder

- Only the ultrasound cut-off (p 0.3, one of 16, 32, 64 kHz with equal chance). It empties envelope channels:
  the 32 kHz cut leaves exactly what a 44.1 or 48 kHz recording has (16-32k live, 32-64k and 64-128k empty).
  It does not touch the spectrogram, which is 0 to 22.05 kHz for every recording, and it does not narrow the
  16-32k channel to the 16 to 21.6 kHz a 44.1 kHz recording holds. Time shift, gain, frequency masks and
  rhythm-off do not depend on rate.
- Share of training draws whose ultrasound channels look like a 44.1 or 48 kHz recording (recording-uniform
  draws): combined train 31.1% as recorded, 34.8% after augmentation; fold-1 train alone 15.5% and 22.4%. Val
  is 71.0%.
- The 16 kHz cut empties all three channels in 10.0% of training draws. No val recording looks like that (every
  val rate is 44.1 kHz or more).
- Channel presence follows the native rate in 75 of 76 cached recordings checked; one 96 kHz recording has an
  empty 32-64k channel.

## Caveats

- Part 1 is observational: species with many recordists differ from the rest in other ways (genus, how common
  and how loud they are), and the val species are one fold's draw.
- The effective number of recordists counts people, not conditions: one person with several recorders counts
  once, and ECO-train's recordists are concentrated (three hold 72%).
- species_s0 and naming_s0 differ in train set, so the second network's predictors are not the first's.
- Part 2 gives expectations under independent draws; it ignores that a draw takes up to 4 consecutive windows
  of a recording, so a long recording drawn often still shows different windows.
- Part 3's prominence measure sees steady narrow-band carriers only; broadband or intermittent song under the
  13 dB rule is not measured. The mixing simulation approximates the mixed recording's background and uses a
  sample of 200 windows; it bounds what the rule calls song, not what the network can still name.

## Reproduce

    nice -n 10 uv run --offline python -m model.diversity_read noise-sim
    nice -n 10 uv run --offline python -m model.diversity_read read
    uv run --offline --with pytest pytest tests/test_diversity_read.py
