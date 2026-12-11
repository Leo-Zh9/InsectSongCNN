# Diversity analysis: recording quantity against recordist diversity, hierarchical sampling, noise sources

Three questions, with no training or network inference (saved val predictions, the split and metadata
tables, and about 600 stored spectrogram windows):

1. Does a species' naming accuracy on new recordists depend on how many train recordings it has, or on how many
   different recordists made them?
2. What would species-then-recordist-then-recording sampling do to how often each train recording comes up?
3. What in the existing data could serve as noise for background-mixing augmentation, how clean and diverse is it,
   and what does mixing need?

**Answers.** These data cannot separate quantity from diversity. The one finding is the recording count,
and it is marginal; every recordist-diversity range includes zero. Of the sampling schemes, only the tempered
middle adds recordist diversity without extreme repetition. The noise pool exists but is mostly two recordists,
and the cache would need an absolute level stored before mixing. Nothing here selects a model, pass, threshold or
sampling setting.

It extends `experiments/per_species/naming/`, which finds val species with 100+ train recordings far above
species with under 20 and leaves the recordist count as description.

- Code: `experiments/diversity/diversity_read.py` (tests: `tests/test_diversity_read.py`).
- Numbers: `results.json` (headline block under `summary`). Full tables, written by the code: `tables.md`. Logs:
  `logs/`.

## Populations

| set | recordings | species | recordists | at 44.1 or 48 kHz |
|---|---|---|---|---|
| combined train (fold-1 train plus ECO-train, what species_s0 saw) | 10,507 | 203 | 60 (26 and 34, none shared) | 31.1% |
| fold-1 train (what naming_s0 saw) | 7,594 | 203 | 26 | 15.5% |
| ECO-train | 2,913 | 99 | 34 | 71.6% |
| fold-1 val | 794 | 91 | 59 | 71.0% |
| fold-1 val without Poveda | 351 | 76 | 58 | |

- The combined set has 71,891 song windows. The five largest recordists hold 96.9% of fold-1 train and 73.9% of
  the combined set.
- No val recordist is in either train set (every run checks this). Use ECO rows only where
  `eco_part == train`. Use neither fold-1 test nor ECO-test.

## Rules (fixed before the analysis)

- A recordist is a person; every name holding "Poveda" counts as one.
- Effective recordists of a species: the inverse Simpson index of its recordings per recordist (five equal
  recordists give 5; one recordist holding nearly everything gives about 1).
- Native-rate class: "low" is 44.1 or 48 kHz, "high" anything above. A site is latitude and longitude rounded to
  0.01 degree; recordings without usable coordinates (353 in fold-1 train, 1,059 in ECO-train) have no site.
- Read species_s0 against the combined train set, naming_s0 (the second network) against fold-1 train.
- **Contrast D** (diversity at fixed quantity): inside each band of train recordings (<20, 20-49, 50-99, 100+),
  val species strictly above the band's median effective recordists minus the rest, averaged over bands.
  **Contrast Q** (quantity at fixed diversity): the same inside tertile bands of effective recordists, split at
  median train recordings. Cells are recordist-balanced top-1 over all 91 species. A second version keeps the
  30 species with at least 5 val recordings and 2 val recordists and averages per-species top-1.
- Logistic model, one row per val recording: correct on log2 train recordings, log2 effective recordists and
  rate_common (1 when at least half the species' train recordings share the val recording's rate class).
  Coefficients are log-odds per doubling. A second fit weighs every recordist equally.
- Ranges: 95%, 2,000 recordist-bootstrap draws (seed 0), on all val and without Poveda.
- A **finding** needs a range excluding zero, the same sign without Poveda and the same sign in the second
  network. Anything else is description.

## Part 1: quantity against diversity

Per-species coverage (recordings, recordists, effective recordists, top share, dates, sites, rate mix) is in
`results.json` under `species_profiles` for all 203 species and both train sets, and in `tables.md` for the 91
val species. Over the val species, combined set (fold-1 alone in brackets): median 60 (44) train recordings, 6 (3)
recordists, 2.75 (1.98) effective recordists; the largest effective number is 7.08 (3.90).

Collinearity is not what blocks the separation. The correlation of log recordings with log effective recordists
is 0.53 (combined) and 0.25 (fold-1); with the raw recordist count it is 0.77 and 0.58, which is why the earlier
analysis cannot split them. A median split fills both off-diagonal cells (30 / 15 / 15 / 31 species) and
variance inflation is 1.57. The limit is val: 59 recordists, 48 of the 91 species with one val recordist, and 6 to
40 val recordists per cell, so ranges are about as wide as the estimates.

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

- **Stratification holds.** D compares 1.07 doublings of effective recordists at 0.13 doubling of recordings; Q
  compares 1.93 doublings of recordings at 0.08 of effective recordists. Per doubling that is about 12.5 points
  for diversity and about 8 for quantity, neither range clear of zero.
- **Quantity:** the finding is the recording count in the recording-weighted logistic model (odds of a correct
  name times 1.33 per doubling at fixed effective recordists). Its range without Poveda and its
  recordist-balanced version both include zero.
- **Diversity depends on the weighting.** By recording (Poveda holds 56% of val) the coefficient is zero. By
  recordist, the stratified contrast and the balanced logistic are positive in all eight readings (both networks,
  with and without Poveda), but every species_s0 range includes zero.
- **Where D and Q come from:** D rests mostly on the 20-49 band (+43.5 [+16.0, +74.8]; the other three -5.5,
  +3.1, +12.4), Q on the middle band of effective recordists (+34.5 [+8.6, +59.2]; the others +11.0 and +1.5).
  Each unstratified contrast is about 46 points and each stratified one about 14, so most of the raw gap is
  shared.
- **Native rate** (description): recordist-balanced top-1 at 44.1 or 48 kHz is 68.9 [56.6, 81.1] for species_s0
  against 72.7 [57.8, 85.9] above 48 kHz (+3.8 [-14.0, +21.6]); naming_s0 73.5 against 59.0 (-14.5 [-33.3,
  +4.1]). Neither network finds low-rate val recordings harder.

## Part 2: species-then-recordist-then-recording sampling

Closed-form draw probabilities on the combined train set. A pass is 17,976 draws (2,247 batches of 8 groups, as
`train_flagship` sets it), 1.71 per recording under recording-uniform draws. A small recordist has under 5
recordings of that species: 971 recordings, 9.2% of the set. "Over 5 / 10" counts are means over 200 simulated
passes (chance gives 87 over 5 under uniform draws). The full table, eight schemes on both train sets, is in
`tables.md`.

- **Now:** recording-uniform draws (stages 2 and 3) top out at 1.7 draws a recording per pass and see 81.9% of
  recordings; species n^0.5 tempering (stage 1) tops out at 14.0, with 301 recordings drawn over 5 times and 11
  over 10, and gives small recordists 12.6% of draws (2.3 each).
- **Recordist-uniform inside a species** raises effective recordists behind a val species from 2.75 to 6.00, but
  240 recordings expect over 10 draws a pass (up to 49), the 9.2% small-recordist recordings take 43.9% of draws (8.1 each),
  and a pass sees 57.5% of recordings: the repetition that rules out the existing "recordist" mode.
- **Species-uniform** puts 88.5 draws a pass on each single-recording species whatever the recordist rule; with
  recordist-uniform draws too, small recordists take 45.8% of draws (8.5 each) and a pass sees 48.7%.
- **The existing "recordist" mode** (recordist n^0.5) reaches 42.0 draws a pass, sees 69.0% of recordings, and
  gives 6.64 recordists per batch but 3.87 effective recordists inside a val species.
- **Tempered middle** (species n^0.5, recordist m^0.5) keeps the largest count at the 14.0 stage 1 already has,
  has 24 recordings expecting over 10 (2 now), sees 71.7% of recordings, and raises effective recordists inside a
  val species from 2.75 to 4.65 and recordists per batch from 5.04 to 5.46.
- **Per batch** the gain is small under every version (at most 5.04 to 6.05 inside the species hierarchy)
  because five recordists hold 73.9% of the combined set; the diversity gained is inside species.
- **Earlier figure** (12.5 draws per small-recordist recording against 1.76): the existing recordist mode gives
  13.0 on fold-1 train for recordists under 100 recordings and 28.1 under 10, and 10.0 and 20.3 on the combined
  set. No record keeps the earlier definition of "small".

This is sampling arithmetic; it says nothing about whether accuracy follows.

## Part 3: noise sources for background mixing

### What exists

- `bg_NNNNN.npy` (fold-1 in `data/spectrograms/`, ECO in `data/.cache/eco/spectrograms/`): per recording, 129
  bins from 0 to 22.05 kHz (172 Hz each), dB re full scale, float16, each bin's median over live frames. It is the
  song rule's reference and has no time axis.
- The v3 cache build computes the background (10th percentile per bin over live frames of the stored windows) and
  its level, and does not store them. Channel 1 minus channel 0 of a cached window is that background minus
  the level (on 76 recordings: constant over time within 0.015 dB, mean over bins within 0.002 dB), so the cache
  holds the background's shape but no absolute level.
- Low-song windows: stored windows that fail the song rule (`excess_p99_db` under 13) and are not mostly digital
  silence. Full spectrograms (129 x 3,442, dB), envelopes and octave-band traces are in the shards; the caches hold
  song windows only.

| pool (score under 13) | windows | recordings (without any song window) | recordists (effective) | windows at 44.1 or 48 kHz | recordists with such windows (effective) |
|---|---|---|---|---|---|
| fold-1 train | 8,072 | 1,789 (60) | 13 of 26 (2.65) | 2,252 (28%) | 9 (1.05) |
| ECO-train | 768 | 307 (38) | 18 of 36 (4.35) | 640 (83%) | 10 (3.49) |
| both | 8,840 | 2,096 (98) | 31 (3.16) | 2,892 (33%) | 19 (1.69) |

- Fold-1's pool is two recordists: the 2nd-largest train recordist 3,720 windows and the 3rd-largest 3,179, 85%
  together. The largest (3,137 recordings) supplies 475.
- Low rates are present by count, not by recordist: 2,195 of fold-1's 2,252 low-rate windows are one recordist's.
  ECO-train adds 640 from 10 recordists.
- By native rate, both sets: 44.1 kHz 2,437, 48 kHz 455, 96 kHz 4,272, 192 kHz 911, 384 kHz 539, others 226.
- 171 of the 203 train species have pool windows in their own recordings, 120 from two or more recordists.
- Cached size: 7.9 GB at full resolution, 1.0 GB pooled 8x in time (float16, one channel).

### Contamination

- The score has a floor: a stationary background reads about 10.8 dB (white noise through the same transform),
  since it takes the loudest of 117 bins. The pool's median is 10.7 dB, 73% lies between 9.5 and 12, and the
  rule's 13 dB sits about 2 dB above the floor.
- A stricter threshold is not cleaner. Under 9.5 dB (1,369 windows, 79% from one recordist) are windows quieter
  than their recording's median background, which happens when something louder, often the song, fills most of
  the recording. A cut at 12 leaves 7,810 windows from 25 recordists (2.89 effective), at 11 6,175 from
  17 (2.59), and 9.5 to under 12 6,441 from 24 (2.95); pool size by threshold is in `tables.md`.
- The score cannot see a steady song, which sits in the median it measures against. Narrow-band prominence
  (time-median spectrum above its running median over about 2 kHz, above 2 kHz) on 400 pool windows, one per
  recording: 18% reach 6 dB and 10% reach 10 dB, against 34% and 18% of 200 song windows. Scoring 12 to 13: 31%
  and 21%, like song windows; 9.5 to 12: 16% and 9%; under 9.5: 6% and 2%.
- So about one pool window in six carries a steady narrow-band component above 2 kHz (continuous song or tonal
  interference; no listening check). Dropping the 12 to 13 dB stratum removes the most song-like part at a cost
  of 6 recordists. Every pool window comes from a labelled recording, so any faint song's label is on record.

### Mixing in the network's input space

- The input is two dB channels, 8x mean-pooled in time: channel 0 is the window minus the recording's background
  per bin, channel 1 the window minus its level. Adding noise as power needs an absolute scale the cache lacks.
  Either mix the full-resolution dB spectrograms from the shards, or store each recording's background and level
  beside the cache (one pass over the shards) and mix pooled values.
- Mixing pooled dB values is close: on 200 train song windows the mean absolute error is 0.2 to 0.5 dB at
  signal-to-noise ratios from 30 to -10 dB (95th percentile up to 1.6 dB), biased low by the same 0.2 to 0.5 dB.
  The gain augmentation already spans 6 dB either way.
- Both normalisers move when noise goes in; the simulation uses the power sum of the song recording's
  background and the scaled noise spectrum.
- The eight envelope channels need the same noise, or the two branches see different recordings. A noise window
  from a 44.1 or 48 kHz recording has nothing in the 32-64k and 64-128k channels.
- **Sanity bound from the song rule:** 200 train song windows, each mixed with a pool window of another recordist
  (signal-to-noise ratio: mean power above 2 kHz of the song window over that of the scaled noise window). Still
  song by the rule at 30, 20, 15, 10, 5, 0, -5 and -10 dB: 100%, 99.5%, 98.5%, 98.5%, 98.0%, 95.5%, 88.5%, 68.5%
  (weaker half 100%, 99%, 97%, 97%, 96%, 92%, 80%, 51%). The added noise sits -21.7 to +18.3 dB over the
  recording's own background (median; per ratio in `tables.md`). At 10 dB the noise is about as loud as that
  background. At 5 dB and above 98% of windows are still song; below 0 dB the weaker songs start to fail.

### What already simulates a low-rate recorder

- Only the ultrasound cut-off (p 0.3; 16, 32 or 64 kHz with equal chance). The 32 kHz cut leaves exactly the
  envelope channels a 44.1 or 48 kHz recording has (16-32k live, 32-64k and 64-128k empty). It does not touch the
  spectrogram (0 to 22.05 kHz for every recording) and does not narrow 16-32k to the 16 to 21.6 kHz a 44.1 kHz
  recording holds. Time shift, gain, frequency masks and rhythm-off do not depend on rate.
- Share of draws that look like a 44.1 or 48 kHz recording (recording-uniform): combined train 31.1% as recorded,
  34.8% after augmentation; fold-1 train 15.5% and 22.4%. Val is 71.0%.
- The 16 kHz cut empties all three channels in 10.0% of draws; no val recording looks like that (every val rate is
  44.1 kHz or more).
- Channel presence follows native rate in 75 of 76 cached recordings; one 96 kHz recording has an empty 32-64k
  channel.

## Caveats

- Part 1 is observational: species with many recordists differ in other ways (genus, how common and loud), and
  the val species are one fold's draw.
- Effective recordists count people, not conditions; ECO-train's concentrate (three hold 72%).
- species_s0 and naming_s0 differ in train set, so their predictors differ.
- Part 2 assumes independent draws and ignores that a draw takes up to 4 consecutive windows, so an often-drawn
  long recording still shows different windows.
- Part 3's prominence sees steady narrow-band carriers only; it does not measure broadband or intermittent
  song under 13 dB. The simulation approximates the mixed background on 200 windows and bounds what the rule calls song,
  not what the network can still name.

## Reproduce

    nice -n 10 uv run --offline python -m experiments.diversity.diversity_read noise-sim
    nice -n 10 uv run --offline python -m experiments.diversity.diversity_read read
    uv run --offline --with pytest pytest tests/test_diversity_read.py
