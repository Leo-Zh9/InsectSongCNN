# Expanded training data: iNaturalist, BioAcoustica and more xeno-canto

This page records an experiment that adds recordings from many new recordists (iNaturalist observers, BioAcoustica
museum tapes and unused xeno-canto rows) to the training data. For naming, the expanded set is adopted and N1 is the
current naming network (D40); for temperature, the BioAcoustica thermometer readings were rejected (D39).

The question was whether the new recordings make the naming network better on recordists it has not heard, and
whether the BioAcoustica thermometer readings make the temperature network better. The page holds the results, what
was added, how leakage is controlled, the dev set, the measured seed gap and the commands.

## Where things are

- Plan: `PLAN.md`.
- Fingerprint: `FINGERPRINT.md`, `fingerprint_gate.json`.
- Speech flag: `SPEECH.md`, `speech_validation.json`.
- Seed gap: `seed_gap_naming.json`.
- Result files: `screen_N1.json`, `screen_N1b.json`, `dev_scores.json`, `screen_TB.json`.
- Decisions: `notes/DECISIONS.md` D10 to D40, E3, E5, R6, R7, R9, R10, P2.
- Code: `data/fetch_inat.py`, `data/fetch_bioacoustica.py`, `data/select_xc_subset.py`, `data/prepare_ext.py`,
  `data/speech_flag.py`, `data/fingerprint.py`, `data/fingerprint_gate.py`, `data/build_expansion.py`,
  `data/make_attribution.py`, `model/cache_ext.py`, `model/score_dev.py`, and the tests of the same names under
  `tests/`.
- Attribution: `attribution.csv` has one row per added recording that is in a cache (7,521: every recording N1 and
  N1b trained on from the three sources, and the dev recordings), with its licence, the credit its source publishes
  for it, the page of the recording or observation and its part (D5, P2). `data/make_attribution.py` rebuilds it
  from the caches and the fetched metadata. The original xeno-canto recordings are credited per recording in
  `data/records.csv` and ECOSoundSet through its citation in the root `README.md`; they are not repeated in it.
- Not in the repository (DECISIONS P2): `selection.csv`, `removed.csv`, `leak_report.json` and `frozen/`. They tie
  online accounts to people. Every count below that is not from a tracked file comes from `leak_report.json` as
  written by the first, freezing run of the screen, or from the caches under `data/.cache/expand/`.

## Results

**Outcome:** naming adopted, shown better under the rule; temperature rejected. The two naming networks trained on
the expanded set (N1 at seed 0, N1b at seed 1) are each above their matched control on the main measure. The mean of
the two differences meets the conditions of "shown better" with the lower end of its range on the bar (a third seed
pair has since lifted it off the bar: R12), and the
conditions of "kept for coverage" hold by a wide margin on the iNaturalist dev set. The expanded set is the current naming
training set and N1 (run xd_N1) the current naming network (D40). The temperature run with the
BioAcoustica thermometer recordings (TB) is worse than its control on the main measure, with a range wholly on the
worse side, so v3_s0 stays the temperature network and the second seed pair is not run (D39). Each difference is new
minus control, final pass against final pass, with a paired recordist bootstrap (2,000 draws) on fold-1 val (794
recordings, 59 recordists, 91 species).

### Naming on fold-1 val

The four networks (top-1 and top-5 in %, with ranges; main measure: species-balanced top-1).
C1 and N1b are the runs xd_C1 and xd_N1b. The controls trained on 10,507 recordings (fold-1 train plus ECO-train), N1
and N1b on 17,576. Without Poveda the population is 351 recordings from 58 recordists.

| Network | Training set | Seed | Population | Pooled | Species-balanced | Recordist-balanced | Top-5 |
|---|---|---|---|---|---|---|---|
| species_s0 | original | 0 | all val | 70.4 (62.6 to 78.4) | 60.7 (52.2 to 69.4) | 70.5 (61.0 to 80.1) | 84.3 (76.2 to 88.4) |
| C1 | original | 1 | all val | 69.9 (60.6 to 80.8) | 60.4 (52.1 to 71.2) | 72.0 (62.2 to 81.7) | 86.0 (79.4 to 90.2) |
| N1 | expanded | 0 | all val | 73.2 (66.6 to 81.0) | **63.6** (58.0 to 73.8) | 78.8 (70.4 to 87.1) | 87.9 (79.4 to 91.1) |
| N1b | expanded | 1 | all val | 73.6 (63.1 to 79.8) | 64.6 (56.5 to 74.2) | 74.8 (65.2 to 83.9) | 88.3 (82.1 to 91.2) |
| species_s0 | original | 0 | without Poveda | 70.1 (60.4 to 80.6) | 56.1 (50.4 to 69.1) | 70.5 (60.5 to 79.8) | 81.8 (74.5 to 90.0) |
| C1 | original | 1 | without Poveda | 70.4 (57.6 to 83.8) | 57.7 (50.9 to 72.9) | 72.0 (61.9 to 81.8) | 84.3 (78.0 to 92.0) |
| N1 | expanded | 0 | without Poveda | 72.9 (65.3 to 83.7) | 62.0 (56.4 to 75.5) | 78.9 (69.4 to 87.0) | 84.0 (78.3 to 91.2) |
| N1b | expanded | 1 | without Poveda | 70.7 (61.6 to 83.3) | 60.3 (55.2 to 73.8) | 74.8 (65.3 to 83.6) | 86.0 (81.4 to 92.4) |

The two matched-seed differences and their mean d (points, new minus control; the range of d comes from the
paired bootstrap of the mean):

| Pair | Population | Pooled | Species-balanced | Recordist-balanced | Top-5 |
|---|---|---|---|---|---|
| N1 minus species_s0 (seed 0) | all val | +2.8 (-2.2 to +8.2) | +2.8 (-1.2 to +10.0) | +8.3 (+0.6 to +16.6) | +3.7 (-0.5 to +5.2) |
| N1b minus C1 (seed 1) | all val | +3.7 (-8.0 to +7.7) | +4.3 (-1.4 to +8.6) | +2.8 (-3.4 to +9.1) | +2.3 (-1.1 to +4.5) |
| Mean of the two pairs (d) | all val | +3.2 (-5.1 to +7.4) | **+3.6 (+0.1 to +8.0)** | +5.6 (-0.1 to +10.8) | +3.0 (-0.7 to +4.7) |
| N1 minus species_s0 (seed 0) | without Poveda | +2.8 (-3.9 to +10.2) | +6.0 (-0.5 to +12.2) | +8.4 (+0.6 to +17.0) | +2.3 (-1.4 to +5.9) |
| N1b minus C1 (seed 1) | without Poveda | +0.3 (-11.2 to +9.3) | +2.5 (-3.4 to +8.3) | +2.8 (-3.5 to +9.2) | +1.7 (-1.7 to +5.1) |
| Mean of the two pairs (d) | without Poveda | +1.6 (-7.1 to +9.0) | +4.3 (-0.8 to +9.1) | +5.6 (+0.1 to +11.2) | +2.0 (-1.4 to +5.4) |

The seed-0 pair on all val is `screen_N1.json` and the seed-1 pair `screen_N1b.json`.
`experiments/ensembles/pair_results.json` scores the same four networks with the same scorer and the same draws, and
holds d and every number without Poveda.

### Naming on the iNaturalist dev set

Results from `dev_scores.json`: recordist-balanced top-1 in %, with species_s0's prior on
every network, ranges from a bootstrap over observer units (2,000 draws). The evaluation has 422 recordings from 203 units
on 52 species.

| | All files | Lossless files | Lossy files |
|---|---|---|---|
| Recordings / units | 422 / 203 | 141 / 58 | 281 / 159 |
| species_s0 (seed 0) | 54.1 (48.0 to 60.0) | 65.3 (54.2 to 75.8) | 50.1 (43.1 to 57.0) |
| N1 (seed 0) | 86.1 (81.8 to 90.0) | 84.5 (75.6 to 91.9) | 86.1 (81.1 to 90.6) |
| N1 minus species_s0 | +32.0 (+25.9 to +38.0) | +19.1 (+10.2 to +28.8) | +36.1 (+28.9 to +43.4) |
| C1 (seed 1) | 57.8 (51.5 to 63.9) | 67.8 (57.5 to 77.6) | 54.9 (47.8 to 62.0) |
| N1b (seed 1) | 85.9 (81.5 to 89.9) | 81.0 (72.9 to 89.0) | 87.1 (82.0 to 91.5) |
| N1b minus C1 | +28.0 (+22.2 to +34.2) | +13.2 (+3.2 to +23.9) | +32.2 (+25.2 to +39.1) |
| Mean of the two pairs | +30.0 (+24.9 to +35.5) | **+16.2 (+8.9 to +24.4)** | +34.1 (+28.0 to +40.3) |

Lossy minus lossless, mean of the two pairs: +18.0 points (+7.6 to +27.7). With each network's own prior the two
differences on all files are +31.9 and +27.9.

### Naming outcome under the rule (E5, D40)

- **Shown better, by the rule.** d is +3.6 points, above the +2.0 the rule asks for; its range excludes
  zero at the rule's 2,000 draws; both pairs are positive (+2.8 and +4.3); and the sign holds without Poveda (d +4.3,
  pairs +6.0 and +2.5). The lower end of d's range sits on the bar: +0.1 at 2,000 draws and 0.0 at 20,000 draws of
  the same bootstrap (the 20,000-draw result is recorded in D40; the result files here hold the 2,000-draw result).
- **Update, 10 Dec (R12):** with the seed-2 pair (N1c against C2, +5.8), d over three pairs is +4.3 (range +0.9 to
  +8.5), all three pairs positive, +5.6 without Poveda. The lower end is no longer on the bar (`screen_N1c.json`,
  D40).
- **The outcome does not rest on that end.** The conditions of "kept for coverage" hold by a wide margin: on the dev
  set each new network beats its control with a range excluding zero (+32.0 and +28.0), and on the lossless files
  alone the mean of the two pairs is +16.2 (range +8.9 to +24.4). N1 replaces species_s0 as the naming network, and
  the set it trained on is the current naming training set.
- **What it does not show.** A gain on xeno-canto val that is clear of zero for one network (each pair's range
  includes zero) or for the two-seed averages (+2.7, range -2.1 to +7.1; `experiments/ensembles/README.md`, R10).
  The dev gain is a gain on a source the controls never trained on: N1 and N1b saw 4,454 iNaturalist recordings from
  other observers, the controls none. It is larger on lossy files (+34.1) than on lossless ones (+16.2), so part of
  it is the codec (D6). Fold-1 val and the dev set have both now selected a network, so a number on either is
  development evidence; the locked sets stay the only test (E1).

### Temperature

Error in °C; main measure: recordist-balanced.

| Pair | Pooled | Species-balanced | Recordist-balanced | Same sign without Poveda | Within-species slope |
|---|---|---|---|---|---|
| TB minus T0 (seed 1) | +0.071 (-0.032 to +0.280) | +0.059 (-0.115 to +0.360) | **+0.436 (+0.118 to +0.776)** | not evaluated | -0.002 (-0.095 to +0.045) |
| TB0 minus v3_s0 (seed 0) | not run | not run | not run | not run | not run |
| Mean of the two pairs (d) | one pair only | | | | |

TB against T0 on fold-1 val (`screen_TB.json`): recordist-balanced error 3.700 against 3.264 °C (species-mean
baseline 3.411), pooled 3.703 against 3.632, species-balanced 3.717 against 3.659. With the true species given to
both networks the difference is -0.144 °C recordist-balanced (-0.477 to +0.185), so what TB loses, it loses through its own species posterior. TB's own naming is 5.0 points higher pooled (+0.9 to +15.0) and unchanged
species-balanced (+0.1, -4.9 to +5.8).

### Outcome per network

Rules are in `PLAN.md` "Rules, fixed now" and DECISIONS E5.

| Network | Outcome (shown better, kept for coverage, rejected) | On what |
|---|---|---|
| Naming | shown better, by the rule (D40) | d (mean of N1 minus species_s0 and N1b minus C1), species-balanced top-1 +3.6 points, range +0.1 to +8.0 with its lower end on the bar; both pairs positive; same sign without Poveda. The dev conditions of "kept for coverage" also hold (+32.0 and +28.0; lossless +16.2) |
| Temperature | rejected | TB minus T0, recordist-balanced error +0.436 °C, range wholly on the worse side (E5, first pair alone) |

### What the temperature difference rests on

These are descriptions from the saved val predictions and from forward passes of the
two runs' final weights, nothing fitted. A range in brackets is a recordist or species bootstrap.

- **A few recordings.** 28 of the 59 val recordists have one recording. Those 28 carry +0.389 of the +0.436; the 44
  recordists with three or fewer recordings (65 recordings) carry +0.398. The five largest contributors (7 recordings)
  carry +0.262, and without them the difference is +0.191. The 13 recordists with five or more recordings (721
  recordings) change by +0.024 on average. Without Poveda the difference is +0.443, the same sign.
- **By true temperature.** The loss is outside 21 to 30 °C. Recordings there carry +0.360 of the +0.436 (+0.109 to
  +0.661), recordings inside +0.076 (-0.105 to +0.255). Without the one-recording recordists the pooled change is
  +0.283 outside (284 recordings) and -0.097 inside (482).

  | True °C | Val recordings | Recordists | Pooled | Recordist-balanced in the band | Part of +0.436 |
  |---|---|---|---|---|---|
  | under 15 | 20 | 6 | +0.297 | +0.888 | +0.022 |
  | 15 to 21 | 167 | 22 | +0.354 | +0.881 | +0.177 |
  | 21 to 30 | 497 | 42 | -0.083 | +0.088 | +0.076 |
  | 30 and over | 110 | 14 | +0.295 | +0.823 | +0.161 |

- **A flatter response.** The slope of prediction on truth, each recording weighted by one over its recordist's count,
  falls from 0.415 (T0) to 0.284 (TB): -0.132 (-0.239 to -0.056). The four other seed-1 temperature runs without
  museum data have 0.388 to 0.431. Where truth is under 21 °C TB predicts 1.20 °C higher than T0 (recordist-balanced),
  where it is 30 or more, 0.93 lower. Pooled, where Poveda is 56% of the rows, the slope barely moves (0.301 to 0.283);
  over the recordists with two or more recordings it goes from 0.278 to 0.212.
- **The control is low inside the band, not outside it.** On the 28 one-recording recordists T0 has the lowest error
  of the six seed-1 temperature runs (2.952 °C; the others 3.111 to 3.521, TB 3.773), and inside 21 to 30 °C it is the
  lowest of the five without museum data (2.397 against 2.453 to 2.670, same weighting; TB 2.525). Outside the band,
  where the difference is, T0 is in the middle of those five (4.522; they span 4.459 to 4.650) and TB is 5.403. Four
  other recipes at the same seed differ by +0.007 to +0.214 against T0 on the main measure; TB is above all of them (3.700
  against 3.264 to 3.478).
- **It is there from the first temperature pass.** The two runs are level after the second stage (3.400 and 3.407),
  but that was a trade between inside and outside the band: at that pass TB is 0.48 °C worse outside 21 to 30 °C and
  0.32 better inside. TB's slope is below T0's, and its error outside the band above T0's, at every pass from the
  first one that trains temperature. In the last stage TB's error outside stays at 5.05 to 5.40 while T0's settles
  near 4.5, and TB's error inside rises from 2.16 to 2.53, which takes it to 3.700. Pooled, TB is below T0 at 15 of
  the 18 passes.
- **Where:** it sits where TB names the species wrong, half in the posterior and half in the readings. Recordings TB names
  wrong carry +0.332 of the +0.436. Recordings whose top species differs between the two networks (310) go from 4.088
  to 4.262 °C pooled; the other 484 do not change (3.340 to 3.345). With the true species given TB is not worse
  (-0.144), and the posterior-mean base alone does not differ (-0.015). What degrades is the adjustment from the
  thermometer readings when it is mixed through the network's own posterior: its correlation with the correction needed is 0.406
  in T0 and 0.227 in TB (0.406 and 0.411 with the true species). Swapping the recording-level posteriors: T0's
  readings score 3.276 with T0's posterior and 3.494 with TB's; TB's readings 3.465 and 3.713. So TB's posterior costs
  0.22 to 0.25 °C and TB's readings 0.19 to 0.22, about half each.
- **Where the labels are.** 74% of the museum labels lie between 21 and 30 °C (56% of fold-1 train, 63% of val), and
  two recordist units hold 763 of the 767. That moves the band's share of temperature draws only from 55.6% to 57.3%.
  Predictions did not move toward the museum means of a species (correlation -0.10 over 60 species).
- **Exposure of the original recordings did not fall.** Stages 2 and 3 draw a recording uniformly and a pass grows
  with the windows, so the original recordings get 13,507 draws a pass in TB against 13,352 in T0 (+1.2%; 1.790
  against 1.758 per recording). Museum recordings take 9.2% of the temperature draws, 12.0% of those between 21 and
  30 °C, and a median 12.8% of a museum species' draws.
- **The inputs are not unlike val.** The museum files are not band-limited inside the 0 to 22 kHz the spectrogram
  holds. They are 44.1 kHz (99.9%; 15% of train, 71% of val), so the bands above 22 kHz are empty, and their noise
  floor is 10 dB above train's (-80.6 dB re full scale against -90.9; val -78.0). Over 45 simple statistics of the
  cached inputs the mean standardised difference is 0.29 museum to val, 0.41 museum to train, 0.35 train to val. The
  change on val does not follow how museum-like a recording is (correlation -0.005).
- **Not the species.** 106 species, 49% Acrididae (17% of train); 60 are val species. Val species that received
  museum recordings change by +0.023 pooled (512 recordings) and +0.454 recordist-balanced, the others by +0.158 and
  +0.005 (282). The recordist-balanced gap is the one-recording recordists again: 25 of the 28 are on museum species
  (+0.822) and the other 3 change as much (+0.807). The change does not grow with the museum recordings a species
  received (correlation -0.034).
- **How the 767 were recorded.** Reel tape, all before 2000, a thermometer reading at the start and the end (equal in
  689, whole degrees in 737); where the thermometer was is stated in 3 rows. 435 (57%) were in a cage or container:
  223 lamp-lit, 161 in room light or dark, 43 in sun or breeze. 391 (51%) were indoors, 299 (39%) were free insects in
  sun or breeze, 34 cannot be placed. Fold-1 train has captive, laboratory or lamp wording in 588 of 7,594 remarks
  (7.7%, a lower bound) and 20% of it predates 2000; val has such wording in 12 of 794 and nothing before 2000.
- **Lamp-lit recordings.** Val species that gained lamp-lit tapes (36 species, 265 recordings) change by +0.241 at
  species level, species that gained only other tapes (24, 247) by -0.083, species that gained none (31, 282) by
  -0.043. The lamp group's excess rests on two species with two val recordings each (+0.061 without them), and TB does
  not predict lamp species lower, as it would if a lamp had warmed the insect above the thermometer.
- **Fit:** TB fitted the museum labels; the control's temperature estimate does not follow them. TB's error on the 767 is 1.02 °C (0.74 on
  400 original train recordings; the species base alone gives 3.46). T0 never saw them. It names them as well as val
  (top-1 0.567 against 0.545), but its temperature estimate is no better than the species base (3.57 with the true
  species given, base 3.44), and its within-species slope on their labels is +0.053 (-0.015 to +0.134) against +0.239
  (+0.140 to +0.329) on val and +0.285 on the val recordings at 44.1 or 48 kHz. It is flat indoors (+0.079) and in the
  field (-0.095), and the labels spread as widely within a species as val's (3.26 °C both).
- **A hand-measured pulse rate cannot say why.** The pulse rate of `model/song_features.py` (autocorrelation peak in
  the species' band) is as repeatable on the tapes as on the original recordings: the two halves of a recording agree
  at correlation 0.68 against 0.73, median gap 2.6% against 1.9%. Over the 26 species with 8 or more museum and 15 or
  more original train recordings its within-species slope on the label is +0.31% per °C on the originals (-0.68 to
  +1.19), -0.02 on the museum recordings (-0.41 to +0.44), +0.40 indoors (-0.74 to +1.33) and -0.38 in the field
  (-1.10 to +0.24). At a given label the museum rate sits +0.45% from the originals' relation (-3.78 to +3.84) with
  the same scatter (19.9% against 19.4%), so there is no offset in rate and no extra noise. But the measure is too weak
  a thermometer to go further (within-species correlation with the label +0.07 on the originals): at the 0.70% per °C
  it shows over all of train that range is 5 °C either way, and the museum slope cannot be told from the originals'.
- **What cannot be told apart.** TB differs from T0 in three things at once: the 767 tapes, the 50 tier D labels left
  out (their base moves carry at most +0.037), and passes 11% longer. Every run compared here is seed 1. The size of
  the difference rests on the 28 one-recording recordists (their mean change of +0.82 has a standard error near 0.29);
  its direction is also seen without them. Whether the labels disagree with the song because of how the temperature
  was taken or because the reading does not transfer to tape is open. The seed-0 pair would settle the seed, and the
  rule fixed before the run says not to train it.

### Planned descriptions not made here

`PLAN.md` names two descriptions that this page does not include: the per-species change on fold-1 val against what
each source added, and N1's saved val logits scored with species_s0's prior. Lossy minus lossless on the dev set is
under the dev table above, and the lamp-lit comparison is in the list above.

## What was added and from where

- **iNaturalist**: research-grade sound observations of the 203 class species, listed from the GBIF copy of
  iNaturalist and fetched from iNaturalist's own file hosts. Recordings by 3,636 accounts, most of them lossy
  files.
- **BioAcoustica**: the Natural History Museum tape collection (files on files.audioblast.org). Tapes by a few
  recordists, many with a thermometer reading, nearly all lossless.
- **xeno-canto subset**: rows of `data/records.csv` that are in no part of the fold-1 split, taken when the
  recordist has no train recording of that species or the species has fewer than 50 train recordings (D16). Their
  audio is decoded while streaming, and the subset was not complete when the selection was frozen.

The training sets these join: fold-1 train (7,594 recordings, 203 species, 26 recordists) and ECO-train (2,913
recordings with a song window, 99 species, 34 recordists).

Counts per source at each stage. A removed file is counted once, under the first rule that hits it.

| Stage | iNaturalist | BioAcoustica | xeno-canto subset |
|---|---|---|---|
| Rows in the listing | 23,493 | 3,700 | 2,035 |
| Candidates (rows on a class species; for BioAcoustica also every fetched row) | 14,796 | 2,014 | 2,035 |
| Files on disk when the screen ran | 14,536 | 1,714 | 950 |
| Removed: not usable | 2,275 | 603 | 1,085 |
| Removed: names no person (D14) | | 179 | |
| Removed: rules against held-out recordists and held-out recordings | 2,430 | 141 | 12 |
| Removed: copies and species conflicts | 513 | 67 | 11 |
| Removed in all | 5,218 | 990 | 1,108 |
| Selected, train | 8,530 | 1,024 | 927 |
| Selected, dev | 1,048 | 0 | 0 |
| Species, train / dev | 111 / 52 | 139 / 0 | 116 / 0 |
| Recordist units, train / dev | 2,713 / 451 | 18 / 0 | 24 / 0 |
| Units that are existing training recordists | 9 | 2 | 8 |
| Lossless among the selected, train / dev | 1,511 / 280 | 1,023 / 0 | 927 / 0 |
| Used in the cache, train | 4,454 recordings, 14,368 windows | 981 recordings, 7,695 windows | 1,634 recordings, 11,533 windows, from the frozen rerun and not from this column's screen (see below) |
| Used in the cache, dev | 452 recordings, 1,440 windows | | |

What "not usable" holds:

| First rule | iNaturalist | BioAcoustica | xeno-canto subset |
|---|---|---|---|
| Native rate under 44.1 kHz (D15) | 1,595 | 7 | |
| Under 4.9 s (D15) | 534 | 12 | |
| Description says the audio was altered (D19) | 91 | | |
| No fingerprint, so the copy rule cannot see it | 33 | | |
| Licence outside D5 | 19 | 73 | |
| Species outside the 203 classes (fetched for its thermometer reading) | | 424 | |
| File not on disk (for xeno-canto: shards not complete) | 3 | 87 | 1,085 |

The altered-audio flag is set on iNaturalist rows only. It is on 136 of the 14,796 candidate rows: 134 downloaded
files and 2 rows of held-out recordists that were listed and not downloaded. 91 are counted above because this rule is
the first that hits them (the 2 rows that were not downloaded among them); the other 45 fall first to the low-rate
rule (33) or the short rule (12).

From selected to used:

- **iNaturalist** (cap of 200 train recordings and limit of 30 dev recordings per species, counted at cache build
  over recordings with a song window, D33): 4,454 train recordings used on 111 species from 1,382 units, 916 of
  them lossless; 4,060 over the cap; 16 with no song window. 452 dev recordings used; 594 over the dev limit; 2
  with no song window. 9 species reach the cap. 9 of the train units, with 152 recordings, are existing training
  recordists.
- **BioAcoustica** (no cap): 981 tapes used on 137 species from 17 units, 980 lossless; 37 selected tapes have no
  song window and 6 have no window left once the speech windows are dropped. 540 song windows of the tapes used
  are dropped as speech. A tape's backgrounds come from its windows that are not flagged, and 65 further windows,
  in 44 tapes, are left out because they fail the song rule against that speech-free background; no tape loses
  every window to it. The cache holds 7,695 windows (D20, `SPEECH.md`). 2 of the units, with 117 tapes, are
  existing training recordists.
- **BioAcoustica thermometer labels**: 767 of the 981 tapes carry a label, on 106 species, 11 to 37 °C, all
  lossless, from 6 units new to temperature training. Two of those units hold 763 of the 767 (660 and 103). 235
  are lamp-lit, 339 in sun and 419 caged (D17, D32).
- **xeno-canto subset**: 927 of the 950 rows on disk are selected at the first screen. The counts of this column
  are those of that screen and were not replaced afterwards. The cache was built from a rerun with the first
  selection frozen (D31, D35), which saw 1,690 of the 2,035 rows: it kept the 927, added 725 and removed 15 more
  (38 with the 23 of the first screen); 345 rows were not on disk. Of the 1,652 selected rows, 1,634 have a song
  window and are in the cache (11,533 windows, 133 species, 41 recordist units, all lossless); 18 have none.

Species: the iNaturalist train part and the BioAcoustica cache together cover 159 of the 203 classes; with the
xeno-canto cache, 180.

Licences of the recordings in the caches (`attribution.csv`): iNaturalist, train and dev together, CC BY-NC 3,734,
CC BY 1,000, CC0 122, CC BY-SA 40, CC BY-NC-SA 10 (train 3,349, 953, 110, 36 and 6; dev 385, 47, 12, 4 and 4);
BioAcoustica CC BY 797, CC BY-SA 184; xeno-canto CC BY-NC-SA 862, CC BY-SA 767, CC0 5. Every licence of the BY
family is version 4.0. Part of the audio is non-commercial, so the networks trained on it are too (D5).

## How leakage is controlled

The held-out set is fold-1 val and test plus ECO-test. Of a held-out recording the screen uses the id, recordist, date,
place, species and genus, for exclusion only; never a temperature. The screen (`data/build_expansion.py`) removes
new files and accounts that could be a held-out recordist's or a copy of a held-out recording, removes copies of training
recordings, links accounts into recordist units, and draws the dev part. The fingerprint it uses is described in
`FINGERPRINT.md` (D18).

### The rules

Counts are files hit by the rule, whatever else hits them, as iNaturalist / BioAcoustica / xeno-canto subset.

| Rule | A file or account is out when | Removes | Files hit | Decision |
|---|---|---|---|---|
| Name | its name or login matches a held-out recordist, exactly or possibly, ECO-test included; every spelling and joint credit of a held-out person counts; Cyrillic and Greek are transliterated to Latin letters | every file under that name | 489 / 140 / 2 | D12, D27 |
| Given name and initial | its login or name is a held-out recordist's given name plus surname initials, and a country or a fingerprint match supports it | the account (15 accounts, 232 files; counted in the row above) | | D27 |
| No place | an iNaturalist file has no coordinates | the file | 4 / 0 / 0 | D12 |
| Same outing | same species and date within 5 km of a held-out recording (30 km when the place is obscured); within 3 days and 30 km of a held-out recording longer than 60 s; by country where coordinates are missing | the account (42 accounts, 2,215 files) | 66 / 2 / 0 | D12, D22 |
| File margin | same species within 3 days and 30 km of any held-out recording; within 1 day and the same country where a place is missing | the file | 14 / 0 / 3 | D28 |
| No fingerprint | the file has no whole 5 s window or did not decode, so the fingerprint rule cannot see it | the file | 587 / 29 / 0 | D12 |
| Fingerprint | it matches a held-out recording at 0.0825 or more | the file | 71 / 13 / 11 | D12, D18 |
| Confirmed copy | a fingerprint hit agrees with the held-out recording in date (3 days) or place (30 km), or two files of the account match two different recordings of one held-out recordist | the account (4 accounts, 48 files) | | D12, D21 |
| Home range | the account covers half or more of a held-out recordist's located recordings and no shared date puts the two over 30 km apart | the account (11 accounts, 306 files) | | D12, D13 |
| Copy of a training recording | it fingerprint-matches a fold-1 train or ECO-train recording | the new file | 262 / 68 / 8 | D12 |
| Same bytes, two species | byte-identical files are filed under two species | every file of the group | 182 / 2 / 0 | D24 |
| Same bytes, one species | a second copy of a kept file | all but the lowest id | 158 / 7 / 0 | D24 |
| Copy between two accounts | two selected files of different accounts match by fingerprint at 0.30 or more, or match and agree in both date and place | all but the lowest id | 15 / 0 / 7 | D24, D30 |
| Dev file matches training | a dev file matches a selected training file of another unit | the dev file | 10 / 0 / 0 | D29 |

Of the 95 new files with a fingerprint hit against a held-out recording, 9 are confirmed copies and 86 are lone hits
(a score at or above the threshold with no agreement in date or place). 53 of the lone hits are removed by no
other rule. A lone hit removes its file and nothing else.

After the removals:

- **Units.** Accounts are linked into recordist units on a shared outing, a name, a copy or a joint credit (278
  linking pairs, 178 of them shared outings). A fingerprint pair links two accounts, or names an account as an
  existing training recordist, only at a score of 0.30 or when date and place both agree (D30). The selection has
  3,202 distinct units; 16 are existing training recordists. One link was refused because it would have joined two
  training recordists.
- **Dev part.** 15% of the iNaturalist units go to dev by a seeded hash. An account with any tie to a training
  recordist or to a held-out recording is never dev (D29).
- **Freeze.** The selection is frozen. A rerun adds rows and changes none (D31).

### Must-be-zero checks

The screen stops unless each of these counts is 0 on the written selection. All 21 were 0.

| Check | Count |
|---|---|
| Selected file that the name, fingerprint, same-outing or no-place rule hits (four checks) | 0 |
| Selected file of an account that is out | 0 |
| Selected file that any other rule hits | 0 |
| Selected id that is a held-out or dropped id, or is already in a set (two checks) | 0 |
| Removed row that is also selected | 0 |
| Copy between two selected files | 0 |
| Dev unit that shares a unit with training, is linked to training, or has an account in both parts (three checks) | 0 |
| Dev file that shares an outing or a file with training, or fingerprint-matches training (two checks) | 0 |
| Dev account with a fingerprint doubt | 0 |
| Unit that carries a held-out recordist's name | 0 |
| Unit of an existing training recordist that is not that person; account with two units (two checks) | 0 |
| With a freeze: frozen row changed; new row in dev (two checks) | 0 |

### Fingerprint gate, as measured

| Quantity | Value |
|---|---|
| Lowest recall over the four re-encodings, on the held-back half (r) | 0.9933 (149 of 150 for 22.05 kHz with a 3.3 s trim; 150 of 150 for mp3 64k, aac 48k, and -6 dB with an 11.7 s trim) |
| Threshold | 0.0825 |
| ECO-train recordings flagged against fold-1 train at the threshold | 29 of 2,952 (0.98%) |
| Confirmed copies that the name and same-outing rules had not caught (M) | 2 |
| Expected missed copies, E = (M + 1)(1 - r) / r | 0.02 |
| Ceiling of 2% on files removed by a lone hit alone | not reached: 0.28% of iNaturalist files, the one source whose files were all on disk |

### Named residual risks

- **Copies the fingerprint misses.** 0.02 expected at the measured recall. The fingerprint does not see past the
  first 60 s of a file, a shared part under 4 s, a copy that lost the band its song is in, or a copy at another
  tape speed. 1,153 held-out recordings are longer than 60 s (235 val, 886 test, 32 ECO-test). 214 held-out recordings
  have no fingerprint (61 val, 26 test, 127 ECO-test); for those only the name, same-outing and margin rules
  act.
- **Login posts:** a held-out recordist who posts other recordings under a login. No copy rule can find this. What stands against
  it: the name rule, the same-outing rule, the home-range rule and the file margin. The exposed set is the
  selected files of accounts with no user name: 1,576 accounts, 2,816 files, of which 2,307 train and 439 dev files
  are on val species.
- **Accounts linked to a removed account.** 24 selected accounts share a unit with a removed account and keep
  their 661 files (622 iNaturalist, 39 xeno-canto; the two largest 284 and 133). Removal is not passed along a
  link (D23).
- **Names the rule cannot interpret.** 17 accounts have a name in a script other than Latin, Cyrillic or Greek; 14 have
  selected files. Their logins are still compared.
- **Given name and initial without support.** 3 accounts match a held-out recordist this way and are kept (8 files),
  because no file of theirs is in a country where that recordist has held-out recordings.
- **Home range cleared on one date.** 18 pairs of an account and a held-out recordist met the home-range test; 3 were
  cleared by a shared date that put the two 46, 744 and 988 km apart.
- **Held recordings without coordinates.** 602 of the 625 ECO-test recordings, 87 test and 16 val recordings have
  none. The same-outing rule falls back to the country for them, which removes 30 accounts with 1,610 files on a
  country match alone (D22). 7 test and 56 ECO-test recordings have no date.
- **The xeno-canto subset is partly screened.** 1,085 of its 2,035 rows were not on disk at the first screen. 740
  of them were screened by the same rules in the frozen rerun, where the 2% ceiling is not computed for a source
  that is incomplete. The other 345 were not on disk then either and are in no cache.
- **Late files.** A rerun under `--freeze` adds late xeno-canto files as training rows and never changes a frozen
  row. If a late file shows that a frozen training account is a held-out recordist, the late files are removed and the
  account is named in the report, but its frozen rows still train (D35).
- **Rules newer than the freeze.** 10 pairs of identical xeno-canto recordings stay selected and are drawn twice as
  often. Two dev accounts that a later name rule would keep out of dev stay dev rows and are left out of the dev
  evaluation (D36, D37).
- **The nameless-login risk.** An independent recount estimated about 10 selected files
  (0 to 40) from held-out recordists who post under a login with no name, out of about 11,500 selected files.
- **Species labels are taken as given.** 550 train and 34 dev selected iNaturalist files carry an identification
  suggested by the app. Four BioAcoustica synonym mappings merge names some authors keep apart (13 selected
  tapes, D25).
- **Speech.** The BioAcoustica spans and drop list keep spoken announcements out (precision 0.91 on labelled
  flagged windows inside spans). The iNaturalist drop list is not applied (precision 0.04), so speech in
  iNaturalist windows is not removed (D20).

## The dev set

- **Size.** 452 recordings (1,440 windows) on 52 species from 211 recordist units. 144 recordings are lossless
  (60 units, 38 species). Before the limit of 30 per species: 1,048 selected files from 451 units.
- **How it was drawn.** A seeded hash puts 15% of the iNaturalist units that may be drawn into dev: 454 of 3,039
  units, 451 of them with a selected file. Units that are existing training recordists, and accounts with any tie
  to a training recordist or a held-out recording, are never drawn (D29). 4 drawn units moved to training because
  they share a date and place with a selected training file. Per species, recordings are taken in the seeded
  order of observer rounds until 30 have a song window (D33).
- **Shape.** 22 species have 5 or more recordings from 3 or more units. 11 species have one recording. 6 species
  reach the limit of 30. The largest unit has 21 recordings.
- **What it can show.** Naming accuracy on observers no run trains on, on the kind of recording iNaturalist holds
  (308 of the 452 are lossy files). Every dev comparison is a paired difference between two networks on the same
  recordings, with species_s0's prior on both, so class counts alone cannot produce a gain. The lossless files
  give a result that a codec cue cannot produce.
- **What it cannot show.** Nothing about temperature: it has no thermometer labels. Nothing about 151 of the 203
  classes. Nothing about xeno-canto recordists: fold-1 val stays the current measure (E1, E2). It is the same
  source as most of the added training data, so a gain on it can be a gain on that source's recording conditions
  and not on the species. Its labels are community identifications that were not checked. With 211 units and 11
  one-recording species, per-species results on it are descriptions.
- It is evaluated once per network, at the final pass (`model/score_dev.py`). No run trains on it.
- **It has now been used for a decision.** The evaluation of the four naming networks entered the outcome under E5 that
  made N1 the current naming network (D40). The set has selected a network, so a number on it is development
  evidence and not a clean test. The locked sets stay the only test (E1).
- **What the evaluation leaves out.** 30 of the 452 recordings are dropped by `dev_exclude_ids.txt` before any number is
  computed: 8 recorded within a day and 5 km of a training file of another account, and 22 from two accounts whose
  name loosely matches a recordist of the added xeno-canto or BioAcoustica rows, one of them among the largest
  units. The evaluation has 422 recordings from 203 units on 52 species, 141 of them lossless (D37).

## The measured seed gap

C1 is species_s0's recipe at seed 1: same data, same settings, no expansion data. The pair gives the difference
two seeds of one recipe produce. Scored by `model.score_split` on fold-1 val, final pass against final pass,
paired recordist bootstrap, 2,000 draws (`seed_gap_naming.json`).

| Top-1 or top-5, fold-1 val | species_s0 (seed 0) | C1 (seed 1) | C1 minus species_s0 | Range |
|---|---|---|---|---|
| Species-balanced top-1 (main measure) | 60.7 | 60.4 | -0.4 | -4.2 to +6.0 |
| Pooled top-1 | 70.4 | 69.9 | -0.5 | -3.0 to +4.0 |
| Recordist-balanced top-1 | 70.5 | 72.0 | +1.5 | -7.0 to +9.6 |
| Pooled top-5 | 84.3 | 86.0 | +1.8 | +0.8 to +4.0 |

- On the main measure the two seeds differ by 0.4 points and the range is about 10 points wide. A data variant is judged
  against that width.
- Top-5 differs by 1.8 points with a range that excludes zero, between two seeds of one recipe. A range that
  excludes zero on one seed pair is therefore not enough, which is what the second-seed condition of E3 is for.
- One pair gives one difference and its bootstrap range. It is not a spread of seed gaps.
- C1's val curve (pooled top-1, the trainer's per-pass evaluation) is 70.0% at the sixth pass of the last stage and
  68.3% at the tenth and last, so the run was not still rising at its end (R6).

## The runs

| Run | Network | What it adds | Seed | Compared with | Status |
|---|---|---|---|---|---|
| C1 | naming | nothing: species_s0's recipe (fold-1 train plus ECO-train) | 1 | species_s0, as the seed gap | done: 69.9 pooled, 60.4 species-balanced, 72.0 recordist-balanced top-1, 86.0 top-5 on fold-1 val |
| N1 | naming | the iNaturalist train part (4,454 recordings, 14,368 windows), the BioAcoustica cache (981 recordings, 7,695 windows) and the xeno-canto subset cache (1,634 recordings, 11,533 windows, built from the frozen rerun) | 0 | species_s0 | done: 73.2 pooled, 63.6 species-balanced, 78.8 recordist-balanced top-1, 87.9 top-5 on fold-1 val; the current naming network (D40) |
| N1b | naming | as N1 | 1 | C1 | done: 73.6 pooled, 64.6 species-balanced, 74.8 recordist-balanced top-1, 88.3 top-5 on fold-1 val |
| TB | temperature | the 767 BioAcoustica recordings with a thermometer label (the other 214 of the cache are left out); the 50 tier D labels excluded | 1 | T0 | done: rejected (3.700 against 3.264 °C recordist-balanced) |
| TB0 | temperature | as TB | 0 | v3_s0 | not run: TB was rejected on the first pair |

- The three sources enter the naming run together (R7). A pass keeps the trainer's default length (R6), so N1 and
  N1b take more optimiser steps than their controls: a named confound.
- N1b was run because N1 alone was not rejected; TB0 was not run because TB alone was rejected (`PLAN.md`).
- C1 and every earlier run were launched without the loader setting of R9; the expanded-data runs are launched
  with it. It changes no batch.

## Caveats

- Every count on this page for the xeno-canto subset is from the first screen, which saw 950 of its 2,035 rows.
  The exceptions are named where they stand: the cache counts (1,634 recordings, 11,533 windows), the licence
  line, the species total of 180 and the next point, which come from the frozen rerun and the cache built from
  it.
- The xeno-canto cache the naming runs used was built from a frozen rerun that saw 1,690 of the 2,035 rows: 1,652
  selected, 1,634 with a song window (11,533 windows, 133 species, 41 recordist units). Two units hold 1,448 of the
  1,634 recordings, so this part adds recordings and species counts more than recordist variety. The 345 rows not on
  disk at that rerun are in no run on this page. After the rerun every added row was scored against every held
  fingerprint: 725 rows, none at or above the threshold (D38).
- `selection_sha256` in a cache's `meta.json` is the hash of the selected rows of that cache's source, in the
  builder's own nine-column form, and not the hash of the selection file.
- The BioAcoustica cache is built from the frozen selection (1,024 tapes), with backgrounds from the windows
  that are not flagged and the song rule applied again against them (D20).
- The planning figures in `PLAN.md` (about 5,500 iNaturalist recordings from 1,530 observers, 940 BioAcoustica,
  about 820 thermometer recordings, a dev set with about a fifth lossless) were estimates made on the listings.
  The table above replaces them: for example 32% of the dev recordings used are lossless.
- The fingerprint in `PLAN.md` is the planned form; the one used is D18's.

## Reproduce

Python runs offline. Scripts that open downloaded files run with `-I`. Nothing here needs the GPU except the
training runs.

Download and list (network; details in `experiments/sourcing/DOWNLOADS.md`):

```
uv run --offline python -I data/fetch_inat.py list
uv run --offline python -I data/fetch_inat.py download
uv run --offline python -I data/fetch_inat.py manifest
uv run --offline python -I data/fetch_bioacoustica.py list
uv run --offline python -I data/fetch_bioacoustica.py download
uv run --offline python -I data/fetch_bioacoustica.py manifest
uv run --offline python data/select_xc_subset.py
uv run --offline python -I data/select_xc_subset.py prepare
```

Spectrogram shards, then the speech flag, spans and drop lists (`SPEECH.md`):

```
uv run --offline python -I data/prepare_ext.py records inat
uv run --offline python -I data/prepare_ext.py prepare inat
uv run --offline python -I data/prepare_ext.py records bioacoustica
uv run --offline python -I data/prepare_ext.py prepare bioacoustica
uv run --offline python -I data/speech_flag.py scan bioacoustica
uv run --offline python -I data/speech_flag.py scan inat
uv run --offline python -I data/speech_flag.py validate
uv run --offline python -I data/speech_flag.py spans
uv run --offline python -I data/prepare_ext.py respan bioacoustica --stop-free-gb 42
uv run --offline python -I data/speech_flag.py flags bioacoustica
uv run --offline python -I data/speech_flag.py flags inat
```

The fingerprint gate, then the screen. `FINGERPRINT.md` shows how the stores of the held-out and training recordings
are made. The screen fingerprints the new files its stores lack, writes `selection.csv`, `removed.csv` and
`leak_report.json`, and stops if a must-be-zero check fails:

```
uv run --offline python -I data/fingerprint_gate.py sample
uv run --offline python -I data/fingerprint_gate.py encode
uv run --offline python -I data/fingerprint_gate.py fine
uv run --offline python -I data/fingerprint_gate.py explore
uv run --offline python -I data/fingerprint_gate.py explore --refine
uv run --offline python -I data/fingerprint_gate.py choice
uv run --offline python -I data/fingerprint_gate.py final
uv run --offline python -I data/fingerprint_gate.py record
uv run --offline python -I data/build_expansion.py
```

A later run of the screen, with the first selection frozen (D31):

```
uv run --offline python -I data/build_expansion.py --freeze experiments/expand_data/frozen/selection.csv \
    --freeze-removed experiments/expand_data/frozen/removed.csv
```

Caches (the xeno-canto cache is built after the frozen rerun):

```
uv run --offline python -I model/cache_ext.py --name inat --source inaturalist --train-cap 200 --dev-limit 30
uv run --offline python -I model/cache_ext.py --name bioacoustica --source bioacoustica \
    --selection experiments/expand_data/frozen/selection.csv \
    --drop-windows data/.cache/expand/bioacoustica/speech_windows.csv \
    --temperature-column temp_mean_c --temperature-lossless-only
# the selection a frozen rerun wrote once the xeno-canto files were on disk (without --selection the frozen base is used)
uv run --offline python -I model/cache_ext.py --name xc --source xeno-canto \
    --selection experiments/expand_data/selection.csv
```

The cache's `temperature_c` equals the selection's `temp_mean_c` on all 767 labelled tapes. The BioAcoustica
cache was built with the line above; `--temperature-lossless-only` is D17's rule and changes nothing here,
because every labelled tape is lossless. `--selection` defaults to the frozen file. A cache built from now on
records the hash of its selection rows and its temperature and drop options in `meta.json`; the iNaturalist and
BioAcoustica caches were built before that and do not carry those two fields.

Runs. C1 as launched. The others are launched with the loader setting of R9; `TRAIN` below stands for this
command:

```
uv run --offline python -c "import torch.utils.data._utils as u; u.MP_STATUS_CHECK_INTERVAL = 0.2; \
from model import train_flagship as t; t.main()"
```

```
uv run --offline python -m model.train_flagship --task naming --eco-cache data/.cache/eco/v3 --seed 1 \
    --out data/.cache/flagship/xd_C1 --device mps
TRAIN --seed 1 --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 \
    --exclude-ids experiments/temp_labels/tier_d_train_ids.txt --out data/.cache/flagship/xd_TB --device mps
TRAIN --task naming --eco-cache data/.cache/eco/v3 --extra-cache inat=data/.cache/expand/inat/v3 \
    --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 --extra-cache xc=data/.cache/expand/xc/v3 \
    --seed 0 --out data/.cache/flagship/xd_N1 --device mps
```

N1b is the N1 line with `--seed 1`, and TB0 the TB line with `--seed 0`.

Evaluation (CPU):

```
uv run --offline python -m model.score_split species_s0=data/.cache/flagship/species_s0 \
    C1=data/.cache/flagship/xd_C1 --device cpu --out experiments/expand_data/seed_gap_naming.json
uv run --offline python -m model.score_split T0=data/.cache/flagship/tm_T0 TB=data/.cache/flagship/xd_TB \
    --device cpu --out experiments/expand_data/screen_TB.json
uv run --offline python -m model.score_split species_s0=data/.cache/flagship/species_s0 \
    N1=data/.cache/flagship/xd_N1 --device cpu --out experiments/expand_data/screen_N1.json
uv run --offline python -m model.score_split C1=data/.cache/flagship/xd_C1 N1b=data/.cache/flagship/xd_N1b \
    --device cpu --out experiments/expand_data/screen_N1b.json
uv run --offline python -m model.score_dev species_s0=RUN_FOLDER n1=RUN_FOLDER c1=RUN_FOLDER n1b=RUN_FOLDER \
    --dev-cache data/.cache/expand/inat/v3 --prior species_s0 --pair species_s0,n1 --pair c1,n1b \
    --out experiments/expand_data/dev_scores.json
```

The attribution list (uses the three caches and the fetched metadata, never the selection):

```
uv run --offline python -I data/make_attribution.py
```

Tests:

```
uv run --offline --with pytest pytest tests/test_fingerprint.py tests/test_build_expansion.py \
    tests/test_cache_ext.py tests/test_prepare_ext.py tests/test_speech_flag.py tests/test_select_xc_subset.py \
    tests/test_fetch_sources.py tests/test_golden_batches.py tests/test_make_attribution.py
```
