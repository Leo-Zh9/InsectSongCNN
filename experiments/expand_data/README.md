# Expanded training data: iNaturalist, BioAcoustica and more xeno-canto

**Question.** Do recordings from many new recordists (iNaturalist observers, BioAcoustica museum tapes and unused
xeno-canto rows) make the naming network better on recordists it has not heard? Do the BioAcoustica thermometer
readings make the temperature network better?

**Answer.** Naming: yes, shown better under the rule fixed before the runs (E5). The expanded set is the current
naming training set and N1 (run xd_N1) the current naming network (D40). Temperature: no. The museum thermometer
labels make the error worse with a range wholly on the worse side, so v3_s0 remains the temperature network (D39).

## Runs

| Run | Network | What it adds | Seed | Compared with | Status |
|---|---|---|---|---|---|
| C1 | naming | nothing: species_s0's recipe (fold-1 train plus ECO-train) | 1 | species_s0, as the seed gap | done |
| N1 | naming | the iNaturalist train part (4,454 recordings, 14,368 windows), the BioAcoustica cache (981, 7,695) and the xeno-canto subset cache (1,634, 11,533; from the frozen rerun) | 0 | species_s0 | done; the current naming network (D40) |
| N1b | naming | as N1 | 1 | C1 | done |
| TB | temperature | the 767 BioAcoustica recordings with a thermometer label (the other 214 of the cache left out); the 50 tier D labels excluded | 1 | T0 | done: rejected |
| TB0 | temperature | as TB | 0 | v3_s0 | not run: the first pair rejects TB |

The three sources enter the naming run together (R7). A pass keeps the trainer's default length (R6), so N1 and N1b
take more optimiser steps than their controls: a named confound. N1b runs because the N1 pair alone does not reject the
change. C1 and every earlier run launch without the loader setting of R9, the expanded-data runs with it; it changes
no batch.

## Results

Each difference is new minus control, final pass against final pass, with a paired recordist bootstrap (2,000
draws) on fold-1 validation (val): 794 recordings, 59 recordists, 91 species; without Poveda, 351 recordings from 58
recordists. The controls (species_s0, and C1, run xd_C1) train on 10,507 recordings (fold-1 train plus ECO-train); N1
and N1b (run xd_N1b) on 17,576.

### Naming on fold-1 val

Top-1 and top-5 in %, with ranges. Main measure: species-balanced top-1.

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

Matched-seed differences and their mean d, in points (the range of d is the paired bootstrap of the mean):

| Pair | Population | Pooled | Species-balanced | Recordist-balanced | Top-5 |
|---|---|---|---|---|---|
| N1 minus species_s0 (seed 0) | all val | +2.8 (-2.2 to +8.2) | +2.8 (-1.2 to +10.0) | +8.3 (+0.6 to +16.6) | +3.7 (-0.5 to +5.2) |
| N1b minus C1 (seed 1) | all val | +3.7 (-8.0 to +7.7) | +4.3 (-1.4 to +8.6) | +2.8 (-3.4 to +9.1) | +2.3 (-1.1 to +4.5) |
| d | all val | +3.2 (-5.1 to +7.4) | **+3.6 (+0.1 to +8.0)** | +5.6 (-0.1 to +10.8) | +3.0 (-0.7 to +4.7) |
| N1 minus species_s0 (seed 0) | without Poveda | +2.8 (-3.9 to +10.2) | +6.0 (-0.5 to +12.2) | +8.4 (+0.6 to +17.0) | +2.3 (-1.4 to +5.9) |
| N1b minus C1 (seed 1) | without Poveda | +0.3 (-11.2 to +9.3) | +2.5 (-3.4 to +8.3) | +2.8 (-3.5 to +9.2) | +1.7 (-1.7 to +5.1) |
| d | without Poveda | +1.6 (-7.1 to +9.0) | +4.3 (-0.8 to +9.1) | +5.6 (+0.1 to +11.2) | +2.0 (-1.4 to +5.4) |

Seed 0 on all val is `screen_N1.json`, seed 1 `screen_N1b.json`. `experiments/ensembles/pair_results.json` covers the
same four networks with the same scorer and draws, and holds d and every number without Poveda.

### Naming on the iNaturalist dev set

Recordist-balanced top-1 in % on the dev (development) set (`dev_scores.json`), species_s0's prior on every network,
ranges from a bootstrap over observer units (2,000 draws). 422 recordings from 203 units on 52 species.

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

- **Shown better.** d clears the +2.0 bar, its range excludes zero, both pairs are positive and the sign holds
  without Poveda. The lower end lies on zero: +0.1 at the rule's 2,000 draws, 0.0 at 20,000 (D40). A third seed
  pair (N1c against C2, +5.8; R12, `screen_N1c.json`) lifts it off: d over three pairs +4.3 (range +0.9 to +8.5),
  all positive, +5.6 without Poveda.
- **"Kept for coverage" also holds, by a wide margin:** both dev wins exclude zero, and so does the lossless mean.
- **What it does not show.** A gain on xeno-canto val clear of zero for one network or for the two-seed averages
  (+2.7, range -2.1 to +7.1; `experiments/ensembles/README.md`, R10). The dev gain is on a source the controls never
  train on (N1 and N1b see 4,454 iNaturalist recordings from other observers), and part of it is the codec (D6).
  Fold-1 val and the dev set have both now selected a network, so a number on either is development evidence; the
  locked sets stay the only test (E1).

### Temperature

TB adds the 767 labelled BioAcoustica tapes to the recipe of its control T0 (seed 1). Error in °C on fold-1 val
(`screen_TB.json`); main measure recordist-balanced.

| Measure | T0 | TB | TB minus T0 |
|---|---|---|---|
| Recordist-balanced error | 3.264 | 3.700 | **+0.436 (+0.118 to +0.776)** |
| Pooled error | 3.632 | 3.703 | +0.071 (-0.032 to +0.280) |
| Species-balanced error | 3.659 | 3.717 | +0.059 (-0.115 to +0.360) |
| Within-species slope | | | -0.002 (-0.095 to +0.045) |

The species-mean baseline scores 3.411. The range is wholly on the worse side, so E5 rejects TB on the first
pair alone: the seed-0 pair (TB0 minus v3_s0) does not run, so there is no d and no sign without Poveda. With the
true species given to both networks the difference is -0.144 °C recordist-balanced (-0.477 to +0.185), so what TB
loses, it loses through its own species posterior. TB's own naming is 5.0 points higher pooled (+0.9 to +15.0) and
unchanged species-balanced (+0.1, -4.9 to +5.8).

### What the temperature difference rests on

Descriptions from the saved val predictions and forward passes of the two runs' final weights; nothing fitted.
Ranges in brackets are recordist or species bootstraps.

- **A few recordings.** The 28 one-recording val recordists (of 59) carry +0.389 of the +0.436; the 44 with three or
  fewer recordings (65 recordings) +0.398; the five largest contributors (7 recordings) +0.262, and without them the
  difference is +0.191. The 13 recordists with five or more recordings (721) change by +0.024 on average. Without
  Poveda: +0.443.
- **Outside 21 to 30 °C.** Recordings there carry +0.360 (+0.109 to +0.661), recordings inside +0.076 (-0.105 to
  +0.255). Without the one-recording recordists the pooled change is +0.283 outside (284 recordings) and -0.097
  inside (482).

  | True °C | Val recordings | Recordists | Pooled | Recordist-balanced in the band | Part of +0.436 |
  |---|---|---|---|---|---|
  | under 15 | 20 | 6 | +0.297 | +0.888 | +0.022 |
  | 15 to 21 | 167 | 22 | +0.354 | +0.881 | +0.177 |
  | 21 to 30 | 497 | 42 | -0.083 | +0.088 | +0.076 |
  | 30 and over | 110 | 14 | +0.295 | +0.823 | +0.161 |

- **A flatter response.** The slope of prediction on truth (each recording weighted by one over its recordist's count)
  falls from 0.415 (T0) to 0.284 (TB): -0.132 (-0.239 to -0.056); four other seed-1 runs without museum data have
  0.388 to 0.431. Below 21 °C TB predicts 1.20 °C higher than T0, at 30 °C or more 0.93 lower (recordist-balanced).
  Pooled, where Poveda is 56% of the rows, the slope barely moves (0.301 to 0.283); over recordists with two or more
  recordings it goes from 0.278 to 0.212.
- **The control is low inside the band.** On the 28 one-recording recordists T0 has the lowest error of the six
  seed-1 temperature runs (2.952 °C; others 3.111 to 3.521, TB 3.773), and inside 21 to 30 °C the lowest of the five
  without museum data (2.397 against 2.453 to 2.670; TB 2.525). Outside the band T0 is mid-range (4.522; span 4.459 to
  4.650) and TB 5.403. Four other recipes at seed 1 differ from T0 by +0.007 to +0.214 on the main measure; TB is
  above all of them (3.700 against 3.264 to 3.478).
- **Present from the first temperature pass.** Level after the second stage (3.400 and 3.407) by a trade: TB 0.48 °C
  worse outside 21 to 30 °C, 0.32 better inside. TB's slope is below T0's, and its error outside above T0's, at every
  pass that trains temperature. In the last stage TB's error outside stays at 5.05 to 5.40 while T0's settles near
  4.5, and TB's inside rises from 2.16 to 2.53, giving 3.700. Pooled, TB is below T0 at 15 of the 18 passes.
- **Where TB names the species wrong.** Those recordings carry +0.332 of the +0.436. Recordings whose top species
  differs between the networks (310) go from 4.088 to 4.262 °C pooled; the other 484 do not change
  (3.340 to 3.345). With the true species TB is not worse (-0.144), and the posterior-mean base alone does not differ
  (-0.015). What degrades is the reading adjustment mixed through the network's own posterior: its correlation with
  the correction needed is 0.406 in T0 and 0.227 in TB (0.406 and 0.411 with the true species). Swapping posteriors:
  T0's readings score 3.276 with T0's posterior and 3.494 with TB's, TB's readings 3.465 and 3.713. TB's posterior
  costs 0.22 to 0.25 °C and its readings 0.19 to 0.22, about half each.
- **Where the labels are.** 74% of the museum labels lie between 21 and 30 °C (56% of fold-1 train, 63% of val);
  two recordist units hold 763 of the 767. The band's share of temperature draws moves only from 55.6% to 57.3%.
  Predictions do not move toward a species' museum mean (correlation -0.10 over 60 species).
- **Exposure of the originals does not fall.** Stages 2 and 3 draw a recording uniformly and a pass grows with the
  windows: 13,507 original draws a pass in TB against 13,352 in T0 (+1.2%; 1.790 against 1.758 per recording).
  Museum recordings take 9.2% of temperature draws, 12.0% of those between 21 and 30 °C, and a median 12.8% of a
  museum species' draws.
- **The inputs are not unlike val.** The museum files are not band-limited inside the 0 to 22 kHz the spectrogram
  holds. They are 44.1 kHz (99.9%; 15% of train, 71% of val), so the bands above 22 kHz are empty, with a noise floor
  10 dB above train's (-80.6 dB re full scale against -90.9; val -78.0). Over 45 simple statistics of the cached
  inputs the mean standardised difference is 0.29 museum to val, 0.41 museum to train, 0.35 train to val. The change
  on val does not follow how museum-like a recording is (correlation -0.005).
- **Not the species.** 106 species, 49% Acrididae (17% of train); 60 are val species. Val species that receive
  museum recordings change by +0.023 pooled (512 recordings) and +0.454 recordist-balanced, the others by +0.158 and
  +0.005 (282). That gap is the one-recording recordists again: 25 of the 28 are on museum species (+0.822), and the
  other 3 change as much (+0.807). The change does not grow with a species' museum recordings (correlation -0.034).
- **Recording conditions of the 767.** Reel tape, all before 2000, a thermometer reading at start and end (equal in
  689, whole degrees in 737); 3 rows state the thermometer's position. 435 (57%) in a cage or container: 223
  lamp-lit, 161 in room light or dark, 43 in sun or breeze. 391 (51%) indoors, 299 (39%) free insects in sun or
  breeze, 34 not placeable. Fold-1 train has captive, laboratory or lamp wording in 588 of 7,594 remarks (7.7%, a
  lower bound), and 20% of train predates 2000; val has such wording in 12 of 794 and nothing before 2000.
- **Lamp-lit recordings.** Val species that gain lamp-lit tapes (36 species, 265 recordings) change by +0.241 at
  species level, those that gain only other tapes (24, 247) by -0.083, those that gain none (31, 282) by -0.043.
  The excess rests on two species with two val recordings each (+0.061 without them), and TB does not predict lamp
  species lower, as it would if a lamp had warmed the insect above the thermometer.
- **TB fits the museum labels; T0 does not follow them.** TB's error on the 767 is 1.02 °C (0.74 on 400
  original train recordings; species base alone 3.46). T0, which never sees them, names them as well as val (top-1
  0.567 against 0.545), but its temperature is no better than the species base (3.57 with the true species, base
  3.44), and its within-species slope on their labels is +0.053 (-0.015 to +0.134) against +0.239 (+0.140 to +0.329)
  on val and +0.285 on val recordings at 44.1 or 48 kHz. It is flat indoors (+0.079) and in the field (-0.095), and
  the labels spread as widely within a species as val's (3.26 °C both).
- **A hand-measured pulse rate cannot say why.** The rate of `experiments/song_features/song_features.py`
  (autocorrelation peak in the species' band) is as repeatable on the tapes as on the originals: two halves of a
  recording agree at correlation 0.68 against 0.73, median gap 2.6% against 1.9%. Over the 26 species with 8 or more
  museum and 15 or more original train recordings, its within-species slope on the label is +0.31% per °C on the
  originals (-0.68 to +1.19), -0.02 on the museum recordings (-0.41 to +0.44), +0.40 indoors (-0.74 to +1.33) and
  -0.38 in the field (-1.10 to +0.24).
  At a given label the museum rate sits +0.45% from the originals' relation (-3.78 to +3.84) with the same scatter
  (19.9% against 19.4%): no offset and no extra noise. But the measure is a weak thermometer (within-species
  correlation with the label +0.07 on the originals; at its train-wide 0.70% per °C that range is 5 °C either way),
  so nothing separates the museum slope from the originals'.
- **What the runs cannot separate.** TB differs from T0 in the 767 tapes, the 50 tier D labels left out (their base
  moves carry at most +0.037) and passes 11% longer, and every run here uses seed 1. The size rests on the 28
  one-recording recordists (mean change +0.82, standard error near 0.29); the direction holds without them. Whether
  the labels disagree with the song because of how the recordist took the temperature, or because the reading does not
  transfer to tape, is open. The seed-0 pair would settle the seed; the rule fixed before the run says not to train it.

## Added data and its sources

- **iNaturalist:** research-grade sound observations of the 203 class species, listed from the GBIF copy of
  iNaturalist and fetched from iNaturalist's own file hosts; 3,636 accounts, mostly lossy files.
- **BioAcoustica:** the Natural History Museum tape collection (files on files.audioblast.org); tapes by a few
  recordists, many with a thermometer reading, nearly all lossless.
- **xeno-canto subset:** rows of `data/records.csv` in no part of the fold-1 split, taken when the recordist has no
  train recording of that species or the species has fewer than 50 (D16). Decode the audio while streaming.

These join fold-1 train (7,594 recordings, 203 species, 26 recordists) and ECO-train (2,913 recordings with a song
window, 99 species, 34 recordists). Counts per source at each stage; count a removed file once, under the first rule
that hits it:

| Stage | iNaturalist | BioAcoustica | xeno-canto subset |
|---|---|---|---|
| Rows in the listing | 23,493 | 3,700 | 2,035 |
| Candidates (rows on a class species; for BioAcoustica also every fetched row) | 14,796 | 2,014 | 2,035 |
| Files on disk when the screen runs | 14,536 | 1,714 | 950 |
| Removed: not usable | 2,275 | 603 | 1,085 |
| of which, first rule: native rate under 44.1 kHz (D15) | 1,595 | 7 | |
| of which: under 4.9 s (D15) | 534 | 12 | |
| of which: description reports altered audio (D19) | 91 | | |
| of which: no fingerprint, so the copy rule cannot see it | 33 | | |
| of which: licence outside D5 | 19 | 73 | |
| of which: species outside the 203 classes (fetched for its thermometer reading) | | 424 | |
| of which: file not on disk (for xeno-canto: shards not complete) | 3 | 87 | 1,085 |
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
| Used in the cache, train | 4,454 recordings, 14,368 windows | 981 recordings, 7,695 windows | 1,634 recordings, 11,533 windows (from the frozen rerun) |
| Used in the cache, dev | 452 recordings, 1,440 windows | | |

The altered-audio flag exists on iNaturalist rows only: 136 of the 14,796 candidates (134 downloaded files, 2 listed
rows of held-out recordists). It is the first rule for 91 of them (the 2 listed rows among them); the other 45 fall
first to the low-rate rule (33) or the short rule (12).

From selected to used:

- **iNaturalist.** A cap of 200 train recordings and a limit of 30 dev recordings per species, counted at cache build
  over recordings with a song window (D33). Train: 4,454 used on 111 species from 1,382 units, 916 lossless; 4,060
  over the cap; 16 with no song window; 9 species reach the cap; 9 units, with 152 recordings, are existing training
  recordists. Dev: 452 used; 594 over the limit; 2 with no song window.
- **BioAcoustica** (no cap). 981 tapes used on 137 species from 17 units, 980 lossless; 2 units, with 117 tapes, are
  existing training recordists. 37 selected tapes have no song window and 6 none left once the speech windows
  go. The speech flag drops 540 song windows of the used tapes, and 65 more, in 44 tapes, fail the song rule
  against the speech-free background; no tape loses every window to that. The cache holds 7,695 windows (D20,
  `SPEECH.md`).
- **BioAcoustica thermometer labels.** 767 of the 981 tapes, on 106 species, 11 to 37 °C, all lossless, from 6 units
  new to temperature training; two units hold 763 of them (660 and 103). 235 are lamp-lit, 339 in sun and 419 caged
  (D17, D32).
- **xeno-canto subset.** The first screen sees 950 of the 2,035 rows and selects 927; every other count in this
  column is from that screen. The cache comes from a rerun with the first selection frozen (D31, D35) that sees 1,690
  rows, screening 740 of the 1,085 missing at the first screen by the same rules (no 2% ceiling for an incomplete
  source): it keeps the 927, adds 725 and removes 15 more (38 with the first screen's 23); 345 rows are not on disk
  and in no cache. Of the 1,652 selected, 1,634 have a song window (11,533 windows, 133 species, 41 recordist units,
  all lossless) and 18 have none. Two units hold 1,448 of the 1,634, so this part adds recordings and species more
  than recordist variety. After the rerun, a pass outside the screen scores all 725 added rows against every held-out
  fingerprint: none at or above the threshold (D38).

The iNaturalist train part and the BioAcoustica cache cover 159 of the 203 classes; with the xeno-canto cache, 180.

Licences in the caches (`attribution.csv`): iNaturalist CC BY-NC 3,734, CC BY 1,000, CC0 122, CC BY-SA 40, CC BY-NC-SA
10 (train 3,349, 953, 110, 36 and 6; dev 385, 47, 12, 4 and 4); BioAcoustica CC BY 797, CC BY-SA 184; xeno-canto
CC BY-NC-SA 862, CC BY-SA 767, CC0 5. Every BY-family licence is version 4.0. Part of the audio is non-commercial, so
the networks trained on it are too (D5).

## Leakage control

The held-out set is fold-1 val and test plus ECO-test. Of a held-out recording the screen (`data/build_expansion.py`)
uses the id, recordist, date, place, species and genus, for exclusion only, never a temperature. It removes new files
and accounts that could be a held-out recordist's or a copy of a held-out recording, removes copies of training
recordings, links accounts into recordist units and draws the dev part. Its fingerprint: `FINGERPRINT.md` (D18).

### The rules

Files hit by each rule, whatever else hits them, as iNaturalist / BioAcoustica / xeno-canto subset.

| Rule | A file or account is out when | Removes | Files hit | Decision |
|---|---|---|---|---|
| Name | its name or login matches a held-out recordist, exactly or possibly, ECO-test included; every spelling and joint credit of a held-out person counts; the rule transliterates Cyrillic and Greek to Latin letters | every file under that name | 489 / 140 / 2 | D12, D27 |
| Given name and initial | its login or name is a held-out recordist's given name plus surname initials, and a country or a fingerprint match supports it | the account (15 accounts, 232 files; counted in the row above) | | D27 |
| No place | an iNaturalist file has no coordinates | the file | 4 / 0 / 0 | D12 |
| Same outing | same species and date within 5 km of a held-out recording (30 km for an obscured place); within 3 days and 30 km of a held-out recording longer than 60 s; by country where coordinates are missing | the account (42 accounts, 2,215 files) | 66 / 2 / 0 | D12, D22 |
| File margin | same species within 3 days and 30 km of any held-out recording; within 1 day and the same country where a place is missing | the file | 14 / 0 / 3 | D28 |
| No fingerprint | the file has no whole 5 s window or does not decode, so the fingerprint rule cannot see it | the file | 587 / 29 / 0 | D12 |
| Fingerprint | it matches a held-out recording at 0.0825 or more | the file | 71 / 13 / 11 | D12, D18 |
| Confirmed copy | a fingerprint hit agrees with the held-out recording in date (3 days) or place (30 km), or two files of the account match two different recordings of one held-out recordist | the account (4 accounts, 48 files) | | D12, D21 |
| Home range | the account covers half or more of a held-out recordist's located recordings and no shared date puts the two over 30 km apart | the account (11 accounts, 306 files) | | D12, D13 |
| Copy of a training recording | it fingerprint-matches a fold-1 train or ECO-train recording | the new file | 262 / 68 / 8 | D12 |
| Same bytes, two species | byte-identical files sit under two species | every file of the group | 182 / 2 / 0 | D24 |
| Same bytes, one species | a second copy of a kept file | all but the lowest id | 158 / 7 / 0 | D24 |
| Copy between two accounts | two selected files of different accounts match by fingerprint at 0.30 or more, or match and agree in both date and place | all but the lowest id | 15 / 0 / 7 | D24, D30 |
| Dev file matches training | a dev file matches a selected training file of another unit | the dev file | 10 / 0 / 0 | D29 |

Of the 95 new files with a fingerprint hit against a held-out recording, 9 count as confirmed copies and 86 as lone
hits (at or above the threshold, with no agreement in date or place); no other rule removes 53 of the lone hits. A
lone hit removes its file and nothing else. After the removals:

- **Units.** A shared outing, a name, a copy or a joint credit links accounts into recordist units (278 linking
  pairs, 178 of them shared outings). A fingerprint pair links two accounts, or names an account as an
  existing training recordist, only at a score of 0.30 or when date and place both agree (D30). The selection has
  3,202 distinct units; 16 are existing training recordists. The screen refuses one link that would join two training
  recordists.
- **Dev part.** 15% of the iNaturalist units go to dev by a seeded hash. An account with any tie to a training
  recordist or to a held-out recording is never dev (D29).
- **Freeze.** A rerun starts from the frozen selection: it adds rows and changes none (D31).

### Must-be-zero checks

The screen stops unless each count is 0 on the written selection. All 21 are 0:

- a selected file hit by the name, fingerprint, same-outing or no-place rule (four checks), by any other rule, or in
  an account that is out;
- a selected id that is a held-out or dropped id, or already in a set (two checks); a removed row also selected; a
  copy between two selected files;
- a dev unit that shares a unit with training, links to training, or has an account in both parts (three checks);
  a dev file that shares an outing or a file with training, or fingerprint-matches training (two checks); a dev
  account with a fingerprint doubt;
- a unit that carries a held-out recordist's name; a unit of an existing training recordist that is not that person;
  an account with two units (two checks);
- with a freeze: a frozen row changed; a new row in dev (two checks).

### Fingerprint gate, as measured

r = 0.9933 (149 of 150 at 22.05 kHz with a 3.3 s trim; 150 of 150 for mp3 64k, aac 48k, and -6 dB with an 11.7 s
trim) at threshold 0.0825, which flags 29 of 2,952 ECO-train recordings (0.98%); details in `FINGERPRINT.md`. M = 2
confirmed copies the name and same-outing rules do not catch, so E = (M + 1)(1 - r) / r = 0.02 expected missed
copies. Lone hits stay under the 2% ceiling: 0.28% of iNaturalist files, the one source fully on disk.

### Named residual risks

- **Copies the fingerprint misses:** 0.02 expected. It does not see past a file's first 60 s, a shared part under 4 s,
  a copy that loses its song's band, or a copy at another tape speed. 1,153 held-out recordings are longer than 60 s
  (235 val, 886 test, 32 ECO-test); 214 have no fingerprint (61 val, 26 test, 127 ECO-test), so only the name,
  same-outing and margin rules act on them.
- **Login posts:** a held-out recordist posting other recordings under a login, which no copy rule finds; the name,
  same-outing, home-range and margin rules stand against it. Exposed set (selected files of accounts with no user
  name): 1,576 accounts, 2,816 files, 2,307 train and 439 dev on val species. An independent recount estimates about
  10 such files (0 to 40) of about 11,500 selected.
- **Accounts linked to a removed account:** 24 selected accounts keep their 661 files (622 iNaturalist, 39
  xeno-canto; the two largest 284 and 133). Removal does not pass along a link (D23).
- **Names the rule cannot interpret:** 17 accounts with a name outside Latin, Cyrillic or Greek script, 14 with
  selected files; the screen still compares their logins.
- **Given name and initial without support:** 3 matching accounts stay (8 files), none of their files in a
  country where that recordist has held-out recordings.
- **Home range cleared on one date:** 3 of 18 home-range pairs, by shared dates 46, 744 and 988 km apart.
- **Held-out recordings without coordinates:** 602 of the 625 ECO-test, 87 test and 16 val recordings. The same-outing
  rule falls back to the country, removing 30 accounts with 1,610 files on a country match alone (D22). 7 test and 56
  ECO-test recordings have no date.
- **Late files:** a rerun under `--freeze` adds late xeno-canto files as training rows and never changes a frozen row.
  If a late file shows a frozen training account to be a held-out recordist, the screen removes the late files and
  names the account in the report, but its frozen rows still train (D35).
- **Rules newer than the freeze:** 10 pairs of identical xeno-canto recordings stay selected, and the sampler draws
  them twice as often. Two dev accounts a later name rule would keep out of dev stay dev rows, and the evaluation
  leaves them out (D36, D37).
- **Species labels taken as given:** 550 train and 34 dev iNaturalist files carry an identification suggested by the
  app; four BioAcoustica synonym mappings merge names some authors keep apart (13 tapes, D25).
- **Speech:** the BioAcoustica spans and drop list keep announcements out (precision 0.91 on labelled flagged windows
  inside spans). The iNaturalist cache does not use its list (precision 0.04), so speech there stays (D20).

## The dev set

- **Size.** 452 recordings (1,440 windows) on 52 species from 211 recordist units; 144 lossless (60 units, 38
  species). Before the limit of 30 per species: 1,048 selected files from 451 units.
- **Draw.** A seeded hash puts 15% of the drawable iNaturalist units into dev: 454 of 3,039, 451 with a selected
  file. The hash never draws existing training recordists, or accounts tied to one or to a held-out recording (D29);
  4 drawn units move to training for sharing a date and place with a selected training file. Per species, take
  recordings in the seeded order of observer rounds until 30 have a song window (D33).
- **Shape.** 22 species have 5 or more recordings from 3 or more units; 11 have one; 6 reach 30. The largest unit has
  21 recordings.
- **Evaluation.** Once per network, at the final pass (`model/score_dev.py`); no run trains on it. `dev_exclude_ids.txt`
  drops 30 recordings first: 8 within a day and 5 km of another account's training file, and 22 from two accounts
  whose name loosely matches a recordist of the added xeno-canto or BioAcoustica rows, one among the largest units.
  That leaves 422 recordings from 203 units on 52 species, 141 lossless (D37).
- **What it can show.** Naming on observers no run trains on, on iNaturalist-style recordings (308 of the 452
  lossy). Every comparison is a paired difference, with species_s0's prior on both networks, so class counts alone
  cannot make a gain, and the lossless files give a result a codec cue cannot.
- **What it cannot show.** Temperature (no thermometer labels); 151 of the 203 classes; xeno-canto recordists, for
  whom fold-1 val stays the measure (E1, E2). It shares a source with most of the added training data, so a gain on
  it can be a gain on that source's recording conditions. Its labels are community identifications with no check. With
  211 units and 11 one-recording species, per-species results are descriptions.
- **It has selected a network** (D40), so a number on it is development evidence, not a clean test (E1).

## The measured seed gap

C1 is species_s0's recipe at seed 1: same data and settings, no expansion data. Scored by `model.score_split` on
fold-1 val, final pass against final pass, paired recordist bootstrap, 2,000 draws (`seed_gap_naming.json`).

| Fold-1 val | species_s0 (seed 0) | C1 (seed 1) | C1 minus species_s0 | Range |
|---|---|---|---|---|
| Species-balanced top-1 (main measure) | 60.7 | 60.4 | -0.4 | -4.2 to +6.0 |
| Pooled top-1 | 70.4 | 69.9 | -0.5 | -3.0 to +4.0 |
| Recordist-balanced top-1 | 70.5 | 72.0 | +1.5 | -7.0 to +9.6 |
| Pooled top-5 | 84.3 | 86.0 | +1.8 | +0.8 to +4.0 |

On the main measure two seeds differ by 0.4 points with a range about 10 points wide; judge a data variant
against that width. Top-5 differs by 1.8 points with a range excluding zero between two seeds of one recipe, so one
seed pair clear of zero is not enough: that is what E3's second-seed condition is for. One pair gives one difference
and its range, not a spread of seed gaps. C1's val curve (pooled top-1, the trainer's per-pass evaluation) is 70.0%
at the sixth pass of the last stage and 68.3% at the tenth and last, so the run is not still rising at the end (R6).

## Caveats

- `PLAN.md` names two descriptions not made here: the per-species change on fold-1 val against what each source
  adds, and N1's saved val logits scored with species_s0's prior. Its planning figures (about 5,500 iNaturalist
  recordings from 1,530 observers, 940 BioAcoustica, about 820 thermometer recordings, a dev set about a fifth
  lossless) are estimates on the listings; the tables above replace them (for example 32% of the dev recordings used
  are lossless). Its fingerprint is the planned form; the one used is D18's.
- `selection_sha256` in a cache's `meta.json` hashes the selected rows of that cache's source in the builder's own
  nine-column form, not the selection file.
- The BioAcoustica cache comes from the frozen selection (1,024 tapes), with backgrounds from the unflagged
  windows and the song rule applied again against them (D20).

## Files

| What | Where |
|---|---|
| Plan and rules fixed before the runs | `PLAN.md` |
| Fingerprint for the leak screen | `FINGERPRINT.md`, `fingerprint_gate.json` |
| Speech flag for the museum tapes | `SPEECH.md`, `speech_validation.json` |
| Results | `screen_N1.json`, `screen_N1b.json`, `screen_N1c.json`, `dev_scores.json`, `screen_TB.json`, `seed_gap_naming.json` |
| Decisions | `notes/DECISIONS.md` D10 to D40, E3, E5, R6, R7, R9, R10, R12, P2 |
| Code | `data/fetch_inat.py`, `data/fetch_bioacoustica.py`, `data/select_xc_subset.py`, `data/prepare_ext.py`, `data/speech_flag.py`, `data/fingerprint.py`, `data/fingerprint_gate.py`, `data/build_expansion.py`, `data/make_attribution.py`, `model/cache_ext.py`, `model/score_dev.py`, and the tests of the same names under `tests/` |
| Attribution | `attribution.csv`: one row per added recording in a cache (7,521: every recording N1 and N1b train on from the three sources, plus the dev recordings) with its licence, its source's credit, its page and its part (D5, P2); `data/make_attribution.py` rebuilds it. `data/records.csv` credits the original xeno-canto recordings, and the root `README.md` cites ECOSoundSet |
| Not in the repository (P2) | `selection.csv`, `removed.csv`, `leak_report.json` and `frozen/`: they tie online accounts to people. A count below that is not from a tracked file comes from `leak_report.json` as written by the first, freezing run of the screen, or from the caches under `data/.cache/expand/` |

## Reproduce

Python runs offline; scripts that open downloaded files run with `-I`; only the training runs need the GPU.

1. Download and list (network; `experiments/sourcing/DOWNLOADS.md`), then prepare spectrogram shards:

   ```
   for s in list download manifest; do uv run --offline python -I data/fetch_inat.py $s; done
   for s in list download manifest; do uv run --offline python -I data/fetch_bioacoustica.py $s; done
   uv run --offline python data/select_xc_subset.py
   uv run --offline python -I data/select_xc_subset.py prepare
   for src in inat bioacoustica; do for s in records prepare; do
       uv run --offline python -I data/prepare_ext.py $s $src; done; done
   ```

2. Speech flag, spans and drop lists: `SPEECH.md`, Files and commands.
3. Fingerprint gate and the stores of held-out and training recordings: `FINGERPRINT.md`, How to run it.
4. The screen fingerprints new files its stores lack, writes `selection.csv`, `removed.csv` and `leak_report.json`,
   and stops if a must-be-zero check fails. The second line reruns it with the first selection frozen (D31):

   ```
   uv run --offline python -I data/build_expansion.py
   uv run --offline python -I data/build_expansion.py --freeze experiments/expand_data/frozen/selection.csv \
       --freeze-removed experiments/expand_data/frozen/removed.csv
   ```

5. Caches. The xeno-canto cache uses the selection a frozen rerun writes once its files are on disk; without
   `--selection`, `cache_ext.py` uses the frozen base. `--temperature-lossless-only` is D17's rule and changes
   nothing here, since every labelled tape is lossless; `temperature_c` in the cache equals `temp_mean_c` on all 767
   labelled tapes. A cache built from now on records the hash of its selection rows and its temperature and drop
   options in `meta.json`; the iNaturalist and BioAcoustica caches predate that and lack those two fields.

   ```
   uv run --offline python -I model/cache_ext.py --name inat --source inaturalist --train-cap 200 --dev-limit 30
   uv run --offline python -I model/cache_ext.py --name bioacoustica --source bioacoustica \
       --selection experiments/expand_data/frozen/selection.csv \
       --drop-windows data/.cache/expand/bioacoustica/speech_windows.csv \
       --temperature-column temp_mean_c --temperature-lossless-only
   uv run --offline python -I model/cache_ext.py --name xc --source xeno-canto \
       --selection experiments/expand_data/selection.csv
   ```

6. Runs. C1 as launched (first line); the others with the loader setting of R9, where `TRAIN` stands for
   `uv run --offline python -c "import torch.utils.data._utils as u; u.MP_STATUS_CHECK_INTERVAL = 0.2; from model
   import train_flagship as t; t.main()"`. N1b is the N1 line with `--seed 1`, TB0 the TB line with `--seed 0`.

   ```
   uv run --offline python -m model.train_flagship --task naming --eco-cache data/.cache/eco/v3 --seed 1 \
       --out data/.cache/flagship/xd_C1 --device mps
   TRAIN --seed 1 --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 \
       --exclude-ids experiments/temp_labels/tier_d_train_ids.txt --out data/.cache/flagship/xd_TB --device mps
   TRAIN --task naming --eco-cache data/.cache/eco/v3 --extra-cache inat=data/.cache/expand/inat/v3 \
       --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 --extra-cache xc=data/.cache/expand/xc/v3 \
       --seed 0 --out data/.cache/flagship/xd_N1 --device mps
   ```

7. Evaluation (CPU), the attribution list (from the three caches and the fetched metadata, never the selection) and
   the tests:

   ```
   F=data/.cache/flagship; O=experiments/expand_data
   uv run --offline python -m model.score_split species_s0=$F/species_s0 C1=$F/xd_C1 --device cpu --out $O/seed_gap_naming.json
   uv run --offline python -m model.score_split T0=$F/tm_T0 TB=$F/xd_TB --device cpu --out $O/screen_TB.json
   uv run --offline python -m model.score_split species_s0=$F/species_s0 N1=$F/xd_N1 --device cpu --out $O/screen_N1.json
   uv run --offline python -m model.score_split C1=$F/xd_C1 N1b=$F/xd_N1b --device cpu --out $O/screen_N1b.json
   uv run --offline python -m model.score_dev species_s0=RUN_FOLDER n1=RUN_FOLDER c1=RUN_FOLDER n1b=RUN_FOLDER \
       --dev-cache data/.cache/expand/inat/v3 --prior species_s0 --pair species_s0,n1 --pair c1,n1b \
       --out $O/dev_scores.json
   uv run --offline python -I data/make_attribution.py
   uv run --offline --with pytest pytest tests/test_fingerprint.py tests/test_build_expansion.py \
       tests/test_cache_ext.py tests/test_prepare_ext.py tests/test_speech_flag.py tests/test_select_xc_subset.py \
       tests/test_fetch_sources.py tests/test_golden_batches.py tests/test_make_attribution.py
   ```
