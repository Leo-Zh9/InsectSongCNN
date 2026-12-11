# Scope study: which group of species can both networks be good on

Description of development data only. No training, no downloads, CPU. Rows read: xd_N1's 17,576 train recordings,
fold-1 val (794, xd_N1 pass p17 and v3_s0's saved val predictions), iNaturalist dev (422 after D37 exclusions,
`dev_scores3.npz`, n1 with its own prior), R15 `wx` caches, N4 station matches, v4 `meta_rows.csv`. Read no locked test
row and no ECO-test row, not even to count them (species is a test label). Code `analyse.py`, numbers
`results.json`. Count recordists, never name them.

Anchors reproduced: val top-1 73.2, species-balanced 63.6; dev unit-balanced 86.0 (dev_scores3; 86.1 in D40);
v3_s0 recordist-balanced MAE 3.059, within-species slope 0.225; N4 station read 5,204 train rows, slope 0.58, val Wcal
2.43 against v3_s0 3.00 on 218 rows.

Taxonomy: the project holds family and genus only; subfamilies come from a genus map written here. Region of a
species = majority region of its train, val and dev recordings with a country.

## The class list sets the scope

190 of the 203 classes are European by majority of recordings, 7 East or South Asian, 4 North American (Gryllodes
sigillatus, Gryllus assimilis, Pterophylla camellifolia, Velarifictorus micado; three of them introduced or
cosmopolitan). Allonemobius, Neoconocephalus and the Nearctic Oecanthus are not classes. The iNaturalist listing
already on disk (metadata only, no audio) names 6,945 North American recordings of species outside the classes: Gryllus 944,
Oecanthus 911, Neoconocephalus 827, Allonemobius 297. D41 bars fetching them, and D7 freezes the class list.
"Crickets of North America" is therefore a new project, not a scope of this one.

## Group table (train and dev rows only)

Train = xd_N1's train set. Typed = the temperature network's typed fold-1 train rows. Station = R15 rows. DTP =
recordings with date, time and place across every cache (train, val, dev, v4 late).

| Group | Classes (under 100 train) | Train rec / recordists | Val rec / recordists (Poveda rows) | Dev rec / units | Typed rec / recordists | Station rows / units | DTP rec |
|---|---|---|---|---|---|---|---|
| All 203 | 203 (149) | 17,576 / 1,480 | 794 / 59 (443) | 422 / 203 | 7,594 / 26 | 647 / 219 | 12,834 |
| Crickets: Gryllidae + Trigonidiidae + Gryllotalpidae | 30 (17) | 4,287 / 908 | 325 / 28 (196) | 229 / 133 | 1,280 / 16 | 274 / 127 | 3,558 |
| Gryllidae | 21 (12) | 3,031 / 785 | 240 / 25 (150) | 161 / 113 | 838 / 14 | 197 / 104 | 2,510 |
| Oecanthinae (Oecanthus) | 4 (2) | 594 / 268 | 57 / 11 (25) | 37 / 36 | 167 / 8 | 32 / 24 | 530 |
| Gryllus | 3 (1) | 980 / 312 | 51 / 11 (29) | 47 / 42 | 283 / 11 | 43 / 34 | 707 |
| Trigonidiidae | 6 (4) | 742 / 125 | 73 / 8 (37) | 25 / 15 | 300 / 7 | 43 / 19 | 581 |
| Tettigoniidae | 139 (112) | 9,287 / 754 | 261 / 33 (133) | 153 / 95 | 5,054 / 21 | 231 / 112 | 7,010 |
| Tettigoniinae | 68 (51) | 5,360 / 479 | 201 / 24 (116) | 110 / 64 | 2,775 / 15 | 147 / 74 | 4,116 |
| Phaneropterinae | 45 (41) | 1,962 / 73 | 23 / 13 (4) | 3 / 2 | 1,395 / 9 | 16 / 10 | 1,300 |
| Acrididae (33 of 34 Gomphocerinae) | 34 (20) | 4,002 / 221 | 208 / 24 (114) | 40 / 22 | 1,260 / 14 | 142 / 52 | 2,266 |
| North American majority | 4 (2) | 563 / 370 | 15 / 2 (0) | 60 / 51 | 62 / 5 | 76 / 51 | 612 |
| European majority | 190 (138) | 16,784 / 1,121 | 750 / 58 (443) | 362 / 155 | 7,418 / 24 | 529 / 169 | 12,018 |
| European crickets | 20 (8) | 3,761 / 730 | 283 / 27 (196) | 195 / 108 | 1,150 / 13 | 183 / 98 | 3,025 |
| East and South Asian | 7 (7) | 205 / 28 | 29 / 2 | 0 | 94 / 3 | 42 / 3 | 183 |

Recordist counts add up across sources by name. An iNaturalist login and a xeno-canto name for the same person
count twice. Subfamilies, genera and the other regional groups are in `results.json`.

## Current performance inside each group

Naming: within-group top-1 (a wrong answer from outside the group counts as wrong), species-balanced (sp) and
recordist- or unit-balanced (rec). "Group" = the predicted class is in the group. "Masked" = argmax over the group's
classes only. "False in" = out-of-group recordings that xd_N1 names as a group class.

| Group | Val sp / rec | Val group-level | Val masked sp | Val false in | Dev sp / unit | Dev group-level | Dev false in |
|---|---|---|---|---|---|---|---|
| All 203 | 63.6 [58.1, 73.5] / 78.8 | | | | 75.9 / 86.0 | | |
| Crickets | 78.4 [72.9, 95.4] / 91.5 | 92.6 | 80.5 | 17 of 469 | 81.3 / 84.4 | 95.6 | 5 of 193 |
| Oecanthus | 88.2 / 87.2 | 93.0 | 94.8 | 10 of 737 | 56.0 / 73.6 | 78.4 | 5 of 385 |
| Gryllus | 86.7 / 96.3 | 94.1 | 90.0 | 9 of 743 | 92.1 / 90.5 | 95.7 | 4 of 375 |
| Trigonidiidae | 65.7 / 70.0 | 65.8 | 84.1 | 8 of 721 | 97.9 / 93.3 | 96.0 | 3 of 397 |
| Tettigoniidae | 53.1 [44.1, 67.2] / 69.3 | 91.6 | 53.8 | 27 of 533 | 70.9 / 87.7 | 96.7 | 9 of 269 |
| Phaneropterinae | 35.2 / 43.1 | 73.9 | 44.8 | 17 of 771 | (3 rec) | | |
| Acrididae | 69.6 [61.1, 82.8] / 72.6 | 96.6 | 70.6 | 9 of 586 | 77.3 / 75.3 | 90.0 | 5 of 382 |
| European crickets | 76.2 / 89.8 | 91.5 | 79.5 | 18 of 511 | 79.5 / 86.2 | 96.9 | 10 of 227 |

Temperature, fold-1 val, v3_s0. Recordist-balanced MAE with a 2,000-draw recordist range; B1 = species mean.
Station columns are N4's same-rows read (val rows with an observed station hour): W = station, Wcal = 8.27 + 0.627 W
(fitted on train). "Label check" = within-species slope of typed train labels on the station value, i.e. how much
real air-temperature signal the group's labels carry (all train 0.58).

| Group | Val rec / recordists | v3_s0 MAE | B1 | v3 − B1 | Slope v3_s0 | Slope without Poveda | Label check (train) | Same rows: W / Wcal / v3 / B1 |
|---|---|---|---|---|---|---|---|---|
| All 203 | 794 / 59 | 3.06 | 3.41 | −0.35 [−0.75, +0.03] | 0.23 [0.12, 0.28] | 0.20 | 0.58 | 2.67 / 2.43 / 3.00 / 3.73 (218, 43) |
| Crickets | 325 / 28 | 2.71 [2.22, 3.16] | 2.82 | −0.11 [−0.58, +0.36] | 0.39 [0.12, 0.64] | 0.43 | 0.84 | 2.62 / 1.82 / 2.49 / 2.94 (96, 21) |
| Gryllidae | 240 / 25 | 2.86 | 3.00 | −0.13 [−0.69, +0.40] | 0.40 [0.07, 0.61] | 0.38 | 0.83 | 2.66 / 1.81 / 2.68 / 3.09 (66, 18) |
| Oecanthus | 57 / 11 | 2.12 [1.48, 2.73] | 2.84 | −0.72 [−1.32, −0.22] | 0.67 [0.52, 1.13] | 0.86 | 0.68 | 2.15 / 1.53 / 2.31 / 2.94 (26, 9) |
| Trigonidiidae | 73 / 8 | 2.64 | 3.50 | −0.86 [−1.56, −0.28] | 0.29 [0.12, 1.48] | 0.99 | 0.81 | 1.79 / 1.84 / 2.30 / 3.56 (28, 5) |
| Tettigoniidae | 261 / 33 | 3.46 | 4.02 | −0.56 [−1.24, +0.11] | 0.24 [0.07, 0.34] | 0.21 | 0.56 | 3.13 / 2.86 / 3.46 / 4.63 (70, 24) |
| Tettigoniinae | 201 / 24 | 3.19 | 4.61 | −1.42 [−2.02, −0.76] | 0.28 [−0.01, 0.40] | 0.19 | 0.54 | 2.69 / 2.71 / 3.37 / 4.89 (47, 17) |
| Acrididae | 208 / 24 | 3.70 | 3.64 | +0.05 [−0.53, +0.59] | −0.06 [−0.18, 0.32] | 0.06 | 0.34 | 2.78 / 2.75 / 3.12 / 3.44 (52, 17) |
| Chorthippus | 100 / 17 | 4.05 | 3.25 | +0.80 [+0.20, +1.37] | −0.17 | −0.08 | 0.32 | 2.27 / 2.29 / 2.90 / 2.68 (28, 8) |

Readings (description, E3 not met anywhere: one seed, ranges from one population):
- Crickets are the only large group strong on both counts. Species-balanced naming on val is 78 (against 64 overall)
  and 81 on dev. Their labels track air temperature best: slope 0.84 against the station, against 0.34 for
  grasshoppers. The network's slope is about twice the overall one, 0.39 against 0.23.
- Tree crickets are the strongest temperature subset (MAE 2.12 against B1 2.84, slope 0.67; with the project's paired recordist bootstrap the difference is -0.72, range
  -1.39 to +0.01, which includes zero: see the masking section),
  but val holds 2 species and 11 recordists, too thin for a scope of their own.
- Grasshoppers: their labels barely follow air temperature, the network has no within-species slope and does no
  better than the species mean. Neither changes without new labels.
- Katydids: naming is weak (53 species-balanced; 112 of 139 classes thin; Phaneropterinae 35). The large gain over B1
  in Tettigoniinae comes from B1 being poor there (4.61), not from a slope (0.28).
- In every cricket group the station lookup (Wcal) beats the audio network on the same rows (1.82 against 2.49).

## Literature (temperature and song rate within species)

- Tree crickets: Dolbear (1897, "The cricket as a thermometer"); Walker (1962, Evolution; 1975, J. Comp. Physiol.
  101:57–69). Pulse and chirp rate are close to linear in air temperature, and Oecanthus keys quote rates at 25 °C.
- Field crickets: Doherty (1985, J. Exp. Biol. 114:17, Gryllus bimaculatus); Martin, Gray and Cade (2000, Can. J. Zool.
  78:706–712). Song rates are linear in temperature over the field range, with chirp rate about 4x and syllable rate
  about 2x across 12 to 30 °C in G. firmus.
- Katydids: Walker (1975). Ten Orchelimum species are linear over ranges of up to 20 °C.
- Grasshoppers: von Helversen (1972); Bauer and von Helversen (1987). Rate follows the thoracic ganglia's temperature,
  and day-singing, sun-warmed animals depart from air temperature. This matches the 0.34 label check.

## Recommendation

**Scope A: crickets (Gryllidae + Trigonidiidae + Gryllotalpidae), as the project holds them (mostly European and
Mediterranean): 30 classes.** This is the "all crickets" option, not "crickets of North America".

- What "good" looks like, against today's numbers:
  - Naming, species-balanced top-1: at least 85 on cricket val (today 78.4; 80.5 with masked logits) and at least 88 on
    cricket dev (81.3).
  - Out of scope: at most 1% of out-of-scope recordings taken into the scope at at least 95% in-scope retention
    (today 3.6% val, 2.6% dev).
  - Temperature: recordist-balanced MAE of 2.2 or less on cricket val, against B1 2.82 and v3_s0 2.71, with
    within-species slope of 0.6 or more (today 0.39; the label ceiling is about 0.84). On the station-matched rows it
    should beat W (2.62) and come within 0.3 of Wcal (1.82).
  - Each held to E3: recordist range, without Poveda (60% of cricket val), second seed.
- Networks:
  - Naming: a 30-class head plus one "other Orthoptera" class trained on the other 173 classes' 13,289 train
    recordings. Rejection is on p(other) or on top-probability, with the threshold set on cricket val. Masking xd_N1's
    logits costs nothing and is the baseline it must beat.
  - Gap: open-set rejection is measurable only against the 173 known non-cricket classes. The project holds no
    audio of truly unlisted species.
  - Temperature: a cricket-only N2 readout (30 species), so the posterior no longer hedges across 203 classes. Train it
    on the 1,280 typed cricket rows (16 recordists). The 274 R15 station rows (127 units) stay out: R15 rejects
    xd_TW.
- Development and test sets:
  - Development: fold-1 val restricted to crickets (325 recordings, 28 recordists; 129 without Poveda) and iNaturalist
    dev restricted to crickets (229 recordings, 133 units).
  - A second temperature dev set: station labels for the 198 cricket dev rows with date, time and place, built with
    the N4/R15 code. This gives E5 its reopen condition, but needs a Meteostat fetch.
  - Test: record the scope in DECISIONS before reading anything. Then read the fold-1 test and ECO-test rows of the 30
    classes once, at the end (E1). This study counts no test row.
- Plausible path to more data: under D41, BioAcoustica and DORSA-type archives (thin-class survey, D4) only.
  Crickets already have the most new recordists (908).

**Scope B:** nested and not a separate network: tree crickets (Oecanthus) as the headline temperature subset inside A.
It has the physics (Dolbear) and the current best numbers, but too few val species and recordists to stand alone.

**Not recommended:** North America (4 classes, 2 native; needs a new class list under D7 and a source allowed under
D41); Acrididae for temperature (the labels themselves fail the station check); Tettigoniidae (too many thin classes).

**Cheapest first experiment:**
- CPU, no training: run v3_s0 on cricket val with its species posterior masked to the 30 classes (score_split
   `--combo` path; the readings do not exist on disk, so 325 recordings need inference). Read MAE and slope against 2.71
   and 0.39.
- Then one GPU arm: the v3 recipe on cricket rows with a 30-class readout, seed 1 then seed 0, read on cricket
   val. Stop if d ≥ 0 after seed 1.

## First experiment: v3_s0's species posterior limited to the 30 cricket classes

No training and no forward pass. experiments/temp_posterior/extract.py already saves v3_s0's per-group logits, 16
readings, A and slope (`groups_v3_s0.npz`, git-ignored; the line above that says the readings do not exist on disk
is wrong). Code `temperature_mask.py`, numbers `temperature_mask.json`. Readouts per group of 4 song windows,
then the recording mean, as v3_s0 predicts (N2): as is; posterior masked to the 30 cricket classes and renormalised;
true species fed in (one-hot). Scorers are the project's: recordist-balanced MAE, within-species slope (species with
3 or more rows), `score_flagship.boot_table` (2,000 recordist draws, seed 0, paired). Gates: the rebuilt as-is and
true-species readouts equal v3_s0's saved val predictions to 1.9e-05 and 2.1e-06.

On cricket rows, v3_s0 puts on average 30% of its posterior outside the cricket classes (82 of 325 recordings over
half); on Oecanthus rows, 16%.

| Rows | Readout | MAE | Minus as is | Minus B1 | Slope | Without Poveda: MAE / slope |
|---|---|---|---|---|---|---|
| Crickets, 325 / 28 | B1 | 2.82 [2.30, 3.37] | | | | 2.79 / |
| | As is | 2.71 [2.09, 3.32] | | −0.11 [−0.77, +0.52] | 0.39 [0.12, 0.62] | 2.69 / 0.43 |
| | Masked to 30 | 2.72 [2.11, 3.33] | +0.02 [−0.08, +0.11] | −0.10 [−0.76, +0.56] | 0.40 [0.09, 0.63] | 2.70 / 0.39 |
| | True species | 2.78 [2.15, 3.42] | +0.08 [−0.10, +0.30] | −0.04 [−0.71, +0.62] | 0.40 [0.05, 0.62] | 2.77 / 0.38 |
| Oecanthus, 57 / 11 | B1 | 2.84 [1.89, 3.91] | | | | 2.71 / |
| | As is | 2.12 [1.37, 2.93] | | −0.72 [−1.39, +0.01] | 0.67 [0.52, 1.11] | 2.13 / 0.86 |
| | Masked to 30 | 2.10 [1.35, 2.93] | −0.02 [−0.10, +0.06] | −0.74 [−1.44, +0.02] | 0.68 [0.52, 1.09] | 2.11 / 0.86 |
| | True species | 1.98 [1.28, 2.76] | −0.13 [−0.32, +0.03] | −0.86 [−1.60, −0.02] | 0.68 [0.48, 1.02] | 1.99 / 0.79 |

Without Poveda: crickets 129 rows, 27 recordists; Oecanthus 32 rows, 10 recordists. Paired differences without
Poveda are in the JSON and keep the signs above.

Readings (description, E3 not met anywhere):
- Masking changes nothing measurable: +0.02 on crickets and −0.02 on Oecanthus, both inside ±0.11, with the slope
  unchanged. The 30% of posterior mass outside the crickets does not move the prediction, so hedging across the 203
  classes is not what holds cricket temperature at 2.71.
- Even the true species does not help on crickets (+0.08, worse, as in N2 on all val). On Oecanthus it gives the
  largest gain (−0.13), but the range includes zero. The slope stays near 0.4 on crickets in every readout, against
  the 0.6 target. The species posterior does not limit the slope. v3_s0's learned readings and per-species slopes
  set it.
- A cricket-scoped readout on today's readings is therefore worth about nothing. The 2.2 target needs readings
  trained for the cricket readout (the GPU arm in the recommendation), not a mask.
- Ranges here come from the project's bootstrap, where a recordist drawn twice counts twice. `analyse.py`'s `boot`
  averages over distinct recordists drawn, so a recordist drawn twice counts once, which narrows its ranges. On the
  same point values, Oecanthus as is minus B1 is −0.72 [−1.39, +0.01] here against [−1.32, −0.22] in the table above.
  Under the project's bootstrap that range does not exclude zero.
