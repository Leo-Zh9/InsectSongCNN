# Per-species temperature on fold-1 val (description of development data)

Where does the temperature network beat a species-mean baseline (B1), and does it follow temperature within a
species? Its recordist-balanced MAE is lower than B1's (by 0.35 °C for v3_s0), but the range of the gap includes
zero; its within-species slope is above zero. Per species the picture is mixed: clearly better than B1 in a handful
of species, clearly worse in one. Errors fall far below B1's outside a species' train range, but most of that drop
also appears for shuffled predictions. Nothing here selects a network, pass, threshold or setting.

- Code: `model/per_species_temp.py` (`predict`, then `read`); tests: `tests/test_per_species_temp.py`.
- Numbers: `results.json`. Logs: `logs/`.

## Inputs

- **Seed 0:** v3_s0, run on CPU through the scorer's own path (`score_split.load_run`, `score_flagship.predict`,
  groups of 4 windows, recording mean), full network and with the true species fed in. Saved in the pass-file
  format to `data/.cache/analysis/temp/v3_s0_val.npz` (git-ignored).
- **Seed 1:** tm_T0's final pass, `passes/p17_val.npz` (no inference).
- **B1:** the species mean of fold-1 train (`data/.cache/baselines/exp1_fold1_val_predictions.csv`). It equals the
  species mean of the scorer's train population exactly (largest difference 0.0), so the coverage analysis uses
  the same train rows.
- **Population:** fold-1 val, 794 recordings, 59 recordists, 91 species. Without Poveda: 351 recordings, 58
  recordists, 76 species (Poveda holds 443 recordings; 15 species are Poveda-only).
- **Reproduction:** recordist-balanced MAE v3_s0 3.059 °C (anchor 3.06), T0 3.264 (3.26), B1 3.411 (3.41); pooled
  MAE v3_s0 3.383 (3.38).

## Rules (fixed before the analysis)

- Recordist = person, every name holding "Poveda" as one (`train_flagship.recordist`); val has one Poveda name, so
  the merge changes nothing here.
- Ranges: 2,000 recordist-bootstrap draws, 95% percentile range, one set of draws per population, so every
  difference in a table is paired. Every result is computed with and without Poveda.
- Per species: a point only, unless the species has at least 5 val recordings and 2 recordists; then a range from
  draws over that species' own recordists. Per-species MAE is the plain mean over the species' recordings.
- Per-species within-species slope (prediction on truth, both centred on the species' val means): only species
  with at least 8 val recordings, 3 recordists and a val temperature range (max minus min) of at least 2 °C.
- Coverage: for each val recording, its species' fold-1 train temperatures give outings (recordist plus date),
  recordings, spread (90th minus 10th percentile, linear interpolation), whether y lies inside the 10th to 90th
  percentile and how far outside. Measure: |model − y| − |B1 − y|, recordist-balanced. Named contrast: outside
  minus inside. Tertiles of train spread and of train outings are cut over val species, so a species stays whole.
- A finding needs all four: a named contrast; range excludes zero; same sign without Poveda; same sign for the
  second seed (T0). Anything else is description. No single species is ever a finding.

## Overall (description)

| All val | B1 | v3_s0 | v3_s0, true species | T0 |
|---|---|---|---|---|
| Recordist-balanced MAE | 3.41 [2.77, 4.14] | 3.06 [2.50, 3.71] | 3.18 [2.67, 3.75] | 3.26 [2.66, 3.95] |
| Pooled MAE | 3.73 [3.06, 4.36] | 3.38 [2.95, 3.59] | 3.22 [2.94, 3.56] | 3.63 [3.18, 4.00] |
| Within-species slope | 0 | 0.23 [0.11, 0.29] | 0.24 [0.10, 0.33] | 0.19 [0.07, 0.27] |
| Without Poveda: within-species slope | 0 | 0.20 [0.09, 0.29] | 0.19 [0.07, 0.33] | 0.15 [0.04, 0.30] |

Model minus B1, recordist-balanced: v3_s0 −0.35 [−0.90, +0.19], T0 −0.15 [−0.73, +0.40] (the same to 0.01
without Poveda). The slope is above zero for both seeds and without Poveda, but it is not a named contrast, so it
stays description.

## D. Per species (description)

30 species have a range. v3_s0 beats B1 with a range below zero in 7 and is worse with a range above zero in 1; T0
in 6 and 5. The sign of model minus B1 agrees across seeds in 27 of 30. Without Poveda: 21 species with a range;
v3_s0 6 better, 0 worse; T0 4 better, 1 worse; signs agree in 15 of 21.

Most and least gain over B1 (v3_s0 order, all val; °C). With 2 to 4 recordists a percentile range is coarse and
can sit beside its own point (Svercus palmetorum), so those rows are rough:

| Species | n | Recordists | Poveda share | B1 MAE | v3_s0 MAE | v3_s0 − B1 | T0 − B1 |
|---|---|---|---|---|---|---|---|
| Decticus albifrons | 10 | 4 | 0.50 | 4.20 | 1.98 | −2.22 [−3.84, −1.14] | −1.58 [−3.87, −0.29] |
| Oecanthus dulcisonans | 20 | 3 | 0.55 | 3.49 | 1.60 | −1.88 [−2.10, −1.32] | −1.26 [−1.69, −0.50] |
| Platycleis intermedia | 34 | 4 | 0.68 | 4.58 | 2.97 | −1.62 [−3.47, −1.30] | −1.95 [−3.90, −1.48] |
| Gryllus bimaculatus | 30 | 6 | 0.73 | 4.03 | 2.42 | −1.61 [−4.16, −0.92] | −1.29 [−3.11, −0.25] |
| Svercus palmetorum | 27 | 2 | 0.85 | 4.49 | 3.09 | −1.40 [−1.85, +1.16] | −1.30 [−1.67, +0.84] |
| Chorthippus vagans | 25 | 3 | 0.92 | 2.10 | 3.58 | +1.48 [+1.10, +1.91] | +1.21 [+0.56, +1.25] |
| Chorthippus apicalis | 15 | 2 | 0.93 | 3.56 | 5.14 | +1.59 [−0.61, +1.75] | +1.85 [−0.16, +2.00] |
| Gryllus campestris | 21 | 8 | 0.33 | 1.73 | 3.67 | +1.93 [−0.01, +2.93] | +1.86 [+0.10, +2.78] |
| Bicolorana bicolor | 9 | 3 | 0.00 | 2.95 | 5.09 | +2.14 [−0.36, +3.00] | +1.42 [−0.45, +2.87] |
| Conocephalus fuscus | 11 | 4 | 0.64 | 4.99 | 7.75 | +2.76 [−2.49, +4.11] | +2.39 [−3.34, +3.66] |

Within-species slopes, eligible species (19 of 91; without Poveda 11 of 76):

| Species | n | Recordists | Val range °C | v3_s0 | T0 |
|---|---|---|---|---|---|
| Oecanthus pellucens | 37 | 11 | 21.0 | +0.68 [+0.51, +1.28] | +0.66 [+0.43, +1.22] |
| Oecanthus dulcisonans | 20 | 3 | 11.0 | +0.65 [−1.42, +0.74] | +0.59 [−0.90, +0.64] |
| Platycleis sabulosa | 23 | 3 | 10.0 | +0.45 [−2.85, +0.47] | +0.40 [−1.50, +0.41] |
| Chorthippus vagans | 25 | 3 | 4.0 | +0.44 [+0.41, +0.48] | +0.01 [−0.17, +0.02] |
| Platycleis intermedia | 34 | 4 | 24.0 | +0.37 [−0.34, +0.39] | +0.41 [−1.55, +0.41] |
| Decticus albifrons | 10 | 4 | 8.0 | +0.35 [−0.36, +0.86] | +0.36 [−0.67, +1.52] |
| Tettigonia viridissima | 31 | 10 | 19.0 | +0.34 [+0.17, +0.51] | +0.23 [−0.03, +0.49] |
| Pteronemobius heydenii | 13 | 4 | 17.0 | +0.31 [−1.19, +1.92] | +0.32 [−3.00, +1.62] |
| Ruspolia nitidula | 12 | 7 | 9.0 | +0.30 [−0.13, +0.49] | +0.41 [+0.10, +0.87] |
| Gryllus bimaculatus | 30 | 6 | 14.3 | +0.30 [−0.17, +0.66] | +0.33 [−0.17, +0.62] |
| Pseudochorthippus parallelus | 14 | 7 | 20.0 | +0.25 [−0.08, +1.40] | +0.49 [+0.16, +1.62] |
| Phaneroptera nana | 12 | 6 | 17.0 | +0.23 [−0.17, +0.46] | +0.25 [−0.41, +0.54] |
| Platycleis albopunctata | 11 | 4 | 19.0 | +0.11 [−0.88, +0.76] | +0.22 [−1.01, +0.97] |
| Eumodicogryllus bordigalensis | 23 | 7 | 13.0 | −0.07 [−0.49, +0.61] | −0.19 [−0.38, +0.59] |
| Chorthippus dorsatus | 22 | 4 | 18.0 | −0.10 [−0.24, +0.15] | −0.09 [−0.38, +0.02] |
| Gryllus campestris | 21 | 8 | 11.0 | −0.17 [−0.85, +0.48] | −0.21 [−1.02, +0.34] |
| Chorthippus biguttulus | 23 | 3 | 14.0 | −0.24 [−0.27, +2.10] | −0.21 [−0.26, +2.13] |
| Bicolorana bicolor | 9 | 3 | 14.0 | −0.27 [−0.92, −0.23] | −0.01 [−0.68, +0.17] |
| Conocephalus fuscus | 11 | 4 | 14.0 | −0.27 [−1.99, +2.50] | −0.21 [−1.64, +3.92] |

Slope sign agrees across the two seeds in 19 of 19 eligible species (13 positive in both); without Poveda 11 of 11
(8 positive). Ranges above zero: v3_s0 3, T0 3 (without Poveda 2 and 3); below zero: v3_s0 1, T0 0. The seeds
share their train data, so agreement shows the pattern is stable across seeds, not that each slope is real.

## E. Error against train coverage

584 val recordings lie inside their species' train 10th to 90th percentile (52 recordists) and 210 outside (22
recordists): 120 by up to 2 °C, 51 by 2 to 4 °C, 39 by more. Without Poveda: 250 inside, 101 outside.

The planned measure turns negative outside the interval for any prediction that is not exactly B1, even one
unrelated to y: inside, B1's error is small and any spread adds error; outside, it is large and a spread prediction
loses little or gains. So each contrast is shown beside the same measure for the model's own val predictions dealt
out at random inside each species (the exact mean over within-species shuffles), and the excess over that. This
reference was added after the rules were set, so the planned contrast keeps its label.

| Recordist-balanced, °C | v3_s0 | T0 | v3_s0, true species |
|---|---|---|---|
| Inside | +0.09 [−0.46, +0.67] | +0.25 [−0.30, +0.81] | +0.35 [−0.11, +0.79] |
| Outside | −2.30 [−3.09, −1.54] | −2.05 [−3.15, −0.93] | −2.35 [−3.26, −1.49] |
| **Outside minus inside (named)** | −2.38 [−3.35, −1.48] | −2.30 [−3.60, −1.05] | −2.70 [−3.65, −1.82] |
| Same, shuffled inside species | −1.72 [−2.58, −0.88] | −1.73 [−2.67, −0.81] | −1.56 [−2.30, −0.83] |
| **Excess over the shuffle** | −0.67 [−1.53, +0.19] | −0.57 [−1.55, +0.40] | −1.14 [−2.10, −0.28] |
| Without Poveda: outside minus inside | −2.38 [−3.33, −1.40] | −2.29 [−3.60, −0.95] | −2.75 [−3.79, −1.73] |
| Without Poveda: excess over the shuffle | −0.66 [−1.49, +0.23] | −0.74 [−1.72, +0.20] | −1.03 [−1.91, −0.12] |

- **Outside minus inside: finding** by the rule (range excludes zero, same sign without Poveda and for T0). About
  three quarters of it (−1.72 of −2.38 for v3_s0) also appears for shuffled predictions, so on its own it does not
  show that the network follows temperatures beyond its train range.
- **Excess over the shuffle: description** (range spans zero for v3_s0; same sign without Poveda and for T0). With
  the true species fed in the range excludes zero, but that is not the named network.
- Excess by distance outside, v3_s0 (T0): up to 2 °C −1.32 [−2.23, −0.43] (−0.74 [−1.78, +0.27]); 2 to 4 °C
  −0.71 [−2.58, +0.68] (−0.65); over 4 °C −0.11 [−1.00, +0.86] (−0.71 [−1.67, +0.11]). Description.
- Model minus B1 by train outings tertile (cuts at 13 and 28 outings), v3_s0: +0.0 [−1.6, +1.9], −0.3 [−1.0,
  +0.3], −0.5 [−1.2, +0.1]; T0: +0.7, −0.1, −0.3. Description.

Within-species slope by tertile of train spread (cuts at 10.0 and 12.5 °C). The slope is near zero for the
narrowest spread in both seeds; the wide minus narrow range spans zero (description).

| | Narrow | Middle | Wide | Wide minus narrow |
|---|---|---|---|---|
| v3_s0 | +0.08 [−0.02, +0.33] | +0.31 [+0.10, +0.45] | +0.21 [+0.09, +0.34] | +0.13 [−0.15, +0.31] |
| T0 | +0.05 [−0.12, +0.29] | +0.28 [+0.06, +0.42] | +0.18 [+0.07, +0.32] | +0.13 [−0.13, +0.36] |
| v3_s0 without Poveda | +0.04 [−0.07, +0.36] | +0.30 [+0.02, +0.58] | +0.24 [+0.03, +0.33] | +0.20 [−0.24, +0.34] |

## How much of the prediction is the species mean (description)

Each prediction against the train mean of the species the network names (with the true species fed in, against
the true species' train mean, which is B1):

| All val | v3_s0 | T0 | v3_s0, true species |
|---|---|---|---|
| Share of prediction variance (r²) | 0.23 [0.10, 0.31] | 0.26 [0.16, 0.34] | 0.47 [0.19, 0.58] |
| Prediction change per degree of species mean | 0.44 [0.35, 0.68] | 0.47 [0.41, 0.68] | 0.71 [0.59, 1.02] |
| SD of prediction, °C | 3.07 | 3.16 | 3.82 |
| SD of prediction around the species mean, °C | 3.29 | 3.26 | 2.98 |
| Without Poveda: r² | 0.21 [0.07, 0.36] | 0.25 [0.13, 0.37] | 0.30 [0.15, 0.52] |

The networks name the species correctly in 55% of val recordings. With their own naming, about a quarter of the
prediction variance follows the named species' train mean, and the prediction moves less than half a degree per
degree of that mean; with the true species fed in, about half and 0.7. For reference, the truth's SD around B1 is
4.65 °C.
