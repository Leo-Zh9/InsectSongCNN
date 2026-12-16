# Per-species naming: where the species networks miss, from existing networks

Where do the species networks go wrong on new recordists? The species network names nearly every recording in its
train subsample but far fewer in val, so its val errors come from new recordists, not from species it cannot fit.
Val top-1 rises with the number of train recordings behind a species (a finding for naming_s0), and confidence
is moderately well calibrated. No training; nothing here selects a network, pass, threshold or sampling setting.

- Questions: **A**, per species, how well does each network name fold-1 val, and does the species network fit
  that species' own train recordings? **B**, does val naming rise with the train recordings and recordists behind
  a species? **C**, which species does each network confuse with which, and do errors stay inside the genus? **F**, does
  confidence track top-1?
- Code: `model/per_species_naming.py` (tests: `tests/test_per_species_naming.py`). Numbers: `results.json`. Full
  tables: `logs/tables.md`. Run logs: `logs/`.

## Populations and networks

- **Fold-1 val:** 794 recordings, 59 recordists, 91 species; also read without Poveda (val's largest recordist).
  Val without Poveda is 351 recordings: Poveda holds 443 of the 794 scored, and 460 of the 856 rows before the
  song-window filter.
- **ECO-train** (second population, naming_s0 and v3_s0 only): the 2,887 recordings (89 species, 34 recordists)
  whose species the networks name and that have 2 or more ECO-train recordists, as the feature probes use, with
  the logits the diagnostics save (`data/.cache/diag/*_eco.npz`, prior included). Neither network trains on it;
  species_s0 does, so it has no second population. Use neither ECO-test nor the locked test set.
- **Networks:** species_s0 (the species network), naming_s0 and v3_s0, each loaded as `model.score_split` loads it
  and run on CPU with `score_flagship.predict`. Predictions: `data/.cache/analysis/naming/` (git-ignored, pass-file
  format).
- **Train side:** a capped fold-1 train subsample, up to 10 recordings per species, round-robin across recordists
  (seeded), every song window scored in eval mode as the scorer scores val. Then score every train recording of a
  species under 90% train top-1 in the subsample too. Leave species_s0's ECO-train part unscored.

## Rules (fixed before the analysis)

- A recordist is a person; every name holding "Poveda" counts as one.
- Ranges: 95%, 2,000 recordist-bootstrap draws (seed 0), one set of draws for every column of a population, so
  the draws pair every difference. ECO-train has its own draws over its own recordists.
- Per species: a range only with at least 5 val recordings and 2 recordists; one recordist gives a flagged point;
  under 5 recordings gives no per-species value (the species still counts in bins). Compute every relationship
  on all val and without Poveda.
- A **finding** needs all four: a contrast named in the plan, a range excluding zero, the same sign without
  Poveda, and the same sign in the second population where one exists. Anything else is description; no single
  species is ever a finding.
- Named contrasts: A, the share of val errors in species the network misses on train too; B, top bin minus bottom
  bin of recordist-balanced top-1 (train recordists 8+ minus 1; train recordings 100+ minus under 20). C and F are
  description only.
- Train counts: species_s0 by fold-1 train plus ECO-train (its training data); naming_s0 and v3_s0 by fold-1 train.
  Bins: train recordists 1, 2, 3-4, 5-7, 8+; train recordings under 20, 20-49, 50-99, 100+.
- Top-1 is the argmax of logits plus log prior, as the scorer ranks. Confidence is the top softmax probability of
  the recording's mean logits plus prior. ECE uses the scorer's 15 equal-width bins; the reliability table uses 10,
  each bin under 20 recordings merged into the next one up.
- **Adjusted before the analysis:** a bin contrast whose end bin holds one species is description (the fold-1
  "8+ train recordists" bin in val is Tettigonia viridissima alone, 31 recordings). A's contrast is a share with no
  zero to exclude, so it is description. species_s0's B contrasts can meet at most three conditions; where those
  hold they read "finding, no second population".

## Results

Reproduction gate (within 0.1 point): top-1 70.4 / 65.2 / 54.7 and species-balanced top-1 60.7 / 55.7 / 44.4 for
species_s0 / naming_s0 / v3_s0, as in `experiments/species_specialist`. ECO-train top-1 54.0 (naming_s0) and 47.8
(v3_s0) match the feature probes' own-classifier anchors, so the saved ECO logits include the prior. Ranges are 95%
recordist-bootstrap ranges, in points.

### A. Per species and the train-side gap (description)

- **species_s0 fits its train recordists.** It names 99.9% of its 1,890-recording train subsample (203 species, up
  to 10 each) with no species under 90%, so all its val errors are in species it fits on train: it fits its train
  recordists far better than new ones (overfitting, or no transfer to new recordists).
- **v3_s0** names 96.0%; 22 species are under 90% in the subsample and 17 stay under once scoring covers all their
  train recordings (2,088 in all). Those 17 hold 3.9% [1.5, 6.1] of its val errors and 3.8% of val recordings.
- 43 of 91 val species have 5 or more val recordings, 30 of them with 2 or more recordists and a range. 48 of 91
  have one val recordist.
- Per-species changes over the 43 species: naming_s0 against v3_s0 25 higher, 14 equal, 4 lower; species_s0
  against naming_s0 21 higher, 13 equal, 9 lower.

Weakest species_s0 species (train top-1 100% for every one):

| species | val n | recordists | top-1 [range] | naming_s0 | v3_s0 | train n / recordists (fold-1 + ECO) |
|---|---|---|---|---|---|---|
| Eugryllodes escalerae | 28 | 1 (flagged) | 0.0 | 0.0 | 14.3 | 30 / 2 |
| Acheta domesticus | 8 | 2 | 12.5 [0.0, 50.0] | 12.5 | 12.5 | 35 / 5 |
| Omocestus panteli | 6 | 1 (flagged) | 33.3 | 33.3 | 0.0 | 10 / 2 |
| Chorthippus brunneus | 7 | 6 | 42.9 [0.0, 75.0] | 57.1 | 42.9 | 136 / 10 |
| Eugryllodes pipiens | 18 | 2 | 50.0 [0.0, 52.9] | 66.7 | 33.3 | 75 / 3 |
| Tessellana tessellata | 10 | 2 | 50.0 [25.0, 66.7] | 30.0 | 10.0 | 59 / 6 |
| Gomphocerippus rufus | 6 | 2 | 50.0 [50.0, 50.0] | 0.0 | 0.0 | 34 / 6 |
| Chorthippus apicalis | 15 | 2 | 53.3 [0.0, 57.1] | 46.7 | 46.7 | 9 / 4 |
| Chorthippus dorsatus | 22 | 4 | 54.5 [50.0, 100.0] | 36.4 | 9.1 | 40 / 10 |
| Euchorthippus elegantulus | 29 | 2 | 55.2 [0.0, 57.1] | 41.4 | 13.8 | 63 / 7 |

### B. Recordist-balanced top-1 by train coverage

| network | contrast | all val | without Poveda | ECO-train | label |
|---|---|---|---|---|---|
| species_s0 | recordings 100+ minus <20 | +47.0 [+15.7, +77.5] | +51.3 [+16.4, +80.2] | none | finding, no second population |
| naming_s0 | recordings 100+ minus <20 | +38.7 [+11.0, +66.1] | +40.6 [+10.6, +67.6] | +39.4 [+21.7, +56.9] | **finding** |
| v3_s0 | recordings 100+ minus <20 | +31.3 [-0.8, +58.3] | +30.6 | +45.1 [+29.4, +60.6] | description (range includes zero) |
| species_s0 | recordists 8+ minus 1 | +6.8 [-20.6, +33.9] | +5.9 | none | description (range includes zero) |
| naming_s0 | recordists 8+ minus 1 | +53.8 [-3.5, +91.7] | +72.2 | +33.5 [+2.9, +67.3] | description (8+ is one species; range includes zero) |
| v3_s0 | recordists 8+ minus 1 | +71.9 [+40.0, +100.0] | +77.8 | +25.8 [+3.3, +52.8] | description (8+ is one species) |

- **By train recordings** (<20, 20-49, 50-99, 100+), all val: species_s0 32.1, 48.2, 57.5, 79.0; naming_s0 31.5,
  55.7, 77.4, 70.2; v3_s0 28.7, 42.0, 68.3, 60.1. Not monotone for naming_s0 and v3_s0 (50-99 above 100+).
- **By train recordists** (1, 2, 3-4, 5-7, 8+), species_s0: 74.0 (5 species, 3 val recordists), 46.1, 15.8, 48.9,
  80.8; the low bins rest on few val recordists. naming_s0 rises from 20.2 (1) to 74.4 (5-7).
- **2x2 at the median** (description; the two counts move together), in the order few recordists and few
  recordings, few and many, many and few, many of both: naming_s0 31.4, 74.7, 56.6, 76.8; species_s0 24.4, 64.7,
  83.2, 79.4 (its own medians: 6 recordists, 60 recordings). `experiments/diversity/README.md` separates the two.

### C. Confusion (description)

- species_s0 makes 235 val errors. Recordist-balanced top-1 is 70.5 [61.0, 80.1], at genus level 76.4 [67.2,
  85.4], at family level 87.3 [79.8, 94.1]. 18.7% [12.1, 22.9] of errors stay in the true genus and 71.9% [61.6,
  75.2] in the true family (naming_s0: 21.7% and 71.0%).
- species_s0 confuses 13 pairs in 3 or more val recordings (naming_s0: 23), most from one recordist. Largest:
  Eugryllodes escalerae as E. pipiens 10 (1 recordist), as Gryllus bimaculatus 6 and G. campestris 6 (1);
  E. pipiens as Oecanthus pellucens 6 (1); Gryllus bimaculatus as G. campestris 6 (2 recordists).

### F. Confidence against accuracy (description)

| network | ECE (15 bins) | mean confidence | top-1 | recordist top-1, most confident 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| species_s0 | 6.3 [4.9, 15.0] | 64.8 | 70.4 | 90.9 [77.1, 97.8] | 82.5 [73.3, 91.1] | 70.5 [61.0, 80.1] |
| naming_s0 | 6.0 [3.9, 14.8] | 59.5 | 65.2 | 89.0 [79.6, 97.2] | 79.5 [70.5, 90.5] | 67.9 [58.2, 78.1] |
| v3_s0 | 5.1 [4.7, 12.3] | 53.9 | 54.7 | 83.0 [71.9, 93.4] | 67.9 [55.5, 80.8] | 55.2 [44.3, 66.5] |

- Paired ECE differences: species_s0 minus naming_s0 +0.3 [-2.4, +3.3]; species_s0 minus v3_s0 +1.2 [-2.8, +5.7].
- species_s0 is underconfident below 0.7 confidence (top-1 8 to 14 points above mean confidence in every bin
  there) and close above it; below 0.6, naming_s0 is 6 to 18 points above mean confidence. v3_s0's bins scatter on both sides of
  the diagonal (-10 to +11).
- ECE ranges lean high: resampled recordists thin the bins, which adds error, so a point value can sit at the low
  end of its range. Compare paired differences rather than levels.
- Without Poveda: ECE 9.0 / 6.9 / 5.5; top-1 at 50% coverage 87.3 / 89.6 / 84.9.

## Reproduce

    nice -n 10 uv run --offline python -m model.per_species_naming predict --device cpu
    nice -n 10 uv run --offline python -m model.per_species_naming train-side --device cpu
    uv run --offline python -m model.per_species_naming read
