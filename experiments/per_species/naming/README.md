# Per-species naming: where the species networks miss, from existing networks

Question: where do the species networks go wrong on new recordists? Short answer: the species network names nearly every recording in
its train subsample but far fewer in val, so its val errors come from new recordists, not from species it cannot fit.
Val accuracy rises with the number of train recordings behind a species, and confidence is moderately well
calibrated.

No training. Description of development data: nothing here selects a model, pass, threshold or sampling setting.
Code: `model/per_species_naming.py` (tests: `tests/test_per_species_naming.py`). Numbers: `results.json`; full
tables: `logs/tables.md`; run logs: `logs/`.

## Questions

- A. Per species, how well does each network name fold-1 val, and does the species network fit that species'
  own train recordings (so it misses only new recordists) or miss it on train too?
- B. Does val naming rise with the number of train recordings and train recordists behind a species?
- C. Which species are confused with which, and do errors stay inside the genus?
- F. Does confidence track accuracy?

## Populations and networks

- Fold-1 val: 794 recordings, 59 recordists, 91 species. Also evaluated without Poveda (val's largest recordist).
- Second population, for naming_s0 and v3_s0 only: ECO-train, the 2,887 recordings (89 species, 34 recordists)
  whose species the networks name and that have 2 or more ECO-train recordists, as the feature probes used. Their
  logits are the ones saved by the diagnostics (`data/.cache/diag/*_eco.npz`, prior included). Neither network
  trained on ECO-train. species_s0 trained on it, so it has no second population here.
- ECO rows are used only where `eco_part == train`; ECO-test and the locked test set are never used.
- Networks: species_s0 (the species network), naming_s0 and v3_s0 beside it, each loaded as `model.score_split`
  loads it and run on CPU with `score_flagship.predict`. Predictions are saved in
  `data/.cache/analysis/naming/` (git-ignored) in the pass-file format.
- Train side: a capped fold-1 train subsample, up to 10 recordings per species, round-robin across recordists
  (seeded), every song window scored in eval mode exactly as the scorer scores val; every train recording of a
  species under 90% train top-1 in the subsample is then scored as well. species_s0's ECO-train part is not scored.

## Rules (fixed before the analysis)

- A recordist is a person; every name holding "Poveda" counts as one.
- Ranges: 95%, from 2,000 recordist-bootstrap draws (seed 0), one set of draws for every column of a population,
  so differences are paired. The ECO-train population has its own draws over its own recordists.
- Per species: a value with a range only with at least 5 val recordings and at least 2 recordists; one recordist
  gives a point only, flagged; under 5 recordings gives no per-species value (the species still counts in bins).
- Every relationship is computed on all val and on val without Poveda.
- A result is a **finding** only if all four hold: it is a contrast named in the plan; its range excludes zero;
  it has the same sign without Poveda; it has the same sign in the second population where one exists. Anything
  else is **description**. No single species is ever a finding.
- Named contrasts: A, the share of val errors in species the network misses on train too; B, top bin minus bottom
  bin of recordist-balanced top-1 (train recordists 8+ minus 1; train recordings 100+ minus under 20).
  C and F are description only.
- Train counts: species_s0 by fold-1 train plus ECO-train (its training data); naming_s0 and v3_s0 by fold-1
  train. Bins: train recordists 1, 2, 3-4, 5-7, 8+; train recordings under 20, 20-49, 50-99, 100+.
- Top-1 is the argmax of logits plus log prior, as the scorer ranks. Confidence is the top softmax probability of
  the recording's mean logits plus prior. ECE uses the scorer's 15 equal-width bins; the reliability table uses
  10 equal-width bins, each bin under 20 recordings merged into the next one up.

## Where the plan was adjusted, before the analysis

- The bin rule "no single species is ever a finding" is applied to bin contrasts too: when either end bin holds
  one species, the contrast is description. In val, the fold-1 "8+ train recordists" bin is Tettigonia viridissima
  alone (31 recordings).
- A's named contrast is a share (val errors in species missed on train too), so there is no zero for its range to
  exclude; it is reported as description.
- species_s0 has no second population (it trained on ECO-train), so its B contrasts can meet at most three of the
  four conditions; where those three hold it is marked "finding, no second population".
- Val without Poveda is 351 recordings (Poveda holds 443 of the 794 scored); 460 is her share of the 856 rows before
  the song-window filter.

## Results

Reproduction (gate, within 0.1 point): top-1 70.4 / 65.2 / 54.7 and species-balanced top-1 60.7 / 55.7 / 44.4 for
species_s0 / naming_s0 / v3_s0, as in `experiments/species_specialist`. ECO-train top-1 54.0 (naming_s0) and 47.8
(v3_s0) match the feature probes' own-classifier anchors, so the saved ECO logits include the prior.
Full tables: `logs/tables.md`. Ranges are 95% recordist-bootstrap ranges, in points.

### A. Per species and the train-side gap (description)

- Train side, eval mode: species_s0 names 99.9% of its 1,890-recording train subsample (203 species, up to 10 each);
  no species is under 90%. v3_s0 names 96.0%; 22 species are under 90% in the subsample and 17 stay under after
  all their train recordings are scored (2,088 in all).
- So species_s0's val errors are all in species it fits on train: it fits its train recordists far better than new
  ones (overfitting, or no transfer to new recordists). For v3_s0, the 17 species it misses on train too hold 3.9%
  [1.5, 6.1] of its val errors and 3.8% of val recordings.
- 43 of 91 val species have 5 or more val recordings; 30 of them have 2 or more recordists and carry a range.
  48 of 91 val species have one val recordist.
- Weakest species_s0 species (val recordings, val recordists, top-1; train top-1 100% for every one):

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

- Per-species changes over the 43 species (description): naming_s0 against v3_s0 25 higher, 14 equal, 4 lower;
  species_s0 against naming_s0 21 higher, 13 equal, 9 lower.

### B. Recordist-balanced top-1 by train coverage

| network | contrast | all val | without Poveda | ECO-train | label |
|---|---|---|---|---|---|
| species_s0 | recordings 100+ minus <20 | +47.0 [+15.7, +77.5] | +51.3 [+16.4, +80.2] | none | finding, no second population |
| naming_s0 | recordings 100+ minus <20 | +38.7 [+11.0, +66.1] | +40.6 [+10.6, +67.6] | +39.4 [+21.7, +56.9] | **finding** |
| v3_s0 | recordings 100+ minus <20 | +31.3 [-0.8, +58.3] | +30.6 | +45.1 [+29.4, +60.6] | description (range includes zero) |
| species_s0 | recordists 8+ minus 1 | +6.8 [-20.6, +33.9] | +5.9 | none | description (range includes zero) |
| naming_s0 | recordists 8+ minus 1 | +53.8 [-3.5, +91.7] | +72.2 | +33.5 [+2.9, +67.3] | description (8+ is one species; range includes zero) |
| v3_s0 | recordists 8+ minus 1 | +71.9 [+40.0, +100.0] | +77.8 | +25.8 [+3.3, +52.8] | description (8+ is one species) |

- By train recordings, all val (<20, 20-49, 50-99, 100+): species_s0 32.1, 48.2, 57.5, 79.0; naming_s0 31.5, 55.7,
  77.4, 70.2; v3_s0 28.7, 42.0, 68.3, 60.1. Not monotone for naming_s0 and v3_s0 (50-99 above 100+).
- By train recordists, species_s0 (1, 2, 3-4, 5-7, 8+): 74.0 (5 species, 3 val recordists), 46.1, 15.8, 48.9, 80.8;
  the low bins rest on few val recordists. naming_s0 rises from 20.2 (1) to 74.4 (5-7).
- 2x2 at the median over val species (description, the two counts move together): naming_s0 31.4 with few
  recordists and few recordings, 74.7 few recordists and many recordings, 56.6 many recordists and few recordings,
  76.8 many of both; species_s0 24.4, 64.7, 83.2, 79.4 (its own medians: 6 recordists, 60 recordings).

### C. Confusion (description)

- species_s0: 235 val errors. Recordist-balanced top-1 70.5 [61.0, 80.1]; at genus level 76.4 [67.2, 85.4]; at
  family level 87.3 [79.8, 94.1]. 18.7% [12.1, 22.9] of errors stay in the true genus, 71.9% [61.6, 75.2] in the
  true family. naming_s0: 21.7% and 71.0%.
- 13 species_s0 pairs are confused in 3 or more val recordings; most come from one recordist. Largest:
  Eugryllodes escalerae as E. pipiens 10 (1 recordist), as Gryllus bimaculatus 6 and G. campestris 6 (1);
  E. pipiens as Oecanthus pellucens 6 (1); Gryllus bimaculatus as G. campestris 6 (2 recordists). naming_s0 has 23
  such pairs.

### F. Confidence against accuracy (description)

| network | ECE (15 bins) | mean confidence | top-1 | recordist top-1, most confident 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| species_s0 | 6.3 [4.9, 15.0] | 64.8 | 70.4 | 90.9 [77.1, 97.8] | 82.5 [73.3, 91.1] | 70.5 [61.0, 80.1] |
| naming_s0 | 6.0 [3.9, 14.8] | 59.5 | 65.2 | 89.0 [79.6, 97.2] | 79.5 [70.5, 90.5] | 67.9 [58.2, 78.1] |
| v3_s0 | 5.1 [4.7, 12.3] | 53.9 | 54.7 | 83.0 [71.9, 93.4] | 67.9 [55.5, 80.8] | 55.2 [44.3, 66.5] |

- Paired ECE differences: species_s0 minus naming_s0 +0.3 [-2.4, +3.3]; species_s0 minus v3_s0 +1.2 [-2.8, +5.7].
- species_s0 is underconfident below 0.7 confidence (top-1 8 to 14 points above mean confidence in every bin
  there) and close above it; naming_s0 is 6 to 18 points above below 0.6. v3_s0's bins scatter on both sides of
  the diagonal (-10 to +11).
- ECE ranges lean high: resampled recordists thin out the bins, which adds error, so a point value can sit at the
  low end of its range. Compare the paired differences rather than the levels.
- Without Poveda: ECE 9.0 / 6.9 / 5.5; top-1 at 50% coverage 87.3 / 89.6 / 84.9.

## Reproduce

    nice -n 10 uv run --offline python -m model.per_species_naming predict --device cpu
    nice -n 10 uv run --offline python -m model.per_species_naming train-side --device cpu
    uv run --offline python -m model.per_species_naming read
