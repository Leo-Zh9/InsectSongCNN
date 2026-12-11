# Split networks: would naming or temperature do better with its own network?

**Question.** Should species naming and temperature each get their own network instead of sharing one (v3)?

**Answer.** Sharing helps temperature and hurts naming. A naming-only network names 65.2% of fold-1 val recordings
(v3: 54.7%). Temperature is best from the shared network v3 (3.38 °C pooled, 3.06 °C recordist-balanced).

## Why it was asked

v3's fold-1 val naming peaked at 57.8% in the naming stage and slid to about 51% once temperature training began
(per-pass evaluations in v3's `history.jsonl`, never used for choices). The earlier test runs ctrl_s0 and warm_s0
drop 8 to 10 points at the same switch. Three things change at that moment: the temperature loss switches on (the
two jobs may pull the shared weights apart), draws switch from species-balanced to recording-uniform (rare species
seen less often), and the learning rate restarts at its peak (learned features disturbed).

## What was run

All runs: fold-1, seed 0, v3's cache, sampler, 4/4/10 schedule and restarts, lengths fixed in advance.

- **`naming_s0`:** v3's trainer with the temperature loss off in every stage (`--task naming`). Only the loss
  differs from v3, so a naming gain isolates the first row above.
- **`frozen_s0`** (the frozen listener): the naming network frozen (eval mode, the scorer's BatchNorm); only a
  temperature readout is fitted on its train features: 16 readings, species bases and slopes, 3,000 Adam steps at
  0.01, v3's true-species loss (`model/frozen_head.py`).
- **`temp_s0`:** a second network with the naming loss off (`--task temperature`), combined at scoring with
  `naming_s0`'s species probabilities.

Scoring: one paired evaluation of fold-1 val (794 recordings, 59 recordists), final pass, recordist bootstrap
(`model/score_split.py`). The locked test set and ECO-test are untouched. Margins fixed before results: a naming
gain needs top-1 up at least 2 points with a range excluding zero; a temperature gain needs the recordist-balanced
error (primary) down at least 0.10 °C with a range excluding zero. Fixed outcomes: naming-only ahead means the
temperature task hurts naming and a split design is a candidate, a tie points to the draw switch and restart; the
frozen listener ahead on temperature means a light split, a tie or loss means running `temp_s0`.

**Reproduction.** `naming_s0`'s 4 naming passes run v3's computation, so its stage-1 history had to match v3's
within 1 point per pass. Stage 1 pass 0 misses: val naming 37.7% against 35.6%, train loss 3.7018 against 3.6961.
v3's trainer (e682f41) and the current one give identical losses to 15 digits on 3 batches, yet the current trainer
run twice differs from itself as much as from the old one (max relative weight difference 0.20 against 0.05). The
cause is run-to-run floating-point non-determinism, not code drift, and the 2-point margin stands. One seed per
variant says nothing about seed-to-seed spread.

## Results

### Naming: the temperature task costs naming (margin met)

| | v3 | naming-only | difference [95% range] |
|---|---|---|---|
| Top-1 | 54.7% | **65.2%** | +10.6 [+4.8, +12.4] |
| Species-balanced top-1 | 44.4% | 55.7% | +11.3 [+4.3, +15.7] |
| Recordist-balanced top-1 | 55.2% | 67.9% | +12.7 [+2.4, +23.8] |
| Top-5 | 78.6% | 83.5% | +4.9 [0.0, +6.3] |

Per pass, the two runs match within noise through the naming stage and split as soon as v3 starts temperature
training (v3 falls to about 52%, naming-only rises to about 65%).

### Temperature: the frozen listener is worse

| Error, °C | v3 | frozen listener | difference [95% range] |
|---|---|---|---|
| Recordist-balanced (primary) | 3.06 | 4.17 | +1.11 [+0.49, +1.85] |
| Pooled | 3.38 | 3.96 | +0.58 [+0.43, +1.05] |
| Pooled, true species fed in | 3.22 | 5.85 | +2.63 [+1.92, +3.07] |
| Within-species slope | 0.23 | 0.22 | -0.01 [-0.21, +0.05] |

The readout fits the train recordings to 1.25 °C but loses to the species-mean baseline on val (3.73). The naming
network fits its own train recordings far better than new ones (train naming 99.7%), so a readout fitted on its
train features learns those recordings, not temperature. With the true species it is worse still, because each
species' fitted slope applies at full strength. A frozen readout fitted on held-out recordings was not tested.

### Temperature: the dedicated network is worse

"naming+temp" is naming-only's species probabilities with `temp_s0`'s readout (`scores_with_temp.json`).

| Error, °C | v3 | naming+temp | temp, true species | v3, true species |
|---|---|---|---|---|
| Recordist-balanced (primary) | **3.06** | 3.40 | 3.32 | 3.18 |
| Pooled | 3.38 | 3.61 | 3.49 | 3.22 |
| Species-balanced | 3.60 | 3.70 | 3.79 | 3.48 |
| Within-species slope | 0.23 | 0.20 | 0.19 | 0.25 |

| Difference [95% range] | Recordist-balanced | Pooled |
|---|---|---|
| naming+temp minus v3 | +0.35 [-0.02, +0.78] | +0.23 [+0.09, +0.64] worse |
| temp minus v3, both with true species | +0.14 [-0.18, +0.45] | +0.28 [+0.11, +0.69] worse |

The temperature-only network does not overfit more: it fits its own train recordings worse than v3 (train error
with the true species 1.29 °C against 0.88) and misses new ones more often too. Naming gives the shared features
structure that temperature then uses; without it the features are weaker, not just looser.

### Checkpoint combinations (inference only)

"X+Y" feeds X's species probabilities into Y's own temperature reader (Y's features, readings and slopes), one
paired evaluation of fold-1 val (`scores_combos.json`, `logs/4_combos.log`). The ECOSoundSet run loads as
`model/score_eco.py` loads it (`score_split.load_run`). Every run first reproduced its earlier score: v3 54.7% /
3.38 °C, naming-only 65.2%, ECOSoundSet 57.2% / 3.42 °C. Same 0.10 °C margin.

| Error, °C | Recordist-balanced (primary) | Pooled | Species-balanced |
|---|---|---|---|
| v3 (baseline) | **3.06** | 3.38 | 3.60 |
| naming-only + v3 reader | 3.37 | 3.41 | 3.53 |
| ECOSoundSet + v3 reader | 3.06 | 3.43 | 3.60 |
| naming-only + ECOSoundSet reader | 3.33 | 3.39 | 3.43 |
| true species + v3 reader (reference) | 3.18 | 3.22 | 3.48 |
| species average of train (reference) | 3.41 | 3.73 | 3.73 |

| Difference [95% range] | Recordist-balanced | Pooled |
|---|---|---|
| naming-only + v3 reader minus v3 | +0.31 [+0.01, +0.67] worse | +0.02 [-0.07, +0.36] |
| ECOSoundSet + v3 reader minus v3 | -0.00 [-0.14, +0.16] | +0.05 [-0.04, +0.08] |
| naming-only + ECOSoundSet reader minus v3 | +0.27 [-0.13, +0.72] | +0.00 [-0.11, +0.34] |
| ECOSoundSet reader minus v3 reader, both fed naming-only | -0.04 [-0.25, +0.17] | -0.02 [-0.15, +0.09] |

- Better species guesses do not make v3 a better thermometer. Naming-only names 10.6 points more recordings
  correctly, yet in v3's reader the pooled error does not move and the recordist-balanced error gets worse. Even
  true labels lower the pooled error by only 0.17 °C and not the recordist-balanced one. A candidate reason: v3's
  reader is tuned to its own probability distribution. A reader trained on the new probabilities was not tested,
  so this does not show that naming accuracy cannot limit temperature.
- ECOSoundSet did not improve the temperature features: its reader and v3's give the same error with the same
  species guesses.
- Expected calibration error at the top choice: 0.051 (v3), 0.060 (naming-only), 0.055 (ECOSoundSet).

## What it means

The interference runs one way. Temperature training hurts naming (+10.6 points top-1 without it). Naming training
helps temperature: a temperature-only network is worse (pooled +0.23 to +0.28 °C, ranges exclude zero) and a
frozen naming network worse still (+1.11 °C recordist-balanced). Neither fully shared nor fully independent wins
both jobs; the best measured system takes species from naming-only and temperature from v3. A species specialist's
probabilities should not be swapped into an existing temperature reader: the temperature side keeps its own, or
is trained with the ones it will receive.

What followed:
- **Naming:** naming-only training on v3's data plus ECOSoundSet. Two gains are on record: +10.6 points on fold-1
  val from separation, and +9.2 points on ECO-test from adding ECOSoundSet to a fine-tune of v3 (+1.5, range -1.3
  to +6.0, on fold-1 val). The combined run, `experiments/species_specialist/`, scores 70.4% on fold-1 val (+5.2
  over naming-only) with more steps per pass and a combined prior. Its recipe on expanded data is xd_N1
  (`experiments/expand_data/`).
- **Temperature:** v3-style shared training, naming as a helper task.
- **Not tested:** a partly shared network (shared early layers, separate later ones), a frozen readout fitted on
  held-out recordings, and the draw switch and restart on their own.

## Files

- `scores.json`, `scores_with_temp.json`, `scores_combos.json`: the paired evaluations.
- `logs/`: run settings and per-pass histories (`1_naming_history.jsonl`, `4_temp_history.jsonl`), the frozen
  fit (`2_frozen_fit.json`) and the combination log (`4_combos.log`).
