# Split networks: would naming or temperature do better with its own network?

This experiment asks whether the species-naming job and the temperature job should have separate networks
instead of sharing one (v3). The short answer is that sharing helps temperature but hurts naming. A
naming-only network names 65.2% of fold-1 val recordings correctly (v3: 54.7%), while temperature is best from
the shared network v3 (3.38 C pooled, 3.06 C recordist-balanced).

## Background

v3 is one network for both jobs. Its fold-1 val naming peaked at 57.8% during the naming stage, then slid to
about 51% once temperature training began (per-pass evaluations in v3's history.jsonl, never used for choices).
Three things change at that moment, so the slide alone does not say which one caused it:

| Change when stage 2 starts | Possible effect |
|---|---|
| temperature loss switched on | the two jobs pull the shared weights in different directions |
| draws switch from species-balanced to recording-uniform | rare species seen less often |
| learning rate restarts at its peak | learned features disturbed |

The two earlier test runs (ctrl_s0, warm_s0) drop 8 to 10 points exactly at that switch.

The aim is wider than "does temperature training hurt naming". It is whether either job would do better with
its own network. The plan was fixed before the runs.

## Runs

All runs are fold-1, seed 0, with the same cache, sampler, 4/4/10 schedule and restarts as v3. Lengths were
fixed in advance.

1. **`naming_s0`:** v3's trainer with the temperature loss off in every stage (`--task naming`). Only the loss
   differs from v3, so a naming gain isolates the first row of the table above.
2. **`frozen_s0`** (the "frozen listener"): the naming network is frozen (eval mode, the scorer's BatchNorm).
   Only the temperature readout is fitted on its features from the train recordings: 16 readings, species bases
   and slopes, 3,000 Adam steps at 0.01, v3's true-species loss (`model/frozen_head.py`).
3. **`temp_s0`** (optional, kept open whatever the first run shows): a second network with the naming loss off
   (`--task temperature`), combined at scoring with `naming_s0`'s species probabilities.

## Checks and margins (set before results)

- **Reproduction:** `naming_s0`'s 4 naming passes run the same computation as v3's (same code path, seed, draws,
  loss). Its 4 stage-1 history lines must match v3's (val naming within 1 point per pass). If not, the code has
  drifted and the run is stopped. This checks reproducibility only. It says nothing about seed-to-seed spread
  (one seed per variant).
- **Scoring:** one paired evaluation of fold-1 val (794 recordings, 59 recordists) for all runs together, final
  pass only, with a recordist bootstrap (`model/score_split.py`). The locked test set and ECO-test are
  untouched.
- **Naming margin:** a gain counts if top-1 rises by at least 2 points with a range excluding zero.
  Species-balanced and recordist-balanced top-1 are reported alongside.
- **Temperature margin:** a gain counts if the recordist-balanced error (primary) falls by at least 0.10 C with a
  range excluding zero. Pooled, true-species and predicted-species errors and the within-species slope are
  reported alongside.
- **Per-pass val curves** are kept for choosing training length later, not for this verdict.

## Decision tree (set before results)

- Naming-only beats v3: evidence the temperature task hurts naming, so a split design is a real candidate.
- Naming-only ties v3: interference not detected under this schedule, so next test the draw switch and the
  learning-rate restart.
- Frozen listener beats v3 on temperature: candidate for a light split (one trunk, frozen for temperature).
- Frozen listener ties or is worse: the naming features may drop what temperature needs, so run the dedicated
  temperature network (`temp_s0`).
- The design is chosen on measured generalisation across all of the above.

## Run notes

The reproduction check's 1-point rule assumed bit-exact training, and it is not met at stage 1 pass 0:
- val naming is 37.7% vs v3's 35.6%;
- train loss is 3.7018 vs 3.6961.

v3's trainer (e682f41) and the current one give identical losses to 15 digits on 3 batches. Yet the current
trainer run twice differs from itself as much as from the old one (max relative weight difference 0.20 vs 0.05).
The cause is run-to-run floating-point non-determinism, not code drift. The 2-point naming margin stands.

## Results

One paired evaluation of fold-1 val (794 recordings, 59 recordists), final pass.

### Naming: the temperature task was costing naming (pre-set margin met)

| | v3 | naming-only | difference [95% range] |
|---|---|---|---|
| Top-1 | 54.7% | **65.2%** | +10.6 [+4.8, +12.4] |
| Species-balanced top-1 | 44.4% | **55.7%** | +11.3 [+4.3, +15.7] |
| Recordist-balanced top-1 | 55.2% | **67.9%** | +12.7 [+2.4, +23.8] |
| Top-5 | 78.6% | 83.5% | +4.9 [0.0, +6.3] |

The steps, draws and learning-rate restarts are the same as v3's. Only the temperature loss was off. Per pass,
the two runs matched within noise through the naming stage, then split as soon as v3 started temperature
training (v3 fell to about 52%, naming-only rose to about 65%). There is one seed per variant.

### Temperature: the frozen listener is worse

| Error, °C (lower is better) | v3 | frozen listener | difference [95% range] |
|---|---|---|---|
| Recordist-balanced (primary) | **3.06** | 4.17 | +1.11 [+0.49, +1.85] |
| Pooled | **3.38** | 3.96 | +0.58 [+0.43, +1.05] |
| Pooled, true species fed in | **3.22** | 5.85 | +2.63 [+1.92, +3.07] |
| Within-species slope | 0.23 | 0.22 | -0.01 [-0.21, +0.05] |

The readout fitted the train recordings to 1.25 °C but did worse than the species-mean baseline on val (3.73).
The naming network fits its own train recordings far better than new ones (train naming 99.7%). So a readout
fitted on its train features learns those recordings, not temperature. With true species fed in it is worse
still, because each species' fitted slope is applied at full strength.

What the pre-set tree says:
- Naming improved, so negative transfer is real and a split design is a real candidate.
- The frozen listener is worse, so next comes the dedicated temperature network (`temp_s0`,
  `--task temperature`), combined at scoring with naming-only's species probabilities.
- Not concluded: a frozen readout fitted on held-out recordings (ones the network did not train on) was not
  tested.

### Temperature: the dedicated temperature network is worse (shared training helps temperature)

One paired evaluation with the temperature-only network (`temp_s0`) added. "naming+temp" means naming-only's
species probabilities with temp's readout (`scores_with_temp.json`).

| Error, °C (lower is better) | v3 | naming+temp | temp, true species | v3, true species |
|---|---|---|---|---|
| Recordist-balanced (primary) | **3.06** | 3.40 | 3.32 | 3.18 |
| Pooled | **3.38** | 3.61 | 3.49 | 3.22 |
| Species-balanced | 3.60 | 3.70 | 3.79 | **3.48** |
| Within-species slope | 0.23 | 0.20 | 0.19 | **0.25** |

| Difference [95% range] | Recordist-balanced | Pooled |
|---|---|---|
| naming+temp minus v3 | +0.35 [-0.02, +0.78] | +0.23 [+0.09, +0.64] worse |
| temp minus v3, both with true species | +0.14 [-0.18, +0.45] | +0.28 [+0.11, +0.69] worse |

The temperature-only network did not overfit more. It fits its own train recordings worse than v3 (final train
error with the true species 1.29 °C vs v3's 0.88) and gets new recordings wrong more often too. Learning to name
the species gives the shared features structure that temperature then uses. Without it, the network learns
weaker features for temperature, not just looser ones.

## Consolidated answer

The interference runs one way:
- **Naming is hurt by temperature training:** +10.6 points top-1 when the temperature loss is removed.
- **Temperature is helped by naming training:** a temperature-only network is worse (pooled +0.23 to +0.28 °C,
  ranges exclude zero), and a frozen naming network is worse still (+1.11 °C recordist-balanced).

So neither "fully shared" (v3) nor "fully independent" wins both jobs. The best measured system takes species
from a naming-only network (65.2%) and temperature from the shared network v3 (3.38 °C / 3.06 recordist-balanced).

What followed:
1. **Naming network:** naming-only training on v3's data plus ECOSoundSet. Two naming gains are on record:
   - +10.6 points on fold-1 val from separation;
   - +9.2 points on ECO-test from adding ECOSoundSet to a fine-tune of v3 (+1.5, range -1.3 to +6.0, on fold-1
     val).

   The combined run is `experiments/species_specialist/`: 70.4% on fold-1 val, +5.2 over naming-only, with more
   steps per pass and a combined prior bundled in. Its recipe on expanded data is xd_N1
   (`experiments/expand_data/`).
2. **Temperature:** v3-style shared training (naming as a helper task) stays.
3. **Not tested:** a partly shared network (shared early layers, separate later ones); a frozen readout fitted
   on held-out recordings; the draw switch and learning-rate restart on their own.

## Checkpoint combinations (inference only)

This section shows how the existing networks cooperate without changing a weight. It is one paired evaluation of
fold-1 val (`scores_combos.json`, `logs/4_combos.log`).

"X+Y" means the species probabilities of X fed into Y's own temperature reader (Y's features, readings and
slopes). The ECOSoundSet run is loaded as `model/score_eco.py` loads it (`score_split.load_run`).

Before evaluating, every run reproduced its earlier score: v3 54.7% / 3.38 C, naming-only 65.2%, ECOSoundSet
57.2% / 3.42 C. The pre-set margin is as before: a temperature gain counts if the recordist-balanced error falls
by at least 0.10 C with a range excluding zero.

| Error, C (lower is better) | Recordist-balanced (primary) | Pooled | Species-balanced |
|---|---|---|---|
| v3 (baseline) | **3.06** | 3.38 | 3.60 |
| naming-only + v3 reader | 3.37 | 3.41 | 3.53 |
| ECOSoundSet + v3 reader | **3.06** | 3.43 | 3.60 |
| naming-only + ECOSoundSet reader | 3.33 | 3.39 | 3.43 |
| true species + v3 reader (reference) | 3.18 | **3.22** | 3.48 |
| species average of train (reference) | 3.41 | 3.73 | 3.73 |

| Difference [95% range] | Recordist-balanced | Pooled |
|---|---|---|
| naming-only + v3 reader minus v3 | +0.31 [+0.01, +0.67] worse | +0.02 [-0.07, +0.36] |
| ECOSoundSet + v3 reader minus v3 | -0.00 [-0.14, +0.16] | +0.05 [-0.04, +0.08] |
| naming-only + ECOSoundSet reader minus v3 | +0.27 [-0.13, +0.72] | +0.00 [-0.11, +0.34] |
| ECOSoundSet reader minus v3 reader, both fed naming-only | -0.04 [-0.25, +0.17] | -0.02 [-0.15, +0.09] |

What it says:
- **Better species guesses do not make v3 a better thermometer.** Naming-only names 10.6 points more recordings
  correctly. Yet fed into v3's reader, the pooled error does not move and the recordist-balanced error gets
  worse. Even perfect species (true labels) lower the pooled error by only 0.17 C and not the
  recordist-balanced one. A candidate reason is that v3's reader is tuned to its own probability distribution.
  What was shown: better species probabilities fed into v3's existing reader did not help (+0.31 C [+0.01,
  +0.67] recordist-balanced). A reader trained on those probabilities was not tested, so this does not show that
  naming accuracy cannot limit temperature.
- **ECOSoundSet did not improve the temperature features.** Its reader and v3's give the same error with the
  same species guesses.
- **Design consequence:** a separate species specialist gives better species names, but its probabilities
  should not simply be swapped into an existing temperature reader. The temperature side keeps its own species
  probabilities (or is trained with the ones it will receive).
- **Calibration** (same evaluation): expected calibration error is 0.051 (v3), 0.060 (naming-only) and 0.055
  (ECOSoundSet). All three are reasonably calibrated at the top choice.
