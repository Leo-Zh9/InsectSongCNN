# v3_s0's temperature predictions mixed through other networks' species posteriors (fold-1 val)

**Question.** Does a better species posterior from a naming network improve the temperature network's error?

**Answer: no.** With xd_N1's posterior in place of its own, v3_s0's recordist-balanced MAE is 3.134 against 3.059:
+0.075 (-0.175 to +0.373). The difference misses the E3 bar. The point difference is on the worse side for both naming seeds,
both temperature networks, with and without Poveda, at both posterior levels, and every range includes zero.

Train nothing and use no test label (data/TEST_LOCK in place; every script calls
baselines.check_lock("val") and reads val rows only). CPU only.

## Runs

Seven networks of the same architecture run on the same 1,609 groups of the 794 val recordings, with the same 203
species in the same order (both asserted). Each temperature network (v3_s0, and tm_T0 as the second seed) gets its
predictions recomputed with each of these posteriors, numbered as in the tables:

1. own (reference); 2. xd_N1; 3. xd_N1b; 4. mean of xd_N1 and xd_N1b (N1+N1b); 5a. species_s0; 5b. xd_C1;
6. the true species (one-hot); 7. mean of own and xd_N1 (mix(own,N1)). Extra rows: naming_s0 (fold-1 data only,
a pipeline check) and the other temperature network's posterior.

Fixed before the first forward pass:
- **Level.** v3_s0 forms the posterior per group of 4 consecutive song windows (softmax of the group's logits +
  log prior; `flagship.Scorer.forward`), predicts T per group and averages T over the recording's groups
  (`score_flagship.predict`). Score naming per recording (argmax of the mean logits + log prior). Primary =
  group level (what v3_s0 uses, and what `score_split.combo` does). Report recording level (softmax of the recording's mean
  logits + log prior, one posterior for all its groups) beside it with its own reference.
- **Mixing.** mix(own,N1) is the plain mean of the two posteriors, not the product: each already holds its own log
  prior, so a product counts a prior twice. T is linear in p, so the mean equals the average of the two
  predictions. N1+N1b is the plain mean of the two probability vectors, as experiments/ensembles does.
- Each network keeps its own log prior once (the scorer's logits already include it). No temperature scaling,
  weights or thresholds. The priors differ because the train mixes differ (fold-1; fold-1 + ECOSoundSet; expanded).

## Checks (all pass)

The pipeline reproduces every earlier number. MAE and naming values are in `results.json`; `analyze.py` prints
the two maximum gaps and does not store them.

| Check | Here | Reference |
|---|---|---|
| v3_s0, own posterior, recordist-balanced MAE and range | 3.059 (2.495 to 3.703) | score.json 3.059 (2.495 to 3.703) |
| v3_s0 pooled / species-balanced / within-species slope | 3.383 / 3.602 / 0.225 | 3.383 / 3.602 / 0.225 |
| v3_s0, true species | 3.179 | 3.179 |
| tm_T0, own posterior | 3.264 | 3.264; per-recording T equals the trainer's saved final pass to 1.4e-05 |
| naming_s0's posterior into v3_s0's predictions | 3.369, +0.310 (+0.009 to +0.669) | scores_combos.json 3.369, +0.310 (+0.009 to +0.669) |
| T rebuilt from saved group logits and readings against the scorer's own T | max gap 1.9e-05 | |
| Naming, pooled / species-balanced / recordist-balanced / top-5 | xd_N1 73.2 / 63.6 / 78.8 / 87.9; species_s0 70.4 / 60.7 / 70.5 / 84.3; xd_C1 69.9 / 60.4 / 72.0 / 86.0; naming_s0 65.2 / 55.7 / 67.9 / 83.5; xd_N1b species-balanced 64.6 | the same (D40, E3, split_networks) |

## Results

### The bar (E3): xd_N1's posterior minus own, recordist-balanced MAE

| Condition | Group level (primary) | Recording level |
|---|---|---|
| Difference of -0.10 or lower | no: +0.075 (-0.175 to +0.373) | no: +0.046 (-0.207 to +0.346) |
| Range excludes zero | no | no |
| Same sign without Poveda | same sign, the wrong one: +0.078 (-0.168 to +0.408) | +0.049 (-0.202 to +0.383) |
| Same sign with xd_N1b's posterior | same sign, the wrong one: +0.073 (-0.193 to +0.372) | +0.057 (-0.215 to +0.363) |
| Same sign on tm_T0's predictions | same sign, the wrong one: +0.110 (-0.089 to +0.325) | +0.101 (-0.101 to +0.313) |
| Bar met | no | no |

All four signs are positive (worse); the bar asks for a fall.

### Every posterior, recordist-balanced MAE (group level)

Difference to own in brackets. Pooled, species-balanced, without-Poveda and slope columns, and the recording-level
tables, are in [tables.md](tables.md).

| Posterior | v3_s0 | tm_T0 |
|---|---|---|
| 1 own | 3.059 | 3.264 |
| 2 xd_N1 | 3.134 (+0.075) | 3.375 (+0.110) |
| 3 xd_N1b | 3.132 (+0.073) | 3.384 (+0.120) |
| 4 N1+N1b | 3.129 (+0.070) | 3.377 (+0.113) |
| 5a species_s0 | 3.062 (+0.003) | 3.274 (+0.009) |
| 5b xd_C1 | 3.105 (+0.046) | 3.370 (+0.105) |
| 6 true species | 3.179 (+0.120) | 3.464 (+0.200) |
| 7 mix(own,N1) | 3.077 (+0.019) | 3.279 (+0.014) |
| naming_s0 | 3.369 (+0.310) | 3.578 (+0.314) |
| the other temperature network's | 3.040 (-0.019) | 3.273 (+0.009) |

The recording level itself costs v3_s0 a little (own, recording minus group: +0.035, +0.004 to +0.073), which is why
its recording-level differences are about 0.03 smaller. For tm_T0 the level costs +0.011 (-0.008 to +0.034); its
recording-level reference 3.276 is the figure the earlier posterior-swap table gives for T0.

### Naming of each posterior on val (recording level, as the scorer ranks; points)

| Posterior | Top-1 pooled | Species-balanced | Recordist-balanced | Top-5 | Mean top confidence | Mean probability on the true species |
|---|---|---|---|---|---|---|
| v3_s0 | 54.7 | 44.4 | 55.2 | 78.6 | 0.539 | 0.402 |
| tm_T0 | 54.5 | 47.3 | 60.9 | 77.3 | 0.541 | 0.400 |
| xd_N1 | 73.2 | 63.6 | 78.8 | 87.9 | 0.699 | 0.579 |
| xd_N1b | 73.6 | 64.6 | 74.8 | 88.3 | 0.710 | 0.582 |
| species_s0 | 70.4 | 60.7 | 70.5 | 84.3 | 0.648 | 0.529 |
| xd_C1 | 69.9 | 60.4 | 72.0 | 86.0 | 0.648 | 0.530 |
| naming_s0 | 65.2 | 55.7 | 67.9 | 83.5 | 0.595 | 0.474 |
| N1+N1b | 75.6 | 67.0 | 76.5 | 90.1 | 0.687 | 0.581 |
| mix(v3_s0,N1) | 72.4 | 61.1 | 77.7 | 87.3 | 0.574 | 0.491 |
| mix(tm_T0,N1) | 71.3 | 60.9 | 76.6 | 87.9 | 0.574 | 0.490 |

### Where the change sits (description; xd_N1 minus own, v3_s0, group level)

Cell tables for both networks and the per-recordist breakdown are in [tables.md](tables.md).

- The change sits where the two networks name different species (333 recordings, +0.096 of +0.075); where they
  agree it is -0.021.
- Where xd_N1 corrects v3_s0's name (184 recordings) the pooled error falls by 0.42, most of it in Poveda's
  recordings (111, -0.64); the other 73 fall by 0.09, and the 10 one-recording recordists among them rise by 0.50,
  which is what the recordist-balanced measure counts. Where xd_N1 breaks a name v3_s0 gets right (37 recordings)
  the error rises by 1.04.
- One-recording recordists carry +0.043, recordists with five or more (not Poveda) +0.035, Poveda -0.002 of the
  +0.075. One one-recording recordist carries +0.102; without that recording the total is -0.028, without the two
  largest -0.082. The 28 one-recording changes have mean +0.091, standard error 0.29, median -0.163. On tm_T0's
  predictions no single recordist decides the sign (+0.067 without the largest).
- By true temperature: 21 to 30 +0.087, 30 and over +0.028, 15 to 21 -0.034, under 15 -0.006. The same shape, much
  stronger, with the true species given: 21 to 30 +0.245, 15 to 21 -0.097.
- The posterior moves single predictions a lot (mean |change| 0.85 °C per recording, printed by `analyze.py`) and
  the changes cancel.

### The true species is not an upper bound on the main measure

With the true species, v3_s0 scores 3.179 recordist-balanced, +0.120 (-0.247 to +0.472) against its own posterior,
and tm_T0 3.464, +0.200 (-0.211 to +0.598). Pooled it is better: -0.167 (-0.253 to +0.124) and -0.319 (-0.458 to
+0.119). A one-hot posterior applies each species' slope at full strength: the spread of the prediction rises from
3.69 to 4.61 °C and its slope on the true temperature from 0.425 to 0.600 (printed by `analyze.py`). That helps
outside 21 to 30 °C and costs inside it, where most recordists' recordings are. The hedged posterior works as
shrinkage, so a sharper, more accurate posterior has nothing to give on recordist-balanced error with these
predictions. On pooled error the room is 0.17 °C for v3_s0, and xd_N1's posterior takes 0.03 of it.

## What it means

- A better posterior plugged into an existing temperature reader does not lower its error. The effect is not
  monotone in naming accuracy: naming_s0 (65.2 top-1) +0.310, species_s0 (70.4) +0.003, xd_C1 (69.9) +0.046, xd_N1
  (73.2) +0.075, xd_N1b (73.6) +0.073, their mean (75.6) +0.070, the other temperature seed's posterior (54.5)
  -0.019. Only naming_s0's range excludes zero, so neither "a naming-only posterior" nor "the expanded data" shows
  as a cause; all but naming_s0 sit inside the 0.21 °C seed gap.
- It is a plug-in test only. v3_s0's predictions, bases and slopes train with its own posterior in the loss
  (stage 3: L1 of T through the predicted posterior). "A reader trained on the naming network's probabilities"
  (N2's reopen clause) is still untested.
- xd_N1 becomes the current naming network on a fold-1 val comparison (D40), so val slightly favours it.
- The difference rests on few recordings. The ranges are about 0.5 °C wide, so here a true effect of 0.10 either way
  is indistinguishable from zero.

## Files

Run from the repository root:

    D=experiments/temp_posterior
    nice -n 10 uv run --offline python -I $D/extract.py
    nice -n 10 uv run --offline python -I $D/analyze.py
    nice -n 10 uv run --offline python -I $D/extra.py

- `extract.py`: forward passes of last.pt through `score_split.load_run` (EMA weights, own prior, BatchNorm
  recomputed on the run's own train mix), val groups fed as `score_flagship.predict` feeds them. Writes
  `groups_<run>.npz` beside itself (git-ignored; per group: owner, T, logits + log prior, 16 readings; per run: A,
  slope, log prior, species).
- `analyze.py`: every table except the per-recordist block; it prints the checks and description lines and does
  not store them. Metrics `metrics.mae`, `metrics.balanced_mae`, `metrics.within_species_slope`; ranges
  `score_flagship.boot_table`, 2,000 recordist draws, seed 0, one set of draws for all columns, run on all val and
  without Poveda. Writes `results.json` (pooled, species-balanced and slope levels and paired differences without
  Poveda under `subsets`, `without Poveda`, `temperature` and its `delta`).
- `extra.py`: per-recordist parts of the difference (sizes only, no names).
- [tables.md](tables.md): the full tables.
