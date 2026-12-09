# Equal-weight ensembles of networks already trained (fold-1 val)

Question: does averaging networks we already have beat the best single network on fold-1 val? No training, no
inference: every number comes from saved val predictions, on CPU.

    nice -n 10 uv run --offline python -m model.ensemble_read --device cpu
    uv run --offline --with pytest pytest tests/test_ensemble_read.py

Code: `model/ensemble_read.py`. Results: `results.json` (every value with its range, on all val and without
Poveda). Log: `logs/read.log`. Ensemble predictions, in the pass-file format: `data/.cache/analysis/ensembles/`
(git-ignored).

## Method (fixed before the read)

- Population: the scorer's fold-1 val (794 recordings, 59 recordists), checked against `score_flagship.populations`
  and the records; every member file is aligned by recording id and its labels checked against the records.
- Naming: a member's species probabilities are softmax(mean logits + log prior), the ranking the scorer uses. The
  ensemble is the plain mean of its members' probabilities. Each member keeps its own prior.
- Temperature: a member's per-recording T as saved (mean over the recording's groups of 4 of the temperature read
  through its own posterior, as the scorer forms it). The ensemble is the plain mean of T.
- Members were not chosen on val: species_s0, S1 and S3 are the naming networks that exist; T0, T1, T3, T4, T5 are
  the seed-1 runs that exist; v3_s0 is the seed-0 network. Pass averaging takes the last 4 saved passes of a run
  (p14 to p17), with equal weights.
- Metrics and ranges are the scorers' own: `score_split.naming_metrics`, `metrics.mae`, `metrics.balanced_mae`,
  `metrics.within_species_slope`, and `score_flagship.boot_table` (2,000 recordist draws, seed 0, one set of draws
  for every column, so differences are paired). Ranges are 95% percentile ranges.
- Label rule: a difference whose range includes zero is **description**. A difference is a **finding** only when
  its range excludes zero and the point difference has the same sign without Poveda (the recordist with 443 of the
  794 val rows). A range that excludes zero in the bad direction is marked **worse**.

## Gate: passed

Every single network reproduced its reference from the saved predictions (naming to 0.1 point, temperature to the
third decimal):

| network | reproduced | reference |
|---|---|---|
| species_s0 naming (pooled / species / recordist) | 70.4 / 60.7 / 70.5 | 70.4 / 60.7 / 70.5 |
| S1 | 70.7 / 59.4 / 71.9 | 70.7 / 59.4 / 71.9 |
| S3 | 70.8 / 58.9 / 70.0 | 70.8 / 58.9 / 70.0 |
| temperature recordist MAE, °C: v3_s0, T0, T1, T5, T4, T3, B1 | 3.059, 3.264, 3.272, 3.402, 3.370, 3.478, 3.411 | same |

One correction to the brief: T1 and T5 have 14 passes (schedule 4, 0, 10), so their final pass is p13, not p17.
The read takes each run's last pass from its history.jsonl (sha256 checked), and the gate confirms those files give
the reference numbers.

## Naming (top-1, points; difference against species_s0)

| column | pooled | species-balanced | recordist-balanced |
|---|---|---|---|
| species_s0 | 70.4 | 60.7 | 70.5 |
| S1 | 70.7 | 59.4 | 71.9 |
| S3 | 70.8 | 58.9 | 70.0 |
| species_s0 + S1 + S3 | 72.5 | 61.7 | 72.7 |
| S1 + S3 | 72.2 | 62.0 | 73.2 |
| S1, last 4 passes | 70.5 | 59.8 | 71.9 |
| S3, last 4 passes | 70.5 | 57.9 | 69.6 |

| difference vs species_s0 | pooled | species-balanced | recordist-balanced | without Poveda (signs) |
|---|---|---|---|---|
| S1 | +0.3 [-3.0, 2.1] description | -1.3 [-3.4, 3.7] description | +1.4 [-6.2, 8.7] description | - / - / + |
| S3 | +0.4 [-3.9, 1.9] description | -1.8 [-3.2, 1.7] description | -0.5 [-7.6, 6.6] description | - / - / - |
| species_s0 + S1 + S3 | **+2.1 [0.2, 3.7] finding** | +0.9 [-0.4, 3.9] description | +2.2 [-3.1, 7.9] description | + / + / + |
| S1 + S3 | +1.8 [-0.4, 4.0] description | +1.3 [-0.6, 4.6] description | +2.8 [-4.7, 10.2] description | + / + / + |
| S1, last 4 passes | +0.1 [-3.3, 2.6] description | -0.9 [-3.2, 4.0] description | +1.4 [-6.1, 8.7] description | - / 0 / + |
| S3, last 4 passes | +0.1 [-5.5, 1.9] description | -2.8 [-4.2, 0.6] description | -0.8 [-7.9, 6.3] description | - / - / - |

Read: both network ensembles sit above species_s0 on all three measures, all val and without Poveda. Only the
three-network ensemble's pooled top-1 clears zero, and only just (lower end 0.2 point). Pass averaging does nothing
for naming.

## Temperature (°C; recordist-balanced MAE is primary)

| column | recordist MAE | pooled MAE | within-species slope |
|---|---|---|---|
| v3_s0 (seed 0) | 3.059 | 3.383 | 0.225 |
| T0 | 3.264 | 3.632 | 0.190 |
| T1 | 3.272 | 3.680 | 0.214 |
| T3 | 3.478 | 3.505 | 0.194 |
| T4 | 3.370 | 3.743 | 0.235 |
| T5 | 3.402 | 3.519 | 0.257 |
| B1 (species mean) | 3.411 | 3.728 | 0 |
| five seed-1 runs | 3.183 | 3.459 | 0.218 |
| all six (with v3_s0) | 3.137 | 3.412 | 0.219 |
| T0, last 4 passes | 3.248 | 3.630 | 0.191 |

Differences (column minus reference; negative MAE is better, positive slope is better):

| difference | recordist MAE | pooled MAE | slope | without Poveda (signs) |
|---|---|---|---|---|
| five seed-1 runs - v3_s0 | +0.124 [-0.077, 0.344] description | +0.077 [-0.062, 0.352] description | -0.007 [-0.047, 0.057] | + / + / - |
| all six - v3_s0 | +0.079 [-0.093, 0.263] description | +0.029 [-0.090, 0.270] description | -0.006 [-0.039, 0.047] | + / + / - |
| T0 last 4 - v3_s0 | +0.189 [-0.142, 0.554] description | +0.247 [0.113, 0.554] worse | -0.034 [-0.077, 0.034] | + / + / - |
| five seed-1 runs - T0 | -0.081 [-0.339, 0.158] description | **-0.172 [-0.307, -0.120] finding** | +0.028 [-0.007, 0.067] | - / - / + |
| all six - T0 | -0.127 [-0.390, 0.120] description | **-0.220 [-0.375, -0.155] finding** | +0.029 [-0.008, 0.067] | - / - / + |
| T0 last 4 - T0 | -0.016 [-0.071, 0.035] description | -0.002 [-0.060, 0.017] description | +0.001 [-0.005, 0.016] | - / - / + |

The single seed-1 runs against v3_s0 and T0 are in `results.json` for reference (T3, T4 and T5 are worse than
v3_s0 on recordist MAE with ranges clear of zero; none differs clearly from T0 there).

Read: no ensemble beats v3_s0. Averaging the five seed-1 runs improves on T0 (the best seed-1 run) by 0.08 °C
recordist-balanced (range includes zero) and by 0.17 °C pooled (range clear of zero, same sign without Poveda),
but stays 0.12 °C behind v3_s0. Adding v3_s0 to them dilutes it: the six-way average is still 0.08 °C behind v3_s0
alone. Averaging T0's last 4 passes moves it by 0.016 °C, inside noise.

## Caveats

- Members were picked because they exist, not on val, but the brief that named them was written after the single
  networks' val numbers were known. The ensembles are equal-weight; no weight or member was tuned on val.
- Many contrasts: the ensembles alone carry 18 naming and 18 temperature differences (results.json holds 51
  temperature differences with the single runs). One naming range and two pooled-MAE ranges clear zero in the good
  direction; with this many reads, a lower end of 0.2 point is weak evidence.
- Naming members are not independent seeds: species_s0, S1 and S3 are all seed 0, on the same data, and differ in
  schedule and draw settings only. The seed-1 temperature runs are mixed recipes (T3 half temperature weight, T4 a
  shorter schedule, T1 and T5 no stage 2, T5 a plateau scheduler), not seed copies of one recipe.
- Pooled-MAE ranges are lopsided: Poveda holds 56% of rows, so each draw's pooled value mostly reflects how many
  times Poveda was drawn. Recordist-balanced MAE is the primary measure for this reason.
- The naming ensemble averages recording-level probabilities (from each member's mean logits), not per-group
  probabilities; that is how the scorer ranks a single network.
- Cost: an ensemble costs N times the inference (3x for species_s0 + S1 + S3, 5x and 6x for the temperature
  ensembles); pass averaging costs 4x at inference unless the 4 checkpoints' weights were averaged into one network,
  which was not tested here.
- One fold, development data only. The locked test set was not read and ECO-test was not scored.
