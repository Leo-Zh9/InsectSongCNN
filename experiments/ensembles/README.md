# Equal-weight ensembles of networks already trained (fold-1 val)

This file reports whether averaging networks we already have beats the best single network on fold-1 val, and
then whether the expanded-data naming gain holds when both sides are two-seed ensembles. For temperature, no
ensemble beats v3_s0. For naming, only the three-network ensemble's pooled top-1 clears zero (+2.1 [0.2, 3.7]).
The two-seed average of the expanded-data networks does not become the current naming model (D40).

## Averaging networks already trained

Question: does averaging networks we already have beat the best single network on fold-1 val? No training, no
inference: every number comes from saved val predictions, on CPU.

    nice -n 10 uv run --offline python -m model.ensemble_read --device cpu
    uv run --offline --with pytest pytest tests/test_ensemble_read.py

Code: `model/ensemble_read.py`. Results: `results.json` (every value with its range, on all val and without
Poveda). Log: `logs/read.log`. Ensemble predictions, in the pass-file format: `data/.cache/analysis/ensembles/`
(git-ignored).

### Method (fixed before the evaluation)

- Population: the scorer's fold-1 val (794 recordings, 59 recordists), checked against `score_flagship.populations`
  and the records; every member file is aligned by recording id and its labels checked against the records.
- Naming: a member's species probabilities are softmax(mean logits + log prior), the ranking the scorer uses. The
  ensemble is the plain mean of its members' probabilities. Each member keeps its own prior.
- Temperature: a member's per-recording T as saved (mean over the recording's groups of 4 of the temperature read
  through its own posterior, as the scorer forms it). The ensemble is the plain mean of T.
- Members were not chosen on val. species_s0, S1 and S3 are the naming networks that exist; T0, T1, T3, T4, T5
  are the seed-1 runs that exist; v3_s0 is the seed-0 network. Pass averaging takes the last 4 saved passes of a
  run (p14 to p17), with equal weights.
- Metrics and ranges are the scorers' own: `score_split.naming_metrics`, `metrics.mae`, `metrics.balanced_mae`,
  `metrics.within_species_slope`, and `score_flagship.boot_table` (2,000 recordist draws, seed 0, one set of draws
  for every column, so differences are paired). Ranges are 95% percentile ranges.
- Label rule:
  - A difference whose range includes zero is **description**.
  - A difference is a **finding** only when its range excludes zero and the point difference has the same sign
    without Poveda (the recordist with 443 of the 794 val rows).
  - A range that excludes zero in the bad direction is marked **worse**.

### Gate: passed

Every single network reproduced its reference from the saved predictions (naming to 0.1 point, temperature to the
third decimal):

| network | reproduced | reference |
|---|---|---|
| species_s0 naming (pooled / species / recordist) | 70.4 / 60.7 / 70.5 | 70.4 / 60.7 / 70.5 |
| S1 | 70.7 / 59.4 / 71.9 | 70.7 / 59.4 / 71.9 |
| S3 | 70.8 / 58.9 / 70.0 | 70.8 / 58.9 / 70.0 |
| temperature recordist MAE, °C: v3_s0, T0, T1, T5, T4, T3, B1 | 3.059, 3.264, 3.272, 3.402, 3.370, 3.478, 3.411 | same |

One correction to the brief: T1 and T5 have 14 passes (schedule 4, 0, 10), so their final pass is p13, not p17.
The evaluation takes each run's last pass from its history.jsonl (sha256 checked), and the gate confirms those
files give the reference numbers.

### Naming (top-1, points; difference against species_s0)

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

Result: both network ensembles sit above species_s0 on all three measures, on all val and without Poveda. Only the
three-network ensemble's pooled top-1 clears zero, and only just (lower end 0.2 point). Pass averaging does nothing
for naming.

### Temperature (°C; recordist-balanced MAE is primary)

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

The single seed-1 runs against v3_s0 and T0 are in `results.json` for reference. T3, T4 and T5 are worse than
v3_s0 on recordist MAE with ranges clear of zero; none differs clearly from T0 there.

Result: no ensemble beats v3_s0.
- Averaging the five seed-1 runs improves on T0 (the best seed-1 run) by 0.08 °C recordist-balanced (range
  includes zero) and by 0.17 °C pooled (range clear of zero, same sign without Poveda). It still stays 0.12 °C
  behind v3_s0.
- Adding v3_s0 to them dilutes it: the six-way average is still 0.08 °C behind v3_s0 alone.
- Averaging T0's last 4 passes moves it by 0.016 °C, inside noise.

### Caveats

- **Member choice:** members were picked because they exist, not on val. But the brief that named them was
  written after the single networks' val numbers were known. The ensembles are equal-weight, and no weight or
  member was tuned on val.
- **Many contrasts:** the ensembles alone carry 18 naming and 18 temperature differences (results.json holds 51
  temperature differences with the single runs). One naming range and two pooled-MAE ranges clear zero in the
  good direction. With this many comparisons, a lower end of 0.2 point is weak evidence.
- **Members are not independent seeds.** species_s0, S1 and S3 are all seed 0, on the same data, and differ in
  schedule and draw settings only. The seed-1 temperature runs are mixed recipes, not seed copies of one recipe:
  T3 has half temperature weight, T4 a shorter schedule, T1 and T5 no stage 2, and T5 a plateau scheduler.
- **Pooled-MAE ranges are lopsided.** Poveda holds 56% of rows, so each draw's pooled value mostly reflects how
  many times Poveda was drawn. Recordist-balanced MAE is the primary measure for this reason.
- **Averaging level:** the naming ensemble averages recording-level probabilities (from each member's mean
  logits), not per-group probabilities. That is how the scorer ranks a single network.
- **Cost:** an ensemble costs N times the inference (3x for species_s0 + S1 + S3, 5x and 6x for the temperature
  ensembles). Pass averaging costs 4x at inference unless the 4 checkpoints' weights were averaged into one
  network, which was not tested here.
- **Scope:** one fold, development data only. The locked test set was not read and ECO-test was not scored.

## Matched two-seed ensembles: original data against expanded data

Question: is the expanded data's naming gain still there when both sides are ensembles of the same size? A single
expanded-data network against an ensemble, or the reverse, mixes the gain from averaging with the gain from data.
Here each side averages two seeds of one recipe.

    nice -n 10 uv run --offline python -m model.ensemble_pair --a species_s0,xd_C1 --b xd_N1,xd_N1b --device cpu \
        --out experiments/ensembles/pair_results.json
    uv run --offline --with pytest pytest tests/test_ensemble_pair.py

Code: `model/ensemble_pair.py`. Results: `pair_results.json`, which also records each member's input file, seed
and number of train recordings. The evaluation above (`model/ensemble_read.py`, `results.json`) is not changed by
it.

### Members

Member i of A and member i of B share a seed.

| ensemble | training data | seed 0 | seed 1 |
|---|---|---|---|
| A | original | species_s0 | xd_C1 |
| B | expanded | xd_N1 | xd_N1b |

xd_C1, xd_N1 and xd_N1b are evaluated at their final pass, the last line of each run's history.jsonl.
species_s0 has no saved passes. Its val predictions are `data/.cache/analysis/naming/species_s0_val.npz`, as in
the evaluation above, and its seed comes from its run.json.

The members and the contrast were fixed before the expanded-data networks' final numbers existed.

### Method

Same as above. A member's species probabilities are softmax(mean logits + log prior) per recording, with its own
prior. An ensemble is the plain mean of its two members' probabilities, aligned by recording id. Metrics are
`score_split.naming_metrics` (pooled, species-balanced and recordist-balanced top-1, and top-5). Ranges are
`score_flagship.boot_table` (2,000 recordist draws, seed 0, one set of draws for every column, so differences
are paired). Every table covers all val and val without Poveda. The label rule is the one above.

Columns: the four members, A, B, and mean_A and mean_B (the mean of the two members' metrics, which is not a
network).

Differences:

- **B - A on species-balanced top-1, all val: the primary contrast.** Its sign without Poveda is reported beside
  it.
- xd_N1 - species_s0 and xd_N1b - xd_C1: each matched seed alone.
- mean_B - mean_A: the mean single-network difference, to set beside B - A.
- **Each ensemble against each of its own members**: A - species_s0, A - xd_C1, B - xd_N1, B - xd_N1b. These are
  the differences the rule for the current naming model is judged on (notes/DECISIONS.md R10): the ensemble of the
  selected condition against its seed-0 member (2.0 points or more of species-balanced top-1, a range excluding
  zero, the same sign without Poveda) and against its seed-1 member (a positive difference).
- A - mean_A and B - mean_B: what averaging two seeds adds on average. A description only; R10 is not judged from
  these columns.

### Checks before any number, or the evaluation stops

- All four members hold the same val recordings (each once), labels and species list, with finite logits.
- Member i of A and member i of B carry the same `settings.seed` in their run.json. `--allow-seed-mismatch`
  evaluates anyway and records the mismatch; it is for trial runs with other members, not for this evaluation.
- Gate: each run has every pass its settings give, and its final pass file reproduces the val_top1 of its last
  history.jsonl line (the trainer's number, the argmax of the mean logits without the prior). species_s0
  reproduces 70.4 / 60.7 / 70.5. A failed gate leaves `pair_results.json` as it was and writes what failed to
  `pair_results.failed.json`.

### Per-source and iNaturalist dev part

**Per source:** the val records carry no source or origin column (all 794 val recordings come from xeno-canto),
so no per-source table is made. The code makes one when such a column exists (ranges from 30 recordings per
source).

**iNaturalist dev part:** `model.score_dev` saves each run's per-recording logits and log prior in the .npz
beside its `--out`. With that file the same columns and differences are computed there, with score_dev's
measures (recordist-balanced, species-balanced and pooled top-1, on all, lossless and lossy files) and its
bootstrap over observer units, under the members' own priors and with species_s0's prior on every member:

    nice -n 10 uv run --offline python -m model.ensemble_pair --a species_s0,xd_C1 --b xd_N1,xd_N1b --device cpu \
        --out experiments/ensembles/pair_results.json --dev-preds experiments/expand_data/dev_scores.npz \
        --dev-a species_s0,c1 --dev-b n1,n1b --dev-prior species_s0 \
        --dev-exclude-ids experiments/expand_data/dev_exclude_ids.txt

`--dev-a` and `--dev-b` give the members' names as they were passed to `model.score_dev`, in the order of `--a`
and `--b`. The val and dev results are tied to the same networks: each dev member must carry its val member's
species list and log prior, and, when score_dev's .json beside the .npz names the run folders, the folder of
that val member. The prior separates the two training-data conditions; the folder separates the two seeds of
one condition. `--dev-prior` is needed with `--dev-preds`. The dev file is checked before the val bootstrap
starts. No top-5 is computed on the dev part, since score_dev has none.

### Results

Source: `pair_results.json`. The gate passed and the seeds matched. Top-1 and top-5 are in %.

**All val** (794 recordings, 59 recordists):

| column | pooled | species-balanced | recordist-balanced | top-5 |
|---|---|---|---|---|
| species_s0 | 70.4 | 60.7 | 70.5 | 84.3 |
| xd_C1 | 69.9 | 60.4 | 72.0 | 86.0 |
| xd_N1 | 73.2 | 63.6 | 78.8 | 87.9 |
| xd_N1b | 73.6 | 64.6 | 74.8 | 88.3 |
| A | 72.3 | 64.4 | 72.4 | 86.8 |
| B | 75.6 | 67.0 | 76.5 | 90.1 |

**Without Poveda** (351 recordings, 58 recordists):

| column | pooled | species-balanced | recordist-balanced | top-5 |
|---|---|---|---|---|
| species_s0 | 70.1 | 56.1 | 70.5 | 81.8 |
| xd_C1 | 70.4 | 57.7 | 72.0 | 84.3 |
| xd_N1 | 72.9 | 62.0 | 78.9 | 84.0 |
| xd_N1b | 70.7 | 60.3 | 74.8 | 86.0 |
| A | 73.5 | 60.6 | 72.4 | 85.2 |
| B | 73.5 | 62.8 | 76.5 | 86.6 |

**Differences on all val** (points, with ranges and the label of the rule above; the signs without Poveda are in
the order pooled / species-balanced / recordist-balanced / top-5):

| difference | pooled | species-balanced | recordist-balanced | top-5 | without Poveda (signs) |
|---|---|---|---|---|---|
| B - A | +3.3 [-5.0, 5.8] description | +2.7 [-2.1, 7.1] description | +4.1 [-2.2, 11.2] description | +3.3 [-0.4, 4.5] description | 0 / + / + / + |
| xd_N1 - species_s0 | +2.8 [-2.2, 8.2] description | +2.8 [-1.2, 10.0] description | **+8.3 [0.6, 16.6] finding** | +3.7 [-0.5, 5.2] description | + / + / + / + |
| xd_N1b - xd_C1 | +3.7 [-8.0, 7.7] description | +4.3 [-1.4, 8.6] description | +2.8 [-3.4, 9.1] description | +2.3 [-1.1, 4.5] description | + / + / + / + |
| mean_B - mean_A | +3.2 [-5.1, 7.4] description | **+3.6 [0.1, 8.0] finding** | +5.6 [-0.1, 10.8] description | +3.0 [-0.7, 4.7] description | + / + / + / + |
| A - species_s0 (R10) | **+1.9 [0.9, 5.3] finding** | **+3.6 [0.8, 6.4] finding** | +1.9 [-4.7, 8.2] description | **+2.5 [1.3, 5.3] finding** | + / + / + / + |
| A - xd_C1 (R10) | +2.4 [0.0, 5.5] description | +4.0 [-0.7, 6.1] description | +0.4 [-4.6, 5.5] description | +0.8 [-0.6, 2.2] description | + / + / + / + |
| B - xd_N1 (R10) | +2.4 [-1.0, 3.4] description | +3.5 [-1.7, 4.1] description | -2.2 [-6.7, 0.7] description | **+2.1 [1.3, 3.9] finding** | + / + / - / + |
| B - xd_N1b (R10) | **+2.0 [0.4, 5.4] finding** | +2.4 [-0.8, 4.4] description | +1.7 [-0.8, 5.6] description | +1.8 [-0.6, 2.6] description | + / + / + / + |
| A - mean_A | **+2.1 [1.2, 4.5] finding** | **+3.8 [1.3, 5.0] finding** | +1.2 [-2.8, 5.0] description | **+1.6 [0.5, 3.7] finding** | + / + / + / + |
| B - mean_B | +2.2 [0.0, 3.3] description | +2.9 [-0.5, 3.8] description | -0.3 [-2.9, 2.2] description | **+2.0 [0.8, 2.5] finding** | + / + / - / + |

**The same differences without Poveda** (points, with ranges):

| difference | pooled | species-balanced | recordist-balanced | top-5 |
|---|---|---|---|---|
| B - A | 0.0 [-6.5, 6.0] | +2.2 [-3.5, 7.6] | +4.1 [-2.6, 12.0] | +1.4 [-1.2, 4.2] |
| xd_N1 - species_s0 | +2.8 [-3.9, 10.2] | +6.0 [-0.5, 12.2] | +8.4 [0.6, 17.0] | +2.3 [-1.4, 5.9] |
| xd_N1b - xd_C1 | +0.3 [-11.2, 9.3] | +2.5 [-3.4, 8.3] | +2.8 [-3.5, 9.2] | +1.7 [-1.7, 5.1] |
| mean_B - mean_A | +1.6 [-7.1, 9.0] | +4.3 [-0.8, 9.1] | +5.6 [0.1, 11.2] | +2.0 [-1.4, 5.4] |
| A - species_s0 (R10) | +3.4 [1.2, 6.1] | +4.6 [0.9, 7.0] | +1.9 [-4.6, 8.5] | +3.4 [0.8, 5.9] |
| A - xd_C1 (R10) | +3.1 [-0.7, 6.3] | +2.9 [-2.7, 6.4] | +0.4 [-4.9, 5.3] | +0.9 [-0.9, 3.0] |
| B - xd_N1 (R10) | +0.6 [-1.8, 2.2] | +0.8 [-2.5, 2.6] | -2.4 [-6.7, 0.7] | +2.6 [1.0, 4.3] |
| B - xd_N1b (R10) | +2.8 [0.0, 6.3] | +2.6 [-1.4, 4.9] | +1.7 [-0.8, 5.7] | +0.6 [-1.0, 2.2] |
| A - mean_A | +3.3 [1.2, 4.9] | +3.7 [0.7, 5.5] | +1.2 [-2.9, 5.3] | +2.1 [0.2, 4.1] |
| B - mean_B | +1.7 [-0.5, 3.7] | +1.7 [-1.3, 3.4] | -0.3 [-3.0, 2.2] | +1.6 [0.5, 2.6] |

No per-source table: `pair_results.json` records the per-source comparison as not made, because the val records carry no
source or origin column (all 794 val recordings come from xeno-canto).

**iNaturalist dev part**, recordist-balanced top-1 with species_s0's prior on every member (422 recordings from 203
observer units after the exclusion list; ranges from the bootstrap over units):

| column or difference | all files (422 recordings, 203 units) | lossless (141 recordings, 58 units) | lossy (281 recordings, 159 units) |
|---|---|---|---|
| A | 56.4 [50.0, 62.2] | 67.2 [56.8, 77.5] | 52.4 [45.1, 59.1] |
| B | 87.5 [83.5, 91.2] | 85.7 [77.8, 92.4] | 87.5 [82.8, 91.8] |
| B - A | +31.2 [25.4, 37.4] | +18.5 [9.4, 28.2] | +35.1 [28.2, 42.4] |
| A - species_s0 | +2.2 [-1.9, 6.3] | +1.8 [-0.3, 5.8] | +2.3 [-2.6, 7.1] |
| A - xd_C1 | -1.5 [-4.9, 1.9] | -0.6 [-8.7, 7.1] | -2.5 [-6.4, 1.3] |
| B - xd_N1 | +1.4 [-0.8, 3.8] | +1.3 [-1.1, 5.4] | +1.4 [-1.1, 4.1] |
| B - xd_N1b | +1.7 [0.1, 3.6] | +4.7 [-1.9, 12.0] | +0.4 [-0.7, 1.9] |

Under the members' own priors B - A is +30.5 [24.5, 36.8] on all files, +18.5 [9.4, 28.2] on the lossless files and
+34.2 [27.1, 41.7] on the lossy files.

### What the results say

- **Val:** B is above A on all four measures on all val, and no B - A range excludes zero. The primary contrast,
  B - A on species-balanced top-1, is +2.7 points (range -2.1 to +7.1) and +2.2 without Poveda: description.
- **Data rule:** mean_B - mean_A is the d of the data rule (DECISIONS E5). It is +3.6 species-balanced with a
  lower end of +0.1, which sat on the bar (D40). With the third seed pair it is +4.3 (range +0.9 to +8.5) and no
  longer on the bar (R12; pair_results3.json).
- **iNaturalist dev part:** B - A is +31.2 recordist-balanced (range +25.4 to +37.4) and +18.5 on the lossless
  files (range +9.4 to +28.2). That is a gain on a source the members of A never trained on. The dev set enters
  the data decision, so it is development evidence and not a clean test (R10).

### R10 outcome (notes/DECISIONS.md)

The two-seed average does not become the current naming model. The bar has three parts, judged on the condition
the data rule selected (the expanded data, so B):
- 2.0 points or more of species-balanced top-1 against the seed-0 member, with a range excluding zero;
- the same sign without Poveda;
- a positive difference against the seed-1 member.

B - xd_N1 is +3.5 with a range of -1.7 to +4.1, which includes zero. B - xd_N1b is +2.4 (range -0.8 to +4.4).
The bar is not met, so xd_N1 alone is the naming network (D40). The control average would have met the bar
against species_s0 (+3.6, range +0.8 to +6.4); that condition was not selected.
