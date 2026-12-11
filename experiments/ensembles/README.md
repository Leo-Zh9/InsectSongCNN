# Equal-weight ensembles of networks already trained (fold-1 val)

Two questions on fold-1 val: does averaging networks already trained beat the best single network, and does the
expanded-data naming gain hold when both sides are two-seed ensembles? For temperature, no ensemble beats v3_s0.
For naming, only the three-network ensemble's pooled top-1 clears zero (+2.1 [0.2, 3.7]). The two-seed average of
the expanded-data networks does not become the current naming model (D40).

## Averaging networks already trained

No training and no inference: every number comes from saved val predictions, on CPU.

    nice -n 10 uv run --offline python -m experiments.ensembles.ensemble_read --device cpu
    uv run --offline --with pytest pytest tests/test_ensemble_read.py

- Code: `experiments/ensembles/ensemble_read.py`.
- Results: `results.json` (every value with its range, on all val and without Poveda).
- Log: `logs/read.log`.
- Ensemble predictions in the pass-file format: `data/.cache/analysis/ensembles/` (git-ignored).

### Method (fixed before the evaluation)

- **Population:** the scorer's fold-1 val (794 recordings, 59 recordists), checked against
  `score_flagship.populations` and the records. Align every member file by recording id and check its labels.
- **Naming:** a member's species probabilities are softmax(mean logits + log prior), the scorer's ranking, with
  each member's own prior. The ensemble is the plain mean of the members' probabilities.
- **Temperature:** a member's per-recording T as saved (the mean over the recording's groups of 4 of the
  temperature read through its own posterior). The ensemble is the plain mean of T.
- **Members**, not chosen on val: species_s0, S1 and S3 are the naming networks that exist; T0, T1, T3, T4, T5 are
  the seed-1 runs that exist; v3_s0 is the seed-0 network. Pass averaging takes a run's last 4 saved passes (p14 to
  p17) with equal weights.
- **Metrics and ranges** are the scorers' own: `score_split.naming_metrics`, `metrics.mae`,
  `metrics.balanced_mae`, `metrics.within_species_slope` and `score_flagship.boot_table` (2,000 recordist draws,
  seed 0, one set of draws for every column, so the differences pair draw by draw; 95% percentile ranges).
- **Labels:** a difference whose range includes zero is description. It is a finding only when its range excludes
  zero and the point difference has the same sign without Poveda (443 of the 794 val rows). A range clear of zero
  in the bad direction is worse.

### Gate: passed

Every single network reproduces its reference from the saved predictions, naming to 0.1 point (species_s0, S1 and
S3 as in the naming table below) and temperature to the third decimal (recordist MAE 3.059, 3.264, 3.272, 3.402,
3.370, 3.478 and 3.411 °C for v3_s0, T0, T1, T5, T4, T3 and B1). T1 and T5 have 14 passes (schedule 4, 0, 10), so
their final pass is p13, not p17; each run's last pass comes from its history.jsonl (sha256 checked).

### Naming (top-1, points)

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

Both network ensembles sit above species_s0 on all three measures, on all val and without Poveda. Only the
three-network ensemble's pooled top-1 clears zero, with a lower end of 0.2 point. Pass averaging does nothing for
naming.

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

Differences are column minus reference. Negative MAE and positive slope are better.

| difference | recordist MAE | pooled MAE | slope | without Poveda (signs) |
|---|---|---|---|---|
| five seed-1 runs - v3_s0 | +0.124 [-0.077, 0.344] description | +0.077 [-0.062, 0.352] description | -0.007 [-0.047, 0.057] | + / + / - |
| all six - v3_s0 | +0.079 [-0.093, 0.263] description | +0.029 [-0.090, 0.270] description | -0.006 [-0.039, 0.047] | + / + / - |
| T0 last 4 - v3_s0 | +0.189 [-0.142, 0.554] description | +0.247 [0.113, 0.554] worse | -0.034 [-0.077, 0.034] | + / + / - |
| five seed-1 runs - T0 | -0.081 [-0.339, 0.158] description | **-0.172 [-0.307, -0.120] finding** | +0.028 [-0.007, 0.067] | - / - / + |
| all six - T0 | -0.127 [-0.390, 0.120] description | **-0.220 [-0.375, -0.155] finding** | +0.029 [-0.008, 0.067] | - / - / + |
| T0 last 4 - T0 | -0.016 [-0.071, 0.035] description | -0.002 [-0.060, 0.017] description | +0.001 [-0.005, 0.016] | - / - / + |

No ensemble beats v3_s0.

- The five seed-1 runs averaged improve on T0, the best seed-1 run, by 0.08 °C recordist-balanced (range includes
  zero) and 0.17 °C pooled (range clear of zero, same sign without Poveda), and stay 0.12 °C behind v3_s0.
- Adding v3_s0 dilutes it: the six-way average is still 0.08 °C behind v3_s0 alone.
- Averaging T0's last 4 passes moves it by 0.016 °C, inside noise.
- Single seed-1 runs against v3_s0 and T0 are in `results.json`. T3, T4 and T5 are worse than v3_s0 on recordist
  MAE with ranges clear of zero; none differs clearly from T0.

### Caveats

- **Member choice:** members exist rather than coming from a search on val, but the member list postdates the
  single networks' val numbers. Weights are equal, with no tuning on val.
- **Many contrasts:** 18 naming and 18 temperature differences for the ensembles (51 temperature differences in
  `results.json` with the single runs). One naming range and two pooled-MAE ranges clear zero in the good
  direction, so a lower end of 0.2 point is weak evidence.
- **Members are not independent seeds.** species_s0, S1 and S3 all use seed 0 on the same data and differ only in
  schedule and draw settings. The seed-1 temperature runs follow different recipes: T3 has half temperature weight, T4 a
  shorter schedule, T1 and T5 no stage 2, T5 a plateau scheduler.
- **Lopsided pooled-MAE ranges.** Poveda holds 56% of rows, so a draw's pooled value mostly tracks how often
  the draw picks Poveda. Recordist-balanced MAE is primary for this reason.
- **Averaging level:** naming averages recording-level probabilities (from each member's mean logits), the way
  the scorer ranks a single network, not per-group probabilities.
- **Cost:** N times the inference (3x for species_s0 + S1 + S3, 5x and 6x for the temperature ensembles). Pass
  averaging costs 4x unless one network takes the average of the 4 checkpoints' weights, an untested option.
- **Scope:** one fold, development data only. Read nothing from the locked test set; score no ECO-test.

## Matched two-seed ensembles: original data against expanded data

A single expanded-data network against an ensemble mixes the gain from averaging with the gain from data. Here each side
averages two seeds of one recipe, so the comparison of the expanded-data naming gain holds ensemble size equal.

    nice -n 10 uv run --offline python -m experiments.ensembles.ensemble_pair --a species_s0,xd_C1 --b xd_N1,xd_N1b --device cpu \
        --out experiments/ensembles/pair_results.json
    uv run --offline --with pytest pytest tests/test_ensemble_pair.py

Code: `experiments/ensembles/ensemble_pair.py`. Results: `pair_results.json`, which also records each member's input file, seed
and number of train recordings. It leaves `results.json` unchanged.

### Members and contrasts (fixed before the expanded-data networks' final numbers existed)

- **A** (original data) averages species_s0 (seed 0) and xd_C1 (seed 1); **B** (expanded data) averages xd_N1
  (seed 0) and xd_N1b (seed 1). Member i of A and member i of B share a seed.
- Read xd_C1, xd_N1 and xd_N1b at their final pass (the last line of history.jsonl). species_s0 has no saved
  passes: its val predictions are `data/.cache/analysis/naming/species_s0_val.npz` and its seed comes from its
  run.json.
- Method, metrics (pooled, species-balanced and recordist-balanced top-1, and top-5), bootstrap and labels are as
  above. An ensemble is the plain mean of its two members' probabilities, aligned by recording id. Every table
  covers all val and val without Poveda.
- Columns: the four members, A, B, and mean_A and mean_B (the mean of the two members' metrics, not a network).
- **Primary contrast:** B - A on species-balanced top-1, all val, with its sign without Poveda.
- Matched seeds alone: xd_N1 - species_s0 and xd_N1b - xd_C1. mean_B - mean_A sets the mean single-network
  difference beside B - A.
- The rule for the current naming model (notes/DECISIONS.md R10) judges each ensemble against each of its members
  (A - species_s0, A - xd_C1, B - xd_N1, B - xd_N1b). A - mean_A and B - mean_B describe what averaging two seeds
  adds; R10 takes no verdict from them.

### Checks before any number

The evaluation stops on a failed check.

- All four members hold the same val recordings (each once), labels and species list, with finite logits.
- Member i of A and member i of B carry the same `settings.seed` in run.json. `--allow-seed-mismatch` evaluates
  anyway and records the mismatch, for trial runs with other members only.
- Gate: each run has every pass its settings give, and its final pass file reproduces the val_top1 of its last
  history.jsonl line (argmax of the mean logits without the prior). species_s0 reproduces 70.4 / 60.7 / 70.5. A
  failed gate leaves `pair_results.json` as it was and writes the failure to `pair_results.failed.json`.

### Per source and the iNaturalist dev part

**Per source:** the val records carry no source or origin column (all 794 val recordings come from xeno-canto), so
`pair_results.json` records the per-source comparison as not made. The code makes one when such a column exists
(ranges from 30 recordings per source).

**iNaturalist dev part:** `model.score_dev` saves each run's per-recording logits and log prior in an .npz beside
its `--out`. From it, compute the same columns and differences with score_dev's measures (recordist-balanced,
species-balanced and pooled top-1 on all, lossless and lossy files) and its bootstrap over observer units, under
the members' own priors and with species_s0's prior on every member. There is no top-5, since score_dev has none.

    nice -n 10 uv run --offline python -m experiments.ensembles.ensemble_pair --a species_s0,xd_C1 --b xd_N1,xd_N1b --device cpu \
        --out experiments/ensembles/pair_results.json --dev-preds experiments/expand_data/dev_scores.npz \
        --dev-a species_s0,c1 --dev-b n1,n1b --dev-prior species_s0 \
        --dev-exclude-ids experiments/expand_data/dev_exclude_ids.txt

`--dev-a` and `--dev-b` name the members as passed to `model.score_dev`, in the order of `--a` and `--b`. Each dev
member must carry its val member's species list and log prior (which separates the two data conditions) and, when
score_dev's .json names the run folders, that member's folder (which separates the two seeds). `--dev-preds`
needs `--dev-prior`. The code checks the dev file before the val bootstrap starts.

### Results

Source: `pair_results.json`. The gate passes and the seeds match. Top-1 and top-5 in %.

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

**Differences on all val** (points; signs without Poveda in the order pooled / species / recordist / top-5):

| difference | pooled | species-balanced | recordist-balanced | top-5 | without Poveda (signs) |
|---|---|---|---|---|---|
| B - A | +3.3 [-5.0, 5.8] description | +2.7 [-2.1, 7.1] description | +4.1 [-2.2, 11.2] description | +3.3 [-0.4, 4.5] description | 0 / + / + / + |
| xd_N1 - species_s0 | +2.8 [-2.2, 8.2] description | +2.8 [-1.2, 10.0] description | **+8.3 [0.6, 16.6] finding** | +3.7 [-0.5, 5.2] description | + / + / + / + |
| xd_N1b - xd_C1 | +3.7 [-8.0, 7.7] description | +4.3 [-1.4, 8.6] description | +2.8 [-3.4, 9.1] description | +2.3 [-1.1, 4.5] description | + / + / + / + |
| mean_B - mean_A | +3.2 [-5.1, 7.4] description | **+3.6 [0.1, 8.0] finding** | +5.6 [-0.1, 10.8] description | +3.0 [-0.7, 4.7] description | + / + / + / + |
| A - species_s0 (R10) | +1.9 [0.9, 5.3] finding | **+3.6 [0.8, 6.4] finding** | +1.9 [-4.7, 8.2] description | +2.5 [1.3, 5.3] finding | + / + / + / + |
| A - xd_C1 (R10) | +2.4 [0.0, 5.5] description | +4.0 [-0.7, 6.1] description | +0.4 [-4.6, 5.5] description | +0.8 [-0.6, 2.2] description | + / + / + / + |
| B - xd_N1 (R10) | +2.4 [-1.0, 3.4] description | +3.5 [-1.7, 4.1] description | -2.2 [-6.7, 0.7] description | **+2.1 [1.3, 3.9] finding** | + / + / - / + |
| B - xd_N1b (R10) | **+2.0 [0.4, 5.4] finding** | +2.4 [-0.8, 4.4] description | +1.7 [-0.8, 5.6] description | +1.8 [-0.6, 2.6] description | + / + / + / + |
| A - mean_A | +2.1 [1.2, 4.5] finding | **+3.8 [1.3, 5.0] finding** | +1.2 [-2.8, 5.0] description | +1.6 [0.5, 3.7] finding | + / + / + / + |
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

Under the members' own priors, B - A is +30.5 [24.5, 36.8] on all files, +18.5 [9.4, 28.2] lossless and +34.2
[27.1, 41.7] lossy.

### What the results mean

- **Val:** B is above A on all four measures and no B - A range excludes zero. The primary contrast, B - A on
  species-balanced top-1, is +2.7 points (range -2.1 to +7.1) and +2.2 without Poveda: description.
- **Data rule:** mean_B - mean_A is the d of the data rule (DECISIONS E5): +3.6 species-balanced with a lower end
  of +0.1, on the bar (D40). With a third seed pair it is +4.3 (range +0.9 to +8.5) and off the bar (R12;
  `pair_results3.json`).
- **iNaturalist dev part:** B - A is +31.2 recordist-balanced (range +25.4 to +37.4) and +18.5 on lossless files
  (range +9.4 to +28.2), a gain on a source A's members never trained on. The dev set enters the data decision, so
  this is development evidence, not a clean test (R10).

### R10 outcome (notes/DECISIONS.md)

The two-seed average does not become the current naming model. The bar, judged on the condition the data rule
selects (the expanded data, so B), has three parts:

- 2.0 points or more of species-balanced top-1 against the seed-0 member, with a range excluding zero;
- the same sign without Poveda;
- a positive difference against the seed-1 member.

B - xd_N1 is +3.5 with a range of -1.7 to +4.1, which includes zero; B - xd_N1b is +2.4 (range -0.8 to +4.4). B
misses the bar, so xd_N1 alone is the naming network (D40). The control average would meet it against species_s0
(+3.6, range +0.8 to +6.4), but the data rule does not select that condition.
