# Final test: the released models on fold-1 test, read once

**Question.** On fold-1 test, recordists that no model, rule or decision has seen, how do the released models do:
NZ4 naming and TW23 temperature, the six networks on Hugging Face (Leo-Zh9/chirp-thermometer, revision 699cc40)?

**Protocol, fixed before data/TEST_LOCK comes off** (notes/DECISIONS.md E1, E2, E3):
- **Models:** the release as published, no retraining, no tuning, no choice among runs. Baselines B1 (species mean)
  and B2 (chirp-rate rule), fitted on fold-1 train and given the true species, as on val.
- **Set:** the scored fold-1 test list with at least one song window, built by `build_test_cache.py` with val's clips
  snapshot, song rule and cache arithmetic. ECO-test stays out: it decided the ECOSoundSet adoption on 8 Dec
  (`experiments/eco_finetune/`), so it no longer measures new recordists cleanly.
- **Measures:** recordist-balanced MAE for temperature and species-balanced top-1 for naming (E2), with pooled MAE,
  within-species slope, partial correlation after place, date and hour, pooled and recordist-balanced top-1 and
  top-5 beside them. Ranges from 2,000 recordist draws, seed 0, paired for TW23 against B2 and B1. Every measure
  again without the largest test recordist, and by group (crickets, tree crickets, katydids, grasshoppers).
- **Spread:** per recordist and per species with 5 or more recordings (best, lowest tenth, median, worst), error by
  band of true temperature with the signed error, per-species top-1 with 5 and 20 or more recordings.
- **One read:** `score_test.py` runs once. Its outputs are the result whatever they show; nothing changes after it.
  Before the lock came off, the same script on val's cache reproduced val's record (2.801 °C, 3.477 °C, 78.8%).

## Run

    uv run --offline python -I experiments/final_test/build_test_cache.py
    uv run --offline python model/baselines.py --split exp1_fold1 --eval test
    uv run --offline python -I experiments/final_test/score_test.py

The first `score_test.py` run stopped in `fl.Cache` before reading any recording: the test cache's `meta.json`
carried no per-channel mean and std. `build_test_cache.py` now copies train's normalisation from
`data/.cache/v3/meta.json` (equal to the release's `norm.json`), as val's cache uses; the rebuilt cache holds 21,292
windows from 4,094 recordings. The second run is the one read.

## Result

Short answer: the network still beats the chirp-rate rule on new recordists, by about as much as on val, but every
method errs about 1 °C more than on val, and naming falls well short of val. Outputs: `scores.json` (every measure)
and `test_predictions.csv` (one row per recording, recordists coded T01 onward, T01 the largest).

The set: 4,094 recordings, 174 species (all among the 203 classes), 22 recordists; T01 holds 3,424. No row fell out
for a missing cache or baseline row. Typed labels run from 5 to 38 °C, median 23.5.

| Temperature, °C | Recordist-balanced [95% range] | Pooled [95% range] | Within-species slope | Per recordist, 13 with 5+: best, median, worst |
|---|---|---|---|---|
| B1 species mean | 4.799 [3.811, 5.931] | 3.856 [3.421, 4.316] | 0.00 | 2.91, 3.86, 5.68 |
| B2 chirp-rate rule | 4.655 [3.716, 5.780] | 3.842 [3.414, 4.138] | 0.02 [−0.01, 0.10] | 2.91, 3.89, 5.90 |
| TW23 | **3.855** [2.955, 4.986] | 3.132 [2.851, 3.808] | 0.11 [0.09, 0.35] | 1.24, 3.36, 6.33 |
| TW23 − B2 | **−0.80** [−1.43, −0.23] | −0.71 [−0.76, −0.26] | +0.09 [+0.07, +0.26] | |
| TW23 − B1 | −0.94 [−1.73, −0.27] | −0.72 [−0.76, −0.40] | +0.11 | |

- **Without T01** (670 recordings, 21 recordists): TW23 3.89, B2 4.69, TW23 − B2 −0.80 [−1.47, −0.22]; slope 0.26
  [0.15, 0.38]. The E3 conditions hold: the range excludes zero and keeps its sign without the largest recordist.
- **Partial correlation** after place, date and hour (kNN): TW23 0.31 [0.26, 0.45], B2 0.12 [0.01, 0.26].
- **By group, TW23 − B2 recordist-balanced:** katydids −1.08 [−2.09, −0.15] (3,732 recordings, 19 recordists);
  crickets −0.90 [−2.34, +0.46] (195, 14); tree crickets −1.32 [−3.51, +0.96] (54, 8); grasshoppers −0.04 [−0.86,
  +0.70] (167, 17). Only the katydid range excludes zero.
- **Per species** (140 with 5+): TW23 best 0.25 °C, median 2.80, worst 7.50; B2 0.66, 3.36, 9.50.
- **Single recordings:** TW23 median error 2.48 °C, 90th percentile 6.82, worst 18.6.

| True temperature | Recordings | Recordists | TW23 | TW23 signed | B2 | B1 |
|---|---|---|---|---|---|---|
| below 12 °C | 15 | 3 | 11.0 | +11.0 | 13.8 | 13.5 |
| 12 to 16 | 82 | 4 | 7.5 | +7.5 | 9.4 | 9.4 |
| 16 to 20 | 302 | 9 | 4.7 | +4.6 | 5.2 | 5.2 |
| 20 to 24 | 1,679 | 9 | 1.9 | +0.8 | 3.0 | 2.8 |
| 24 to 28 | 1,472 | 15 | 2.6 | −2.3 | 3.2 | 3.3 |
| 28 to 32 | 489 | 12 | 6.4 | −6.3 | 6.3 | 6.5 |
| 32 or above | 55 | 8 | 8.6 | −8.6 | 8.3 | 8.7 |

Above 28 °C TW23 ties or trails the rule, as on val, and the pull toward the middle is stronger.

| Naming, NZ4 | All [95% range] | Without T01 |
|---|---|---|
| Top-1 | 60.7% [59.5, 72.8] | 68.2% [62.8, 76.7] |
| Species-balanced top-1 (main) | **55.8%** [54.5, 63.8] | 58.0% [56.5, 66.4] |
| Recordist-balanced top-1 | 76.8% [66.2, 85.8] | 77.6% [66.6, 86.9] |
| Top-5 | 79.8% [78.5, 89.7] | 87.9% [84.5, 90.9] |

Per species with 5 or more recordings (140), top-1 runs from 0% to 100% with median 58% and lowest tenth 4%; 37
reach 85%. With 20 or more (64), the median is 67%. `spread()` in `score_test.py` stores the lowest value as `best`
and the highest as `worst`, which suits errors; for these accuracies the order flips.

Against val (2.80 °C, B2 3.48, TW23 − B2 −0.68 [−1.25, −0.14]; naming 78.8% and 72.6% species-balanced), the gap to
the rule held and the pooled tie turned into a lead. The absolute levels, and naming most of all, were optimistic.
Nothing changes after this read (protocol above).
