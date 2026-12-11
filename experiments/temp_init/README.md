# Temperature from the expanded naming backbone, seed 1 (xd_TI1)

**Question.** Does the temperature network predict air temperature better when its stages 2 and 3 start from the
expanded naming network's stage-1 weights (1,480 recordists) in place of its own stage 1 (26 recordists)?

**Answer at seed 1.** xd_TI1 scores 3.121 °C recordist-balanced against tm_T0's 3.264 on fold-1 val: d -0.144
(-0.512 to +0.200), -0.146 without Poveda. The range includes zero, so the result stays description (E3). d lies
below zero, so R16's stop does not fire. **Verdict: CONTINUE** to seed 0 (xd_TI0 against v3_s0).

## Arm (notes/DECISIONS.md R16)

- xd_TI1: T0's launch line at seed 1 with `--init-from data/.cache/flagship/xd_N1b/passes/p03.pt --passes 0,4,10`.
  Stages 2 and 3 take xd_N1b's stage-1 end as their parameters, never its `fam`, `A0` or `log_prior` buffers.
- Comparison: tm_T0, T0's recipe at seed 1. R15 rejects the weather labels, so T0 stays the current temperature recipe.
- The two run.json settings differ in `passes` (0,4,10 against 4,4,10) and `init_from` alone; the code fingerprint
  differs. R16 names three confounds it does not separate: EMA start weights, fresh AdamW moments and p03's
  recomputed BatchNorm statistics.

## Read

The method copies R15's seed-1 read (`experiments/weather_labels/README.md`, `scores_TW.json`), so the numbers compare
directly:

- final passes (xd_TI1 p13, tm_T0 p17) on full fold-1 val (794 recordings, 59 recordists), scored on CPU with
  `model.score_split`'s loaders; both runs match the trainer's val files within 2e-5 °C, and tm_T0's predictions
  equal those behind `scores_TW.json` exactly;
- recordist-balanced MAE, d = xd_TI1 minus tm_T0 in °C (negative favours xd_TI1), paired recordist bootstrap, 2,000
  draws (E5);
- cricket val: Gryllidae, Trigonidiidae and Gryllotalpidae;
- the residual regression: each run's prediction on a place model fitted to fold-1 train typed labels (month,
  latitude, local hour) and on its residual.

## Result (`scores_TI1.json`)

| Population | Recordings, recordists | T0 recordist-balanced | TI1 recordist-balanced | d recordist-balanced | d pooled |
|---|---|---|---|---|---|
| all val | 794, 59 | 3.264 | 3.121 | -0.144 (-0.512 to +0.200) | -0.102 (-0.399 to -0.007) |
| without Poveda | 351, 58 | 3.258 | 3.111 | -0.146 (-0.509 to +0.205) | -0.260 (-0.448 to -0.092) |
| cricket val | 325, 28 | 3.082 | 2.908 | -0.174 (-0.626 to +0.267) | -0.244 (-0.613 to -0.101) |
| non-cricket val | 469, 43 | 3.514 | 3.319 | -0.196 (-0.634 to +0.215) | -0.003 (-0.304 to +0.110) |

- **Pooled MAE:** T0 3.632, TI1 3.530; d -0.102 with a range wholly below zero.
- **True species** fed in (N2's readout with a one-hot posterior): T0 3.464, TI1 3.220 recordist-balanced, d -0.244
  (-0.573 to +0.069). The true species scores worse than each run's own posterior (T0 +0.200, TI1 +0.100).
- **Within-species slope:** T0 0.190 (0.073 to 0.265), TI1 0.216 (0.037 to 0.317), d +0.026 (-0.074 to +0.102).
  With the true species: 0.239 and 0.244, d +0.005 (-0.050 to +0.088).
- **Residual regression** (342 recordings, 55 recordists; place model 47.94 - 0.829 month - 0.340 latitude - 0.328
  hours after 06:00, MAE 4.06 on these rows):
  - slope on the residual: T0 0.222 (0.102 to 0.428), TI1 0.218 (0.093 to 0.450), TI1 minus T0 -0.004 (-0.054 to
    +0.079); without Poveda (336 recordings) -0.005 (-0.053 to +0.084);
  - slope on the place model: T0 0.365, TI1 0.413, TI1 minus T0 +0.048 (-0.019 to +0.139);
  - error on month, latitude and hour, TI1 minus T0: -0.11 (-0.26 to +0.20), -0.01 (-0.05 to +0.04), -0.01 (-0.07
    to +0.05);
  - month and latitude only (779 recordings): residual slope TI1 minus T0 +0.025 (-0.044 to +0.055).

**Reading (R16, E3, E5).** d is -0.144, past E5's -0.10 in point value, with the same sign without Poveda, in cricket
and in non-cricket val; its range includes zero. The pooled gain (-0.10, range wholly below zero) sits in cricket val
(-0.24), where non-cricket val moves -0.003. The within-species and residual slopes do not change: the gain does not
show as closer tracking of the temperature that place and season leave unexplained. R16's stop (d 0 or above) does
not fire, so xd_TI0 runs: seed 0 from xd_N1's p03.pt against v3_s0. Adoption needs E5's "shown better" over both
pairs: mean d -0.10 or lower, range excluding zero, both pairs negative, the same sign without Poveda. R15's seed-1
d (-0.249) met the same stop and reversed at seed 0 (+0.306), a reminder of E3's seed gap of about 0.21 °C.

## Files

`scores_TI1.json`: counts and metrics for every population, measure and pair above, and the residual regression.
