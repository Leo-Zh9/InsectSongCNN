# Temperature from the expanded naming backbone (xd_TI1, xd_TI0)

**Question.** Does the temperature network predict air temperature better when its stages 2 and 3 start from the
expanded naming network's stage-1 weights (1,480 recordists) in place of its own stage 1 (26 recordists)?

**Answer.** No. Seed 1 gains -0.144 °C recordist-balanced (range -0.512 to +0.200) and seed 0 loses +0.393 (+0.073
to +0.737), a range wholly on the worse side. The two-pair mean d is +0.125 (-0.097 to +0.352), +0.126 without
Poveda. **Verdict: REJECT.** R16 keeps v3_s0 as the temperature network.

## Seed 1 arm (notes/DECISIONS.md R16)

- xd_TI1: T0's launch line at seed 1 with `--init-from data/.cache/flagship/xd_N1b/passes/p03.pt --passes 0,4,10`.
  Stages 2 and 3 take xd_N1b's stage-1 end as their parameters, never its `fam`, `A0` or `log_prior` buffers.
- Comparison: tm_T0, T0's recipe at seed 1. R15 rejects the weather labels and so keeps T0 as the current temperature recipe.
- The two run.json settings differ in `passes` (0,4,10 against 4,4,10) and `init_from` alone; the code fingerprint
  differs. R16 names three confounds it does not separate: EMA start weights, fresh AdamW moments and p03's
  recomputed BatchNorm statistics.

## Seed 1 read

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

## Seed 1 result (`scores_TI1.json`)

| Population | Recordings, recordists | T0 recordist-balanced | TI1 recordist-balanced | d recordist-balanced | d pooled |
|---|---|---|---|---|---|
| all val | 794, 59 | 3.264 | 3.121 | -0.144 (-0.512 to +0.200) | -0.102 (-0.399 to -0.007) |
| without Poveda | 351, 58 | 3.258 | 3.111 | -0.146 (-0.509 to +0.205) | -0.260 (-0.448 to -0.092) |
| cricket val | 325, 28 | 3.082 | 2.908 | -0.174 (-0.626 to +0.267) | -0.244 (-0.613 to -0.101) |
| non-cricket val | 469, 43 | 3.514 | 3.319 | -0.196 (-0.634 to +0.215) | -0.003 (-0.304 to +0.110) |

- **Pooled MAE:** T0 3.632, TI1 3.530; d -0.102 with a range wholly below zero.
- **True species** fed in (N2's readout with a one-hot posterior): T0 3.464, TI1 3.220 recordist-balanced, d -0.244
  (-0.573 to +0.069). Each run scores worse with the true species than with its own posterior (T0 +0.200, TI1 +0.100).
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
and in non-cricket val; its range includes zero. The pooled gain (-0.10, range wholly below zero) comes from cricket val
(-0.24), while non-cricket val moves -0.003. The within-species and residual slopes do not change: the gain does not
show as closer tracking of the temperature that place and season leave unexplained. R16's stop (d 0 or above) does
not fire, so xd_TI0 runs: seed 0 from xd_N1's p03.pt against v3_s0. Adoption needs E5's "shown better" over both
pairs: mean d -0.10 or lower, range excluding zero, both pairs negative, the same sign without Poveda. R15's seed-1
d (-0.249) meets the same stop and reverses at seed 0 (+0.306), a reminder of E3's seed gap of about 0.21 °C.

## Seed 0 (`scores_TI0.json`)

xd_TI0: v3_s0's line at seed 0 with `--init-from data/.cache/flagship/xd_N1/passes/p03.pt --passes 0,4,10`, against
v3_s0. v3_s0's run.json predates most later settings keys; of the keys both carry, `passes` alone differs, and
xd_TI0 adds `init_from`. The read repeats the seed-1 method; the v3_s0 predictions come from R15's seed-0 read and
equal v3_s0's saved val file, and xd_TI0's match its p13 val file within 3e-5 °C.

| Population | Recordings, recordists | v3_s0 recordist-balanced | TI0 recordist-balanced | d recordist-balanced | d pooled |
|---|---|---|---|---|---|
| all val | 794, 59 | 3.059 | 3.452 | +0.393 (+0.073 to +0.737) | +0.134 (+0.017 to +0.462) |
| without Poveda | 351, 58 | 3.051 | 3.450 | +0.399 (+0.080 to +0.763) | +0.240 (-0.012 to +0.541) |
| cricket val | 325, 28 | 2.707 | 3.160 | +0.454 (-0.027 to +0.983) | +0.094 (-0.140 to +0.801) |
| non-cricket val | 469, 43 | 3.396 | 3.634 | +0.238 (-0.150 to +0.709) | +0.162 (-0.072 to +0.253) |

- **True species:** v3_s0 3.179, TI0 3.337, d +0.158 (-0.133 to +0.472).
- **Within-species slope:** v3_s0 0.225, TI0 0.239, d +0.014 (-0.051 to +0.067).
- **Residual regression** (342 recordings, 55 recordists, the same place model): slope on the residual v3_s0 0.235,
  TI0 0.260, d +0.024 (-0.040 to +0.084), +0.025 (-0.040 to +0.083) without Poveda; slope on the place model d
  -0.059 (-0.121 to +0.092).

## Adoption read: both seed pairs (`scores_TI_pairs.json`)

One set of 2,000 recordist draws scores all four runs and the two-seed average, so both pairs and their mean share
one pairing. The seed-1 pair reproduces `scores_TI1.json`.

| Measure | Seed 1: TI1 minus T0 | Seed 0: TI0 minus v3_s0 | Mean d (E5) |
|---|---|---|---|
| recordist-balanced, all val | -0.144 (-0.512 to +0.200) | +0.393 (+0.073 to +0.737) | +0.125 (-0.097 to +0.352) |
| recordist-balanced, without Poveda | -0.146 (-0.509 to +0.205) | +0.399 (+0.080 to +0.763) | +0.126 (-0.099 to +0.353) |
| pooled | -0.102 (-0.399 to -0.007) | +0.134 (+0.017 to +0.462) | +0.016 (-0.096 to +0.077) |
| recordist-balanced, true species | -0.244 (-0.573 to +0.069) | +0.158 (-0.133 to +0.472) | -0.043 (-0.312 to +0.213) |
| within-species slope | +0.026 (-0.074 to +0.102) | +0.014 (-0.051 to +0.067) | +0.020 (-0.052 to +0.072) |
| recordist-balanced, cricket val | -0.174 (-0.626 to +0.267) | +0.454 (-0.027 to +0.983) | +0.140 (-0.261 to +0.557) |
| recordist-balanced, non-cricket val | -0.196 (-0.634 to +0.215) | +0.238 (-0.150 to +0.709) | +0.021 (-0.229 to +0.281) |
| residual slope (342 recordings) | -0.004 (-0.054 to +0.079) | +0.024 (-0.040 to +0.084) | +0.010 (-0.026 to +0.058) |

- **R14's third bullet** (R10's method: the plain mean of the two TI predictions per recording, against v3_s0). Val:
  3.123 against 3.059 recordist-balanced, +0.064 (-0.207 to +0.329), higher in point value. Dev: no measure, because
  the iNaturalist dev part carries no temperature label (D11: temperature has no second dev set).

**Reading (R16, E5).** Every adoption condition fails. The mean d is +0.125, not -0.10 or lower; its range includes
zero; the pairs take opposite signs (seed 1 -0.144, seed 0 +0.393); and the mean without Poveda is +0.126, on the
worse side. The seed-0 range lies wholly above zero, E5's "wholly on the worse side" outcome. The two-seed average
also scores above v3_s0 on val, so R14's replacement test fails as well. R16 rejects the arm and keeps v3_s0 as the
temperature network. As in R15, a seed-1 gain past -0.10 reverses at seed 0, in line with E3's seed gap of about
0.21 °C.

## Files

- `scores_TI1.json`: seed 1, counts and metrics for every population, measure and pair, and the residual regression.
- `scores_TI0.json`: seed 0, the same measures against v3_s0.
- `scores_TI_pairs.json`: both pairs and their mean on one set of draws, the two-seed average against v3_s0, the
  residual regression over both pairs, and the adoption conditions.
