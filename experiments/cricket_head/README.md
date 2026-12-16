# A cricket readings head for temperature (xd_CK1, xd_CK0)

**Question.** Does a second set of 16 readings for the cricket classes lower temperature error on cricket val (the
cricket recordings of fold-1 validation) without costing the other classes?

**Answer.** No. On cricket val the recordist-balanced error changes by -0.031 °C at seed 1 and by +0.443 at seed 0
(+0.013 to +0.908). The two-pair cricket mean d is +0.206 (-0.117 to +0.518), and all val moves +0.285.
**Verdict: REJECT.** v3_s0 stays the temperature model.

## Seed 1 arm (notes/DECISIONS.md R17)

- xd_CK1: T0's launch line at seed 1 plus `--group-readings Gryllidae,Trigonidiidae,Gryllotalpidae`. The readout
  applies the cricket readings to the posterior's cricket part and the shared readings to the rest, so all 203
  classes keep a temperature.
- Comparison: tm_T0, T0's recipe at seed 1. The two run.json settings differ in `group_readings` alone; the code
  fingerprint differs.

## Seed 1 read

The method copies the xd_TI1 read (`experiments/temp_init/README.md`) and R15's seed-1 read before it:

- final passes (p17) on full fold-1 val (794 recordings, 59 recordists), scored on CPU with `model.score_split`'s
  loaders, which rebuild the cricket head from run.json; both runs match the trainer's val files within 3e-5 °C. The
  tm_T0 predictions come from the xd_TI1 read, the same scorer and population;
- recordist-balanced MAE (mean absolute error), d = xd_CK1 minus tm_T0 in °C (negative favours xd_CK1), paired
  recordist bootstrap, 2,000 draws;
- cricket val: Gryllidae, Trigonidiidae and Gryllotalpidae.

## Seed 1 result (`scores_CK1.json`)

| Population | Recordings, recordists | T0 recordist-balanced | CK1 recordist-balanced | d recordist-balanced | d pooled |
|---|---|---|---|---|---|
| cricket val | 325, 28 | 3.082 | 3.051 | -0.031 (-0.340 to +0.282) | -0.007 (-0.194 to +0.126) |
| cricket without Poveda | 129, 27 | 3.076 | 3.044 | -0.032 (-0.371 to +0.273) | -0.019 (-0.276 to +0.158) |
| non-cricket val | 469, 43 | 3.514 | 3.688 | +0.174 (-0.442 to +0.787) | -0.061 (-0.206 to +0.118) |
| all val | 794, 59 | 3.264 | 3.351 | +0.086 (-0.347 to +0.516) | -0.039 (-0.179 to +0.091) |
| all val without Poveda | 351, 58 | 3.258 | 3.346 | +0.088 (-0.359 to +0.511) | -0.056 (-0.219 to +0.151) |

- **Cricket within-species slope:** T0 0.339 (0.048 to 0.414), CK1 0.389 (0.177 to 0.602), d +0.050 (+0.028 to
  +0.223); without Poveda +0.147 (+0.065 to +0.244). On all val: 0.190 against 0.236, d +0.045 (-0.003 to +0.081).
- **True species** fed in: cricket val d -0.017 (-0.281 to +0.255); all val d -0.139 (-0.393 to +0.139).

**Reading (R17, E3).** Cricket d is below zero, and the non-cricket range does not lie wholly above zero, so xd_CK0
runs. The cricket gain is small: -0.03 against the -0.10 that adoption needs. The cricket within-species slope rises
with a range above zero, so the cricket readings track temperature inside a species more closely without lowering
the error. Non-cricket val moves +0.17 and all val +0.09, both with ranges including zero. Adoption after seed 0
also needs the two-pair mean on all val at 0 or lower in point value; seed 1 alone stands at +0.086.

## Seed 0 (`scores_CK0.json`)

xd_CK0: v3_s0's launch line at seed 0 plus `--group-readings Gryllidae,Trigonidiidae,Gryllotalpidae`, against v3_s0.
v3_s0's run.json predates most later settings keys; no key both carry differs, and xd_CK0 adds `group_readings`. The
read repeats the seed-1 method. The v3_s0 predictions come from R15's seed-0 read and equal v3_s0's saved val file;
xd_CK0's match its p17 val file within 3e-5 °C.

| Population | Recordings, recordists | v3_s0 recordist-balanced | CK0 recordist-balanced | d recordist-balanced | d pooled |
|---|---|---|---|---|---|
| cricket val | 325, 28 | 2.707 | 3.150 | +0.443 (+0.013 to +0.908) | +0.316 (+0.134 to +0.841) |
| cricket without Poveda | 129, 27 | 2.693 | 3.149 | +0.456 (+0.006 to +0.955) | +0.625 (+0.211 to +0.928) |
| non-cricket val | 469, 43 | 3.396 | 3.741 | +0.346 (-0.113 to +0.852) | +0.138 (-0.037 to +0.283) |
| all val | 794, 59 | 3.059 | 3.543 | +0.484 (+0.139 to +0.862) | +0.211 (+0.125 to +0.462) |
| all val without Poveda | 351, 58 | 3.051 | 3.542 | +0.490 (+0.139 to +0.876) | +0.322 (+0.125 to +0.525) |

- **Cricket within-species slope:** v3_s0 0.386 (0.124 to 0.619), CK0 0.354 (0.092 to 0.541), d -0.031 (-0.167 to
  +0.055); without Poveda -0.065 (-0.198 to +0.102). On all val: 0.225 against 0.207, d -0.018 (-0.059 to +0.041).
- **True species:** cricket val d +0.418 (-0.076 to +0.943); all val d +0.203 (-0.143 to +0.524).

## Adoption read: both seed pairs (`scores_CK_pairs.json`)

One set of 2,000 recordist draws scores all four runs, so both pairs and their mean share one pairing. The seed-1 pair
reproduces `scores_CK1.json`.

| Measure (recordist-balanced) | Seed 1: CK1 minus T0 | Seed 0: CK0 minus v3_s0 | Mean d |
|---|---|---|---|
| cricket val | -0.031 (-0.340 to +0.282) | +0.443 (+0.013 to +0.908) | +0.206 (-0.117 to +0.518) |
| cricket without Poveda | -0.032 (-0.371 to +0.273) | +0.456 (+0.006 to +0.955) | +0.212 (-0.101 to +0.548) |
| non-cricket val | +0.174 (-0.442 to +0.787) | +0.346 (-0.113 to +0.852) | +0.260 (-0.106 to +0.694) |
| all val | +0.086 (-0.347 to +0.516) | +0.484 (+0.139 to +0.862) | +0.285 (-0.006 to +0.593) |
| all val without Poveda | +0.088 (-0.359 to +0.511) | +0.490 (+0.139 to +0.876) | +0.289 (+0.005 to +0.604) |
| cricket within-species slope | +0.050 (+0.028 to +0.223) | -0.031 (-0.167 to +0.055) | +0.009 (-0.018 to +0.120) |

R17's adoption conditions, one by one:

| Condition | Value | Met |
|---|---|---|
| cricket mean d -0.10 or lower | +0.206 | no |
| cricket mean range excludes zero | -0.117 to +0.518 | no |
| both cricket pairs negative | -0.031, +0.443 | no |
| cricket mean without Poveda of the same sign | +0.212 | no |
| cricket within-species slope not lower in point value | mean +0.009 (seed 1 +0.050, seed 0 -0.031) | yes on the mean, no at seed 0 |
| non-cricket mean range not wholly above zero | -0.106 to +0.694 | yes |
| all val mean d 0 or lower in point value | +0.285 | no |

**Reading (R17).** Five of the seven conditions fail, the four on cricket error among them. xd_CK0 scores worse than
v3_s0 on cricket val with a range wholly above zero, and on all val by +0.484, also wholly above zero. The seed-1
rise in the cricket slope does not repeat at seed 0. R17 rejects the arm; v3_s0 stays the temperature model.

## Seed 0 through NZ4's posterior (description, outside R17)

xd_CK0 and v3_s0 read through NZ4's species posterior (the mean of xd_NZ0 to xd_NZ3's final-pass posteriors), with
the method of the posterior-swap read: per-group readings from a forward pass on CPU, the recording-level NZ4
posterior, T per group from the reader's A, slope and readings, averaged over the recording's groups. CK0's readout
sends the posterior's cricket part (30 classes) to its cricket readings and the rest to the shared ones. Rebuilt
from the per-group values, each reader's own read matches its scored T within 2e-5 °C.

| Population | v3_s0 own | v3_s0 via NZ4 | CK0 own | CK0 via NZ4 | CK0 minus v3_s0, own | CK0 minus v3_s0, via NZ4 |
|---|---|---|---|---|---|---|
| all val (794, 59) | 3.059 | 3.036 | 3.543 | 3.263 | +0.484 (+0.139 to +0.862) | +0.227 (-0.112 to +0.558) |
| without Poveda (351, 58) | 3.051 | 3.031 | 3.542 | 3.261 | +0.490 (+0.139 to +0.876) | +0.230 (-0.112 to +0.573) |
| cricket val (325, 28) | 2.707 | 2.751 | 3.150 | 3.131 | +0.443 (+0.013 to +0.908) | +0.380 (-0.076 to +0.848) |
| non-cricket val (469, 43) | 3.396 | 3.292 | 3.741 | 3.349 | +0.346 (-0.113 to +0.852) | +0.057 (-0.328 to +0.446) |

NZ4's posterior changes CK0's all-val error by -0.280 (-0.558 to -0.018), almost all of it on non-cricket val
(-0.392), and v3_s0's by -0.023. Through NZ4 the CK0 gap to v3_s0 shrinks to +0.227 on all val, but on cricket val
it is still +0.380: the cricket loss comes from CK0's cricket readings, not from its species posterior.

## Files

- `scores_CK1.json`: seed 1, counts and metrics for every population and pair, and the R17 stop conditions.
- `scores_CK0.json`: seed 0, the same measures against v3_s0.
- `scores_CK_pairs.json`: both pairs and their mean on one set of draws, the adoption conditions, and the NZ4
  posterior contrast.
