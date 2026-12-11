# A cricket readings head for temperature, seed 1 (xd_CK1)

**Question.** Does a second set of 16 readings for the cricket classes lower temperature error on cricket val
without costing the other classes?

**Answer at seed 1.** On cricket val xd_CK1 scores 3.051 °C recordist-balanced against tm_T0's 3.082: d -0.031
(-0.340 to +0.282). The non-cricket range (-0.442 to +0.787) includes zero. Neither stop condition of R17 fires.
**Verdict: CONTINUE** to seed 0 (xd_CK0).

## Arm (notes/DECISIONS.md R17)

- xd_CK1: T0's launch line at seed 1 plus `--group-readings Gryllidae,Trigonidiidae,Gryllotalpidae`. The readout
  applies the cricket readings to the posterior's cricket part and the shared readings to the rest, so all 203
  classes keep a temperature.
- Comparison: tm_T0, T0's recipe at seed 1. The two run.json settings differ in `group_readings` alone; the code
  fingerprint differs.

## Read

The method copies the xd_TI1 read (`experiments/temp_init/README.md`) and R15's seed-1 read before it:

- final passes (p17) on full fold-1 val (794 recordings, 59 recordists), scored on CPU with `model.score_split`'s
  loaders, which rebuild the cricket head from run.json; both runs match the trainer's val files within 3e-5 °C. The
  tm_T0 predictions come from the xd_TI1 read, the same scorer and population;
- recordist-balanced MAE, d = xd_CK1 minus tm_T0 in °C (negative favours xd_CK1), paired recordist bootstrap, 2,000
  draws;
- cricket val: Gryllidae, Trigonidiidae and Gryllotalpidae.

## Result (`scores_CK1.json`)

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

## Files

`scores_CK1.json`: counts and metrics for every population and pair above, and the R17 stop conditions.
