# Cheap checks: prior strength at decision time, and native sample rate

Two quick checks on saved validation predictions. First question: would a weaker species prior at decision
time help naming? Short answer: no reliable gain, because once the prior strength comes from held-out recordists
the gain is under one point. Second question: does the recording's native sample rate matter? No effect is visible,
since every contrast range spans zero.

No training and no new inference: both checks use saved fold-1 val predictions on CPU. This describes development
data; nothing here selects a model or a setting. Code: `experiments/cheap_reads/cheap_reads.py` (tests: `tests/test_cheap_reads.py`).
Numbers: `results.json`.

    nice -n 10 uv run --offline python -m experiments.cheap_reads.cheap_reads

Population: fold-1 val, 794 recordings, 59 recordists (every "Poveda" name counted as one; Poveda holds 443
recordings), 91 species. Ranges are 95% from 2,000 recordist-bootstrap draws (seed 0), paired within a table.
Use neither the locked test set nor ECO-test.

## Gate

Both checks first reproduce these (tolerance half a rounding step; MAE is the mean absolute error):

| network | measure | reference | got |
|---|---|---|---|
| species_s0 | top-1 pooled | 70.4 | 70.40 |
| species_s0 | top-1 species-balanced | 60.7 | 60.72 |
| species_s0 | top-1 recordist-balanced | 70.5 | 70.47 |
| v3_s0 | temperature MAE recordist-balanced | 3.059 °C | 3.0589 °C |

## Check 1: strength of the species prior at decision time

Naming is argmax(logits + tau * log_prior); the networks train and score at tau = 1. Full val, top-1 in
points, the difference from tau = 1 in brackets with its paired range.

species_s0:

| tau | pooled | species-balanced | recordist-balanced |
|---|---|---|---|
| 0 | 67.1 (-3.3 [-8.2, -1.5]) | 58.3 (-2.4 [-4.6, -0.4]) | 64.8 (-5.7 [-13.0, +1.0]) |
| 0.25 | 69.4 (-1.0 [-4.0, +0.6]) | 59.9 (-0.8 [-1.9, +2.1]) | 69.7 (-0.8 [-5.5, +4.3]) |
| 0.5 | 70.5 (+0.1 [-2.0, +1.1]) | 61.4 (+0.6 [-0.5, +2.9]) | 69.9 (-0.6 [-5.3, +4.5]) |
| 0.75 | 70.7 (+0.2 [-0.9, +1.4]) | 61.1 (+0.4 [-0.2, +2.6]) | 72.4 (+1.9 [-0.1, +5.7]) |
| 1 | 70.4 | 60.7 | 70.5 |

naming_s0:

| tau | pooled | species-balanced | recordist-balanced |
|---|---|---|---|
| 0 | 65.5 (+0.2 [-2.5, +2.9]) | 55.4 (-0.3 [-1.4, +0.6]) | 67.0 (-1.0 [-3.0, +0.4]) |
| 0.25 | 66.5 (+1.3 [-0.6, +2.9]) | 56.7 (+1.0 [-0.7, +2.4]) | 67.5 (-0.5 [-2.4, +0.9]) |
| 0.5 | 66.4 (+1.1 [+0.0, +2.4]) | 56.7 (+1.0 [-0.6, +2.5]) | 67.5 (-0.4 [-2.4, +0.8]) |
| 0.75 | 65.7 (+0.5 [-0.3, +1.4]) | 56.0 (+0.2 [-0.1, +1.9]) | 68.0 (+0.1 [-0.0, +0.3]) |
| 1 | 65.2 | 55.7 | 67.9 |

S1 final pass (tm_S1 p17):

| tau | pooled | species-balanced | recordist-balanced |
|---|---|---|---|
| 0 | 66.9 (-3.8 [-8.1, -2.0]) | 54.4 (-5.0 [-7.9, -2.7]) | 66.5 (-5.3 [-12.4, +1.4]) |
| 0.25 | 69.4 (-1.3 [-3.2, +0.9]) | 59.2 (-0.2 [-2.6, +2.9]) | 71.6 (-0.2 [-7.2, +6.7]) |
| 0.5 | 70.3 (-0.4 [-1.6, +1.7]) | 60.0 (+0.7 [-1.6, +2.5]) | 73.5 (+1.6 [-0.7, +5.6]) |
| 0.75 | 70.0 (-0.6 [-2.2, +0.0]) | 59.0 (-0.3 [-2.4, +0.7]) | 73.1 (+1.2 [-1.0, +5.1]) |
| 1 | 70.7 | 59.4 | 71.9 |

Picking the best tau on the full val is selection on val, so the fair number is the cross-fitted one: 200
random halvings of val's recordists; tau chosen on one half (ties go to the tau nearest 1), scored on the other,
halves swapped, the two gains averaged per split. Gain over tau = 1 in points, share of splits with a positive
gain.

| network | tau chosen by | gain, measure that chose it | share positive | most chosen tau |
|---|---|---|---|---|
| species_s0 | species-balanced | +0.36 | 60% | 0.5 (55%), 0.75 (38%) |
| species_s0 | recordist-balanced | +0.88 | 52% | 0.75 (75%) |
| naming_s0 | species-balanced | +0.22 | 54% | 0.5, 0.25, 0.75 (about a third each) |
| naming_s0 | recordist-balanced | -0.54 | 16% | 0.75 (55%) |
| S1 p17 | species-balanced | -0.44 | 17% | 0.5 (44%), 1 (37%) |
| S1 p17 | recordist-balanced | -0.22 | 32% | 0.5 (55%) |

Summary: tau = 0 (no prior) is clearly worse for species_s0 and S1 on pooled and species-balanced top-1. Between
0.5 and 1 the curve is flat within its ranges for every network. Once tau comes from held-out recordists, the
gain is under one point: positive for species_s0, mixed for naming_s0 and negative for S1. A weaker prior does
not give a reliable species-balanced gain. This is description only.

Skip temperature (v3_s0): T = p @ A + ((p @ slope) * r) per group of song windows, then averaged over the
recording's groups. The saved file holds only T, T_true and the group-averaged logits (no r, no per-group
logits), so recomputing T at another tau needs the network to run again.

## Check 2: native sample rate, train vs val

Shares by recording, from the v3 cache index (the networks' train and val parts), checked against
`data/decoded.csv` (0 mismatches; no recording below 44.1 kHz):

| part | recordings | at 44.1 or 48 kHz | share |
|---|---|---|---|
| train | 7,594 | 1,175 | 15.5% |
| val | 794 | 564 | 71.0% |

Both reported shares hold. Poveda's 443 val recordings are all low-rate (440 at 44.1, 3 at 48 kHz), so
Poveda makes up 79% of val's low-rate group.

On val, species_s0 naming (tau = 1) and v3_s0 temperature by group (low = 44.1/48 kHz, high = above 48 kHz):

| group | recordings | recordists | species | top-1 recordist-bal. | top-1 species-bal. | top-1 pooled | MAE recordist-bal. °C |
|---|---|---|---|---|---|---|---|
| low | 564 | 42 | 61 | 68.9 [56.0, 80.6] | 64.9 [54.6, 73.8] | 70.7 [63.9, 80.0] | 2.90 [2.19, 3.73] |
| high | 230 | 25 | 62 | 72.7 [58.2, 86.2] | 55.5 [49.3, 74.0] | 69.6 [55.7, 83.8] | 3.19 [2.52, 3.97] |
| high minus low | | | | +3.8 [-14.4, +21.8] | -9.4 [-18.6, +11.2] | -1.2 [-16.4, +13.0] | +0.29 [-0.77, +1.32] |

(8 recordists record in both groups.)

Contrast high minus low, three ways:

| measure | all val | without Poveda | within species (all val) | within species (without Poveda) | label |
|---|---|---|---|---|---|
| top-1, recordist-balanced (within species: per-species mean) | +3.8 [-14.4, +21.8] | +3.9 [-15.3, +21.9] | -5.7 [-21.2, +19.4] | -5.2 [-22.2, +22.1] | description |
| MAE °C, recordist-balanced (within species: per-species mean) | +0.29 [-0.77, +1.32] | +0.30 [-0.82, +1.32] | -0.14 [-0.97, +0.65] | +0.08 [-1.05, +0.77] | description |

Within species: 32 species have val recordings in both groups (413 recordings; 182 of the 275 low-rate ones
there are Poveda's); 28 species without Poveda (212 recordings).

Summary: no rate effect is visible on val. Every contrast range spans zero by a wide margin, and the
within-species contrast has the opposite sign to the pooled one for both naming and temperature. Both are
description only (range includes zero; sign differs within species).

## Caveats

- One fold, one val set; the cross-fit removes the selection bias of choosing tau on val but not the dependence
  on this val's 59 recordists.
- Rate tangles with recordist and species: Poveda alone is 79% of the low group, and only 8 recordists span
  both groups. The within-species contrast controls species, not recordist, and its ranges are wide.
- The rate groups are by native rate only. A 44.1 or 48 kHz recording cannot fill the v3 network's ultrasound
  envelope channels (16 to 128 kHz), so a group difference could come from that input, from recorder kind,
  or from who recorded what; this check cannot separate them.
- The tau check changes only the decision; the networks train with the full prior in their posterior.
- Temperature under another tau needs inference; this check skips it.
