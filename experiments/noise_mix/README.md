# Noise mixing at seed 0 (xd_NZ0)

xd_NZ0 is xd_N1c's launch line at seed 0 with stationary noise mixed into training windows (D9: `--noise-mix`, P_MIX
0.35, target song level 14.7 to 23.0 dB). Read it against xd_N1 under R14's seed-0 gate. **Verdict: STOP.** The dev
difference is +0.9 points, under the +1.0 the gate needs.

## Rule (notes/DECISIONS.md R14)

- Dev: unit-balanced top-1 (score_dev's `recordist_top1`) on the iNaturalist dev part, species_s0's prior on both
  networks, D37's exclude list. d = xd_NZ0 minus xd_N1, paired observer-unit bootstrap, 2,000 draws.
- Val: fold-1 val species-balanced top-1, d = xd_NZ0 minus xd_N1, paired recordist bootstrap, 2,000 draws (E5).
- Seed 0 continues only if dev d is +1.0 or more and the val range is not wholly below zero.

## Dev (422 recordings, 203 units, 52 species)

xd_N1's and species_s0's per-recording logits come from `experiments/expand_data/dev_scores6.npz` (same last.pt, same
inat cache fingerprints). Read xd_NZ0 once with `model/score_dev.py` on CPU, join it to them after a check that ids,
labels, units and species list match, and score with `--preds --prior species_s0 --pair n1,nz0 --exclude-ids
experiments/expand_data/dev_exclude_ids.txt`. xd_N1 reproduces its 86.1 (R12).

| species_s0's prior | xd_N1 | xd_NZ0 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 86.1 | 87.0 | **+0.9** | -2.9 to +4.8 |
| Lossless (141 recordings, 58 units) | 84.5 | 84.6 | +0.1 | -9.4 to +10.1 |
| Lossy (281 recordings, 159 units) | 86.1 | 87.8 | +1.6 | -2.4 to +5.6 |
| Species-balanced, all files | 86.4 | 87.8 | +1.4 | -2.5 to +5.4 |
| Pooled, all files | 84.8 | 84.8 | 0.0 | -3.0 to +3.0 |

## Val (794 recordings, 59 recordists)

Final pass of each run (`passes/p17_val.npz`), read with `experiments/ensembles/ensemble_pair.py`'s loading, checks and gate (one
member a side; both reproduce their history.jsonl top-1) and `score_flagship.boot_table`. xd_N1 reproduces 63.6 (R12).

| Top-1 | xd_N1 | xd_NZ0 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 63.6 | 71.8 | **+8.3** | +2.2 to +10.3 | +8.6 (+1.1 to +11.3) |
| Pooled | 73.2 | 75.6 | +2.4 | -0.6 to +5.8 | +2.3 (-1.7 to +7.0) |
| Recordist-balanced | 78.8 | 80.7 | +1.9 | -5.5 to +9.5 | +1.9 (-6.0 to +10.0) |

## Verdict

- Dev d +0.9 (range -2.9 to +4.8): under +1.0. Not met.
- Val d +8.3 (range +2.2 to +10.3), +8.6 without Poveda: not wholly below zero. Met.
- R14 stops the variant at seed 0. Seeds 1 and 2 stay untrained. The val gain is one seed pair on the main measure
  and stays description (E3): R14 judges a recipe variant on the dev set.

## Seed 1 under R18 (xd_NZ1)

xd_NZ1 is xd_N1b's launch line at seed 1 plus `--noise-mix data/.cache/noise_d9`; the two run.json settings differ
in the noise mix alone. R18 reads it against xd_N1b with the methods above. **Verdict: CONTINUE** to xd_NZ2 (seed 2,
against xd_N1c).

### Val (794 recordings, 59 recordists)

Both runs reproduce their history.jsonl top-1, and xd_N1b its 73.6 pooled and 64.6 species-balanced.

| Top-1 | xd_N1b | xd_NZ1 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 64.6 | 69.7 | **+5.0** | +0.9 to +8.5 | +7.4 (+1.8 to +9.3) |
| Pooled | 73.6 | 74.8 | +1.3 | -0.4 to +6.6 | +3.7 (0.0 to +7.9) |
| Recordist-balanced | 74.8 | 80.1 | +5.3 | +0.7 to +11.5 | +5.4 (+0.7 to +11.4) |

### Dev (422 recordings, 203 units, 52 species)

xd_N1b's and species_s0's logits come from `experiments/expand_data/dev_scores6.npz` (same last.pt, same inat cache
fingerprints as the xd_NZ1 read). The join check passes and the two runs' log priors match exactly.

| species_s0's prior | xd_N1b | xd_NZ1 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 85.9 | 86.8 | **+0.9** | -1.7 to +3.5 |
| Lossless (141 recordings, 58 units) | 81.0 | 84.6 | +3.6 | -3.2 to +10.8 |
| Lossy (281 recordings, 159 units) | 87.1 | 87.3 | +0.2 | -2.8 to +3.3 |
| Species-balanced, all files | 86.2 | 87.5 | +1.2 | -2.2 to +4.5 |
| Pooled, all files | 83.7 | 85.1 | +1.4 | -1.0 to +3.9 |

### R18 conditions

- Val species-balanced d +5.0 (range +0.9 to +8.5), +7.4 without Poveda: +2.0 or more, range excluding zero, same
  sign. Met.
- Val pooled d +1.3 (-0.4 to +6.6) and recordist-balanced d +5.3 (+0.7 to +11.5): neither range lies wholly below
  zero. Met.
- Dev d +0.9 (-1.7 to +3.5): the range does not lie wholly below zero. Met.
- All three hold, so xd_NZ2 runs next. Adoption rests on the E5 mean of seeds 1 and 2 (R18): mean d +2.0 or more,
  range excluding zero, both pairs positive. Seed 0 stays out of the pool.

## Files

- `scores_NZ0.json`: counts, measures and ranges for both reads, the gate values and the verdict.
- `scores_NZ1.json`: the same for xd_NZ1 against xd_N1b, with R18's three conditions.
