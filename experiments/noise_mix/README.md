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

## Seed 2 and the R18 adoption read (xd_NZ2)

xd_NZ2 is xd_N1c's launch line (seed 2) plus `--noise-mix data/.cache/noise_d9`; the run.json settings differ from
xd_N1c's in the noise mix alone. **Verdict: ADOPT** on R18's bar, the E5 mean of seeds 1 and 2. Seed 2 alone misses
the seed-1 conditions' species-balanced range by 0.4 points (below).

### Seed-2 pair, read as xd_NZ1

Val (794 recordings, 59 recordists; both runs reproduce their history.jsonl top-1, xd_N1c its 65.7):

| Top-1 | xd_N1c | xd_NZ2 | d | range | without Poveda (351, 58) |
|---|---|---|---|---|---|
| Species-balanced | 65.7 | 69.6 | **+3.9** | -0.4 to +6.5 | +3.2 (-1.4 to +7.4) |
| Pooled | 75.6 | 78.3 | +2.8 | +1.2 to +5.7 | +3.4 (+0.4 to +6.3) |
| Recordist-balanced | 76.4 | 83.0 | +6.5 | +1.2 to +12.7 | +6.6 (+1.2 to +13.5) |

Dev (422 recordings, 203 units; species_s0's prior). xd_N1c's logits come from
`experiments/expand_data/dev_scores6.npz`: its last.pt predates the file, the inat cache fingerprints of the xd_NZ2
read match the file's, and the two runs' log priors match exactly.

| species_s0's prior | xd_N1c | xd_NZ2 | d | range |
|---|---|---|---|---|
| Unit-balanced top-1, all files | 87.0 | 88.8 | **+1.8** | -1.4 to +5.3 |
| Lossless (141 recordings, 58 units) | 85.0 | 84.8 | -0.2 | -8.8 to +9.0 |
| Lossy (281 recordings, 159 units) | 87.5 | 90.0 | +2.5 | -0.7 to +6.1 |

Against the seed-1 conditions: the species-balanced range includes zero (not met); pooled and recordist-balanced
ranges do not lie wholly below zero (met); the dev range does not lie wholly below zero (met).

### E5 mean of seeds 1 and 2

`experiments/ensembles/ensemble_pair.py` with `--a xd_N1b,xd_N1c --b xd_NZ1,xd_NZ2`, as `pair_results3.json` reads
its three pairs: one set of 2,000 recordist draws scores every column, and d is mean_B minus mean_A, the mean of the
two pair differences. The dev read uses the same columns with score_dev's observer-unit draws, species_s0's prior
and D37's exclude list.

| Measure | Seed 1 | Seed 2 | Mean d | range | without Poveda |
|---|---|---|---|---|---|
| Val species-balanced | +5.0 | +3.9 | **+4.4** | +0.7 to +7.1 | +5.3 (+0.9 to +7.6) |
| Val pooled | +1.3 | +2.8 | +2.0 | +0.8 to +5.9 | +3.6 (+0.7 to +6.8) |
| Val recordist-balanced | +5.3 | +6.5 | +5.9 | +2.1 to +10.4 | +6.0 (+2.2 to +10.7) |
| Dev unit-balanced | +0.9 | +1.8 | +1.3 | -0.6 to +3.5 | |

- E5's "shown better": mean d +4.4, past +2.0; range excluding zero; both pairs positive; +5.3 without Poveda.
  Every condition holds.
- R18's text runs xd_NZ2 "under the same conditions" as seed 1, and its stated rate (seeds 1 and 2 together about
  0.1% with no effect, the square of seed 1's 3%) assumes each seed counts alone. Seed 2 alone does not count: its
  species-balanced range reaches -0.4. The adoption bullet sets the mean as the bar, and the mean meets it.

### Replacement (R14, third bullet)

R18 names R14's third bullet for replacement: "An adopted variant's three-seed average replaces the current model only
if it is not lower in point value on dev and on val (R10's method); otherwise the model stays until the variant has
as many seeds as the model has members." The current model is xd_N1 (D40, R12). The three-seed average of xd_NZ0,
xd_NZ1 and xd_NZ2 (the plain mean of probabilities, `ensemble_pair.py --a xd_N1,xd_N1b,xd_N1c --b
xd_NZ0,xd_NZ1,xd_NZ2`):

| | xd_N1 | Expanded three-seed average | Noise-mix three-seed average |
|---|---|---|---|
| Val species-balanced top-1 | 63.6 | 67.8 | **72.0** |
| Val species-balanced, without Poveda | 62.0 | 63.9 | 70.0 |
| Dev unit-balanced top-1 | 86.1 | 86.9 | **89.5** |

The noise-mix average is not lower on val or on dev. It replaces xd_N1 only if R19's deciding seed counts. Against the expanded
three-seed average it gains +4.2 species-balanced on val (range +0.9 to +7.4) and +2.6 unit-balanced on dev (range -0.3 to +5.5). The
average of xd_NZ1 and xd_NZ2 alone scores 71.4 on val and 88.2 on dev, also above xd_N1.

## Files

- `scores_NZ0.json`: counts, measures and ranges for both reads, the gate values and the verdict.
- `scores_NZ1.json`: the same for xd_NZ1 against xd_N1b, with R18's three conditions.
- `scores_NZ2.json`: the same for xd_NZ2 against xd_N1c.
- `scores_NZ_pairs.json`: the two-pair adoption read, its conditions, and the three-seed replacement read.
