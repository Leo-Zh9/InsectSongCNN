# ECOSoundSet fine-tune: results (8 Dec 2026)

One joint read of v3, the matched control (`ctrl`: v3's data only, same steps) and the fine-tune (`eco`: v3's
data plus ECO-train), every number with a recordist-bootstrap 95% range; a difference counts only if its range
excludes zero. Raw numbers: `scores.json`. Design and rules: `README.md`. The scoring path reproduced v3
exactly (54.7%, 3.38 °C). Locked test set untouched.

Data that went in: 2,913 ECO-train and 491 ECO-test recordings with song (from 3,853 selected: 402 were too
short for a 5 s window, 1 would not decode, 46 had no song window). ECO-test holds 12 recordists the model
has never heard.

## Verdict: success (the rule set in advance is met)

| Rule | Result |
|---|---|
| ECO-test naming top-1, eco minus ctrl, range excludes zero | **+9.2 points [+7.3, +12.5]**: met |
| Fold-1 val naming not worse | +1.5 [-1.3, +6.0]: met |
| Fold-1 val pooled temperature error not worse | +0.01 °C [-0.19, +0.11]: met |

## Naming on ECO-test (new recordists, new dataset)

| | v3 | ctrl | eco | eco minus ctrl |
|---|---|---|---|---|
| Top-1 | 51.5% | 50.7% | **59.9%** | +9.2 [+7.3, +12.5] |
| Species-balanced | 48.1% | 49.5% | **55.8%** | +6.3 [+4.4, +10.1] |
| Recordist-balanced | 46.4% | 43.2% | **50.8%** | +7.6 [+3.4, +12.2] |
| Top-5 | 74.9% | 73.7% | **81.3%** | +7.5 [+5.7, +12.9] |

The control (more training on the same data) gained nothing (-0.8 points), so the gain is the new data.

## Naming on fold-1 val (xeno-canto, unchanged population)

| | v3 | ctrl | eco | eco minus ctrl |
|---|---|---|---|---|
| Top-1 | 54.7% | 55.7% | 57.2% | +1.5 [-1.3, +6.0] |
| Species-balanced | 44.4% | 45.6% | **50.4%** | +4.8 [+0.7, +8.6] |
| Recordist-balanced | 55.2% | 56.1% | 60.3% | +4.2 [-1.8, +11.0] |
| Top-5 | 78.6% | 79.1% | 81.9% | +2.8 [-0.4, +3.9] |

## Temperature on fold-1 val (error in °C, lower is better)

| | v3 | ctrl | eco | eco minus ctrl |
|---|---|---|---|---|
| Pooled | 3.38 | 3.40 | 3.42 | +0.01 [-0.19, +0.11] |
| Species-balanced | 3.60 | 3.61 | 3.50 | -0.11 [-0.31, +0.06] |
| Recordist-balanced | 3.06 | 3.20 | 3.11 | -0.09 [-0.39, +0.20] |
| Within-species slope | 0.23 | 0.23 | 0.25 | +0.02 [-0.02, +0.09] |

No detectable change: every range includes zero. ECO-test temperature is description only (too few labelled recordists for a verdict): Forstmeier
(234 recordings) 4.46 / 4.44 / 4.37 °C for v3 / ctrl / eco against 4.58 for the species-mean baseline;
Burdzicki (28) 5.02 / 4.89 / 5.25 against 3.99.

## What it means

- More recordists help naming, as the per-species table predicted: a large gain on the new recordists and a
  smaller one on xeno-canto, mostly for species-balanced accuracy (rarer species).
- Temperature did not move in this fine-tune (eco minus ctrl: pooled +0.01 [-0.19, +0.11], recordist-balanced
  -0.09 [-0.39, +0.20]). That is inconclusive, not a demonstration that more data cannot help temperature: only
  744 ECO-train recordings carry an air temperature. The earlier read this was compared with showed that the
  true species fed into v3's reader moved its error little; a reader trained on better probabilities was not
  tested. (Corrected 9 Dec 2026: an earlier version said naming is not what limits temperature.)
- The split-network experiment (`experiments/split_networks/`) found a second, larger naming lever: removing the
  temperature loss from the shared network gave +10.6 points on fold-1 val. Whether the two gains add up was
  not tested here. The combined run (`experiments/species_specialist/`, naming-only plus ECO-train) reached
  70.4% on fold-1 val, +5.2 points over naming-only alone; that step also brought more steps per pass, a
  combined prior and BatchNorm on the combined mix, with one seed each. (Corrected: an earlier version called
  the two levers independent.)
