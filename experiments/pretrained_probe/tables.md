# Frozen-feature probe: tables

Top-1 in percent with 95% recordist-bootstrap ranges (2,000 draws, the same draws for every model, Poveda as one
recordist). Cells are pooled, species-balanced and recordist-balanced top-1. Models and parts are defined in
[README.md](README.md).

## Port check with the AudioSet head

527 classes; the checkpoint stores no class names. The names follow the published AudioSet class index and were
not checked against a file: 126 Insect, 127 Cricket, 137 Music, 500 Silence, 501 Sine wave.

| Input (first 10 s, native audio) | Top classes by index (probability) |
|---|---|
| ECO1146 Omocestus rufipes | 127 (0.61), 126 (0.59), 514 (0.12) |
| ECO39121 Stenobothrus nigromaculatus | 126 (0.87), 128 (0.79), 127 (0.79) |
| ECO40156 Bicolorana bicolor | 127 (0.80), 126 (0.71), 125 (0.09) |
| ECO1662 Pteronemobius heydenii | 124 (0.21), 72 (0.17), 127 (0.13) |
| ECO37382 Pseudochorthippus parallelus | 500 (0.09), 72 (0.09), 510 (0.09), 126 (0.08) |
| ECO776 Chorthippus vagans | 72 (0.09), 137 (0.09), 126 (0.06) |
| ECO37258 Omocestus rufipes | 300 (0.17), 0 (0.16), 64 (0.10) |
| ECO778 Chorthippus vagans | 0 (0.54), 72 (0.18), 510 (0.16) |
| silence | 500 (0.39), 137 (0.11) |
| white noise | 513 (0.54), 515 (0.51), 520 (0.33) |
| 440 Hz tone | 501 (0.58), 393 (0.07) |

## Part A: what the approximation costs (ECO-train, 2,887 recordings, 5 recordist folds, l2 1e-3)

Plain cross-entropy:

| Model and input | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14, native | 21.3 [15.9, 27.3] | 12.3 [10.6, 20.2] | 17.6 [11.8, 24.6] |
| PANNs Cnn14, approximated | 19.5 [14.1, 26.2] | 11.3 [9.5, 17.3] | 21.3 [12.5, 32.2] |
| approximated minus native | -1.8 [-2.8, +0.6] | -0.9 [-4.3, +0.2] | +3.7 [-4.3, +13.5] |
| ResNet-18 on log-mel, native | 20.3 [15.8, 26.3] | 12.3 [10.2, 18.0] | 17.2 [10.1, 26.1] |
| ResNet-18 on log-mel, approximated | 20.1 [15.1, 27.2] | 11.6 [9.6, 17.8] | 17.8 [11.1, 26.2] |
| approximated minus native | -0.2 [-1.5, +2.6] | -0.8 [-2.1, +1.2] | +0.5 [-4.3, +5.5] |
| ResNet-18, v3 input | 23.7 [17.7, 30.9] | 14.0 [9.9, 21.4] | 19.3 [10.8, 29.2] |
| PANNs native minus ResNet-18 v3 input | -2.4 [-5.3, +1.7] | -1.7 [-4.2, +4.1] | -1.7 [-11.5, +7.4] |

## Part B: fit on fold-1 train, score fold-1 val

Linear classifier, plain cross-entropy (l2: Cnn14 1e-4, both ResNet-18 1e-3, random 1e-4):

| Model | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14 | 25.2 [16.9, 35.2] | 14.8 [11.7, 22.8] | 29.1 [19.5, 39.7] |
| ResNet-18, v3 input | 34.9 [25.4, 45.8] | 27.6 [24.5, 35.5] | 38.7 [28.5, 48.8] |
| ResNet-18, same log-mel | 24.9 [16.6, 37.0] | 17.4 [13.5, 27.6] | 36.1 [25.5, 47.1] |
| random Cnn14 | 15.0 [7.2, 18.3] | 8.7 [4.4, 14.7] | 14.7 [8.1, 22.5] |
| PANNs minus ResNet-18, v3 input | -9.7 [-14.3, -4.9] | -12.7 [-17.3, -8.9] | -9.6 [-21.9, +3.5] |
| PANNs minus ResNet-18, same log-mel | +0.3 [-5.1, +2.9] | -2.6 [-7.4, +0.7] | -7.0 [-16.9, +1.8] |
| PANNs minus random Cnn14 | +10.2 [+6.5, +20.0] | +6.2 [+4.7, +11.4] | +14.5 [+6.1, +23.6] |

Linear classifier, class-balanced cross-entropy (l2: 1e-2, 1e-3, 1e-2, 1e-5):

| Model | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14 | 21.0 [14.4, 23.8] | 13.2 [9.8, 18.8] | 21.8 [13.2, 31.5] |
| ResNet-18, v3 input | 33.8 [23.4, 39.4] | 28.4 [24.8, 33.1] | 33.2 [23.9, 42.7] |
| ResNet-18, same log-mel | 18.5 [10.9, 22.6] | 14.2 [9.3, 19.8] | 17.9 [9.8, 26.2] |
| random Cnn14 | 14.7 [6.3, 17.9] | 8.1 [4.3, 13.4] | 13.2 [6.9, 21.1] |
| PANNs minus ResNet-18, v3 input | -12.7 [-19.6, -5.2] | -15.2 [-19.3, -9.4] | -11.4 [-22.8, +0.1] |
| PANNs minus ResNet-18, same log-mel | +2.5 [-2.8, +6.2] | -1.0 [-4.9, +3.7] | +3.9 [-5.0, +13.6] |
| PANNs minus random Cnn14 | +6.3 [+4.2, +11.4] | +5.1 [+2.9, +8.8] | +8.6 [+0.7, +17.2] |

Without Poveda (351 recordings, 58 recordists), PANNs minus ResNet-18:

| Comparison | Loss | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|---|
| v3 input | plain | -9.1 [-15.8, -3.4] | -12.8 [-18.2, -7.9] | -9.6 [-22.1, +3.6] |
| v3 input | balanced | -12.5 [-21.4, -3.1] | -15.0 [-20.4, -8.2] | -11.4 [-23.2, +0.7] |
| same log-mel | plain | -0.3 [-6.9, +3.7] | -3.8 [-8.7, +0.4] | -7.1 [-16.8, +2.1] |
| same log-mel | balanced | +1.7 [-4.2, +8.0] | -1.1 [-6.3, +4.6] | +3.9 [-5.1, +13.4] |

MLP probe (one hidden layer of 512, same l2), PANNs minus ResNet-18 on fold-1 val:

| Comparison | Loss | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|---|
| v3 input | plain | -6.8 [-11.8, -2.5] | -11.3 [-15.4, -4.9] | -6.9 [-20.0, +7.1] |
| v3 input | balanced | -15.5 [-20.6, -8.7] | -15.5 [-19.2, -9.3] | -12.1 [-23.2, -1.1] |
| same log-mel | plain | +3.5 [-3.8, +5.6] | -1.3 [-6.1, +2.9] | -2.2 [-9.4, +5.1] |
| same log-mel | balanced | +1.4 [-0.5, +4.9] | +0.8 [-2.0, +5.7] | +1.3 [-5.5, +8.7] |

## Part C: the fold-1 train classifiers on ECO-train, no refit

Approximated input (the input the classifiers were fitted on), plain cross-entropy:

| Model | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14 | 17.1 [14.6, 20.8] | 11.5 [10.0, 18.5] | 10.7 [6.6, 15.5] |
| ResNet-18, v3 input | 28.0 [19.3, 37.1] | 20.6 [12.7, 27.4] | 15.2 [10.1, 21.4] |
| ResNet-18, same log-mel | 20.1 [14.3, 27.3] | 14.5 [12.1, 19.7] | 11.4 [6.8, 17.1] |
| random Cnn14 | 12.3 [8.8, 15.6] | 6.8 [5.8, 10.5] | 10.0 [4.5, 17.5] |
| PANNs minus ResNet-18, v3 input | -10.8 [-18.7, -2.8] | -9.1 [-13.3, +0.4] | -4.5 [-10.5, +0.9] |
| PANNs minus ResNet-18, same log-mel | -3.0 [-8.3, +1.2] | -3.0 [-4.5, +1.1] | -0.7 [-5.1, +3.5] |

Native input, same classifiers:

| Model | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14, native log-mel | 3.2 [1.8, 4.0] | 2.2 [1.2, 3.5] | 2.1 [0.8, 3.9] |
| ResNet-18, native log-mel | 10.5 [8.2, 12.8] | 6.8 [5.7, 8.8] | 6.7 [3.4, 11.3] |
| ResNet-18, v3 input (unchanged) | 28.0 | 20.6 | 15.2 |

## Part D: combined train (fold-1 train plus ECO-train), score fold-1 val

Plain cross-entropy:

| Model | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14 | 29.8 [20.7, 39.5] | 17.5 [14.3, 26.0] | 35.1 [25.1, 46.0] |
| ResNet-18, v3 input | 38.2 [27.2, 47.2] | 29.3 [25.8, 37.4] | 40.0 [29.6, 50.3] |
| ResNet-18, same log-mel | 28.1 [19.9, 39.3] | 18.0 [14.3, 28.1] | 33.2 [23.2, 44.2] |
| random Cnn14 | 17.0 [8.1, 20.6] | 9.8 [5.5, 15.5] | 13.5 [7.2, 20.3] |
| PANNs minus ResNet-18, v3 input | -8.3 [-10.9, -3.0] | -11.8 [-16.1, -6.4] | -4.9 [-15.5, +6.8] |
| PANNs minus ResNet-18, same log-mel | +1.8 [-2.1, +3.4] | -0.5 [-3.7, +2.4] | +1.9 [-6.5, +10.8] |

## Subsets of fold-1 val (plain cross-entropy)

| Val subset | PANNs Cnn14 | ResNet-18, v3 input | ResNet-18, same log-mel | PANNs minus v3 input (pooled) |
|---|---|---|---|---|
| high (206 recordings, 34 species) | 5.3 / 2.7 / 4.4 | 33.5 / 25.7 / 33.4 | 9.2 / 6.1 / 10.3 | -28.2 [-35.1, -13.4] |
| other (588 recordings, 57 species) | 32.1 / 22.1 / 37.2 | 35.4 / 28.6 / 40.1 | 30.4 / 24.2 / 43.2 | -3.2 [-9.8, +0.6] |
