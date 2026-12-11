# Frozen-feature probe: AudioSet Cnn14 against ImageNet ResNet-18

Question: does a frozen audio-pretrained network (PANNs Cnn14, pretrained on AudioSet) give better features for
naming species on new recordists than a frozen ImageNet ResNet-18? No network is trained here. Each model is run
once, frozen, over every recording; a linear classifier (and a small MLP) is fitted on the per-recording
embeddings.

Code: `model/pretrained_probe.py`, `model/panns_convert.py`, `tests/test_pretrained_probe.py`. Numbers:
`results.json`. Logs: `logs/`.

## Answer

**No.** Frozen Cnn14 features are not better than frozen ImageNet ResNet-18 features on any population here.

- Against the ResNet-18 fed this project's network input, Cnn14 is lower on fold-1 val by 9.7 points pooled top-1
  [range -14.3, -4.9] and 12.7 points species-balanced [-17.3, -8.9]. **Finding** (range excludes zero, same
  sign without Poveda, same sign on ECO-train). Recordist-balanced: -9.6 [-21.9, +3.5], **description**.
- Against the same ResNet-18 fed the same log-mel as Cnn14, the difference is +0.3 [-5.1, +2.9] pooled,
  -2.6 [-7.4, +0.7] species-balanced, -7.0 [-16.9, +1.8] recordist-balanced. **Description**: on equal input the
  two backbones are not told apart.
- So the gap in the first comparison is mostly the input, not the backbone. Cnn14's input stops at 14 kHz. On
  the 34 val species that sing mainly above 14 kHz Cnn14 names 5.3% of recordings and the v3-input ResNet-18
  33.5%; on the other 57 species the gap is -3.2 [-9.8, +0.6] pooled.
- With native audio (ECO-train, cross-validated by recordist, no approximation anywhere) Cnn14 reaches 21.3%
  pooled and the v3-input ResNet-18 23.7%: -2.4 [-5.3, +1.7]. Description, and again no advantage for Cnn14.

A frozen probe can't show whether fine-tuning Cnn14 would work, in either direction. What it does show is that,
as frozen features, Cnn14's AudioSet weights gave no head start over ImageNet weights here, and that its 32 kHz
input discards the band that separates many of the class species.

For scale, the fully fine-tuned networks reach 70.4 / 60.7 / 70.5 (species_s0, trained on fold-1 train plus
ECO-train) and 65.2 / 55.7 / 67.9 (naming_s0, fold-1 train only) pooled / species-balanced / recordist-balanced
top-1 on fold-1 val. Every frozen probe below is 20 points or more under them.

## What was run

**Populations.** Fold-1 train (7,594 recordings, 203 species, 26 recordists), fold-1 val (794 recordings, 91
species, 59 recordists; Poveda has 443), ECO-train (2,913 recordings with a song window, 99 species all present
in fold-1 train, 34 recordists, none of them in fold-1 train). Locked-test recordings and ECO-test recordings are
never used: the code takes fold-1 ids from the train and val parts only and skips every ECO index row that is not
ECO-train as it reads the files.

**Models, all frozen, BatchNorm at its stored statistics.**

| Name | Network | Input | Embedding |
|---|---|---|---|
| PANNs Cnn14 | Cnn14, AudioSet weights | log-mel, 64 bins, 50 Hz to 14 kHz | 2048, fc1 output after ReLU |
| ResNet-18, v3 input | ImageNet ResNet-18, built as `flagship.Flagship` builds it | 2 x 129 x 410 pooled spectrogram windows, the cache's standardisation | 512, global average of layer4 |
| ResNet-18, same log-mel | ImageNet ResNet-18, conv1's RGB filters summed (equal to repeating the channel) | the log-mel Cnn14 gets, standardised by one train mean and std | 512, global average of layer4 |
| random Cnn14 | Cnn14 with PANNs' initialisation, seed 0 | the log-mel Cnn14 gets | 2048 |

**Segments.** Every model sees the same audio: a recording's song windows (the v3 cache rows, at most 12 windows
of 5 s from its first 60 s). The log-mel models get adjacent song windows joined in pairs into 10 s segments; a
window without an adjacent partner is a 5 s segment. The v3-input ResNet-18 gets the windows one by one, as v3
does. A recording's embedding is the mean over its segments or windows. Fold-1: 31,801 segments (3.8 per
recording). ECO-train: 9,894 (3.4 per recording).

**Classifier.** Embeddings standardised on the fit rows. Multinomial logistic regression, mean cross-entropy plus
l2 x |W|^2, L-BFGS from zeros (float32, at most 500 iterations). l2 is chosen from 1e-6 ... 1e-1 by 5-fold
cross-validation grouped by recordist inside the fit rows only, by species-balanced top-1 of the out-of-fold
predictions (ties to the stronger; the grid grows while the best sits at an end). Two losses for every model:
plain cross-entropy, and class-balanced cross-entropy (every species present shares the loss equally). A second
classifier, labelled MLP, has one hidden layer of 512 ReLU units, the same l2 on both layers, Adam for 100 passes,
no early stopping. Nothing was chosen on val.

**Scores.** Pooled, species-balanced and recordist-balanced top-1 over all 203 train species, with a recordist
bootstrap (2,000 draws, the same draws for every model, Poveda as one recordist;
`score_flagship.boot_table` and `score_split.naming_metrics`). Ranges are 95%. All numbers are percent.

**Label rule.** A difference is a finding only if its val range excludes zero, its sign holds without Poveda, and
the same sign appears on ECO-train (part C, approximated input). Otherwise it is a description.

## The weights

- File `Cnn14_mAP=0.431.pth`, 327,428,481 bytes, from Zenodo record 3987831 (the official PANNs release, Kong et
  al. 2020). sha256 `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31`, md5
  `541141fa2ee191a88f24a3219fff024e`.
- The file is a pickle and is treated as untrusted. `model/panns_convert.py` loads it once with
  `torch.load(..., weights_only=True)`, run with `python -I`, and writes the 84 arrays of the state dict to a plain
  `.npz`. Everything else reads that `.npz` with `allow_pickle=False`. The checkpoint's only other entry
  (`iteration`) is dropped.
- Cnn14 is written out in `model/pretrained_probe.py` with the checkpoint's own key names. All 84 keys load with
  matching shapes (strict). Six blocks of two 3x3 convolutions with BatchNorm and ReLU; blocks 1 to 5 end in 2x2
  average pooling, block 6 does not pool (as in the original); mean over mel, max plus mean over time, fc1.
- Frontend: the checkpoint's own STFT kernels and mel filterbank. The kernels equal a periodic Hann window of
  1,024 samples times cos and sin to within 6e-8; the filterbank spans 62.5 Hz to 13,969 Hz. 32 kHz, hop 320,
  centred frames with reflect padding, power 2, 10 log10 with ref 1 and amin 1e-10.

**Port check with the AudioSet head** (527 classes; the checkpoint stores no class names; the names below follow the
published AudioSet class index and were not checked against a file: 126 Insect, 127 Cricket, 137 Music, 500 Silence, 501
Sine wave).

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

Index 126 or 127 is among the top five for 6 of 8 insect recordings, and for 31 of a further 40. Silence, noise
and a tone each land on their own index. The port behaves as the released network should.

## The approximated input

Fold-1 audio is not on disk, so Cnn14's log-mel is rebuilt from the saved spectrograms (44.1 kHz, Hann 256, hop
64, 129 linear bins 172 Hz apart, dB with a -100 dB floor):

1. dB to power.
2. Frequency: the checkpoint's 64 x 513 mel filterbank is applied to this pipeline's power spectrum after linear
   interpolation from its 129 bin centres onto PANNs' 513 bin centres (31.25 Hz apart). As one matrix:
   `melW^T L`, 64 x 129, with `L` the 513 x 129 interpolation matrix.
3. Time: PANNs frame k is centred at 10 k ms. It gets the average of this pipeline's frames (centres (64 t + 128) / 44,100 s)
   weighted by the squared PANNs Hann window (32 ms) at their centre times, weights normalised to sum 1.
4. Level: one scalar offset, the median of (native log-mel minus approximated log-mel) over all frames and mel
   bins of 300 seeded ECO-train recordings: **+40.03 dB**. Band energy theory (Parseval, the two window sizes and
   rates) gives +40.75 dB.

On synthetic band-limited noise the approximation matches a real STFT log-mel within 0.5 dB in the wide filters,
with a 20 dB step landing on the same frame (a test). On real ECO-train recordings three things are lost, none of
them recoverable from the saved spectrograms:

- **Low frequency.** PANNs' filters below about 1 kHz are 50 to 110 Hz apart; ours are 172 Hz apart with a 689 Hz
  main lobe. The approximation is 2 to 10 dB too high below 450 Hz (median per filter) and within 1 dB above
  1.1 kHz.
- **Texture.** A real log-mel has frame-to-frame speckle in its narrow filters that a smoothed spectrum cannot
  reproduce. After each filter's mean error is removed, native and approximated frames still differ by 3.3 dB
  (standard deviation) at 94 Hz, 2.2 dB at 1.5 kHz, 0.5 dB at 5.8 kHz and 0.2 dB at 11 kHz.
- **Floor.** The pipeline's -100 dB floor is about -75 dB in log-mel units; quieter native values are clipped.

Cnn14 is sensitive to this. On 40 ECO-train recordings the AudioSet head puts Insect or Cricket in its top five for 31 with
native audio and 21 with the approximated input; the top class agrees for 13 of 40, and the approximated input's
most common top class is 137 (Music, from memory) instead of 127.

## Part A. What the approximation costs (ECO-train, native audio available)

Same recordings, same segments, native audio (ffmpeg, first 60 s, mono 32 kHz) against the approximated input.

**Embeddings.** Cosine between a recording's native and approximated Cnn14 embeddings: median 0.78 (5th
percentile 0.65, 95th 0.92, lowest 0.51). Cosine between the native embeddings of two different recordings:
median 0.78 (0.61 to 0.90). The approximation moves an embedding about as far as swapping the recording does.

**Naming.** 2,887 recordings, 89 species with two or more ECO-train recordists, 34 recordists; 5 folds by
recordist, l2 fixed at 1e-3 (the setting of the diagnostics probes), each classifier fitted and scored on one
input kind. Plain cross-entropy:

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

Class-balanced loss: approximated minus native for Cnn14 is -2.1 [-4.2, +1.0], -1.5 [-4.4, -0.4],
+2.3 [-6.8, +13.0].

Takeaway: when the classifier is fitted and scored on the same kind of input, the approximation costs Cnn14 about
2 points pooled and 1 point species-balanced, with ranges that mostly include zero. That is small next to the 10
to 13 point gap in part B. It is not small when the two kinds are mixed: see part C.

## Part B. The main comparison (fit on fold-1 train, score fold-1 val)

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

The MLP scores themselves: Cnn14 27.3 / 15.4 / 32.2, v3-input ResNet-18 34.1 / 26.7 / 39.1 (plain loss).

**Labels.**

| Difference | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs minus ResNet-18, v3 input | finding (PANNs lower) | finding (PANNs lower) | description |
| PANNs minus ResNet-18, same log-mel | description | description | description |

The labels are the same for both losses and for the MLP, with one exception: recordist-balanced under the
balanced MLP is also a finding (PANNs lower than the v3-input ResNet-18).

Three linear fits stopped at the 500-iteration limit. Run on for 4,000 more iterations in float64 (the `converge`
command, `convergence_check` in `results.json`): Cnn14 with the plain loss moves from 25.2 / 14.8 / 29.1 to
24.9 / 14.5 / 29.1; random Cnn14 from 15.0 / 8.7 / 14.7 to 15.9 / 9.0 / 14.7 (plain) and from 14.7 / 8.1 / 13.2 to
16.1 / 10.3 / 15.4 (balanced). So the random floor is 1 to 2 points higher than tabulated and Cnn14's margin over
it that much smaller. No comparison with the ResNet-18 depends on it.

## Part C. Second population (the fold-1 train classifiers on ECO-train, no refit)

2,913 ECO-train recordings, 99 species, 34 recordists. Plain cross-entropy, approximated input (the input the
classifiers were fitted on):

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

A classifier fitted on approximated-input embeddings does not transfer to native-input embeddings: Cnn14 drops from
17.1% to 3.2%, the log-mel ResNet-18 from 20.1% to 10.5%. This measures the input mismatch, not the quality of
native features (part A measures that). It also means any later use of Cnn14 must settle on one input for
training and scoring.

## Part D. Combined train (fold-1 train plus ECO-train, 10,507 recordings; score fold-1 val)

l2 chosen again by grouped cross-validation inside the combined rows. Plain cross-entropy:

| Model | Pooled | Species-balanced | Recordist-balanced |
|---|---|---|---|
| PANNs Cnn14 | 29.8 [20.7, 39.5] | 17.5 [14.3, 26.0] | 35.1 [25.1, 46.0] |
| ResNet-18, v3 input | 38.2 [27.2, 47.2] | 29.3 [25.8, 37.4] | 40.0 [29.6, 50.3] |
| ResNet-18, same log-mel | 28.1 [19.9, 39.3] | 18.0 [14.3, 28.1] | 33.2 [23.2, 44.2] |
| random Cnn14 | 17.0 [8.1, 20.6] | 9.8 [5.5, 15.5] | 13.5 [7.2, 20.3] |
| PANNs minus ResNet-18, v3 input | -8.3 [-10.9, -3.0] | -11.8 [-16.1, -6.4] | -4.9 [-15.5, +6.8] |
| PANNs minus ResNet-18, same log-mel | +1.8 [-2.1, +3.4] | -0.5 [-3.7, +2.4] | +1.9 [-6.5, +10.8] |

Same picture as part B; pooled top-1 rises 3 to 5 points for the three pretrained probes. One cell goes the other way:
under the balanced MLP, Cnn14 beats the log-mel ResNet-18 by 9.9 [+4.2, +13.8] pooled, because that ResNet-18 probe
drops to 18.0% while Cnn14 holds 28.0%. It is one of eight classifier variants, and the linear probes don't show it. Description.

## Subsets of fold-1 val (description)

**Species above 14 kHz.** For every fold-1 train recording: the share of its song power (power above its own
background, from the v3 cache) at or above 14 kHz, out of what the saved spectrogram holds (up to 22.05 kHz). A
species counts as high when its median share over train recordings exceeds 0.5: 86 of 203 train species, 34 of
them in val. Plain cross-entropy:

| Val subset | PANNs Cnn14 | ResNet-18, v3 input | ResNet-18, same log-mel | PANNs minus v3 input (pooled) |
|---|---|---|---|---|
| high (206 recordings, 34 species) | 5.3 / 2.7 / 4.4 | 33.5 / 25.7 / 33.4 | 9.2 / 6.1 / 10.3 | -28.2 [-35.1, -13.4] |
| other (588 recordings, 57 species) | 32.1 / 22.1 / 37.2 | 35.4 / 28.6 / 40.1 | 30.4 / 24.2 / 43.2 | -3.2 [-9.8, +0.6] |

Cells are pooled / species-balanced / recordist-balanced. For the other species the species-balanced difference
is still -6.6 [-14.3, -1.9].

**Native rate.** 71.0% of val recordings are at 44.1 or 48 kHz against 15.5% of train. PANNs minus v3-input
ResNet-18, pooled: -8.9 [-14.0, +3.5] on the 564 recordings at 44.1 or 48 kHz, -11.7 [-20.5, -5.5] on the 230 at
other rates.

## How this relates to the earlier probes

`experiments/diagnostics/README.md` (feature probes) probed the fine-tuned networks v3_s0 and naming_s0 on ECO-train
with the protocol part A copies (the same 2,887 recordings, 5 recordist folds, l2 1e-3). Their layer4 probe scored 34.3
(v3) and 43.6 (naming) pooled, 28.4 and 37.6 recordist-balanced. The frozen ImageNet ResNet-18 here scores 23.7 pooled
and 19.3 recordist-balanced. The two are not like for like: the diagnostics probe kept the mean and std over time for
every channel and frequency row of layer4, and this probe averages layer4 down to 512 numbers. With that caveat, the
fine-tuned layer4 probes sit 9 to 20 points above the frozen ImageNet one, on a dataset and recordists the fine-tuned
networks never saw.

## Caveats

- **Possible overlap with AudioSet.** AudioSet is drawn from YouTube and has Insect and Cricket classes. Whether
  any of the project's recordings, or near copies, are in it cannot be checked from here. If some were, it would favour
  Cnn14, which still did not come out ahead.
- **Band.** Cnn14 keeps 50 Hz to 14 kHz. This pipeline's spectrogram keeps up to 22.05 kHz and v3 also gets ultrasound
  envelopes (not used by any probe here). Species singing mostly above 14 kHz are close to invisible to Cnn14,
  as the subset table shows.
- **The approximated input** is coarse below 1 kHz, smoother than a real log-mel, and floored. Part A puts its
  cost at about 2 points when used consistently. Fold-1 has no native audio, so part B cannot be repeated with
  native input.
- **Rate shift.** Val is 71% recordings at 44.1 or 48 kHz against 15% of train; every model faces it.
- **Probe choices.** One embedding per network (fc1 for Cnn14, a global average of layer4 for ResNet-18). The
  global average discards frequency position, which the fine-tuned v3 keeps. Other layers were not probed.
- **Random floor.** The random Cnn14 keeps BatchNorm's initial statistics; it is a floor, not a tuned baseline.
- **Cross-validation inside fold-1 train** has 26 recordists, and two of them account for 71% of the recordings, so the
  held-out scores used to choose l2 are low (0.04 to 0.13) and flat across two or three decades of l2.

## Reproduce

```
uv run --offline python -I model/panns_convert.py "data/.cache/pretrained/panns/raw/Cnn14_mAP=0.431.pth" data/.cache/pretrained/panns/cnn14.npz
uv run --offline python -m model.pretrained_probe calibrate
uv run --offline python -m model.pretrained_probe check
uv run --offline python -m model.pretrained_probe embed --pop fold1 --device mps
uv run --offline python -m model.pretrained_probe embed --pop eco --device mps
uv run --offline python -m model.pretrained_probe analyse
uv run --offline python -m model.pretrained_probe converge
uv run --offline --with pytest pytest tests/test_pretrained_probe.py
```

The forward passes give the same embeddings on CPU and MPS (largest difference 2e-5 on 12 recordings). Weights,
embeddings and intermediate files live under `data/.cache/pretrained/panns/` and
`data/.cache/analysis/pretrained_probe/` and are not committed.
