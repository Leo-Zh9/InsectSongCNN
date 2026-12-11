# Frozen-feature probe: AudioSet Cnn14 against ImageNet ResNet-18

**Question.** Does a frozen audio-pretrained network (PANNs Cnn14, pretrained on AudioSet) give better features for
naming species on new recordists than a frozen ImageNet ResNet-18?

**Answer: no.** Frozen Cnn14 features are not better than frozen ImageNet ResNet-18 features on any population
here.

- Against the ResNet-18 fed this project's network input, Cnn14 is lower on fold-1 val by 9.7 points pooled top-1
  [-14.3, -4.9] and 12.7 points species-balanced [-17.3, -8.9]: a **finding** (range excludes zero, same sign
  without Poveda and on ECO-train). Recordist-balanced -9.6 [-21.9, +3.5] is description.
- Against the same ResNet-18 fed the same log-mel as Cnn14: +0.3 [-5.1, +2.9] pooled, -2.6 [-7.4, +0.7]
  species-balanced, -7.0 [-16.9, +1.8] recordist-balanced. On equal input the ranges cannot tell the backbones apart.
- So the first gap is mostly the input. Cnn14's input stops at 14 kHz: on the 34 val species that sing mainly above
  it Cnn14 names 5.3% of recordings and the v3-input ResNet-18 33.5%; on the other 57 species the gap is -3.2
  [-9.8, +0.6] pooled.
- With native audio (ECO-train, cross-validated by recordist, no approximation) Cnn14 reaches 21.3% pooled and the
  v3-input ResNet-18 23.7%: -2.4 [-5.3, +1.7], description.

A frozen probe cannot show whether fine-tuning Cnn14 would work. It does show that Cnn14's AudioSet weights give no
head start over ImageNet weights as frozen features, and that its 32 kHz input discards the band that separates
many of the class species. For scale, the fine-tuned networks reach 70.4 / 60.7 / 70.5 (species_s0, fold-1 train
plus ECO-train) and 65.2 / 55.7 / 67.9 (naming_s0, fold-1 train only) pooled / species-balanced /
recordist-balanced top-1 on fold-1 val; every frozen probe is 20 points or more under them.

## Runs

Train no network. Each model runs once, frozen (BatchNorm at its stored statistics), over every recording; then fit
a classifier on the per-recording embeddings.

**Populations.** Fold-1 train (7,594 recordings, 203 species, 26 recordists), fold-1 val (794 recordings, 91
species, 59 recordists; Poveda has 443), ECO-train (2,913 recordings with a song window, 99 species all in fold-1
train, 34 recordists, none in fold-1 train). Never use locked-test or ECO-test recordings: the code takes
fold-1 ids from the train and val parts only and skips every ECO index row that is not ECO-train.

**Models.**

| Name | Network | Input | Embedding |
|---|---|---|---|
| PANNs Cnn14 | Cnn14, AudioSet weights | log-mel, 64 bins, 50 Hz to 14 kHz | 2048, fc1 output after ReLU |
| ResNet-18, v3 input | ImageNet ResNet-18, built as `flagship.Flagship` builds it | 2 x 129 x 410 pooled spectrogram windows, the cache's standardisation | 512, global average of layer4 |
| ResNet-18, same log-mel | ImageNet ResNet-18, conv1's RGB filters summed (equal to repeating the channel) | the log-mel Cnn14 gets, standardised by one train mean and std | 512, global average of layer4 |
| random Cnn14 | Cnn14 with PANNs' initialisation, seed 0, BatchNorm at its initial statistics | the log-mel Cnn14 gets | 2048 |

**Segments.** Every model sees a recording's song windows (the v3 cache rows, at most 12 windows of 5 s from its
first 60 s). Log-mel models get adjacent windows joined in pairs into 10 s segments (a lone window is a 5 s
segment); the v3-input ResNet-18 gets the windows one by one, as v3 does. A recording's embedding is the mean over
its segments. Fold-1: 31,801 segments (3.8 per recording); ECO-train: 9,894 (3.4).

**Classifier.** Embeddings standardised on the fit rows. Multinomial logistic regression, mean cross-entropy plus
l2 x |W|^2, L-BFGS from zeros (float32, at most 500 iterations). l2 from 1e-6 ... 1e-1 by 5-fold cross-validation
grouped by recordist inside the fit rows, on species-balanced top-1 of the out-of-fold predictions (ties to the
stronger; the grid grows while the best sits at an end). Two losses per model: plain and class-balanced
cross-entropy (every species present shares the loss equally). A second classifier (MLP) has one hidden layer of
512 ReLU units, the same l2 on both layers, Adam for 100 passes, no early stopping. Choose nothing on val.

**Scores.** Pooled, species-balanced and recordist-balanced top-1 over all 203 train species, percent, with a 95%
recordist bootstrap (2,000 draws, the same for every model, Poveda as one recordist; `score_flagship.boot_table`,
`score_split.naming_metrics`). A difference is a finding only if its val range excludes zero, its sign holds
without Poveda, and the same sign appears on ECO-train (part C, approximated input). Otherwise it is description.

### The weights

- `Cnn14_mAP=0.431.pth`, 327,428,481 bytes, Zenodo record 3987831 (the official PANNs release, Kong et al. 2020).
  sha256 `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31`, md5
  `541141fa2ee191a88f24a3219fff024e`.
- The file is a pickle, treated as untrusted. `experiments/pretrained_probe/panns_convert.py` loads it once with
  `torch.load(..., weights_only=True)` under `python -I` and writes the 84 state-dict arrays to a plain `.npz`;
  everything else reads that with `allow_pickle=False`. It drops the only other entry (`iteration`).
- `experiments/pretrained_probe/pretrained_probe.py` writes Cnn14 out with the checkpoint's key names; all 84 keys load with matching
  shapes (strict). Six blocks of two 3x3 convolutions with BatchNorm and ReLU; blocks 1 to 5 end in 2x2 average
  pooling, block 6 does not pool; mean over mel, max plus mean over time, fc1.
- Frontend: the checkpoint's own STFT kernels (a periodic Hann window of 1,024 samples times cos and sin, to within
  6e-8) and mel filterbank (62.5 Hz to 13,969 Hz). 32 kHz, hop 320, centred frames with reflect padding, power 2,
  10 log10 with ref 1 and amin 1e-10.
- Port check: with the AudioSet head, index 126 (Insect) or 127 (Cricket) is in the top five for 6 of 8 insect
  recordings and 31 of a further 40; silence, noise and a tone each land on their own index. The port behaves as
  the released network should (table in [tables.md](tables.md)).

### The approximated input

Fold-1 audio is not on disk, so rebuild Cnn14's log-mel from the saved spectrograms (44.1 kHz, Hann 256, hop 64,
129 linear bins 172.27 Hz apart, dB re a full-scale sine with a -100 dB floor, 5 s windows of 3,442 frames): dB to
power; the checkpoint's 64 x 513 mel filterbank applied after linear interpolation from 129 bin centres onto PANNs'
513 (31.25 Hz apart, all below the top bin), as one matrix `melW^T L`, 64 x 129, with `L` the 513 x 129
interpolation matrix; PANNs frame k (centred at 10 k ms) gets the average of this pipeline's frames (centres
(64 t + 128) / 44,100 s) weighted by the squared PANNs Hann window (32 ms), weights summing to 1, so edge frames use
the half window that exists, as reflect padding would; one level offset, the median of native minus approximated
log-mel over 300 seeded ECO-train recordings, **+40.03 dB** (band-energy theory: +40.75 dB); then the -100 dB floor,
as amin gives.

On synthetic band-limited noise the approximation matches a real STFT log-mel within 0.5 dB in the wide filters,
with a 20 dB step landing on the same frame (a test). On real recordings the approximation loses three things:
- **Low frequency.** PANNs' filters below about 1 kHz are 50 to 110 Hz apart; this pipeline's bins are 172 Hz apart
  with a 689 Hz main lobe. The approximation is 2 to 10 dB too high below 450 Hz (median per filter) and within
  1 dB above 1.1 kHz.
- **Texture.** A smoothed spectrum cannot reproduce the frame-to-frame speckle of narrow filters. After removing
  each filter's mean error, frames still differ by 3.3 dB (SD) at 94 Hz, 2.2 dB at 1.5 kHz, 0.5 dB at
  5.8 kHz and 0.2 dB at 11 kHz.
- **Floor.** The -100 dB floor is about -75 dB in log-mel units; it clips quieter native values.

Cnn14 is sensitive to this: on 40 ECO-train recordings the AudioSet head puts Insect or Cricket in its top five for
31 with native audio and 21 approximated; the top class agrees for 13 of 40, and the approximated input's most
common top class is 137 (Music, from memory) instead of 127.

## Results

Full tables for every part, loss and classifier: [tables.md](tables.md).

### Part A: what the approximation costs (ECO-train, native audio, ffmpeg first 60 s, mono 32 kHz)

The cosine between a recording's native and approximated Cnn14 embeddings has median 0.78 (5th percentile 0.65,
95th 0.92, lowest 0.51); between the native embeddings of two different recordings, median 0.78 (0.61 to 0.90). The
approximation moves an embedding about as far as swapping the recording does.

Naming on 2,887 recordings (89 species with two or more ECO-train recordists, 34 recordists, 5 recordist folds, l2
fixed at 1e-3 as in the diagnostics probes), each classifier fitted and scored on one input kind: approximated minus
native for Cnn14 is -1.8 [-2.8, +0.6] pooled, -0.9 [-4.3, +0.2] species-balanced, +3.7 [-4.3, +13.5]
recordist-balanced (class-balanced loss: -2.1 [-4.2, +1.0], -1.5 [-4.4, -0.4], +2.3 [-6.8, +13.0]). Used
consistently, the approximation costs about 2 points pooled and 1 species-balanced, small next to the 10 to 13
point gap in part B. Mixed input kinds are another matter (part C).

### Part B: the main comparison (fit on fold-1 train, score fold-1 val)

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

The labels hold for the class-balanced loss, without Poveda (351 recordings, 58 recordists) and for the MLP probe
(Cnn14 27.3 / 15.4 / 32.2, v3-input ResNet-18 34.1 / 26.7 / 39.1, plain loss): v3 input, finding (PANNs lower) on
pooled and species-balanced, description on recordist-balanced; same log-mel, description throughout. The one
exception is recordist-balanced under the balanced MLP, also a finding (PANNs lower than the v3-input ResNet-18).

Three linear fits stop at the 500-iteration limit. They run on for 4,000 more iterations in float64 (`converge`,
`convergence_check` in `results.json`): Cnn14 plain moves from 25.2 / 14.8 / 29.1 to 24.9 / 14.5 / 29.1; random
Cnn14 from 15.0 / 8.7 / 14.7 to 15.9 / 9.0 / 14.7 (plain) and from 14.7 / 8.1 / 13.2 to 16.1 / 10.3 / 15.4
(balanced). The random floor is 1 to 2 points higher than tabulated; no ResNet-18 comparison depends on it.

### Part C: the fold-1 train classifiers on ECO-train, no refit (2,913 recordings, 99 species, 34 recordists)

On approximated input PANNs minus the v3-input ResNet-18 is -10.8 [-18.7, -2.8] pooled, the same sign as part B.
A classifier fitted on approximated-input embeddings does not transfer to native ones: Cnn14 drops from 17.1% to
3.2%, the log-mel ResNet-18 from 20.1% to 10.5%. That measures the input mismatch, not native feature quality (part
A does), and means any later use of Cnn14 must settle on one input for training and scoring.

### Part D: combined train (fold-1 train plus ECO-train, 10,507 recordings; score fold-1 val)

l2 chosen again inside the combined rows. Same picture as part B: PANNs minus the v3-input ResNet-18 is -8.3
[-10.9, -3.0] pooled, and pooled top-1 rises 3 to 5 points for the three pretrained probes. One cell goes the other
way: under the balanced MLP, Cnn14 beats the log-mel ResNet-18 by 9.9 [+4.2, +13.8] pooled, because that probe drops
to 18.0% while Cnn14 holds 28.0%. One of eight classifier variants, not seen in the linear probes: description.

### Subsets of fold-1 val (description)

- **Species above 14 kHz.** Per fold-1 train recording, the share of song power (above its own background, from the
  v3 cache) at or above 14 kHz, out of what the spectrogram holds (up to 22.05 kHz). A species is high when its
  median share exceeds 0.5: 86 of 203 train species, 34 in val (206 recordings). There Cnn14 scores 5.3 / 2.7 / 4.4
  against 33.5 / 25.7 / 33.4 for the v3-input ResNet-18, -28.2 [-35.1, -13.4] pooled. On the other 57 species (588
  recordings) the pooled gap is -3.2 [-9.8, +0.6] and the species-balanced one still -6.6 [-14.3, -1.9].
- **Native rate.** 71.0% of val recordings are at 44.1 or 48 kHz against 15.5% of train. PANNs minus v3-input
  ResNet-18, pooled: -8.9 [-14.0, +3.5] on the 564 recordings at 44.1 or 48 kHz, -11.7 [-20.5, -5.5] on the 230 at
  other rates.

### Against the fine-tuned layer4 probes

`experiments/diagnostics/README.md` probes the fine-tuned v3_s0 and naming_s0 on ECO-train with the protocol part A
copies (the same 2,887 recordings, 5 recordist folds, l2 1e-3). Their layer4 probe scores 34.3 (v3) and 43.6
(naming) pooled, 28.4 and 37.6 recordist-balanced; the frozen ImageNet ResNet-18 here scores 23.7 and 19.3. The
diagnostics probe keeps the mean and std over time for every channel and frequency row of layer4, and this one
averages layer4 to 512 numbers, so they are not like for like. With that caveat, the fine-tuned probes sit 9 to 20
points above the frozen one, on recordists the fine-tuned networks never saw.

## Caveats

- **Possible overlap with AudioSet.** AudioSet comes from YouTube and has Insect and Cricket classes. No check can
  tell whether any recordings here, or near copies, are in it. Overlap would favour Cnn14, which still does not come
  out ahead.
- **Band.** Cnn14 keeps 50 Hz to 14 kHz; this pipeline keeps up to 22.05 kHz and v3 also gets ultrasound envelopes
  (no probe here uses them).
- **The approximated input** is coarse below 1 kHz, smoother than a real log-mel, and floored. Fold-1 has no native
  audio, so part B cannot run again with native input.
- **Rate shift.** Val is 71% recordings at 44.1 or 48 kHz against 15% of train; every model faces it.
- **Probe choices.** One embedding per network; the global average of layer4 discards frequency position, which the
  fine-tuned v3 keeps. No other layer has a probe. The random Cnn14 keeps BatchNorm's initial statistics: a floor,
  not a tuned baseline.
- **Cross-validation inside fold-1 train** has 26 recordists, two of them 71% of the recordings, so the held-out
  scores used to choose l2 are low (0.04 to 0.13) and flat across two or three decades of l2.

## Files and reproduction

Code: `experiments/pretrained_probe/pretrained_probe.py`, `experiments/pretrained_probe/panns_convert.py`, `tests/test_pretrained_probe.py`. Numbers:
`results.json`. Tables: [tables.md](tables.md). Logs: `logs/`.

```
uv run --offline python -I experiments/pretrained_probe/panns_convert.py "data/.cache/pretrained/panns/raw/Cnn14_mAP=0.431.pth" data/.cache/pretrained/panns/cnn14.npz
uv run --offline python -m experiments.pretrained_probe.pretrained_probe calibrate
uv run --offline python -m experiments.pretrained_probe.pretrained_probe check
uv run --offline python -m experiments.pretrained_probe.pretrained_probe embed --pop fold1 --device mps
uv run --offline python -m experiments.pretrained_probe.pretrained_probe embed --pop eco --device mps
uv run --offline python -m experiments.pretrained_probe.pretrained_probe analyse
uv run --offline python -m experiments.pretrained_probe.pretrained_probe converge
uv run --offline --with pytest pytest tests/test_pretrained_probe.py
```

The forward passes give the same embeddings on CPU and MPS (largest difference 2e-5 on 12 recordings). Weights,
embeddings and intermediate files live under `data/.cache/pretrained/panns/` and
`data/.cache/analysis/pretrained_probe/` and stay out of git.
