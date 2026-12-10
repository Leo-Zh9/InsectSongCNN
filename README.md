# Insect Song CNN

**This project trains a CNN that listens to recordings of crickets, katydids and grasshoppers and predicts two
things: which species is singing, and the air temperature around it.**

Many of these insects chirp faster when it's warm, a pattern first written down as Dolbear's law in 1897. The CNN
is a ResNet-18 that reads spectrograms, with an added rhythm branch that measures pulse and chirp timing. Every
result below is on recordists the network never heard during training, which is a harder test than holding out
random files.

## Summary

- **Species:** the naming CNN identifies 91 species from unseen recordists with 73.2% top-1 accuracy (63.6%
  species-balanced, 87.9% top-5). The first CNN, trained from scratch, managed 19.5%.
- **Temperature:** the CNN ties a chirp-rate formula on mean error (3.38 °C vs 3.35 °C), but it tracks temperature
  changes *within* a species about twice as well (slope 0.23 vs 0.10), and that holds after removing place, date
  and hour (partial correlation 0.30 vs 0.10).
- **Compared with published models:** the closest public benchmark, InsectSet459, reports 72.2% top-1 on 459
  species with files split at random. I found no published ML model for temperature from insect song.
- **Status:** validation results on one split. The test sets are still locked.

## Data

All audio is public. Recordings are tested only on recordists who aren't in training.

| Source | What it adds | Recordings used | Used for |
|---|---|---|---|
| [xeno-canto](https://xeno-canto.org) (via GBIF) | Recordings where the recordist logged the air temperature | 13,594 eligible, 207 species | Temperature and naming |
| [ECOSoundSet](https://doi.org/10.5281/zenodo.18636037) | Finely annotated European recordings, new recordists | 2,913 training | Naming |
| [iNaturalist](https://www.inaturalist.org) (via GBIF) | Phone recordings by many observers | 4,454 training, 452 held out | Naming |
| [BioAcoustica](https://bio.acousti.ca) | Mostly Natural History Museum, London tapes | 981 training | Naming |
| xeno-canto, unused rows | Rows outside the original split | 1,634 training | Naming |

The current naming CNN trains on 17,576 recordings. Licences and citations are under
[Data and licences](#data-and-licences).

## Results

All numbers are on fold-1 validation: 794 recordings of 91 species from 59 recordists, none of them seen in
training. Ranges are 95% intervals from a bootstrap over recordists.

### Before and after

The first network was a small 4-layer CNN trained from scratch (`model/cnn.py`, model A). The current networks
are a ResNet-18 that starts from ImageNet image weights (not audio), plus a rhythm branch and a small transformer
over windows (`model/flagship.py`). Nothing was pretrained on audio.

| | First CNN (from scratch) | Current CNN |
|---|---|---|
| **Naming** top-1 | 19.5% | **73.2%** |
| Naming, species-balanced top-1 | 13-14% | **63.6%** |
| Naming top-5 | 41% | **87.9%** |
| **Temperature** mean error | 3.62 °C | **3.38 °C** |
| Temperature error, each recordist weighted equally | 3.67 °C | **3.06 °C** |
| Within-species slope (1 would be perfect) | 0.09 | **0.23** |
| Correlation after removing place, date and hour | 0.11 | **0.30** |

The naming column is the current naming CNN (xd_N1); the temperature rows are the temperature CNN (v3_s0). Details
of the first-to-current comparison: `notes/FLAGSHIP_V3_RESULTS.md`.

### Temperature

The temperature CNN names the species first and reads temperature through it.

| | Chirp-rate formula | CNN |
|---|---|---|
| Mean error | 3.35 °C | 3.38 °C [2.96, 3.58] |
| Mean error, each recordist weighted equally | 3.48 °C | 3.06 °C [2.50, 3.70] |
| Within-species slope (1 would be perfect) | 0.10 | 0.23 [0.11, 0.29] |
| Correlation after removing place, date and hour | 0.10 | 0.30 [0.17, 0.41] |

How to read this: on average error the network is no better than the formula. The within-species slope asks a
harder question: when the same species is recorded on a warmer day, does the prediction go up? A slope of 0.23
means a recording 10 °C warmer moves the prediction by about 2.3 °C. The last row checks that the network isn't
just guessing temperature from where and when a recording was made.

### Species naming

| | Combined network | Naming-only | Naming-only + ECOSoundSet | Naming-only, expanded data |
|---|---|---|---|---|
| Top-1 | 54.7% | 65.2% | 70.4% | **73.2%** |
| Species-balanced top-1 | 44.4% | 55.7% | 60.7% | **63.6%** |
| Recordist-balanced top-1 | 55.2% | 67.9% | 70.5% | 78.8% |
| Top-5 | 78.6% | 83.5% | 84.3% | 87.9% |

Going from one network doing both jobs to a dedicated naming network with more data raised top-1 from 54.7% to
73.2%. The last column is the current naming network.

<details>
<summary>Where each step of the gain comes from</summary>



1. **54.7% → 65.2%** (+10.6 points, range +4.8 to +12.4): splitting naming into its own network. Same data,
   sampling, schedule and seed; only the temperature loss is turned off (`experiments/split_networks/`).
2. **65.2% → 70.4%** (+5.2 points, range +2.2 to +7.8): adding ECOSoundSet training recordings. This run also
   took 35% more steps per pass and used a species prior and BatchNorm statistics from the combined set, so
   the data's own share can't be separated out (`experiments/species_specialist/`).
3. **70.4% → 73.2%** (+2.8 points, range −2.2 to +8.2; species-balanced +2.8, range −1.2 to +10.0): adding
   recordings from iNaturalist, BioAcoustica museum tapes and unused xeno-canto rows, 17,576 training
   recordings instead of 10,507. This run also took more optimiser steps than its control, so again the data's
   share isn't isolated (`experiments/expand_data/`).

On its own, the third pair's range includes zero. Averaged over two seed pairs, the species-balanced gain is
+3.6 points (range +0.1 to +8.0), which meets the bar set before the runs, and on held-out iNaturalist
observers, a source the earlier networks never trained on, the gain is about 30 points (+32.0 and +28.0
recordist-balanced; `notes/DECISIONS.md`, D40).

A third seed moves the expanded recipe's average by +1.46 points species-balanced on fold-1 validation (range
−0.96 to +2.90) and by −0.72 points on the iNaturalist dev set (range −2.05 to +0.54), so no further seed is
trained (`notes/DECISIONS.md`, R13). A survey of other archives for the thin classes (under 100 training
recordings) found too little to justify retraining: 143 fetchable recordings by new recordists under a licence
that allows derivatives, across 24 thin classes, with one class reaching 20 recordings
(`experiments/sourcing/thin_class_survey.md`, D4).

</details>

### Does better naming help temperature?

No. Feeding the naming-only network's species probabilities into the temperature reader made the
recordist-balanced error worse (+0.31 °C, range +0.01 to +0.67), and the current naming network's
probabilities don't help either (+0.08 °C, range −0.18 to +0.37; `experiments/temp_posterior/`). A reader
trained on a naming network's probabilities hasn't been tested yet. Temperature stays with the combined network
and its own species probabilities.

The expanded data didn't help temperature either: a temperature run that added the museum recordings with
thermometer labels was worse than its matched control (+0.44 °C recordist-balanced, range +0.12 to +0.78) and
was dropped.

### What didn't work

- **Synthetic warming** (speeding a song up as if it were warmer) taught the network to respond to the sped-up
  copies (0.73 of the expected size, against 0.09 before), but it didn't help on real recordings.
- **Stronger regularisation** made the mean error worse by 0.29 °C.
- **Overfitting:** 0.89 °C on training recordings against 3.4 °C on new recordists.
- **25 extra song measures** beyond pulse rate barely helped a simpler model.

### Limits

- The labels are air temperatures typed in by recordists, not the insect's body temperature.
- One split. One seed per network, except a second temperature seed, which moved the recordist-balanced error
  by 0.21 °C (3.26 vs 3.06), and second seeds for the last two naming networks.

More detail: `notes/FLAGSHIP_V3_RESULTS.md`, `notes/THERMAL_TWINS_RESULTS.md`, `notes/SONG_FEATURES_REPORT.md`.
Every research question with its status and evidence: `notes/RESEARCH_QUESTIONS.md`. Design decisions and their
trade-offs: `notes/DECISIONS.md`.

## How this compares with published models

These numbers are **not like-for-like**: each study uses a different species list, data and split. The biggest
difference is the split. Published benchmarks hold out random files, so the same recordist (same microphone, same
site, often the same insect) can be in both training and test. Here every test recordist is new, which is harder.

### Species identification

| Model | Who | Species | Test split | Result |
|---|---|---|---|---|
| **This project (naming CNN, ResNet-18)** | This repo | 91 in validation | New recordists only | **73.2% top-1**, 63.6% species-balanced |
| InsectEffNet (EfficientNet CNN) | Faiß, Ghani & Stowell, [InsectSet459](https://arxiv.org/abs/2503.15074), 2025 | 459 Orthoptera and cicadas | Random 60/20/20 by file | 72.2% accuracy |
| PaSST (audio transformer, AudioSet-pretrained) | Same paper | 459 | Random by file | 69.2% accuracy |
| CNN with a learnable LEAF front end | Faiß & Stowell, [PLOS Comput Biol](https://doi.org/10.1371/journal.pcbi.1011541), 2023 | 66 (InsectSet66) | By file | 83% accuracy |
| Same | Same | 47 (InsectSet47) | By file | 86% accuracy |
| Perch 2.0 (Google DeepMind), linear probe | Reported in [PULSE](https://arxiv.org/abs/2606.13236), 2026 | 19 UK species, field recordings | Held out by site | Macro F1 0.329 (a detection metric, not top-1) |
| PANNs Cnn14 (AudioSet), frozen | This repo, `experiments/pretrained_probe/` | 91 | New recordists only | 12.7 points below a frozen ImageNet ResNet-18 (species-balanced) |

InsectSet459 is the closest match: it draws on the same sources (xeno-canto, iNaturalist, BioAcoustica) and
reports top-1 accuracy. It covers five times as many species, which is harder, but splits by file, which is easier.
BirdNET and Perch include some insects, but I found no published accuracy for them on Orthoptera beyond the probe
above. ECOSoundSet publishes no baseline model.

### Temperature

I found no published machine-learning model that estimates air temperature from insect song. The standard method is
a chirp-rate formula per species (Dolbear's law and its successors), which is the baseline used here: 3.35 °C mean
error against the CNN's 3.38 °C.

### What this project does differently

- **Tests on new recordists only**, so the score can't come from recognising a microphone or a site.
- **Two tasks in one pipeline:** naming and temperature, with temperature read through the predicted species,
  because each species has its own chirp-rate rule.
- **A rhythm branch** that measures pulse and chirp timing at 1 ms steps, since timing is what changes with
  temperature. Turning it off costs a third of naming accuracy.
- **Ultrasound:** besides the 44.1 kHz spectrogram, it keeps band traces up to 192 kHz, because many katydids sing
  above 22 kHz.
- **Image weights, not audio weights:** a frozen AudioSet model (PANNs Cnn14) gave no head start over ImageNet
  weights, largely because its input stops at 14 kHz.

## How it works

1. **Recordings and splits.** `data/fetch_records.py` and `data/create_splits.py` list the recordings and split
   them so each recordist, and every copy of a recording, falls on one side only.
2. **Spectrograms.** `data/prepare_data.py` turns the first 60 s of each recording into 5 s spectrograms and
   loudness traces (details under Data processing).
3. **The network.** `model/flagship.py`: a ResNet-18 pretrained on images reads the spectrograms, a rhythm branch
   measures pulse and chirp timing, a small transformer combines up to four windows, and temperature is read
   through the predicted species.
4. **Scoring.** `model/score_flagship.py` scores it next to the baselines in `model/baselines.py`.

## Repository map

| Folder | What's in it |
|---|---|
| `data/` | Download, split and preprocessing scripts; recording lists, splits and checksums |
| `model/` | Networks, training, scoring and analysis. `cnn.py`, `train.py` and `evaluate.py` are earlier versions |
| `experiments/` | One folder per experiment: the plan fixed before it ran, logs and raw scores |
| `notes/` | Results write-ups, research questions and the decision log |
| `tests/` | Tests that run on synthetic data |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Run from the repository root.

    python3 data/fetch_records.py            # list recordings and labels
    python3 data/create_splits.py            # fixed splits
    uv run python data/prepare_data.py --w 256 --h 64
    uv run --offline python -m model.cache_v3
    curl -L -o data/.cache/pretrained/resnet18-f37072fd.pth --create-dirs \
        https://download.pytorch.org/models/resnet18-f37072fd.pth   # ImageNet ResNet-18 start, 44.7 MB
    uv run --offline python -m model.train_flagship --out data/.cache/flagship/v3_s0
    uv run --offline python -m model.score_flagship --run data/.cache/flagship/v3_s0
    uv run --offline --with pytest pytest   # tests run on synthetic data

The current naming network (xd_N1) needs the ECOSoundSet cache (`experiments/eco_finetune/README.md`,
Pipeline) and the added sources (`experiments/expand_data/README.md`, Reproduce), then:

    uv run --offline python -m model.train_flagship --task naming --eco-cache data/.cache/eco/v3 \
        --extra-cache inat=data/.cache/expand/inat/v3 --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 \
        --extra-cache xc=data/.cache/expand/xc/v3 --seed 0 --out data/.cache/flagship/xd_N1

The full preparation keeps about 95 GB of spectrograms.

## Data processing

<details>
<summary>How recordings become spectrograms</summary>

`data/prepare_data.py` streams the first 60 s of each WAV recording once and keeps no audio. The 197 MP3s among
the eligible recordings are dropped, because MP3 encoders cut the top band in a way that reveals the recorder.
Each recording is decoded twice in one pass:

- At 44.1 kHz mono, it's cut into 5 s windows, each stored as a dB spectrogram (window 256, hop 64, float16) with
  loudness statistics, a 2 kHz pulse envelope and a per-recording median background.
- At its native rate (up to 384 kHz), it gives eight octave-band power traces from 1 to 192 kHz at 2 kHz, so
  pulses above 22 kHz survive, plus a 1 kHz band profile. Bands a recording can't contain are stored as NaN.
- A window counts as song when its loudest bin above 2 kHz rises at least 13 dB over the background at the 99th
  percentile (`data/song_rule.py`). In the 200-recording pilot, 27 recordings had their main song above 22 kHz
  (16.6% after family weighting); 24 of them still show song below it.
- `data/decoded.csv` keeps the SHA-256 of both decoded signals, so a file that changes upstream is caught on any
  later download. All settings are in `config.json`.

</details>

## Data and licences

The code is released under the MIT License (see `LICENSE`). The recordings aren't part of it: each keeps its
own licence, as below, and none are redistributed in this repository. Because part of the audio is licensed
CC BY-NC or CC BY-NC-SA, the data and the networks trained on it are for non-commercial use only.

<details>
<summary>Sources, citations and licence counts</summary>

**xeno-canto** (recordings and temperature labels), accessed through GBIF:

Vellinga W P, Planqué B, Vellinga W (2026). Xeno-canto - Orthoptera sounds from around the world. Xeno-canto
Foundation for Nature Sounds. Occurrence dataset https://doi.org/10.15468/76yp6j accessed via GBIF.org on
2026-11-29.

Each recording keeps the licence its recordist chose: 81% of those used are CC BY-SA, the rest CC BY-NC-SA,
CC BY-NC-ND, CC BY-NC or CC BY.

**ECOSoundSet** (naming networks only; selection in `data/eco_records.py`, used in `experiments/eco_finetune/`,
`experiments/species_specialist/` and `experiments/expand_data/`), licensed CC BY-NC 4.0 and used for
non-commercial research:

Funosas Planas D (2026). ECOSoundSet: a finely annotated dataset for the automated acoustic identification of
Orthoptera and Cicadidae in North, Central and temperate Western Europe. Zenodo.
https://doi.org/10.5281/zenodo.18636037

**Added sources for the current naming network** (`experiments/expand_data/`):

- **iNaturalist:** 4,454 training and 452 held-out recordings from research-grade sound observations, listed
  through the GBIF copy of iNaturalist and fetched from iNaturalist itself. iNaturalist contributors,
  iNaturalist (2026). iNaturalist Research-grade Observations. iNaturalist.org. Occurrence dataset
  https://doi.org/10.15468/ab3s5x accessed via GBIF.org on 2026-12-09.
- **BioAcoustica** (https://bio.acousti.ca): 981 recordings, most of them tapes from the Natural History Museum,
  London, listed from the tables of `github.com/BioAcoustica/audioblast_ingest` and fetched from
  `files.audioblast.org`.
- **xeno-canto:** 1,634 further recordings from the dataset cited above, rows that weren't in any part of the
  split.

Only files under CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA were taken from these three sources; files with a
no-derivatives licence or none were left out (`notes/DECISIONS.md`, D5). The licence mix:

| Source | CC BY-NC | CC BY | CC0 | CC BY-SA | CC BY-NC-SA |
|---|---|---|---|---|---|
| iNaturalist | 3,734 | 1,000 | 122 | 40 | 10 |
| BioAcoustica | | 797 | | 184 | |
| xeno-canto | | | 5 | 767 | 862 |

Every CC BY-family licence among them is version 4.0. `experiments/expand_data/attribution.csv` lists all 7,521
added recordings with their licence, the credit their source publishes and a link to the recording or
observation (`data/make_attribution.py` rebuilds it). The original xeno-canto recordings are credited per
recording in `data/records.csv` (recordist and licence), and ECOSoundSet through the citation above.

</details>
