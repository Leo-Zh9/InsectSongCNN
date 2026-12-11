# Insect Song CNN

**This project trains a CNN that listens to recordings of crickets, katydids and grasshoppers and predicts two
things: which species is singing, and the air temperature around it.**

Many of these insects chirp faster when it's warm, a pattern first written down as Dolbear's law in 1897. The CNN
is a ResNet-18 that reads spectrograms, with an added rhythm branch that measures pulse and chirp timing. Every
result below is on recordists the network never heard during training, which is a harder test than holding out
random files.

## Summary

- **Species:** the naming CNN (xd_N1) identifies 91 species from unseen recordists with 73.2% top-1 accuracy (63.6%
  species-balanced, 87.9% top-5), up from 70.4% (60.7%) before the training data was expanded. On held-out
  iNaturalist observers it names 86.1% (recordist-balanced) against 54.1% before. Over three seed pairs the expanded
  data is shown better on the main measure (+4.3 points species-balanced, range +0.9 to +8.5). The first CNN,
  trained from scratch, managed 19.5%.
- **Temperature:** the temperature CNN (v3_s0) ties a chirp-rate formula on mean error (3.38 °C vs 3.35 °C) and
  tracks temperature *within* a species better (slope 0.23 vs 0.10; correlation after removing place, date and hour
  0.30 vs 0.10). A slope of 0.23 is still low: the CNN mostly predicts each species' average. On the 43 validation recordists whose
  recordings match a weather station, the station temperature blended with the species mean beats it (2.35 °C vs
  3.00 °C recordist-balanced).
- **Scope:** all 203 species stay in both networks, and crickets are the headline group: 78.4% species-balanced
  naming on validation and 81.3% on held-out iNaturalist observers, and 2.71 °C against 2.82 °C for the species mean (range includes zero).
- **Compared with published models:** the closest public benchmark, InsectSet459, reports 72.2% top-1 on 459
  species with files split at random. A literature search found no published ML model for temperature from insect song.
- **Status:** validation results on one split. The test sets are still locked. What is being tested now is under
  [In progress](#in-progress); a dated log of results is in [`notes/PROGRESS.md`](notes/PROGRESS.md).

## Data

All audio is public. Recordings are tested only on recordists who aren't in training.

| Source | What it adds | Recordings used | Used for |
|---|---|---|---|
| [xeno-canto](https://xeno-canto.org) (via GBIF) | Recordings where the recordist logged the air temperature | 13,594 eligible, 207 species | Temperature and naming |
| [ECOSoundSet](https://doi.org/10.5281/zenodo.18636037) | Finely annotated European recordings, new recordists | 2,913 training | Naming |
| [iNaturalist](https://www.inaturalist.org) (via GBIF) | Phone recordings by many observers | 4,454 training, 452 held out | Naming |
| [BioAcoustica](https://bio.acousti.ca) | Mostly Natural History Museum, London tapes | 981 training | Naming |
| xeno-canto, unused rows | Rows outside the original split | 1,634 training | Naming |
| [Meteostat](https://meteostat.net) | Hourly air temperature at the nearest weather station | 5,422 matched (train and validation); 647 labelled | Temperature baseline; labels for one test run |

The current naming CNN trains on 17,576 recordings. New audio now comes only from sources that allow AI training:
robots.txt open to AI crawlers, no `ai-train=no` or similar reservation, terms that allow automated download and
machine learning, a per-file licence that allows derivatives, and no account, key or bot check. Nothing further is
fetched from iNaturalist, xeno-canto or observation.org, and recordings already held stay (`notes/DECISIONS.md`,
D41). Licences and citations are under [Data and licences](#data-and-licences).

## Results

All numbers are on fold-1 validation: 794 recordings of 91 species from 59 recordists, none of them seen in
training, except where a row or column names the held-out iNaturalist observers (422 recordings from 203
observers). Ranges are 95% intervals from a bootstrap over recordists.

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
of the first-to-current comparison: `notes/METHOD.md`. Commands that train and score both networks:
[Reproduce](#reproduce).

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

Stated plainly, the CNN mostly predicts each species' average temperature. Against that simplest baseline (the
species' mean training temperature) its recordist-weighted error is 3.06 °C against 3.41 °C
(`experiments/weather_labels/README.md`).

**Against a weather station.** For validation recordings with a date, a clock time and a place, the nearest weather
station within 100 km gives the air temperature at that hour (`experiments/weather_labels/`):

| 218 recordings from 43 recordists | Error, each recordist weighted equally | Within-species slope |
|---|---|---|
| Station temperature alone | 2.67 °C [2.10, 3.25] | 0.69 |
| Station blended with the species mean (fitted on train) | 2.35 °C [1.80, 2.98] | |
| CNN (v3_s0) | 3.00 °C [2.35, 3.78] | 0.21 |
| Species mean | 3.73 °C | |

The blend beats the CNN by 0.65 °C (range 0.11 to 1.21), also without Poveda. These rows aren't the easy ones for
the CNN (3.00 °C here, 3.29 °C on the other 576). The station reads place and hour, not the song, so it is a
reference line beside the audio results, not an input to the network and not a ceiling (`notes/DECISIONS.md`, N4).

### Species naming

| | Combined network | Naming-only | Naming-only + ECOSoundSet | Naming-only, expanded data |
|---|---|---|---|---|
| Top-1 | 54.7% | 65.2% | 70.4% | **73.2%** |
| Species-balanced top-1 | 44.4% | 55.7% | 60.7% | **63.6%** |
| Recordist-balanced top-1 | 55.2% | 67.9% | 70.5% | 78.8% |
| Top-5 | 78.6% | 83.5% | 84.3% | 87.9% |
| Held-out iNaturalist observers, recordist-balanced top-1 | | | 54.1% | **86.1%** |

Going from one network doing both jobs to a dedicated naming network with more data raised top-1 from 54.7% to
73.2%. The last column is the current naming network, xd_N1. The last row is a second development set of 422
recordings from 203 iNaturalist observers that no network trained on (`notes/DECISIONS.md`, D11 and D40). The
networks in the last two columns are scored with the same species prior there, so the class counts alone can't
explain the gain. Part of it is the source: the expanded network trained on other iNaturalist observers and the
control on none, and the gain is larger on lossy files than on lossless ones (+34.1 against +16.2 points).

**Three seeds of each recipe.** Each training recipe, expanded data and its control, was trained at seeds 0, 1 and 2.
The expanded data wins every seed pair (+2.8, +4.3 and +5.8 points species-balanced), and the mean is +4.3 (range
+0.9 to +8.5; +5.6 without Poveda), which meets the bar set before the runs. Averaging the three expanded networks
gives 67.8% species-balanced against xd_N1's 63.6% (+4.3, range −0.6 to +5.0) and 86.9% against 86.1% on the
iNaturalist observers. That range includes zero, so the average doesn't meet its bar and xd_N1 alone stays the
naming network (`notes/DECISIONS.md`, R12 and D40).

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

On its own, the third step's range includes zero. Averaged over three seed pairs, the species-balanced gain is
+4.3 points (range +0.9 to +8.5), which meets the bar set before the runs, and on held-out iNaturalist
observers, a source the earlier networks never trained on, the gain is about 30 points (+32.0 and +28.0
recordist-balanced at seeds 0 and 1; `notes/DECISIONS.md`, D40 and R12).

A third seed moves the expanded recipe's average by +1.46 points species-balanced on fold-1 validation (range
−0.96 to +2.90) and by −0.72 points on the iNaturalist dev set (range −2.05 to +0.54), so no further seed is
trained (`notes/DECISIONS.md`, R13). A survey of other archives for the thin classes (under 100 training
recordings) found too little to justify retraining: 143 fetchable recordings by new recordists under a licence
that allows derivatives, across 24 thin classes, with one class reaching 20 recordings
(`experiments/sourcing/thin_class_survey.md`, D4).

</details>

### Scope by group

Both networks keep all 203 species. Crickets (Gryllidae, Trigonidiidae and Gryllotalpidae, 30 species) are the
headline group, because both networks do best there with the data held, and tree crickets (Oecanthus) are the
headline temperature subset, the group Dolbear's law was written for (`notes/DECISIONS.md`, N5;
`experiments/scope/`).

| Group | Species | Naming, validation | Naming, iNaturalist observers | Temperature, CNN | Temperature, species mean |
|---|---|---|---|---|---|
| All species | 203 | 63.6% | 75.9% | 3.06 °C | 3.41 °C |
| Crickets | 30 | 78.4% | 81.3% | 2.71 °C | 2.82 °C |
| Tree crickets (Oecanthus) | 4 | 88.2% | 56.0% | **2.12 °C** | 2.84 °C |
| Katydids (Tettigoniidae) | 139 | 53.1% | 70.9% | 3.46 °C | 4.02 °C |
| Grasshoppers (Acrididae) | 34 | 69.6% | 77.3% | 3.70 °C | 3.64 °C |

Naming is species-balanced top-1 from xd_N1 (a wrong answer outside the group counts as wrong); temperature is the
error of v3_s0, each recordist weighted equally. Only tree crickets beat the species mean with a range that excludes
zero, and their validation set holds 2 species from 11 recordists, so the group is a subset, not a scope of its own.
Grasshoppers' typed labels barely follow the station temperature (within-species slope 0.34, against 0.84 for
crickets), and the CNN does no better than the species mean for them. Targets inside the cricket group, as aims
rather than adoption bars: naming 85% on validation and 88% on the iNaturalist observers, and temperature 2.2 °C or
less with a within-species slope of 0.6 or more (N5).

### What didn't work

- **Synthetic warming** (speeding a song up as if it were warmer) taught the network to respond to the sped-up
  copies (0.73 of the expected size, against 0.09 before), but it didn't help on real recordings.
- **Stronger regularisation** made the mean error worse by 0.29 °C.
- **Overfitting:** 0.89 °C on training recordings against 3.4 °C on new recordists.
- **25 extra song measures** beyond pulse rate barely helped a simpler model.
- **Temperature through a better namer.** Feeding the naming-only network's species probabilities into the
  temperature reader made the recordist-balanced error worse (+0.31 °C, range +0.01 to +0.67), and xd_N1's
  probabilities don't help either (+0.08 °C, range −0.18 to +0.37; `experiments/temp_posterior/`, N2). A reader
  trained on a naming network's probabilities hasn't been tested yet, so temperature stays with v3_s0 and its own
  species probabilities.
- **Museum thermometer labels.** Adding 767 BioAcoustica recordings with thermometer readings to temperature
  training was worse than its matched control (+0.44 °C recordist-balanced, range +0.12 to +0.78) and was dropped
  (D39).
- **Averaging weights within a run.** Averaging a run's last five or ten passes moved species-balanced top-1 by
  −0.4 to +2.5 points against its final pass, and by −1.7 to +0.9 points inside a two-seed average; not adopted
  (R10).
- **More seeds in the naming average.** The step from two members to three was +1.46 points on validation (range
  −0.96 to +2.90) but −0.72 on the iNaturalist observers (range −2.05 to +0.54), so no fourth seed is trained
  (R13).

### Limits

- The labels are air temperatures typed in by recordists, not the insect's body temperature. Typed labels come
  from 26 training recordists.
- One split. The expanded recipe and its control have three seeds each; the temperature network has two, and the second moved the
  recordist-balanced error by 0.21 °C (3.26 vs 3.06).

More detail: `notes/METHOD.md`, `experiments/warming_twins/README.md`, `experiments/song_features/README.md`.
Every research question with its status and evidence: `notes/RESEARCH_QUESTIONS.md`. Design decisions and their
trade-offs: `notes/DECISIONS.md`. Every result in date order: `notes/PROGRESS.md`.

## In progress

Each test below has its rule fixed in `notes/DECISIONS.md` before its result is read. No training results yet.

- **Noise mixing in naming training** (R14, D9). Training windows get stationary noise shaped like a real training
  recording's background, so loud songs are also seen faint. A scoring probe passed: the noise drops the loud third
  of the iNaturalist observers' recordings more than halfway to the faint third. The same noise 10 dB lower also
  hurts, so the probe shows the networks are fragile to this noise, not that it reproduces what makes faint
  recordings hard; the training run is the test of that. Judged on the iNaturalist
  observers: seed 0 must gain 1.0 point or more there, with a validation range not wholly below zero, before seeds 1
  and 2 run. The variant becomes the recipe if the mean of three seed differences has a range excluding zero, all
  three are positive, and on validation the mean is −1.0 points or better with a range not wholly below zero.
- **Weather-station labels for the temperature network** (R15). One run adds 647 iNaturalist and xeno-canto
  recordings, from recordists not in training, labelled with the station temperature minus 0.40 °C (the training
  mean of station minus typed). Adopted only if it beats its control by 0.10 °C or more recordist-balanced with a
  range excluding zero, in two seed pairs and without Poveda, and its change per recording follows the part of the
  temperature that month, latitude and hour don't predict (a slope whose range excludes zero). Stopped if the first
  seed pair shows no gain.
- **More audio.** New recordings only from sources allowed under D41. Each candidate passes a duplicate filter:
  a recording already held in any cache, by source id, by audio fingerprint, or from the same recordist, date and
  place with overlapping audio, is refused. Temperature labels come only from a thermometer value the source states
  or from a weather station, never from the song. A naming retrain waits until the new audio reaches 20 thin
  species (under 100 training recordings) with 20 recordings each from recordists new to the project, 10 of them
  from 3 or more recordists (E5).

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
BirdNET and Perch include some insects, but no published accuracy was found for them on Orthoptera beyond the probe
above. ECOSoundSet publishes no baseline model.

### Temperature

A literature search found no published machine-learning model that estimates air temperature from insect song. The standard method is
a chirp-rate formula per species (Dolbear's law and its successors), which is the baseline used here: 3.35 °C mean
error against the CNN's 3.38 °C. A weather-station lookup is a stronger reference where a station matches (2.35 °C
against the CNN's 3.00 °C on 43 recordists), but it reads place and hour, not the song.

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
| `data/` | Download, split and preprocessing scripts; recording lists, splits and checksums; provenance in [`data/README.md`](data/README.md) |
| `model/` | Networks, training, scoring and analysis. `cnn.py`, `train.py` and `evaluate.py` are earlier versions |
| `experiments/` | One folder per experiment: question, answer, logs and raw scores; index in [`experiments/README.md`](experiments/README.md) |
| `notes/` | Method (`METHOD.md`), decision log, research questions and the dated progress log |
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

**Meteostat** (hourly weather-station temperatures, `experiments/weather_labels/`), CC BY 4.0. Source: Meteostat
and its data providers (NOAA ISD and GHCN-Hourly, Deutscher Wetterdienst, METAR and SYNOP).

</details>
