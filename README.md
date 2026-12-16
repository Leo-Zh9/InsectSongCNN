# Insect Song CNN

## Quick start

Name the species and estimate the air temperature on your own recording of a cricket, katydid or grasshopper. It
needs [uv](https://docs.astral.sh/uv/) and ffmpeg (on macOS `brew install ffmpeg`, on Debian or Ubuntu
`sudo apt install ffmpeg`):

    uvx --from git+https://github.com/Leo-Zh9/InsectSongCNN chirp-thermometer recording.wav

The first run installs the package (about 1.4 GB of Python packages, mostly PyTorch) and fetches the weights from
[Hugging Face](https://huggingface.co/Leo-Zh9/chirp-thermometer) (533 MB, checked file by file against the release
manifest) into `~/.cache/chirp-thermometer/v1`. On a Mac with uv and ffmpeg installed and empty caches, the first
reading took 88 s and each later one 8 s. The output is JSON: the likeliest species with probabilities, the
temperature in °C, a low-confidence flag and warnings.

For many files, from Python:

    # uv run --no-project --with git+https://github.com/Leo-Zh9/InsectSongCNN python batch.py recordings/
    import sys
    from pathlib import Path
    from chirp_thermometer import predict

    for f in sorted(Path(sys.argv[1]).glob("*.wav")):
        r = predict(str(f), top=1)
        print(f.name, r["species"][0]["name"] if "species" in r else r["reason"], r.get("temperature_c"))

What a recording needs:

- **Format:** any file ffmpeg reads; WAV or FLAC is best. A lossy file (MP3, AAC, Ogg) gets the `lossy_source`
  warning, and the temperature has no measured accuracy on lossy files.
- **Length:** at least one 5 s stretch where the insect sings clearly; the package reads only the first 60 s, so trim
  long files to the song. A file under 5 s returns `{"reading": null, "reason": "too_short"}`, and one where no stretch
  passes the song check returns the reason `no_song`.
- **Sample rate:** 44.1 kHz or above; lower rates get a warning, since no training recording has one. Mono or stereo.
- **Species:** 203 Orthoptera classes, mostly European and North American; `chirp-thermometer --species` lists them.
  A species outside the list still gets one of the 203 names, so watch `low_confidence` (top probability under 0.5).
- **Accuracy on new recordists:** on the test split, scored once at the end, the temperature error averages 3.85 °C
  with each recordist weighted equally (1.2 to 6.3 °C per recordist), and the first species name is right for 60.7%
  of recordings (55.8% with each species weighted equally). Validation read 2.80 °C and 78.8%. Readings pull toward
  20 to 28 °C, and inside a species the estimate barely follows the true temperature (The short paper, below).

The weights are for non-commercial use (CC BY-NC-SA 4.0); the code carries the MIT License.

## The study in plain words

Crickets, katydids and grasshoppers sing, and each species has its own song. Many of them also sing faster when it is
warmer, a pattern Dolbear described in 1897.

This study trains neural networks to do two things from a recording alone:

- **Name the species** that is singing, out of 203.
- **Estimate the air temperature** from how the insect sings.

The recordings come from public sound archives such as xeno-canto and iNaturalist. A network reads each recording as
a picture of its sound (a spectrogram) and as a measure of the chirp rhythm. Six networks do the work: four name the
species and two estimate the temperature.

Every score comes from recordists the networks never heard in training (a recordist is the person who makes a
recording). A network therefore cannot pass by recognising a familiar microphone or garden.

**Results so far:**

- **Naming.** On the 91 species the validation recordings cover, the networks name the right species 78.8% of the
  time, and the right species is among the top five guesses 92.6% of the time. On the test split, scored once at the
  end, those fall to 60.7% and 79.8%. The goal is above 90%.
- **Temperature.** The estimate is off by 2.80 °C on validation and 3.85 °C on test, with each recordist weighted
  equally; a chirp-rate formula given the true species is off by 3.48 and 4.66 °C. The goal is an error well under
  3 °C at every temperature; the estimate meets it only between 20 and 28 °C and is less accurate outside that
  range.
- **The main limit.** The temperature estimate mostly reflects when a species usually sings, not how fast this insect
  is singing. The temperature labels are numbers that 26 recordists type in, and five of them supply 96.9% of the
  labelled training recordings, so the networks see few examples of one species across a range of temperatures.

The full report follows.

## The short paper

I wrote the temperature experiment up as a short paper: [`paper/main.pdf`](paper/main.pdf). It asks whether a
network trained on public recordings beats a per-species chirp-rate rule, in the line of Dolbear's law, on recordists
it never heard, and whether it does so by reading the song.

I fitted the chirp-rate rule on the same 7,594 training recordings and gave it the true species, which the network
has to work out for itself. On 794 validation recordings from 59 new recordists, the network's error is 0.68 °C lower
than the rule's when each recordist counts equally (range −1.25 to −0.14). Pooled over recordings the two tie.

| Mean absolute error, °C | Each recordist equal [95% range] | Pooled | Per recordist: best, median, worst | Within-species slope |
|---|---|---|---|---|
| Species mean | 3.41 [2.83, 4.08] | 3.73 | 1.58, 3.75, 5.38 | 0.00 |
| Chirp-rate rule | 3.48 [2.86, 4.21] | 3.35 | 1.85, 3.69, 4.92 | 0.10 |
| Combined network (v3_s0) | 3.06 [2.50, 3.70] | 3.38 | 1.88, 3.30, 4.51 | 0.23 |
| TW23 | **2.80** [2.28, 3.38] | 3.27 | 1.69, 3.01, 5.78 | 0.26 |

The baselines get the true species; the networks do not. Per recordist covers the 13 recordists with 5 or more
validation recordings. A slope of 1 would mean the prediction follows temperature inside a species.

The averages hide a wide spread. The network's worst recordist does worse than the rule's, and above 28 °C the rule
wins. What interests me most is what the network reads: inside a species its prediction moves 0.26 °C
per degree, and inside one recordist's recordings of one species, away from the largest recordist, I find no
evidence that it follows temperature at all. The estimate mostly reflects each species' usual temperature.

After the weights were public I scored the test split once, under a protocol I fixed before removing the lock
([`experiments/final_test/`](experiments/final_test/README.md)): 4,094 recordings of 174 species from 22 more
recordists, one of whom holds 3,424 of them. The gap to the rule held, at −0.80 °C (range −1.43 to −0.23), and the
network now also leads pooled over recordings. Every method erred 1.0 to 1.4 °C more than on validation, and the
species naming the temperature reading leans on dropped from 72.6% to 55.8% species-balanced.

| Test split, read once, °C | Each recordist equal [95% range] | Pooled | Per recordist: best, median, worst | Within-species slope |
|---|---|---|---|---|
| Species mean | 4.80 [3.81, 5.93] | 3.86 | 2.91, 3.86, 5.68 | 0.00 |
| Chirp-rate rule | 4.66 [3.72, 5.78] | 3.84 | 2.91, 3.89, 5.90 | 0.02 |
| TW23 | **3.85** [2.96, 4.99] | 3.13 | 1.24, 3.36, 6.33 | 0.11 |

Per recordist covers the 13 test recordists with 5 or more recordings. The worst recordist is again the network's,
and above 28 °C it is again no better than the rule. So the validation levels were optimistic, while the comparison
with the rule survived the one clean check.

`paper/make_figures.py` rebuilds every number, table and figure in the paper from files in this repository. The six
trained networks are on Hugging Face at [Leo-Zh9/chirp-thermometer](https://huggingface.co/Leo-Zh9/chirp-thermometer)
under CC BY-NC-SA 4.0, with credits for every training recording; The package, below, shows how to run them.

## Results at a glance

| Model | Job | Headline on new recordists | Before |
|---|---|---|---|
| **NZ4** | Names 203 species classes | 78.8% top-1 [73.6, 85.8], 72.6% species-balanced (each species weighted equally) [66.5, 80.1], 92.6% top-5 [85.9, 95.0] | Expanded data (xd_N1), one network: 73.2% top-1 and 63.6% species-balanced; 19.5% for the first CNN |
| | Held-out iNaturalist observers | 89.3% recordist-balanced top-1 [85.8, 92.9] | 86.1% for the expanded-data network (xd_N1); 54.1% before the data expansion |
| **TW23** | Predicts air temperature | 3.27 °C mean absolute error (MAE) [2.84, 3.83]; 2.80 °C recordist-balanced (each recordist weighted equally) [2.28, 3.38] | Combined network (v3_s0), one network: 3.38 °C and 3.06 °C; chirp-rate formula 3.35 °C and 3.48 °C |
| | Tracks temperature within a species | slope 0.26 [0.14, 0.31], where 1 is perfect | Combined network (v3_s0) 0.23; formula 0.10 |
| **Final test** | Both models, read once on fold-1 test | Naming 60.7% top-1 [59.5, 72.8], 55.8% species-balanced [54.5, 63.8], 79.8% top-5; temperature 3.85 °C recordist-balanced [2.96, 4.99], 3.13 °C pooled, slope 0.11 | Chirp-rate formula 4.66 °C and 3.84 °C; species mean 4.80 °C |

Scores are on fold-1 validation (val in the records and file names): 794 recordings of 91 species from 59 recordists,
none in training. The held-out iNaturalist observers (dev in the records) are a second development set of 422
recordings from 203 observers. Ranges in brackets are 95% intervals from a bootstrap over recordists. One read of fold-1
test (4,094 recordings of 174 species from 22 recordists) came after every choice; every other number is development
evidence on one split. A dated log of results:
[`notes/PROGRESS.md`](notes/PROGRESS.md).

Four seeds of the temperature recipe exist: their pairs average a recordist-balanced 2.86 °C and all four together
read 2.77 °C, so TW23's 2.80 °C is the lowest of six pairs (R24).

![Progress by method for species naming and temperature](notes/progress.svg)

Each point is a method, in the order tried. The line is the model of record, and a cross is a method that does not
join it (`tools/progress_chart.py`).

## Data

All audio is public. Scoring uses only recordists who are not in training.

Fold-1 validation holds 794 recordings from 59 recordists, 443 of them Poveda's, so every comparison runs again
without Poveda. A lock file kept fold-1 test unread until the release and the read's protocol stood in the
repository; one run then scored it (`experiments/final_test/`). ECO-test, the test part of ECOSoundSet, decided the ECOSoundSet
adoption on 8 Dec and no longer counts as a clean test.

| Source | What it adds | Recordings used | Used for |
|---|---|---|---|
| [xeno-canto](https://xeno-canto.org) (via GBIF) | Recordings where the recordist logged the air temperature | 13,594 eligible, 207 species | Temperature and naming |
| [ECOSoundSet](https://doi.org/10.5281/zenodo.18636037) | Finely annotated European recordings, new recordists | 2,913 training | Naming |
| [iNaturalist](https://www.inaturalist.org) (via GBIF) | Phone recordings by many observers | 4,454 training, 452 held out | Naming |
| [BioAcoustica](https://bio.acousti.ca) | Mostly Natural History Museum, London tapes | 981 training | Naming |
| xeno-canto, unused rows | Rows outside the original split | 1,634 training | Naming |
| [Meteostat](https://meteostat.net) | Hourly air temperature at the nearest weather station | 5,422 matched (train and validation); 647 labelled | Temperature baseline; labels for TW23 |

With the expanded data (xd_N1), naming trains on 17,576 recordings. New audio now comes only from sources that allow
AI training: robots.txt open to AI crawlers, no `ai-train=no` or similar reservation, terms that allow automated
download and machine learning, a per-file licence that allows derivatives, and no account, key or bot check. Fetch
nothing further from iNaturalist, xeno-canto or observation.org; recordings already held stay (`notes/DECISIONS.md`,
D41).

### Licences

The code carries the MIT License (see `LICENSE`). The recordings are not part of it: each keeps its own licence, as
below, and this repository redistributes none of them. Part of the audio is CC BY-NC or CC BY-NC-SA, so the data and
the networks trained on it are for non-commercial use only.

<details>
<summary>Sources and licence counts</summary>

**xeno-canto** (recordings and temperature labels), accessed through GBIF (citation under References).
Each recording keeps the licence its recordist chose: 81% of those used are CC BY-SA, the rest CC BY-NC-SA,
CC BY-NC-ND, CC BY-NC or CC BY.

**ECOSoundSet** (naming networks only; selection in `data/eco_records.py`, used in `experiments/eco_finetune/`,
`experiments/species_specialist/` and `experiments/expand_data/`), licensed CC BY-NC 4.0 and used for
non-commercial research (citation under References).

**Added sources for the expanded data (xd_N1)** (`experiments/expand_data/`):

- **iNaturalist:** 4,454 training and 452 held-out recordings from research-grade sound observations, listed through
  the GBIF copy of iNaturalist and fetched from iNaturalist itself (citation under References).
- **BioAcoustica** (https://bio.acousti.ca): 981 recordings, most of them tapes from the Natural History Museum,
  London, listed from the tables of `github.com/BioAcoustica/audioblast_ingest` and fetched from
  `files.audioblast.org`.
- **xeno-canto:** 1,634 further recordings from the xeno-canto dataset under References, rows outside every part of
  the split.

From these three sources, only files under CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA enter; files with a
no-derivatives licence or none stay out (`notes/DECISIONS.md`, D5). The licence mix:

| Source | CC BY-NC | CC BY | CC0 | CC BY-SA | CC BY-NC-SA |
|---|---|---|---|---|---|
| iNaturalist | 3,734 | 1,000 | 122 | 40 | 10 |
| BioAcoustica | | 797 | | 184 | |
| xeno-canto | | | 5 | 767 | 862 |

Every CC BY-family licence among them is version 4.0. `experiments/expand_data/attribution.csv` lists all 7,521
added recordings with their licence, the credit their source publishes and a link to the recording or observation
(`data/make_attribution.py` rebuilds it). `data/records.csv` credits the original xeno-canto recordings per
recording (recordist and licence), and the citation under References credits ECOSoundSet.

**Meteostat** (hourly weather-station temperatures, `experiments/weather_labels/`), CC BY 4.0. Source: Meteostat and
its data providers (NOAA ISD and GHCN-Hourly, Deutscher Wetterdienst, METAR and SYNOP).

</details>

## Method

Both models build on a ResNet-18 that reads spectrograms, with a rhythm branch that measures pulse and chirp timing:
NZ4 averages four such networks and TW23 two.

- **Recordings and splits.** `data/fetch_records.py` and `data/create_splits.py` list the recordings and split them
  so each recordist, and every copy of a recording, falls on one side only.
- **Spectrograms.** `data/prepare_data.py` turns the first 60 s of each recording into 5 s spectrograms and
  loudness traces (below).
- **The network.** `model/flagship.py`: a ResNet-18 pretrained on images reads the spectrograms; a rhythm branch
  measures pulse and chirp timing at 1 ms steps, since timing is what changes with temperature (turning it off costs
  a third of naming top-1); band traces up to 192 kHz keep ultrasound, because many katydids sing above 22 kHz; a
  small transformer combines up to four windows; temperature comes through the predicted species, because each
  species has its own chirp-rate rule. A frozen AudioSet model (PANNs Cnn14) gives no head start over ImageNet
  weights, largely because its input stops at 14 kHz.
- **Scoring.** `model/score_flagship.py` scores it next to the baselines in `model/baselines.py`.

<details>
<summary>How recordings become spectrograms</summary>

`data/prepare_data.py` streams the first 60 s of each WAV recording once and keeps no audio. It drops the 197 MP3s
among the eligible recordings, because MP3 encoders cut the top band in a way that reveals the recorder. It decodes
each recording twice in one pass:

- At 44.1 kHz mono, it cuts the recording into 5 s windows, each stored as a dB spectrogram (window 256, hop 64,
  float16) with loudness statistics, a 2 kHz pulse envelope and a per-recording median background.
- At its native rate (up to 384 kHz), the recording gives eight octave-band power traces from 1 to 192 kHz at 2 kHz,
  so pulses above 22 kHz survive, plus a 1 kHz band profile. Bands a recording cannot contain hold NaN.
- A window counts as song when its loudest bin above 2 kHz rises at least 13 dB over the background at the 99th
  percentile (`data/song_rule.py`). In the 200-recording pilot, 27 recordings have their main song above 22 kHz
  (16.6% after family weighting); 24 of them still show song below it.
- `data/decoded.csv` keeps the SHA-256 of both decoded signals, so any later download catches a file that changes
  upstream. All settings are in `config.json`.

</details>

## Evaluation protocol

- **Sets.** All numbers are on fold-1 validation unless a row names the iNaturalist observers.
- **Measures (E2).** Species-balanced top-1 for naming and recordist-balanced mean error for temperature, since the
  networks are for any species and any recordist. The tables give the pooled measures as well.
- **Ranges.** A range comes from 2,000 bootstrap draws over recordists, paired when two networks meet on the same
  recordings.
- **What counts as a difference (E3).** A range that excludes zero, the same sign without Poveda, and the same sign
  in a second seed or population. Most results are therefore description.
- **Rules first.** Fix each rule in `notes/DECISIONS.md` before reading its result.
- **Targets (E6).** Naming top-1 above 90% with every species of 20 or more validation recordings at 85% or above;
  temperature error well under 3 °C in every band of true temperature.
- **Test sets.** One run scored fold-1 test, at the end, on the released models (Data). No other number in this
  report comes from it.

Design decisions and their trade-offs: `notes/DECISIONS.md`. Every research question with its status:
`notes/RESEARCH_QUESTIONS.md`. Experiment index: [`experiments/README.md`](experiments/README.md).

## Results

### Against the targets

NZ4 and TW23 meet neither target (`experiments/spread/spread.json`).

- **Naming top-1 above 90%:** 78.8%.
- **Each species with 20 or more recordings at 85%:** 11 of 16, the worst at 0 of 28. Those 16 are the species
  validation can judge, of 91 in validation and 203 classes; 22 of the 43 with 5 or more recordings reach 85%.
- **Temperature well under 3 °C in every band:** under 3 °C in 2 of 7 bands (20 to 28 °C, 423 of 794 recordings);
  3.6 °C at 16 to 20, 4.4 °C at 28 to 32, and 5.8 to 8.3 °C beyond. Per recordist the error runs from 1.7 to 5.8 °C
  over the 13 with 5 or more recordings.

### Naming: where each gain comes from

| | First CNN | Combined network (v3_s0) | Naming-only | Naming-only + ECOSoundSet | Expanded data (xd_N1) | Noise mixing, four-network average (NZ4) |
|---|---|---|---|---|---|---|
| Top-1 | 19.5% | 54.7% | 65.2% | 70.4% | 73.2% | 78.8% |
| Species-balanced top-1 | 13 to 14% | 44.4% | 55.7% | 60.7% | 63.6% | 72.6% |
| Recordist-balanced top-1 | | 55.2% | 67.9% | 70.5% | 78.8% | 84.8% |
| Top-5 | 41% | 78.6% | 83.5% | 84.3% | 87.9% | 92.6% |
| iNaturalist observers, recordist-balanced | | | | 54.1% | 86.1% | 89.3% |

The first CNN is a small 4-layer network trained from scratch (`model/cnn.py`, model A). The current networks start
from ImageNet image weights, not audio, and add the rhythm branch and a small transformer over windows
(`model/flagship.py`). Each step of the gain:

- 54.7% to 65.2% (+10.6 points, range +4.8 to +12.4): naming moves into its own network. Same data, sampling,
  schedule and seed; only the temperature loss is off (`experiments/split_networks/`).
- 65.2% to 70.4% (+5.2, range +2.2 to +7.8): ECOSoundSet training recordings join. The run also takes 35% more
  steps per pass and a species prior and BatchNorm statistics from the combined set, so nothing separates the
  data's own share (`experiments/species_specialist/`).
- 70.4% to 73.2% (+2.8, range −2.2 to +8.2; species-balanced +2.8, range −1.2 to +10.0): iNaturalist,
  BioAcoustica museum tapes and unused xeno-canto rows join, 17,576 training recordings instead of 10,507, with more
  optimiser steps than the control (`experiments/expand_data/`).

<details><summary>The expanded data over three seed pairs</summary>

The expanded data's range includes zero on one seed. Over three seed pairs (seeds 0, 1 and 2) the expanded data wins
every pair (+2.8, +4.3 and +5.8 points species-balanced), and the mean is +4.3 (range +0.9 to +8.5; +5.6 without
Poveda), which meets the bar set before the runs. On the iNaturalist observers, a source the earlier networks never
trained on, the gain is about 30 points (+32.0 and +28.0 at seeds 0 and 1). Scoring there gives both networks the
same species prior, so class counts alone cannot explain it. Part of it is the source: the expanded network trains on
other iNaturalist observers and the control on none, and the gain is larger on lossy files than on lossless ones
(+34.1 against +16.2). Averaging the three expanded networks gives 67.8% species-balanced against 63.6% for the
expanded-data network (xd_N1) alone (+4.3, range −0.6 to +5.0) and 86.9% against 86.1% on the observers; that range
includes zero, so the single network stays the naming network until noise mixing (`notes/DECISIONS.md`, D11, D40,
R12).

</details>

- 73.2% to 78.8% (+5.7, range +2.6 to +9.9; species-balanced 63.6% to 72.6%, +9.0, range +3.8 to +10.9): the trainer
  mixes real background noise into training windows, so the network also hears loud songs faint, and NZ4 averages
  four such networks (seeds 0 to 3). Noise mixing wins each seed pair against the same recipe without it (+8.3, +5.0,
  +3.9 and +1.2 points species-balanced); over seeds 1 to 3 the mean is +3.4 (range +0.2 to +5.4), past the bar set
  before the runs (R18, R19). Averaged four against four, noise gives +3.6 (range −0.1 to +7.2) of the gain and
  averaging the rest: the four plain networks score 69.0%. On the observers NZ4 scores 89.3% against 86.1% (+3.2,
  range −0.0 to +6.7). The gain shrinks with each seed (`experiments/noise_mix/`).

### Temperature

The temperature network names the species first and reads temperature through it.

| | First CNN | Chirp-rate formula | Combined network (v3_s0) | TW23 |
|---|---|---|---|---|
| Mean error | 3.62 °C | 3.35 °C | 3.38 °C [2.96, 3.58] | 3.27 °C [2.84, 3.83] |
| Mean error, recordist-balanced | 3.67 °C | 3.48 °C | 3.06 °C [2.50, 3.70] | 2.80 °C [2.28, 3.38] |
| Within-species slope (1 would be perfect) | 0.09 | 0.10 | 0.23 [0.11, 0.29] | 0.26 [0.14, 0.31] |
| Correlation after removing place, date and hour | 0.11 | 0.10 | 0.30 [0.17, 0.41] | 0.35 [0.16, 0.49] |

TW23 averages two networks. Each trains with 647 extra recordings whose label is the nearest weather station's
reading, and TW23 reads temperature through NZ4's species probabilities. Over two seed pairs the station labels cut
the recordist-balanced error by 0.28 °C (range 0.01 to 0.54), and both pairs improve (R20); the same average of the
two controls reads 3.12 °C. TW23's error is 0.68 °C lower than the formula's (range 0.14 to 1.25) and 0.61 °C lower
than that of the simplest baseline, the species' mean training temperature at 3.41 °C (range 0.03 to 1.16). Against
the combined network (v3_s0) its gain of 0.26 °C has a range that includes zero (−0.58 to +0.08), and on mean error
over recordings it ties the formula.

The slope asks whether the prediction rises when a recordist records the same species on a warmer day: 0.26 means a
recording 10 °C warmer moves the prediction by about 2.6 °C, so the network mostly predicts each species' average
temperature. The last row checks that the network is not guessing temperature from the place and time of a
recording. Details: `notes/METHOD.md`, `experiments/weather_labels/README.md`.

<details><summary>Against a weather station</summary>

For validation recordings with a date, a clock time and a place, the nearest station
within 100 km gives the air temperature at that hour (`experiments/weather_labels/README.md`):

| 218 recordings from 43 recordists | Error, recordist-balanced | Within-species slope |
|---|---|---|
| Station temperature alone | 2.67 °C [2.10, 3.25] | 0.69 |
| Station blended with the species mean (fitted on train) | 2.35 °C [1.80, 2.98] | |
| Combined network (v3_s0) | 3.00 °C [2.35, 3.78] | 0.21 |
| Species mean | 3.73 °C | |

The blend beats the combined network (v3_s0) by 0.65 °C (range 0.11 to 1.21), also without Poveda. These rows are not
the easy ones for it (3.00 °C here, 3.29 °C on the other 576). The station reads place and hour, not the song, so it
is a reference line, not an input and not a ceiling (`notes/DECISIONS.md`, N4).

</details>

### Best and worst cases

Averages hide the spread, so each headline comes with it (`experiments/spread/`).

| Naming, top-1 per species | Species | Worst | Lowest tenth | Median | Best | At 85% or above |
|---|---|---|---|---|---|---|
| 5 or more validation recordings | 43 | 0% | 56% | 86% | 100% | 22 |
| 20 or more validation recordings | 16 | 0% | 61% | 90% | 100% | 11 |

- The worst species, *Eugryllodes escalerae*, is 0 of 28: the network names 23 of them as its sister species
  *Eugryllodes pipiens*. All 28 come from one recordist.
- Top-1 follows training audio: species with 200 or more training recordings score 86% species-balanced, species with
  under 20 score 30%.
- The network is right 93% of the time when its top probability is 0.7 or more (59% of recordings); top-3 is 90.2%.
- A caller who knows the place and month can add about 1 point: 80.1% top-1 with a prior from training metadata,
  which helps inside the training regions and lowers top-1 outside them (`experiments/geo_prior/`).

<details><summary>Worst cases out of fold, on more species</summary>

Validation holds 11 species with enough recordists to read a floor. A second measure covers 139: three networks of
the naming recipe, each trained without a third of the training recordists and scored on that third
(`experiments/out_of_fold/`, R21). Each is a single network on two thirds of the recordists, so its scores are lower
than NZ4's.

| Out-of-fold, top-1 per species | Species | Worst | Lowest tenth | Median | At 85% or above |
|---|---|---|---|---|---|
| 20 or more recordings from 3 or more recordists | 139 | 0% | 24% | 66% | 16 |
| The same, without five large collections | 91 | 5% | 44% | 81% | 29 |

- 68.0% top-1 over 17,309 recordings; 84.2% recordist-balanced.
- Top-1 rises from 24% for species with under 20 training recordings to 82% at 200 or more; without the five
  large collections, from 46% to 84%.
- Species held mostly by one recordist score 41% against 69% for the rest, and 15 points lower at equal training
  recordings. Five large collections hold half the recordings; holding one out removes most of the training audio of
  its species.
- The place-and-month prior adds 1.9 points on these species (range +1.1 to +2.4) and lifts those at 85% from 16
  to 23; it costs 10 points on recordings made over 500 km from any training recording of their species.

</details>

| Temperature error | Median | 90th percentile | Worst | Within 3 °C | Within 5 °C |
|---|---|---|---|---|---|
| TW23 | 2.6 °C | 6.9 °C | 14.7 °C | 56% | 78% |
| Combined network (v3_s0) | 2.7 °C | 6.9 °C | 17.0 °C | 54% | 77% |

- Between 20 and 28 °C TW23's mean error is about 2.1 °C. Below 16 °C it is 5.8 to 8.0 °C, almost
  all of it from predictions too warm, and at 32 °C or above 8.3 °C, too cold: the network pulls toward the middle.
- Per recordist with 5 or more recordings (13 recordists) the error runs from 1.7 to 5.8 °C, against 1.9 to 4.5 °C
  for the combined network (v3_s0): the median recordist's error falls from 3.3 to 3.0 °C and the worst one's rises.
- Validation labels run from 9 to 40 °C. Always guessing the train mean gives 4.13 °C pooled, against the network's
  3.27 °C.

### Scope by group

Both models keep all 203 species. Crickets (Gryllidae, Trigonidiidae and Gryllotalpidae, 30 species) are the headline
group, because both models do best there, and tree crickets (Oecanthus) are the headline temperature subset, the
group Dolbear wrote his law for (N5; `experiments/scope/`).

<details><summary>Scores by group</summary>

| Group | Species | Naming, validation | Naming, iNaturalist observers | Temperature, TW23 | Temperature, species mean |
|---|---|---|---|---|---|
| All species | 203 | 63.6% | 75.9% | 2.80 °C | 3.41 °C |
| Crickets | 30 | 78.4% | 81.3% | 2.88 °C | 2.82 °C |
| Tree crickets (Oecanthus) | 4 | 88.2% | 56.0% | 2.09 °C | 2.84 °C |
| Katydids (Tettigoniidae) | 139 | 53.1% | 70.9% | 2.90 °C | 4.02 °C |
| Grasshoppers (Acrididae) | 34 | 69.6% | 77.3% | 3.35 °C | 3.64 °C |

Naming is the species-balanced top-1 of the expanded-data network (xd_N1), read before noise mixing (a wrong answer
outside the group counts as wrong); temperature is TW23's recordist-balanced error. All species and katydids beat the
species mean with a range that excludes zero. Crickets tie it, and score 0.17 °C behind the combined network (v3_s0)
at 2.71 °C, with a range that includes zero. Tree crickets score 0.75 °C under the species mean with a range that
includes zero (−1.60 to +0.15); their validation set holds 2 species from 11 recordists, so they are a subset, not a
scope of their own. Grasshoppers' typed labels barely follow the station temperature (within-species slope 0.34,
against 0.84 for crickets), and TW23's 0.29 °C gain over the species mean there has a range that includes zero (−1.13
to +0.56). Aims inside the cricket group, not adoption bars: naming 85% on validation and 88% on the iNaturalist
observers, temperature 2.2 °C or less with a within-species slope of 0.6 or more.

</details>

### Variants without a gain

| Variant | Result |
|---|---|
| **Temperature network started from the naming network.** | One seed gains 0.14 °C, the other loses 0.39 °C (range +0.07 to +0.74); the two-seed mean is +0.13 °C worse (R16, `experiments/temp_init/`). |
| **A cricket readings head for temperature.** | A separate readout predicts temperature for crickets: seed 1 −0.03 °C on cricket validation, seed 0 +0.44 °C (range +0.01 to +0.91); mean +0.21 (R17, `experiments/cricket_head/`). |
| **Averaging weights within a run.** | The last five or ten passes move species-balanced top-1 by −0.4 to +2.5 points against the final pass, and by −1.7 to +0.9 inside a two-seed average (R10). |
| **More seeds in the naming average.** | Two members to three: +1.46 points on validation (range −0.96 to +2.90), −0.72 on the iNaturalist observers (range −2.05 to +0.54), so no fourth seed (R13). |

## Challenges

Each entry gives a difficulty, the measurement that shows it, what the study tries and the outcome. "Not overcome"
means not overcome by the methods tried (E4). Where an entry has records, they follow it unchanged.

**A recordist on both sides of a split, and copied recordings.** A recordist on both sides lets a network score by
recognising a microphone and a site, and two sites can host one recording. New data passes a screen of names, dates,
places and audio fingerprints: it removes 2,430 iNaturalist, 141 BioAcoustica and 12 xeno-canto files under the
held-out rules, and 513, 67 and 11 as copies or species conflicts (`experiments/expand_data/README.md`). A later
audit finds 44 fingerprint hits across a split, all under the copy level, and no id match (D44). Outcome: partly
overcome.

**Lossy encoders reveal the recorder.** An MP3 or AAC encoder cuts the top band at an edge that depends on the
device, so a network can read the recorder and not the song. Three quarters of iNaturalist's files are lossy, so the
naming networks train on them and a measurement bounds the risk: a 16 kHz edge imposed on 141 lossless files moves
naming by at most 1 to 2 points (D6). The temperature networks train on lossless files only, and their station-label
runs still shift by file kind: 0.72 °C against their controls over two seeds, outside the bound (R22). Outcome:
partly overcome, for naming only.

**Song above the audible band.** Many katydids and some grasshoppers sing above 22 kHz: 27 of the 200 pilot
recordings, 16.6% after family weighting (`data/pilot/report.json`, `ultrasound`), 24 of them with song below it too
(`data/pilot/native.json`, `song_below_22k`). The input keeps band traces up to 192 kHz, and the study leaves out the
audio-pretrained Cnn14, whose input stops at 14 kHz (N3). No measurement shows a gain: switching the traces off
changes nothing on validation (`notes/METHOD.md`). Outcome: not shown.

**One network for both tasks.** The combined network (v3_s0) trains naming and temperature together, and the
temperature loss pulls hard on the shared layers (N1). With that loss off and all else equal, naming gains 10.6
points, on one seed (`experiments/split_networks/`). Sharing helps temperature and hurts naming, so the study gives
naming a network of its own. The cost: one recording passes through six networks (R25). Outcome: overcome for naming,
on one seed.

<details><summary>From the record</summary>

- **Temperature through a better namer.** The naming-only network's species probabilities make the recordist-balanced
  error worse (+0.31 °C, range +0.01 to +0.67), and those of the expanded-data network (xd_N1) do not help (+0.08 °C,
  range −0.18 to +0.37; `experiments/temp_posterior/`, N2). A reader trained on a naming network's probabilities is
  untested.

</details>

**Recordings from phones.** Before the data expansion a naming network scores 54.1% on the held-out iNaturalist
observers, who record on phones. iNaturalist, BioAcoustica and further xeno-canto recordings join training under the
screen of the first entry, and the score on the same observers rises to 86.1%, then to 89.3% for NZ4, the
four-network average with noise mixing. On validation the expanded data wins all three seed pairs and meets its bar
(E5, D40). Outcome: overcome for naming on the observers.

**Faint songs.** Errors gather where the song is faint: on the observers the faint third of recordings scores 80.1%
against 87.2% for the loud third (`experiments/naming_checks/evidence.md`, section 8). A loud recording turned down
by 12 dB still scores like a loud one, so level alone is not the cause. Noise mixing adds real background: it stops
at its first gate on the observers (0.9 points against 1.0), and a rule written after that result reopens it on
validation, where it passes (R18, R19). No breakdown by song level exists for the noise-mixed networks. Outcome:
partly overcome.

**Thin species.** Top-1 follows the training audio behind a species: under 20 training recordings a species scores
30% species-balanced, and the out-of-fold pass repeats the curve on 139 species (Best and worst cases). More audio is
the direct remedy, and other archives hold too little; a change of draws toward rare species cannot reach its own bar
and does not run. Outcome: not overcome.

<details><summary>From the record</summary>

- **Drawing rare or one-recordist species more often: not run.** The out-of-fold report puts the ceiling of a
  draw change near +1.9 points on the worst-species measure, under the +2.0 it has to show (R23).
- **More audio for thin classes** (under 100 training recordings): other archives hold 143 fetchable recordings by
  new recordists under a licence that allows derivatives, across 24 thin classes, one class reaching 20
  (`experiments/sourcing/thin_class_survey.md`, D4).

</details>

**One recordist holds most of validation.** Poveda holds 443 of the 794 validation recordings
(`experiments/noise_mix/scores_NZ_pairs.json`), and 48 of the 91 validation species have a single validation
recordist (`experiments/spread/README.md`). The main measures weight species or recordists equally (E2), every
comparison runs again without Poveda (E3), and an out-of-fold pass reads a floor on 139 species where validation
reads one on 11 (R21). Outcome: partly overcome. The measures change; the validation set does not.

**Run-to-run noise larger than most effects.** One trainer run twice differs from itself
(`experiments/split_networks/README.md`), and the gap between two seeds of one naming recipe has a range about 10
points wide (E3). Most candidate changes promise less. So each comparison pairs a run with a control at the same seed
and fixes its rule before reading the result. The price is power: two seed pairs find a true gain of 0.2 °C about one
time in three (R20). Outcome: partly overcome.

<details><summary>From the record</summary>

- One split. The naming recipes have four seeds each. The station-label gain rests on two seed pairs, and two
  seeds of one temperature recipe differ by up to 0.21 °C (3.26 against 3.06 for the combined network, v3_s0).

</details>

**Typed labels: few recordists, uneven care.** Every typed label is a number a recordist types beside an upload, and
the five largest recordists supply 96.9% of fold-1 train, the labelled training recordings
(`experiments/diversity/README.md`). The remarks say where a label comes from: 82.1% carry no caveat, 5.2% describe
an insect heated or cooled, 0.7% are no measurement (`experiments/temp_labels/README.md`). A weather station's
reading for the same place and hour differs from the typed label by 2.43 °C on validation, as mean absolute
difference: a spread between two readings, not a floor (N4). Outcome: not overcome.

<details><summary>From the record</summary>

- Labels are air temperatures typed in by recordists, not the insect's body temperature, from 26 training
  recordists. A further 647 recordings carry the nearest weather station's reading.

</details>

**Labels from new recordists.** New label sources are the remedy for the entry above, and each has a catch. Museum
thermometer readings make temperature worse. Station labels gain nothing through a run's own species probabilities;
through NZ4 on fresh seeds they gain 0.28 °C over two seed pairs and 0.19 °C over all four (R20, R24). Four times the
station rows, lossy phone files included, read 0.14 °C worse at the first seed. Outcome: partly overcome.

<details><summary>From the record</summary>

- **Station labels through a run's own species probabilities.** At seeds 0 and 1 the two pairs
  disagree (−0.25 and +0.31 °C), mean +0.03 °C (range −0.28 to +0.35; R15). On fresh seeds, through NZ4's
  probabilities, the same labels gain 0.28 °C and form TW23 (R20, `experiments/weather_labels/`).
- **Museum thermometer labels.** 767 BioAcoustica recordings with thermometer readings make temperature worse than
  the matched control (+0.44 °C recordist-balanced, range +0.12 to +0.78; D39).
- **Four times the station labels.** 2,517 recordings with a station label, lossy iNaturalist files included, against
  647: 2.995 °C against 2.852 at the same seed (+0.14, range −0.22 to +0.51), so the second seed does not run and
  TW23 remains the model of record (R22, `experiments/weather_labels/`).
- **TW23 is the lowest of six pairs.** Four seeds of its recipe exist; their pairs average 2.86 °C and all four
  read 2.77 (d −0.03 against TW23, range −0.14 to +0.08). Over all four seed pairs the station labels gain 0.19 °C
  (range 0.00 to 0.39; R24).

</details>

**The species-mean shortcut and the pull toward the middle.** Each species sings in its own season and climate, so
the species alone predicts temperature. Inside a species the reading follows the label with a slope of 0.26, where 1
is perfect, and the error grows toward the cold and hot ends (Against the targets); one offset only trades one end
for the other (R22). Four attempts follow: synthetic warming, stronger regularisation, hand-measured song features
and a loss on label differences. None lowers the error on real recordings. Outcome: not overcome.

<details><summary>From the record</summary>

- **Synthetic warming** (a song sped up as if warmer): the network learns to respond to the sped-up copies (0.73 of
  the expected size, against 0.09 before), with no gain on real recordings (`experiments/warming_twins/README.md`).
- **Stronger regularisation** makes the mean error worse by 0.29 °C.
- **Overfitting:** 0.89 °C on training recordings against 3.4 °C on new recordists.
- **25 extra song measures** beyond pulse rate barely help a simpler model (`experiments/song_features/README.md`).
- **Away from one recordist, no tracking shown.** Inside one recordist's recordings of one species, TW23's reading
  follows the typed temperature with a slope of 0.29 for Poveda and +0.01 for the others (range −0.15 to +0.21; 129
  recordings, 8 recordists), where a weather station follows it at 1.09 on 60 of them (R24). A loss on label
  differences inside one recordist's recordings of a species does not change that: on held recordists the slope reads
  0.10 against 0.16 without it, and the validation error 3.06 °C against 2.85 (R26).

</details>

**Sources that reserve AI training.** The robots.txt files of the main source sites reserve AI training or disallow
AI crawlers by name, while most recordings carry a licence that allows reuse (D41). The study keeps the recordings it
holds and fetches nothing further from those sites; a gate in code checks every new host (D43), and sourcing stops
(D46). xeno-canto alone still lists 2,426 usable recordings outside training, 123 of them by 45 new recordists
(`experiments/sourcing/README.md`). Outcome: a limit the study keeps.

## Limitations

- **One split for development.** Every choice came from fold-1 validation. The single test read came out worse
  in absolute terms: 3.85 °C against 2.80, and 55.8% species-balanced naming against 72.6%.
- **Unmeasured classes.** 112 of the 203 classes have no validation recording and 29 none in the test split.
- **The first 60 s.** The package reads only the first 60 s of a file.
- **Phone files.** Temperature has no score on them: no recording of the iNaturalist observers carries a thermometer
  label.
- **Low confidence.** Under a top probability of 0.5 the name is right about half the time; that covers 23.7% of
  validation.

`chirp_thermometer/MODEL_CARD.md` gives the full list.

## Comparison with published work

These numbers are not like-for-like: each study uses its own species, data and split. Published benchmarks hold out
random files, so the same recordist (microphone, site, often the same insect) can be in training and test. Here every
scored recordist is new, which is harder.

| Model | Source | Species | Held-out split | Result |
|---|---|---|---|---|
| NZ4 (four ResNet-18s averaged) | This repo | 91 in validation | New recordists only | 78.8% top-1, 72.6% species-balanced |
| InsectEffNet (EfficientNet CNN) | Faiß, Ghani & Stowell (InsectSet459) | 459 Orthoptera and cicadas | Random 60/20/20 by file | 72.2% accuracy |
| PaSST (audio transformer, AudioSet-pretrained) | Same paper | 459 | Random by file | 69.2% accuracy |
| CNN with a learnable LEAF front end | Faiß & Stowell (PLOS Comput Biol) | 66 (InsectSet66) | By file | 83% accuracy |
| Same | Same | 47 (InsectSet47) | By file | 86% accuracy |
| Perch 2.0 (Google DeepMind), linear probe | Reported in PULSE | 19 UK species, field recordings | Held out by site | Macro F1 0.329 (a detection metric, not top-1) |
| PANNs Cnn14 (AudioSet), frozen | This repo, `experiments/pretrained_probe/` | 91 | New recordists only | 12.7 points below a frozen ImageNet ResNet-18 (species-balanced) |

InsectSet459 is the closest match: the same sources (xeno-canto, iNaturalist, BioAcoustica) and top-1 accuracy. It
covers five times as many species, which is harder, but splits by file, which is easier. BirdNET and Perch include
some insects, but a search finds no published Orthoptera accuracy beyond the probe above. ECOSoundSet publishes no
baseline model.

A search finds no published machine-learning model that estimates air temperature from insect song. The standard
method is a chirp-rate formula per species (Dolbear's law and its successors), the baseline above. A weather-station
lookup is a stronger reference where a station matches, but it reads place and hour, not the song.

## Conclusion and open directions

The result so far is two models that miss both targets on recordists new to them. Naming at 78.8% comes from a
network of its own, more recordings from more people, real noise in training and an average of four runs. The
temperature error of 2.80 °C is lower than the species mean's and the chirp-rate formula's, and the reading still
mostly reports the species: no method tried raises the tracking inside a species.

- **Where it stands.** Sourcing stops: every remaining host fails the D41 gate (D46). The loss on label differences
  ends at its stop rule (R26). NZ4 and TW23 remain the models of record. No run distils the six: a single network
  reads under them on both tasks (R25). Release v1 of the six is on Hugging Face (The package).
- **What reopens it.** Typed or thermometer labels from recordists outside the 26, or a development set that can
  judge tracking inside a species (R24). A naming retrain waits until new audio reaches 20 thin species with 20
  recordings each from recordists new to the study, 10 of them from 3 or more recordists (E5).
- **Rules for new audio.** Each candidate passes a duplicate filter that refuses a recording already held in any
  cache, by source id, by audio fingerprint, or from the same recordist, date and place with overlapping audio.
  Temperature labels come only from a thermometer value the source states or from a weather station, never from the
  song.
- **Open questions.** `notes/RESEARCH_QUESTIONS.md` lists each with its status.

## The package and reproduction

### The package

The package reads one local audio file and returns the likeliest species with probabilities, the air temperature, a
low-confidence flag and warnings, through NZ4 and TW23. It matches the recorded outputs (N7,
`tools/release_parity.py`). `chirp_thermometer/MODEL_CARD.md` states its scores and limits.

The weights, six networks of 533 MB together, are on Hugging Face at
[Leo-Zh9/chirp-thermometer](https://huggingface.co/Leo-Zh9/chirp-thermometer) under CC BY-NC-SA 4.0, with the model
card and credits for every training recording. With [uv](https://docs.astral.sh/uv/) and ffmpeg, from the repository
root:

    uvx --from huggingface_hub hf download Leo-Zh9/chirp-thermometer --local-dir data/.cache/release/v1
    uv run python -m chirp_thermometer recording.wav --top 3

On a house cricket (*Acheta domesticus*) recorded by an iNaturalist observer held out of training
([observation 132507219](https://www.inaturalist.org/observations/132507219), CC0, August Frisk) it prints:

    {
     "species": [
      {"name": "Acheta domesticus", "family": "Gryllidae", "probability": 0.913188},
      {"name": "Gryllus bimaculatus", "family": "Gryllidae", "probability": 0.010209},
      {"name": "Gryllodes sigillatus", "family": "Gryllidae", "probability": 0.004384}
     ],
     "temperature_c": 20.7944,
     "low_confidence": false,
     "song_windows": 5,
     "read_seconds": 29.04,
     "warnings": []
    }

The observation carries no temperature, so this reading has no truth to check against.

`tools/export_release.py` writes the same files to `data/.cache/release/v1/` from the six training runs, and
`tools/build_hf_release.py` assembles the Hugging Face folder; `--release DIR` points the command at another copy. The
weights' licence leaves two points open, stated in the model card: 100 training recordings are CC BY-NC-ND, and CC
BY-NC-SA does not meet the same-licence condition of the CC BY-SA recordings. Read the
temperature only for lossless files of the 203 classes, and treat readings below 16 °C or above 28 °C as rough
(Results).

### Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or later. Run from the repository root. Preparation keeps
about 95 GB of spectrograms. The fetch commands show where the caches come from; the study's own source rule now bars
those hosts (D41).

    python3 data/fetch_records.py            # list recordings and labels
    python3 data/create_splits.py            # fixed splits
    uv run python data/prepare_data.py --w 256 --h 64
    uv run --offline python -m model.cache_v3
    curl -L -o data/.cache/pretrained/resnet18-f37072fd.pth --create-dirs \
        https://download.pytorch.org/models/resnet18-f37072fd.pth   # ImageNet ResNet-18 start, 44.7 MB
    uv run --offline python -m model.train_flagship --out data/.cache/flagship/v3_s0       # combined network v3_s0
    uv run --offline python -m model.score_flagship --run data/.cache/flagship/v3_s0
    uv run --offline --with pytest pytest   # tests run on synthetic data

The naming model NZ4 also needs the ECOSoundSet cache (`experiments/eco_finetune/README.md`, Pipeline), the added
sources (`experiments/expand_data/README.md`, Reproduce) and the noise pool. It is the average of four runs, seeds 0
to 3, each scored as in `experiments/noise_mix/README.md`:

    nice -n 10 uv run --offline python data/noise_pool.py     # writes data/.cache/noise_d9/
    uv run --offline python -m model.train_flagship --task naming --eco-cache data/.cache/eco/v3 \
        --extra-cache inat=data/.cache/expand/inat/v3 --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 \
        --extra-cache xc=data/.cache/expand/xc/v3 --noise-mix data/.cache/noise_d9 --seed 0 --out data/.cache/flagship/xd_NZ0

The temperature model TW23 also needs NZ4 and the two station-labelled caches
(`experiments/weather_labels/README.md`, R15 labels). It averages two runs, seeds 2 and 3, and reads each through
NZ4's species probabilities. The controls xd_TC2 and xd_TC3 are the same line without the two caches:

    uv run --offline python -m model.train_flagship --seed 2 --extra-cache inat=data/.cache/expand/inat/wx \
        --extra-cache xc=data/.cache/expand/xc/wx --out data/.cache/flagship/xd_TW2
    nice -n 10 uv run --offline python -I experiments/temp_posterior/extract.py xd_TW2    # per run, controls too
    uv run --offline python -I experiments/weather_labels/fresh_seeds.py 2 3
    uv run --offline python -I experiments/weather_labels/scorecard.py

## Paper and citation

[`paper/main.pdf`](paper/main.pdf) reports the temperature study: TW23 against a chirp-rate rule on recordists
new to both. `paper/make_figures.py` rebuilds every figure, table and number in it from files in this repository:

    uv run --with matplotlib python -I paper/make_figures.py

To cite the study or the models:

```bibtex
@misc{zhang2026chirp,
  author       = {Zhang, Leo},
  title        = {Reading air temperature from insect song on unseen recordists: a neural network against
                  chirp-rate rules},
  year         = {2026},
  howpublished = {\url{https://github.com/Leo-Zh9/InsectSongCNN}}
}
```

The weights: `Zhang, L. (2026). chirp-thermometer, release v1. https://huggingface.co/Leo-Zh9/chirp-thermometer`.

`CITATION.cff` holds the same entry for GitHub's citation button.

## References

Datasets, cited as their licences ask:

- Vellinga W P, Planqué B, Vellinga W (2026). Xeno-canto - Orthoptera sounds from around the world. Xeno-canto
  Foundation for Nature Sounds. Occurrence dataset https://doi.org/10.15468/76yp6j accessed via GBIF.org on
  2026-11-29.
- iNaturalist contributors, iNaturalist (2026). iNaturalist Research-grade Observations. iNaturalist.org. Occurrence
  dataset https://doi.org/10.15468/ab3s5x accessed via GBIF.org on 2026-12-09.
- Funosas Planas D (2026). ECOSoundSet: a finely annotated dataset for the automated acoustic identification of
  Orthoptera and Cicadidae in North, Central and temperate Western Europe. Zenodo.
  https://doi.org/10.5281/zenodo.18636037

Published work in the comparison:

- Faiß, Ghani & Stowell (2025). InsectSet459. https://arxiv.org/abs/2503.15074
- Faiß & Stowell (2023). PLOS Comput Biol. https://doi.org/10.1371/journal.pcbi.1011541
- PULSE (2026). https://arxiv.org/abs/2606.13236

## Repository map

| Folder | Contents |
|---|---|
| `chirp_thermometer/` | The inference package for the six networks, with its model card |
| `data/` | Download, split and preprocessing scripts; recording lists, splits and checksums; provenance in [`data/README.md`](data/README.md) |
| `model/` | Networks, trainers, caches and scorers that the pipeline or several experiments share. `cnn.py`, `train.py` and `evaluate.py` are earlier versions |
| `experiments/` | One folder per experiment: question, answer, the scripts that answer it, logs and raw scores; index in [`experiments/README.md`](experiments/README.md) |
| `notes/` | Method (`METHOD.md`), decision log, research questions and the dated progress log |
| `tests/` | Tests that run on synthetic data |
| `tools/` | The doc check, the release export and its parity check, the progress chart |

An id in brackets points into `notes/DECISIONS.md`; its letter names the section: E evaluation, N networks, R
training recipe, D data, P documentation.
