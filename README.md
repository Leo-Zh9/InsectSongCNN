# chirp-thermometer

Can a neural network hear the air temperature in an insect's song?

Crickets and katydids chirp faster when it is warm, a pattern first written down as Dolbear's law
in 1897. This project trains ResNet-18 networks on xeno-canto recordings whose recordists logged the
air temperature (13,594 eligible recordings of 207 Orthoptera species), and, for naming the species, on
recordings added from ECOSoundSet, iNaturalist, BioAcoustica and further xeno-canto rows. Every network is
tested only on recordists it has never heard; temperature is compared against a chirp-rate formula and a
control for place, date and time of day.

## Results

Validation, fold 1: 794 recordings of 91 species from 59 recordists, none of them in training.
The locked test sets (fold-1 test and ECO-test) have not been read. Ranges are 95% recordist-bootstrap
intervals.

| | Chirp-rate formula | Network |
|---|---|---|
| Mean error | 3.35 °C | 3.38 °C [2.96, 3.58] |
| Mean error, each recordist weighted equally | 3.48 °C | 3.06 °C [2.50, 3.70] |
| Within-species slope (1 would be perfect) | 0.10 | 0.23 [0.11, 0.29] |
| Correlation after removing place, date and hour | 0.10 | 0.30 [0.17, 0.41] |

The network ties the formula on mean error, but it follows temperature changes within a species
better, and that holds after the place, date and hour control.

Naming the species, same val set (one seed per network):

| | Network above (both jobs) | Naming-only network | Naming-only, plus ECOSoundSet train | Naming-only, expanded data |
|---|---|---|---|---|
| Top-1 | 54.7% | 65.2% | 70.4% | **73.2%** |
| Species-balanced top-1 | 44.4% | 55.7% | 60.7% | **63.6%** |
| Recordist-balanced top-1 | 55.2% | 67.9% | 70.5% | 78.8% |
| Top-5 | 78.6% | 83.5% | 84.3% | 87.9% |

The last column is the current naming network. The three steps have different causes:
- 54.7% to 65.2% (+10.6 points, range +4.8 to +12.4) is separating the networks: same fold-1 data,
  draws, schedule and seed; only the temperature loss is off (`experiments/split_networks/`).
- 65.2% to 70.4% (+5.2 points, range +2.2 to +7.8) is adding ECOSoundSet train recordings to the
  naming-only network. That change also brought 35% more steps per pass, a species prior from the
  combined set and BatchNorm statistics from the combined mix, so the data's own share is not separated
  (`experiments/species_specialist/`).
- 70.4% to 73.2% (+2.8 points, range -2.2 to +8.2; species-balanced 60.7% to 63.6%, +2.8 points,
  range -1.2 to +10.0) is adding recordings from three more sources: iNaturalist observers, museum
  tapes from BioAcoustica and unused xeno-canto rows, 17,576 training recordings against 10,507. The
  run also took more optimiser steps than its control, so the data's own share is again not separated
  (`experiments/expand_data/`).

The range of that single pair includes zero, while the mean of two seed pairs (+3.6 points
species-balanced, range +0.1 to +8.0) sits on the bar set before the runs, a range that excludes zero,
and the gain on held-out iNaturalist observers, a source the earlier networks never trained on, is
about 30 points (+32.0 and +28.0 recordist-balanced in the two pairs; `notes/DECISIONS.md` D40).

Adding a third seed to the expanded recipe's average changes it by +1.46 points species-balanced on fold-1
val (range -0.96 to +2.90) and by -0.72 points unit-balanced on the iNaturalist dev set (range -2.05 to +0.54),
so no further seed is trained (`notes/DECISIONS.md` R13). A survey of further archives for the thin classes
(under 100 training recordings) does not reach the floor set for a data retrain: 143 fetchable recordings by
new recordists under a licence that allows derivatives, on 24 thin classes, one class at 20 recordings
(`experiments/sourcing/thin_class_survey.md`, D4).

These are naming gains only. Feeding the naming-only network's species probabilities into the
temperature reader above made the recordist-balanced error worse (+0.31 °C, range +0.01 to +0.67), so
temperature stays with the network above and its own probabilities. The current naming network's
probabilities do not help either (+0.08 °C, range -0.18 to +0.37; `experiments/temp_posterior/`). A
reader trained on a naming network's probabilities has not been tested. The expanded data did not change the
temperature network: a temperature run with the museum recordings that carry a thermometer label was worse than
its matched control (+0.44 °C recordist-balanced, range +0.12 to +0.78) and was rejected.

What did not work:
- Synthetic warming (speeding a song up as if it were warmer) taught the network to respond to the
  sped-up copies (0.73 of the expected size, against 0.09 before), but it did not help on real recordings.
- Stronger regularisation made the mean error worse by 0.29 °C.
- The network overfits: 0.89 °C on its training recordings against 3.4 °C on new recordists. It fits
  its training recordings far better than new ones; what it stores about them is not measured.
- Adding 25 song measures beyond pulse rate barely helped a simpler model.

Limits: the labels are air temperatures typed in by recordists, not the insect's own temperature;
one split; one seed per network, except a second temperature seed, which moved the recordist-balanced
error by 0.21 °C (3.26 against 3.06), and a second seed of the last two naming networks (the seed
pairs above). Details: `notes/FLAGSHIP_V3_RESULTS.md`, `notes/THERMAL_TWINS_RESULTS.md`,
`notes/SONG_FEATURES_REPORT.md`. Every research question, with its status and evidence:
`notes/RESEARCH_QUESTIONS.md`. Design decisions and the trade-offs behind them: `notes/DECISIONS.md`.

## How it works

1. `data/fetch_records.py` and `data/create_splits.py` list the recordings and split them so that a
   recordist (and every copy of a recording) falls on one side only.
2. `data/prepare_data.py` turns the first 60 s of each recording into 5 s spectrograms and loudness traces
   (details below).
3. `model/flagship.py` is the main network: a ResNet-18 (pretrained on images) reads the spectrograms,
   a rhythm branch measures pulse and chirp timing, a small transformer combines up to four windows, and
   temperature is read through the predicted species.
4. `model/score_flagship.py` scores it beside the baselines in `model/baselines.py`.

`model/cnn.py`, `model/train.py` and `model/evaluate.py` are the earlier versions. `notes/` and
`experiments/` hold the research log: plans fixed before each run, logs and raw scores.

## Data

The code is released under the MIT License (see `LICENSE`). The recordings are not part of it: each keeps its
own licence, as below.

Recordings and their temperature labels come from xeno-canto, accessed through GBIF:

Vellinga W P, Planqué B, Vellinga W (2026). Xeno-canto - Orthoptera sounds from
around the world. Xeno-canto Foundation for Nature Sounds. Occurrence dataset
https://doi.org/10.15468/76yp6j accessed via GBIF.org on 2026-11-29.

Each recording keeps the licence its recordist chose (81% of those used are Creative
Commons BY-SA; the rest are BY-NC-SA, BY-NC-ND, BY-NC or BY). Recordings are not
redistributed in this repository.

The naming networks (`data/eco_records.py` selects the recordings; `experiments/eco_finetune/`,
`experiments/species_specialist/`, `experiments/expand_data/`) also use recordings from ECOSoundSet:

Funosas Planas D (2026). ECOSoundSet: a finely annotated dataset for the automated
acoustic identification of Orthoptera and Cicadidae in North, Central and temperate
Western Europe. Zenodo. https://doi.org/10.5281/zenodo.18636037

ECOSoundSet is licensed CC BY-NC 4.0. It is used here for non-commercial research only,
and its recordings are not redistributed in this repository.

The current naming network (`experiments/expand_data/`) also trained on recordings from three
added sources, and was scored on a held-out part of the first:

- **iNaturalist**: 4,454 training and 452 held-out recordings from research-grade sound
  observations, listed through the GBIF copy of iNaturalist and fetched from iNaturalist itself:

  iNaturalist contributors, iNaturalist (2026). iNaturalist Research-grade Observations.
  iNaturalist.org. Occurrence dataset https://doi.org/10.15468/ab3s5x accessed via GBIF.org on
  2026-12-09.

- **BioAcoustica** (https://bio.acousti.ca): 981 recordings, most of them tapes of the Natural
  History Museum, London, listed from the tables of `github.com/BioAcoustica/audioblast_ingest` and
  fetched from `files.audioblast.org`.
- **xeno-canto**: 1,634 further recordings of the dataset cited above, rows that were in no part
  of the split.

Only files under CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA were taken from these three sources;
files with a no-derivatives licence or none were left out (`notes/DECISIONS.md` D5). The mix of
the recordings used is: iNaturalist CC BY-NC 3,734, CC BY 1,000, CC0 122, CC BY-SA 40,
CC BY-NC-SA 10; BioAcoustica CC BY 797, CC BY-SA 184; xeno-canto CC BY-NC-SA 862, CC BY-SA 767,
CC0 5. Every CC BY-family licence among them is version 4.0.

`experiments/expand_data/attribution.csv` lists each of these 7,521 recordings with its licence,
the credit its source publishes for it and the page of the recording or observation
(`data/make_attribution.py` rebuilds it). The original xeno-canto recordings are credited per
recording in `data/records.csv` (recordist and licence), and ECOSoundSet through the citation
above, so they are not repeated in that file. None of the added recordings is redistributed in
this repository.

Because part of the audio is licensed CC BY-NC or CC BY-NC-SA, the data and the networks trained
on it are for non-commercial use only.

## Data processing

`data/prepare_data.py` streams the first 60 s of each WAV recording once and keeps no audio. The 197 MP3s among the
eligible recordings are dropped, since MP3 encoders cut the top band in a way that reveals the recorder. Each recording
is decoded twice in one pass:

- At 44.1 kHz mono it is cut into 5 s windows, each stored as a dB spectrogram (window 256, hop 64, float16) with
  loudness statistics, a 2 kHz pulse envelope and a per-recording median background.
- At its native rate (up to 384 kHz) it gives eight octave-band power traces from 1 to 192 kHz at 2 kHz, so pulses above
  22 kHz survive, plus a 1 kHz band profile. Bands a recording cannot have are stored as NaN.
- A window counts as song when its loudest bin above 2 kHz rises at least 13 dB over the background at the 99th
  percentile (`data/song_rule.py`). In the 200-recording pilot, 27 recordings had their main song above 22 kHz, 16.6%
  after family weighting; 24 of them still show song below it.
- `data/decoded.csv` keeps the SHA-256 of both decoded signals, so a file changed upstream is caught on any later
  download. All settings are in `config.json`.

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

The naming network of record (xd_N1) needs the ECOSoundSet cache (`experiments/eco_finetune/README.md`,
Pipeline) and the added sources (`experiments/expand_data/README.md`, Reproduce), then:

    uv run --offline python -m model.train_flagship --task naming --eco-cache data/.cache/eco/v3 \
        --extra-cache inat=data/.cache/expand/inat/v3 --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 \
        --extra-cache xc=data/.cache/expand/xc/v3 --seed 0 --out data/.cache/flagship/xd_N1

The full preparation keeps about 95 GB of spectrograms.

## How this was built

Most code was written with Claude Code; the commit history records authorship.
