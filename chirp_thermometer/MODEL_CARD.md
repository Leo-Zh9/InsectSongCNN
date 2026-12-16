# Model card: chirp_thermometer, release v1

Two models read one recording of a singing cricket, katydid or grasshopper and return its species and the air
temperature. Decision ids (N7, R24, D5 and the like) point into `notes/DECISIONS.md`.

## What it returns

- **Species:** NZ4, the mean of four networks' probabilities over 203 Orthoptera species classes.
- **Temperature:** TW23, the mean of two networks that read air temperature in °C through NZ4's probabilities.
- **Input:** the song alone, from one local audio file. No place, date or hour enters (N4, N6).
- **Output:** JSON with the likeliest species and their probabilities, `temperature_c`, a `low_confidence` flag,
  the count of song windows, the seconds read and a list of warnings (`chirp_thermometer/reading.py`).

Weights: https://huggingface.co/Leo-Zh9/chirp-thermometer (CC BY-NC-SA 4.0). Code: https://github.com/Leo-Zh9/InsectSongCNN (MIT).
Paper: `paper/main.pdf`. With [uv](https://docs.astral.sh/uv/) and ffmpeg, one command installs the package, fetches
these weights into `~/.cache/chirp-thermometer/v1` (checked against the manifest's sha256) and reads a recording:

    uvx --from git+https://github.com/Leo-Zh9/InsectSongCNN chirp-thermometer recording.wav

On a Mac with empty caches the first reading took 88 s and each later one 8 s. `chirp-thermometer --species` lists
the 203 classes. Input: any file ffmpeg reads, WAV or FLAC best; at least one clear 5 s stretch of song within the
first 60 s; 44.1 kHz or above; mono or stereo. From a clone, `uv run python -m chirp_thermometer recording.wav` does
the same.

`predict(path)` in `chirp_thermometer/reading.py` gives the same reading as a Python dict, and `--release DIR`
points the command at weights kept elsewhere.

**Intended use:** research on Orthoptera song and on reading temperature from it, and checking the numbers below.
Non-commercial only. The temperature reading is a rough estimate for lossless recordings of the 203 classes; it is
no weather measurement and suits no decision about people or safety.

## Scores on recordists the networks never heard

- **Fold-1 validation** (val in the records and file names): 794 xeno-canto recordings, 91 species, 59 recordists.
  One recordist, Poveda, holds 443 of them.
- **The iNaturalist observers** (dev in the records): 452 held-out iNaturalist recordings, phone recordings by many
  observers; 422 from 203 observers pass the exclude list, 281 of them lossy. None has a thermometer label (R22).
- **Fold-1 test, read once** (`experiments/final_test/`): 4,094 xeno-canto recordings, 174 species, 22 recordists in
  no training or validation set; one recordist holds 3,424 of them. The protocol stood in the repository before the lock came
  off, and the script ran once on this release, after every choice above.

| Measure | Fold-1 validation | iNaturalist observers | Fold-1 test, read once |
|---|---|---|---|
| Naming top-1 | **78.8%** [73.6, 85.8] | 87.2% [83.9, 90.4] | 60.7% [59.5, 72.8] |
| Naming top-1, species-balanced | 72.6% [66.5, 80.1] | 89.9% [85.4, 93.4] | **55.8%** [54.5, 63.8] |
| Naming top-3 and top-5 | 90.2% and 92.6% | | top-5 79.8% |
| Temperature mean error, recordist-balanced | **2.801 °C** [2.277, 3.383] | no label | **3.855 °C** [2.955, 4.986] |
| Temperature mean error, pooled | 3.270 °C [2.84, 3.83] | no label | 3.132 °C [2.851, 3.808] |

- Sources: `experiments/noise_mix/scores_NZ_pairs.json` (naming), `experiments/spread/spread.json` (top-3 and top-5),
  `experiments/weather_labels/scores_TW23.json` (temperature). Ranges in brackets are 95% bootstrap ranges over 2,000
  draws of recordists (validation) or observers. Mean error is the mean absolute error (MAE); species-balanced
  weights each species equally and recordist-balanced each recordist.
- Without Poveda (351 recordings, 58 recordists): top-1 79.2%, species-balanced 70.9%, temperature 2.793 °C
  recordist-balanced and 3.322 pooled.
- Numbers on the iNaturalist observers use each network's own prior, as the package does. `README.md`'s 89.3% weights
  each observer equally under one shared prior; that measure reads 88.9% with own priors, and pooled top-1 reads
  87.2% either way. The species-balanced one covers the 21 species with 5 or more recordings from 3 or more
  observers.
- Four seeds of TW23's recipe read 3.125, 2.982, 2.852 and 2.932 °C alone. The six pairs average 2.860, all four
  read 2.774, and TW23's 2.801 is the lowest of the six pairs (R24; `scores_all_seeds.json`, same folder).
- For scale: each species' mean training temperature errs 3.41 °C recordist-balanced (`README.md`). On test it errs
  4.799 °C and the chirp-rate rule 4.655 °C, both given the true species; TW23 minus the rule reads −0.80 [−1.43,
  −0.23], and −0.80 [−1.47, −0.22] without the largest test recordist (`experiments/final_test/scores.json`).
- On test every method errs 1.0 to 1.4 °C more than on validation, and naming drops by 17 points species-balanced.
  The validation levels are therefore optimistic for a new recordist.

### Spread behind the averages

Fold-1 validation, from `experiments/spread/README.md` and `experiments/spread/spread.json`.
- **Naming per species:** of the 16 species with 20 or more validation recordings, 11 score 85% or above; the median
  is 90% and the worst 0 of 28. Over the 43 species with 5 or more: worst 0%, lowest tenth 56%, median 86%.
- **Temperature error:** median 2.58 °C, 75th percentile 4.68, 90th 6.94, 95th 8.25, worst recording 14.7.
  Within 1, 2, 3, 5 and 8 °C: 19%, 39%, 56%, 78% and 94% of recordings.
- **Temperature per species** (43 with 5 or more recordings): best 0.9 °C, median 2.9, worst 7.2. Per recordist
  (13 with 5 or more): best 1.7 °C, median 3.0, worst 5.8.

Error by the true temperature. The signed error is the reading minus the truth.

| True temperature | Recordings | Mean error | Mean signed error |
|---|---|---|---|
| Below 12 °C | 8 | 8.0 °C | +8.0 °C |
| 12 to 16 °C | 26 | 5.8 °C | +5.7 °C |
| 16 to 20 °C | 79 | 3.6 °C | +3.2 °C |
| 20 to 24 °C | 166 | 2.1 °C | +0.2 °C |
| 24 to 28 °C | 257 | 2.1 °C | −1.3 °C |
| 28 to 32 °C | 239 | 4.4 °C | −4.3 °C |
| 32 °C or above | 19 | 8.3 °C | −8.3 °C |

Error by the temperature TW23 reads, the only one a caller sees. Below 26 °C the truth is mostly higher than the
reading.

| Reading | Recordings | Mean error | Truth minus reading |
|---|---|---|---|
| Below 18 °C | 44 | 3.4 °C | +1.9 °C |
| 18 to 20 °C | 75 | 2.9 °C | +0.6 °C |
| 20 to 22 °C | 132 | 4.0 °C | +2.1 °C |
| 22 to 24 °C | 195 | 3.4 °C | +1.9 °C |
| 24 to 26 °C | 197 | 3.2 °C | +1.3 °C |
| 26 to 28 °C | 117 | 2.8 °C | +0.1 °C |
| 28 °C or above | 34 | 2.6 °C | −0.5 °C |

### Spread on the test split

Fold-1 test, from `experiments/final_test/scores.json`. Its spread helper stores the lowest value as `best` and the
highest as `worst`; for naming accuracy the order flips, and the lines below read it that way.
- **Naming per species:** over the 140 species with 5 or more test recordings, lowest 0%, lowest tenth
  4%, median 58%, highest 100%; 37 of them reach 85%. Over the 64 with 20 or more,
  median 67%.
- **Temperature error:** median 2.48 °C, 75th percentile 4.45, 90th 6.82, 95th 8.80, worst recording 18.6.
- **Temperature per species** (140 with 5 or more recordings): best 0.2 °C, median 2.8, worst
  7.5; the chirp-rate rule 0.7, 3.4 and 9.5. Per recordist (13 with 5 or more): best
  1.2 °C, median 3.4, worst 6.3; the rule 2.9, 3.9 and 5.9.

| True temperature | Recordings | Mean error | Mean signed error | Chirp-rate rule |
|---|---|---|---|---|
| Below 12 °C | 15 | 11.0 °C | +11.0 °C | 13.8 °C |
| 12 to 16 °C | 82 | 7.5 °C | +7.5 °C | 9.4 °C |
| 16 to 20 °C | 302 | 4.7 °C | +4.6 °C | 5.2 °C |
| 20 to 24 °C | 1,679 | 1.9 °C | +0.8 °C | 3.0 °C |
| 24 to 28 °C | 1,472 | 2.6 °C | −2.3 °C | 3.2 °C |
| 28 to 32 °C | 489 | 6.4 °C | −6.3 °C | 6.3 °C |
| 32 °C or above | 55 | 8.6 °C | −8.6 °C | 8.3 °C |

Above 28 °C TW23 does no better than the rule, and the pull toward the middle is stronger than on validation.

## What it cannot do

- **Hot and cold ends:** readings pull toward the middle. Validation labels run from 9 to 40 °C and readings from
  14.1 to 31.5 °C. Below 16 °C the reading runs 6 to 8 °C high; at 32 °C or above it runs 8 °C low. More seeds do not
  change the ends, and one offset trades one end for the other (R22, R24).
- **Tracking inside a species:** the record shows no tracking outside Poveda's recordings, and the measurement cannot
  tell a slope of 0 from one of 0.2 (R24). Inside cells of one recordist and one species, TW23's reading has a slope
  of +0.008 on the typed label (range −0.145 to +0.206 by cell draws; 129 recordings, 19 cells, 8 recordists) against
  0.292 in Poveda's cells (R24). Across validation the within-species slope is 0.255, where 1 is perfect (R20). The
  reading mostly reflects which species sings (inferred), not one insect warming or cooling.
- **Thin species:** species with under 20 training recordings score 61% top-1 and 30% species-balanced on validation
  (5 species, 44 recordings). 48 of the 91 validation species have under 5 validation recordings and the other 112
  classes have none, so most classes have no measured top-1. *Eugryllodes escalerae* scores 0 of 28 (`spread.json`).
- **Confidence under 0.5:** `low_confidence` marks a top probability under 0.5. That covers 23.7% of validation, and
  the name is right about half the time there, against 87.8% at 0.5 or above (`spread.json`, `by_confidence`). The
  flag compares only the listed species: for a species outside the 203, or a sound from no insect, the package still
  returns one of the 203 names, and no number here covers that case.
- **Phone and lossy files:** top-1 on the iNaturalist observers reads 89.7% on 281 lossy recordings (range 86.1 to
  92.9) and 82.3% on 141 lossless ones (range 76.1 to 88.7). The two groups differ in species and observers, so the
  gap measures no codec effect. Temperature has no score there. The typed labels come from 26 xeno-canto recordists
  and every station label belongs to a lossless file. TW23's networks read about 1.25 °C cooler than their controls
  on the observers' lossless files and 0.36 to 0.75 °C cooler on lossy ones, so the file kind can move the reading
  (R22).
- **Length, sample rate, speech:** the package reads the first 60 s of a file and counts only 5 s windows that pass
  the song rule. Native rates under 44.1 kHz are untested, since no training recording has one; so are more than two
  channels. No speech scan runs, so a voice over the song passes with no flag (N7).
- **Refusals:** `{"reading": null, "reason": code}` and exit status 1. Codes: `not_a_file` (only an existing local
  file passes, never a URL), `no_ffmpeg`, `unreadable`, `rate_above_cap` (a declared rate above 500 kHz),
  `too_short` (under 5 s), `no_song` (no window passes the song rule).
- **Warnings**, beside a reading: `lossy_source`, `rate_under_44100`, `first_60_s_only`, `ffmpeg_version_differs`.

## Training data, licences and credits

- **Naming networks:** 17,576 recordings: 7,594 of xeno-canto's fold-1 train, 2,913 from ECOSoundSet, 4,454 from
  iNaturalist, 981 from BioAcoustica and 1,634 further xeno-canto rows (`README.md`, Data;
  `experiments/weather_labels/README.md`).
- **Temperature networks:** the same 7,594 with temperatures typed by 26 recordists, plus 647 recordings with the
  nearest weather station's reading as label, 539 from iNaturalist and 108 from xeno-canto
  (`experiments/weather_labels/README.md`).
- **xeno-canto licences:** each recording keeps its recordist's licence. The 7,594 fold-1 train recordings that
  reach training: 6,650 CC BY-SA, 843 CC BY-NC-SA, **100 CC BY-NC-ND** and 1 CC BY (`paper/data/baselines_meta.json`).
  Vellinga W P, Planqué B, Vellinga W (2026). Xeno-canto - Orthoptera sounds from around the world. Xeno-canto
  Foundation for Nature Sounds. https://doi.org/10.15468/76yp6j via GBIF.org.
- **Added sources** (D5: CC0, CC BY, CC BY-SA, CC BY-NC and CC BY-NC-SA only), training and the iNaturalist observers
  together, the 647 station-labelled rows among them (297 CC BY-NC, 192 CC BY, 104 CC BY-NC-SA, 38 CC0, 16 CC BY-SA):
  iNaturalist 3,734 CC BY-NC, 1,000 CC BY, 122 CC0, 40 CC BY-SA and 10 CC BY-NC-SA; BioAcoustica 797 CC BY
  and 184 CC BY-SA; xeno-canto 862 CC BY-NC-SA, 767 CC BY-SA and 5 CC0. `experiments/expand_data/attribution.csv`
  credits all 7,521. iNaturalist contributors, iNaturalist (2026). iNaturalist Research-grade Observations.
  https://doi.org/10.15468/ab3s5x via GBIF.org. BioAcoustica: https://bio.acousti.ca.
- **ECOSoundSet**, CC BY-NC 4.0: Funosas Planas D (2026). ECOSoundSet: a finely annotated dataset for the
  automated acoustic identification of Orthoptera and Cicadidae in North, Central and temperate Western Europe.
  Zenodo. https://doi.org/10.5281/zenodo.18636037
- **Meteostat**, CC BY 4.0. Source: Meteostat and its data providers (NOAA ISD and GHCN-Hourly, Deutscher
  Wetterdienst, METAR and SYNOP).
- **Use:** non-commercial only (D5): the training audio includes CC BY-NC, CC BY-NC-SA and CC BY-NC-ND
  recordings. The weights carry CC BY-NC-SA 4.0 and the code the MIT License.
- **Shipped:** the repository carries the package code; https://huggingface.co/Leo-Zh9/chirp-thermometer carries the six weight
  files with `species.json`, `norm.json`, `frontend.json` and `manifest.json` (built by `tools/export_release.py`,
  assembled by `tools/build_hf_release.py`). Without them the command exits with status 2.
- **Credits:** the Hugging Face folder lists every training recording with its licence, rights holder and link:
  `credits/xeno-canto_fold1_train.csv` and `credits/added_sources.csv`. No audio ships (D1), and no list carries a
  temperature label.
- **Source sites' terms** (D41, D43): inaturalist.org's robots.txt sets `Content-Signal: search=yes,ai-train=no`;
  xeno-canto.org's disallows AI crawler user agents; files.audioblast.org, BioAcoustica's file host, disallows the AI
  crawler user agents the gate checks and sets `ai-train=no`. The recordings carry their recordists' licences.
  Recordings downloaded before the reservations came to light stay in training, and nothing further comes from those
  hosts.

### Licence of the weights

The weights carry CC BY-NC-SA 4.0: anyone may check and build on them, never for commercial gain. The training audio
does not fit any single licence cleanly:
- **No-derivatives audio:** 100 training recordings are CC BY-NC-ND. Creative Commons' guidance for AI training reads
  NoDerivatives as keeping such content out of training data
  (https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/). These recordings are in the training set.
- **Share-alike audio:** 6,650 training recordings are CC BY-SA and more are CC BY-NC-SA. Read as binding on the
  weights, CC BY-SA asks for CC BY-SA and the non-commercial sources ask for a non-commercial licence; no licence
  meets both. CC BY-NC-SA 4.0 keeps the non-commercial and share-alike terms and does not meet CC BY-SA's
  same-licence condition.
- **Whether these terms bind trained weights** depends on jurisdiction: Creative Commons states that its licences
  apply only where a use needs copyright permission. This card settles no legal question.
- **Reserved AI training:** the three hosts above reserve AI training in robots.txt. The recordings came before the
  reservations came to light; nothing further comes from those hosts.

## How the package compares with the scores above

- **Validation, from cache rows** (`tools/release_parity.py`, N7): the package's own outputs read 78.8, 72.6 and
  2.801. This covers the networks and the reading step, not the front end: no validation audio is on disk (D1).
- **The iNaturalist observers, from audio:** the 452 files match the caches at every stage. Decode, windows and song
  statistics match exactly, logits within 1e-4, temperature within 2e-4 °C. The stage reads no label.
- **Untested:** the front end on validation audio; native rates under 44.1 kHz; more than two channels; other ffmpeg
  versions; other machines (N7).
- **Fold-1 test:** scored once from cache rows with the release's networks and reading step, like validation
  (`experiments/final_test/`).

## Requirements

- Python 3.12 or later with torch, numpy and scipy (`pyproject.toml`).
- ffmpeg on the path. The manifest names ffmpeg 9.0.2; other versions are untested (N7) and raise
  `ffmpeg_version_differs`.
- Six networks run for each recording (R25): six weight files of 88,607,113 bytes each, about 532 MB together.
