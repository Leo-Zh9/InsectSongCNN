# ECOSoundSet fine-tune of flagship v3

Question: does adding recordings from new recordists (ECOSoundSet, CC BY-NC 4.0, Zenodo 18636037) make v3
better, especially at naming insects recorded by people it has never heard?

Short answer: yes for naming, not for temperature. On the new ECO-test recordists the fine-tuned network names
clearly more recordings correctly than the matched control, and naming on the existing validation set (fold-1 val)
is not worse. Temperature error does not change.

Background and reasons: `experiments/dataset_feasibility/README.md` (why ECOSoundSet),
`experiments/dataset_feasibility/v3_val_naming_by_species.csv` (naming top-1 rises with the number of recordists per
species: 26% with 1, 66% with 5 to 7).

## Design (fixed before any scoring)

- **Recordings** (`data/eco_records.py`, list in `selection.csv`): one species per recording, a species v3
  names, sample rate at least 44.1 kHz, recordist not in the study's data (name and surname checks), not on the same
  date and species within 5 km of one of its recordings. 3,853 recordings.
- **Split by recordist:** ECO-train 3,228 recordings from 38 people (744 with air temperature); ECO-test 625
  from 13 people (298 with air temperature; the largest air-temperature recordist of ECOSoundSet plus a seeded
  25% draw).
- **Runs**, both from v3's weights, identical steps (3 passes, learning rate x0.3, stage 3 joint loss):
  - `eco`: fold-1 train + ECO-train, species prior from the combined set;
  - `ctrl`: fold-1 train only (separates "new data" from "more training").
- Temperature loss only on recordings with an air temperature; leave substrate temperatures unused.
- **Scoring** (`model/score_eco.py`), once, all three together: naming on ECO-test and fold-1 val (pooled,
  species-balanced, recordist-balanced, top-5); temperature on fold-1 val; ECO-test temperature per recordist as
  description only (too few labelled recordists for a verdict).
- **Success:** `eco` minus `ctrl` naming top-1 on ECO-test has a range excluding zero, and fold-1 val naming
  and pooled temperature error are not worse with a range excluding zero.
- Unchanged: v3's files, the locked test set.

## Pipeline

1. `data/eco_download.py`: stream the 7 archives (101.7 GB), MD5-checked, keep only the selected WAVs.
2. `data/prepare_data.py` (unchanged) on the ECO records: spectrogram shards.
3. `model/cache_eco.py`: ECO cache, standardised with v3's statistics.
4. `model/finetune_eco.py`: the `eco` run, then the `ctrl` run.
5. `model/score_eco.py`: the joint scoring.

## Run notes

All 3,853 of 3,853 recordings download, every archive MD5-checked. Preparation runs without the 311 recordings
under 4.9 s, which cannot hold a 5 s window (prepare_data stops after 10 failures in a row, a rule built for
download errors), and the 301 five-second ones spread through the list. Spectrograms: 3,450 recordings, 21,104
windows; cache: 2,913 ECO-train and 491 ECO-test recordings with song (`logs/3_cache_meta.json`). Per-pass losses:
`logs/4_eco_history.jsonl`, `logs/5_ctrl_history.jsonl`.

## Results

Score all three networks together: v3, the matched control (`ctrl`: v3's data only, same steps) and the
fine-tune (`eco`: v3's data plus ECO-train). Every number has a recordist-bootstrap 95% range, and a difference
counts only if its range excludes zero. Raw numbers: `scores.json`. The scoring path reproduces v3 exactly (54.7%,
3.38 °C). Touch no part of the locked test set.

Data that goes in: 2,913 ECO-train and 491 ECO-test recordings with song (from 3,853 selected: 402 are too
short for a 5 s window, 1 does not decode, 46 have no song window). ECO-test holds 12 recordists the networks
have never heard.

### Verdict: success (meets the rule set in advance)

| Rule | Result |
|---|---|
| ECO-test naming top-1, eco minus ctrl, range excludes zero | **+9.2 points [+7.3, +12.5]**: met |
| Fold-1 val naming not worse | +1.5 [-1.3, +6.0]: met |
| Fold-1 val pooled temperature error not worse | +0.01 °C [-0.19, +0.11]: met |

### Naming on ECO-test (new recordists, new dataset)

| | v3 | ctrl | eco | eco minus ctrl |
|---|---|---|---|---|
| Top-1 | 51.5% | 50.7% | **59.9%** | +9.2 [+7.3, +12.5] |
| Species-balanced | 48.1% | 49.5% | **55.8%** | +6.3 [+4.4, +10.1] |
| Recordist-balanced | 46.4% | 43.2% | **50.8%** | +7.6 [+3.4, +12.2] |
| Top-5 | 74.9% | 73.7% | **81.3%** | +7.5 [+5.7, +12.9] |

The control (more training on the same data) gains nothing (-0.8 points), so the gain comes from the new data.

### Naming on fold-1 val (xeno-canto, unchanged population)

| | v3 | ctrl | eco | eco minus ctrl |
|---|---|---|---|---|
| Top-1 | 54.7% | 55.7% | 57.2% | +1.5 [-1.3, +6.0] |
| Species-balanced | 44.4% | 45.6% | **50.4%** | +4.8 [+0.7, +8.6] |
| Recordist-balanced | 55.2% | 56.1% | 60.3% | +4.2 [-1.8, +11.0] |
| Top-5 | 78.6% | 79.1% | 81.9% | +2.8 [-0.4, +3.9] |

### Temperature on fold-1 val (error in °C, lower is better)

| | v3 | ctrl | eco | eco minus ctrl |
|---|---|---|---|---|
| Pooled | 3.38 | 3.40 | 3.42 | +0.01 [-0.19, +0.11] |
| Species-balanced | 3.60 | 3.61 | 3.50 | -0.11 [-0.31, +0.06] |
| Recordist-balanced | 3.06 | 3.20 | 3.11 | -0.09 [-0.39, +0.20] |
| Within-species slope | 0.23 | 0.23 | 0.25 | +0.02 [-0.02, +0.09] |

No detectable change: every range includes zero. ECO-test temperature is description only (too few labelled
recordists for a verdict): the largest ECO-test recordist (234 recordings) 4.46 / 4.44 / 4.37 °C for v3 / ctrl /
eco against 4.58 for the species-mean baseline; the second (28) 5.02 / 4.89 / 5.25 against 3.99.

## What it means

- More recordists help naming, as the per-species table predicts: a large gain on the new recordists and a
  smaller one on xeno-canto, mostly for species-balanced top-1 (rarer species).
- Temperature does not move in this fine-tune (eco minus ctrl: pooled +0.01 [-0.19, +0.11], recordist-balanced
  -0.09 [-0.39, +0.20]). That is inconclusive, not a demonstration that more data cannot help temperature: only
  744 ECO-train recordings carry an air temperature. An earlier experiment shows that feeding the true species
  into v3's temperature reader changes its error little. No run tests a reader trained on better probabilities.
- The split-network experiment (`experiments/split_networks/`) finds a second, larger naming lever: removing the
  temperature loss from the shared network gives +10.6 points on fold-1 val. No run here tests whether the two
  gains add up. The combined run (`experiments/species_specialist/`, naming-only plus ECO-train) reaches
  70.4% on fold-1 val, +5.2 points over naming-only alone. That run also has more steps per pass, a combined
  prior and BatchNorm statistics from the combined mix, and one seed each.
