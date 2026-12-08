# ECOSoundSet fine-tune of flagship v3

Question: does adding recordings from new recordists (ECOSoundSet, CC BY-NC 4.0, Zenodo 18636037) make v3
better, especially at naming insects recorded by people it has never heard?

Background and reasons: `notes/DATASET_FEASIBILITY.md` (why ECOSoundSet), `notes/v3_val_naming_by_species.csv`
(naming accuracy rises with the number of recordists per species: 26% with 1, 66% with 5-7).

## Design (fixed before any scoring)

- **Recordings** (`data/eco_records.py`, list in `selection.csv`): one species per recording, a species v3
  names, sample rate at least 44.1 kHz, recordist not in our data (name and surname checks), not on the same
  date and species within 5 km of one of ours. 3,853 recordings.
- **Split by recordist:** ECO-train 3,228 recordings from 38 people (744 with air temperature); ECO-test 625
  from 13 people (298 with air temperature; Forstmeier plus a seeded 25% draw).
- **Runs**, both from v3's weights, identical steps (3 passes, learning rate x0.3, stage 3 joint loss):
  - `eco`: fold-1 train + ECO-train, species prior from the combined set;
  - `ctrl`: fold-1 train only (separates "new data" from "more training").
- Temperature loss only on recordings with an air temperature; substrate temperatures are not used.
- **Scoring** (`model/score_eco.py`), once, all three together: naming on ECO-test and fold-1 val (pooled,
  species-balanced, recordist-balanced, top-5); temperature on fold-1 val; ECO-test temperature per recordist as
  description only (too few labelled people for a verdict).
- **Success:** `eco` minus `ctrl` naming top-1 on ECO-test has a range excluding zero, and fold-1 val naming
  and pooled temperature error are not worse with a range excluding zero.
- Unchanged: v3's files, the locked test set.

## Pipeline

1. `data/eco_download.py`: stream the 7 archives (101.7 GB), MD5-checked, keep only the selected WAVs.
2. `data/prepare_data.py` (unchanged) on the ECO records: spectrogram shards.
3. `model/cache_eco.py`: ECO cache, standardised with v3's statistics.
4. `model/finetune_eco.py`: the `eco` run, then the `ctrl` run.
5. `model/score_eco.py`: the joint scoring.

Each step commits its log under `logs/` and a line below when it finishes.

## Progress
- 08 Dec 05:38: download done: 3,853 of 3,853 recordings, all 7 archives MD5-checked, 7 reconnects
- 08 Dec 06:16: spectrogram step restarted: prepare_data paused twice on runs of too-short recordings (its 10-failures-in-a-row rule, built for download errors; a third pause stops it). The 311 recordings under 4.9 s, which cannot hold a 5 s window, are left out before preparation and the 301 five-second ones are spread through the list (records_prep.csv); the same recordings come out, prepare_data.py unchanged.
- 08 Dec 06:23: spectrograms: 3,450 recordings, 21,104 windows; 402 too short in all (311 under 4.9 s left out beforehand, 91 more by prepare_data), 1 decode error
- 08 Dec 06:24: cache: 2913 ECO-train and 491 ECO-test recordings with song, 18490 + 1796 windows; v3 standardisation applied
- 08 Dec 06:54: eco run trained: pass 0: loss 4.791, 10 min, pass 1: loss 4.224, 10 min, pass 2: loss 3.899, 10 min
- 08 Dec 07:25: control run trained: pass 0: loss 3.656, 10 min, pass 1: loss 3.410, 10 min, pass 2: loss 3.116, 10 min
- 08 Dec 07:31: scored once: ECO-test naming eco minus ctrl +0.092 [0.073, 0.125]; fold-1 val +0.015 [-0.013, 0.06]; v3 reproduced: True; success rule met, see ECO_FINETUNE_RESULTS.md; full numbers in scores.json
