# Data: where each file comes from

The repository stores no audio (DECISIONS D1). Caches, spectrogram shards and downloads live under `data/.cache/`,
which git ignores. Licences and citations are in the top-level README, under "Licences" and "References".

## Recording lists and checksums

| File | Written by | What it holds |
|---|---|---|
| `records.csv` | `fetch_records.py` | Every xeno-canto Orthoptera recording from the GBIF dataset: species, recordist, licence, date, place, typed air temperature |
| `flag_overrides.csv` | by hand, with a reason per row | Rows `fetch_records.py` and `select_xc_subset.py` exclude, such as implausible temperature readings |
| `altered_recordings.csv` | by hand, with a reason per row | Recordings described as altered audio (for example heterodyne output), left out (D19) |
| `duplicates.csv` | `find_duplicates.py` | Recordings that hold the same audio under different ids; `create_splits.py` keeps each set on one side |
| `clips.csv` | `prepare_data.py` | One row per stored 5 s window: shard, index, background index |
| `decoded.csv` | `prepare_data.py` | SHA-256 of both decoded signals per recording, so a check catches an upstream change |

## Splits

| Path | Written by | What it holds |
|---|---|---|
| `splits/` | `create_splits.py` | The current splits, one file per variant: `exp1_fold1` to `exp1_fold5`, `exp2_draw0` to `exp2_draw2`, `exp3_<family>` (columns recording_id, split, drop_reason) |
| `splits/CHANGES.csv` | `create_splits.py` | Every recording whose side or drop reason differs from `splits_v1/` |
| `splits/scored/` | per-split lists committed as fixed; `*_both.csv` and `judged_families.json` by `model/evaluate.py lists` | The val (validation) and test recordings scored per split (read by `model/data.py` and `model/baselines.py`) |
| `splits_v1/` | the first `create_splits.py` run | The first splits. Keep them: `create_splits.py` diffs against them and `tests/test_splits.py` asserts every recording keeps its side or drops out |
| `TEST_LOCK` | by hand | While it exists, no code computes a test prediction or metric (`model/baselines.py` checks it) |

## Pilot (`pilot/`)

The 200-recording pilot that fixes the spectrogram settings (`pilot.py`, `pilot_repr.py`). The song rule's statistic
takes the 99th percentile, not the 95th, of the smoothed per-frame excess above 2 kHz over a window: a short syllable
fills only a few percent of a window, so a 95th percentile can miss it.

- Inputs other code reads: `ids.txt` (the pilot recordings, kept out of every test list), `excluded.csv` (their leak
  groups, rewritten by `create_splits.py`; the first list is `excluded_v1.csv`), `labels.csv` (hand labels of pilot
  windows), `native.json` and `native_overrides.csv` (native-rate checks), `report.json` (the pilot summary, read by
  `build_expansion.py` and `prepare_ext.py`).
- Pilot records, written and read back only by `pilot.py`: `rule_256.json`, `rule_512.json`, `rates_256.json`,
  `rates_512.json`, `bg_256.json`, `time_256.json`, `time_512.json`, `clips_256.csv`, `clips_512.csv`. Also kept by
  `pilot.py` and `pilot_repr.py`: `time_full.json`, `wh.json`, `check_512.json`, `repr.json`, `repr_reads.csv`,
  `repr_stream.json`.

## Scripts by stage

- Listing and download: `fetch_records.py` (xeno-canto), `fetch_inat.py`, `fetch_bioacoustica.py`, `fetch_more.py`,
  `fetch_round4.py`, `fetch_round5.py`, `eco_download.py`, `eco_records.py`. Every host passes `source_policy.py`
  first (D41, D43).
- Splits and leak control: `create_splits.py`, `find_duplicates.py`, `fingerprint.py`, `fingerprint_gate.py`,
  `build_expansion.py`, `scan_late_rows.py`, `dedup.py`.
- Spectrograms: `prepare_data.py`, `prepare_ext.py`, `select_xc_subset.py`, `song_rule.py`, `speech_flag.py`,
  `noise_pool.py`, `cache_meta.py`.
- Labels and attribution: `inhouse_labels.py`, `make_attribution.py`, `make_attribution_more.py`.
- Surveys: `source_survey.py`.
