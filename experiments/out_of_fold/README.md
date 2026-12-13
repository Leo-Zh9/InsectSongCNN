# Out-of-fold pass: worst cases measured on the training recordists

How does the naming recipe score each species on recordists it never heard, with enough recordists per species to
read a floor? Fold-1 val holds 11 species with 20 or more recordings from 3 or more recordists. The training set
holds 139, once each recording gets a prediction from a network trained without its recordist. Rule and use:
`notes/DECISIONS.md`, R21.

- Code: `folds.py` (the folds, exclusion lists and noise pools), `score.py` (each network scores its held-out fold),
  `report.py` (per-species and floor tables), `clauses.py` (R23's clauses). Tests: `tests/test_out_of_fold.py`.
- Counts: `folds.json`. Results: `report.json`, `clauses.json`. Lists, pools and predictions: `data/.cache/out_of_fold/` (git-ignored).
- Runs: xd_OF0 to xd_OF2, xd_NZ0's launch line with `--exclude-ids` and a noise pool without the held-out fold.

## Folds

| Fold | Recordings | Units | Species |
|---|---|---|---|
| 0 | 5,857 | 464 | 193 |
| 1 | 5,845 | 480 | 192 |
| 2 | 5,850 | 528 | 168 |

- A unit is the trainer's recordist. Units that share a duplicate training pair (D44, 412 pairs) or a refused
  account link (D12) stay in one fold: 17,576 recordings, 1,472 units.
- 139 of the 203 species keep 20 or more scored recordings from 3 or more units. 6 species have every unit in one
  fold.
- Each network trains on about 11,720 recordings, so a pass has about two thirds of xd_NZ0's batches.

## Results (13 Dec)

17,309 recordings scored from 1,472 units and 198 species, each by a single network that never heard its unit's
other folds. 139 species hold 20 or more scored recordings from 3 or more units (the floor species).

| Set | Recordings | Top-1 | Unit-balanced | Floor species | Worst | 10th pct | Median | At 85% |
|---|---|---|---|---|---|---|---|---|
| Every recording | 17,309 | 68.0% | 84.2% | 139 | 0.0% | 24.4% | 66.3% | 16 |
| Without chance hits | 17,142 | 67.9% | 84.0% | 139 | 0.0% | 24.4% | 66.3% | 14 |
| Without the five pinned units | 9,097 | 78.5% | 84.3% | 91 | 4.5% | 43.5% | 80.7% | 29 |

| Training recordings of the true species | Species | Recordings | Top-1 | Species-balanced |
|---|---|---|---|---|
| under 20 | 96 | 1,855 | 24.2% | 23.3% |
| 20 to 49 | 86 | 3,086 | 58.1% | 50.4% |
| 50 to 99 | 70 | 3,683 | 70.2% | 62.7% |
| 100 to 199 | 38 | 4,859 | 78.5% | 75.0% |
| 200 or more | 17 | 3,826 | 81.9% | 82.1% |

- **Top-1 follows the training recordings of the species.** Of the 139 floor species, 15 read under 25% (median 22
  training recordings, 5 units) and 16 read 85% or above (median 139 training recordings, 54 units).
- **Species that sit in one unit read lowest.** A species with half or more of its scored recordings in one unit
  reads under the others at equal supply: 16.9% against 48.2% under 20 training recordings, 45.8% against 55.0% at 20
  to 49, 53.8% against 73.8% at 50 to 99. Among the floor species, 48 such species read 41.0% against 68.9% for the
  other 91.
- **Five large units hold 8,212 of the recordings** (3,781, 3,016, 943, 462 and 10) and read 56.5% against 78.5%
  for the rest, lower in every bin and by 7.9 points within species (116 species). Each network heard those units
  through 3 to 15 pinned recordings of other species; 2.5% of their errors name a species pinned from their own unit,
  so the pins explain none of the gap. With a large unit held out, its species lose most of their training audio.
- **Congeners explain little.** 23.0% of errors name another species of the true genus; 22.2% for the 22 floor
  species under 85% with 100 or more training recordings.
- **Folds differ.** Pooled top-1 reads 60.3%, 66.0% and 77.7%, by where the large units fall; unit-balanced 85.2%,
  84.9% and 82.7%. Species-balanced top-1 over the floor species reads 59.3% (range 56.2 to 64.9 under unit draws).
- **By source:** iNaturalist 80.4% (4,454), BioAcoustica 70.4% (981), ECOSoundSet 68.0% (2,913), the xeno-canto
  subset 65.2% (1,612), fold-1 train 60.9% (7,349).
- xd_OF0 stopped on a full disk after 12 of 18 passes and resumed from its checkpoint without the saved random
  state, so its last 6 passes draw other batches than an unbroken run.

## Limits

- **Pins.** The trainer needs a fold-1 train recording of every species, and 23 species have one fold-1 unit. 24
  recordings (24 species, 5 units) therefore stay in every network and get no score. Those 5 units hold 8,455
  scored recordings, whose network heard the recordist through 3 to 15 pinned recordings of other species; the
  report gives every headline with and without them, and leaves out the 243 that share unit and species with a pin.
- **Chance fingerprint hits.** 168 held-out recordings have a chance-level audio match in another fold. The report
  flags them and gives every headline with and without them.
- **One residual pair.** Two units with near-identical keys (6 recordings, one species) sit in different folds.
- **Levels read low.** Each network trains on two thirds of the recordists, and the predictions come from single
  networks, not from NZ4.

## Reproduce

    uv run --offline python -m experiments.out_of_fold.folds --refused-links
    # train xd_OF0, xd_OF1 and xd_OF2 with each fold's exclusion list and noise pool
    uv run --offline python -m experiments.out_of_fold.score --fold 0     # then 1 and 2
    uv run --offline python -m experiments.out_of_fold.report
