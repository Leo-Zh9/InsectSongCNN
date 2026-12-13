# Out-of-fold pass: worst cases measured on the training recordists

How does the naming recipe score each species on recordists it never heard, with enough recordists per species to
read a floor? Fold-1 val holds 11 species with 20 or more recordings from 3 or more recordists. The training set
holds 139, once each recording gets a prediction from a network trained without its recordist. Rule and use:
`notes/DECISIONS.md`, R21. Results follow the three runs.

- Code: `folds.py` (the folds, exclusion lists and noise pools), `score.py` (each network scores its held-out fold),
  `report.py` (per-species and floor tables). Tests: `tests/test_out_of_fold.py`.
- Counts: `folds.json`. Lists, pools and predictions: `data/.cache/out_of_fold/` (git-ignored).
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
