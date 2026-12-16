# Final test: the released models on fold-1 test, read once

**Question.** On fold-1 test, recordists that no model, rule or decision has seen, how do the released models do:
NZ4 naming and TW23 temperature, the six networks on Hugging Face (Leo-Zh9/chirp-thermometer, revision 699cc40)?

**Protocol, fixed before data/TEST_LOCK comes off** (notes/DECISIONS.md E1, E2, E3):
- **Models:** the release as published, no retraining, no tuning, no choice among runs. Baselines B1 (species mean)
  and B2 (chirp-rate rule), fitted on fold-1 train and given the true species, as on val.
- **Set:** the scored fold-1 test list with at least one song window, built by `build_test_cache.py` with val's clips
  snapshot, song rule and cache arithmetic. ECO-test stays out: it decided the ECOSoundSet adoption on 8 Dec
  (`experiments/eco_finetune/`), so it no longer measures new recordists cleanly.
- **Measures:** recordist-balanced MAE for temperature and species-balanced top-1 for naming (E2), with pooled MAE,
  within-species slope, partial correlation after place, date and hour, pooled and recordist-balanced top-1 and
  top-5 beside them. Ranges from 2,000 recordist draws, seed 0, paired for TW23 against B2 and B1. Every measure
  again without the largest test recordist, and by group (crickets, tree crickets, katydids, grasshoppers).
- **Spread:** per recordist and per species with 5 or more recordings (best, lowest tenth, median, worst), error by
  band of true temperature with the signed error, per-species top-1 with 5 and 20 or more recordings.
- **One read:** `score_test.py` runs once. Its outputs are the result whatever they show; nothing changes after it.
  Before the lock came off, the same script on val's cache reproduced val's record (2.801 °C, 3.477 °C, 78.8%).

## Run

    uv run --offline python -I experiments/final_test/build_test_cache.py
    uv run --offline python model/baselines.py --split exp1_fold1 --eval test
    uv run --offline python -I experiments/final_test/score_test.py

## Result

Pending the single run.
