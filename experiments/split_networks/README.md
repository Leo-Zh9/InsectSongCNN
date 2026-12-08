# Split networks: would naming or temperature do better with its own network?

v3 is one network for both jobs. Its fold-1 val naming peaked at 57.8% during the naming stage, then slid to
about 51% once temperature training began (per-pass reads in v3's history.jsonl, never used for choices). Three
things change at that moment, so the slide alone does not say which one caused it:

| Change when stage 2 starts | Possible effect |
|---|---|
| temperature loss switched on | the two jobs pull the shared weights in different directions |
| draws switch from species-balanced to recording-uniform | rare species seen less often |
| learning rate restarts at its peak | learned features disturbed |

The two earlier test runs (ctrl_s0, warm_s0) drop 8 to 10 points exactly at that switch.

The aim is wider than "does temperature training hurt naming": it is whether either job would do better with
its own network. Approved 8 Dec 2026 (GPT + Leo), after review by a second agent.

## Runs (fold-1, seed 0, same cache, sampler, 4/4/10 schedule and restarts as v3; lengths fixed in advance)

1. `naming_s0`: v3's trainer with the temperature loss off in every stage (`--task naming`). Only the loss
   differs from v3, so a naming gain isolates the first row of the table.
2. `frozen_s0`: the naming network frozen (eval mode, the scorer's BatchNorm); only the temperature readout
   (16 readings, species bases and slopes) fitted on its features from the train recordings, 3,000 Adam steps
   at 0.01, v3's true-species loss (`model/frozen_head.py`). The "frozen listener".
3. `temp_s0` (optional, kept open whatever 1 shows): a second network with the naming loss off
   (`--task temperature`), combined at scoring with `naming_s0`'s species probabilities.

GPU rule: never two trainings at once; the ECOSoundSet fine-tune waits for any of these.

## Checks set before results

- **Reproduction:** `naming_s0`'s 4 naming passes run the same computation as v3's (same code path, seed,
  draws, loss). Its 4 stage-1 history lines must match v3's (val naming within 1 point per pass). If not, the
  code has drifted and the run is stopped. This checks reproducibility only; it says nothing about seed-to-seed
  spread (one seed per arm).
- **Scoring:** one paired read of fold-1 val (794 recordings, 59 recordists) for all runs together, final pass
  only, recordist bootstrap (`model/score_split.py`). Locked test set and ECO-test untouched.
- **Margins:** a naming gain counts if top-1 rises by at least 2 points with a range excluding zero
  (species- and recordist-balanced top-1 reported alongside). A temperature gain counts if the
  recordist-balanced error (primary) falls by at least 0.10 °C with a range excluding zero; pooled, true-species
  and predicted-species errors and the within-species slope reported alongside. Per-pass val curves are kept
  for choosing training length later, not for this verdict.

## Decision tree (set before results)

- Naming-only beats v3: evidence the temperature task hurts naming -> a split design is a real candidate.
- Naming-only ties v3: interference not detected under this schedule -> next, test the draw switch and the
  learning-rate restart.
- Frozen listener beats v3 on temperature: candidate for a light split (one trunk, frozen for temperature).
- Frozen listener ties or is worse: the naming features may drop what temperature needs -> run the dedicated
  temperature network (`temp_s0`).
- The design is chosen on measured generalisation across all of the above.

## Progress
- 08 Dec 03:40: reproduction check, revised in the open. The 1-point rule assumed bit-exact training; it is
  not met at stage 1 pass 0 (val naming 37.7% vs v3's 35.6%; train loss 3.7018 vs 3.6961). Cause tested on
  CPU, 3 batches on the real cache: v3's trainer (e682f41) and today's give identical losses to 15 digits (same
  data, draws and computation), yet today's trainer run twice differs from itself by as much as it differs from
  the old one (weights after 3 batches, max relative difference 0.20 vs 0.05). So the gap is run-to-run
  floating-point non-determinism, not code drift, and the run continues. The pass-0 gap (2.1 points) is the
  first measure of run-to-run spread; passes 1-3 are reported against v3's as they land. The verdict's 2-point
  naming margin stands.
- 08 Dec 06:14: naming-only run trained (18 passes); per-pass val naming: 0.377, 0.501, 0.568, 0.565, 0.589, 0.584, 0.617, 0.632, 0.611, 0.617, 0.631, 0.640, 0.649, 0.651, 0.659, 0.657, 0.654, 0.655
- 08 Dec 06:18: frozen listener fitted: train temperature L1 3.56 -> 1.25 C over 3000 steps
- 08 Dec 06:21: scored once: naming top-1 naming minus v3 +0.106 [0.048, 0.124]; recordist-balanced error frozen minus v3 +1.11 [0.486, 1.847] C; full numbers in scores.json
