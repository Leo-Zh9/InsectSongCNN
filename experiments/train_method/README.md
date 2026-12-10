# Training method: which way of training gives the most accurate networks

This folder tests whether a different way of training would make the species and temperature networks more
accurate on new recordists. The short answer: none of the six candidates (T1, T5, T4, T3, S1, S3) reached the entry
bar, so the current recipe is kept for both networks. S2, S4 and the learning-rate variant were not run.

The plan, with every rule fixed before the first run, is PLAN.md. Amendments and final safeguards at its end
override anything earlier in it.

## Ground rules

- Goal: accuracy on new recordists.
  - Species network: species-balanced top-1.
  - Temperature network: recordist-balanced error.
- Every run saves each pass's evaluated weights and per-recording val predictions (`passes/`).
- Checkpoint selection, the cross-fit and the live-stop simulation come from `model/select_pass.py`. They never
  come from the `val_top1` field in history.jsonl, which ignores the species prior.
- The locked fold-1 test and ECO-test are untouched.

## Runs

| Job | Network | What changes | Command flags | Baseline |
|---|---|---|---|---|
| lr_range | species | learning-rate range test, train loss only | `model.lr_range` | |
| T0 | temperature | v3 recipe, seed 1 (variability, baseline) | `--seed 1` | v3_s0 (seed gap) |
| T1 | temperature | drop stage 2 | `--seed 1 --passes 4,0,10` | T0 |
| T5 | temperature | adaptive learning rate in the joint stage | `--seed 1 --passes 4,0,10 --lr-plateau` | T0 and T1 |
| S1 | species | one continuous schedule | `--seed 0 --task naming --eco-cache ... --schedule single` | species_s0 |
| S3 | species | species-balanced draws throughout | S1 plus `--draws-all-tempered` | species_s0 |
| T4 | temperature | joint from the start | `--seed 1 --passes 0,0,8` | T0 |
| T3 | temperature | temperature loss at half weight | `--temp-w 0.5` on the better of T0's and T1's recipe | T0 |
| S4 | species | dropout 0.2, weight decay 0.05 | S1 plus `--dropout 0.2 --wd 0.05`; runs last | species_s0 |

Run folders: data/.cache/flagship/tm_<job>. Run log: ledger.tsv.

## Known limits of the code

- A run resumed from a mid-pass checkpoint (only after a crash) does not repeat bit for bit. The transformer's
  dropout draws from torch's global random state, which the data loader also consumes. Resumes from a pass end are
  exact. Any resumed run is noted in the ledger.
- On CPU the val evaluation also consumes that random state. A run with val evaluations therefore has different
  dropout noise from a `--no-val` run (species_s0) even with identical batches. Batches, schedule and draws are
  unaffected.

## Results

Each entry below gives the run, then its screening comparison against the baseline (final passes, scored on CPU).

### Learning-rate range test (500 batches): no answer

- 500 batches with the learning rate ramped 0.01x to 100x of the current (1e-5 to 1e-1 for the non-ResNet group).
- The smoothed loss stayed at chance level (about 5.4, the log of the number of species) the whole way. It only
  drifted up to 1.09x its minimum at the top.
- The network learns too little in 500 batches from its start for a rise to show, so no edge was found.
- The rule for the learning-rate variant needs an edge, so it is not triggered by this.
- A longer test (3,000 batches) followed the screening runs (below).

### T0 (current recipe, seed 1): done

Temperature seed gap: T0 against v3_s0, same recipe, seeds 1 and 0. Final passes, scored on the CPU
(`seed_gap_temp.json`).

| | v3_s0 (seed 0) | T0 (seed 1) | T0 minus v3_s0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.06 °C | 3.26 °C | +0.21 (-0.13 to +0.59) |
| Pooled MAE | 3.38 °C | 3.63 °C | +0.25 (+0.12 to +0.60) |
| Species-balanced MAE | 3.60 °C | 3.66 °C | +0.06 (-0.01 to +0.30) |
| Species-balanced top-1 | 44.4% | 47.3% | +2.9 (-3.4 to +6.5) |
| Recordist-balanced top-1 | 55.2% | 60.9% | +5.7 (-3.3 to +15.0) |

- The same recipe moved 0.21 °C on the main temperature measure just by changing the seed, twice the 0.10 °C
  threshold.
- The threshold stays fixed (amendment C). What changes is confidence: a temperature candidate is called better
  only if its gain also beats 0.21 °C. Any candidate whose gain falls between 0.10 and 0.21 °C will be reported as
  inconclusive, and the current recipe is kept.
- Naming moved 2.9 points on species-balanced top-1, about the size of the 2-point threshold.
- The species seed gap used for verdicts still comes from the species confirmation pair, as planned.

Pass selection (`select_T0.json`): in the cross-check over 200 recordist splits, keeping the final pass beat both
picking the best pass in hindsight (0.18 °C worse) and simulated early stopping (0.06 °C worse). For this recipe the
final pass is the right pick.

### T1 (stage 2 dropped, passes 4,0,10, seed 1): done

Screening comparison against T0 (`screen_T1.json`, `select_T1.json`):

| | T0 | T1 | T1 minus T0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.264 °C | 3.272 °C | +0.007 (-0.40 to +0.41) |
| Pooled MAE | 3.63 °C | 3.68 °C | +0.05 (-0.30 to +0.17) |
| Species-balanced top-1 | 47.3% | 48.0% | +0.6 (-3.1 to +5.3) |

- T1 is not better on temperature (a gain of -0.007 °C, short of the 0.05 °C needed to enter confirmation), so it
  does not go to confirmation.
- Pass selection again favoured the final pass. In the cross-check, picking the best pass in hindsight was 0.10 °C
  worse and early stopping 0.07 °C worse.

T3's parent is T0's recipe (the current one), since T1 was not better. T3 is `--seed 1 --temp-w 0.5`. It runs after
T4, followed by the longer learning-rate range test (3,000 batches).

### T5 (adaptive learning rate on T1's recipe, seed 1): done

- In the final stage the learning rate held at its peak. The half-A rule cut it 0.3x after pass 7 of 10 and again
  after pass 9 (both cuts used).

Screening comparison, CPU (`screen_T5.json`, `select_T5.json`, `select_T0_halfT5.json`, `select_T1_halfT5.json`).
Recordist-balanced MAE:

| | Full val, final pass | T5 minus T0 (range) | Half B (T5 never watched it), final pass | Half B, pass picked on half A |
|---|---|---|---|---|
| T0 | 3.264 °C | | 3.118 °C | 3.263 °C |
| T1 | 3.272 °C | | 3.169 °C | 3.368 °C |
| T5 | 3.402 °C | +0.137 (-0.25 to +0.51) | 3.283 °C | 3.068 °C |

- Pooled MAE went the other way (T5 3.52 against T0 3.63, -0.11, range -0.21 to +0.07). Species-balanced top-1 was
  flat (47.6% against 47.3%).
- On the main measure, at the final pass, T5 is worse than both T0 and T1, on the full val and on the half it never
  watched. **It does not enter confirmation.**

Why:

- Holding the learning rate at its peak gave the best single passes of any run in this screen (3.11 °C at pass 3 of
  the last stage). It then drifted worse (3.40 °C by the end), and the half-A rule reacted too late to save it.
- Unlike T0 and T1, T5 gains from stopping. In the 200-split cross-check, simulated early stopping scored 3.257 °C
  against its final pass's 3.402 °C (better in 82% of splits). On half B the pass picked on half A scored 3.068 °C.
- Even so, T5 with stopping (3.257 °C) only ties T0's final pass (3.264 °C), a gain of 0.007 °C. That is far under
  the 0.05 °C entry bar and the 0.21 °C seed gap.
- Half B is small (30 recordists, 160 recordings), so its numbers are points only.

A faster-reacting variant (cut on the first flat pass, or cut deeper) might keep the early gain. It is not in the
plan, so it is listed here as an open question and not run.

### S1 (one continuous cosine, species network, seed 0): done

Screening comparison against species_s0 (`screen_S1.json`, `select_S1.json`):

| | species_s0 | S1 | S1 minus species_s0 (range) |
|---|---|---|---|
| Species-balanced top-1 | 60.7% | 59.4% | -1.3 (-3.4 to +3.7) |
| Pooled top-1 | 70.4% | 70.7% | +0.3 (-3.0 to +2.1) |
| Recordist-balanced top-1 | 70.5% | 71.9% | +1.4 (-6.2 to +8.7) |

- On the main measure S1 is 1.3 points lower, short of the 1-point gain needed to enter confirmation, so **it does
  not go to confirmation.**
- The continuous schedule has no restart dip, but its val curve dips in the middle instead. Recordist-balanced
  top-1 on half A fell from 72.6% at pass 6 to 64.7% at pass 10, while the learning rate was still high, and
  recovers as it falls.

Pass selection:

- In the 200-split cross-check, simulated early stopping beat the final pass by 1.5 points of recordist-balanced
  top-1 (better in 65% of splits). Picking the best pass in hindsight gained 0.1.
- This is the first species run with a val curve.
- Adoption needs a mean gain of 1 point across three or more new runs, so it waits for S3 and S4.

The one conditional species slot is decided by S1's half-A curve (recordist-balanced top-1, 3-pass mean). Both
triggers fire:

- The curve stopped gaining before pass 12 (passes 8 to 10, -1.7 to -2.3 points over 3 passes).
- The 3-pass mean still rose 1.4 points over the last 3 passes. The last three single passes are flat (71.5% each),
  so that rise is the mean catching up, not new gain.

**The slot goes to S2 (reduce-on-plateau for naming)**, the trigger that fired first. Conditionals run only after
confirmations.

### S3 (species-tempered draws in every pass, on S1's schedule, seed 0): done

Screening comparison against species_s0 (`screen_S3.json`, `select_S3.json`):

| | species_s0 | S1 | S3 | S3 minus species_s0 (range) |
|---|---|---|---|---|
| Species-balanced top-1 | 60.7% | 59.4% | 58.9% | -1.8 (-3.2 to +1.7) |
| Pooled top-1 | 70.4% | 70.7% | 70.8% | +0.4 (-3.9 to +1.9) |
| Recordist-balanced top-1 | 70.5% | 71.9% | 70.0% | -0.5 (-7.6 to +6.6) |

- On the main measure S3 is 1.8 points lower than species_s0 and 0.5 lower than its parent S1, so **it does not go
  to confirmation.**
- Species-balanced draws were meant to lift the species-balanced score. At the final pass they did not.
- Its species-balanced curve peaked at the start of the last third (62.1% at pass 9, a single evaluation) and
  drifted down to 58.9% as the learning rate fell.

Pass selection:

- In the 200-split cross-check, simulated early stopping was 1.2 points of recordist-balanced top-1 worse than the
  final pass (better in 41% of splits). The best pass in hindsight was 0.7 worse.
- Across the two species runs, stopping gained +1.5 (S1) and -1.2 (S3).

### T4 (joint from the start, passes 0,0,8, seed 1): done

Screening comparison against T0 (`screen_T4.json`, `select_T4.json`):

| | T0 | T4 | T4 minus T0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.264 °C | 3.370 °C | +0.106 (-0.30 to +0.48) |
| Pooled MAE | 3.63 °C | 3.74 °C | +0.11 (-0.46 to +0.31) |
| Within-species slope | 0.19 | 0.24 | +0.04 (-0.03 to +0.11) |
| Species-balanced top-1 | 47.3% | 40.6% | -6.7 (-10.6 to +0.7) |
| Recordist-balanced MAE, true species fed in | | | -0.241 (-0.63 to +0.15) |

- T4 is worse on the main measure, so **it does not go to confirmation.**
- Its best single pass came mid-run (3.235 °C at pass 3 of 8), then it drifted up.
- In the 200-split cross-check, neither the best pass in hindsight nor simulated early stopping beat the final pass
  (both about 0.03 °C worse).

Description, not a finding:

- With no species-only stage, T4 names 6.7 points worse, and its temperature error follows the naming.
- Fed the true species, T4's temperature readout is 0.24 °C better than T0's (range includes zero), and its
  within-species slope is a little steeper.
- So the joint-from-start network may learn the temperature mapping as well or better, while losing on naming,
  which the temperature prediction goes through.

### T3 (temperature loss at half weight, T0's recipe, seed 1): done

Screening comparison against T0 (`screen_T3.json`, `select_T3.json`):

| | T0 | T3 | T3 minus T0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.264 °C | 3.478 °C | +0.214 (-0.05 to +0.50) |
| Pooled MAE | 3.63 °C | 3.51 °C | -0.13 (-0.23 to +0.25) |
| Within-species slope | 0.19 | 0.19 | +0.00 (-0.05 to +0.03) |
| Species-balanced top-1 | 47.3% | 51.5% | +4.1 (+0.5 to +7.4) |

- On the main measure, at the final pass, T3 is worse, so **it does not go to confirmation.**
- It has the best single pass of any temperature run (3.094 °C at pass 2 of the last stage) and then drifts up to
  3.48 °C.
- In the 200-split cross-check, simulated early stopping scored 3.242 °C, 0.24 °C better than its own final pass
  (better in 96% of splits). That only ties T0's final pass (0.02 °C better, under the 0.05 °C entry bar).

Description, not a finding:

- Halving the temperature loss lets the joint network name better (+4.1 points species-balanced, range excluding
  zero, one seed).
- That fits the diagnostics' conclusion that the temperature loss pushes hard on the shared layers.
- The deployed naming comes from the separate species network, so this does not change it.

### Longer learning-rate range test (3,000 batches, species network): done

Result file: `lr_range_long.json`.

- The edge (smoothed train loss 1.5 times its running minimum) is at 62.5 times the current rates (the rest 6.3e-2,
  the ResNet 6.3e-3).
- The current rate is 1.6% of the edge. That is below a twentieth, so **the learning-rate variant's trigger
  fires:** S1 at about a tenth of the edge (`--lr-scale 6.25`, both groups, 10x ratio kept).

### Checkpoint selection across all new runs

Adoption comparison: cross-fitted live stop minus final pass.

| Network | Run | Gain | Better in |
|---|---|---|---|
| temperature | T0 | -0.060 °C | 33% |
| temperature | T1 | -0.067 °C | 28% |
| temperature | T5 | +0.144 °C | 82% |
| temperature | T4 | -0.027 °C | 52% |
| temperature | T3 | +0.236 °C | 96% |
| species | S1 | +1.5 points | 65% |
| species | S3 | -1.2 points | 41% |

- **Temperature:** positive in 2 of 5 runs, mean +0.045 °C, so **not adopted** (needs most runs positive and a mean
  of at least 0.05 °C). Stopping helps the runs that overfit late in the final stage (T5 held its learning rate
  high; T3 weighted temperature less) and costs the rest.
- **Species:** one gain, one loss, mean +0.15 points, **not adopted**.
- Both networks keep final-pass weights.

## Outcome

No candidate (T1, T5, T4, T3, S1, S3) reached the entry bar and no confirmation pair was run. The current recipe is
kept for both networks.

- Naming: species_s0's recipe. The current naming network is now xd_N1, the same recipe on expanded data
  (notes/DECISIONS.md D40).
- Temperature: v3_s0's recipe.
- Every screening range on the main measure includes zero, so the alternatives are inconclusive, not shown worse.
  The current recipe is kept because nothing beat it.

Three planned or triggered runs were **not run** and are recorded as untested, not rejected:

- S2 (reduce-on-plateau for naming). The conditional slot note in the S1 entry stays unchanged; S2 is not run.
- The learning-rate variant (S1 at 6.25 times the current rate). Its trigger fired, but the range test behind it
  measures training stability, not generalisation.
- S4 (dropout 0.2, weight decay 0.05).

The species seed gap was later measured as C1 minus species_s0 (`experiments/expand_data/seed_gap_naming.json`).
Status of every question: `notes/RESEARCH_QUESTIONS.md`.
