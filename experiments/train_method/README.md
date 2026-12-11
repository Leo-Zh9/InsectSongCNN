# Training method: which way of training gives the most accurate networks

Does a different way of training make the species and temperature networks more accurate on new recordists?
Six candidates face the current recipe (T1, T5, T4, T3 for temperature; S1, S3 for species).
None reaches the entry bar, so the current recipe stays for both networks. S2, S4 and the learning-rate
variant stay unrun. `PLAN.md` fixes every rule before the first run; its amendments and final
safeguards override anything earlier in it.

## Ground rules

- Goal: accuracy on new recordists. Species network: species-balanced top-1. Temperature network:
  recordist-balanced error.
- Every run saves each pass's evaluated weights and per-recording val predictions (`passes/`).
- Checkpoint selection, the cross-fit and the live-stop simulation come from `model/select_pass.py`, never from
  the `val_top1` field in history.jsonl, which ignores the species prior.
- No run touches the locked fold-1 test or ECO-test.

## Runs

| Job | Network | What changes | Command flags | Baseline |
|---|---|---|---|---|
| lr_range | species | learning-rate range test, train loss only | `experiments.train_method.lr_range` | |
| T0 | temperature | v3 recipe, seed 1 (variability, baseline) | `--seed 1` | v3_s0 (seed gap) |
| T1 | temperature | drop stage 2 | `--seed 1 --passes 4,0,10` | T0 |
| T5 | temperature | adaptive learning rate in the joint stage | `--seed 1 --passes 4,0,10 --lr-plateau` | T0 and T1 |
| S1 | species | one continuous schedule | `--seed 0 --task naming --eco-cache ... --schedule single` | species_s0 |
| S3 | species | species-balanced draws throughout | S1 plus `--draws-all-tempered` | species_s0 |
| T4 | temperature | joint from the start | `--seed 1 --passes 0,0,8` | T0 |
| T3 | temperature | temperature loss at half weight | `--temp-w 0.5` on the better of T0's and T1's recipe | T0 |
| S4 | species | dropout 0.2, weight decay 0.05 | S1 plus `--dropout 0.2 --wd 0.05`; runs last | species_s0 |

Run folders: data/.cache/flagship/tm_<job>. Run log: `ledger.tsv`.

Known limits of the code: a run resumed from a mid-pass checkpoint (only after a crash) does not repeat bit for
bit, because the transformer's dropout and the data loader share torch's global random state; resumes from a pass
end are exact, and any resume is in the ledger. On CPU the val evaluation also consumes that state, so a run with
val evaluations has different dropout noise from a `--no-val` run (species_s0) even with identical batches.

## Results

Each run's screening comparison is against its baseline, final passes, scored on CPU. Ranges are in brackets.

### Learning-rate range tests

- **500 batches** (rate ramped 0.01x to 100x of the current, 1e-5 to 1e-1 for the non-ResNet group): no answer.
  The smoothed loss stays at chance (about 5.4, the log of the number of species) and drifts only to 1.09x its
  minimum at the top. The network learns too little in 500 batches for a rise to show.
- **3,000 batches** (`lr_range_long.json`): the edge (smoothed train loss 1.5 times its running minimum) is at
  62.5 times the current rates (the rest 6.3e-2, the ResNet 6.3e-3). The current rate is 1.6% of the edge, below
  a twentieth, so the learning-rate variant's trigger fires: S1 at about a tenth of the edge (`--lr-scale 6.25`,
  both groups, 10x ratio kept).

### T0: temperature seed gap (current recipe, seed 1)

T0 against v3_s0, same recipe, seeds 1 and 0 (`seed_gap_temp.json`):

| | v3_s0 (seed 0) | T0 (seed 1) | T0 minus v3_s0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.06 °C | 3.26 °C | +0.21 (-0.13 to +0.59) |
| Pooled MAE | 3.38 °C | 3.63 °C | +0.25 (+0.12 to +0.60) |
| Species-balanced MAE | 3.60 °C | 3.66 °C | +0.06 (-0.01 to +0.30) |
| Species-balanced top-1 | 44.4% | 47.3% | +2.9 (-3.4 to +6.5) |
| Recordist-balanced top-1 | 55.2% | 60.9% | +5.7 (-3.3 to +15.0) |

- The seed alone moves the main temperature measure 0.21 °C, twice the 0.10 °C threshold. The threshold stays
  fixed (amendment C), but a temperature candidate counts as better only if its gain also beats 0.21 °C; a gain
  between 0.10 and 0.21 °C is inconclusive and keeps the current recipe.
- Naming moves 2.9 points species-balanced, about the 2-point threshold. The species seed gap for verdicts comes
  from the species confirmation pair.
- Pass selection (`select_T0.json`): over 200 recordist splits the final pass beats the best pass in hindsight
  (0.18 °C worse) and simulated early stopping (0.06 °C worse).

### T1: stage 2 dropped (passes 4,0,10, seed 1)

| | T0 | T1 | T1 minus T0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.264 °C | 3.272 °C | +0.007 (-0.40 to +0.41) |
| Pooled MAE | 3.63 °C | 3.68 °C | +0.05 (-0.30 to +0.17) |
| Species-balanced top-1 | 47.3% | 48.0% | +0.6 (-3.1 to +5.3) |

A gain of -0.007 °C, short of the 0.05 °C entry bar: no confirmation (`screen_T1.json`, `select_T1.json`). The
final pass is again best: hindsight 0.10 °C worse, early stopping 0.07 °C worse. Since T1 is not better, T3
builds on T0's recipe (`--seed 1 --temp-w 0.5`).

### T5: adaptive learning rate on T1's recipe (seed 1)

In the final stage the rate holds at its peak; the half-A rule cuts it 0.3x after pass 7 of 10 and again after pass
9 (both cuts used). The fixed halves exist because T5's `--lr-plateau` scheduler watches half A only; `--half-from`
reads T0 and T1 on T5's own halves, and a half-B read never sees half B in selection. Recordist-balanced MAE
(`screen_T5.json`, `select_T5.json`, `select_T0_halfT5.json`, `select_T1_halfT5.json`):

| | Full val, final pass | T5 minus T0 (range) | Half B (T5 never watched it), final pass | Half B, pass picked on half A |
|---|---|---|---|---|
| T0 | 3.264 °C | | 3.118 °C | 3.263 °C |
| T1 | 3.272 °C | | 3.169 °C | 3.368 °C |
| T5 | 3.402 °C | +0.137 (-0.25 to +0.51) | 3.283 °C | 3.068 °C |

- At the final pass T5 is worse than T0 and T1 on full val and on the half it never watched: no confirmation.
  Pooled MAE goes the other way (3.52 against 3.63, -0.11, range -0.21 to +0.07); species-balanced top-1 is flat
  (47.6% against 47.3%).
- Holding the rate high gives the best single passes of the screen (3.11 °C at pass 3 of the last stage), then
  drifts to 3.40 °C; the half-A rule reacts too late.
- Unlike T0 and T1, T5 gains from stopping: 3.257 °C against its final 3.402 °C (better in 82% of 200 splits); on
  half B the pass picked on half A scores 3.068 °C. Even so it only ties T0's final pass (3.264 °C), a gain of
  0.007 °C, far under the 0.05 °C bar and the 0.21 °C seed gap.
- Half B is small (30 recordists, 160 recordings), so its numbers are points only.
- Open question, not in the plan and not run: a faster-reacting variant (cut on the first flat pass, or deeper).

### S1: one continuous cosine (species network, seed 0)

| | species_s0 | S1 | S1 minus species_s0 (range) |
|---|---|---|---|
| Species-balanced top-1 | 60.7% | 59.4% | -1.3 (-3.4 to +3.7) |
| Pooled top-1 | 70.4% | 70.7% | +0.3 (-3.0 to +2.1) |
| Recordist-balanced top-1 | 70.5% | 71.9% | +1.4 (-6.2 to +8.7) |

- 1.3 points lower on the main measure, short of the 1-point entry gain: no confirmation (`screen_S1.json`,
  `select_S1.json`).
- No restart dip, but a mid-run dip instead: half-A recordist-balanced top-1 falls from 72.6% at pass 6 to 64.7%
  at pass 10 while the rate is high, and recovers as it falls.
- In the first species run with a val curve, early stopping beats the final pass by 1.5 points recordist-balanced
  (better in 65% of 200 splits); hindsight gains 0.1.
- **Conditional slot:** S1's half-A curve (recordist-balanced, 3-pass mean) fires both triggers. It stops
  gaining before pass 12 (passes 8 to 10, -1.7 to -2.3 points over 3 passes), and the 3-pass mean still rises 1.4
  points over the last 3 passes while the single passes sit flat at 71.5% each. The slot goes to S2
  (reduce-on-plateau for naming), the trigger that fires first.

### S3: species-tempered draws in every pass (S1's schedule, seed 0)

| | species_s0 | S1 | S3 | S3 minus species_s0 (range) |
|---|---|---|---|---|
| Species-balanced top-1 | 60.7% | 59.4% | 58.9% | -1.8 (-3.2 to +1.7) |
| Pooled top-1 | 70.4% | 70.7% | 70.8% | +0.4 (-3.9 to +1.9) |
| Recordist-balanced top-1 | 70.5% | 71.9% | 70.0% | -0.5 (-7.6 to +6.6) |

- 1.8 points below species_s0 and 0.5 below S1: no confirmation (`screen_S3.json`, `select_S3.json`).
  Species-balanced draws do not lift the species-balanced score at the final pass; the curve peaks at 62.1% at
  pass 9 (one evaluation) and drifts to 58.9% as the rate falls.
- Early stopping is 1.2 points worse than the final pass (better in 41% of splits); hindsight 0.7 worse.

### T4: joint from the start (passes 0,0,8, seed 1)

| | T0 | T4 | T4 minus T0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.264 °C | 3.370 °C | +0.106 (-0.30 to +0.48) |
| Pooled MAE | 3.63 °C | 3.74 °C | +0.11 (-0.46 to +0.31) |
| Within-species slope | 0.19 | 0.24 | +0.04 (-0.03 to +0.11) |
| Species-balanced top-1 | 47.3% | 40.6% | -6.7 (-10.6 to +0.7) |
| Recordist-balanced MAE, true species fed in | | | -0.241 (-0.63 to +0.15) |

- Worse on the main measure: no confirmation (`screen_T4.json`, `select_T4.json`). Best single pass mid-run
  (3.235 °C at pass 3 of 8), then drift; hindsight and early stopping both about 0.03 °C worse than final.
- Description: with no species-only stage T4 names 6.7 points worse and its temperature error follows. Fed the
  true species its readout is 0.24 °C better than T0's (range includes zero) with a slightly steeper slope, so a
  joint-from-start network may learn the temperature mapping as well while losing the naming it goes through.

### T3: temperature loss at half weight (T0's recipe, seed 1)

| | T0 | T3 | T3 minus T0 (range) |
|---|---|---|---|
| Recordist-balanced MAE | 3.264 °C | 3.478 °C | +0.214 (-0.05 to +0.50) |
| Pooled MAE | 3.63 °C | 3.51 °C | -0.13 (-0.23 to +0.25) |
| Within-species slope | 0.19 | 0.19 | +0.00 (-0.05 to +0.03) |
| Species-balanced top-1 | 47.3% | 51.5% | +4.1 (+0.5 to +7.4) |

- Worse at the final pass: no confirmation (`screen_T3.json`, `select_T3.json`). It has the best single pass of
  any temperature run (3.094 °C at pass 2 of the last stage), then drifts to 3.48 °C. Early stopping scores
  3.242 °C, 0.24 °C better than its final pass (better in 96% of splits), which only ties T0's final pass (0.02 °C
  better, under the 0.05 °C bar).
- Description: halving the temperature loss lets the joint network name better (+4.1 points species-balanced,
  range excluding zero, one seed), which fits the diagnostics' finding that the temperature loss pushes hard on
  the shared layers. Deployed naming comes from the separate species network, so this does not change it.

### Checkpoint selection across all new runs

Cross-fitted live stop minus final pass:

| Network | Run | Gain | Better in |
|---|---|---|---|
| temperature | T0 | -0.060 °C | 33% |
| temperature | T1 | -0.067 °C | 28% |
| temperature | T5 | +0.144 °C | 82% |
| temperature | T4 | -0.027 °C | 52% |
| temperature | T3 | +0.236 °C | 96% |
| species | S1 | +1.5 points | 65% |
| species | S3 | -1.2 points | 41% |

- Temperature: positive in 2 of 5 runs, mean +0.045 °C; adoption needs most runs positive and a mean of at least
  0.05 °C. Stopping helps runs that overfit late (T5 holds its rate high, T3 weights temperature less) and costs
  the rest.
- Species: one gain, one loss, mean +0.15 points; adoption needs a mean gain of 1 point over three or more runs.
- Both networks keep final-pass weights.

## Outcome

No candidate reaches the entry bar and no confirmation pair runs. Every screening range on the main measure
includes zero, so the alternatives are inconclusive, not shown worse; the current recipe stays because nothing
beats it.

- Naming: species_s0's recipe. The current naming network is xd_N1, the same recipe on expanded data
  (notes/DECISIONS.md D40).
- Temperature: v3_s0's recipe.
- Untested, not rejected: S2 (reduce-on-plateau for naming); the learning-rate variant (S1 at 6.25 times the
  current rate), whose trigger fires but whose range test measures training stability, not generalisation; S4
  (dropout 0.2, weight decay 0.05).

A later run measures the species seed gap as C1 minus species_s0 (`experiments/expand_data/seed_gap_naming.json`).
Status of every question: `notes/RESEARCH_QUESTIONS.md`.
