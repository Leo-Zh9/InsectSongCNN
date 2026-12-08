# Plan: training chirp-thermometer's networks to be more accurate (v2, approved 8 Dec with four amendments at the end)

v1 is kept as train_method_plan_v1.md. Nothing here runs until you approve it. species_s0 finishes first (about 18:20) and gets its own pre-set read.

## The short version

- **The goal is accuracy on new recordists. Compute is a budget, not the goal.**
  - Development metrics: species-balanced top-1 for the species network, recordist-balanced error (°C) for the temperature network.
  - A new recipe is adopted only on a fresh matched-seed pair, run after screening, never on the screening run itself.
  - Inconclusive keeps the current recipe and is reported as "not shown better", never as "equal".
- **Every comparison pair is scored under the same pass policy and the same seed.** The baselines v3_s0 and species_s0 have only their final pass. So:
  - species candidates screen at seed 0 against species_s0, final pass against final pass;
  - temperature candidates screen at seed 1 against T0 (v3 seed 1, the approved variability run), which saves every pass.
- **A free replay of the existing curves points at checkpoint selection for temperature.** Every new run saves a checkpoint and the per-recording val predictions at each pass, so stopping and selection are tested on every run at no extra GPU cost.
- **Committed: 21.5 GPU hours.**
  - LR range test.
  - Temperature: T0, T1 (drop stage 2), T4 (joint from initialisation), T3 (lower temperature-loss weight).
  - Species: S1 (continuous cosine), S3 (species-tempered sampling), S4 (stronger regularisation).
- **Confirmation reserve: 13.5 hours.** **Maximum: 35 hours**, which is your call (it is 1.75 times the reviewer's 20). **Expected: about 33.**
- **Conditional runs** (adaptive LR for naming or temperature, a longer species run, an LR arm) are launched only if the run and its own confirmation both fit under the cap.

## What the free replay of existing curves says

Everything here comes from the history.jsonl files on CPU. The per-pass val read logs only pooled top-1 and pooled error, not the development metrics. Fold-1 val is also more than half one recordist (Esperanza Poveda, 460 of 856 rows), so pooled numbers lean on her.

**Rules replayed:** trailing mean over 1, 2 or 3 passes; patience 2, 3 or 4; minimum improvement 0.5 or 1 point (naming) or 0.02 or 0.05 °C (temperature). For temperature, the rule starts fresh at the first pass with the temperature loss. That reset matters: run over the whole curve, the settings disagree, and patience 2 stops inside the species stage.

| Run, measure | Final pass | Best pass | What the rules do |
|---|---|---|---|
| v3_s0, temperature | 3.383 | 3.383 (last) | With the reset, all settings pick the first joint pass, 3.392: no gain. |
| ctrl_s0, temperature | 3.675 | 3.547 (first joint pass) | All pick it: 0.13 °C better. |
| warm_s0, temperature | 3.706 | 3.248 (first joint pass) | All pick it: 0.46 °C better. |
| naming_s0, naming | 65.5% | 65.9% (pass 15) | Patience 2 or 3 without enough smoothing stops at pass 9 or 10 (63.2%), 2.3 points worse. Smoothing 3 with patience 3 or 4 and the 0.5-point minimum keeps going and finds 65.9%. |
| v3_s0, naming | 51.0% | 57.8% (pass 3) | No smoothing picks pass 3; 3-pass smoothing picks the first joint pass (56.7%). Either way, v3's naming peaks before temperature training starts. |

What this means:
1. **Temperature:** the val optimum tends to come right after the temperature loss starts, followed by memorisation. In v3 alone, the third stage climbed back as the cosine LR fell from about 5e-4 to 1e-5 (3.54 to 3.38). So a falling learning rate helped there, and the evidence on adaptive LR for temperature is mixed, not against.
2. **Naming:** picking a pass gains at most 0.4 points under the current recipe. Any rule must not stop at a restart dip; S1 removes that dip.
3. **Longer training:** no evidence yet. Naming was flat for its last three passes. The combined-data species run has no val curve, so S1 is the first to show one.

## Development data and metrics

- **Selection set: fold-1 val, used openly for development and checkpoint selection.** The locked fold-1 test and ECO-test stay untouched. v1's checks still stand: no representative recordist-disjoint holdout exists inside fold-1 train (33 recordists, five holding 96%), and folds 2 to 5 put fold-1 test recordings in their train sides.
- **Naming primary: species-balanced top-1.** Pooled and recordist-balanced top-1 are reported alongside. It is noisy: 92 species, 22 with a single recording, each worth about 1.1 points.
- **Temperature primary: recordist-balanced error.** Pooled error and within-species slope are reported alongside.
- **Split-half cross-fitting, for temperature.**
  - Val's recordists are split at random into two halves, with Poveda as one recordist. The pass is chosen on half A and scored on half B, then swapped, averaged over 200 splits, on CPU from the saved predictions.
  - This works for recordist-balanced error, where Poveda is 1 of about 30 per half.
- **Naming halves are too lopsided.** Poveda is the only source of 13 val species. Across 200 random splits, the half without her holds 75 to 333 rows (median 207). Selecting on species-balanced top-1 in such a half is close to random.
- **So for naming, selection is judged on recordist-balanced top-1 in the cross-fit.** The outcome is close to decided in advance: the replay caps the naming gain at 0.4 points, under the 1-point bar, so the species network will most likely keep final-pass weights. It is still measured on every species run in case a continuous schedule behaves differently.

## Checkpoint selection and early stopping

**Frozen now:**
- smoothing: trailing mean over 3 passes;
- patience: 4 passes;
- minimum improvement: 0.5 points (naming) or 0.02 °C (temperature);
- the rule starts fresh at the first pass with the temperature loss (stage 3 for T1, pass 0 for T4);
- selection: the best smoothed pass, restoring that pass's EMA weights, saved after the BatchNorm recompute.

**Limits stated up front:**
- At the first joint pass the 3-pass mean is a single read, so only the cross-fit guards against noise exactly where the rule tends to pick.
- The settings were chosen by replaying on the same val they will be tested on. The test on new runs is therefore not fully independent.

**Adoption of the rule, per network:**
- adopted if its cross-fitted gain over the final pass is positive in most of that network's new runs (three or more), with a mean gain of at least 1 point or 0.05 °C;
- the adopted rule, or the final pass if it is not adopted, becomes that network's pass policy for confirmation;
- adopted rules stop live in later phases.

**Adaptive learning rate:**
- Naming: compared against cosine in S2 (conditional).
- Temperature: a reduce-on-plateau arm is now a conditional too (see below). v3's stage 3 shows a falling learning rate helping val; warm and ctrl do not.

## How decisions are made

**Variability:**
- The 4.6-point gap between ctrl_s0 and warm_s0 is a preliminary estimate.
- T0 against v3_s0 (both final pass) gives a whole-recipe seed gap for temperature and v3's naming. The 18 per-pass pooled gaps and the stage-1 replicate curves add detail for free.
- Before any candidate is read, the margins become the larger of the preset margin and the observed seed gap. The error rates below are restated with T0's numbers.

**Screening (one run per candidate, matched seed, same pass policy):**
- **Species:** S1, S3 and S4 at seed 0 against species_s0, final pass against final pass. S1 and S4 see exactly species_s0's batches.
- **Temperature:** T1, T4 and T3 at seed 1 against T0, under the same pass policy. T1 and T4 see T0's own stage-1 and stage-3 batches.
- **Entry to confirmation:** the best candidate per network goes forward if it beats the current recipe by at least half the margin (1 point or 0.05 °C). Its screening gap is then set aside: it was picked as the best, so it is inflated.

**Confirmation (a fresh matched pair, scored under the network's pass policy):**
- **Pairs:**
  - species: the candidate and the current species recipe (4/4/10, with per-pass saves) at seed 1;
  - temperature: the candidate and v3 at seed 2.
- **Adopt only if, on that fresh pair alone:**
  - the gain is at least the margin (2 points species-balanced top-1, or 0.10 °C, or the observed seed gap if larger);
  - the recordist-bootstrap range of the gain excludes zero;
  - the secondary metric is not worse by more than the margin.
- **Error rates (preliminary, run-pair gap SD of about 2.5 points for naming):**
  - With no real gain, about 80% of networks still send a finalist forward, and about 1 in 5 of those fresh pairs clears 2 points. The range condition lowers that further, so false adoption is roughly 15% or less per network.
  - Power is about 50% for a real 3-point gain and about 30% for a real 2-point gain, end to end (entry screen and range condition included). The fresh pair alone clears 2 points about 66% and 50% of the time.
  - Temperature rates are stated after T0, once its seed gap is known.
  - Consequence: a real but small gain will often be reported as "not shown better", never as "equal". Buying more power means more seeds per pair, which is outside this budget.

## Candidates, ranked by expected accuracy gain per GPU hour

Pass costs: about 10.5 min (v3 data) and 12.8 min (combined data), val read included. Scoring is on CPU from the saved predictions. Gains are my prior, not promises.

| Rank | Run | What changes | Why it may gain accuracy | Prior gain | GPU h |
|---|---|---|---|---|---|
| 1 | Checkpoint selection | nothing; uses saved passes | replay: up to 0.46 °C in 2 of 3 temperature runs (pooled, optimistic) | 0 to 0.4 °C; about 0 for naming | 0 |
| 2 | LR range test | learning rate ramped over about 500 batches, train loss only | places the current rate against the stability edge; decides the LR arm | indirect | 0.2 |
| 3 | **T0**, v3 seed 1 | seed only | variability; temperature screening baseline | none (measurement) | 3.2 |
| 4 | **S3**, tempered sampling | species-tempered draws in all 18 passes, on S1's schedule | the primary metric is species-balanced, but 14 of 18 passes now draw recording-uniform, which favours common species | 2 to 5 points species-balanced; may cost pooled | 3.9 |
| 5 | **T1**, drop stage 2 | `--passes 4,0,10`, seed 1 | stage 2 raised val error by 0.23 °C and cut v3's naming 5 points | 0 to 0.2 °C | 2.5 |
| 6 | **S4**, regularisation | dropout 0.2 and weight decay 0.05, on S1's schedule | 99.7% train vs 65.5% val; earlier evidence inconclusive (53.5% and 58.1% vs 56.8%) | 0 to 3 points | 3.9 |
| 7 | **T3**, temperature-loss weight | temperature terms at half weight, on the better of A and T1 at screening, seed 1 | the diagnostics found the temperature task pushing 2.4 to 6.4 times harder than naming in shared layers, and memorisation starts at once | 0 to 0.15 °C | up to 2.5 |
| 8 | **S1**, continuous cosine | one warmup and one cosine over 18 passes; draws as now | removes the restart dip (2.1 points, six passes to recover); parent of S3 and S4 | 0 to 1 point | 3.9 |
| 9 | **T4**, joint from initialisation | `--passes 0,0,8`, seed 1; species and temperature losses from pass 0 | reconsidered as asked: species supervision is present from the start, and with stopping the optimum may come before memorisation. Prior is mixed, because v3's naming fell once temperature started. | -0.2 to +0.2 °C | 1.4 |
| | **Committed** | | | | **21.5** |

T3 was a conditional in v2, but its trigger would fire on every replayed run, so it is committed. Its parent is fixed at screening as the better of A and T1, so it may start after T1. T4 runs 8 joint passes rather than 10 to fit the cap. The stopping rule picks its pass, and every replayed optimum came within the first joint pass.

**Conditionals, priority order.** Each launches only if it and its own confirmation fit under the cap, given what has been spent. That in practice means only when a network sends no finalist to confirmation, or if you raise the cap.
1. **Temperature reduce-on-plateau (about 2.5 h):** runs if T1's half-A curve is still improving through the last third of its cosine. Learning rate cut to 0.3x after 2 passes without gain, at most 2 cuts.
2. **S2 or a longer S1 (one slot, decided by S1's half-A curve):**
   - if it plateaus (less than 0.5 point gain over 3 passes) before pass 12: S2, reduce-on-plateau as above, at most 24 passes (3.9 h);
   - if it is still gaining at least 0.5 point over its last 3 passes: S1 at 24 passes (5.1 h).
3. **Learning-rate arm (3.9 h).**
   - The "edge" is the lowest rate at which smoothed train loss exceeds 1.5 times its running minimum.
   - If the current rate is below a twentieth of the edge, run S1 at about a tenth of the edge. If it is above a third of the edge, run at a tenth.
   - `--lr-scale` multiplies both parameter groups (ResNet 1e-4, the rest 1e-3), keeping their 10x ratio. The test measures training stability, not generalisation, so it sets only the direction and size of one arm.

**Not run:**
- **Recordist-balanced sampling.** This rests on mechanism only. On v3 data, each small-recordist recording would be drawn about 12.5 times per pass, against 1.76 on average. ctrl and warm's results are confounded, and combined data adds 34 ECO recordists, so the figure would differ there. It is out of this round, not ruled out for good.
- **Grid, random, Bayesian or successive-halving search.**
- **Batch size.**

## Code changes (land between runs; the trainer refuses to resume after any code change)

All are written and CPU-smoke-tested in a separate copy while species_s0 runs, and land after it finishes and before T0. No run is ever resumed across a code change.

1. **Per pass:**
   - EMA weights after the BatchNorm recompute (about 89 MB) and the per-recording val logits and temperatures; about 1.6 GB per 18-pass run, about 16 GB in all, 211 GB free.
   - Each file is written atomically (`save_atomic`), and its hash is recorded in history.jsonl.
   - On resume, existing pass files are checked against those hashes, so a crash mid-save cannot leave a truncated file for selection to read.
   - Training itself is unchanged.
2. `--schedule single`, `--draws tempered` for all stages, `--lr-scale`, `--temp-w`.
3. `model/select_pass.py`: the frozen rule, the temperature reset, and the 200-split cross-fit (recordist-balanced measures), CPU only.
4. `model/lr_range.py`: the range test.
5. Reduce-on-plateau mode, keyed on val half A only, landed between runs only if a conditional launches.

## Order (one GPU job at a time; 35-hour cap)

0. species_s0 finishes, then its pre-set read.
1. Code lands, then the LR range test.
2. T0. After it, the margins and temperature error rates are restated from its seed gap, before any candidate is read.
3. S1.
4. T1.
5. S3.
6. T4.
7. S4.
8. T3.
9. Screening reads, and the selection-rule adoption per network.
10. Confirmations: species pair 7.8 h, temperature pair up to 5.7 h.
11. Conditionals, only if each one and its confirmation fit in what is left.

| | GPU hours |
|---|---|
| Committed | 21.5 |
| Confirmation reserve | 13.5 |
| Maximum (cap, your decision) | 35.0 |
| Expected (about 85% chance per network of a finalist) | about 33 |

## When we keep the current recipe

- **Each network keeps 4/4/10** unless a candidate passes confirmation on its fresh pair.
- **Checkpoint selection** is adopted or not on its own rule. It can improve the current recipe even if no new schedule wins; the most likely outcome is that temperature adopts it and naming does not.

## Decisions I am making on your behalf (defaults)

1. **Stopping rule frozen now:** 3-pass smoothing, patience 4, 0.5 point or 0.02 °C, starting fresh at the first temperature pass.
2. **Temperature screening runs at seed 1,** so T0 (approved) is the matched baseline. Confirmation uses seed 2 for temperature and seed 1 for species.
3. **Naming selection is cross-fitted on recordist-balanced top-1,** because the halves cannot support species-balanced selection.
4. **S4 changes dropout and weight decay together;** S3 uses the existing square-root species tempering.
5. **One finalist per network.**
6. **35-hour cap, if you accept it.** If you prefer the reviewer's 20, T3, T4 and S4 drop out first, and the confirmations stay.

## Changes from v1 (one line per reviewer point)

- **Repeat v3 with seed 1:** kept as T0, with per-pass saves. It is now also the matched baseline for temperature screening.
- **Remove stage 2:** kept as T1, judged on accuracy under the same pass policy as its baseline.
- **Continuous species training:** kept as S1; also the parent of S3 and S4.
- **Locked test sets:** unchanged, neither read nor used.
- **Fold-1 val as development data:** used openly for selection, with cross-fitting and the optimism caveats.
- **"Excluding adaptive stopping" rejected:** a smoothing, patience and minimum-improvement rule is frozen from a free replay and tested cross-fitted on every new run.
- **"Always final-pass weights" rejected:** per-pass checkpoints are saved, and the pass is selected by rule where the rule earns adoption.
- **"Deferring all LR and regularisation tuning" rejected:** the LR range test with an LR arm, S4 for regularisation, and T3 for the temperature-loss weight.
- **"Adopting less accurate models to save time" rejected:** the cheaper-wins-ties rules are gone. Adoption needs a fresh matched-pair win, and inconclusive keeps the current recipe.
- **Accuracy is the objective:** candidates are ranked by expected accuracy gain per GPU hour, and compute only orders them and sets the cap.
- **Fixed vs adaptive learning rate:**
  - naming: S2 (conditional);
  - temperature: a reduce-on-plateau conditional, since v3's stage 3 shows a falling learning rate helping.
- **Initial learning rate:** a range test, then at most one arm, with conservative bounds.
- **Sampling:** S3 (tempered throughout). Recordist-balanced sampling is out this round, on mechanism.
- **Auxiliary loss weighting:** T3, committed.
- **Longer training:** a 24-pass S1 if S1 is still gaining at its end.
- **The 4.6-point gap is preliminary:** T0 refines it, and margins rise to the observed gap. Every pair uses matched seeds.
- **Joint from initialisation:** T4, committed.
- **Budget:** 21.5 committed, about 33 expected, 35 maximum, the cap being your decision.
- **Method order:** variability (T0), metrics, fixed vs adaptive (replay plus conditionals), checkpoints, matched-seed confirmation, then selection with accuracy first.

## Changes after review (round 2)

- **B1 fixed:** every pair is scored under the same pass policy and the same seed. Species screens final against final against species_s0 at seed 0. Temperature screens at seed 1 against T0, which has per-pass saves. Confirmation pairs are fresh and both arms save every pass. No v3 seed-0 rerun is needed.
- **B2 fixed:** the screening gap only earns entry. Adoption rests on the fresh pair alone (gain at least the margin, range excluding zero). False adoption is about 15% or less and power about 50% for 3 points, both preliminary and restated after T0.
- **M1 fixed:** the temperature reset is frozen and stated, along with the single-read limit at the first joint pass and the not-fully-independent caveat. Both slips are corrected (smoothing 3 with patience 3 also reaches 65.9%; v3's naming under 3-pass smoothing picks the first joint pass, 56.7%).
- **M2 accepted, one figure corrected:** the half without Poveda holds 75 to 333 val rows (median 207 over 200 splits), not about 400, which makes B's point stronger. Naming selection is cross-fitted on recordist-balanced top-1, and its likely outcome (final pass) is stated in advance.
- **M3 fixed:** T3 is committed (its parent is fixed at screening); committed is now 21.5 h, with T4 trimmed to 8 joint passes and scoring moved to CPU.
- **M4 fixed:** confirmations come before conditionals in the order. A conditional launches only if it and its confirmation fit. 35 h is now listed as your decision, with a 20-hour fallback named.
- **M5 fixed:** the LR arm triggers only below a twentieth of the edge, moves to about a tenth, and scales both parameter groups together.
- **M6 fixed:**
  - the temperature reduce-on-plateau run is now a conditional, since the evidence is mixed;
  - recordist-balanced sampling is called a mechanism argument, with the v3-data figure (12.5 draws per recording per pass vs 1.76) and the combined-data caveat.
- **M7 fixed:** per-pass files are written atomically, hashed in history.jsonl, and checked on resume.

## Amendments after approval (8 Dec; these override anything above)

**A. One adaptive learning-rate run is committed, for temperature (T5).**
- T5: passes 4,0,10 like T1, seed 1, but stage 3 holds the learning rate at its peak after warmup and cuts it to 0.3x when the 3-pass mean of recordist-balanced error on a fixed half of val (half A, seeded, one split) has not improved by 0.02 °C for 2 passes; at most 2 cuts. About 2.5 GPU h.
- Compared with T0 like every temperature screen. Caveat: its schedule saw half A of val, so it is scored on the full val with that noted.
- The reduce-on-plateau code lands with the first code batch, so no code change is needed mid-sequence. The species version (S2) stays conditional.

**B. Retrospective checkpoint selection and live early stopping are separate, and both respect stage boundaries.**
- This round, no run stops early. Every run trains its full length and saves every pass.
- Retrospective selection: the best pass over the whole run, any stage. The 3-pass mean never averages across a stage boundary or a learning-rate restart (it shrinks to the passes inside the current stage). So v3's stage-2 dip and stage-3 recovery are both visible to it.
- Live stopping is simulated on the saved curves, not used. Multi-stage schedules: armed only in the final stage, patience counted from that stage's start. Single-stage schedules: ordinary patience (3-pass mean, patience 4, minimum 0.5 point or 0.02 °C) from the end of warmup. Each run reports where live stopping would have stopped and what it would have cost against retrospective selection. Live stopping is only used in later phases, if adopted.

**C. Fixed thresholds; variability sets confidence, not value.**
- Entry to confirmation: a screening gain of at least 1 point species-balanced or 0.05 °C. Adoption threshold: 2 points or 0.10 °C. Both fixed; the earlier "raise the margin to the seed gap" rule is removed.
- Three verdicts on the fresh confirmation pair: **better** (gain at least the threshold, recordist-bootstrap range excluding zero, and gain larger than the seed-only gap measured between same-recipe runs, T0 vs v3_s0); **inconclusive** (any other positive gain; current recipe kept); **not better**.
- The bootstrap range covers val sampling only, not training seeds. One fresh pair is confirmation, not proof; every "better" is reported with that caveat.

**D. Budget enforced on actual costs, confirmation protected.**
- Worst-case costs: T3 3.2 h (if its parent is v3's recipe); temperature confirmation pair 6.4 h (3.2 + 3.2); species pair 7.8 h. Reserve held: 14.2 h.
- A ledger (experiments/train_method/budget.md) records each run's actual GPU time. Before any launch: spent + this run's estimate + the confirmation reserve still needed must be at most 35 h, or the run is deferred.
- Launch order by priority: LR range test 0.2, T0 3.2, T1 2.5, T5 2.5, S1 3.9, S3 3.9, T3 up to 3.2, T4 1.4, S4 3.9. Screening adds to 24.7 h worst case; with the 14.2 h reserve that is 38.9, so **S4 (last) will most likely not fit**. It runs only if actual costs come in lower or a network sends no finalist and frees its reserve.
- Conditionals (S2 or 24-pass S1, LR arm) follow the same check after confirmations.

## Final safeguards (approved 8 Dec, "proceed")

- **T5 is compared with T1 as well as T0.** T1 and T5 differ only in the learning-rate policy, so T5 vs T1 is the clean adaptive-vs-cosine comparison.
- **T5 is also scored on half B alone,** the half of val its scheduler never watched. T0 and T1 are scored on the same half B for a like-for-like comparison.
- **Variability is task-specific.** The temperature seed gap comes from T0 vs v3_s0. The species seed gap comes from the species confirmation baseline (current recipe, seed 1) vs species_s0 (seed 0), both at the final pass. One network's gap never sets the other's confidence.
- **The ledger counts all GPU time,** including scoring reads, the range test and any BN recomputes, not only training.
