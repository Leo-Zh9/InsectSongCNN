# Diagnostics before any new design: gradients, feature probes, calibration, training curves

Order, fixed in advance: (1) checkpoint combinations (done, `experiments/split_networks/`, d268027),
(2) gradient analysis, (3) intermediate feature probes, (4) confidence calibration and training-curve analysis,
(5) consolidated architecture proposal, (6) a final design check before any new full training. This file holds
steps 2 to 4: questions, methods and every reading rule, fixed before any run (the plan went through three rounds of critique). No training; the locked test set and its temperatures are
never read; fold-1 val is read only by the temperature probes, as described in item 3.

## What the diagnostics are for

d268027: better species probabilities fed into v3's existing temperature reader did not help (a reader trained
on them was not tested), and two networks (naming-only for names, v3 for temperature: 65.2%, 3.06 C) is the best
measured system. (Corrected 9 Dec 2026: an earlier version said naming accuracy does not limit temperature.)
The open design question is whether one partly shared network could match it, and where it would split.
Steps 2-4 name a candidate split point or say "none indicated", with evidence for and against. There is no
default. Step 5 lays out both designs side by side
(evidence, unresolved points, cost: two full networks at inference vs one), and whether to train a partly
shared candidate is decided at step 6.

## Ground facts

- Only end-state weights exist (last.pt; ckpt.pt is the same point, n_history 18). The time course of conflict
  during training cannot be measured without training.
- frozen_s0 = naming_s0's trunk after all 18 naming passes (train top-1 99.7%) with a temperature readout fitted
  on its frozen train features. It is the only state whose trunk never co-adapted to temperature. It is NOT the
  start of joint training.
- ECO-train in the cache: 2,913 recordings, 34 recordists; 2,887 of them in 89 species with 2+ recordists
  (largest recordist 905). Seen only by the eco runs. Its air temperatures (721 of 744 from one recordist)
  cannot support grouped fitting, so temperature work can only use fold-1 val (59 recordists).
- The ultrasound branch feeds only clf: no temperature gradient, not shared.
- No sklearn or matplotlib: ridge in numpy (dual form for wide features), logistic regression in torch.

## Depth chain (both items)

stem -> ResNet layer1..4 -> sound pools (+sound_norm) -> projection (embed, pos) -> transformer layer 0 ->
transformer layer 1 (+out_norm) / h. The rhythm branch is a parallel 1D CNN on the envelope that joins only at
embed: it is read on its own, as a separate step-5 line ("share the rhythm branch or not"), never inside a run.
A split point is always reported as a range: after the last clean component, at or before the first
conflicting (or gap) one. An unresolved component between them widens the range; it is never resolved by choice.

## Item 2. Gradient conflict (`model/diag_gradients.py`, GPU)

Question: per shared component, do the species and temperature gradients cooperate or conflict, and does the
pattern along the depth chain point to a split?

Method:
- Checkpoints, both read under the same rules: v3_s0 "model" weights (co-adapted end state; train CE 0.39 above
  the 0.852 label-smoothing floor for 203 species, so its species gradient still carries signal) and frozen_s0
  "model" weights (trunk never co-adapted to temperature, but its train CE is 0.05 above the floor, so its
  species gradient may be mostly noise).
- Batches: 64 fold-1 train batches, recording-uniform draws (v3's stage 2-3 mode), 8 groups, seed 1, the same
  for both. Train mode; one forward per batch, torch.autograd.grad with retain_graph.
- Gradients: g_s = smoothed CE; g_t = true-species L1 + 0.5 adj (stage 2's temperature part); g_p = posterior
  temperature L1 (stage 3's path through clf into h). The penalty has no trunk gradient.
- Components: the depth chain plus rhythm (+rhythm_norm). The ultrasound branch is excluded (no temperature
  gradient).
- Ranges: 8 blocks of 8 batches; per component, keep the 24 block-mean gradients (8 per gradient) on CPU only
  long enough to form their 24 x 24 Gram matrix, then drop them. Every range is a leave-one-block-out
  jackknife with t(7) = 2.36 (95%) or t(7) = 4.03 (99.5%).
- Per component: signal check per gradient = the unbiased squared norm of its mean (mean of the off-diagonal
  block inner products of that gradient), 95% range; cosine of the mean g_s and g_t, 95% and 99.5% ranges;
  norms and weighted ratio; stationarity R = |sum of the weighted stage-3 terms| / sum of their weighted norms
  (CE, true L1 + adj, posterior L1), descriptive only. Per-batch conflict share (cosine < 0) as description.

Reading rule, per checkpoint:
- A component is informative only if both g_s and g_t pass the signal check (range excludes zero); otherwise
  its cosine is reported as uninformative and drives nothing.
- Informative component: conflicts if the cosine's 95% range lies wholly below 0, cooperates if wholly above
  0, else unresolved.
- A checkpoint names a split range only if two adjacent components in the depth chain both conflict, or one
  conflicts at the 99.5% range; the range runs from after the last cooperating component before them
  (uninformative components count as unresolved and widen it). A single 95% conflict alone is reported as
  "isolated, unconfirmed".
- All informative components cooperate -> "no split point indicated". All or mostly (more than half)
  uninformative or unresolved -> "gradients uninformative at this checkpoint", which drives nothing.
- Conflict from the stem -> "no shared early part indicated" at that checkpoint.
- Gradients name a split range for step 5 only where every informative checkpoint names one and the ranges
  overlap (the overlap is carried). Non-overlapping ranges: both reported, none named.
- At v3, any conflict is described with its R in words (cancellation is expected at a joint optimum); no cut.
- Weighted ratio w_t|g_t| / w_s|g_s| > 1 in shared components that are not uninformative -> loss reweighting
  is listed in step 5 as an option alongside the designs.

How the code applies these rules (`read_component`, `read_chain`, `combine`, `reweighting`), where the text
above leaves a case open:
- A lone 95% conflict counts as unresolved when the range is built, so it never names or bounds a split.
- "Conflict from the stem" means a confirmed conflict (stem with layer1, or the stem at 99.5%).
- "No split point indicated" only when every informative chain component cooperates (uninformative allowed,
  up to half the chain) and no conflict is isolated. Any other case without a confirmed conflict reads
  "no confirmed split (unresolved: ...; isolated: ...)", which drives nothing (corrected, see below).
- In the combined read, a checkpoint names a range ("split range named", or "no shared early part indicated"
  as the range -1..-1) or vetoes ("no split point indicated"); "no confirmed split" and "uninformative" do
  neither. A range is named only if at least one checkpoint names one, none vetoes, and all named ranges
  overlap (corrected, see below).
- The range is written as the last shared component, from `lo` to `hi` along the chain (-1: nothing shared).
- `--rederive gradients.json` re-applies these rules to the saved per-component statistics on CPU.

## Item 3. Intermediate feature probes (`model/diag_probes.py`, GPU and CPU)

Question: where does v3 lose species information relative to the naming-only network, and do the
naming-trained features at the candidate split hold the temperature information as well as v3's?

Checkpoints: v3_s0 and naming_s0 via fl.load_for_scoring (EMA, scorer BatchNorm). Both trained on fold-1 train
only; neither saw val or ECO-train. Eco runs and temp_s0 are not probed.
Probe points (8; rhythm read on its own, the rest form the depth chain): stages 1-4 as parameter-free mean and
std over time per (channel, frequency row) of the ResNet stage map (for stages 1-2 this is exactly
FreqKeepPool's input, captured by a forward pre-hook before the learned projection; 4,224 / 4,352 / 4,608 /
5,120 values); rhythm output; projection output; transformer layer 0 output; h. Averaged over real windows,
then over the recording's groups, as the scorer does.
- Species (names the split point, no val): ECO-train, 2,887 recordings, five folds by recordist (seeded,
  balanced by count); multinomial logistic regression, standardised features, L2 fixed now (1e-3), LBFGS 200
  steps. Metric: recordist-balanced top-1 on held-out recordists; anchor: each network's own clf on the same
  recordings.
- Temperature (yes/no only, on val): fold-1 val, five folds by recordist; target y minus the B1 species mean
  (train labels, true species); ridge, standardised features, alpha from a fixed grid (1e-2 to 1e4) by inner
  recordist-grouped CV inside the fit folds. Metric: recordist-balanced MAE of B1 + probe. Read at two layers
  only: the named split point and h.
- Ranges: sf.boot_table over out-of-fold predictions, one set of recordist draws per pool (paired).

Reading rule. "No gap" only when the whole range of the difference lies within the margin (2 points naming,
0.10 C temperature); "gap" when the range excludes zero; otherwise unresolved, which drives nothing.
(Corrected to a one-sided rule after code review, before any result was read; see below.)
- Species d_L = top-1(naming_s0) - top-1(v3) along the depth chain (rhythm read on its own). No-gap layers
  from stage 1 followed by a gap -> species probes name a split range (see "Depth chain"). Gap at stage 1 ->
  early sharing would cost naming. No gap anywhere -> no split point indicated. Mostly unresolved -> probes
  uninformative, drives nothing.
- Temperature at the first probe point at or after the split range's lower end (from species, or from
  gradients if species name none; the conservative end; stem, sound pools and transformer layer 1 have no probe
  point of their own): naming_s0 vs v3 no gap -> naming-trained early layers hold the temperature
  information: evidence for that split. Gap -> evidence against. Unresolved -> step 5 says so.
- Temperature at h: no gap -> the frozen listener failed from overfitting to its train recordings, not missing
  information (wording corrected from "memorisation"; the rule is unchanged); step 5
  adds "naming trunk + readout fitted on held-out recordings with that trunk's own probabilities" and must say
  where those recordings come from. Gap or unresolved -> not added.
- Gradients and species probes naming different split points: both are reported, neither wins.

Why val does not become a training set: each val prediction comes from a probe that never saw that recordist;
probe settings are fixed or chosen inside fit folds; no CNN weight, checkpoint, schedule or split point is
chosen on val (the split point comes from ECO-train and train-batch gradients); probe outputs are never scored
as a system. Val answers two yes/no questions. See decision 2.
Guards (tests): refuse probe rows in the checkpoint's train recordings; no recordist in both fit and eval
folds; val persons disjoint from train persons; refuse eco runs; lock check.

How the code applies these rules (`gap_status`, `read_species_chain`, `read_point`), where the text above
leaves a case open:
- One-sided (corrected, see below). Both differences are naming minus v3, oriented so that positive is a gap
  (species: v3 lost information; temperature: naming's features are worse). Range wholly below 0:
  "no gap (reverse)", treated as no gap. Upper end at or below the margin: "no gap" (this includes v3 being
  worse, and a range inside the margin that excludes zero). Lower end above 0: "gap". Otherwise unresolved.
  The code refuses `--runs` unless the joint run comes first and the naming-only run second.
- Species: "no split point indicated" only when every point is no gap; no gap anywhere but some points
  unresolved (at most half) reads "no confirmed split (unresolved: ...)", which drives nothing.
- A species split range is carried in depth-chain components: last shared component from the component of the
  last no-gap point before the first gap (-1 if none) to the component just before the first gap point's
  (a gap first seen at the projection leaves the sound pools inside the range).
- The temperature read point for a lower end: -1 (nothing shared) and the stem read at S1; layer1 to layer4
  at S1 to S4; the sound pools, which pool the stage 3-4 maps, at S4 (their parameter-free input; corrected
  from "projection", see below); projection, transformer layer 0 and transformer layer 1 at projection, T0 and
  h. When the lower end is transformer layer 1, the split read and the h read are the same point.
- Temperature probes are fitted only at the read points, never at the other layers, so val produces no
  numbers without a rule.
- B1 is the baselines' val prediction file (species mean, falling back to genus, family, overall).

## Item 4a. Calibration of the whole distribution (`model/diag_probes.py`, no extra GPU)

Why it stays open: T(p) is linear in the whole of p, and d268027 shows that changing p's shape moves the primary
error by 0.12-0.31 C (v3's own p 3.06 vs true one-hot 3.18; naming-only's p in v3's reader +0.31). Top-choice
ECE (0.051 / 0.060 / 0.055) does not cover this.
Method: from the logits item 3 already reads on ECO-train, for v3 and naming_s0, on the distribution the reader
sees, p = softmax((logits + log_prior) / tau): NLL, Brier, recordist-balanced mean entropy, and the NLL-best tau
per network, fitted by recordist-grouped cross-fitting on ECO-train species labels (no temperature labels, no
val). Also the tau (by bisection; entropy rises with tau) that matches naming_s0's recordist-balanced mean
entropy to v3's.
Reading rule: naming_s0's recordist-balanced mean entropy differs from v3's by more than 10% (relative) with a
range excluding zero -> step 5 names the candidate "naming-only p, entropy-matched to v3 by one tau, into v3's
reader", read only in step 6's single read. Otherwise: "a sharpness difference was not detected; the scalar
candidate is not named". (d268027's own statement, that a reader should be trained with the probabilities it
will receive, stands on its own; 4a does not add to it.)
Population: every ECO-train recording (2,913; all are species the networks name). The range is the recordist
bootstrap of the entropy difference.
Level: the temperature reader applies p per group of 4 windows and then averages over groups, so the rule uses
per-group entropy (each recording's mean over its groups, then recordist-balanced) and the per-group
entropy-matched tau. The recording-level numbers (entropy of the softmax of the recording's mean logits) are
reported beside them. Features saved before per-group logits were kept hold none; with those, the rule falls
back to the recording level and the JSON says so (`rule_level`, `rule_level_note`).

## Item 4b. Training curves, sampling and learning-rate isolation (`model/diag_curves.py`, CPU, seconds)

Method: one markdown table from every history.jsonl (v3, naming, temp, ctrl, warm; eco runs have train
columns only): loss parts, train top-1, val top-1, val MAE, LR per pass, stage boundaries. temp_s0's val MAE
runs through its untrained naming head and is shown as monitoring only.
Noise floor: v3 and naming_s0 run the same computation in stage 1; per-pass gaps 2.1, 2.7, 1.0, 0.3 points;
differences under 3 points are not read.
Existing runs answer: naming_s0 went through the same draw switch and LR restart and rose (56.5% to 58.9%), so
switch plus restart alone do not cause the naming drop. v3's val MAE is U-shaped: 3.39 right after the
temperature loss starts, up to 3.62 through stage 2 while train L1 falls, back to 3.38 at the end of stage 3.
naming_s0's val top-1 stays within the 3-point floor of its final 65.5% from stage 3 pass 2 on (the code's
plateau: the first pass from which every later pass stays within the floor of the final value), while train
top-1 reaches 99.7%.
They cannot answer: whether the draw switch or restart amplify the conflict under the joint loss, or whether
another schedule helps temperature. ctrl/warm change four settings at once and are not used for either. Both
need training (step 6).
Reading rule: curves give candidate schedules only (for example no extra naming passes; whether stage 2 earns
its place given the stage-3 recovery). As val reads they never confirm their own candidate: a schedule is fixed
before its run and judged in that run's single read.

## Corrections made after the code review, before results were read

A code review (82c9861) found two rule errors before any result was read:
1. The probe gap rule was two-sided: a range wholly below zero (v3 better than naming, or naming's features
   better for temperature) read "gap" and could name a split or count as evidence against one. It is now
   one-sided, as described under item 3.
2. "No split point indicated" over-read unresolved components, in the gradient chain, in the probe chain and
   in the combined gradient read (where it also let such a checkpoint veto a range). Mixed cases now read
   "no confirmed split", which neither names nor vetoes.
Also corrected: a split lower end at the sound pools reads at S4, not the projection; calibration's rule uses
per-group entropy; the 4b plateau sentence now matches the code's definition.
By the time the fix landed, the gradient run had finished and printed its headline outcome: "gradients
uninformative" for the frozen checkpoint and for the combined read. Fixes 1 and 2 leave that outcome
unchanged (uninformative stays uninformative), but every gradient rule outcome is re-derived under the fixed
code (`--rederive`) before it is reported. The probe run then in progress used the old code; its outcomes are
re-derived from its saved features with `--reuse` under the fixed code.

## Judgement calls

1. Both v3 and frozen_s0 are read under the same gradient rules; neither is primary.
2. Temperature probes cross-fitted by recordist inside fold-1 val. This bends "nothing chosen on val": val
   answers two yes/no questions (split point, h), while the split point itself is named from ECO-train and
   train-batch gradients. Without it there is no temperature probe at all.
3. Early probe points are parameter-free time statistics of the stage maps, before any learned projection.
4. Calibration is read on ECO-train species labels only.

## Left out, and why

- Re-running stage 1 for a real stage-1-end checkpoint: it would need training, outside "no training".
- Draw-mode gradient side read: a share difference of 0.15 is under 2 SE over 10 components, so likely noise;
  naming_s0 already answers the draw switch alone.
- temp_s0 probes and a raw-y temperature target: no reading rule leads to an action.
- Adam-preconditioned cosines; MLP probes (overfit 59 recordists); probes on ctrl / warm / eco runs.
- Val reads of tau-scaled temperature or a refitted frozen readout: candidate systems, for step 6's single read.

## Commands (one GPU job at a time, in this order)

    uv run --offline python -m model.diag_gradients --device mps --out experiments/diagnostics/gradients.json
    uv run --offline python -m model.diag_probes --device mps --gradients experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/probes.json
    uv run --offline python -m model.diag_curves --device mps --out experiments/diagnostics/curves.json

Re-applying the rules after a code fix, CPU only:

    uv run --offline python -m model.diag_gradients --rederive experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/gradients.json
    uv run --offline python -m model.diag_probes --reuse --gradients experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/probes.json

Each writes one JSON holding every number the rules need and the rule outcome computed by code. Features are
saved in data/.cache/diag/ (git-ignored); `diag_probes --reuse` reruns only its CPU part.

## Results (8 Dec 2026, read under the corrected code, 0758c01)

Rule outcomes below are the ones the code computed (`gradients.json`, `probes.json`, `curves.json`); anything
marked "description" is not a rule outcome and drives nothing. The pre-fix outputs are kept in
`logs/*_before_review_fix.json`.

### Item 2. Gradient conflict

**Rule outcome: gradients uninformative at both checkpoints (v3 and frozen_s0); no split range named, none
vetoed.** At both end states the mean gradient of each job could not be told from zero in almost every component
(signal check failed for the species gradient everywhere, and for the temperature gradient everywhere but
frozen_s0's layer2), so no cosine is read.

| v3 component | cosine species vs temperature [95%] | weighted norm ratio temperature / species |
|---|---|---|
| stem | -0.32 [-0.68, +0.04] | 6.4 |
| layer1 to layer4 | about 0.00, ranges within +/-0.16 | 5.8, 5.3, 5.3, 4.9 |
| sound pools | -0.13 [-0.42, +0.16] | 3.8 |
| projection, transformer 0, transformer 1 | +0.01, +0.08, -0.10 | 2.4, 3.1, 2.7 |
| rhythm (read on its own) | -0.06 [-0.46, +0.34] | 3.0 |

Description only: per batch, the two jobs disagree in direction about as often as chance (40 to 50% of batches
in every component), and in v3's shared layers the temperature job's push is 2.4 to 6.4 times the naming job's.
The reweighting option was not triggered (its rule needs informative components). What this cannot tell: how
conflict behaves during training, which needs saved mid-training weights.

### Item 3. Feature probes

**Species (ECO-train, 2,887 recordings, 34 recordists, recordist-balanced top-1, naming-only minus v3):**

| Probe point | Difference [95% range] | Status |
|---|---|---|
| S1 (layer1 output) | +0.1 points [-3.2, +3.1] | unresolved |
| S2 | +4.1 [-1.3, +9.6] | unresolved |
| S3 | +8.9 [+3.1, +16.3] | gap |
| S4 | +9.2 [+3.4, +15.2] | gap |
| projection | +5.9 [-3.3, +14.9] | unresolved |
| transformer 0 | +7.5 [-3.5, +17.0] | unresolved |
| h | +12.7 [+7.6, +18.4] | gap |
| rhythm (on its own) | +5.1 [-2.4, +13.8] | unresolved |

**Rule outcome: probes uninformative** (4 of 7 chain points unresolved), so the species probes name no split
range. Description only: the two networks' layer1 features are almost identical for species (+0.1 points);
from layer3 on, the naming-only network's features hold clearly more species information than v3's. No layer was
shown to be equal within the 2-point margin, so no shared early part is confirmed either.

**Temperature (fold-1 val, recordist cross-fitted, error of species mean + probe):** read at h only (no split
range was named). v3 h 3.25 C, naming-only h 3.36 C, species mean alone 3.41 C. Difference +0.10 [-0.11, +0.31]:
**unresolved, so the held-out readout candidate is not added.** Description only: a readout fitted on recordings
the network never saw reads naming-only's features at 3.36 C, far better than the frozen listener's 4.17 C, which
points at overfitting to the train recordings (not missing information) as the main cause of that failure; but
the two numbers come from different methods and are not a paired comparison. (Corrected: an earlier version said
memorisation; the network fits its train recordings far better than new ones, and what it stores was not
measured.)

### Item 4a. Calibration

On ECO-train species labels only (2,913 recordings), per group as the reader sees it:

| | v3 | naming-only | difference [95% range] |
|---|---|---|---|
| Mean entropy, recordist-balanced | 2.31 | 2.86 | +0.55 [+0.36, +0.74] (+24%) |
| Negative log-likelihood | 2.72 | 2.40 | -0.32 [-0.42, -0.20] |
| Brier score | 0.67 | 0.60 | -0.07 [-0.10, -0.05] |
| Best single temperature tau (1 = as is) | 1.19 (overconfident) | 0.95 (slightly underconfident) | |

**Rule outcome: candidate named** for step 5: naming-only's probabilities sharpened by one tau (0.876, matching
v3's entropy) and fed into v3's temperature reader, to be judged only in step 6's single read. Description only:
naming-only's probabilities are flatter and more honest than v3's; v3's reader was trained on v3's sharper
ones, which fits the +0.31 C mismatch seen in the checkpoint combinations.

### Item 4b. Training curves

- Same-computation noise floor (stage 1, v3 vs naming-only): up to 2.6 points; differences under 3 are not read.
- naming-only went through the draw switch and learning-rate restart and rose (56.5% to 58.9%): the switch and
  restart alone do not cause v3's naming drop.
- v3's val naming: 57.8% peak in stage 1, 52.5% at the end of stage 2, 51.0% at the end.
- naming-only plateaus within 3 points of its final 65.5% from stage 3 pass 2 on, while train top-1 reaches
  99.7%: the last passes add little (candidate: shorter naming training, or early stopping, fixed before a run).
- v3's val temperature error is U-shaped: 3.39 C right after the temperature loss starts, 3.62 at stage 2's
  peak, back to 3.38 at the end; stage 2 alone does not earn its place on these curves, but stage 3 recovers it
  (candidate: test a schedule without a separate stage 2, fixed before a run).
- Candidates only: none is confirmed by the curves it came from.

### What steps 2-4 hand to step 5

- No split point is named by the gradients or the probes. Gradients are uninformative at end-state weights;
  probes show the two networks' features diverge for species by layer3, but no early layer is confirmed equal.
  So partial sharing is neither supported nor ruled out; its split point would have to be chosen by training.
- Named candidate from 4a: naming-only probabilities, entropy-matched, into v3's reader.
- Not added: the held-out readout on naming-only's features (unresolved).
- Schedule candidates from the curves: shorter naming training; no separate temperature stage 2.
- Description that matters for design: the temperature job's gradient dominates the shared layers by 2.4 to 6.4
  times, consistent with naming being dragged down; loss weighting stays a design option even though its rule did
  not fire.
