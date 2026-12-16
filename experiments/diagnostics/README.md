# Diagnostics before any new design: gradients, feature probes, calibration, training curves

**Question.** Two networks (naming-only for names, v3 for temperature: 65.2%, 3.06 °C) are the best measured system
(`experiments/split_networks/`). Could one partly shared network match it, and where would it split? Four checks on
the existing weights name a candidate split point or say "none indicated".

**Answer.** The checks name no split point. The gradients and the species probes are uninformative, and the temperature
probe at h reads unresolved (+0.10 °C [-0.11, +0.31]). Calibration names one candidate: naming-only probabilities
sharpened by one tau (0.876) and fed into v3's temperature reader.

Run no training; fix questions, methods and decision rules before any run. Never touch the locked test set or its
temperatures. Only the temperature probes use fold-1 val (validation). The results feed the
architecture comparison (both designs side by side: evidence, open points, and the cost of two full networks at
inference against one) and the design check, which judges any candidate in a single evaluation.

## Ground facts

- Only end-state weights exist (last.pt; ckpt.pt is the same point, n_history 18), so only training can measure the time
  course of conflict during training.
- frozen_s0 is naming_s0's trunk after all 18 naming passes (train top-1 99.7%) with a temperature readout fitted on
  its frozen train features: the only trunk that never co-adapted to temperature, not the start of joint training.
- ECO-train in the cache has 2,913 recordings from 34 recordists; 2,887 are in 89 species with 2+ recordists
  (largest recordist 905). Only the eco runs see it. Its air temperatures (721 of 744 from one recordist) cannot
  support grouped fitting, so temperature work uses fold-1 val (59 recordists).
- The ultrasound branch feeds only clf: no temperature gradient, not shared.
- No sklearn or matplotlib: ridge is in numpy (dual form for wide features), logistic regression in torch.

**Depth chain.** stem -> ResNet layer1..4 -> sound pools (+sound_norm) -> projection (embed, pos) -> transformer
layer 0 -> transformer layer 1 (+out_norm) / h. The checks evaluate the rhythm branch, a parallel 1D CNN on the
envelope that joins only at embed, on its own ("share the rhythm branch or not"). A split point is a range: after the
last clean component, at or before the first conflicting (or gap) one. An unresolved component between them widens
the range; no choice ever resolves it. In the JSON the range is the last shared component, `lo` to `hi` along the
chain (-1: nothing shared).

**Rule fixes.** Commit 6466070 fixes two rule errors before reading any result: the old probe gap rule is two-sided (a
range wholly below zero reads "gap"), and the old "no split point indicated" over-reads unresolved components. The same
commit also fixes: a split lower end at the sound pools reads at S4, calibration's rule uses per-group entropy, and the
curve plateau follows the code's definition. The fixed code (c965c1d) re-derives every outcome below; the gradient
outcome under the old rules ("uninformative") is unchanged.

## Gradient conflict (`model/diag_gradients.py`, GPU)

**Question.** Per shared component, do the species and temperature gradients cooperate or conflict, and does the
pattern along the depth chain point to a split?

**Method.**
- **Checkpoints,** judged under the same rules, neither primary: v3_s0 (co-adapted end state; train CE 0.39 above
  the 0.852 label-smoothing floor for 203 species, so its species gradient still carries signal) and frozen_s0
  (train CE 0.05 above the floor, so its species gradient may be mostly noise); "model" weights.
- **Batches:** 64 fold-1 train batches, recording-uniform draws (v3's stage 2-3 mode), 8 groups, seed 1, the same
  for both; train mode; one forward per batch, torch.autograd.grad with retain_graph.
- **Gradients:** g_s = smoothed CE; g_t = true-species L1 + 0.5 adj (stage 2's temperature part); g_p = posterior
  temperature L1 (stage 3's path through clf into h; the penalty has no trunk gradient). Components: the depth chain
  plus rhythm (+rhythm_norm).
- **Ranges:** 8 blocks of 8 batches. Per component, the 24 block-mean gradients (8 per gradient) stay on CPU only
  long enough to form their 24 x 24 Gram matrix. Every range is a leave-one-block-out jackknife with t(7) = 2.36
  (95%) or t(7) = 4.03 (99.5%).
- **Reported per component:** a signal check per gradient (unbiased squared norm of its mean, the mean of the
  off-diagonal block inner products, 95% range); the cosine of mean g_s and g_t with 95% and 99.5% ranges; norms
  and the weighted ratio; stationarity R = |sum of the weighted stage-3 terms| / sum of their weighted norms (CE,
  true L1 + adj, posterior L1); the per-batch conflict share (cosine < 0). R and the share are description.

**Rule, per checkpoint** (`read_component`, `read_chain`, `combine`, `reweighting`; `--rederive gradients.json`
re-applies it on CPU).
- A component is informative only if g_s and g_t both pass the signal check; otherwise its cosine drives nothing.
  An informative component conflicts if the cosine's 95% range lies wholly below 0, cooperates if wholly above,
  and reads unresolved otherwise.
- A split range needs two adjacent conflicting components, or one at the 99.5% range; it runs from after the last
  cooperating component before them. A lone 95% conflict is "isolated, unconfirmed" and counts as unresolved.
  Confirmed conflict from the stem means "no shared early part indicated" (range -1..-1).
- Every informative component cooperating (uninformative allowed, up to half the chain) and nothing isolated: "no
  split point indicated", a veto. More than half uninformative or unresolved: "gradients uninformative". Any other
  case without a confirmed conflict: "no confirmed split", which neither names nor vetoes.
- Across checkpoints the rule names a range only if at least one checkpoint names one, none vetoes, and all named
  ranges overlap (the result carries the overlap). At v3 the description gives any conflict with its R (a joint
  optimum predicts cancellation), with no cut.
- A weighted ratio w_t|g_t| / w_s|g_s| > 1 in informative shared components lists loss reweighting as an option.

**Result:** gradients uninformative at both checkpoints; no split range named, none vetoed. The signal check fails
for the species gradient everywhere, and for the temperature gradient everywhere but frozen_s0's layer2, so the
rule interprets no cosine.

| v3 component | cosine species vs temperature [95%] | weighted norm ratio temperature / species |
|---|---|---|
| stem | -0.32 [-0.68, +0.04] | 6.4 |
| layer1 to layer4 | about 0.00, ranges within +/-0.16 | 5.8, 5.3, 5.3, 4.9 |
| sound pools | -0.13 [-0.42, +0.16] | 3.8 |
| projection, transformer 0, transformer 1 | +0.01, +0.08, -0.10 | 2.4, 3.1, 2.7 |
| rhythm (evaluated on its own) | -0.06 [-0.46, +0.34] | 3.0 |

Description: per batch the two jobs disagree in direction about as often as chance (40 to 50% of batches in every
component), and in v3's shared layers the temperature job's push is 2.4 to 6.4 times the naming job's. The
reweighting rule does not fire (it needs informative components). Conflict during training needs saved
mid-training weights.

## Intermediate feature probes (`model/diag_probes.py`, GPU and CPU)

**Question.** Where does v3 lose species information relative to the naming-only network, and do naming-trained
features at the candidate split hold the temperature information as well as v3's?

**Method.**
- **Checkpoints:** v3_s0 and naming_s0 via fl.load_for_scoring (EMA, scorer BatchNorm), both trained on fold-1
  train only. Skip probes on eco runs and temp_s0.
- **Probe points (8):** stages 1-4 as parameter-free mean and std over time per (channel, frequency row) of the
  ResNet stage map (for stages 1-2 exactly FreqKeepPool's input, captured by a forward pre-hook before the learned
  projection; 4,224 / 4,352 / 4,608 / 5,120 values), the rhythm output, the projection output, transformer layer 0
  output, and h. Average features over real windows, then over the recording's groups, as the scorer does.
- **Species probe** (names the split point, no val): ECO-train, 2,887 recordings, five folds by recordist (seeded,
  balanced by count); multinomial logistic regression on standardised features, L2 fixed at 1e-3, LBFGS 200 steps;
  recordist-balanced top-1 on held-out recordists, anchored by each network's own clf; 80 logistic fits over both
  checkpoints.
- **Temperature probe** (yes or no, on val): fold-1 val, five folds by recordist; target y minus the B1 species mean
  (train labels, true species); ridge on standardised features, alpha from 1e-2 to 1e4 by inner recordist-grouped
  CV inside the fit folds; recordist-balanced MAE (mean absolute error) of B1 + probe. Fitted only at the named split
  point's read point and at h, so val produces no numbers without a rule.
- **Ranges:** sf.boot_table over out-of-fold predictions, one set of recordist draws per pool (paired).
- **Guards (tests):** no probe rows from the checkpoint's train recordings, no recordist in both fit and eval
  folds, val persons disjoint from train persons, no eco runs, lock check.

Val stays out of training: each val prediction comes from a probe that never saw that recordist, each probe setting is
either a constant or a choice inside fit folds, val chooses no weight, checkpoint, schedule or split point (the split
point comes from ECO-train and train-batch gradients), and nothing scores probe outputs as a system. Cross-fitting the
temperature probe inside val bends "nothing chosen on val"; without it there is no temperature probe.

**Rule** (`gap_status`, `read_species_chain`, `read_point`; the code refuses `--runs` unless the joint run comes
first). Both differences are naming minus v3, positive meaning a gap. One-sided: a range wholly below 0, or an upper
end at or below the margin (2 points naming, 0.10 °C temperature), is "no gap"; a lower end above 0 is "gap"; anything
else reads unresolved and drives nothing.
- **Species** along the chain: no-gap layers from stage 1 then a gap name a split range; a gap at stage 1 means early
  sharing would cost naming; no gap at every point means "no split point indicated"; no gap but some points
  unresolved (at most half) is "no confirmed split"; mostly unresolved means uninformative.
- **Temperature at the split** (first probe point at or after the range's lower end, from species or else from
  gradients): -1 reads at S1, layer1 to layer4 at S1 to S4, the sound pools at S4 (their parameter-free input),
  projection, transformer layer 0 and 1 at projection, T0 and h. No gap is evidence for that split, a gap evidence
  against.
- **Temperature at h:** no gap means the frozen listener fails from overfitting, not missing information, and adds
  "naming trunk + readout fitted on held-out recordings with that trunk's own probabilities" to the comparison.
- Gradients and probes naming different split points: report both, neither wins. B1 is the baselines' val
  prediction file (species mean, falling back to genus, family, overall).

**Species result** (ECO-train, 2,887 recordings, 34 recordists, recordist-balanced top-1, naming-only minus v3):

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

**Rule outcome:** probes uninformative (4 of 7 chain points unresolved), so no split range. Description: the two
networks' layer1 features are almost identical for species (+0.1 points); from layer3 on, naming-only's features hold
clearly more species information; no layer comes out equal within the 2-point margin, so nothing confirms a shared early
part either.

**Temperature result** (fold-1 val, recordist cross-fitted, error of species mean + probe), at h only: v3 3.25 °C,
naming-only 3.36 °C, species mean alone 3.41 °C. Difference +0.10 [-0.11, +0.31]: **unresolved**, so the comparison does
not add the held-out readout candidate. Description: a readout fitted on recordings the network never saw gets 3.36 °C
on naming-only's features, far better than the frozen listener's 4.17 °C, which points at overfitting to train
recordings as the main cause of that failure; the two numbers come from different methods and form no paired comparison.

## Calibration of the whole distribution (`model/diag_probes.py`, no extra GPU)

**Question.** T(p) is linear in the whole of p, and changing p's shape moves the primary error by 0.12 to 0.31 °C
(v3's own p 3.06 against true one-hot 3.18; naming-only's p in v3's reader +0.31). Top-choice ECE (0.051 / 0.060 /
0.055) does not cover this. Is naming-only's distribution flatter than v3's?

**Method.** From the logits the feature probes compute on ECO-train, for v3 and naming_s0, on the distribution the
reader sees, p = softmax((logits + log_prior) / tau): NLL, Brier, recordist-balanced mean entropy, and the NLL-best
tau per network, fitted by recordist-grouped cross-fitting on ECO-train species labels (no temperature labels, no
val). Also the tau (by bisection; entropy rises with tau) that matches naming_s0's mean entropy to v3's. Population:
every ECO-train recording (2,913). The reader applies p per group of 4 windows, so the rule uses per-group entropy
(each recording's mean over its groups, then recordist-balanced); the JSON also gives recording-level numbers, and
features saved before per-group logits fall back to the recording level, which it records (`rule_level`,
`rule_level_note`).

**Rule.** A relative entropy difference over 10% with a range excluding zero names the candidate "naming-only p,
entropy-matched to v3 by one tau, into v3's reader"; otherwise no candidate. The statement that a reader should
train on the probabilities it will receive stands on its own.

| Per group, ECO-train | v3 | naming-only | difference [95% range] |
|---|---|---|---|
| Mean entropy, recordist-balanced | 2.31 | 2.86 | +0.55 [+0.36, +0.74] (+24%) |
| Negative log-likelihood | 2.72 | 2.40 | -0.32 [-0.42, -0.20] |
| Brier score | 0.67 | 0.60 | -0.07 [-0.10, -0.05] |
| Best single temperature tau (1 = as is) | 1.19 (overconfident) | 0.95 (slightly underconfident) | |

**Rule outcome:** candidate named, naming-only's probabilities sharpened by tau 0.876 into v3's reader. Description:
naming-only's probabilities are flatter and more honest than v3's; v3's reader trains on v3's sharper ones,
which fits the +0.31 °C mismatch in the checkpoint combinations.

## Training curves (`experiments/diagnostics/diag_curves.py`, CPU)

**Method.** One markdown table from every history.jsonl (v3, naming, temp, ctrl, warm; eco runs have train columns
only): loss parts, train top-1, val top-1, val MAE, LR per pass, stage boundaries. temp_s0's val MAE runs through its
untrained naming head and is monitoring only. Curves give candidate schedules only; fix a schedule before its
run and judge it in that run's single evaluation. Skip ctrl and warm: they change four settings at once.

**Results.**
- **Noise floor:** v3 and naming_s0 run the same computation in stage 1; per-pass gaps are 2.1, 2.7, 1.0, 0.3
  points (up to 2.6 in the saved curves), so read nothing into differences under 3 points.
- **Draw switch and restart:** naming_s0 goes through both and rises (56.5% to 58.9%), so they alone do not cause
  v3's naming drop. Whether they amplify the conflict under the joint loss needs training.
- **v3's val naming:** 57.8% peak in stage 1, 52.5% at the end of stage 2, 51.0% at the end.
- **naming-only plateau:** within 3 points of its final 65.5% from stage 3 pass 2 on (the first pass from which every
  later pass stays within the floor), while train top-1 reaches 99.7%. Candidate: shorter naming training or early
  stopping.
- **v3's val temperature error:** U-shaped, 3.39 °C right after the temperature loss starts, 3.62 at stage 2's
  peak while train L1 falls, back to 3.38 at the end of stage 3. Candidate: a schedule without a separate stage 2.

## What it means

- **Split point:** none named. Gradients are uninformative at end-state weights; the probes show the networks'
  species features diverge by layer3 but confirm no early layer equal. Nothing supports or rules out partial
  sharing, and only training could choose its split point.
- **Named candidate:** naming-only probabilities, entropy-matched, into v3's reader. Not added: the held-out readout
  on naming-only's features.
- **Schedule candidates:** shorter naming training; no separate temperature stage 2.
- **For design:** the temperature gradient is 2.4 to 6.4 times the naming gradient in the shared layers, consistent
  with that larger push dragging naming down, so loss weighting stays an option although its rule does not fire.

Left out: re-running stage 1 for a real stage-1-end checkpoint (needs training); a draw-mode gradient side check (a
share difference of 0.15 is under 2 SE over 10 components); temp_s0 probes and a raw-y temperature target (no rule
leads to an action); Adam-preconditioned cosines, MLP probes (overfit 59 recordists) and probes on ctrl, warm or eco
runs; val evaluations of tau-scaled temperature or a refitted frozen readout (candidate systems for the design
check).

## Files and commands

`gradients.json`, `probes.json` and `curves.json` hold every number the rules need and the rule outcome computed by
code. Features go to data/.cache/diag/ (git-ignored).

    uv run --offline python -m model.diag_gradients --device mps --out experiments/diagnostics/gradients.json
    uv run --offline python -m model.diag_probes --device mps --gradients experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/probes.json
    uv run --offline python -m experiments.diagnostics.diag_curves --device mps --out experiments/diagnostics/curves.json

Re-applying the rules after a code fix, CPU only (`diag_probes --reuse` reruns only its CPU part):

    uv run --offline python -m model.diag_gradients --rederive experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/gradients.json
    uv run --offline python -m model.diag_probes --reuse --gradients experiments/diagnostics/gradients.json \
        --out experiments/diagnostics/probes.json
