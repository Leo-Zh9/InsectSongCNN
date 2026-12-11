# Research questions: status and evidence

This file lists every open research question about the two networks, grouped by area. Each question has a
status, the evidence the repo holds, and what would change the status. The short answer: the training-method
round is finished and no candidate beat the current recipe (xd_N1 for naming, D40; v3_s0 for temperature, D39),
so most questions are Inconclusive, Open or Untested, and few are answered.

## How to read this file

- All numbers are fold-1 val (794 recordings, 91 species, 59 recordists, none in training) unless a question says
  otherwise.
- Ranges are 95% recordist-bootstrap intervals.
- The locked test set and ECO-test have not been used for any choice.
- Each question lists Status, Evidence and What would change the status.

Current networks: xd_N1 for naming (D40), v3_s0 for temperature (D39).

## Statuses

When evidence fits more than one status, the lower one in this list is used.

- **Method**: an established way of evaluating, already in use.
- **Resolved**: a rule set before the run is met, the range excludes zero, and the effect is larger than that
  task's measured seed gap.
- **Preliminary**: a direction seen with one seed; or a range that excludes zero but an effect inside the seed
  gap; or a val result that also guided choices.
- **Inconclusive**: run, but the range spans zero, the gain is under the seed gap, or the rule is unresolved.
  This is not a negative result: the alternative was not shown worse.
- **Untested**: a run that was planned or triggered and deliberately not run. It says nothing for or against the
  candidate. A question takes this status only when no run addresses it; where some variants ran and others did
  not, the question keeps the status of what ran and names the variants not run.
- **Open**: untested and not yet planned.

Inconclusive is not the same as a demonstrated negative. A demonstrated negative is a run that came out clearly
worse, with a range excluding zero. The evidence says "worse" for those and gives the range. Few results below
meet that standard.

An unsuccessful experiment, or a gain smaller than the seed gap, shows a limit of that method under those
conditions. It does not show a limit of the data or of what any model could reach.

## Seed gaps

Each seed gap is a single observation, not a distribution.

- **Temperature:** 0.21 °C recordist-balanced error (range -0.13 to +0.59) between v3_s0 (seed 0, 3.06 °C) and
  T0 (seed 1, 3.26 °C), same recipe (`experiments/train_method/seed_gap_temp.json`).
  - The species-mean baseline scores 3.41 °C, so the temperature network's margin over it is 0.35 °C at seed 0
    and 0.15 °C at seed 1.
- **Species:** measured on the species recipe, C1 (seed 1) minus species_s0 (seed 0)
  (`experiments/expand_data/seed_gap_naming.json`).
  - Species-balanced top-1: -0.4 points (60.4 against 60.7, range -4.2 to +6.0).
  - Pooled: -0.5 (range -3.0 to +4.0).
  - Recordist-balanced: +1.5 (range -7.0 to +9.6).
  - Top-5: +1.8 (range +0.8 to +4.0).
- **Earlier figures:** 2.9 points species-balanced top-1 (range -3.4 to +6.5) from the naming of the two joint
  networks, and two stage-1 runs with identical settings (ctrl_s0, warm_s0) that differed by up to 4.6 points of
  naming.

## Networks named below

- **v3_s0:** one network doing both jobs; the current temperature network.
- **naming_s0:** same data and recipe as v3_s0, temperature loss off.
- **species_s0:** naming_s0 plus ECOSoundSet train.
- **xd_N1 and xd_N1b:** species_s0's recipe plus iNaturalist, BioAcoustica and more xeno-canto train recordings,
  seeds 0 and 1. xd_N1 is the current naming network (D40).
- **C1:** species_s0's recipe at seed 1.
- **T0, T1, T3, T4, T5:** temperature training-method runs, seed 1. T0 is the current recipe.
- **S1, S3:** species training-method runs, seed 0.

## 1. Training duration and convergence

The training-method investigation is concluded (`experiments/train_method/README.md`).

- Six candidates were screened against the current recipe on fold-1 val, final pass against final pass, one seed
  each: T1, T5, T4 and T3 against T0 for temperature, S1 and S3 against species_s0 for naming.
- None reached the entry bar (1 point species-balanced top-1 or 0.05 °C recordist-balanced error), so no
  confirmation pair was run and both networks keep the current recipe (species_s0's recipe for naming, v3_s0's for
  temperature).
- Every screening range on the main measure includes zero. The alternatives are inconclusive, not shown worse, and
  the current recipe is kept because nothing beat it.
- S2, S4 and the learning-rate variant were not run.

### Q1.1. How is the optimal number of training passes for each CNN determined?

- **Status:** Inconclusive
- **Evidence:**
  - Method in use: every training-method run saves each pass, and a pass is chosen in a 200-split recordist cross-fit (`model/select_pass.py`).
  - Cross-fitted stopping against the final pass (positive is a gain): temperature T0 -0.060, T1 -0.067, T4 -0.027, T5 +0.144, T3 +0.236 °C (2 of 5 positive, mean +0.045 °C); species S1 +1.5, S3 -1.2 points recordist-balanced top-1 (`experiments/train_method/README.md`).
  - Not adopted under the pre-set rule (temperature: most runs positive and a mean of at least 0.05 °C; species: a mean of 1 point over three or more runs); final-pass weights kept.
  - One seed per run, no ranges on these gains.
  - Earlier val result: naming_s0's val top-1 stays within 3 points of its final 65.5% from stage 3 pass 2 on (`experiments/diagnostics/README.md`); species_s0 has no val curve.
- **What would change the status:** The same cross-fit over several seeds of one recipe per network

### Q1.2. At what point does additional training lead to memorization rather than improved generalization?

- **Status:** Preliminary
- **Evidence:**
  - Overfitting, not memorisation, is what is measured: v3_s0 train error 0.89 °C against 3.38 °C val; naming_s0 train top-1 99.7% against 65.5% val; v3_s0's val error rises through stage 2 (3.39 to 3.62 °C) while train error falls, then recovers to 3.38 in stage 3 (`notes/METHOD.md`, `experiments/diagnostics/README.md`).
  - Description from the training-method runs, one seed each: runs that hold a high learning rate or weight temperature less peak early and drift (T5 3.11 °C at pass 3 of the last stage, 3.40 at the end; T3 3.09 at pass 2, 3.48 at the end); T4 was best at pass 3 of 8 (3.24, then 3.37).
  - What the network stores is not measured.
- **What would change the status:** Train and val curves from the per-pass saves across seeds; a test aimed at stored recordings (for example a held-out-recording probe) to say anything about memorisation

### Q1.3. Should the species and temperature networks have different training durations?

- **Status:** Open
- **Evidence:**
  - Candidate only: naming_s0 plateaus by stage 3 pass 2.
  - No run compared durations on their own: T1 (stage 2 dropped, 14 passes) and T4 (8 joint passes) change the stages as well as the length, and both are inconclusive against T0 (Q3.2, Q3.3).
- **What would change the status:** A shorter or longer schedule against the current one, each in its own matched run

### Q1.4. Is adaptive early stopping more effective than a predetermined training duration on this dataset?

- **Status:** Inconclusive
- **Evidence:**
  - Cross-fitted simulated early stopping against the final pass: a gain in 2 of 5 temperature runs (T5 +0.144 °C, better in 82% of splits; T3 +0.236, 96%; T0 -0.060, T1 -0.067, T4 -0.027; mean +0.045 °C) and in 1 of 2 species runs (S1 +1.5 points recordist-balanced top-1, S3 -1.2; mean +0.15) (`experiments/train_method/README.md`).
  - Not adopted under the pre-set rule; final-pass weights kept.
  - Description: stopping helps the runs that peak early and drift (T5 held its learning rate high, T3 weighted temperature less), and with stopping T5 (3.257 °C) and T3 (3.242 °C) only tie T0's final pass (3.264 °C).
  - One seed per run, no ranges on the gains.
- **What would change the status:** The same comparison over several seeds of one recipe; a run that stops live instead of in simulation

### Q1.5. How can genuine convergence be told apart from random fluctuations in validation performance?

- **Status:** Open
- **Evidence:**
  - The frozen 3-pass smoothing and patience reduce fluctuation but do not separate convergence from noise: on S1 the 3-pass mean still rose 1.4 points over the last 3 passes while the last three single passes were flat (71.5% each).
  - Known noise: same-computation stage-1 gaps of 2.1, 2.7, 1.0 and 0.3 points per pass (v3_s0 against naming_s0).
- **What would change the status:** Per-pass spread across two or more seeds of one recipe

### Q1.6. Which weights should be kept: the best-performing checkpoint, the final checkpoint, or averaged weights?

- **Status:** Inconclusive
- **Evidence:**
  - All runs use EMA weights (0.999) and keep the final pass.
  - Selecting a pass by rule was not adopted (Q1.4).
  - Averaging the predictions of a run's last 4 passes: T0 -0.016 °C against its own final pass (range -0.071 to +0.035); S1 and S3 moved by +0.4 and -1.0 points species-balanced top-1 (no paired range) (`experiments/ensembles/README.md`).
  - Averaging weights across passes was not tested, and EMA against raw weights was never compared.
  - One seed.
- **What would change the status:** An EMA against raw comparison; weight averaging over the last passes; the same comparisons on more seeds


## 2. Learning rate and optimization

### Q2.1. How is the optimal initial learning rate determined?

- **Status:** Untested
- **Evidence:**
  - The learning-rate variant was triggered and not run.
  - Short range test (500 batches): no edge found (`lr_range.json`).
  - Long range test (3,000 batches, species network): the edge, where the smoothed train loss reaches 1.5 times its running minimum, is at 62.5 times the current rates, so the current rate is 1.6% of the edge, below the plan's one-twentieth trigger.
  - The variant it points at is S1 at 6.25 times the current rate (`lr_range_long.json`, `experiments/train_method/README.md`).
  - The range test measures training stability, not generalisation, so it does not show that a higher rate would be more accurate.
- **What would change the status:** The learning-rate variant (deferred): S1 at 6.25 times the current rate against S1

### Q2.2. Is a continuous learning-rate decay better than the current stage-based restarts?

- **Status:** Inconclusive
- **Evidence:**
  - S1 (one continuous cosine, species network) minus species_s0: species-balanced top-1 -1.3 points (range -3.4 to +3.7), pooled +0.3 (range -3.0 to +2.1), recordist-balanced +1.4 (range -6.2 to +8.7) (`screen_S1.json`).
  - It did not reach the 1-point entry bar and no confirmation pair was run.
  - The range includes zero, so the continuous schedule is not shown worse.
  - Description: S1 has no restart dip but dips mid-run instead (recordist-balanced top-1 on half A of val 72.6% at pass 6, 64.7% at pass 10) and recovers as the rate falls.
  - One seed; not run for the temperature network.
- **What would change the status:** More seeds of S1 against the current schedule; the same comparison on the temperature network

### Q2.3. Can adaptive learning-rate reduction improve generalization?

- **Status:** Inconclusive
- **Evidence:**
  - T5 (reduce-on-plateau in the joint stage) minus T0, recordist-balanced error +0.137 °C (range -0.25 to +0.51) at the final pass; T5 minus T1, the same recipe with a cosine, +0.130 (range -0.24 to +0.46); pooled against T0 -0.11 (range -0.21 to +0.07); with simulated early stopping it ties T0 (3.257 against 3.264 °C) (`screen_T5.json`, `select_T5.json`).
  - Seed 1, temperature only; not shown worse.
  - For naming, S2 (reduce-on-plateau) was triggered by S1's curve and not run: untested.
  - A faster-reacting variant was not run either.
- **What would change the status:** S2 for species (deferred); a faster-reacting temperature variant; more seeds of T5 against T0

### Q2.4. Should different CNN layers have different learning rates?

- **Status:** Open
- **Evidence:**
  - Fixed at ResNet 1e-4, the rest 1e-3 (`run.json` settings); never varied.
- **What would change the status:** A run changing the ratio, against the current recipe

### Q2.5. How does the learning rate affect the optimal number of training passes?

- **Status:** Inconclusive
- **Evidence:**
  - One run: T5 held the rate at its peak, reached 3.11 °C at pass 3 of the last stage, then drifted to 3.40 °C (`experiments/train_method/README.md`).
  - One adaptive run does not establish the relation, and the higher-rate variant was not run (Q2.1).
- **What would change the status:** Several learning rates, each with per-pass results, under the same stopping rule

### Q2.6. Can longer training at lower learning rates improve accuracy without increasing overfitting?

- **Status:** Untested
- **Evidence:**
  - v3_s0's stage 3 recovered 3.54 to 3.38 °C as the cosine rate fell (PLAN.md replay, a val result).
  - The one conditional slot for a longer low-rate species run went to S2 (reduce-on-plateau, up to 24 passes) on S1's curve, and S2 was not run.
- **What would change the status:** S2 or a 24-pass S1 (deferred)

### Q2.7. Would stronger regularisation (dropout 0.2, weight decay 0.05) improve the species network?

- **Status:** Untested
- **Evidence:**
  - S4 (S1 plus dropout 0.2 and weight decay 0.05) was planned and not run.
  - The only run with those settings was the joint network's control, which also changed the draws: pooled error +0.29 °C against v3 (range +0.08 to +0.51), worse (`experiments/warming_twins/README.md`).
  - That shows the bundle as configured cost the joint network accuracy; it does not isolate regularisation and says nothing about the species network.
- **What would change the status:** S4 against S1 (deferred)


## 3. Training objectives and sequence

### Q3.1. Does the temperature network benefit from learning species recognition before temperature prediction?

- **Status:** Inconclusive
- **Evidence:**
  - Order: T4 (joint from the start, 8 passes, no species-only stage) minus T0, recordist-balanced error +0.106 °C (range -0.30 to +0.48), pooled +0.11 (range -0.46 to +0.31) (`screen_T4.json`).
  - Not shown worse, and T4 also shortens training, so order is not isolated.
  - Description, one seed, not a finding: T4 names 6.7 points worse (range -10.6 to +0.7), yet fed the true species it scores 0.24 °C better than T0 fed the true species (range -0.63 to +0.15); evaluated per recording, that is a weighting effect and partly T0's weak true-species result (Q7.3).
  - Naming as a helper task: a temperature-only network was worse on pooled error, +0.23 °C (range +0.09 to +0.64), but the primary recordist-balanced error +0.35 (range -0.02 to +0.78) spans zero (`experiments/split_networks/README.md`).
  - One seed each.
- **What would change the status:** More seeds of T4 against T0; a joint-from-start run of T0's length

### Q3.2. Is the intermediate known-species temperature training stage necessary?

- **Status:** Inconclusive
- **Evidence:**
  - T1 (stage 2 dropped) against T0: +0.007 °C (range -0.40 to +0.41) recordist-balanced (`screen_T1.json`).
  - A tie with a range this wide does not show stage 2 is unnecessary or harmless.
  - No confirmation pair was run.
  - Description, one seed, one of many contrasts examined: with the true species fed in, T1 minus T0 is -0.309 °C recordist-balanced (range -0.65 to -0.009), +0.122 pooled (range -0.195 to +0.205), within-species slope +0.008 (range -0.027 to +0.126) (`screen_T5.json`, key `T1_true - T0_true`).
  - T1's true-species result (3.155 °C) is level with v3_s0's (3.18), and T0's is 0.29 °C worse than v3_s0's on the same recipe at another seed (range +0.02 to +0.58, `experiments/temp_labels/README.md`), so this mostly reflects T0's weak true-species result and does not show that dropping stage 2 helps.
- **What would change the status:** More seeds of T1 against T0

### Q3.3. Would joint training from initialization produce better results?

- **Status:** Inconclusive
- **Evidence:**
  - T4 minus T0: recordist-balanced error +0.106 °C (range -0.30 to +0.48), species-balanced top-1 -6.7 points (range -10.6 to +0.7) (`screen_T4.json`).
  - Both ranges include zero: not shown worse.
  - One seed, and 8 joint passes against T0's 18 passes in three stages.
  - Row Q3.1 has the true-species description.
- **What would change the status:** More seeds; a joint-from-start run of matched length

### Q3.4. What is the optimal balance between species loss and temperature loss?

- **Status:** Inconclusive
- **Evidence:**
  - Two weights compared, one seed: T3 (temperature loss at half weight) minus T0, recordist-balanced error +0.214 °C (range -0.05 to +0.50), pooled -0.13 (range -0.23 to +0.25), within-species slope unchanged at 0.19 (`screen_T3.json`).
  - Not shown worse.
  - With simulated early stopping T3 (3.242 °C) ties T0's final pass (3.264).
  - Description, one seed, not a finding: halving the temperature loss raised the joint network's species-balanced top-1 by 4.1 points (range +0.5 to +7.4).
  - Earlier description: in v3_s0's shared layers the temperature gradient is 2.4 to 6.4 times the naming gradient (`experiments/diagnostics/README.md`); the reweighting rule did not fire (gradients uninformative).
- **What would change the status:** More seeds of T3 against T0; other weights, fixed before they run

### Q3.5. Why does temperature training negatively affect species recognition, while species training appears to benefit temperature prediction?

- **Status:** Preliminary
- **Evidence:**
  - The naming cost is large: naming_s0 minus v3_s0 +10.6 points top-1 (range +4.8 to +12.4), +11.3 species-balanced (+4.3 to +15.7), pre-set 2-point rule met.
  - The temperature benefit is smaller (Q3.1).
  - Why is not identified: gradients uninformative at end-state weights; the draw switch and learning-rate restart alone do not cause the drop (naming_s0 rose through them, a one-seed val curve).
  - Descriptions that fit the temperature loss pushing on the shared layers, one seed each: halving it raised the joint network's naming by 4.1 points (Q3.4), and removing the species-only stage lowered it by 6.7 (Q3.1). naming_s0's probabilities fed into v3's existing temperature reader made it worse (+0.31 °C, range +0.01 to +0.67); a reader trained on them is not tested (Q7.8).
- **What would change the status:** Gradients or probes on the saved per-pass weights of the T runs; more seeds of T3 and T4

### Q3.6. Should the two networks use different training methodologies entirely?

- **Status:** Preliminary
- **Evidence:**
  - They already differ in objective: the species network is naming-only (Q3.5), the temperature network joint.
  - Whether schedules or sampling should also differ is not shown: the species variants (S1, S3) and the temperature variants (T1, T5, T4, T3) were each screened on their own network, none reached the entry bar, and every range on the main measure includes zero (`experiments/train_method/README.md`).
  - Both networks keep the current recipe because nothing beat it.
- **What would change the status:** A variant confirmed on one network and then tested on the other


## 4. Species sampling and alpha optimization

Per-species results (`experiments/per_species/naming/`, description unless marked):

- species_s0 names 99.9% of a train subsample and no species falls under 90%, so every val error is in a species
  it fits on train. Its errors are overfitting or failed transfer to new recordists, not underfitting.
- The weakest species with enough val data:
  - Acheta domesticus 12.5% (8 recordings, 2 recordists).
  - Chorthippus brunneus 42.9% (7, 6).
  - Eugryllodes pipiens 50% (18, 2).
  - Eugryllodes escalerae is 0% on 28 recordings from one recordist.

Current sampling:

- Stage 1 draws a species with probability proportional to its train recordings to the power 0.5 (alpha 0.5).
  Stages 2 and 3 draw recordings uniformly (`model/train_flagship.py`).
- That is the current recipe, not a tested optimum.
- Two alpha schedules have been compared on the species network, one seed each: 0.5 then uniform (S1) and 0.5
  throughout (S3). Every other alpha value is untested, not rejected.

### Q4.1. How is the optimal alpha for this dataset determined?

- **Status:** Open
- **Evidence:**
  - No sweep run.
  - Two schedules compared (Q4.5), inconclusive; every other value is untested, not rejected.
- **What would change the status:** An alpha sweep with a rule fixed before it runs (deferred)

### Q4.2. Is the current alpha of 0.5 the best compromise between learning common and rare species?

- **Status:** Open
- **Evidence:**
  - The value 0.5 has never been compared with another value; only where it is applied was varied (Q4.5).
- **What would change the status:** The sweep in Q4.3

### Q4.3. Would testing alpha values of 0, 0.25, 0.5, 0.75 and 1 reveal a better sampling distribution?

- **Status:** Open
- **Evidence:**
  - Not run (deferred).
- **What would change the status:** The sweep, evaluated on species-balanced top-1

### Q4.4. How much does repeatedly training on recordings of rare species improve recognition versus encourage memorization?

- **Status:** Open
- **Evidence:**
  - Not measured.
  - Per-species train-against-val gaps are part of the per-species analysis.
  - Repetition itself is known from draw arithmetic on the combined train set (`experiments/diversity/README.md`): stage 1's alpha 0.5 draws one recording up to 14.0 times per pass against 1.7 under uniform draws, and species-uniform draws (alpha 0) would reach 88.5.
- **What would change the status:** Per-species train and val accuracy by species size; an alpha sweep

### Q4.5. Should alpha remain constant throughout training or change as the model learns?

- **Status:** Inconclusive
- **Evidence:**
  - S3 (alpha 0.5 in every pass) against its parent S1 (0.5 for the first 4 passes, uniform after; same continuous schedule), the clean sampling comparison: -0.5 points species-balanced top-1 (58.9 against 59.4, no paired range).
  - S3 minus species_s0: -1.8 (range -3.2 to +1.7), pooled +0.4 (range -3.9 to +1.9) (`screen_S3.json`).
  - Not shown worse; S3 did not reach the entry bar.
  - Its species-balanced curve peaked at 62.1% at pass 9 (a single evaluation) and drifted to 58.9%.
  - One seed.
  - An alpha that adapts during training has not been run (deferred).
- **What would change the status:** More seeds of S3 against S1; an adaptive-alpha run, fixed before it runs

### Q4.6. Should species that the model struggles to recognize receive more training opportunities?

- **Status:** Open
- **Evidence:**
  - Not run.
- **What would change the status:** A run weighting draws by per-species error, fixed before it runs

### Q4.7. Should the species and temperature networks use different sampling strategies?

- **Status:** Open
- **Evidence:**
  - Not compared across networks.
  - Species-tempered draws throughout were screened on the species network only (Q4.5, inconclusive); no sampling run exists for the temperature network.
  - Draw arithmetic only, no training: species-then-recordist draws on the combined train set (Q5.3) and temperature-bin draws inside species on fold-1 train (Q7.5).
- **What would change the status:** A matched sampling run on each network

### Q4.8. Can training be balanced on data diversity rather than simply recording count?

- **Status:** Open
- **Evidence:**
  - Diversity-based sampling has not been run.
  - Draw arithmetic only (`experiments/diversity/README.md`, Q5.3): of the species-then-recordist versions, only the tempered one (species n^0.5, recordist m^0.5) adds recordist diversity inside a species without extreme repetition; it says nothing about accuracy.
  - Recordist-balanced sampling was left out of the training-method plan on mechanism only (PLAN.md).
  - The one run with recordist draws also changed dropout and weight decay (+0.29 °C pooled, range +0.08 to +0.51, `experiments/warming_twins/README.md`), so it does not isolate draws.
- **What would change the status:** A run changing only the draws to the tempered species-then-recordist version, against the current recipe


## 5. Recordist diversity and data quality

Per-species results (`experiments/per_species/naming/`):

- For naming_s0, recordist-balanced val top-1 is higher for species with 100+ train recordings than with under 20:
  +38.7 points (range +11.0 to +66.1), same without Poveda (+40.6) and on ECO-train (+39.4, range +21.7 to +56.9).
- This is the one naming finding. species_s0 shows the same (+47.0, no second population).
- The recordist-count contrast is description only (end bins hold one species, or the range spans zero). The two
  counts move together, so recordings against recordists is not separated.

Diversity analysis (`experiments/diversity/README.md`, no training):

- A species' recordist diversity is measured as its effective number of train recordists (the inverse Simpson
  index of its recordings per recordist).
- Over the 91 val species the median is 2.75 on the combined train set (fold-1 train plus ECO-train, what
  species_s0 saw) and 1.98 on fold-1 train alone. Five recordists hold 73.9% and 96.9% of the recordings.
- Recording count and effective recordists are only moderately tied (correlation of the logs 0.53 and 0.25).
- Val has 59 recordists and 48 of its 91 species have one val recordist, so the ranges are about as wide as the
  estimates (Q5.1).

### Q5.1. Is the number of independent recordists more important than the total number of recordings?

- **Status:** Inconclusive
- **Evidence:**
  - Stratified comparison on val, rules fixed before it (`experiments/diversity/README.md`), species_s0, recordist-balanced top-1: more effective recordists at fixed recordings +13.4 points (range -1.4 to +31.9; naming_s0 +15.5, range +1.5 to +30.9); more recordings at fixed effective recordists +15.7 (range -0.5 to +32.7; naming_s0 +24.3, range +6.2 to +41.4).
  - Both species_s0 ranges include zero, so neither is shown and the two are not ranked; per doubling that is about 12.5 points for diversity and about 8 for quantity.
  - Logistic model per val recording: +0.29 log-odds per doubling of train recordings at fixed effective recordists (range +0.06 to +0.75; naming_s0 +0.38, range +0.06 to +0.67), a finding by that analysis's rule but marginal (range without Poveda -0.02 to +0.84; weighted by recordist -0.10 to +0.95).
  - Effective recordists in the same model: +0.05 (range -0.34 to +0.67) weighted by recording, +0.76 (range -0.04 to +1.76) weighted by recordist.
  - The unstratified contrasts are about 46 points each and confounded with each other.
  - The analysis is observational and its resolution is set by val (a stratified cell holds 6 to 40 val recordists): a limit of this analysis, not of the data.
  - Earlier description: v3_s0's val naming rises with train recordists per species, 26% with 1, 66% with 5 to 7 (`experiments/dataset_feasibility/v3_val_naming_by_species.csv`).
- **What would change the status:** A training run varying one count with the other held fixed; the same analysis on a larger recordist-disjoint val

### Q5.2. How should a species with hundreds of recordings from two recordists be balanced be balanced against one with fewer recordings from many recordists?

- **Status:** Open
- **Evidence:**
  - Not tested by training.
  - Draw arithmetic (Q5.3): the tempered species-then-recordist draw raises the median effective recordists inside a val species from 2.75 to 4.65 with the largest count per pass unchanged at 14.0.
  - Whether accuracy follows is not measured.
- **What would change the status:** The tempered hierarchical-draws run (Q5.3) and sampling runs from area 4, evaluated per species

### Q5.3. Would hierarchical sampling improve generalization? (species -> recordist -> recording -> audio segment)

- **Status:** Open
- **Evidence:**
  - No training run.
  - Draw arithmetic on the combined train set (`experiments/diversity/README.md`; a pass is 17,976 draws, 1.71 per recording under uniform draws): recordist-uniform draws inside a species raise the median effective recordists behind a val species from 2.75 to 6.00.
    They also draw one recording up to 49.1 times per pass, give 43.9% of draws to the 9.2% of recordings whose recordist has under 5 of that species, and show 57.5% of the recordings in a pass (81.9% under uniform draws).
    With species-uniform draws on top the largest count is 88.5.
  - The tempered version (species n^0.5, recordist m^0.5) keeps the largest count at stage 1's 14.0, shows 71.7% of the recordings in a pass, raises effective recordists inside a val species to 4.65 and recordists per batch of 8 from 5.04 to 5.46.
  - Arithmetic only: it says nothing about whether accuracy follows.
  - The tempered version is in the next round; the full-balance versions are not (`notes/DECISIONS.md` D9).
- **What would change the status:** A tempered species-then-recordist hierarchical-draws run against the current recipe

### Q5.4. How can oversampling of recordings from underrepresented recordists be prevented?

- **Status:** Open
- **Evidence:**
  - Draw arithmetic, no run (`experiments/diversity/README.md`, combined train set): the existing recordist mode (recordist n^0.5) draws one recording up to 42.0 times per pass, and recordist-uniform draws inside a species up to 49.1.
  - Tempering the recordist weight inside a species (m^0.5) keeps the largest count at 14.0, with 24 recordings expected over 10 times per pass against 2 under stage 1's draws now.
  - The earlier figure (a small recordist's recording drawn about 12.5 times per pass against 1.76 on average, PLAN.md) is matched only roughly: the existing recordist mode on fold-1 train gives 13.0 for recordists with under 100 recordings and 28.1 with under 10, and the earlier definition of small is not recorded.
- **What would change the status:** A capped or tempered recordist-draw run

### Q5.5. Can data augmentation compensate for limited recording diversity, and to what extent?

- **Status:** Open
- **Evidence:**
  - Augmentation (time shift, song gain, frequency masks, ultrasound cut-offs, rhythm off) is always on and has never been ablated.
  - It has no background or noise mixing, no time masks and no mixup.
  - What mixing could use is described, with no training (`experiments/diversity/README.md`): 8,840 stored low-song windows from 2,096 recordings and 31 recordists (effective 3.16); two recordists supply 85% of the fold-1 part; about 18% of sampled pool windows carry a steady narrow-band component above 2 kHz; and the cache holds no absolute level, which mixing needs.
  - In a simulation 98% of 200 song windows still pass the song rule at a signal-to-noise ratio of 5 dB. Noise mixing was reopened on 10 Dec: a scoring probe with stationary background-shaped noise passed, and a training variant is judged under R14 (`notes/DECISIONS.md` D9, R14).
  - Low-rate recorders are simulated only by the ultrasound cut-off (Q5.7).
  - Synthetic warming is a different question (Q7.4).
- **What would change the status:** An augmentation ablation; a low-rate simulation run (Q5.7); the noise-mixing variant under R14; each evaluated per recordist

### Q5.6. How much additional independent data is needed to meaningfully improve accuracy?

- **Status:** Open
- **Evidence:**
  - No dose-response from training.
  - One data step each: ECO fine-tune of v3, ECO-test naming +9.2 points against a matched control (+7.3 to +12.5), fold-1 val +1.5 (-1.3 to +6.0), temperature unchanged (`experiments/eco_finetune/README.md`); species_s0 against naming_s0 +5.2 points (+2.2 to +7.8), with more steps and a combined prior bundled in. 54.7% to 65.2% was separating the networks, not data.
  - Observational comparisons across species, not a dose (`experiments/diversity/README.md`): at fixed effective recordists the odds of a correct name rise 1.33 times per doubling of a species' train recordings (log-odds +0.29, range +0.06 to +0.75; marginal, Q5.1), and the stratified contrast is +15.7 points (range -0.5 to +32.7) for 1.93 doublings.
  - On frozen features, adding ECO-train to the probe's fit rows raised pooled val top-1 by 3 to 5 points for the three pretrained probes (`experiments/pretrained_probe/README.md`).
  - Expanded data (`experiments/expand_data/`): xd_N1 minus species_s0 +2.8 points species-balanced (range -1.2 to +10.0), two-seed mean +3.6 (+0.1 to +8.0), with more optimiser steps bundled in; temperature with BioAcoustica thermometer recordings worse (+0.44 °C, +0.12 to +0.78).
  - What is available to add is in Q5.8.
- **What would change the status:** Runs on nested fractions of the train recordists; the expanded-data networks against the current ones

### Q5.7. Is the low share of 44.1 and 48 kHz recordings in train (15.5%, against 71.0% of val) a mismatch between train and val that costs accuracy?

- **Status:** Inconclusive
- **Evidence:**
  - Val comparisons, no training.
  - By native rate, species_s0: recordings above 48 kHz minus those at 44.1 or 48 kHz +3.8 points recordist-balanced top-1 (range -14.4 to +21.8), within species -5.7 (range -21.2 to +19.4); v3_s0 temperature error +0.29 °C (range -0.77 to +1.32), within species -0.14 (range -0.97 to +0.65) (`experiments/cheap_reads/README.md`).
  - naming_s0, trained on fold-1 train alone: -14.5 points (range -33.3 to +4.1), the low-rate recordings higher; in the logistic model, a species' train recordings being mostly in the val recording's rate class has a coefficient of -0.18 log-odds (range -0.69 to +0.35) (`experiments/diversity/README.md`).
  - Every range spans zero and the sign changes within species: no rate effect is shown, and none is ruled out.
  - Rate is tangled with recordist (Poveda is 79% of val's low-rate group; 8 recordists record in both groups).
  - Input side: a 44.1 or 48 kHz recording leaves the 32 to 64 kHz and 64 to 128 kHz envelope channels empty.
  - Training draws that look like that are 31.1% of the combined train set as recorded and 34.8% after augmentation (fold-1 train alone 15.5% and 22.4%).
  - The ultrasound cut-off is the only augmentation that simulates a low-rate recorder; it does not touch the spectrogram or narrow the 16 to 32 kHz channel, and its 16 kHz cut gives an input no val recording has, in 10.0% of draws.
- **What would change the status:** A training run with low-rate simulation in augmentation against the current recipe, evaluated by rate group; the same comparisons after low-rate recordings from new recordists are added

### Q5.8. How much more suitable audio exists for the class species, from which recordists, and under what licence?

- **Status:** Preliminary
- **Evidence:**
  - Since downloaded, screened and trained on (`experiments/expand_data/`, `experiments/sourcing/DOWNLOADS.md`); the survey numbers below are the pre-download estimate from metadata (`experiments/sourcing/README.md`).
  - Unused xeno-canto rows in `data/records.csv`: 9,659 rows of train species, 4,215 usable wav after the length, held-out-recordist and leak-group rules; 3,880 of those are by two recordists already in train, 771 come from a recordist new to the species, and 94 species gain at least one new recordist.
  - That pool is for naming only (5 of the 4,215 carry a recordist temperature). iNaturalist: 12,938 research-grade, licensed sound records on 130 train species under 3,498 names new to the project; 96 species gain three or more names; 2,779 are wav and the rest m4a or mp3; 81% CC BY-NC; field recordings, mostly phones, 91% at 44.1 or 48 kHz and 7% under 44.1 kHz; no temperatures.
  - BioAcoustica: 1,090 usable wav recordings on 136 train species, and 1,163 usable recordings with a thermometer reading at the start, 688 of them on 93 train species (15 train species have 10 or more labelled recordings spanning 8 °C or more).
  - The species with the least data gain the least: of the 79 with under 20 train recordings, 24 gain three or more new recordists from any surveyed source and 25 gain none.
  - Downloaded, screened and cached since (`experiments/expand_data/README.md`; a removed file is counted under the first rule that hits it). iNaturalist: 14,536 files on disk for 14,796 class-species rows.
  - 5,218 removed (2,275 not usable: low rate, short, altered audio, no fingerprint, licence, not at the source; 2,430 by the rules against held-out recordists and held-out recordings; 513 as copies or species conflicts).
  - 9,578 selected from 3,164 recordist units. After the cap of 200 per species and the dev limit of 30, 4,454 train recordings on 111 species and 452 dev recordings on 52 species have a song window and are used.
  - BioAcoustica: 1,714 files on disk, 1,024 tapes selected on 139 species, 981 used on 137 species, 767 of them with a thermometer label on 106 species. xeno-canto subset: 950 of its 2,035 rows were on disk when the selection was frozen, and 927 of those are selected.
  - Still preliminary: the xeno-canto subset is not complete, a login cannot be tied to a person with certainty (0.02 expected missed copies, and the residuals of `notes/DECISIONS.md` D13 and D23), and community species labels on iNaturalist are not checked.
  - Sources chosen and set aside: `notes/DECISIONS.md` D3 to D7.
  - Thin-class follow-up: `experiments/sourcing/thin_class_survey.md`: E5's floor not reached.
- **What would change the status:** The whole xeno-canto subset screened; the same counts for the sources that were not reachable at the survey (`notes/DECISIONS.md` D4)


## 6. Generalization and supported species

Per-species results (`experiments/per_species/`):

- 43 of 91 val species have 5+ val recordings and 48 have a single val recordist, so most per-species numbers
  are rough.
- species_s0's errors: 18.7% stay in the true genus, 71.9% in the true family (recordist-balanced top-1 70.5 by
  species, 76.4 by genus, 87.3 by family).
- Most repeated confusions come from one recordist (Eugryllodes escalerae named E. pipiens, Gryllus bimaculatus
  or G. campestris).
- Calibration: species_s0 is underconfident below 0.7 confidence by 8 to 14 points. On its most confident half,
  recordist-balanced top-1 is 90.9%.

### Q6.1. How accurately can the model recognize known species from completely unfamiliar recordings?

- **Status:** Preliminary
- **Evidence:**
  - xd_N1 on recordist-disjoint val: top-1 73.2%, species-balanced 63.6%, recordist-balanced 78.8%, top-5 87.9% (D40); species_s0 70.4 / 60.7 / 70.5. species_s0 on recordist-disjoint val: top-1 70.4% (62.6 to 78.4), species-balanced 60.7% (52.2 to 69.4), recordist-balanced 70.5% (61.0 to 80.1) (`experiments/species_specialist/scores.json`).
  - Val has guided choices, so this is development data.
  - Averaging the probabilities of species_s0, S1 and S3 gave +2.1 points pooled (range +0.2 to +3.7) and +0.9 species-balanced (range -0.4 to +3.9) over species_s0 (`experiments/ensembles/README.md`); the members share a seed and data and this is one of many contrasts examined, so it is weak evidence.
  - No ensemble is used (`notes/DECISIONS.md` R4).
- **What would change the status:** One evaluation on the locked test set with the final networks; an average of independent seeds

### Q6.2. How does performance vary across common and rare species?

- **Status:** Preliminary
- **Evidence:**
  - Species-balanced top-1 sits about 10 points under pooled for every network (60.7 against 70.4 for species_s0); the ECO fine-tune gained most on species-balanced (+4.8, range +0.7 to +8.6).
  - One seed.
  - Prior strength at decision time (`experiments/cheap_reads/README.md`): removing the species prior is worse for species_s0 (pooled -3.3 points, range -8.2 to -1.5; species-balanced -2.4, range -4.6 to -0.4); between half and full strength there is no reliable effect, and with the strength chosen on held-out recordists the gain is under one point and mixed in sign across networks.
  - The prior stays at full strength (`notes/DECISIONS.md` R5).
- **What would change the status:** The per-species analysis

### Q6.3. How does performance vary across species with different levels of recording diversity?

- **Status:** Preliminary
- **Evidence:**
  - v3_s0: 26% top-1 for species with 1 train recordist, 66% with 5 to 7 (`experiments/dataset_feasibility/v3_val_naming_by_species.csv`).
  - Description, one network.
  - By effective recordists (`experiments/diversity/README.md`): top minus bottom tertile +45.8 points recordist-balanced top-1 for species_s0 (range +20.8 to +69.2; without Poveda +47.2; naming_s0 +26.7, range +3.8 to +50.5), a finding by that analysis's rule but confounded with recording count; at fixed recordings the contrast is +13.4 (range -1.4 to +31.9) (Q5.1).
  - Two networks, one val population.
- **What would change the status:** The same analysis on a second population; a contrast at fixed recording count with a range excluding zero

### Q6.4. Can the model learn transferable acoustic characteristics that apply to closely related, unseen species?

- **Status:** Open
- **Evidence:**
  - Every val species is in training; leaving species out needs training.
- **What would change the status:** A leave-species-out run, evaluated at genus and family level

### Q6.5. Should the model reject unfamiliar insects instead of forcing a prediction among known species?

- **Status:** Open
- **Evidence:**
  - Top-choice calibration error on known species is 0.051 to 0.063 (`experiments/split_networks/README.md`, `experiments/species_specialist/README.md`); good calibration on known species does not show reliable rejection of unknown ones.
  - No unknown-species test exists.
  - Material for one is listed in metadata, none downloaded: 16 xeno-canto species and 73 iNaturalist species outside the current 203 pass a 20-recording bar (`experiments/sourcing/README.md`).
- **What would change the status:** Rejection test on species held out of training

### Q6.6. Should temperature prediction only be supported for species with demonstrated temperature-dependent acoustic characteristics?

- **Status:** Preliminary
- **Evidence:**
  - Train-only cross-validation with 25 hand-made song measures: 18 of 87 species gain over 0.5 °C over their species average, mostly crickets and a few katydids; grasshoppers gain nothing from those measures (`experiments/song_features/README.md`). v3_s0's within-species slope on val: crickets 0.40, grasshoppers -0.06 (`experiments/warming_twins/README.md`).
- **What would change the status:** Per-species temperature results on val from two seeds (per-species analysis), then a support rule fixed before the locked test

### Q6.7. What minimum amount of data is necessary before a species can be reliably supported?

- **Status:** Open
- **Evidence:**
  - Description only: in train cross-validation the gain over the species average does not grow steadily with recordings (`experiments/song_features/README.md`).
- **What would change the status:** The per-species analysis; a support rule tested on held-out data

### Q6.8. Would a different backbone, in particular an audio-pretrained one, generalise better than the ImageNet ResNet-18?

- **Status:** Inconclusive
- **Evidence:**
  - One frozen-feature probe, no fine-tuning (`experiments/pretrained_probe/README.md`): PANNs Cnn14 (AudioSet) against the ImageNet ResNet-18, each frozen, a linear classifier fitted on fold-1 train embeddings and scored on fold-1 val, label rule fixed before the evaluation.
  - Backbone on equal input (both fed Cnn14's log-mel, 50 Hz to 14 kHz, rebuilt from the saved spectrograms): Cnn14 minus ResNet-18 +0.3 points pooled top-1 (range -5.1 to +2.9), -2.6 species-balanced (range -7.4 to +0.7), -7.0 recordist-balanced (range -16.9 to +1.8): the two are not told apart.
  - Against the ResNet-18 on the networks' own 0 to 22 kHz input, frozen Cnn14 is worse: -9.7 pooled (range -14.3 to -4.9) and -12.7 species-balanced (range -17.3 to -8.9), same sign without Poveda and on ECO-train; recordist-balanced -9.6 (range -21.9 to +3.5).
  - That gap is mostly the input: on the 34 val species that sing mainly above 14 kHz Cnn14 names 5.3% of recordings against 33.5%, and on the other 57 the pooled gap is -3.2 (range -9.8 to +0.6).
  - With native audio (ECO-train, cross-validated by recordist) Cnn14 reaches 21.3% pooled against 23.7%, -2.4 (range -5.3 to +1.7).
  - Cnn14 is above a randomly initialised Cnn14 by 10.2 points pooled (range +6.5 to +20.0).
  - Every frozen probe is 20 points or more under the fine-tuned networks.
  - Not run: fine-tuning Cnn14 (a frozen-probe loss does not show fine-tuning would fail, and a win would not have shown it would succeed), any other audio-pretrained model, the temperature task, and native audio for fold-1 (not on disk).
  - Models pretrained on xeno-canto stay excluded because their training data holds val and test recordings.
  - The ResNet-18 is kept (`notes/DECISIONS.md` N3).
- **What would change the status:** A fine-tuned comparison that uses one input for training and scoring; an audio-pretrained model whose input reaches 22 kHz or more and whose training data can be shown to exclude val and test recordings


## 7. Temperature prediction

Per-species results (`experiments/per_species/temperature/`, description unless marked):

- v3_s0's predictions follow the named species' train mean only loosely (r squared 0.23; 0.47 with the true
  species fed in).
- Of 30 species with a range, v3_s0 beats the species-average baseline in 7 and loses in 1. The sign agrees with
  the second seed in 27 of 30.
- 19 species are eligible for their own slope. The sign agrees across both seeds in all 19, and 3 have a range
  above zero (clearest: Oecanthus pellucens, +0.68 and +0.66).
- Error against train coverage: recordings outside their species' train 10th to 90th percentile are better than
  baseline by 2.38 °C more than those inside (a finding by the rule). About three quarters of that also appears
  for predictions shuffled inside species, and the excess over the shuffle (-0.67, range -1.53 to +0.19) spans
  zero.

Averages of networks (`experiments/ensembles/README.md`):

- No temperature average beat v3_s0.
- The five seed-1 runs averaged are 0.124 °C behind it (range -0.077 to +0.344), and all six with v3_s0 are
  0.079 °C behind it (range -0.093 to +0.263). Both ranges include zero.
- Against T0, the best seed-1 run, the five-run average is 0.172 °C better pooled (range -0.307 to -0.120, same
  sign without Poveda) and 0.081 °C better recordist-balanced (range -0.339 to +0.158). The five are mixed
  recipes, not seed copies of one recipe.

Temperature labels and balance (`experiments/temp_labels/README.md`, description, no training):

- Fold-1 train's temperature labels come from 26 recordists, five of whom hold 7,358 of the 7,594 recordings.
- The remark text sorts the train labels into four tiers: no caveat stated 6,232; unusual condition 916; label
  does not describe what the insect experienced 396; not a measurement 50 (Q7.6).
- Inside a species the modal 2 °C bin holds 39% of the train recordings on average, and 64% of the species-bin
  cells hold a single recordist (Q7.5).

### Q7.1. Why has additional data improved species recognition but not temperature prediction?

- **Status:** Inconclusive
- **Evidence:**
  - The ECO fine-tune left temperature unchanged within its range: eco minus control pooled +0.01 °C (range -0.19 to +0.11).
  - ECO-train has 744 recordings with an air temperature, 721 of them from one recordist (`experiments/diagnostics/README.md`), so this does not show that more temperature data would not help.
  - Temperature training itself rests on few recordists: 26, five of whom hold 96.9% of fold-1 train (`experiments/temp_labels/README.md`).
  - The unused xeno-canto rows add almost no labels (5 of 4,215 usable recordings carry a recordist temperature); BioAcoustica lists 1,163 usable recordings with a thermometer reading, 688 of them on 93 train species, and its two largest contributors are not xeno-canto recordists (`experiments/sourcing/README.md`).
  - Downloaded and screened since: 767 BioAcoustica recordings with a thermometer label on 106 train species are cached for temperature training, from 6 recordist units new to it, two of which hold 763 (`experiments/expand_data/README.md`); the run that adds them (TB) was worse than its matched control (+0.44 °C recordist-balanced, range +0.12 to +0.78) and was rejected; its second seed (TB0) was not run (D39, `experiments/expand_data/README.md`).
  - Candidate reason, not tested: naming gains do not reach v3's existing reader (Q7.3).
- **What would change the status:** Labels from more new recordists than two

### Q7.2. Is temperature accuracy limited by data quality, acoustic representations, architecture or training methodology?

- **Status:** Open
- **Evidence:**
  - No factor isolated.
  - Pieces: the true species fed into v3_s0 moves its pooled error by only 0.17 °C (range includes zero); 25 hand-made song measures add under 0.1 °C over pulse rate in train cross-validation; v3 beat v1 by 0.61 °C recordist-balanced (range excludes zero).
  - Data quality: label tiers are described, 50 train labels are not measurements and 396 do not describe what the insect experienced; dropping doubtful labels did not help hand-feature models, no val contrast by label signal reaches a finding, and the network was not tested (Q7.6).
  - Data coverage: temperature training has 26 recordists, five holding 96.9%; 115 val recordings (14%) fall in a 2 °C bin with no train recording of their species (v3_s0 error 6.90 °C there, the species-mean baseline 8.50) (Q7.5).
  - Training method: four alternative temperature recipes screened, every range on the main measure includes zero (Q2.3, Q3.2 to Q3.4); no average of networks beat v3_s0.
  - Architecture: heads and task splitting investigated; the one backbone probe was frozen and evaluated naming only, so it says nothing about temperature (Q6.8).
  - The seed gap (0.21 °C) is larger than the margin over the species-mean baseline at seed 1 (0.15 °C).
  - Unsuccessful or inconclusive experiments show a limit of that method under those conditions, not a limit of the data or of what any model could reach.
- **What would change the status:** Label-cleaning and tempered temperature-balanced sampling runs; thermometer-labelled recordings from new recordists; a data-quantity curve; a backbone comparison evaluated on temperature

### Q7.3. Why does providing the correct species improve temperature predictions only slightly?

- **Status:** Preliminary
- **Evidence:**
  - True species into v3_s0: pooled 3.38 to 3.22 °C (range includes zero), recordist-balanced 3.06 to 3.18.
  - The within-species slope stays weak (0.23, 0.25 with true species), so this network responds weakly within a species whether or not it names correctly.
  - That describes this network's readout; it is not a bound on the data or on other models. v3's reader was trained on its own sharper probabilities (entropy 2.31 against naming_s0's 2.86, `experiments/diagnostics/README.md`).
  - Description: T4 fed the true species scores 0.24 °C better than T0 fed the true species (range -0.63 to +0.15).
  - One seed.
  - Evaluated per recording (`experiments/temp_labels/README.md`), that is a weighting effect and not a better result inside species: 29 recordists favour T4 and 30 favour T0, pooled (+0.14) and species-balanced (+0.12) go the other way, and the error after removing each species' mean offset is 2.40 °C for both.
  - Much of it is T0's weak true-species result, 0.29 °C worse than v3_s0's (range +0.02 to +0.58) on the same recipe at another seed.
  - Temperature error by naming confidence: under 0.5 minus 0.5 or more is +0.92 °C for v3_s0 (range -0.05 to +1.97) and +1.05 for T0 (range +0.08 to +2.17), but measured against the species-mean baseline it vanishes (-0.07, range -0.91 to +0.85; +0.18, range -0.80 to +1.09): the recordings the namer is unsure of are far from their species' mean, so the gradient is not the cost of naming errors.
- **What would change the status:** A reader trained with the probabilities it will receive (Q7.8)

### Q7.4. How can the model be kept from relying excessively on average temperatures associated with each species?

- **Status:** Inconclusive
- **Evidence:**
  - Slope 0.23 means predictions are pulled to species means.
  - Warming twins taught a response to sped-up copies (0.73) but no real-recording gain: slope +0.001 (range -0.07 to +0.05) (`experiments/warming_twins/README.md`).
  - No training-method variant moved the slope beyond its range (T4 +0.04, range -0.03 to +0.11; T3 +0.00, range -0.05 to +0.03; T0 0.19).
  - Species templates were tried only as hand-feature models (`experiments/song_features/README.md`), not in a network.
  - Description (`experiments/temp_labels/README.md`): species whose train temperatures are already spread evenly do not get a steeper slope (even minus uneven tertile -0.10, range -0.44 to +0.31, sign flips without Poveda), and in the bins a balanced draw would weight up v3_s0 still leaves about 60% of the distance to the species' train median uncovered.
- **What would change the status:** A method that raises the within-species slope on real recordings with a range excluding zero

### Q7.5. Can recordings be better balanced across temperature ranges within each species?

- **Status:** Open
- **Evidence:**
  - No run draws recordings by temperature within a species.
  - Draw arithmetic on fold-1 train (`experiments/temp_labels/README.md`; 2 °C bins inside a species, a bin drawn in proportion to its recordings to a power): fully balanced draws (power 0) keep 44% of the effective sample, draw one recording up to 38.9 times per pass against 1.8, and move the share of draws on single-recordist bins from 38.1% to 55.3%; tempered draws (power 0.5) keep 84%, reach 9.5 draws per pass and 45.2%. 18 species have fewer than 3 occupied bins, where balancing does nothing.
  - Val description, v3_s0, recordist-balanced: error is 3.87 °C in the 129 recordings whose bin would be drawn at least twice as often and 2.11 °C in the 391 whose bin would be drawn less; 115 recordings sit in bins with no train recording of their species, which no draw can reach.
  - The gain over the species-mean baseline is larger in the sparse and empty bins than in the dense ones (-1.63 °C, range -2.57 to -0.59, same sign without Poveda and for T0), but that is the construction effect already recorded in the per-species analysis (any spread prediction gains far from the median), not evidence that the network follows temperature there.
  - Only the tempered version is planned (`notes/DECISIONS.md` D9).
- **What would change the status:** A tempered temperature-balanced draw run against the current recipe at the same seed, evaluated on the within-species slope and on the error in the bins it weights up

### Q7.6. Can more accurate temperature relationships be learned by emphasizing recordings with reliable temperature measurements?

- **Status:** Open
- **Evidence:**
  - Not tested on the network.
  - Label tiers from the remark text (`experiments/temp_labels/README.md`), fold-1 train: no caveat stated 6,232; unusual condition with the label still describing the air around the insect 916 (742 carry one recordist's file-name tag, taken to mean a captured animal); label does not describe what the insect experienced 396 (382 heated by a lamp or bulb, 5 cooled, 9 held in stated sun); not a measurement 50 (44 marked temperature unknown).
  - This corrects the earlier counts of 402 lamp, 81 cage and 44 unknown (`experiments/song_features/README.md`): none overlap, 23 of the 402 say the lamp was absent or remote, and 7 caged recordings are in val.
  - Label comparisons inside one recordist, over species: the labels marked unknown hold only 15, 20 or 25 and sit 2.89 °C below that recordist's other labels (range over 11 species -5.90 to -0.41); cage words show no shift (+0.31, range -2.12 to +2.19); bulb labels +1.12 (range -0.14 to +2.48), and neither the labels nor a pulse-rate check can show whether bulb labels are shifted against the temperature the song reflects.
  - Val side: no contrast by label signal (multiple of 5, whole degree, one value per session, stated sun, tier) reaches a finding, and val holds 9 flagged recordings, none lamp-heated or marked unknown, so no val comparison can say what excluding or down-weighting a tier does.
  - Cost of exclusion: dropping the 50 takes at most 4 recordings from any species; dropping the 396 falls mostly on three grasshoppers (Chorthippus mollis 169 to 51, C. brunneus 96 to 38, C. biguttulus 221 to 117).
  - Each tier is mostly one recordist, so a tier effect is not separable from a recordist effect in this analysis.
  - Earlier, hand-feature models in train cross-validation only: dropping the flagged labels, together with two recordists whose labels do not correlate with measured pulse rate, gave the same or worse error (on the second-largest train recordist, 4.50 to 5.24 °C); lost species coverage is a likely reason, not separated.
  - Handling chosen for the next run: `notes/DECISIONS.md` D8.
- **What would change the status:** A network run that drops the labels that are not measurements and down-weights the lamp-heated ones, against the current recipe at the same seed, evaluated on val error and within-species slope

### Q7.7. Which species possess sufficient acoustic temperature information to reach the target accuracy?

- **Status:** Preliminary
- **Evidence:**
  - None shown under 2 °C by any method tried.
  - Closest: crickets from one careful recordist, 3.04 °C (median 2.3) from a measured pulse rate with the species known, train cross-validation (`experiments/song_features/README.md`).
  - That is what those measures reached, not what the song holds.
- **What would change the status:** Per-species temperature results on val from two seeds

### Q7.8. Would a temperature reader trained on the species network's probabilities beat v3_s0 reading its own?

- **Status:** Open
- **Evidence:**
  - Only a swap into v3's existing reader was tested: naming_s0's probabilities there made the recordist-balanced error worse (+0.31 °C, range +0.01 to +0.67, `experiments/split_networks/README.md`). species_s0's were never tried, and no reader has been trained on another network's probabilities.
  - So better naming failing to help temperature is shown for the swap only.
- **What would change the status:** A reader trained on species_s0's probabilities, fixed before it runs, against v3_s0


## 8. Evaluation and experimental methodology

### Q8.1. Should species-balanced accuracy remain the primary classification metric?

- **Status:** Method
- **Evidence:**
  - Species-balanced top-1 is the species network's primary metric, pooled and recordist-balanced reported beside it (PLAN.md).
  - It is noisy: 22 val species have one recording, each worth about 1.1 points.
- **What would change the status:** A metric that tracks performance on new recordists better, shown on held-out data

### Q8.2. How can improvements be shown consistent across recordists rather than concentrated within one population?

- **Status:** Method
- **Evidence:**
  - Recordist-disjoint val, recordist-bootstrap ranges, recordist-balanced metrics, half-B evaluations.
  - One recordist (Poveda) holds 460 of 856 val rows, so pooled numbers lean on her (PLAN.md).
  - Native sample rate also differs between the parts: val is 71.0% recordings at 44.1 or 48 kHz against 15.5% of train, and Poveda is 79% of val's low-rate group.
  - The accuracy contrast by rate spans zero and changes sign within species, so no reliable effect is shown; description only (`experiments/cheap_reads/README.md`; Q5.7 has the full comparison).
- **What would change the status:** Results without Poveda in the per-species analysis

### Q8.3. How much of an observed improvement comes from better training rather than random initialization?

- **Status:** Preliminary
- **Evidence:**
  - Temperature: 0.21 °C recordist-balanced error (range -0.13 to +0.59) between v3_s0 and T0, same recipe, seeds 0 and 1 (`seed_gap_temp.json`); the margin over the species-mean baseline (3.41 °C) is 0.35 °C at seed 0 and 0.15 °C at seed 1.
  - The training-method differences on temperature run from +0.007 to +0.214 °C, none clearly beyond this gap.
  - Species: measured on the species recipe, C1 (seed 1) minus species_s0 (seed 0), final pass against final pass, paired recordist bootstrap: -0.4 points species-balanced top-1 (60.4 against 60.7, range -4.2 to +6.0), pooled -0.5 (69.9 against 70.4, range -3.0 to +4.0), recordist-balanced +1.5 (72.0 against 70.5, range -7.0 to +9.6) (`experiments/expand_data/seed_gap_naming.json`).
  - Top-5 differs by +1.8 (86.0 against 84.3, range +0.8 to +4.0), a range that excludes zero between two seeds of one recipe.
  - Earlier figures: 2.9 points species-balanced top-1 (range -3.4 to +6.5) from the two joint networks and a 4.6-point stage-1 gap between identical settings.
  - One pair per recipe: single observations, not a distribution.
- **What would change the status:** More seeds of one recipe for each network

### Q8.4. How many independent training runs are necessary to establish a convincing improvement?

- **Status:** Open
- **Evidence:**
  - No seed count established; "4 seeds per variant" is unverified.
  - PLAN.md estimates, from a preliminary run-pair spread of about 2.5 points, that one fresh pair detects a real 3-point gain about half the time.
- **What would change the status:** A power estimate from a measured seed distribution

### Q8.5. How can hyperparameters be optimized efficiently within the available compute?

- **Status:** Method
- **Evidence:**
  - One screening run per candidate at a matched seed, an entry bar of half the threshold, then a fresh confirmation pair; per-pass saves let selection be replayed on CPU (PLAN.md).
  - In the first investigation six candidates were screened, none reached the entry bar, and no confirmation pair was run.
  - Grid, random, Bayesian and successive-halving search not used.
- **What would change the status:** A cheaper procedure shown to pick the same winners

### Q8.6. How can repeated experimentation be kept from overfitting the validation set?

- **Status:** Method
- **Evidence:**
  - Rules fixed before each evaluation; screening runs only earn entry, adoption needs a fresh pair; the locked fold-1 test and ECO-test are untouched.
  - Fold-1 val itself is now development data and has guided choices (PLAN.md says so).
  - The ensemble analysis alone adds 18 naming and 18 temperature differences on val (`experiments/ensembles/README.md`).
- **What would change the status:** One evaluation on the locked test set at the end

### Q8.7. How can it be shown that the limits of the dataset are genuinely reached?

- **Status:** Open
- **Evidence:**
  - Not tested.
  - Unsuccessful or inconclusive experiments show a limit of the method tried, not of the dataset.
- **What would change the status:** A learning curve over nested fractions of train recordists; a label-noise estimate from repeat measurements

