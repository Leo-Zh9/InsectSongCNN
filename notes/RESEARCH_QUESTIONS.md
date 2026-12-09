# Research questions: status and evidence (9 Dec 2026)

Every open research question, grouped by area, with what the repo shows so far. All numbers are fold-1 val
(794 recordings, 91 species, 59 recordists, none in training) unless a row says otherwise; ranges are 95%
recordist-bootstrap intervals. The locked test set and ECO-test have not been used for any choice.

## Roadmap

| Phase | State |
|---|---|
| Data collection | Done |
| Acoustic features and architecture | Extensively investigated |
| Training method | Current (`experiments/train_method/`) |
| Per-species and diversity analysis | Next (`experiments/per_species/`) |
| Alpha and sampling | Later |
| Temperature-specific features and data | Later |
| Supported species and rejection | Later |
| Independent evaluation and release | Last |

## Statuses

When evidence fits more than one status, the lower one in this list is used.

- **Method**: an established way of evaluating, already in use.
- **Resolved**: a rule set before the run is met, the range excludes zero, and the effect is larger than that
  task's measured seed gap.
- **Preliminary**: a direction seen with one seed; or a range that excludes zero but an effect inside the seed
  gap; or a val read that also guided choices.
- **Inconclusive**: run, but the range spans zero or the rule is unresolved.
- **Open**: untested.

Seed gaps so far (`experiments/train_method/seed_gap_temp.json`, T0 seed 1 against v3_s0 seed 0, same recipe):
0.21 °C recordist-balanced error (range -0.13 to +0.59) and 2.9 points species-balanced top-1 (range -3.4 to
+6.5). These are two observations, not a distribution, so they are preliminary. Two stage-1 runs with identical
settings (ctrl_s0, warm_s0) differed by up to 4.6 points of naming.

Networks named below: v3_s0 (one network, both jobs, current temperature network); naming_s0 (same data and
recipe, temperature loss off); species_s0 (naming_s0 plus ECOSoundSet train, current species network); T0, T1,
T5 (training-method runs, seed 1).

## 1. Training duration and convergence

Training-method runs: T0, T1 and T5 done; S1, S3, T4 and T3 running or queued.

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 1.1 | How do we determine the optimal number of training passes for each CNN? | Preliminary | Temperature: keeping the final pass beat the best pass in hindsight (0.18 °C, 0.10 °C) and simulated early stopping (0.06, 0.07 °C) for T0 and T1 in a 200-split recordist cross-fit (`select_T0.json`, `select_T1.json`); seed 1 only. Species: naming_s0's val top-1 stays within 3 points of its final 65.5% from stage 3 pass 2 on (`experiments/diagnostics/README.md`, a val read); species_s0 has no val curve. | S1 and S3 per-pass reads under `model/select_pass.py`; the stopping rule's adoption over three or more new runs per network (PLAN.md) |
| 1.2 | At what point does additional training lead to memorization rather than improved generalization? | Preliminary | Overfitting, not memorisation, is what is measured: v3_s0 train error 0.89 °C against 3.38 °C val; naming_s0 train top-1 99.7% against 65.5% val; v3_s0's val error rises through stage 2 (3.39 to 3.62 °C) while train error falls, then recovers to 3.38 in stage 3 (`notes/FLAGSHIP_V3_RESULTS.md`, `experiments/diagnostics/README.md`). One seed. What the network stores is not measured. | Train and val curves from the per-pass saves of several runs; a test aimed at stored recordings (for example a held-out-recording probe) to say anything about memorisation |
| 1.3 | Should the species and temperature networks have different training durations? | Open | Candidate only: naming_s0 plateaus by stage 3 pass 2, while T0 and T1 do best at their final pass (same files as 1.1). No run compared durations. | A shorter species schedule against species_s0's, and the temperature stopping rule, each in its own matched run |
| 1.4 | Is adaptive early stopping more effective than a predetermined training duration for our dataset? | Preliminary | Simulated early stopping lost to the final pass for T0 (0.06 °C) and T1 (0.07 °C); for T5 it helped (3.257 against 3.402 °C, better in 82% of splits) but only tied T0's final pass (3.264) (`experiments/train_method/README.md`). Seed 1, temperature only, no range. | Cross-fitted gains on three or more new runs per network, including the species runs (PLAN.md adoption rule) |
| 1.5 | How can we distinguish genuine convergence from random fluctuations in validation performance? | Open | The frozen 3-pass smoothing and patience reduce fluctuation but do not separate convergence from noise. Known noise: same-computation stage-1 gaps of 2.1, 2.7, 1.0 and 0.3 points per pass (v3_s0 against naming_s0). | Per-pass spread across two or more seeds of one recipe (T0 against v3_s0 per pass, the species confirmation pair) |
| 1.6 | Should we retain the best-performing checkpoint, the final checkpoint, or averaged weights? | Preliminary | All runs use EMA weights (0.999) and keep the final pass. Final beat best in hindsight for T0 (0.18 °C) and T1 (0.10 °C) (`select_T0.json`, `select_T1.json`). EMA against raw weights never compared. One seed. | The selection rule's adoption read over more runs; an EMA against raw comparison |

## 2. Learning rate and optimization

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 2.1 | How do we determine the optimal initial learning rate? | Inconclusive | Range test over 500 batches found no edge: smoothed loss stayed near chance (about 5.4) and rose only to 1.09x its minimum (`experiments/train_method/README.md`, `lr_range.json`). | The longer range test (about 3,000 batches, queued); the learning-rate arm if its rule fires |
| 2.2 | Is a continuous learning-rate decay better than our current stage-based restarts? | Open | Restart dip of 2.1 points, six passes to recover, on naming curves (PLAN.md). S1 (one continuous cosine) not yet read. | S1 screening read against species_s0, then a confirmation pair |
| 2.3 | Can adaptive learning-rate reduction improve generalization? | Inconclusive | T5 against T0, recordist-balanced error +0.137 °C (range -0.25 to +0.51) at the final pass; pooled -0.11 (range -0.21 to +0.07); with simulated early stopping it ties T0 (3.257 against 3.264 °C) (`screen_T5.json`, `select_T5.json`). Seed 1, temperature only. | A faster-reacting variant (listed as open in the README, not run); S2 for species if its trigger fires |
| 2.4 | Should different CNN layers have different learning rates? | Open | Fixed at ResNet 1e-4, the rest 1e-3 (`run.json` settings); never varied. | A run changing the ratio, against the current recipe |
| 2.5 | How does the learning rate affect the optimal number of training passes? | Inconclusive | One run: T5 held the rate at its peak, had the best single pass so far (3.11 °C at pass 3 of the last stage), then drifted to 3.40 °C (`experiments/train_method/README.md`). One adaptive run does not establish the relation. | Several learning rates, each with per-pass reads, under the same stopping rule |
| 2.6 | Can longer training at lower learning rates improve accuracy without increasing overfitting? | Open | v3_s0's stage 3 recovered 3.54 to 3.38 °C as the cosine rate fell (PLAN.md replay, a val read). No longer low-rate run. | The 24-pass S1 or S2 conditional, if its trigger fires |

## 3. Training objectives and sequence

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 3.1 | Does the temperature network benefit from learning species recognition before temperature prediction? | Open | Order untested. Naming as a helper task: a temperature-only network was worse, pooled +0.23 °C (range +0.09 to +0.64), but the primary recordist-balanced error +0.35 (range -0.02 to +0.78) spans zero (`experiments/split_networks/README.md`). One seed each. | T4 (joint from the start) against T0 |
| 3.2 | Is the intermediate known-species temperature training stage necessary? | Inconclusive | T1 (stage 2 dropped) against T0: +0.007 °C (range -0.40 to +0.41) recordist-balanced (`screen_T1.json`). A tie does not show stage 2 is unnecessary or harmless. | A confirmation pair, or more seeds of T1 against T0 |
| 3.3 | Would joint training from initialization produce better results? | Open | T4 queued. | T4 screening read against T0 |
| 3.4 | What is the optimal balance between species loss and temperature loss? | Open | Description: in v3_s0's shared layers the temperature gradient is 2.4 to 6.4 times the naming gradient (`experiments/diagnostics/README.md`); the reweighting rule did not fire (gradients uninformative). T3 (temperature loss at half weight) queued. | T3 screening read against T0 |
| 3.5 | Why does temperature training negatively affect species recognition, while species training appears to benefit temperature prediction? | Preliminary | The naming cost is large: naming_s0 minus v3_s0 +10.6 points top-1 (range +4.8 to +12.4), +11.3 species-balanced (+4.3 to +15.7), pre-set 2-point rule met. The temperature benefit is smaller (row 3.1). Why is not identified: gradients uninformative at end-state weights; the draw switch and learning-rate restart alone do not cause the drop (naming_s0 rose through them, a one-seed val curve); better species predictions from outside made v3's temperature worse (+0.31 °C, range +0.01 to +0.67). | Gradients or probes on mid-training weights; T3 and T4 reads |
| 3.6 | Should the two networks use different training methodologies entirely? | Preliminary | They already differ in objective: the species network is naming-only (row 3.5), the temperature network joint. Whether schedules or sampling should also differ is untested (S1 and S3 for species, T runs for temperature). | S and T arms each confirmed on their own network |

## 4. Species sampling and alpha optimization

Per-species results (`experiments/per_species/naming/`, description unless marked): species_s0 names 99.9% of a
train subsample and no species falls under 90%, so every val error is in a species it fits on train. Its errors are
overfitting or failed transfer to new recordists, not underfitting. The weakest species with enough val data:
Acheta domesticus 12.5% (8 recordings, 2 recordists), Chorthippus brunneus 42.9% (7, 6), Eugryllodes pipiens 50%
(18, 2); Eugryllodes escalerae is 0% on 28 recordings from one recordist.

Stage 1 draws a species with probability proportional to its train recordings to the power 0.5 (alpha 0.5);
stages 2 and 3 draw recordings uniformly (`model/train_flagship.py`). That is the current recipe, not a tested
optimum.

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 4.1 | How do we determine the optimal alpha for our dataset? | Open | No alpha compared. | An alpha sweep with a rule fixed before it runs |
| 4.2 | Is our current alpha of 0.5 the best compromise between learning common and rare species? | Open | Used in stage 1 only; never compared with another value. | The sweep in 4.3 |
| 4.3 | Would testing alpha values of 0, 0.25, 0.5, 0.75 and 1 reveal a better sampling distribution? | Open | Not run. | The sweep, read on species-balanced top-1 |
| 4.4 | How much does repeatedly training on recordings of rare species improve recognition versus encourage memorization? | Open | Not measured. Per-species train-against-val gaps are part of the per-species analysis. | Per-species train and val accuracy by species size; an alpha sweep |
| 4.5 | Should alpha remain constant throughout training or change as the model learns? | Open | The current recipe already changes it (0.5 in stage 1, uniform after). S3 (0.5 throughout) queued. | S3 screening read against species_s0 |
| 4.6 | Should species that the model struggles to recognize receive more training opportunities? | Open | Not run. | A run weighting draws by per-species error, fixed before it runs |
| 4.7 | Should the species and temperature networks use different sampling strategies? | Open | Not compared. | S3 for species and a matched temperature sampling run |
| 4.8 | Can we balance training based on data diversity rather than simply recording count? | Open | Recordist-balanced sampling not run this round (mechanism only, PLAN.md). The one run with recordist draws also changed dropout and weight decay (+0.29 °C pooled, range +0.08 to +0.51, `notes/THERMAL_TWINS_RESULTS.md`), so it does not isolate draws. | A run changing only the draws to recordist- or outing-balanced |

## 5. Recordist diversity and data quality

Per-species results (`experiments/per_species/naming/`): for naming_s0, recordist-balanced val top-1 is higher
for species with 100+ train recordings than with under 20: +38.7 points (range +11.0 to +66.1), same without
Poveda (+40.6) and on ECO-train (+39.4, range +21.7 to +56.9). This is the one naming finding; species_s0 shows the
same (+47.0, no second population). The recordist-count contrast is description only (end bins hold one species,
or the range spans zero), and the two counts move together, so recordings against recordists is not separated.

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 5.1 | Is the number of independent recordists more important than the total number of recordings? | Preliminary | v3_s0's val naming rises with train recordists per species: 26% with 1, 66% with 5 to 7 (`notes/v3_val_naming_by_species.csv`). In the per-species analysis the recording-count contrast is a finding for naming_s0 and the recordist-count contrast is description only; the two counts move together, so which matters more is not separated. | The per-species analysis with both counts; a run varying one count at fixed other |
| 5.2 | How should we balance a species with hundreds of recordings from two recordists against one with fewer recordings from many recordists? | Open | Not tested. | Sampling runs from area 4 read per species |
| 5.3 | Would hierarchical sampling improve generalization? (species -> recordist -> recording -> audio segment) | Open | Not run (see 4.8). | A hierarchical-draws run against the current recipe |
| 5.4 | How can we prevent oversampling recordings from underrepresented recordists? | Open | Mechanism only: under recordist-balanced draws on v3 data a small recordist's recording would be drawn about 12.5 times per pass against 1.76 on average (PLAN.md). | A capped or tempered recordist-draw run |
| 5.5 | Can data augmentation compensate for limited recording diversity, and to what extent? | Open | Augmentation (time shift, gain, frequency masks, ultrasound cut-offs, rhythm off) is always on and never ablated. Synthetic warming is a different question (row 7.4). | An augmentation ablation, read per recordist |
| 5.6 | How much additional independent data do we need to meaningfully improve accuracy? | Open | No dose-response. One data step each: ECO fine-tune of v3, ECO-test naming +9.2 points against a matched control (+7.3 to +12.5), fold-1 val +1.5 (-1.3 to +6.0), temperature unchanged (`experiments/eco_finetune/ECO_FINETUNE_RESULTS.md`); species_s0 against naming_s0 +5.2 points (+2.2 to +7.8), with more steps and a combined prior bundled in. 54.7% to 65.2% was separating the networks, not data. | Runs on nested fractions of the train recordists |

## 6. Generalization and supported species

Per-species results (`experiments/per_species/`): 43 of 91 val species have 5+ val recordings and 48 have a
single val recordist, so most per-species numbers are rough. species_s0's errors: 18.7% stay in the true genus,
71.9% in the true family (recordist-balanced top-1 70.5 by species, 76.4 by genus, 87.3 by family). Most repeated
confusions come from one recordist (Eugryllodes escalerae named E. pipiens, Gryllus bimaculatus or G. campestris).
Calibration: species_s0 is underconfident below 0.7 confidence by 8 to 14 points; on its most confident half,
recordist-balanced top-1 is 90.9%.

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 6.1 | How accurately can our model recognize known species from completely unfamiliar recordings? | Preliminary | species_s0 on recordist-disjoint val: top-1 70.4% (62.6 to 78.4), species-balanced 60.7% (52.2 to 69.4), recordist-balanced 70.5% (61.0 to 80.1) (`experiments/species_specialist/scores.json`). Val has guided choices, so this is development data. | One read of the locked test set with the final networks |
| 6.2 | How does performance vary across common and rare species? | Preliminary | Species-balanced top-1 sits about 10 points under pooled for every network (60.7 against 70.4 for species_s0); the ECO fine-tune gained most on species-balanced (+4.8, range +0.7 to +8.6). One seed. | The per-species analysis |
| 6.3 | How does performance vary across species with different levels of recording diversity? | Preliminary | v3_s0: 26% top-1 for species with 1 train recordist, 66% with 5 to 7 (`notes/v3_val_naming_by_species.csv`). Description, one network. | The per-species analysis, replicated on a second population |
| 6.4 | Can the model learn transferable acoustic characteristics that apply to closely related, unseen species? | Open | Every val species is in training; leaving species out needs training. | A leave-species-out run, read at genus and family level |
| 6.5 | Should the model reject unfamiliar insects instead of forcing a prediction among known species? | Open | Top-choice calibration error on known species is 0.051 to 0.063 (`experiments/split_networks/README.md`, `experiments/species_specialist/README.md`); good calibration on known species does not show reliable rejection of unknown ones. No unknown-species test exists. | Rejection read on species held out of training |
| 6.6 | Should temperature prediction only be supported for species with demonstrated temperature-dependent acoustic characteristics? | Preliminary | Train-only cross-validation: 18 of 87 species gain over 0.5 °C over their species average, mostly crickets and a few katydids; grasshoppers gain nothing (`notes/SONG_FEATURES_REPORT.md`). v3_s0's within-species slope on val: crickets 0.40, grasshoppers -0.06 (`notes/THERMAL_TWINS_RESULTS.md`). | Per-species temperature reads on val from two seeds (per-species analysis), then a support rule fixed before the locked test |
| 6.7 | What minimum amount of data is necessary before we can reliably support a species? | Open | Description only: in train cross-validation the gain over the species average does not grow steadily with recordings (`notes/SONG_FEATURES_REPORT.md`). | The per-species analysis; a support rule tested on held-out data |

## 7. Temperature prediction

Per-species results (`experiments/per_species/temperature/`, description unless marked): v3_s0's predictions
follow the named species' train mean only loosely (r squared 0.23; 0.47 with the true species fed in). Of 30
species with a range, v3_s0 beats the species-average baseline in 7 and loses in 1; the sign agrees with the
second seed in 27 of 30. 19 species are eligible for their own slope; the sign agrees across both seeds in all
19, and 3 have a range above zero (clearest: Oecanthus pellucens, +0.68 and +0.66). Error against train coverage:
recordings outside their species' train 10th to 90th percentile are better than baseline by 2.38 °C more than
those inside (a finding by the rule), but about three quarters of that also appears for predictions shuffled
inside species, and the excess over the shuffle (-0.67, range -1.53 to +0.19) spans zero.

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 7.1 | Why has additional data improved species recognition but not temperature prediction? | Inconclusive | ECO data left temperature unchanged: eco minus control pooled +0.01 °C (range -0.19 to +0.11). Candidate reasons, untested: 721 of 744 ECO-train air temperatures come from one recordist (`experiments/diagnostics/README.md`), and naming is not what limits temperature (row 7.3). | A run adding temperature labels from many new recordists |
| 7.2 | Is our temperature accuracy limited by data quality, acoustic representations, architecture or training methodology? | Open | No factor isolated. Pieces: true species fed in moves pooled error by only 0.17 °C (range includes zero); 25 song measures add under 0.1 °C over pulse rate in train cross-validation; removing doubtful labels did not help; v3 beat v1 by 0.61 °C recordist-balanced (range excludes zero). Unsuccessful experiments do not show a limit of the data. | Training-method results (T arms); a data-quantity curve; better-labelled recordings |
| 7.3 | Why does providing the correct species improve temperature predictions only slightly? | Preliminary | True species into v3_s0: pooled 3.38 to 3.22 °C (range includes zero), recordist-balanced 3.06 to 3.18. The within-species slope stays weak (0.23, 0.25 with true species), so reading within a species is the bottleneck. v3's reader is tuned to its own sharper probabilities (entropy 2.31 against naming_s0's 2.86, `experiments/diagnostics/README.md`). One seed. | The same read on T0; a reader trained with the probabilities it will receive |
| 7.4 | How can we prevent the model from relying excessively on average temperatures associated with each species? | Inconclusive | Slope 0.23 means predictions are pulled to species means. Warming twins taught a response to sped-up copies (0.73) but no real-recording gain: slope +0.001 (range -0.07 to +0.05) (`notes/THERMAL_TWINS_RESULTS.md`). Species templates not run. | A method that raises the within-species slope on real recordings with a range excluding zero |
| 7.5 | Can we better balance recordings across temperature ranges within each species? | Open | Not tested. | A temperature-balanced draw run |
| 7.6 | Can we learn more accurate temperature relationships by emphasizing recordings with reliable temperature measurements? | Preliminary | Train cross-validation only: dropping flagged recordings and two recordists whose labels show no link to song gave the same or worse error (Odé 4.50 to 5.24 °C), because coverage was lost (`notes/SONG_FEATURES_REPORT.md`). Weighting, rather than dropping, untested. | A network run weighting reliable labels, read on val |
| 7.7 | Which species possess sufficient acoustic temperature information to achieve our target accuracy? | Preliminary | None shown under 2 °C. Closest: crickets from one careful recordist, 3.04 °C (median 2.3) from pulse rate with the species known, train cross-validation (`notes/SONG_FEATURES_REPORT.md`). | Per-species temperature reads on val from two seeds |

## 8. Evaluation and experimental methodology

| id | Question | Status | Evidence | What would change the status |
|---|---|---|---|---|
| 8.1 | Should species-balanced accuracy remain our primary classification metric? | Method | Species-balanced top-1 is the species network's primary metric, pooled and recordist-balanced reported beside it (PLAN.md). It is noisy: 22 val species have one recording, each worth about 1.1 points. | A metric that tracks performance on new recordists better, shown on held-out data |
| 8.2 | How do we ensure improvements are consistent across recordists rather than concentrated within one population? | Method | Recordist-disjoint val, recordist-bootstrap ranges, recordist-balanced metrics, half-B reads. One recordist (Poveda) holds 460 of 856 val rows, so pooled numbers lean on her (PLAN.md). | Reads without Poveda in the per-species analysis |
| 8.3 | How much of an observed improvement comes from better training rather than random initialization? | Preliminary | Two seed gaps: 0.21 °C (range -0.13 to +0.59) and 2.9 points (range -3.4 to +6.5) (`seed_gap_temp.json`); a 4.6-point stage-1 gap between identical settings. Two observations, not a distribution. | More seeds of one recipe; the species confirmation pair |
| 8.4 | How many independent training runs are necessary to establish a convincing improvement? | Open | No seed count established; "4 seeds per arm" is unverified. PLAN.md estimates, from a preliminary run-pair spread of about 2.5 points, that one fresh pair detects a real 3-point gain about half the time. | A power estimate from a measured seed distribution |
| 8.5 | How can we optimize hyperparameters efficiently within our available compute? | Method | One screening run per candidate at a matched seed, an entry bar of half the threshold, then a fresh confirmation pair; per-pass saves let selection be replayed on CPU (PLAN.md). Grid, random, Bayesian and successive-halving search not used. | A cheaper procedure shown to pick the same winners |
| 8.6 | How do we prevent repeated experimentation from overfitting our validation set? | Method | Rules fixed before each read; screening runs only earn entry, adoption needs a fresh pair; the locked fold-1 test and ECO-test are untouched. Fold-1 val itself is now development data and has guided choices (PLAN.md says so). | One read of the locked test set at the end |
| 8.7 | How do we determine whether we have genuinely reached the limitations of our dataset? | Open | Not tested. Unsuccessful experiments do not show a dataset limit. | A learning curve over nested fractions of train recordists; a label-noise estimate from repeat measurements |
