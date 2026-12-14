# Research questions: status and evidence

Each question has a status, its evidence and what would change the status. Numbers are fold-1 val (validation: 794
recordings, 91 species, 59 recordists, none in training) unless stated, ranges are 95% recordist-bootstrap intervals,
and the locked test set and ECO-test have guided no choice. Dev is the second development set, the held-out
iNaturalist observers. Current networks: NZ4 for naming (the average of xd_NZ0 to xd_NZ3, notes/DECISIONS.md R19),
TW23 for temperature (R20). Read every difference against the seed gaps in notes/DECISIONS.md E3 (temperature
0.21 °C, range -0.13 to +0.59, `experiments/train_method/seed_gap_temp.json`; naming
`experiments/expand_data/seed_gap_naming.json`). Settled questions (Untested or Method: Q2.1, Q2.6, Q2.7, Q8.1, Q8.2,
Q8.5, Q8.6) are one line each in experiments/README.md.

| Status | Meaning (use the lowest that fits) |
|---|---|
| Resolved | the run meets a rule set before it, the range excludes zero, and the effect exceeds the seed gap (none yet) |
| Preliminary | a direction seen with one seed, an effect inside the seed gap, or a val result that also guided choices |
| Inconclusive | run, but the range spans zero, the gain is under the seed gap, or the rule gives no verdict; no evidence shows the method worse |
| Open | not run and not yet planned |

A method that does not help shows a limit of that method under those conditions, not of the data.

Networks named below: v3_s0 does both jobs, the temperature network before TW23 (R20); naming_s0 is v3_s0's data and
recipe with the temperature loss off; species_s0 adds ECOSoundSet train; xd_N1 and xd_N1b add the expanded data
(seeds 0 and 1); C1 is species_s0's recipe at seed 1; T0 to T5 are temperature recipe runs at seed 1 (T0 the current
recipe); S1 and S3 are species recipe runs at seed 0.

## Open questions

| Q | Question | What would answer it | Evidence so far |
|---|---|---|---|
| Q1.3 | Should the two networks train for different lengths? | each length in its own matched run | naming_s0 plateaus by stage 3 pass 2; T1 (14 passes) and T4 (8) change the stages as well as the length (Q3.2, Q3.3) |
| Q1.5 | What tells convergence from noise in val? | per-pass spread across seeds of one recipe | same-computation stage-1 gaps of 2.1, 2.7, 1.0 and 0.3 points a pass; S1's 3-pass mean rises 1.4 points while its last three passes score 71.5% |
| Q2.4 | Should layers have different learning rates? | a run changing the ratio | fixed at 1e-4 for the ResNet and 1e-3 for the rest |
| Q4.1 | What rule picks alpha? | a sweep with a rule fixed before it | two schedules only (Q4.5) |
| Q4.2 | Is alpha 0.5 the best compromise? | the sweep of Q4.3 | no run compares 0.5 with another value |
| Q4.3 | Would alpha 0, 0.25, 0.5, 0.75 or 1 do better? | the sweep, on species-balanced top-1 | not run |
| Q4.4 | Does repeating rare-species recordings help or memorise? | per-species train and val top-1 by species size | stage 1 draws one recording up to 14.0 times a pass (1.7 uniform, 88.5 species-uniform; experiments/diversity/README.md) |
| Q4.6 | Should hard species get more draws? | a run weighting draws by per-species error | not run |
| Q4.7 | Should the networks sample differently? | a matched sampling run on each network | sampling screened on the species network only; temperature-bin draws on fold-1 train are arithmetic only (Q7.5) |
| Q4.8 | Can draws balance diversity rather than count? | tempered species-then-recordist draws (species n^0.5, recordist m^0.5) against the current recipe | draw arithmetic only (Q5.3); the one recordist-draw run also changes regularisation (+0.29 °C pooled, +0.08 to +0.51; experiments/warming_twins/README.md) |
| Q5.2 | Many recordings from two recordists against fewer from many? | the tempered hierarchical run and the sampling runs of section 4, scored per species | tempered draws raise the median effective recordists from 2.75 to 4.65 at the same maximum of 14.0 |
| Q5.3 | Would hierarchical sampling help? | a tempered species-then-recordist run | recordist-uniform draws reach 6.00 effective recordists but repeat a recording 49.1 times a pass; the tempered version keeps 14.0 and shows 71.7% of recordings (experiments/diversity/README.md); not in the expanded-data runs (notes/DECISIONS.md R8) |
| Q5.4 | What prevents oversampling of small recordists? | a capped or tempered recordist-draw run | the recordist mode repeats a recording up to 42.0 times a pass; tempering inside a species keeps 14.0 (experiments/diversity/README.md) |
| Q5.5 | Can augmentation make up for low diversity? | an ablation; the noise-mixing arms xd_NZ0 to xd_NZ3 | noise mixing wins four seed pairs, mean of seeds 1 to 3 +3.4 species-balanced (+0.2 to +5.4; R19); 98% of song windows still pass the song rule at 5 dB signal-to-noise; the noise probe passes (experiments/diversity/README.md; D9) |
| Q5.6 | How much more data does training need? | runs on nested fractions of train recordists | one step each: ECO fine-tune +9.2 on ECO-test (+7.3 to +12.5; experiments/eco_finetune/README.md); expanded data d +4.3 over three seed pairs (R12, experiments/expand_data/README.md); species_s0 against naming_s0 +5.2 (+2.2 to +7.8) with more steps bundled in; museum thermometer labels worse (+0.44 °C, +0.12 to +0.78; D39); across species, recording count at fixed recordists in Q5.1 (experiments/diversity/README.md); the 54.7 to 65.2% step comes from splitting the networks (N1) |
| Q6.4 | Does the network transfer to related unseen species? | a leave-species-out run, scored by genus and family | every val species is in training |
| Q6.5 | Should the networks reject unfamiliar insects? | a rejection test on species held out of training | calibration error 0.051 to 0.063 on known species; no unknown-species test; 16 xeno-canto and 73 iNaturalist species outside the 203 pass a 20-recording bar (experiments/sourcing/README.md) |
| Q6.7 | How much data does a supported species need? | a support rule tested on held-out data | the gain over the species average does not grow steadily with recordings (experiments/song_features/README.md) |
| Q7.2 | What limits temperature accuracy? | label cleaning, tempered temperature draws, new thermometer recordists, a data curve | no factor isolated (Q7.3, Q7.5, Q7.6); temperature training has 26 recordists, five holding 96.9%; v3 beats v1 by 0.61 °C recordist-balanced; the seed gap (0.21 °C) exceeds the margin over the species mean at seed 1 (0.15 °C) (experiments/temp_labels/README.md, experiments/song_features/README.md) |
| Q7.5 | Can temperature ranges be balanced within a species? | a tempered temperature-balanced run at the same seed | tempered draws keep 84% of the effective sample at 9.5 draws a pass; 115 val recordings fall in bins with no train recording of their species (experiments/temp_labels/README.md) |
| Q7.6 | Should reliable labels count more? | a run dropping non-measurements and down-weighting lamp-heated labels | tiers on fold-1 train: 6,232 no caveat, 916 unusual condition, 396 not the insect's temperature, 50 not a measurement (experiments/temp_labels/README.md, experiments/song_features/README.md; D8) |
| Q7.8 | Would a reader trained on the naming network's probabilities beat v3_s0? | that reader, fixed before it runs | only swaps tested: naming_s0's makes it worse (+0.31 °C, +0.01 to +0.67), xd_N1's +0.075 (experiments/temp_posterior) |
| Q8.4 | How many runs establish a gain? | a power estimate from a measured seed distribution | rates of the dev-set rule in notes/DECISIONS.md R14; what fold-1 val can show in experiments/naming_checks/evidence.md, section 5 |
| Q8.7 | What shows that training has reached the data's limits? | a learning curve over nested fractions of train recordists; a label-noise estimate | not tested |

## 1. Training duration and convergence

Six recipe candidates (T1, T3, T4, T5 against T0; S1, S3 against species_s0) all miss the entry bar of 1 point
species-balanced or 0.05 °C, with every range including zero (experiments/train_method/README.md).

### Q1.1. What determines the optimal number of training passes for each CNN?

- **Status:** Inconclusive
- Cross-fitted stopping (200 recordist splits, `model/select_pass.py`) against the final pass: 2 of 5 temperature
  runs gain (T5 +0.144, T3 +0.236 °C; T0 -0.060, T1 -0.067, T4 -0.027; mean +0.045), species S1 +1.5 and S3 -1.2
  points. The results miss the pre-set rule (a mean of at least 0.05 °C, or 1 point), and the runs keep final-pass
  weights. One seed per run, no ranges (experiments/train_method/README.md). naming_s0's val top-1 stays within 3
  points of its final 65.5% from stage 3 pass 2 on (experiments/diagnostics/README.md).
- **Would change it:** the same cross-fit over several seeds of one recipe per network.

### Q1.2. At what point does additional training lead to memorisation rather than improved generalisation?

- **Status:** Preliminary
- The evidence measures overfitting, not memorisation: v3_s0 train error 0.89 °C against 3.38 on val; naming_s0 train
  top-1 99.7% against 65.5%; v3_s0's val error rises through stage 2 (3.39 to 3.62 °C) and recovers to 3.38 in stage
  3 (notes/METHOD.md, experiments/diagnostics/README.md).
- Runs that hold a high rate or weight temperature less peak early and drift: T5 3.11 °C at pass 3, 3.40 at the end;
  T3 3.09, then 3.48; T4 3.24 at pass 3 of 8, then 3.37. One seed each.
- **Would change it:** train and val curves across seeds; a probe aimed at stored recordings.

### Q1.4. Is adaptive early stopping more effective than a predetermined training duration on this dataset?

- **Status:** Inconclusive
- Simulated stopping gains in 2 of 5 temperature runs (T5 +0.144 °C, better in 82% of splits; T3 +0.236, 96%) and 1
  of 2 species runs (S1 +1.5 points, S3 -1.2; mean +0.15). With stopping, T5 (3.257 °C) and T3 (3.242) only tie T0's
  final pass (3.264). One seed per run; the other runs are in Q1.1 (experiments/train_method/README.md).
- **Would change it:** the comparison over several seeds of one recipe; a run that stops live.

### Q1.6. Which weights should a run keep: the best-performing checkpoint, the final checkpoint, or averaged weights?

- **Status:** Inconclusive
- All runs keep EMA weights (0.999) at the final pass. Averaging the predictions of a run's last 4 passes: T0
  -0.016 °C (range -0.071 to +0.035), S1 +0.4 and S3 -1.0 points (experiments/ensembles/README.md).
- No network of record uses averaged weights of the expanded runs' last passes
  (experiments/naming_checks/evidence.md, section 2). No run compares EMA against raw weights.
- **Would change it:** an EMA against raw comparison; more seeds.

## 2. Learning rate and optimisation

### Q2.2. Is a continuous learning-rate decay better than the current stage-based restarts?

- **Status:** Inconclusive
- S1 (one continuous cosine) minus species_s0: species-balanced -1.3 points (range -3.4 to +3.7), pooled +0.3 (-3.0
  to +2.1), recordist-balanced +1.4 (-6.2 to +8.7) (experiments/train_method/README.md).
- S1 dips mid-run instead (half-A recordist-balanced 72.6% at pass 6, 64.7% at pass 10) and recovers as the rate
  falls. One seed; not run for temperature.
- **Would change it:** more seeds of S1; the same comparison on the temperature network.

### Q2.3. Can adaptive learning-rate reduction improve generalisation?

- **Status:** Inconclusive
- T5 (reduce-on-plateau in the joint stage) minus T0: +0.137 °C recordist-balanced (range -0.25 to +0.51); minus T1,
  the same recipe with a cosine, +0.130 (-0.24 to +0.46); pooled -0.11 (-0.21 to +0.07). With simulated stopping it
  ties T0 (3.257 against 3.264).
- Seed 1, temperature only. For naming, S1's curve triggers S2, which has not run.
- **Would change it:** S2; a faster-reacting variant; more seeds of T5.

### Q2.5. How does the learning rate affect the optimal number of training passes?

- **Status:** Inconclusive
- One run: T5 holds its rate at the peak, reaches 3.11 °C at pass 3 of the last stage and drifts to 3.40. No run
  tries the higher-rate variant (experiments/README.md, Q2.1).
- **Would change it:** several learning rates with per-pass results under one stopping rule.

## 3. Training objectives and sequence

### Q3.1. Does the temperature network benefit from learning species recognition before temperature prediction?

- **Status:** Inconclusive
- T4 (joint from the start, 8 passes) minus T0: +0.106 °C recordist-balanced (range -0.30 to +0.48), pooled +0.11
  (-0.46 to +0.31). T4 also shortens training, so the run does not isolate order. It names 6.7 points worse (-10.6 to
  +0.7); fed the true species it scores 0.24 °C better than T0 (-0.63 to +0.15), a weighting effect (Q7.3).
- A temperature-only network is worse pooled, +0.23 °C (+0.09 to +0.64), but recordist-balanced +0.35 (-0.02 to
  +0.78) spans zero (experiments/split_networks/README.md).
- **Would change it:** more seeds of T4; a joint-from-start run of T0's length.

### Q3.2. Is the intermediate known-species temperature training stage necessary?

- **Status:** Inconclusive
- T1 (stage 2 dropped) minus T0: +0.007 °C recordist-balanced (range -0.40 to +0.41).
- With the true species fed in, T1 minus T0 is -0.309 °C (-0.65 to -0.009), pooled +0.122 (-0.195 to +0.205), slope
  +0.008 (-0.027 to +0.126). T1's 3.155 °C is level with v3_s0's 3.18, and T0's is 0.29 °C worse than v3_s0's (+0.02
  to +0.58), so this mostly reflects T0 (experiments/temp_labels/README.md).
- **Would change it:** more seeds of T1.

### Q3.3. Would joint training from initialisation produce better results?

- **Status:** Inconclusive
- T4 minus T0: +0.106 °C recordist-balanced (range -0.30 to +0.48), species-balanced top-1 -6.7 points (-10.6 to
  +0.7). One seed, and 8 joint passes against T0's 18 in three stages. The true-species description is in Q3.1.
- **Would change it:** more seeds; a joint-from-start run of matched length.

### Q3.4. What is the optimal balance between species loss and temperature loss?

- **Status:** Inconclusive
- T3 (temperature loss at half weight) minus T0: +0.214 °C recordist-balanced (range -0.05 to +0.50), pooled -0.13
  (-0.23 to +0.25), slope unchanged at 0.19. With simulated stopping T3 (3.242) ties T0 (3.264).
- Halving the temperature loss raises the joint network's species-balanced top-1 by 4.1 points (+0.5 to +7.4), one
  seed. In v3_s0's shared layers the temperature gradient is 2.4 to 6.4 times the naming gradient
  (experiments/diagnostics/README.md).
- **Would change it:** more seeds of T3; other weights fixed before they run.

### Q3.5. Why does temperature training negatively affect species recognition, while species training appears to benefit temperature prediction?

- **Status:** Preliminary
- The naming cost is large: naming_s0 minus v3_s0 +10.6 points top-1 (+4.8 to +12.4), +11.3 species-balanced (+4.3
  to +15.7), pre-set 2-point rule met. The temperature benefit is smaller (Q3.1).
- No run identifies the cause: gradients are uninformative at end-state weights, and the draw switch and rate restart
  alone do not cause the drop. Halving the temperature loss raises naming by 4.1 points (Q3.4); naming_s0's
  probabilities in v3's reader make it worse (+0.31 °C, +0.01 to +0.67).
- **Would change it:** gradients or probes on the saved per-pass weights of the T runs; more seeds of T3 and T4.

### Q3.6. Should the two networks use different training methodologies entirely?

- **Status:** Preliminary
- They already differ in objective (naming-only against joint). Each network has its own screen of schedules and
  sampling (S1, S3; T1, T5, T4, T3); none reaches the entry bar and every range includes zero
  (experiments/train_method/README.md).
- **Would change it:** a variant confirmed on one network and then tested on the other.

## 4. Species sampling and alpha optimisation

Stage 1 draws a species in proportion to its train recordings to the power 0.5 (alpha 0.5); stages 2 and 3 draw
recordings uniformly (`model/train_flagship.py`). species_s0 names 99.9% of a train subsample, so every val error is
a transfer failure, not underfitting (experiments/per_species/naming/).

### Q4.5. Should alpha remain constant throughout training or change as the model learns?

- **Status:** Inconclusive
- S3 (alpha 0.5 every pass) against its parent S1 (0.5 for 4 passes, uniform after): -0.5 points species-balanced
  top-1 (58.9 against 59.4, no paired range). S3 minus species_s0: -1.8 (-3.2 to +1.7), pooled +0.4 (-3.9 to +1.9).
- Its curve peaks at 62.1% at pass 9 and drifts to 58.9%. One seed; no run tries an adaptive alpha.
- **Would change it:** more seeds of S3; an adaptive-alpha run fixed before it runs.

## 5. Recordist diversity and data quality

Diversity is a species' effective number of train recordists (inverse Simpson index); over the 91 val species the
median is 2.75 on fold-1 train plus ECO-train and 1.98 on fold-1 train alone (experiments/diversity/README.md).

### Q5.1. Is the number of independent recordists more important than the total number of recordings?

- **Status:** Inconclusive
- Stratified val comparison with rules fixed before it, species_s0 recordist-balanced: more effective recordists at
  fixed recordings +13.4 points (-1.4 to +31.9); more recordings at fixed effective recordists +15.7 (-0.5 to +32.7).
  Both include zero, so neither ranks above the other.
- Logistic model: +0.29 log-odds per doubling of recordings at fixed effective recordists (+0.06 to +0.75), marginal
  (without Poveda -0.02 to +0.84); effective recordists +0.05 (-0.34 to +0.67) by recording, +0.76 (-0.04 to +1.76)
  by recordist (experiments/diversity/README.md).
- For naming_s0, species with 100+ train recordings beat those under 20 by +38.7 points (+11.0 to +66.1; on
  ECO-train +39.4, +21.7 to +56.9), with recordings and recordists moving together (experiments/per_species/naming/;
  v3_s0 by train recordists in Q6.3).
- **Would change it:** a run varying one count with the other fixed; a larger recordist-disjoint val.

### Q5.7. Is the low share of 44.1 and 48 kHz recordings in train (15.5%, against 71.0% of val) a mismatch between train and val that costs accuracy?

- **Status:** Inconclusive
- species_s0, above 48 kHz minus 44.1 or 48 kHz: +3.8 points recordist-balanced (-14.4 to +21.8), within species
  -5.7 (-21.2 to +19.4); v3_s0 temperature +0.29 °C (-0.77 to +1.32); naming_s0 -14.5 (-33.3 to +4.1)
  (experiments/cheap_reads/README.md, experiments/diversity/README.md). Every range spans zero.
- Recordist confounds rate (Poveda is 79% of val's low-rate group). The expanded set moves the low-rate share of
  training to about 52%, and xd_N1's low-rate val recordings do not score lower
  (experiments/naming_checks/evidence.md, section 3).
- **Would change it:** a low-rate simulation run scored by rate group.

### Q5.8. How much more suitable audio exists for the class species, from which recordists, and under what licence?

- **Status:** Preliminary
- Survey before download (experiments/sourcing/README.md): 4,215 usable unused xeno-canto wav rows (771 by a
  recordist new to the species); 12,938 licensed iNaturalist sound records under 3,498 new names; 1,090 usable
  BioAcoustica wav recordings, 1,163 with a thermometer reading. Of the 79 species under 20 train recordings, 25 gain
  no new recordist.
- As built (experiments/expand_data/README.md): iNaturalist 14,536 files on disk, 5,218 removed, 9,578 selected from
  3,164 units, 4,454 train and 452 dev recordings used; BioAcoustica 981 tapes used, 767 with a thermometer label on
  106 species; the xeno-canto subset has 927 of 950 on-disk rows selected at the freeze.
- Thin classes do not reach E5's floor (experiments/sourcing/thin_class_survey.md), and sourcing stops under
  D41 (notes/DECISIONS.md D46).
- **Would change it:** a host that passes D41 with class-species recordings from new recordists.

## 6. Generalisation and supported species

43 of 91 val species have 5 or more val recordings and 48 have a single val recordist, so most per-species numbers
are rough (experiments/per_species/).

### Q6.1. How accurately can the model recognise known species from completely unfamiliar recordings?

- **Status:** Preliminary
- xd_N1 on recordist-disjoint val: top-1 73.2%, species-balanced 63.6%, recordist-balanced 78.8%, top-5 87.9% (D40);
  species_s0 70.4% (62.6 to 78.4), 60.7% (52.2 to 69.4), 70.5% (61.0 to 80.1)
  (experiments/species_specialist/scores.json).
- Val has guided choices, so this is development data. R12 and R13 adopt no average of networks
  (notes/DECISIONS.md; experiments/ensembles/README.md); R19 then adopts NZ4, the average of xd_NZ0 to xd_NZ3.
- **Would change it:** one evaluation on the locked test set with the final networks.

### Q6.2. How does performance vary across common and rare species?

- **Status:** Preliminary
- Species-balanced top-1 is about 10 points under pooled for every network (60.7 against 70.4 for species_s0, 63.6
  against 73.2 for xd_N1); the ECO fine-tune gains most on species-balanced (+4.8, +0.7 to +8.6).
- Removing the species prior costs species_s0 3.3 points pooled (-8.2 to -1.5) and 2.4 species-balanced (-4.6 to
  -0.4); between half and full strength there is no reliable effect (experiments/cheap_reads/README.md, R5).
- **Would change it:** the per-species analysis.

### Q6.3. How does performance vary across species with different levels of recording diversity?

- **Status:** Preliminary
- v3_s0: 26% top-1 for species with 1 train recordist, 66% with 5 to 7
  (experiments/dataset_feasibility/v3_val_naming_by_species.csv).
- By effective recordists (experiments/diversity/README.md): top minus bottom tertile +45.8 points for species_s0
  (+20.8 to +69.2; without Poveda +47.2; naming_s0 +26.7, +3.8 to +50.5), confounded with recording count; at fixed
  recordings +13.4 (-1.4 to +31.9) (Q5.1).
- **Would change it:** a second population; a contrast at fixed recording count that excludes zero.

### Q6.6. Should the temperature network support only species with demonstrated temperature-dependent acoustic characteristics?

- **Status:** Preliminary
- Train-only cross-validation with 25 hand-made song measures: 18 of 87 species gain over 0.5 °C over their species
  average, mostly crickets and a few katydids; grasshoppers gain nothing (experiments/song_features/README.md).
  v3_s0's within-species slope on val: crickets 0.40, grasshoppers -0.06 (experiments/warming_twins/README.md).
- In the 30 cricket classes v3_s0 scores 2.71 °C against the species-mean baseline's 2.82 (notes/DECISIONS.md N5).
- **Would change it:** per-species temperature results on val from two seeds, then a support rule fixed before the
  locked test.

### Q6.8. Would a different backbone, in particular an audio-pretrained one, generalise better than the ImageNet ResNet-18?

- **Status:** Inconclusive
- Frozen probes (experiments/pretrained_probe/README.md): on equal log-mel input PANNs Cnn14 and the
  ImageNet ResNet-18 tie (+0.3 pooled, -5.1 to +2.9). On the networks' own 0 to 22 kHz input frozen Cnn14 is worse
  (-9.7 pooled, -14.3 to -4.9), mostly from its 14 kHz input: on the 34 val species singing mainly above 14 kHz it
  names 5.3% against 33.5%.
- On native ECO-train audio 21.3% against 23.7% (-2.4, -5.3 to +1.7). Every frozen probe is 20 points or more under
  the fine-tuned networks. No run fine-tunes Cnn14; the networks keep the ResNet-18 (notes/DECISIONS.md N3).
- **Would change it:** a fine-tuned comparison on one input; an audio-pretrained model reaching 22 kHz whose training
  data excludes val and test.

## 7. Temperature prediction

Fold-1 train's temperature labels come from 26 recordists, five of whom hold 7,358 of the 7,594 recordings
(experiments/temp_labels/README.md). No average of v3-recipe temperature networks beats v3_s0
(experiments/ensembles/README.md); per-species results are in experiments/per_species/temperature/.

### Q7.1. Why has additional data improved species recognition but not temperature prediction?

- **Status:** Inconclusive
- The ECO fine-tune leaves temperature unchanged: pooled +0.01 °C (-0.19 to +0.11); ECO-train's 744 recordings with
  an air temperature are 721 from one recordist (experiments/diagnostics/README.md).
- The 767 BioAcoustica thermometer recordings on 106 species, from 6 new units of which two hold 763, make TB worse
  than its control: +0.44 °C (+0.12 to +0.78), rejected (notes/DECISIONS.md D39).
- Temperature training rests on 26 recordists, five holding 96.9% (experiments/temp_labels/README.md); the
  pre-download survey counts are in experiments/sourcing/README.md.
- **Would change it:** labels from more new recordists than two.

### Q7.3. Why does providing the correct species improve temperature predictions only slightly?

- **Status:** Preliminary
- True species into v3_s0: pooled 3.38 to 3.22 °C (range includes zero), recordist-balanced 3.06 to 3.18;
  within-species slope 0.23 (0.25 with the true species). v3's reader trains on its own sharper probabilities
  (entropy 2.31 against naming_s0's 2.86).
- T4 fed the true species beats T0 fed the true species by 0.24 °C (-0.63 to +0.15), a weighting effect: 29
  recordists favour T4 and 30 favour T0, and the error after removing each species' offset is 2.40 °C for both
  (experiments/temp_labels/README.md).
- Error by naming confidence (under 0.5 minus 0.5 or more: +0.92 °C for v3_s0, -0.05 to +1.97) vanishes against the
  species-mean baseline (-0.07, -0.91 to +0.85). Better naming networks' probabilities in v3_s0's reader do not help
  (experiments/temp_posterior, notes/DECISIONS.md N2).
- **Would change it:** a reader trained with the probabilities it will receive (Q7.8).

### Q7.4. What keeps the model from relying excessively on average temperatures associated with each species?

- **Status:** Inconclusive
- A slope of 0.23 means the network pulls predictions to species means. Warming twins teach a response to sped-up
  copies (0.73) but no real-recording gain: slope +0.001 (-0.07 to +0.05) (experiments/warming_twins/README.md).
- No recipe variant moves the slope beyond its range (T4 +0.04, -0.03 to +0.11; T3 +0.00, -0.05 to +0.03; T0 0.19).
  Evenly spread train temperatures do not give a steeper slope (-0.10, -0.44 to +0.31;
  experiments/temp_labels/README.md).
- **Would change it:** a method that raises the within-species slope on real recordings with a range excluding zero.

### Q7.7. Which species possess sufficient acoustic temperature information to reach the target accuracy?

- **Status:** Preliminary
- No method tried shows any species under 2 °C. Closest: crickets from one careful recordist, 3.04 °C (median 2.3)
  from a measured pulse rate with the species known, in train cross-validation (experiments/song_features/README.md).
  Oecanthus: v3_s0 2.12 °C (notes/DECISIONS.md N5).
- **Would change it:** per-species temperature results on val from two seeds.

## 8. Evaluation and experimental methodology

### Q8.3. How much of an observed improvement comes from better training rather than random initialisation?

- **Status:** Preliminary
- One seed pair per recipe (notes/DECISIONS.md E3): temperature 0.21 °C (range -0.13 to +0.59), naming -0.4 points
  species-balanced (range -4.2 to +6.0). The temperature margin over the species-mean baseline (3.41 °C) is 0.35 °C
  at seed 0 and 0.15 at seed 1, and recipe differences run from +0.007 to +0.214 °C, none clearly beyond the gap.
- Expanded data: three seed pairs give d +4.3 (+0.9 to +8.5; notes/DECISIONS.md R12). Earlier: 2.9 points from two
  joint networks (range -3.4 to +6.5) and a 4.6-point stage-1 gap between identical settings.
- **Would change it:** more seeds of one recipe for each network.
