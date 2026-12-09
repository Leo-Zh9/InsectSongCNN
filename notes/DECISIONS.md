# Design decisions and trade-offs

One entry per decision: what was chosen, what was given up, why, and what would reopen it. Read this before
re-arguing a choice. New entries go at the end of their section, dated. Evidence lives in the linked files; this
file only records the choice.

Goal: the most accurate networks on recordists they have never heard, using all suitable audio that can be found.

## Evaluation

**E1. Development is measured on fold-1 val; the test sets stay locked (standing).**
- Chosen: every comparison, checkpoint choice and design decision uses fold-1 val (794 scored recordings, 59
  recordists, none of them in train). The fold-1 test set and ECO-test are read once, at the end.
- Given up: a larger or cleaner development set. Val is more than half one recordist (Poveda, 443 recordings) and
  48 of its 91 species have a single recordist.
- Why: a test set that has guided decisions no longer measures accuracy on new recordists.
- Reopen if: a second recordist-disjoint development set becomes available from new data (see D2).
- 9 Dec: acted on for naming. D11 holds out iNaturalist observers as a second dev set, read under E5. Fold-1 val stays
  the main development measure.

**E2. Main measures: species-balanced top-1 for naming, recordist-balanced error for temperature (standing).**
- Given up: pooled measures as the headline. They are reported alongside, but they lean on Poveda.
- Why: the networks are for any species and any recordist, not for the most common ones.

**E3. A difference counts only with a recordist bootstrap range that excludes zero, the same sign without Poveda,
and the same sign in a second population or seed (9 Dec).**
- Given up: acting on single-seed point gains. Most results so far are therefore "description".
- Why: the gap between two seeds of the same recipe is about 0.21 °C for temperature and about 2.9 points for
  naming, which is larger than most effects tested.
- Reopen if: seed gaps are measured more tightly with more seeds.

**E4. Unsuccessful experiments are not read as limits of the data (9 Dec).**
- A method that did not help shows a limit of that method under those conditions. Docs state what was measured,
  with what method, on what population.

**E5. A data change has three outcomes: shown better, kept for coverage, or rejected (9 Dec).**
- Chosen: the rules are fixed before the runs (experiments/expand_data/PLAN.md). Final pass against final pass on fold-1
  val, paired recordist bootstrap, 2,000 draws. d is the mean of the two seed pairs' differences (new minus control),
  and its range comes from the paired bootstrap of that mean.
  - Shown better (E3 still defines it): for naming, d of +2.0 points or more in species-balanced top-1, the range
    excludes zero, both pairs are positive, and the sign is the same without Poveda. For temperature, d of -0.10 °C or
    lower in recordist-balanced error, with the same three conditions. The new network replaces the old.
  - Kept for coverage, naming: not shown better; d of -1.0 points or more and the range not wholly below zero; and on
    the iNaturalist dev set (D11, recordist-balanced top-1) the new network beats its control with a range excluding
    zero in each seed pair; and on the dev set's lossless files alone the mean of the two pairs is positive with a range
    excluding zero. Both dev conditions are read with species_s0's prior on both networks, so class counts alone cannot
    meet them.
  - Kept for coverage, temperature: not shown better; d of 0 °C or less and the range not wholly above zero. Temperature
    has no second dev set, so this rests on fold-1 val alone and on what was added (D17).
  - When kept: the expanded set becomes the training set of record and the seed-0 network the network of record,
    recorded in this file as "used, not shown better on xeno-canto val".
  - Rejected: anything else; or, on the first seed pair alone, a range wholly on the worse side. The old network stays
    and the audio stays on disk.
- Given up: the rule that a network becomes the one of record only on a shown gain on fold-1 val. Known error rates of
  "kept", estimated from a run-pair spread of 2.5 points for naming and the 0.21 °C seed gap for temperature: a naming
  network truly 2 points worse on fold-1 val is kept about 29% of the time if it also meets the dev conditions, and one
  3 points worse about 13%; a temperature network truly 0.10 °C worse is kept about 30% of the time, one 0.20 °C worse
  about 15%, and one with no real change about half the time.
- Why: fold-1 val is narrow (E1) and the seed gap is larger than most effects (E3), so a data change that widens
  coverage (more recordists, phone recordings, thermometer labels for more species) can be real and still not show
  there. The dev conditions ask for the gain on observers outside xeno-canto, on lossless files, and with the class
  counts held fixed, so a codec, source or class-count cue cannot meet them.
- The 2.5-point spread is a rough figure, close to E3's preliminary naming seed gap of about 2.9 points; the rates
  are restated once the seed-1 control gives a measured gap.
- Reopen if: more seeds tighten the spread these error rates rest on (E3); or a recordist-disjoint set with thermometer
  labels gives temperature a second dev set.

## Networks

**N1. Two networks: one names species, one predicts temperature (8 Dec).**
- Given up: one joint network, which is simpler to ship.
- Why: naming alone scored 65.2% against 54.7% for the joint network on the same data
  (experiments/split_networks). The temperature loss pulls hard on the shared layers
  (experiments/diagnostics), and halving it raised the joint network's naming by 4.1 points (T3, one seed).
- Reopen if: a shared backbone with separate heads is shown to match both.

**N2. Temperature is predicted through the species probabilities (standing).**
- T = species intercept + species slope applied to 16 shared readings. Given up: any path from the audio to
  temperature that bypasses the species.
- Why: species identity explains most of the temperature a song can tell; the readout stays interpretable.
- Known cost: a hedged species guess pulls the prediction toward the mean, and within-species slope is weak
  (0.19 to 0.23). Reopen if a reader trained on the species network's probabilities, or a direct path, beats it.

**N3. Backbone: the ImageNet ResNet-18 on our own 0 to 22 kHz input stays (9 Dec).**
- Chosen: keep the ImageNet ResNet-18 on our own 0 to 22 kHz input. PANNs Cnn14 (pretrained on AudioSet) is not
  fine-tuned, and fold-1 raw audio is not downloaded again for a native-audio backbone.
- Excluded on purpose: models pretrained on xeno-canto (BirdNET, Perch, BioLingual). Their pretraining saw our val
  and test recordings, so their val accuracy would not measure accuracy on new recordists.
- Given up: knowing whether a fine-tuned Cnn14 would beat the fine-tuned ResNet-18. That was not tested, and a
  frozen probe cannot show it either way.
- Why: both backbones were probed frozen, a linear classifier fitted on fold-1 train and scored on fold-1 val
  (experiments/pretrained_probe). On equal input (the log-mel Cnn14 takes) the two are not told apart: Cnn14 minus
  ResNet-18 is +0.3 points pooled top-1 (range -5.1 to +2.9), -2.6 species-balanced (range -7.4 to +0.7) and -7.0
  recordist-balanced (range -16.9 to +1.8). Cnn14's input stops at 14 kHz: against the ResNet-18 on our own input
  it is 9.7 points lower pooled (range -14.3 to -4.9) and 12.7 lower species-balanced (range -17.3 to -8.9), and
  on the 34 val species that sing mainly above 14 kHz it names 5.3% of recordings against 33.5%. With native audio
  on ECO-train it shows no advantage either: 21.3% against 23.7% pooled (difference -2.4, range -5.3 to +1.7).
  Using it natively on fold-1 would need audio that is not on disk (D1). AudioSet comes from YouTube and cannot be
  checked for copies of our recordings; any overlap would have favoured Cnn14.
- Reopen if: an audio-pretrained model appears whose input reaches 22 kHz or more and whose training data can be
  shown to exclude our val and test recordings; or, after the data expansion, the naming gap to new recordists is
  unchanged and a backbone change is the next untested lever.

## Training recipe

**R1. Both networks keep the current recipe: stages of 4, 4 and 10 passes, final-pass weights (9 Dec).**
- Six alternatives were screened (experiments/train_method): dropping the middle stage, an adaptive learning
  rate, joint training from the start, half-weight temperature loss, one continuous schedule, species-tempered
  draws throughout. None reached the entry bar. All ranges include zero, so they are inconclusive, not shown worse.
- Given up: the possible small gains inside those ranges.
- Reopen if: the data or backbone changes enough that the schedule should be re-tuned (it will be re-checked then).

**R2. No early stopping or checkpoint picking (9 Dec).**
- Cross-fitted gain was positive in 2 of 5 temperature runs and 1 of 2 species runs. Given up: 0.14 to 0.24 °C in
  the two runs that overfit late. Why: it cost the other runs, and a rule that helps only sometimes adds a way to
  overfit val. Reopen if a new recipe peaks early and drifts in every run.

**R3. Not run, recorded as untested: reduce-on-plateau for naming (S2), a 6.25 times higher learning rate, dropout
0.2 with weight decay 0.05 (S4), and a sweep of the sampling exponent alpha (9 Dec).**
- Why: the measured failure is transfer to new recordists (99.9% of training recordings named, 70.4% on val).
  Changes to what the network sees (more recordists, recording-condition augmentation, backbone) target that
  directly; changes to how fast it learns do not. One alpha comparison exists (0.5 throughout against 0.5 then 1.0
  on the same schedule: -0.5 points, inside the seed gap).
- Reopen if: the data-side changes are in place and the networks still overfit.

**R4. No ensemble for now (9 Dec).**
- Averaging three species networks gave +2.1 points pooled top-1 (range +0.2 to +3.7) and +0.9 species-balanced
  (range includes zero); no temperature average beat the single network (experiments/ensembles).
- Given up: about 1 to 2 points of naming. Why: weak evidence, three times the inference, and the members share a
  seed. Reopen at the end: an ensemble of the final recipe's seeds is the cheapest last gain.

**R5. The species prior stays at full strength at decision time (9 Dec).**
- Weakening it moved species-balanced top-1 by under 1 point and not reliably (experiments/cheap_reads).

**R6. On the expanded set a pass keeps the trainer's default length (9 Dec).**
- Chosen: a pass is as many windows as the train set holds, as now. On the expanded set (about 117,000 windows) a
  recording is then drawn about as often as in the control (28 against 31 times), and the run takes about 1.6 times the
  control's optimiser steps.
- Given up: a step-matched control. "More steps" stays a named confound in any gain of the expanded-data runs over their
  controls. It is bounded by species_s0's final train top-1 (0.992) and by the val curve saved for the seed-1 control
  (C1).
- Why: shortening the pass would draw each recording less often than the control does, which is a different change. The
  confound does not touch the decision under E5, which is about which network is kept.
- Reopen if: C1's val curve is still rising at its last pass; or a claim needs the data's own share separated from the
  step count.

**R7. The three new sources enter the naming run together (9 Dec).**
- Chosen: one run per seed (N1 and N1b in experiments/expand_data/PLAN.md) adds about 5,500 iNaturalist recordings from
  1,530 observers, 940 BioAcoustica recordings and 2,035 xeno-canto recordings at once.
- Given up: a measured share for each source. If the bundle is rejected, its change is read per val species against what
  each source added, which is description and not a controlled comparison.
- Why: the three are one change (more recordings and recordists of the same species), single-source runs would be three
  runs per seed in place of one, and the decision is the same for all three.
- Reopen if: the bundle is rejected and the per-species read points at one source.

**R8. Not run in this phase: hierarchical draws, temperature-balanced draws, the ultrasound rate-mix change (9 Dec).**
- Hierarchical draws (species, then recordist): the arithmetic behind them was done on 60 recordists and the expanded
  set has about 1,650. The table is recomputed on the expanded set first. Reopen when that table exists.
- Temperature-balanced draws: the best case is 0.16 °C, inside the 0.21 °C seed gap (E3), so a run pair could not show
  it under E3. Reopen if the seed gap is measured more tightly.
- Ultrasound cut-off mix (the rate-mix change): the new data already moves the as-recorded 44.1 or 48 kHz share of
  training from 31% to about 52% (val: 71%), and the diversity read found no sign that low-rate val recordings are
  harder. Reopen if the expanded-data run's val predictions show low-rate recordings scoring lower.
- Given up: whatever each would add on top of the new data. Why for all three: the data is read alone, against a control
  per seed, before anything is stacked on it. D9 still holds for any draw that is added later (tempered versions only).

## Data

**D1. Raw xeno-canto audio is not stored; the first 60 s is decoded while streaming; mp3 is skipped (standing).**
- Given up: later parts of long recordings, the 1,075 mp3 recordings, and any representation that needs the
  waveform (for example a pretrained model's own front end) for fold-1.
- Why: disk and a clean recorder cue (mp3 encoders cut the top band).
- Reopen if: a model that needs the waveform becomes the chosen backbone. The frozen probe measured the cost of
  approximating a pretrained front end from our spectrograms at about 2 points, and found no advantage for that
  model even on native audio (N3), so fold-1 audio is not re-downloaded.

**D2. New training data never includes a val or test recordist, a val or test recording, or a duplicate of one
(9 Dec).**
- Given up: every extra recording by those recordists, including Poveda's.
- Why: E1. Accuracy on new recordists is only measured if they stay new.
- How it is enforced, and how far: D12 (the rules) and D13 (the audio match runs at a measured recall, so "never"
  is a rule with a reported residual, not a proof).

**D3. The naming network may train on recordings that have no temperature label (9 Dec).**
- data/records.csv lists 9,659 recordings of species already in train that were left out only because the
  temperature task needs a label. Given up: one shared training set for both networks.
- Why: species with 100+ training recordings score about 39 points higher than species with under 20.
- Evidence and source list: experiments/sourcing.

**D4. New audio comes from iNaturalist and BioAcoustica first (9 Dec).**
- Survey: experiments/sourcing. iNaturalist research-grade sound observations hold about 13,600 recordings of our
  species from about 3,500 observers new to us, mostly phones at 44.1 or 48 kHz, which is how 71% of val was
  recorded. BioAcoustica holds about 1,100 usable museum tape recordings with a thermometer reading on most.
- Given up for now: observation.org (84% no-derivatives licence, mostly mp3), InsectSet459 (a subset of the
  iNaturalist material plus xeno-canto files that include 1,032 of our val and test recordings), and sources that
  need an account, a key or a request form (xeno-canto's own API, Macaulay Library, Orthoptera Species File,
  Borror Lab, DORSA while its hosts are down).
- The unused xeno-canto rows in data/records.csv are a smaller gain than their count suggests: 4,215 usable, 92%
  from two recordists already in train, 771 from a recordist new to the species.
- Reopen if: a blocked source becomes reachable, or iNaturalist recordings turn out too noisy to help.

**D5. Licences: CC0, CC BY, CC BY-SA, CC BY-NC and CC BY-NC-SA are used; no-derivatives and unlicensed media are
not (9 Dec).**
- Given up: about a fifth of iNaturalist's sound files and most of observation.org.
- Consequence: the trained networks are for non-commercial use, and a release must carry attribution for every
  source recording (each manifest keeps licence, rights holder and source URL per file).
- Reopen if: the networks are ever meant for commercial use; they would need retraining without NC material.

**D6. Lossy files (m4a, mp3) are accepted for the naming network from new sources (9 Dec).**
- Earlier, mp3 was skipped because the encoder cuts the top band, which marks the recorder. Given up: that clean
  cue for the new material. Why: three quarters of iNaturalist's files are lossy, and phone recordings are what
  the network will meet in use. Guard (reopened, next line): the cut-off is simulated on lossless training
  recordings too, so the encoder band edge is not tied to a species. The temperature network's rule is unchanged for
  now.
- Guard reopened (9 Dec, experiments/expand_data/PLAN.md): the simulated cut-off is not built now. The read on the
  lossless files of the iNaturalist dev set (D11, about a fifth of it) stands in for it: a codec cue cannot act there,
  "kept" (E5) needs the gain on those files, and the lossy-minus-lossless gain is reported. Given up: the promise that
  the band edge is never a cue; it is measured instead. A large lossy-minus-lossless gap makes the simulation the first
  run of the next phase.
- Reopen if: naming accuracy on lossless val recordings falls when lossy data is added.

**D7. The class list stays at the current 203 species while the data grows (9 Dec).**
- Given up: 16 to 47 further species that would become trainable for naming without the temperature rule, and
  iNaturalist's other Orthoptera.
- Why: one change at a time; the measured weakness is recordist transfer on the species we already have.
- Reopen when: the expanded-data networks are trained; out-of-list recordings are also the natural material for
  rejecting unknown input.

**D8. Temperature labels: drop labels that are not measurements; keep caged recordings; lamp-heated at reduced
weight is tested, not assumed (9 Dec).**
- Evidence: experiments/temp_labels. 50 train labels are not measurements (one recordist's "temperature unknown"
  entries are only 15, 20 or 25 and sit 2.9 °C below his other labels for the same species). 396 were recorded at a
  manipulated temperature (382 lamp-heated, 5 cooled, 9 held in sun); the data cannot show whether they are shifted.
  Caged recordings show no shift.
- Given up: nothing measurable for the 50. For lamp-heated, dropping them would cut three grasshopper species by
  half or more, so they are down-weighted in a test run and not removed. That test is not in the expanded-data
  runs (D17), where lamp-lit rows train at full weight; it stays open.
- The larger constraint is recordists: temperature training has 26, five of them holding 97%. New
  thermometer-labelled recordings (BioAcoustica) matter more than cleaning.

**D9. Sampling: tempered versions only (9 Dec).**
- Evidence: experiments/diversity, experiments/temp_labels. Fully recordist-balanced draws repeat single
  recordings 49 to 89 times per pass; fully temperature-balanced draws 39 times. The tempered versions (power 0.5)
  stay at or under what stage 1 already does (14 times). Given up: the full-balance variants.
- Background-noise mixing from our own low-song windows is not used yet: two recordists supply 85% of that pool
  and about 18% of its windows still carry a steady song. Reopen once new recordists' recordings enlarge the pool.

**D10. iNaturalist is capped at 200 files per species (9 Dec).**
- Chosen: at most 200 files with a song window per species, taken in a seeded order of observer rounds (one file per
  observer per round), so a species is spread over as many observers as it has. The order is frozen before any training
  (experiments/expand_data/selection.csv).
- Given up: about 8,000 downloaded files, nearly all from 17 common species. Sensitivity to the cap is not tested.
- Why: 17 species have 200 or more files and one (Pterophylla camellifolia, 19 train recordings) has 3,070, against 387
  for the largest class today. Uncapped, a few common species would hold most of the new files and shift the
  decision-time prior (R5). The cap bounds that, and it is one of the checks against a class-count cue being read as a
  gain.
- Reopen if: cap sensitivity is measured; or the class list grows (D7).

**D11. A second dev set: held-out iNaturalist observers (9 Dec).**
- Chosen: 15% of iNaturalist observer units, picked by a seeded hash after accounts are linked (D12), at most 30 files
  per species, never trained on: about 890 files on 90 species. An observer known to train is never in it. It is read
  once per network, at the final pass, as a paired difference against a control that never trained on it
  (recordist-balanced top-1). It acts on E1's reopen clause for naming.
- Given up: those observers for training, which includes about 20 files of species under 20 train recordings.
- Why: fold-1 val is more than half one recordist (E1). The dev set carries the "kept" outcome of E5, and about a fifth
  of it is lossless, where a codec cue cannot act (D6).
- Limits: temperature has no second dev set. Community species labels on iNaturalist are not checked; wrong ones lower a
  gain and cannot raise fold-1 val.
- Reopen if: a dev recording is found to share a linked unit or a fingerprint match with a training recording; or a
  recordist-disjoint set with thermometer labels becomes available.

**D12. Leak rules for sources where the uploader is a login (9 Dec).**
- Chosen (full rules: experiments/expand_data/PLAN.md). The held set is fold-1 val and test plus ECO-test; ECO-test
  recordists are added to the held list, which had fold-1 names only (23 queued iNaturalist files carry an ECO-test
  recordist's name).
  - A file is out when its name or login matches a held recordist, exact or possible (possible matches: 178 against
    fold-1 names, 14 against ECO-test names); when it fingerprint-matches a held recording (that file only); when it is
    the same species and date within 5 km of a held recording, 30 km when the place is obscured (a same-outing hit); or
    when it has no place (4 files). Against the 1,121 held recordings longer than the 60 s the shards hold, the
    same-outing rule widens to 3 days either side and 30 km.
  - A whole account is out on a same-outing hit; on a confirmed copy (a fingerprint hit that agrees with the matched
    recording in date within 3 days or in place within 30 km, or two fingerprint hits against one held recordist); or on
    an uncleared home range (the account covers half or more of a held recordist's located rows, three rows minimum,
    within 5 km on any date, and no shared date puts the two more than 30 km apart).
  - A lone fingerprint hit with no agreement in date or place is listed and removes only that file. Files removed this
    way may be at most 2% of a source's files; above that the threshold moves to the score that halves the flag rate on
    ECO-train and recall is read again, repeated until the ceiling holds.
  - New files are then matched against train and ECO-train (the existing copy is kept, and the account is linked to that
    recordist on a confirmed copy) and against each other (accounts are linked on a confirmed copy or a same-outing hit;
    132 observers in 175 such pairs on the listing). Linked accounts are one recordist unit.
- Given up: a few hundred files by people who are probably not held recordists.
- Why: D2. A login is not a name (1,714 iNaturalist accounts, 3,959 files, show no user name), so a held recordist can
  only be found through names, copies, outings and places. A lone fingerprint hit removes one file and not the account,
  so false hits cannot empty the largest accounts (1,033, 495 and 370 files).
- Reopen if: a source provides verified identities for its logins; or the lone hits or the home-range table in
  experiments/expand_data/leak_report.json show a held recordist these rules left in.

**D13. If the fingerprint's recall is under 99%, the screen runs at the measured recall and the expected missed copies
are reported (9 Dec).**
- Chosen: r is the lowest per-encoding recall, measured on the held-back half of 300 ECO-train recordings re-encoded
  four ways. M is the number of confirmed copies of held recordings that the name and same-outing rules had not already
  caught. Expected missed copies E = (M + 1)(1 - r) / r.
  - r of 0.99 or more: the screen runs as designed.
  - r under 0.99 and E of 1 or less: the screen runs at the measured recall, and the residual is recorded.
  - E above 1: the widened same-outing rule (3 days, 30 km) applies against every held recording for login sources, and
    the residual is recorded as an accepted risk.
- Not covered by E: a held recordist who posts different recordings under a login, and copies cut from beyond the first
  60 s of a held recording (1,121 held recordings are longer: 235 val, 886 test). For those two paths the screen has
  only the exposed set (selected files from accounts with no user name, per val species), the home-range table and the
  widened same-outing rule.
- Given up: certainty that no copy of a held recording is trained on. D2's "never" holds to the measured recall; what
  replaces certainty is a count of expected missed copies and the two named paths.
- Why: a probe of a naive fingerprint on ECO-train audio gave a median score of 0.81 for mp3 at 64k and 0.95 or more for
  the other encodings, so 99% recall on every encoding is not assured. Each result of the gate has a set consequence,
  fixed before it is measured.
- To be added here when the screen has run: r per encoding, M, E, the files and accounts removed by each rule, the lone
  hits, the exposed set and the home-range table (leak_report.json).
- Reopen if: a missed copy of a held recording is found in the training set; or a fingerprint reaches 99% recall on
  every encoding.

**D14. BioAcoustica: rows with no person are out; Fer Willemse is in (9 Dec).**
- Chosen: the 243 class-species rows that name no person are left out, as ECO's "unverifiable recordist" rule does. The
  110 rows by Fer Willemse are used, and are still fingerprinted against the held set. The 186 rows by Ingrisch, a train
  recordist, are matched against train and the existing copy is kept (D12).
- Given up: 243 recordings. The rule that a shared surname is a possible match (D12) is reversed for this one name.
- Why: a row with no person cannot be checked against the held recordists (D2). Fer Willemse's tapes date from 1986 to
  1989 and the held Luc Willemse's 4 xeno-canto rows from 2024 to 2025: 35 years apart, no shared date, different
  people.
- Reopen if: a Fer Willemse file fingerprint-matches a held recording; or the rows with no person gain a recordist in
  the source's metadata.

**D15. Files with a native rate under 44.1 kHz and files under 4.9 s are left out (9 Dec).**
- Chosen: the rule already used for ECO, applied to every new source before preparation.
- Given up: about 3.6% (low rate) and about 6% (short) of iNaturalist's files.
- Why: a file under 4.9 s cannot hold a 5 s window, and a file recorded below 44.1 kHz cannot fill the 0 to 22 kHz
  input. One rule for all added sources keeps them comparable.
- Reopen if: the rate-mix question is reopened (R8).

**D16. The unused xeno-canto rows are added as a subset, not in full (9 Dec).**
- Chosen: of the unused wav rows in data/records.csv (D4), those from a recordist new to the species (771) plus those of
  species under 50 train recordings: 2,087 rows, 2,035 after the 52 no-derivatives rows are dropped (D5).
- Given up: 2,128 rows by Odé and Mroczko, both already in train, on species that are well covered.
- Why: the recording count per species is the one finding in the diversity read (experiments/diversity), and more
  recordings from the same two recordists on well-covered species add no recordist new to a species and nothing to the
  thinly covered species.
- Reopen if: the per-species read of the expanded-data run shows well-covered species still gaining from recording
  count.

**D17. BioAcoustica temperature labels: the mean of the start and end readings; caged and lamp-lit recordings at full
weight (9 Dec).**
- Chosen: the label is the mean of the thermometer readings at the start and end of the recording. Caged and lamp-lit
  rows train at full weight. About 820 thermometer recordings join temperature training; of the 716 by named new people,
  242 are lamp-lit, 299 in sun and 378 caged. The 50 labels that are not measurements (D8; 0.7% of labels) are left out
  in the same run; val cannot measure the effect of removing them.
- Given up: if a lamp warms the insect above the thermometer, 242 labels read low. Val has no lamp-lit recording, so the
  only view of it is the lamp read: the change on val species that gained lamp-lit rows against those that gained only
  other BioAcoustica rows, reported as description.
- Why: caged recordings show no shift and the data cannot show whether lamp-heated ones are shifted (D8). The larger
  constraint is recordists and species with labels: with the added rows, labelled recordists go from 26 to 29, with
  thermometer labels for 94 species.
- Temperature training takes lossless BioAcoustica files only (D6 is unchanged for temperature): the few mp3 rows
  with a reading train the naming network and not the temperature network.
- The runs of this phase do not include D8's reduced-weight test of lamp-heated recordings, nor ECO air temperatures for
  the temperature network.
- Reopen if: the lamp read shows the species that gained lamp-lit rows doing worse; or D8's test is run.

## Documentation

**P1. Docs are technical only (standing).** No clock times, compute hours, budgets or sign-off wording. Decisions
and their reasons go here; results go in each experiment's README; open questions in notes/RESEARCH_QUESTIONS.md.
