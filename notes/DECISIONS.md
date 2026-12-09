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
  the network will meet in use. Guard: the cut-off is simulated on lossless training recordings too, so the
  encoder band edge is not tied to a species. The temperature network's rule is unchanged for now.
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
  manipulated temperature (382 lamp-heated, 5 cooled, 9 held in sun); the data cannot show whether they are shifted. Caged recordings show no shift.
- Given up: nothing measurable for the 50. For lamp-heated, dropping them would cut three grasshopper species by
  half or more, so they are down-weighted in a test run and not removed.
- The larger constraint is recordists: temperature training has 26, five of them holding 97%. New
  thermometer-labelled recordings (BioAcoustica) matter more than cleaning.

**D9. Sampling: tempered versions only (9 Dec).**
- Evidence: experiments/diversity, experiments/temp_labels. Fully recordist-balanced draws repeat single
  recordings 49 to 89 times per pass; fully temperature-balanced draws 39 times. The tempered versions (power 0.5)
  stay at or under what stage 1 already does (14 times). Given up: the full-balance variants.
- Background-noise mixing from our own low-song windows is not used yet: two recordists supply 85% of that pool
  and about 18% of its windows still carry a steady song. Reopen once new recordists' recordings enlarge the pool.

## Documentation

**P1. Docs are technical only (standing).** No clock times, compute hours, budgets or sign-off wording. Decisions
and their reasons go here; results go in each experiment's README; open questions in notes/RESEARCH_QUESTIONS.md.
