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

**N3. Backbone: ImageNet ResNet-18 so far; an audio-pretrained backbone is under test (9 Dec).**
- The backbone was never varied before. First candidate: PANNs Cnn14, pretrained on AudioSet.
- Excluded on purpose: models pretrained on xeno-canto (BirdNET, Perch, BioLingual). Their pretraining saw our val
  and test recordings, so their val accuracy would not measure accuracy on new recordists.
- Residual risk accepted: AudioSet comes from YouTube and cannot be checked for copies of our recordings.
- Evidence: experiments/pretrained_probe.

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
- Reopen if: the audio-pretrained probe shows that approximating its input from our spectrograms costs accuracy.

**D2. New training data never includes a val or test recordist, a val or test recording, or a duplicate of one
(9 Dec).**
- Given up: every extra recording by those recordists, including Poveda's.
- Why: E1. Accuracy on new recordists is only measured if they stay new.

**D3. The naming network may train on recordings that have no temperature label (9 Dec).**
- data/records.csv lists 9,659 recordings of species already in train that were left out only because the
  temperature task needs a label. Given up: one shared training set for both networks.
- Why: species with 100+ training recordings score about 39 points higher than species with under 20.
- Evidence and source list: experiments/sourcing.

## Documentation

**P1. Docs are technical only (standing).** No clock times, compute hours, budgets or sign-off wording. Decisions
and their reasons go here; results go in each experiment's README; open questions in notes/RESEARCH_QUESTIONS.md.
