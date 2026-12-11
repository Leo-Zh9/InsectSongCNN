# Design decisions and trade-offs

One entry per decision: what was chosen, what was given up, why, and what would reopen it. Read this before
re-arguing a choice. New entries go at the end of their section, dated. Evidence lives in the linked files; this
file only records the choice.

Goal: the most accurate networks on recordists they have never heard, using all suitable audio that can be found.

## Contents

**Evaluation**

| ID | Decision |
|---|---|
| [E1](#e1-development-set-is-fold-1-val-test-sets-stay-locked-standing) | Development set is fold-1 val; test sets stay locked (standing) |
| [E2](#e2-main-measures-standing) | Main measures (standing) |
| [E3](#e3-what-counts-as-a-difference-9-dec) | What counts as a difference (9 Dec) |
| [E4](#e4-unsuccessful-experiments-are-not-treated-as-limits-of-the-data-9-dec) | Unsuccessful experiments are not treated as limits of the data (9 Dec) |
| [E5](#e5-a-data-change-has-three-outcomes-9-dec) | A data change has three outcomes (9 Dec) |

**Networks**

| ID | Decision |
|---|---|
| [N1](#n1-two-networks-one-names-species-one-predicts-temperature-8-dec) | Two networks: one names species, one predicts temperature (8 Dec) |
| [N2](#n2-temperature-is-predicted-through-the-species-probabilities-standing) | Temperature is predicted through the species probabilities (standing) |
| [N3](#n3-backbone-the-imagenet-resnet-18-stays-9-dec) | Backbone: the ImageNet ResNet-18 stays (9 Dec) |
| [N4](#n4-a-weather-station-lookup-is-a-metadata-baseline-for-temperature-10-dec) | A weather-station lookup is a metadata baseline for temperature (10 Dec) |
| [N5](#n5-scope-all-203-classes-stay-with-crickets-as-the-headline-group-the-scope-widens-as-data-allows-10-dec) | Scope: all 203 classes stay, with crickets as the headline group; the scope widens as data allows (10 Dec) |

**Training recipe**

| ID | Decision |
|---|---|
| [R1](#r1-both-networks-keep-the-current-recipe-9-dec) | Both networks keep the current recipe (9 Dec) |
| [R2](#r2-no-early-stopping-or-checkpoint-picking-9-dec) | No early stopping or checkpoint picking (9 Dec) |
| [R3](#r3-untested-training-changes-9-dec) | Untested training changes (9 Dec) |
| [R4](#r4-no-ensemble-for-now-9-dec) | No ensemble for now (9 Dec) |
| [R5](#r5-the-species-prior-stays-at-full-strength-at-decision-time-9-dec) | The species prior stays at full strength at decision time (9 Dec) |
| [R6](#r6-on-the-expanded-set-a-pass-keeps-the-trainers-default-length-9-dec) | On the expanded set a pass keeps the trainer's default length (9 Dec) |
| [R7](#r7-the-three-new-sources-enter-the-naming-run-together-9-dec) | The three new sources enter the naming run together (9 Dec) |
| [R8](#r8-not-run-in-the-expanded-data-runs-hierarchical-draws-temperature-balanced-draws-ultrasound-rate-mix-9-dec) | Not run in the expanded-data runs: hierarchical draws, temperature-balanced draws, ultrasound rate mix (9 Dec) |
| [R9](#r9-runs-launch-with-the-loaders-worker-status-check-at-02-s-the-arithmetic-is-unchanged-9-dec) | Runs launch with the loader's worker status check at 0.2 s; the arithmetic is unchanged (9 Dec) |
| [R10](#r10-two-seed-average-as-a-possible-naming-model-10-dec) | Two-seed average as a possible naming model (10 Dec) |
| [R11](#r11-training-stays-on-this-machine-10-dec) | Training stays on this machine (10 Dec) |
| [R12](#r12-a-third-seed-of-each-condition-xd_n1c-then-xd_c2-10-dec) | A third seed of each condition: xd_N1c, then xd_C2 (10 Dec) |
| [R13](#r13-more-seeds-join-the-naming-average-on-the-measured-step-from-two-members-to-three-10-dec) | More seeds join the naming average on the measured step from two members to three (10 Dec) |
| [R14](#r14-recipe-variants-judged-on-the-inaturalist-dev-set-with-fold-1-val-as-a-guard-10-dec) | Recipe variants judged on the iNaturalist dev set, with fold-1 val as a guard (10 Dec) |
| [R15](#r15-weather-station-temperatures-label-extra-rows-for-the-temperature-network-in-one-arm-10-dec) | Weather-station temperatures label extra rows for the temperature network, in one arm (10 Dec) |
| [R16](#r16-temperature-from-the-expanded-naming-backbone-in-one-arm-10-dec) | Temperature from the expanded naming backbone, in one arm (10 Dec) |
| [R17](#r17-a-cricket-readings-head-for-temperature-judged-on-cricket-val-with-an-all-class-guard-10-dec) | A cricket readings head for temperature, judged on cricket val with an all-class guard (10 Dec) |

**Data**

| ID | Decision |
|---|---|
| [D1](#d1-raw-audio-is-not-stored-standing) | Raw audio is not stored (standing) |
| [D2](#d2-no-val-or-test-leakage-into-new-training-data-9-dec) | No val or test leakage into new training data (9 Dec) |
| [D3](#d3-naming-network-trains-on-recordings-without-a-temperature-label-9-dec) | Naming network trains on recordings without a temperature label (9 Dec) |
| [D4](#d4-new-audio-from-inaturalist-and-bioacoustica-first-9-dec) | New audio from iNaturalist and BioAcoustica first (9 Dec) |
| [D5](#d5-licences-allowed-for-training-data-9-dec) | Licences allowed for training data (9 Dec) |
| [D6](#d6-lossy-files-accepted-for-the-naming-network-9-dec) | Lossy files accepted for the naming network (9 Dec) |
| [D7](#d7-class-list-stays-at-the-current-203-species-9-dec) | Class list stays at the current 203 species (9 Dec) |
| [D8](#d8-temperature-labels-drop-non-measurements-keep-caged-9-dec) | Temperature labels: drop non-measurements, keep caged (9 Dec) |
| [D9](#d9-sampling-tempered-versions-only-9-dec) | Sampling: tempered versions only (9 Dec) |
| [D10](#d10-inaturalist-capped-at-200-files-per-species-9-dec) | iNaturalist capped at 200 files per species (9 Dec) |
| [D11](#d11-second-dev-set-of-held-out-inaturalist-observers-9-dec) | Second dev set of held-out iNaturalist observers (9 Dec) |
| [D12](#d12-leak-rules-for-sources-where-the-uploader-is-a-login-9-dec) | Leak rules for sources where the uploader is a login (9 Dec) |
| [D13](#d13-fingerprint-recall-under-99-run-at-measured-recall-and-report-misses-9-dec) | Fingerprint recall under 99%: run at measured recall and report misses (9 Dec) |
| [D14](#d14-bioacoustica-rows-with-no-person-out-fer-willemse-in-9-dec) | BioAcoustica: rows with no person out, Fer Willemse in (9 Dec) |
| [D15](#d15-low-rate-and-very-short-files-left-out-9-dec) | Low-rate and very short files left out (9 Dec) |
| [D16](#d16-unused-xeno-canto-rows-added-as-a-subset-9-dec) | Unused xeno-canto rows added as a subset (9 Dec) |
| [D17](#d17-bioacoustica-temperature-labels-9-dec) | BioAcoustica temperature labels (9 Dec) |
| [D18](#d18-fingerprint-design-sign-of-the-double-difference-9-dec) | Fingerprint design: sign of the double difference (9 Dec) |
| [D19](#d19-files-described-as-altered-audio-left-out-9-dec) | Files described as altered audio left out (9 Dec) |
| [D20](#d20-museum-tapes-speech-avoiding-60-s-span-flagged-windows-dropped-9-dec) | Museum tapes: speech-avoiding 60 s span, flagged windows dropped (9 Dec) |
| [D21](#d21-fingerprint-hits-against-two-different-held-out-recordings-9-dec) | Fingerprint hits against two different held-out recordings (9 Dec) |
| [D22](#d22-same-outing-rule-falls-back-to-the-country-9-dec) | Same-outing rule falls back to the country (9 Dec) |
| [D23](#d23-removal-is-not-passed-along-account-links-9-dec) | Removal is not passed along account links (9 Dec) |
| [D24](#d24-duplicate-audio-among-the-new-files-9-dec) | Duplicate audio among the new files (9 Dec) |
| [D25](#d25-species-names-mapped-through-the-gbif-backbone-9-dec) | Species names mapped through the GBIF backbone (9 Dec) |
| [D26](#d26-deferred-bioacoustica-files-are-not-fetched-9-dec) | Deferred BioAcoustica files are not fetched (9 Dec) |
| [D27](#d27-name-rule-given-name-plus-initials-cyrillic-and-greek-name-groups-9-dec) | Name rule: given name plus initials, Cyrillic and Greek, name groups (9 Dec) |
| [D28](#d28-files-close-to-a-held-out-recording-are-removed-on-their-own-9-dec) | Files close to a held-out recording are removed on their own (9 Dec) |
| [D29](#d29-inaturalist-accounts-tied-to-training-are-not-dev-accounts-9-dec) | iNaturalist accounts tied to training are not dev accounts (9 Dec) |
| [D30](#d30-fingerprint-links-need-a-score-of-030-or-agreeing-date-and-place-9-dec) | Fingerprint links need a score of 0.30 or agreeing date and place (9 Dec) |
| [D31](#d31-the-selection-is-frozen-9-dec) | The selection is frozen (9 Dec) |
| [D32](#d32-bioacoustica-thermometer-fields-9-dec) | BioAcoustica thermometer fields (9 Dec) |
| [D33](#d33-cap-of-200-and-dev-limit-of-30-counted-at-cache-build-9-dec) | Cap of 200 and dev limit of 30 counted at cache build (9 Dec) |
| [D34](#d34-spectrogram-shards-deleted-after-cache-verification-9-dec) | Spectrogram shards deleted after cache verification (9 Dec) |
| [D35](#d35-frozen-reruns-never-stop-on-a-late-file-9-dec) | Frozen reruns never stop on a late file (9 Dec) |
| [D36](#d36-rules-added-after-the-freeze-apply-to-late-rows-only-9-dec) | Rules added after the freeze apply to late rows only (9 Dec) |
| [D37](#d37-dev-evaluation-excludes-recordings-tied-to-training-9-dec) | Dev evaluation excludes recordings tied to training (9 Dec) |
| [D38](#d38-late-rows-scored-against-every-held-out-fingerprint-10-dec) | Late rows scored against every held-out fingerprint (10 Dec) |
| [D39](#d39-bioacoustica-thermometer-recordings-not-used-for-temperature-10-dec) | BioAcoustica thermometer recordings not used for temperature (10 Dec) |
| [D40](#d40-expanded-set-and-xd_n1-are-the-current-naming-data-and-network-10-dec) | Expanded set and xd_N1 are the current naming data and network (10 Dec) |
| [D41](#d41-new-audio-only-from-sources-that-allow-ai-training-10-dec) | New audio only from sources that allow AI training (10 Dec) |
| [D42](#d42-late-rows-go-in-caches-of-their-own-unused-by-any-network-yet-10-dec) | Late rows go in caches of their own, unused by any network yet (10 Dec) |
| [D43](#d43-d41-in-code-a-host-passes-a-gate-before-any-fetch-10-dec) | D41 in code: a host passes a gate before any fetch (10 Dec) |
| [D44](#d44-a-duplicate-filter-for-new-data-held-training-data-is-left-unchanged-10-dec) | A duplicate filter for new data; held training data is left unchanged (10 Dec) |
| [D45](#d45-in-house-temperature-labels-sit-beside-the-typed-column-unread-by-training-10-dec) | In-house temperature labels sit beside the typed column, unread by training (10 Dec) |
| [D46](#d46-sourcing-stops-open-data-is-exhausted-under-d41-10-dec) | Sourcing stops: open data is exhausted under D41 (10 Dec) |

**Documentation**

| ID | Decision |
|---|---|
| [P1](#p1-docs-are-technical-only-standing) | Docs are technical only (standing) |
| [P2](#p2-online-account-to-person-outputs-stay-out-of-the-repository-9-dec) | Online-account-to-person outputs stay out of the repository (9 Dec) |
| [P3](#p3-invented-names-in-tests-comments-and-examples-10-dec) | Invented names in tests, comments and examples (10 Dec) |
| [P4](#p4-writing-style-checked-in-the-test-suite-10-dec) | Writing style, checked in the test suite (10 Dec) |

## Evaluation

### E1. Development set is fold-1 val; test sets stay locked (standing)

- **Chosen:** every comparison, checkpoint choice and design decision uses fold-1 val (794 scored recordings, 59
  recordists, none of them in train). The fold-1 test set and ECO-test are used once, at the end.
- **Given up:** a larger or cleaner development set. Val is more than half one recordist (Poveda, 443 recordings) and
  48 of its 91 species have a single recordist.
- **Why:** a test set that has guided decisions no longer measures accuracy on new recordists.
- **Reopen if:** a second recordist-disjoint development set becomes available from new data (see D2).
- **Update, 9 Dec:** acted on for naming. D11 holds out iNaturalist observers as a second dev set, evaluated under E5.
  Fold-1 val stays the main development measure.
- **Update, 10 Dec:** the iNaturalist dev set is also used for recipe variants (R14) and for deciding how many seeds
  go into the average (R13). Fold-1 val stays the main development measure and is the guard of every such variant.

### E2. Main measures (standing)

- **Chosen:** species-balanced top-1 for naming, recordist-balanced error for temperature.
- **Given up:** pooled measures as the headline. They are reported alongside, but they lean on Poveda.
- **Why:** the networks are for any species and any recordist, not for the most common ones.
- **Update, 10 Dec:** a recipe variant may be adopted under R14 on unit-balanced top-1 of the iNaturalist dev set, with
  species-balanced top-1 on fold-1 val as its guard. It is recorded as not shown on the main measure.

### E3. What counts as a difference (9 Dec)

- **Chosen:** a difference counts only with a recordist bootstrap range that excludes zero, the same sign without
  Poveda, and the same sign in a second population or seed.
- **Given up:** acting on single-seed point gains. Most results so far are therefore "description".
- **Why:** the gap between two seeds of the same recipe is about 0.21 °C for temperature, which is larger than most
  effects tested. For naming, one seed pair's range is about 10 points wide on the main measure (see the update
  below).
- **Reopen if:** seed gaps are measured more tightly with more seeds.
- **Update, 9 Dec:** naming gap, measured (experiments/expand_data/seed_gap_naming.json). The comparison is C1, the
  species recipe at seed 1, minus species_s0 on fold-1 val (794 recordings, paired recordist bootstrap, 2,000 draws).
  - Species-balanced top-1: -0.4 points (60.4 against 60.7, range -4.2 to +6.0).
  - Pooled: -0.5 (69.9 against 70.4, range -3.0 to +4.0).
  - Recordist-balanced: +1.5 (72.0 against 70.5, range -7.0 to +9.6).
  - This replaces the preliminary 2.9 points, which came from the naming of two joint networks. One seed pair gives
    one difference and its bootstrap range, not a spread of seed gaps.
  - Top-5 differs by +1.8 points (86.0 against 84.3, range +0.8 to +4.0). Two seeds of one recipe can therefore give
    a range that excludes zero, which is what the second-seed condition is for.

### E4. Unsuccessful experiments are not treated as limits of the data (9 Dec)

- **Chosen:** a method that did not help shows a limit of that method under those conditions. Docs state what was
  measured, with what method, on what population.

### E5. A data change has three outcomes (9 Dec)

The outcomes are shown better, kept for coverage, or rejected.

- **Chosen:** the rules are fixed before the runs (experiments/expand_data/PLAN.md). Final pass against final pass on
  fold-1 val, paired recordist bootstrap, 2,000 draws. d is the mean of the two seed pairs' differences (new minus
  control), and its range comes from the paired bootstrap of that mean.
  - **Shown better** (E3 still defines it):
    - Naming: d of +2.0 points or more in species-balanced top-1, the range excludes zero, both pairs are positive,
      and the sign is the same without Poveda.
    - Temperature: d of -0.10 °C or lower in recordist-balanced error, with the same three conditions.
    - The new network replaces the old.
  - **Kept for coverage, naming:** not shown better, and all of the following hold.
    - d is -1.0 points or more and the range is not wholly below zero.
    - On the iNaturalist dev set (D11, recordist-balanced top-1) the new network beats its control, with a range
      excluding zero in each seed pair.
    - On the dev set's lossless files alone, the mean of the two pairs is positive with a range excluding zero.
    - Both dev conditions are evaluated with species_s0's prior on both networks, so class counts alone cannot meet
      them.
  - **Kept for coverage, temperature:** not shown better; d of 0 °C or less and the range not wholly above zero.
    Temperature has no second dev set, so this rests on fold-1 val alone and on what was added (D17).
  - **When kept:** the expanded set becomes the current training set and the seed-0 network the current network,
    recorded in this file as "used, not shown better on xeno-canto val".
  - **Rejected:** anything else; or, on the first seed pair alone, a range wholly on the worse side. The old network
    stays and the audio stays on disk.
- **Given up:** the rule that a network becomes the current one only on a shown gain on fold-1 val.
  - Known error rates of "kept", estimated from a run-pair spread of 2.5 points for naming and the 0.21 °C seed gap
    for temperature:
    - A naming network truly 2 points worse on fold-1 val is kept about 29% of the time if it also meets the dev
      conditions, and one 3 points worse about 13%.
    - A temperature network truly 0.10 °C worse is kept about 30% of the time, one 0.20 °C worse about 15%, and one
      with no real change about half the time.
- **Why:** fold-1 val is narrow (E1) and the seed gap is larger than most effects (E3). A data change that widens
  coverage (more recordists, phone recordings, thermometer labels for more species) can therefore be real and still
  not show there. The dev conditions ask for the gain on observers outside xeno-canto, on lossless files, and with the
  class counts held fixed, so a codec, source or class-count cue cannot meet them.
- **Reopen if:** more seeds tighten the spread these error rates rest on (E3); or a recordist-disjoint set with
  thermometer labels gives temperature a second dev set.
- **Update, 9 Dec:** the 2.5-point spread is a rough figure, taken when E3's naming seed gap was a preliminary 2.9
  points. The seed-1 control has since given a measured pair (E3): C1 minus species_s0 is -0.4 points
  species-balanced top-1 (range -4.2 to +6.0). One seed pair gives one difference and its bootstrap range, not a
  spread between run pairs, so the rates above cannot be derived from it. They stay estimates from the 2.5-point
  figure, which this one difference neither confirms nor replaces.
- **Update, 10 Dec:** the dev conditions of "kept for coverage" assume controls that never trained on the dev set's
  source. No data retrain is launched under them against controls that did (xd_N1 and its seeds trained on
  iNaturalist).
  - Before one runs, the conditions are rewritten for it: a held-out part of the new audio's recordists, on the
    classes that gained, evaluated the way the dev set is here.
  - Floor for a retrain: at least 20 thin classes (under 100 training recordings; 149 of the 203) at 20 recordings
    each by recordist names new to the project, and in at least 10 of them from 3 or more such names. The archives
    already listed do not reach it (D4, 10 Dec line).

## Networks

### N1. Two networks: one names species, one predicts temperature (8 Dec)

- **Given up:** one joint network, which is simpler to ship.
- **Why:** naming alone scored 65.2% against 54.7% for the joint network on the same data
  (experiments/split_networks). The temperature loss pulls hard on the shared layers (experiments/diagnostics), and
  halving it raised the joint network's naming by 4.1 points (T3, one seed).
- **Reopen if:** a shared backbone with separate heads is shown to match both.

### N2. Temperature is predicted through the species probabilities (standing)

- **Chosen:** T = species intercept + species slope applied to 16 shared readings.
- **Given up:** any path from the audio to temperature that bypasses the species.
- **Why:** species identity explains most of the temperature a song can tell; the readout stays interpretable.
- **Known cost:** a hedged species guess pulls the prediction toward the mean, and within-species slope is weak (0.19
  to 0.23).
- **Reopen if:** a reader trained on the species network's probabilities, or a direct path, beats it.
- **Update, 10 Dec:** plug-in test (experiments/temp_posterior). v3_s0's readings mixed through the naming network's
  posterior in place of its own do not improve.
  - With xd_N1's posterior the recordist-balanced error is 3.134 against 3.059, +0.075 (range -0.175 to +0.373).
  - xd_N1b's gives +0.073, and tm_T0's readings +0.110 and +0.120.
  - The true species is not an upper bound on this measure (+0.120): a one-hot posterior applies the full species
    slope and loses inside 21 to 30 °C.
  - The bar of E3 is not met and the sign is on the worse side throughout, with every range including zero.
  - A better namer does not by itself make a better temperature estimate; the readings were trained against the
    reader's own hedged posterior.
  - The reopen clause stands unchanged: a reader trained on the naming network's probabilities is still untested.

### N3. Backbone: the ImageNet ResNet-18 stays (9 Dec)

- **Chosen:** keep the ImageNet ResNet-18 on the project's own 0 to 22 kHz input. PANNs Cnn14 (pretrained on AudioSet) is not
  fine-tuned, and fold-1 raw audio is not downloaded again for a native-audio backbone.
- **Excluded on purpose:** models pretrained on xeno-canto (BirdNET, Perch, BioLingual). Their pretraining saw the project's val
  and test recordings, so their val accuracy would not measure accuracy on new recordists.
- **Given up:** knowing whether a fine-tuned Cnn14 would beat the fine-tuned ResNet-18. That was not tested, and a
  frozen probe cannot show it either way.
- **Why:** both backbones were probed frozen, with a linear classifier fitted on fold-1 train and scored on fold-1 val
  (experiments/pretrained_probe).
  - On equal input (the log-mel Cnn14 takes) the two are not told apart. Cnn14 minus ResNet-18 is +0.3 points pooled
    top-1 (range -5.1 to +2.9), -2.6 species-balanced (range -7.4 to +0.7) and -7.0 recordist-balanced (range -16.9
    to +1.8).
  - Cnn14's input stops at 14 kHz. Against the ResNet-18 on the project's input it is 9.7 points lower pooled (range -14.3
    to -4.9) and 12.7 lower species-balanced (range -17.3 to -8.9). On the 34 val species that sing mainly above 14
    kHz it names 5.3% of recordings against 33.5%.
  - With native audio on ECO-train it shows no advantage either: 21.3% against 23.7% pooled (difference -2.4, range
    -5.3 to +1.7). Using it natively on fold-1 would need audio that is not on disk (D1).
  - AudioSet comes from YouTube and cannot be checked for copies of the project's recordings; any overlap would have favoured
    Cnn14.
- **Reopen if:** an audio-pretrained model appears whose input reaches 22 kHz or more and whose training data can be
  shown to exclude the project's val and test recordings; or, after the data expansion, the naming gap to new recordists is
  unchanged and a backbone change is the next untested lever.
- **Update, 10 Dec:** the second reopen clause has fired. After the expansion 99% of training recordings are named
  against 73.2% pooled on val (99.9% against 70.4% before).
  - A larger ImageNet backbone (ResNet-34) is not run. There is no account of its effect on the dev set, the only set
    that could evaluate it (R14), and one seed pair there cannot tell +0.75 points from nothing.
  - Reopen when such an account exists, or when nothing with an account is left to run.
  - Audio-pretrained models stay out for the reasons above.

### N4. A weather-station lookup is a metadata baseline for temperature (10 Dec)

- **Read** (experiments/weather_labels/): the nearest Meteostat station within 100 km, at the recording's hour (local
  time converted with the station's time zone), against typed labels. Only observation hours count; forecast and
  reanalysis hours fall through to the next station.
  - Train: 5,204 recordings, MAE 3.69, r 0.70, mean difference (station minus typed) +0.40, within-species slope 0.58.
  - Val: 218 recordings from 43 recordists, MAE 2.43, within-species slope 0.64 (v3_s0: 0.21).
  - On those 43 recordists, recordist-balanced: the station alone scores 2.67 and v3_s0 3.00 (d -0.33, range -1.11 to
    +0.42). Station blended with the species mean, fitted on train only, scores 2.35 (d -0.65, range -1.21 to -0.11).
    The blend keeps its sign without Poveda (-0.64, -1.21 to -0.11) and without two recordists whose labels match the
    station within 0.5 degC (-0.72, -1.28 to -0.20).
  - v3_s0 scores 3.00 on matched val and 3.29 on unmatched val, so the matched rows are not the easy ones for it.
- **Chosen:** the blend is a reference line on its 43-recordist subset, beside the audio bars and not one of them.
  Station temperature is not an input to the network: the project asks what the song says, and a lookup answers from
  place and hour. It is not a ceiling either, since the song may carry the insect's own microclimate.
- **Given up:** Open-Meteo (its API hosts disallow every agent) and NASA POWER (disallows /api/ and anthropic-ai) (D41).
- **Reopen if:** a network beats the blend on the same subset.

### N5. Scope: all 203 classes stay, with crickets as the headline group; the scope widens as data allows (10 Dec)

- **Read** (per-group analysis on train, fold-1 val and iNaturalist dev rows; no locked label read): 190 of the 203
  classes are European by where most of their recordings come from, 7 Asian and 4 North American. Inside the 30
  cricket classes (Gryllidae, Trigonidiidae, Gryllotalpidae: 4,287 train recordings from 908 recordists) xd_N1
  scores 78.4 species-balanced on val and 81.3 on dev (all classes: 63.6 and 75.9). v3_s0 scores 2.71 degC against
  the species-mean baseline's 2.82, and the typed labels' within-species slope against the weather station is 0.84
  (all classes 0.58, Acrididae 0.34). In Oecanthus (4 classes) v3_s0 scores 2.12 against 2.84 (-0.72, range -1.39 to
  +0.01 under the paired recordist bootstrap, so the range includes zero; experiments/scope/temperature_mask.json). Song rate is close to linear in air temperature for tree and field crickets in the literature (Dolbear 1897;
  Walker 1962, 1975; Doherty 1985; Martin, Gray and Cade 2000); grasshopper song follows thoracic temperature.
- **Chosen:** the networks keep all 203 classes. The 30 cricket classes are the headline group: results are reported
  for them as well as for all classes, sourcing leans toward them, and Oecanthus is the headline temperature subset.
  Targets inside the group, as aims and not adoption bars: naming 85 on val and 88 on dev, at most 1% of other
  species accepted into the group, temperature MAE 2.2 degC or less with a within-species slope of 0.6 or more.
- **Given up:** a North American scope. Only 4 classes are North American, and new North American audio would need
  a source D41 allows. Also given up: a cricket-only network, which would drop naming for 173 classes.
- **Why:** the scope follows the data. Crickets are where both networks can be good with the data held, and keeping
  all classes loses nothing while the data grows.
- **Update, 10 Dec (experiments/scope/temperature_mask.json):** limiting v3_s0's species guess to the 30 cricket
  classes changes nothing measurable (crickets 2.72 against 2.71 degC, +0.02, range -0.08 to +0.11; Oecanthus 2.10
  against 2.12), and even the true species gives 2.78 on crickets. A cricket readout needs temperature readings
  trained on cricket rows, not a mask at decision time. The scope study's own ranges were narrower than the paired
  recordist bootstrap's; the numbers above use the latter.
- **Reopen if:** sourcing adds enough classes or recordings to widen the headline group (for example a second
  family, or a region), or a cricket-only head beats the full network inside the group.

## Training recipe

### R1. Both networks keep the current recipe (9 Dec)

- **Chosen:** stages of 4, 4 and 10 passes, final-pass weights. Six alternatives were screened
  (experiments/train_method): dropping the middle stage, an adaptive learning rate, joint training from the start,
  half-weight temperature loss, one continuous schedule, species-tempered draws throughout. None reached the entry
  bar. All ranges include zero, so they are inconclusive, not shown worse.
- **Given up:** the possible small gains inside those ranges.
- **Reopen if:** the data or backbone changes enough that the schedule should be re-tuned (it will be re-checked then).
- **Update, 10 Dec:** the run length stays. A network stopped after stage 1 scores like the final one on fold-1 val
  (+0.8 points species-balanced, range -2.5 to +4.5) but lower on the dev set (-1.9; two-seed averages -4.0, range
  -6.6 to -1.3). Evidence: experiments/next_runs/evidence.md, section 1. The current recipe can change under R14.

### R2. No early stopping or checkpoint picking (9 Dec)

- **Chosen:** none; the final pass is used. Cross-fitted gain was positive in 2 of 5 temperature runs and 1 of 2
  species runs.
- **Given up:** 0.14 to 0.24 °C in the two runs that overfit late.
- **Why:** it cost the other runs, and a rule that helps only sometimes adds a way to overfit val.
- **Reopen if:** a new recipe peaks early and drifts in every run.

### R3. Untested training changes (9 Dec)

- **Chosen:** not run, recorded as untested: reduce-on-plateau for naming (S2), a 6.25 times higher learning rate,
  dropout 0.2 with weight decay 0.05 (S4), and a sweep of the sampling exponent alpha.
- **Why:** the measured failure is transfer to new recordists (99.9% of training recordings named, 70.4% on val).
  Changes to what the network sees (more recordists, recording-condition augmentation, backbone) target that
  directly; changes to how fast it learns do not. One alpha comparison exists (0.5 throughout against 0.5 then 1.0 on
  the same schedule: -0.5 points, inside the seed gap).
- **Reopen if:** the data-side changes are in place and the networks still overfit.
- **Update, 10 Dec:** the reopen clause has fired (99% of training recordings named, 73.2% on val; from the end of
  stage 1 to the final pass the log probability of the true val species falls by 0.21 and 0.26 nats). The four stay
  unrun: on the dev set more fitting helped (R1, 10 Dec line), so none has a mechanism on the only set that could
  evaluate it (R14). Reopen if a development set for thin classes exists.

### R4. No ensemble for now (9 Dec)

- **Chosen:** no ensemble. Averaging three species networks gave +2.1 points pooled top-1 (range +0.2 to +3.7) and
  +0.9 species-balanced (range includes zero); no temperature average beat the single network
  (experiments/ensembles).
- **Given up:** about 1 to 2 points of naming.
- **Why:** weak evidence, three times the inference, and the members share a seed.
- **Reopen if:** at the end. An ensemble of the final recipe's seeds is the cheapest last gain.
- **Update, 10 Dec:** reopened for the two-seed average: R10.
- **Update, 10 Dec:** more seeds in the average, and what would distil it into one network: R13.

### R5. The species prior stays at full strength at decision time (9 Dec)

- **Why:** weakening it moved species-balanced top-1 by under 1 point and not reliably (experiments/cheap_reads).

### R6. On the expanded set a pass keeps the trainer's default length (9 Dec)

- **Chosen:** a pass is as many windows as the train set holds, as now. On the expanded set (about 117,000 windows) a
  recording is then drawn about as often as in the control (28 against 31 times), and the run takes about 1.6 times
  the control's optimiser steps.
- **Given up:** a step-matched control. "More steps" stays a named confound in any gain of the expanded-data runs over
  their controls. It is bounded by species_s0's final train top-1 (0.992) and by the val curve saved for the seed-1
  control (C1).
- **Why:** shortening the pass would draw each recording less often than the control does, which is a different
  change. The confound does not touch the decision under E5, which is about which network is kept.
- **Reopen if:** C1's val curve is still rising at its last pass; or a claim needs the data's own share separated from
  the step count.
- **Update, 9 Dec:** C1's curve (the trainer's per-pass val evaluation, pooled top-1) is 70.0% at the sixth pass of the
  last stage and 68.3% at the tenth and last. It is not rising at the end, so the first clause does not fire.

### R7. The three new sources enter the naming run together (9 Dec)

- **Chosen:** one run per seed (N1 and N1b in experiments/expand_data/PLAN.md) adds about 5,500 iNaturalist recordings
  from 1,530 observers, 940 BioAcoustica recordings and 2,035 xeno-canto recordings at once.
- **Given up:** a measured share for each source. If the bundle is rejected, its change is examined per val species
  against what each source added, which is description and not a controlled comparison.
- **Why:** the three are one change (more recordings and recordists of the same species), single-source runs would be
  three runs per seed in place of one, and the decision is the same for all three.
- **Reopen if:** the bundle is rejected and the per-species comparison points at one source.
- **Update, 10 Dec:** as built, the caches that N1 and N1b use hold:
  - 4,454 iNaturalist recordings from 1,382 recordist units (1,406 accounts);
  - 981 BioAcoustica recordings from 17 units;
  - 1,634 xeno-canto recordings from 41 units.
  - That is 7,069 added recordings beside the 10,507 of the controls. The xeno-canto part comes from the frozen
    rerun, which saw 1,690 of the 2,035 rows and selected 1,652 (D31, D35); 1,634 of those have a song window.
  - The figures above were estimates made on the listings.

### R8. Not run in the expanded-data runs: hierarchical draws, temperature-balanced draws, ultrasound rate mix (9 Dec)

- **Chosen:** none of the three is run in the expanded-data runs.
  - **Hierarchical draws** (species, then recordist): the arithmetic behind them was done on 60 recordists and the
    expanded set has about 1,650. The table is recomputed on the expanded set first. Reopen when that table exists.
  - **Temperature-balanced draws:** the best case is 0.16 °C, inside the 0.21 °C seed gap (E3), so a run pair could
    not show it under E3. Reopen if the seed gap is measured more tightly.
  - **Ultrasound cut-off mix** (the rate-mix change): the new data already moves the as-recorded 44.1 or 48 kHz share
    of training from 31% to about 52% (val: 71%), and the diversity check found no sign that low-rate val recordings
    are harder. Reopen if the expanded-data run's val predictions show low-rate recordings scoring lower.
- **Given up:** whatever each would add on top of the new data.
- **Why:** for all three, the data is evaluated alone, against a control per seed, before anything is stacked on it.
  D9 still holds for any draw that is added later (tempered versions only).
- **Update, 10 Dec:** the rate-mix clause does not fire.
  - Low-rate val recordings do not score lower: 44.1 or 48 kHz 75.0% (81.0% without Poveda); 96 kHz 84.7%; above 96
    kHz 59.3%, where two recordists hold 116 of the 145.
  - Tempered recordist draws stay unrun: species whose training recordings are concentrated in one recordist score
    46.1% against 59.0%, range of the difference -33.9 to +8.3, and only fold-1 val could evaluate the variant (R14).
  - Evidence: experiments/next_runs/evidence.md, section 3.

### R9. Runs launch with the loader's worker status check at 0.2 s; the arithmetic is unchanged (9 Dec)

- **Chosen:** the expanded-data runs start the trainer with torch's worker status check interval
  (`torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL`) set to 0.2 s in place of the default 5 s. The launch line sets
  it before the trainer is imported; no trainer file changes. C1 and every earlier run were launched without it.
- **Measured:** with the default, the data loaders' wait for their workers to shut down cost about 86 s per pass. On a
  3-batch check the loss was the same to the last digit with and without the setting, so it changes no batch and no
  arithmetic. In the split of a training step, 96% is the forward pass, the backward pass and the optimiser on the
  GPU: the loader is not a bottleneck.
- **Given up:** mixed precision and every other change to the arithmetic. They act on the 96%, and they change
  results.
- **Why:** an expanded-data run is compared with a control trained on the present arithmetic (species_s0, C1, T0,
  v3_s0). A setting that leaves every batch and every number alone keeps those pairs valid; a change to the
  arithmetic would need its controls trained again.
- **Reopen if:** a new control pair is trained anyway, so that a change to the arithmetic lands on both sides; or the
  loader becomes a measurable share of a step.

### R10. Two-seed average as a possible naming model (10 Dec)

The data question is also compared two-seed average against two-seed average, and the average can become the naming
model.

- **Chosen:** E5's matched-seed rule alone decides the data change. Beside it, the plain mean of the two expanded
  networks' species probabilities (N1 and N1b) is compared with the plain mean of the two controls' (species_s0 and
  C1).
  - The comparison uses fold-1 val and the scorers' paired recordist bootstrap, on all val and without Poveda, and on
    the iNaturalist dev set and its lossless files where saved predictions allow (`model.ensemble_pair`,
    experiments/ensembles).
  - Probabilities are averaged, as the scorer ranks one network; weights are not.
- **What it answers:** whether a gain from the data is still there once both sides are averaged. A single network of
  the expanded set compared with a two-seed average of the old set would credit the data with what averaging gives,
  and the other way round.
- **Bar for the average:** the two-seed average of the condition E5 selects becomes the current naming model if it
  beats its seed-0 member by 2.0 points or more in species-balanced top-1 with a range excluding zero, the same sign
  without Poveda, and a positive difference against its seed-1 member too. Otherwise the seed-0 network stays (R4).
- **Given up:** twice the inference for the current model; and this contrast has one pair of averages, so E3's "both
  seed pairs" cannot be asked of it.
- **Fixed when:** the members, the method and the bar were written before N1's final pass and before N1b started. The
  control average had been looked at informally by then (72.3 pooled, 64.4 species-balanced, 72.4 recordist-balanced),
  so for the old data the bar was set with that figure known.
- **Caveat:** both sets are development evidence. The iNaturalist dev set enters E5, so a number on it is not a clean
  test; the locked sets stay the only test (E1).
- **Reopen if:** a third seed of either condition exists; or one network with averaged weights is tested.
- **Update, 10 Dec:** results (experiments/ensembles/pair_results.json).
  - Expanded average: 75.6 pooled, 67.0 species-balanced, 76.5 recordist-balanced top-1 and 90.1 top-5 on fold-1 val.
    Control average: 72.3, 64.4, 72.4 and 86.8.
  - Expanded minus control: +2.7 species-balanced (range -2.1 to +7.1), +2.2 without Poveda. On the iNaturalist dev
    set: +31.2 recordist-balanced (range +25.4 to +37.4), and +18.5 on its lossless files (range +9.4 to +28.2).
  - The bar for the average as current model is not met. Against its seed-0 member it is +3.5 species-balanced with a
    range of -1.7 to +4.1; against its seed-1 member +2.4 (range -0.8 to +4.4). xd_N1 alone is the naming network
    (D40).
  - The control average would have met the bar against species_s0 (+3.6, range +0.8 to +6.4); that condition was not
    selected.
- **Update, 10 Dec:** both reopen clauses are answered.
  - The third seeds are R12.
  - Averaged weights were tested without training (experiments/next_runs/evidence.md, section 2). The ten last-stage
    passes of one run averaged, and the last five, give +0.4 and +2.5, +0.4 and -0.4 points species-balanced against
    the run's final pass, and -1.7 and +0.9 on the two-seed average. Not adopted.
  - Stage-end snapshots and earlier passes of a run add nothing to a two-seed average.

### R11. Training stays on this machine (10 Dec)

- **Chosen:** every run trains on one local GPU, one at a time. No cloud or university cluster is set up.
- **Given up:** several seeds or recipes at once, and backbones larger than N3's.
- **Why:** E3 and E5 pair a run with a control trained on the same device and arithmetic (R9). A move changes the
  arithmetic, so species_s0, C1, T0 and v3_s0 would be trained again there before any comparison could be made. The
  open questions are about data, answered with a handful of runs, not about scale; and the caches fit on local disk.
- **Reopen if:** a plan calls for more than a few seeds per condition or a larger backbone, so that controls would be
  retrained anyway; or local disk cannot hold the caches a run uses.
- **Update, 10 Dec:** the first reopen clause fires on R13 (up to six seeds of one condition). Training stays here.
  - The new seeds are compared with xd_N1 and the other members, all trained on this device and arithmetic, and no
    control is trained, so the clause's reason (controls retrained anyway) does not apply.
  - A move would mean training xd_N1, xd_N1b and xd_N1c again there first.
  - Given up: the seeds at once instead of one after another. No larger backbone is run (N3, 10 Dec line).

### R12. A third seed of each condition: xd_N1c, then xd_C2 (10 Dec)

- **Chosen:** seed 2 of the expanded recipe on the caches xd_N1 and xd_N1b use, then seed 2 of the control recipe
  (fold-1 train and ECO-train). Each is compared with its matched seed as the first two pairs were.
- **How it is used** (fixed before either run started):
  - d becomes the mean of three matched-seed differences, with the paired bootstrap of that mean (E5). D40 stands
    whatever the result, because "kept for coverage" does not depend on it.
  - If d is +2.0 or more with a range excluding zero, all three pairs positive and the sign the same without Poveda,
    D40's "shown better" loses its caveat. If the range includes zero, D40 is relabelled "kept for coverage: used, not
    shown better on xeno-canto val".
  - The three-seed average of the expanded networks is compared with the three-seed average of the controls (R10's
    method). It becomes the current naming model if it beats xd_N1 by 2.0 points or more in species-balanced top-1
    with a range excluding zero, the same sign without Poveda, and a positive difference against each of the other
    two members. Otherwise xd_N1 stays.
- **Given up:** this slot for a recipe change (R3, R8); and the 345 xeno-canto rows that arrived after the first frozen
  rerun stay out of these runs, so that a seed is not mixed with a change of data.
- **Why:** d's range sits on the bar with two pairs (D40), and averaging two seeds gave +3.4 points species-balanced
  over one network in the expanded condition and +3.8 in the control condition (R10), more than any single recipe
  change tested so far.
- **Reopen if:** the three-seed average meets the bar, in which case a fourth seed is weighed against its inference
  cost.
- **Update, 10 Dec, before either third seed was evaluated:** the reopen clause is replaced by R13.
  - Further seeds are trained on the measured step from two members to three, whether or not the three-seed average
    meets the bar here, and their inference cost is stated there.
  - The larger average is compared with xd_N1 in the same form. That is a second evaluation of this bar with more
    members and is recorded as one.
  - If the bar is not met, the current model stays as this entry leaves it.
- **As read, 10 Dec** (experiments/expand_data/screen_N1c.json, dev_scores6.json;
  experiments/ensembles/pair_results3.json; species-balanced top-1 on fold-1 val, 2,000 paired recordist draws):
  - The seed-2 pair: xd_N1c 65.7 against xd_C2 59.9, +5.8 (range +1.3 to +11.0).
  - d over the three pairs (+2.8, +4.3, +5.8) is +4.3 (range +0.9 to +8.5); without Poveda +5.6 (range +0.3 to
    +9.6). All three pairs are positive. D40's "shown better" holds without its caveat.
  - The three-seed average of the expanded networks scores 67.8 against xd_N1's 63.6: +4.3 (range -0.6 to +5.0);
    without Poveda +1.8 (range -1.5 to +3.7). Against the other members: +3.2 (xd_N1b) and +2.1 (xd_N1c). The range
    against xd_N1 includes zero, so the bar is not met and xd_N1 stays the naming network of record. With R13's
    count of 0 further seeds, this bar is not evaluated again.
  - On the iNaturalist dev set (species_s0's prior, unit-balanced): the three-seed average 86.9, xd_N1 86.1
    (+0.8, range -1.3 to +3.2). The expanded average against the control average: +28.4 (range +22.5 to +34.5).

### R13. More seeds join the naming average on the measured step from two members to three (10 Dec)

- **Chosen:** the number of further full-length seeds of the expanded recipe (the caches and launch line of xd_N1c)
  follows one measurement, and the rule is fixed before that measurement is evaluated.
  - The step: in the expanded condition, the three-seed average minus the mean of the three two-seed averages, in
    species-balanced top-1 on fold-1 val and in unit-balanced top-1 on the iNaturalist dev set.
  - At +0.5 points or more on val and +0.25 or more on dev: three seeds (3, 4 and 5).
  - Positive on both but under that: one seed (3). Otherwise none.
  - The same step is measured in the control condition for the record; it does not enter the rule.
- **Which seeds join:** every seed trained joins. A member is left out only as defective: its own val score more than
  3.3 points and its own dev score more than 1.9 points below the mean of the three finals on disk. Both are needed,
  so a member low on one set alone still joins; that is meant. One evaluation at the end.
- **Bar:** R12's form on the larger average (six seeds, or four).
  - It becomes the current naming model if it beats xd_N1 by 2.0 points or more in species-balanced top-1 on fold-1
    val with a range excluding zero, the same sign without Poveda, a positive difference against every member, and a
    dev score not lower than xd_N1's.
  - If the three-seed average is the current model by then (R12), the larger one must also not be lower than it in
    point value on val and on dev.
  - This is a second evaluation of R12's bar, on the same val recordings with more members, and it is recorded as
    one.
  - The step from three members to more has an sd of 0.7 to 1 point on val and cannot be resolved; members join on
    direction.
- **If the bar is not met:** the current model stays as R12 left it, the seeds stay on disk, no further seed is
  trained, and the outcome is recorded as "not adopted: range includes zero".
- **Given up:**
  - Six times the inference of one network for every evaluation (four times with one seed).
  - These runs for a recipe variant (R14).
  - Shorter members. A second seed stopped after stage 1 added +3.1 and +0.8 points on val and +1.5 and +0.7 on dev
    where a full one added +3.5 and +2.4, +1.4 and +1.7 (two cases). A short member costs the same inference as a full
    one and is the weaker network (R1, 10 Dec line), and inference per member is the cost that stays with the model.
- **Why:** averaging has a known direction, and nothing else tested has added as much (R12). It has met the bar in the
  control condition only (+3.6, range +0.8 to +6.4); the expanded pair did not (+3.5, range -1.7 to +4.1; R10).
  - If the gain follows G(1 - 1/K), fitted at two members, the step from two members to three is +1.0 to +1.3 points
    on val and +0.5 on dev, and members four to six together add as much again.
  - That fit has one point per condition. The one curve on disk past two members is four networks on the control data
    (two seeds and two recipe variants, three of the four sharing a seed). It gives +0.65 for the third member (range
    -0.4 to +1.7; the fit says +0.94) and +0.10 for the fourth (range -0.4 to +2.0; the fit says +0.47).
  - So the count waits for the step, which is the fit's second point, and the thresholds are half of what the fit
    says.
  - The step has an sd near 0.6 points on val, so the count can come out wrong either way; a wrong count costs runs or
    members, and the bar still decides the model.
- **What the bar has done so far:**
  - The average of all six naming networks on disk, controls included, scores 69.1 against xd_N1's 63.6, +5.5 with a
    range of -0.4 to +6.6: not met. The two-seed comparison was not met either (R10).
  - Averages of two to four control-data networks against species_s0 met it with lower ends of +0.1 to +1.1. The bar
    can fail with a large point gain.
  - The six-network mix is not a candidate: on the dev set it scores 85.7 where the two expanded seeds score 87.5.
- **Evidence:** experiments/next_runs/evidence.md, sections 2 and 9.
- **Reopen if:**
  - an average of several networks becomes the current model or is to be released; distilling it into one network is
    then weighed, one run against the average's inference cost at every evaluation; or
  - the number of training runs becomes the scarce cost; short members are then evaluated first (two finals plus a
    third seed's stage-1 pass against two finals plus its final, three rotations; a short member holds if its mean
    step is half or more of the full member's on val and on dev); or
  - a seventh member is weighed (the fit puts it at +0.14 to +0.18 on val).
- **Update, 10 Dec:** results (experiments/next_runs/step_expanded.json).
  - The step from two members to three is +1.46 points species-balanced on fold-1 val (range -0.96 to +2.90; +1.70
    without Poveda) and -0.72 unit-balanced on the dev set (range -2.05 to +0.54).
  - The dev step is below zero, so the rule gives no further seed. The third member raises val and lowers the dev set
    (members 86.1, 85.8, 87.0; mean of the pairs 87.67; the three 86.94).
  - No seed is trained.

### R14. Recipe variants judged on the iNaturalist dev set, with fold-1 val as a guard (10 Dec)

- **Chosen:** a variant changes one thing against xd_N1c's launch line and is trained at seeds 0, 1 and 2 against
  xd_N1, xd_N1b and xd_N1c; no control is trained.
  - The dev measure is the one `dev_scores.npz` holds (unit-balanced top-1, species_s0's prior, D37's exclude list).
  - Seed 0 first: the variant stops unless its dev difference is +1.0 point or more and its val range is not wholly
    below zero. Then seeds 1 and 2.
  - The variant becomes the current recipe if the mean of the three dev differences has a range excluding zero, all
    three are positive, and on fold-1 val d (E5) is -1.0 or more with a range not wholly below zero.
  - It is recorded as "adopted on the dev set, not shown on xeno-canto val".
- **Before replacing the current model:** an adopted variant's three-seed average is compared with that model by R10's
  method and must not be lower in point value on dev and on val; otherwise the model stays until the variant has as
  many seeds as the model has members.
- **Variants eligible under this rule:** noise mixing (D9, 10 Dec line), if its probe passes, and nothing else. A
  larger backbone is not among them (N3, 10 Dec line). A variant costs one run if it stops at seed 0 and three if it
  goes through.
- **What the rule does** (experiments/next_runs/evidence.md, section 9; simulated from a dev pair sd of 1.16 and a val
  three-pair sd of 1.93):
  - It adopts a true +2 variant 45 to 49% of the time, a true +1 variant 14 to 15%, +0.75 9%, and a variant with no
    effect 1 to 2%.
  - Seed 0 stops a variant with no effect four times in five and a true +2 variant one time in five.
  - The val guard rejects 30% of variants that do nothing on val and passes a variant truly 2 points worse on val 30%
    of the time, 3 points worse 15%.
- **Given up:** a recipe change shown on the main measure (E2).
  - A variant adopted here may be about 2 points worse on the thin classes (under 100 training recordings) without
    the guard seeing it, and a variant that acts on thin classes cannot be judged by this rule at all.
  - The dev set has also selected a data change (D40), so a number on it is development evidence.
- **Why:** fold-1 val needs about 5.4 points with three seed pairs and 3.5 with any number of seeds (four cases in
  five, species-balanced); the dev set can detect a difference of about 2 points with the three networks already trained, and it is phone
  recordings of common species, which is most of what is online. E3's three conditions are asked on the dev set: a
  range excluding zero, the same sign in every seed, and no Poveda recording is in it.
- **Reopen if:** a development set for thin classes exists (E2's measure can then carry such variants); or the dev set
  is widened, which changes the sds the rates rest on.

### R15. Weather-station temperatures label extra rows for the temperature network, in one arm (10 Dec)

- **Read before the arm** (N4): within species, station temperature tracks typed labels with slope 0.58 on train and
  0.64 on val, against 0.21 for v3_s0. Typed labels come from 26 train recordists.
- **Chosen:** one arm, xd_TW: T0's launch (v3 recipe, seed 1, 3.264 degC) with two extra caches,
  `data/.cache/expand/inat/wx` and `data/.cache/expand/xc/wx`, whose records carry a station label.
  - The label is the station value minus 0.40 degC (the train mean difference, station minus typed), with no slope: a
    fitted slope would shrink the within-species spread the network lacks.
  - A row qualifies only if: the station is within 50 km; the hour is an observation; the label is in 0 to 50 degC;
    the recording's time is read with its own UTC offset; its location is not obscured; xeno-canto subset rows are
    tier A; and its unit is not linked to a fold-1 train recordist. The last condition keeps the arm a test of more
    recordists: two fold-1 recordists would otherwise carry most of the added rows, one typing labels 2.5 degC below
    the station and the other's labels looking copied from one.
  - As built (experiments/weather_labels/r15_labels.json): 539 iNaturalist rows from 194 units and 108 xeno-canto
    subset rows from 26 units, all lossless train rows. No typed value remains to check the labels against.
- **Read:** full fold-1 val with typed labels, recordist-balanced MAE, d = TW minus T0, paired recordist bootstrap
  (E5). Also: error with the true species fed in; the within-species slope; and (TW minus T0) per recording regressed
  on a train-fitted month, latitude and hour model and on its residual, to separate song from place and season.
- **Adopt:** E5's "shown better" over seed 1 and a seed-0 pair, and a residual slope whose range excludes zero. There
  is no "kept for coverage" outcome for this arm.
- **Stop:** if d is 0 or above after seed 1, nothing further runs and the arm is recorded as rejected.
- **Given up:** a per-cache loss weight (the trainer has none; `--temp-w` also scales the fold-1 terms).
- **Reopen if:** hourly reanalysis on a host allowed under D41 becomes available, or typed labels from new recordists
  arrive.

### R16. Temperature from the expanded naming backbone, in one arm (10 Dec)

- **Read before the arm:** naming training helps temperature (experiments/split_networks: a temperature-only network
  is worse by +0.23 to +0.28 degC pooled, ranges excluding zero), and the temperature network's stage 1 sees only
  fold-1 train (7,594 rows, 26 recordists). xd_N1b's stage-1 end saw 17,576 rows from 1,480 recordists. Against it:
  adding ECO-train left temperature unchanged (+0.01), and xd_N1's posterior in v3_s0's reader did not help (N2).
- **Chosen:** xd_TI1. Stages 2 and 3 of the current temperature recipe at seed 1 start from
  `data/.cache/flagship/xd_N1b/passes/p03.pt` (`--init-from`, parameters only, never the `fam`, `A0` or `log_prior`
  buffers; `--passes 0,4,10`). The comparison is the temperature recipe current when it runs (T0, or xd_TW if R15
  adopts it); seed 0 starts from xd_N1's p03.pt against v3_s0 (or xd_TW0), so no new control is trained.
- **Confounds named and not separated:** the start uses EMA weights where T0 entered stage 2 from raw ones, fresh
  AdamW moments where T0 carries one optimiser across stages, and p03's recomputed BatchNorm statistics. The exact
  control (the same `--init-from` on tm_T0/passes/p03.pt) is not run: stage 1 ends at the cosine floor, stage 2
  restarts its warmup, and the decision is about the recipe as it would be run.
- **Read:** fold-1 val, recordist-balanced MAE, d = arm minus comparison, paired recordist bootstrap (E5).
- **Stop:** if d is 0 or above after seed 1.
- **Adopt:** E5's "shown better" over both pairs: mean d -0.10 or lower, range excluding zero, both pairs negative,
  same sign without Poveda. No "kept" outcome. Simulated (a seed component of sd 0 to 0.25 included): an arm with no
  effect is adopted 2 to 14% of the time, a true -0.3 degC 59 to 82%.
- **Reopen if:** a raw-weight stage-1 end is saved by the trainer, which would allow the exact control cheaply.

### R17. A cricket readings head for temperature, judged on cricket val with an all-class guard (10 Dec)

- **Read before the arm (N5):** inside the 30 cricket classes a decision-time mask changes nothing (+0.02) and the true
  species gives 2.78 against 2.71, so a cricket gain has to come from training.
- **Chosen:** xd_CK1. A second Linear of 16 readings for the cricket classes (Gryllidae, Trigonidiidae,
  Gryllotalpidae); the temperature readout uses the cricket readings for the posterior's cricket part and the shared
  readings for the rest, so all 203 classes keep a temperature. Built after every existing module, so with the flag
  off the shared weights at a seed are unchanged. Comparison: the temperature recipe current when it runs, at seed 1.
- **Read:** recordist-balanced MAE on cricket val (325 recordings, 28 recordists), d = arm minus comparison, paired
  recordist bootstrap, 2,000 draws.
- **Stop after seed 1:** if cricket d is 0 or above, or the non-cricket val range (469 recordings, 43 recordists) is
  wholly above zero.
- **Adopt after seed 0:** cricket mean d -0.10 or lower with a range excluding zero; both pairs negative; the same sign
  without Poveda; the cricket within-species slope not lower in point value; on non-cricket val the two-pair mean's
  range not wholly above zero; and on all val (E2's measure) the two-pair mean 0 or lower in point value, so no class
  is paid for by the others. Recorded as "shown on cricket val, not on the main measure (E2)".
- **What the rule does** (simulated, seed component included): an arm with no effect is adopted 2 to 9% of the time, a
  true -0.5 degC (N5's aim) 73 to 90%, a true -0.3 41 to 49%.
- **Reopen if:** cricket val grows enough to resolve -0.3 degC more than half the time.

## Data

### D1. Raw audio is not stored (standing)

- **Chosen:** raw xeno-canto audio is not stored. The first 60 s is decoded while streaming, and mp3 is skipped.
- **Given up:** later parts of long recordings, the 1,075 mp3 recordings, and any representation that needs the
  waveform (for example a pretrained model's own front end) for fold-1.
- **Why:** disk space, and a clean recorder cue (mp3 encoders cut the top band).
- **Reopen if:** a model that needs the waveform becomes the chosen backbone.
  - The frozen probe measured the cost of approximating a pretrained front end from the project's spectrograms at about
    2 points, and found no advantage for that model even on native audio (N3), so fold-1 audio is not
    re-downloaded.

### D2. No val or test leakage into new training data (9 Dec)

- **Chosen:** new training data never includes a val or test recordist, a val or test recording, or a duplicate of
  one.
- **Given up:** every extra recording by those recordists, including Poveda's.
- **Why:** E1. Accuracy on new recordists is only measured if they stay new.
- **How it is enforced, and how far:** D12 (the rules) and D13 (the audio match runs at a measured recall, so "never"
  is a rule with a reported residual, not a proof).

### D3. Naming network trains on recordings without a temperature label (9 Dec)

- **Chosen:** the naming network may train on recordings that have no temperature label. data/records.csv lists 9,659
  recordings of species already in train that were left out only because the temperature task needs a label.
- **Given up:** one shared training set for both networks.
- **Why:** species with 100+ training recordings score about 39 points higher than species with under 20.
- **Evidence and source list:** experiments/sourcing.

### D4. New audio from iNaturalist and BioAcoustica first (9 Dec)

- **Chosen:** new audio comes from iNaturalist and BioAcoustica first. The survey is in experiments/sourcing.
  - iNaturalist research-grade sound observations hold about 13,600 recordings of the class species from about 3,500
    observers new to the project. Most are phone recordings at 44.1 or 48 kHz, which is how 71% of val was recorded.
  - BioAcoustica holds about 1,100 usable museum tape recordings, most with a thermometer reading.
- **Given up for now:**
  - observation.org (84% no-derivatives licence, mostly mp3).
  - InsectSet459 (a subset of the iNaturalist material plus xeno-canto files that include 1,032 of the project's val and test
    recordings).
  - Sources that need an account, a key or a request form (xeno-canto's own API, Macaulay Library, Orthoptera Species
    File, Borror Lab, DORSA while its hosts are down).
- **Why not more xeno-canto:** the unused xeno-canto rows in data/records.csv are a smaller gain than their count
  suggests. 4,215 are usable, 92% are from two recordists already in train, and 771 are from a recordist new to the
  species.
- **Reopen if:** a blocked source becomes reachable, or iNaturalist recordings turn out too noisy to help.
- **Update, 10 Dec (archives counted by recordist names new to the project, experiments/next_runs/evidence.md,
  section 6):**
  - The DORSA, ZFMK DORSA and ZFMK Sound Laboratory listings hold 2,449 recordings on class species, 618 of them by
    new names (590, 28 and 0).
  - By new names, 2 of the 149 thin classes (under 100 training recordings) and 1 of the 46 thin val species reach 20
    recordings. With no screen at all, the figures are 20 and 5.
  - A retrain on them is not proposed (E5, 10 Dec line).
  - No request is made to ZFMK and no xeno-canto API key is obtained. Neither can reach E5's floor: the listing behind
    the key is at least 369 recordings from 45 new names, most under a no-derivatives licence (D5).
- **Update, 10 Dec:** survey plan for the thin classes, with a fixed list and end:
  - Sources to check: an iNaturalist query for uploads since the frozen selection (D31); Orthoptera Species File
    through the audioBlast listing; Tierstimmenarchiv; FonoZoo; the MNHN sound library; the British Library catalogue;
    Freesound; Wikimedia Commons; Zenodo, Dryad and Figshare by species name; and Macaulay Library.
  - For Macaulay Library, the count is first sought where no sign-in and no bot check stands in the way. It is recorded
    as a blocker that needs an account only if it cannot be obtained that way.
  - The survey ends when every source has, in one table under experiments/sourcing, a count on thin classes by new
    names or a recorded blocker. A retrain waits for E5's floor.
- **Update, 10 Dec:** survey result (experiments/sourcing/thin_class_survey.md): E5's floor is not reached under any
  way of counting.
  - Fetchable at the survey with a licence that allows derivatives: 143 recordings by new names on 24 thin classes,
    with 1 class at 20.
  - Everything listed with a usable licence: 285 on 28, with 4 at 20.
  - Upper bound, adding no-derivatives files and the DORSA and ZFMK rows: 1,011 on 104, with 9 at 20.
  - The classes that reach 20 have 85 to 94 training recordings already.
  - Blockers: Orthoptera Species File past its audioBlast rows (its API needs a project token, which is not used),
    FonoZoo (portal out of service), the MNHN library, Macaulay and Zenodo (bot checks), the British Library (audio not
    online), Freesound (terms and an API token).
  - No data retrain is run.
  - **Reopen if:** a source on this list clears its blocker, or a new one appears, and the count reaches E5's floor.

### D5. Licences allowed for training data (9 Dec)

- **Chosen:** CC0, CC BY, CC BY-SA, CC BY-NC and CC BY-NC-SA are used. No-derivatives and unlicensed media are not.
- **Given up:** about a fifth of iNaturalist's sound files and most of observation.org.
- **Consequence:** the trained networks are for non-commercial use, and a release must carry attribution for every
  source recording (each manifest keeps licence, rights holder and source URL per file).
- **Reopen if:** the networks are ever meant for commercial use. They would need retraining without NC material.

### D6. Lossy files accepted for the naming network (9 Dec)

- **Chosen:** lossy files (m4a, mp3) are accepted for the naming network from new sources. The temperature network's
  rule is unchanged for now.
- **Given up:** the clean recorder cue for the new material. Earlier, mp3 was skipped because the encoder cuts the top
  band, which marks the recorder.
- **Why:** three quarters of iNaturalist's files are lossy, and phone recordings are what the network will meet in
  use.
- **Guard:** the cut-off is simulated on lossless training recordings too, so the encoder band edge is not tied to a
  species (reopened in the next update).
- **Update, 9 Dec:** guard reopened (experiments/expand_data/PLAN.md): the simulated cut-off is not built now.
  - The result on the lossless files of the iNaturalist dev set (D11, about a fifth of it) stands in for it. A codec
    cue cannot act there, "kept" (E5) needs the gain on those files, and the lossy-minus-lossless gain is reported.
  - Given up: the promise that the band edge is never a cue. It is measured instead.
  - A large lossy-minus-lossless gap makes the simulation the next run.
- **Reopen if:** naming accuracy on lossless val recordings falls when lossy data is added.
- **Update, 10 Dec:** the last sentence of the 9 Dec update applies. The dev gain is +34.1 points on lossy files
  against +16.2 on lossless (D40). The simulated cut-off is still not built.
  - A probe without training imposes a 16 kHz edge on lossless recordings at scoring. It finds a cue of at most 1 to 2
    points on the 141 lossless dev files (+1.9 and +0.5 for the two seeds; 15 recordings change), so the best case of
    the simulation is under what those files can show.
  - Evidence: experiments/next_runs/evidence.md, section 7.
  - Given up: the 9 Dec promise that a large gap makes the simulation the next run.
  - **Reopen also if:** a lossless dev set large enough to measure 2 points exists.

### D7. Class list stays at the current 203 species (9 Dec)

- **Chosen:** the class list stays at the current 203 species while the data grows.
- **Given up:** 16 to 47 further species that would become trainable for naming without the temperature rule, and
  iNaturalist's other Orthoptera.
- **Why:** one change at a time. The measured weakness is recordist transfer on the species already in the class list.
- **Reopen when:** the expanded-data networks are trained. Out-of-list recordings are also the natural material for
  rejecting unknown input.

### D8. Temperature labels: drop non-measurements, keep caged (9 Dec)

- **Chosen:** drop labels that are not measurements, and keep caged recordings. Lamp-heated recordings at reduced
  weight are tested, not assumed.
- **Evidence:** experiments/temp_labels.
  - 50 train labels are not measurements. One recordist's "temperature unknown" entries are only 15, 20 or 25 and sit
    2.9 °C below his other labels for the same species.
  - 396 were recorded at a manipulated temperature (382 lamp-heated, 5 cooled, 9 held in sun). The data cannot show
    whether they are shifted.
  - Caged recordings show no shift.
- **Given up:** nothing measurable for the 50. For lamp-heated recordings, dropping them would cut three grasshopper
  species by half or more, so they are down-weighted in a test run and not removed. That test is not in the
  expanded-data runs (D17), where lamp-lit rows train at full weight. It stays open.
- **The larger constraint** is recordists: temperature training has 26, five of them holding 97%. New
  thermometer-labelled recordings (BioAcoustica) matter more than cleaning.

### D9. Sampling: tempered versions only (9 Dec)

- **Chosen:** tempered sampling only (power 0.5).
- **Evidence:** experiments/diversity, experiments/temp_labels. Fully recordist-balanced draws repeat single
  recordings 49 to 89 times per pass, and fully temperature-balanced draws 39 times. The tempered versions stay at or
  under what stage 1 already does (14 times).
- **Given up:** the full-balance variants.
- **Not used yet:** background-noise mixing from the project's own low-song windows. Two recordists supply 85% of that pool, and
  about 18% of its windows still carry a steady song.
- **Reopen if:** new recordists' recordings enlarge the pool.
- **Update, 10 Dec (noise mixing reopened in a fixed order; the rules below were fixed before any result was looked
  at):** evidence so far is in experiments/next_runs/evidence.md, sections 8 and 9.
  - **Why now:**
    - Both seeds miss the same 51 dev and 166 val recordings, and 47% and 42% of those are in the faint third by song
      level (the 99th percentile of channel 0, median over a recording's first four windows).
    - A loud song turned down 12 dB at scoring is still named like a loud one, so the gain range is not the lever.
      What a faint recording holds besides the song may be.
  - **Which windows may be noise (stored-window kind):**
    - Donor recordings are train rows of the expanded set whose shards are on disk: fold-1 train; the iNaturalist
      rows, whether cached, over the cap or without a song window; and the added xeno-canto rows.
    - Never a val, test or dev row, a row the cache build has no line for, a BioAcoustica tape (speech, D20) or
      ECO-train (its shards are deleted, D34).
    - Windows are stored windows that score 9.5 to under 12 dB by the song rule and are not mostly digital silence.
      Under 9.5 a window is quieter than its recording's median, which happens when the song fills the recording. At
      12 to 13 it is as song-like as a song window (experiments/diversity, Part 3).
  - **Keeping a steady song out:** it is measured, not sampled.
    - The narrow-band prominence of experiments/diversity (the window's time-median spectrum above its own running
      median over about 2 kHz, above 2 kHz) is computed for every candidate window.
    - A window at 6 dB or more is out (about 16% of the stratum).
    - At most 30 windows a recordist stay, the least prominent first, and draws are uniform over what stays.
  - **What the rule leaves** (counted from the index files before the prominence cut):
    - Fold-1 train: 5,438 windows of 9 recordists, two of them 87.5%.
    - Added xeno-canto rows: 883 windows of 5 recordists, two of them 99%.
    - iNaturalist: 131 windows of 81 recordings. iNaturalist recordings are short and nearly all song (1.3% of their
      stored windows score under 13), so the new sources raised the pool's recordists from 13 to 74, while
      iNaturalist, with 59 of them, added 185 windows.
    - With the cap of 30, about 290 windows stay. At this entry's own limit of 14 draws of one item a pass, and 117,000
      windows a pass (R6), that allows noise in 3.5% of training windows. Stored windows cannot carry a training
      variant.
  - **Second kind of noise, for that reason:** stationary noise with the spectrum of a donor recording's background
    (each bin's median over the recording's live frames, in dB relative to full scale, which the shards hold for every
    recording).
    - Donors are the cached train rows of fold-1, iNaturalist and the added xeno-canto rows. A recordist is drawn with
      weight proportional to the square root of its recordings, then a recording.
    - A background whose own prominence reaches 6 dB is out, because a carrier present through a whole recording sits
      in its median.
    - The envelope channels get the same noise at the donor's median band levels.
  - **Probe at scoring, both kinds, one level and one mark:**
    - Noise is added to the loud third of the dev recordings (thirds fixed as they stand, cuts at 23 and 29 dB) so that
      each one's song level falls to the faint third's median.
    - Donors for the probe are iNaturalist train rows only, because the dev set is phone recordings.
    - Each recording is scored with five draws from a fixed seed, and the mean top-1 is recorded.
    - A kind passes only if the loud third's top-1 falls at least half of the way to the faint third's in xd_N1 and in
      xd_N1b: from 87.2 to 83.7 or lower, and from 87.2 to 81.2 or lower.
  - **What follows:**
    - The stationary kind passes: the input code is written for it, the mixing probability and level range are fixed
      from the measured backgrounds before any run, and the variant runs under R14.
    - Only the stored-window kind passes: nothing is built, and the entry reopens when the kept pool holds 2,100
      windows from 70 or more recordists (noise in a quarter of a pass at 14 draws a window). That needs noise from
      outside the training sources and an entry of its own.
    - Neither passes: nothing is built, and noise is recorded as not the lever at this level.
- **Update, 10 Dec:** result (experiments/next_runs/noise_probe.json; model/noise_probe.py, data/noise_pool.py): the
  stationary kind passes in both networks.
  - The loud third falls from 87.2 to 70.1 (xd_N1) and 68.9 (xd_N1b), against marks of 83.7 and 81.2.
  - The pool keeps 239 windows (15.8% cut by prominence).
  - The stored-window kind is not built. 5 of the 83 iNaturalist pool windows carry a song level at or above the
    19.44 dB target, so no gain brings a recording that draws one of them to the target. The rule's uniform draws and
    its target conflict.
- **Update, 10 Dec (control beside the verdict):** the same noise 10 dB lower leaves song at 25.8 dB, the middle
  third's median, and top-1 at 77.5 and 77.6, against 87.1 and 88.6 for real middle-third recordings.
  - Both networks are fragile to this synthetic noise at any level, so the probe does not show that the noise
    reproduces what makes faint recordings hard. The variant's dev result under R14 is the test of that.
  - In the probe the envelope channels carry a constant offset, not fluctuating noise. Envelope-only noise moves top-1
    by 1 to 2 points, so the verdict rests on the spectrogram channels. The training code gives the envelope
    fluctuating noise.

- **Update, 10 Dec (input code):** model/noise_mix.py, behind `--noise-mix PATH` (off by default; with it off,
  training batches are bit-identical to before). Fixed from the measured backgrounds before any run: P_MIX 0.35 and a
  target song level drawn uniformly in 14.7 to 23.0 dB, the 5th and 33.3rd percentiles of training groups' song
  level. Noise is synthesised fresh per window from a train donor's background and passed through the project's
  spectrogram and envelope code, so the envelope channels fluctuate. A mixed group loses its ultrasound channels as
  the trainer's 32 kHz cut does. Donors are train rows only. The arm is xd_NZ0 under R14.

### D10. iNaturalist capped at 200 files per species (9 Dec)

- **Chosen:** at most 200 files with a song window per species, taken in a seeded order of observer rounds (one file
  per observer per round), so a species is spread over as many observers as it has. The order is frozen before any
  training (experiments/expand_data/selection.csv).
- **Given up:** about 8,000 downloaded files, nearly all from 17 common species. Sensitivity to the cap is not tested.
- **Why:** 17 species have 200 or more files, and one (Pterophylla camellifolia, 19 train recordings) has 3,070,
  against 387 for the largest class today. Uncapped, a few common species would hold most of the new files and shift
  the decision-time prior (R5). The cap bounds that, and it is one of the checks against a class-count cue being read
  as a gain.
- **Reopen if:** cap sensitivity is measured, or the class list grows (D7).
- **Update, 9 Dec (applied, D33):** the cap is counted when the cache is built, over recordings with a song window.
  4,060 selected recordings fall over it and 9 species reach 200. The estimate of 8,000 above was made on the
  downloads, before the screen removed 5,218 files.

### D11. Second dev set of held-out iNaturalist observers (9 Dec)

- **Chosen:** 15% of iNaturalist observer units, picked by a seeded hash after accounts are linked (D12), at most 30
  files per species, never trained on: about 890 files on 90 species.
  - An observer known to train is never in it.
  - It is evaluated once per network, at the final pass, as a paired difference against a control that never trained
    on it (recordist-balanced top-1).
  - It acts on E1's reopen clause for naming.
- **Given up:** those observers for training, which includes about 20 files of species under 20 train recordings.
- **Why:** fold-1 val is more than half one recordist (E1). The dev set carries the "kept" outcome of E5, and about a
  fifth of it is lossless, where a codec cue cannot act (D6).
- **Limits:** temperature has no second dev set. Community species labels on iNaturalist are not checked. Wrong ones
  lower a gain and cannot raise fold-1 val.
- **Reopen if:** a dev recording is found to share a linked unit or a fingerprint match with a training recording, or a
  recordist-disjoint set with thermometer labels becomes available.
- **Update, 9 Dec (as drawn; D29, D33):** 454 of the 3,039 units that could be drawn were drawn.
  - The dev part is 1,048 selected files on 52 species from 451 units. After the limit of 30 it is 452 recordings from
    211 units, 144 of them lossless.
  - The figures above (about 890 files on 90 species, about a fifth lossless) were estimates made on the listing.

### D12. Leak rules for sources where the uploader is a login (9 Dec)

- **Chosen** (full rules: experiments/expand_data/PLAN.md): the held-out set is fold-1 val and test plus ECO-test.
  ECO-test recordists are added to the held-out list, which had fold-1 names only (23 queued iNaturalist files carry an
  ECO-test recordist's name).
  - **A file is out when:**
    - its name or login matches a held-out recordist, exact or possible (possible matches: 178 against fold-1 names, 14
      against ECO-test names);
    - it fingerprint-matches a held-out recording (that file only);
    - it is the same species and date within 5 km of a held-out recording, 30 km when the place is obscured (a
      same-outing hit); or
    - it has no place (4 files).
    - Against the 1,121 held-out recordings longer than the 60 s the shards hold, the same-outing rule widens to 3 days
      either side and 30 km.
  - **A whole account is out when:**
    - it has a same-outing hit;
    - it has a confirmed copy (a fingerprint hit that agrees with the matched recording in date within 3 days or in
      place within 30 km, or two fingerprint hits against one held-out recordist); or
    - it has an uncleared home range (the account covers half or more of a held-out recordist's located rows, three
      rows minimum, within 5 km on any date, and no shared date puts the two more than 30 km apart).
  - **A lone fingerprint hit** with no agreement in date or place is listed and removes only that file. Files removed
    this way may be at most 2% of a source's files. Above that, the threshold moves to the score that halves the flag
    rate on ECO-train, recall is measured again, and this repeats until the ceiling holds.
  - **Linking:** new files are then matched against train and ECO-train (the existing copy is kept, and the account is
    linked to that recordist on a confirmed copy) and against each other (accounts are linked on a confirmed copy or a
    same-outing hit; 132 observers in 175 such pairs on the listing). Linked accounts are one recordist unit.
- **Given up:** a few hundred files by people who are probably not held-out recordists.
- **Why:** D2. A login is not a name (1,714 iNaturalist accounts, 3,959 files, show no user name), so a held-out
  recordist can only be found through names, copies, outings and places. A lone fingerprint hit removes one file and
  not the account, so false hits cannot empty the largest accounts (1,033, 495 and 370 files).
- **Reopen if:** a source provides verified identities for its logins, or the lone hits or the home-range table in
  experiments/expand_data/leak_report.json show a held-out recordist these rules left in.
- **Changed since (9 Dec):**
  - what the two-hits clause needs (D21);
  - the country fallback of the same-outing rule (D22);
  - removal and links (D23);
  - the name rule (D27);
  - a file-level margin (D28);
  - what keeps an account out of dev (D29);
  - what links two accounts (D30).
  - The counts in this entry were taken on the listings. The counts of the screen as run are in D13 and in the entries
    named here.

### D13. Fingerprint recall under 99%: run at measured recall and report misses (9 Dec)

- **Chosen:** if the fingerprint's recall is under 99%, the screen runs at the measured recall and the expected missed
  copies are reported.
  - r is the lowest per-encoding recall, measured on the held-back half of 300 ECO-train recordings re-encoded four
    ways.
  - M is the number of confirmed copies of held-out recordings that the name and same-outing rules had not already
    caught.
  - Expected missed copies E = (M + 1)(1 - r) / r.
  - r of 0.99 or more: the screen runs as designed.
  - r under 0.99 and E of 1 or less: the screen runs at the measured recall, and the residual is recorded.
  - E above 1: the widened same-outing rule (3 days, 30 km) applies against every held-out recording for login
    sources, and the residual is recorded as an accepted risk.
- **Not covered by E:**
  - A held-out recordist who posts different recordings under a login.
  - Copies cut from beyond the first 60 s of a held-out recording (1,121 held-out recordings are longer: 235 val, 886
    test).
  - For those two paths the screen has only the exposed set (selected files from accounts with no user name, per val
    species), the home-range table and the widened same-outing rule.
- **Given up:** certainty that no copy of a held-out recording is trained on. D2's "never" holds to the measured
  recall. What replaces certainty is a count of expected missed copies and the two named paths.
- **Why:** a probe of a naive fingerprint on ECO-train audio gave a median score of 0.81 for mp3 at 64k and 0.95 or
  more for the other encodings, so 99% recall on every encoding is not assured. Each result of the gate has a set
  consequence, fixed before it is measured.
- **Update, 9 Dec:** measured (experiments/expand_data/fingerprint_gate.json, leak_report.json; fingerprint of D18):
  - **Recall on the held-back half:** 150 of 150 for mp3 at 64k, for aac at 48k and for the copy 6 dB quieter and
    trimmed by 11.7 s. 149 of 150 for the copy at 22.05 kHz trimmed by 3.3 s.
    - r is 0.9933, so the screen runs as designed. One recording in 150 decides which side of 0.99 r falls on.
    - The threshold is 0.0825, which flags 29 of 2,952 ECO-train recordings (0.98%).
  - **New files that hit a held-out recording:** 95 files, made up of 9 confirmed copies and 86 lone hits (63
    iNaturalist, 12 BioAcoustica, 11 xeno-canto). No other rule removes 53 of these. M is 2 and E is
    0.02 copies.
  - **The 2% ceiling did not fire.** It looks at sources complete on disk (D31), which is iNaturalist alone, where lone
    hits that no other rule removes are 0.28% of its files. The threshold stays at 0.0825 and the widened same-outing
    rule is not applied against every held-out recording.
  - **Whole accounts removed:**
    - 42 on a same-outing hit (2,215 files).
    - 4 on a confirmed copy (48 files).
    - 11 on an uncleared home range (306 files).
    - The home-range table has 18 pairs of an account and a held-out recordist. 3 are cleared by a shared date 46, 744
      and 988 km apart.
  - **Exposed set:** 1,576 accounts with no user name hold 2,816 selected files, 2,307 train and 439 dev on val
    species.
  - **Held-out recordings with no fingerprint** (no whole 5 s window, or no shard): 61 val, 26 test, 127 ECO-test. Only
    the name and same-outing rules cover them. Longer than 60 s: 235 val, 886 test, 32 ECO-test.
- **Reopen if:** a missed copy of a held-out recording is found in the training set, or a fingerprint reaches 99%
  recall on every encoding.

### D14. BioAcoustica: rows with no person out, Fer Willemse in (9 Dec)

- **Chosen:** the 243 class-species rows that name no person are left out, as ECO's "unverifiable recordist" rule does.
  - The 110 rows by Fer Willemse are used, and are still fingerprinted against the held-out set.
  - The 186 rows by a train recordist are matched against train, and the existing copy is kept (D12).
- **Given up:** 243 recordings. The rule that a shared surname is a possible match (D12) is reversed for this one name.
- **Why:** a row with no person cannot be checked against the held-out recordists (D2). Fer Willemse's tapes date from
  1986 to 1989, and the 4 xeno-canto rows of the held-out recordist who shares the surname are from 2024 to 2025: 35
  years apart, no shared date, different people.
- **Reopen if:** a Fer Willemse file fingerprint-matches a held-out recording, or the rows with no person gain a
  recordist in the source's metadata.
- **Update, 10 Dec (as built):**
  - The screen's rule hits 323 candidate rows, 279 of them on a class species, and 179 are counted under it as the
    first rule.
  - Of the 110 Fer Willemse rows, 109 are selected (1 is removed as a copy of a training recording) and 106 are in the
    cache (3 have no usable window).
  - Of the 187 class-species rows that carry that train recordist's name, 118 are selected and 116 are in the cache (2
    have no song window). 55 are removed as copies of training recordings and 14 by other rules (10 short, 1 not on
    disk, 1 each by the name, same-bytes and fingerprint rules).
  - The counts above (243 and 186) were made on the listing.

### D15. Low-rate and very short files left out (9 Dec)

- **Chosen:** files with a native rate under 44.1 kHz and files under 4.9 s are left out. This is the rule already used
  for ECO, applied to every new source before preparation.
- **Given up:** about 3.6% (low rate) and about 6% (short) of iNaturalist's files.
- **Why:** a file under 4.9 s cannot hold a 5 s window, and a file recorded below 44.1 kHz cannot fill the 0 to 22 kHz
  input. One rule for all added sources keeps them comparable.
- **Reopen if:** the rate-mix question is reopened (R8).

### D16. Unused xeno-canto rows added as a subset (9 Dec)

- **Chosen:** the unused xeno-canto rows are added as a subset, not in full. Of the unused wav rows in
  data/records.csv (D4), those from a recordist new to the species (771) plus those of species under 50 train
  recordings: 2,087 rows, 2,035 after the 52 no-derivatives rows are dropped (D5).
- **Given up:** 2,128 rows by two recordists already in train, on species that are well covered.
- **Why:** the recording count per species is the one finding in the diversity analysis (experiments/diversity). More
  recordings from the same two recordists on well-covered species add no recordist new to a species and nothing to the
  thinly covered species.
- **Reopen if:** the per-species results of the expanded-data run show well-covered species still gaining from
  recording count.

### D17. BioAcoustica temperature labels (9 Dec)

- **Chosen:** the label is the mean of the start and end thermometer readings, and caged and lamp-lit recordings train
  at full weight.
  - About 820 thermometer recordings join temperature training. Of the 716 by named new people, 242 are lamp-lit, 299
    in sun and 378 caged.
  - The 50 labels that are not measurements (D8; 0.7% of labels) are left out in the same run. Val cannot measure the
    effect of removing them.
  - Temperature training takes lossless BioAcoustica files only (D6 is unchanged for temperature). The few mp3 rows
    with a reading train the naming network and not the temperature network.
  - The expanded-data runs do not include D8's reduced-weight test of lamp-heated recordings, nor ECO air temperatures
    for the temperature network.
- **Given up:** if a lamp warms the insect above the thermometer, 242 labels read low. Val has no lamp-lit recording,
  so the only view of it is the lamp comparison: the change on val species that gained lamp-lit rows against those that
  gained only other BioAcoustica rows, reported as description.
- **Why:** caged recordings show no shift, and the data cannot show whether lamp-heated ones are shifted (D8). The
  larger constraint is recordists and species with labels. With the added rows, labelled recordists go from 26 to 29,
  with thermometer labels for 94 species.
- **Reopen if:** the lamp comparison shows the species that gained lamp-lit rows doing worse, or D8's test is run.
- **Update, 9 Dec (as built, D32):** 767 thermometer recordings on 106 species are in the cache, from 6 new recordist
  units, two of which hold 763. 235 are lamp-lit, 339 in sun and 419 caged. The figures above were estimates made on
  the listing.

### D18. Fingerprint design: sign of the double difference (9 Dec)

- **Chosen:** the fingerprint is the sign of the time-and-band double difference of dB band energy.
  - Band energy in dB (44 bands of 344.5 Hz from 1,034 to 16,193 Hz, frames of 46.5 ms every 23.3 ms) is differenced in
    time and then across neighbouring bands, with only the sign kept.
  - A pair's score is the largest normalised cross-correlation over the lags where the two overlap by 4 s or more.
  - A pair matches at 0.0825 or more.
  - Design, settings search and limits: experiments/expand_data/FINGERPRINT.md.
- **Given up:** the form the plan named, band energy minus each band's median. With signs, only bit-identical audio
  scores 0.99 or more (re-encoded copies score 0.23 to 0.94), so the plan's found-copy rule at 0.99 finds exact
  duplicates only. Scores just above the threshold are what a very regular song gives: 18 of the 29 ECO-train flags
  are Gryllus campestris against Gryllus campestris at 0.08 to 0.12.
- **Why:** under the planned form, unrelated recordings of a regular song score 0.89 to 0.98, because the song's rhythm
  dominates the score, and its best setting on half A reached a lowest per-encoding recall of 0.887. Signs of
  differences keep the fine grain of one recording and drop the rhythm. Unrelated pairs fall to a median of 0.035 and
  the lowest recall on half A rises to 0.993. Gain, a tilted frequency response and a steady hum drop out of the
  double difference.
- **Not seen by it:**
  - Anything past the first 60 s.
  - A shared part under 4 s.
  - A copy that lost the band its song is in.
  - A copy at another tape speed. This was not measured. 55 of 175 tapes of a train recordist (D14) matched that
    recordist's own training recordings at 0.08 to 0.84, median 0.43, which is lower than re-encoded copies score.
- **Reopen if:** a copy is found that scores under the threshold, or the screen has to see past 60 s.

### D19. Files described as altered audio left out (9 Dec)

- **Chosen:** an iNaturalist file whose description mentions a bat detector, heterodyne or time expansion is removed
  before the leak rules look at it: 136 files, 91 of them by this rule first.
- **Given up:** those recordings, including any that name the device and are plain recordings all the same. The flag
  comes from the description text. No file was checked.
- **Why:** a heterodyned or time-expanded file does not hold the song at the frequencies and tempo the animal
  produced, and the networks' input takes both as recorded. The xeno-canto pool already leaves out time-expanded and
  altered recordings (data/select_xc_subset.py).
- **Reopen if:** the altered files are converted back to real time and frequency, or the flag is shown to catch mostly
  plain recordings.
- **Update, 10 Dec (scope of the counts):** 136 is every listed iNaturalist row with the flag, which is also the count
  over all sources, since no other source sets it.
  - 134 of them are downloaded files. The other 2 are rows of held-out recordists that were listed and not downloaded.
  - 91 fall to this rule first, 33 to the low-rate rule and 12 to the short rule (D15).

### D20. Museum tapes: speech-avoiding 60 s span, flagged windows dropped (9 Dec)

- **Chosen** (experiments/expand_data/SPEECH.md): museum tapes train from a 60 s span chosen to avoid speech, and
  flagged windows are dropped. The iNaturalist drop list is not applied.
  - **Speech flag:** computed per 5 s window from the audio in the 300 to 1000 Hz band (voiced frames with a pitch of
    70 to 300 Hz that rise 6 dB above the window's quiet level).
  - **Span:** for every BioAcoustica tape one 60 s span on the 5 s grid is chosen, the earliest with no flagged window,
    else the one with the fewest. The shards are prepared from that span.
  - **Drop list:** a per-window drop list keeps the flagged song windows of the span out of the cache. That is 540
    windows of the 981 tapes used, and 6 further tapes whose every song window is flagged.
  - **Backgrounds:** a tape's backgrounds are taken over its stored windows that are not flagged. In a tape with a
    flagged window, a song window stays only if it still passes the song rule against the background of the unflagged
    windows. 65 windows of 44 tapes are left out this way, and no tape loses every window to it.
  - **Cache as built:** 981 tapes and 7,695 windows.
  - **Reason for the background rule:** an announcement has a lower noise level than the field recording after it. With
    the flagged windows in the background, 84 tapes had a background above 2 kHz more than 3 dB too low, and steady
    field noise passed the rule.
- **Not applied:** the iNaturalist drop list is written and not used.
  - Of 60 flagged iNaturalist windows labelled by eye, 2 held speech, 50 did not and 8 were unsure (precision 0.04).
  - The list would remove 2,133 song windows and leave 436 recordings with none.
  - xeno-canto has no flag pass, because that source has no local audio.
- **Given up:**
  - The first minute of 837 tapes (the span starts 5 to 215 s in, median 35 s).
  - 36 tapes that had a song window in their first 60 s and have none in the span.
  - Song windows the flag takes for speech (of 48 labelled flagged windows inside spans, 42 were speech, 4 were not and
    2 were unsure: precision 0.91).
  - Speech the flag does not see stays in: a tail under about 0.2 s at a window edge, and whispered speech (none
    seen).
- **Why:** most museum tapes open with a spoken announcement of the species, the place and the thermometer reading.
  - In 30 tapes checked, the first song window was clear speech in 20, and 915 of 975 museum tapes have a flagged
    window in their first 60 s (51% of those windows).
  - Speech must not reach either network, and this speech says the labels.
  - On the held-back half of the labelled tape windows the flag found 31 of 31 speech windows, with no false flag among
    106 other BioAcoustica windows.
- **Consequence:** a tape whose span does not start the tape has two fingerprints, of its first 60 s and of its span,
  and a hit on either counts (837 tapes). The span fingerprints found 3 pairs against training recordings that the
  first-minute ones had not, and none against the held-out set.
- **Reopen if:** speech is found in a cached window, or a flag with usable precision on phone recordings exists, which
  would let the iNaturalist list be applied.
### D21. Fingerprint hits against two different held-out recordings (9 Dec)

Two fingerprint hits confirm a copy only when they are against two different held-out recordings. xeno-canto accounts that are training recordists are exempt.

- **Chosen:**
  - D12's second clause (two fingerprint hits against one held-out recordist) now needs two files of one account that match two different recordings of that held-out recordist.
  - An xeno-canto account whose recordist field is, to the letter, a fold-1 train or ECO-train recordist is never confirmed by this clause (12 accounts).
  - The other clause, agreement in date or place, is unchanged and applies to every account.
- **Given up:** an account whose several files all match one held-out recording is not removed whole. Its matching files go by the fingerprint rule. Four accounts are in that state (2, 2, 4 and 6 files, each group against one held-out recording, scores 0.08 to 0.10).
- **Why:**
  - Several files that match one held-out recording at floor-level scores are what a very regular song gives (D18). They are one piece of evidence counted several times.
  - Applied to any two files, the clause had removed 560 of 590 rows of one training recordist on four floor-level scores against one held-out recording.
  - A training recordist on xeno-canto is known by name and, by the split, is not a held-out recordist, so the clause has nothing to find there.
- **As run:** the clause removes 2 accounts. One is out on two hits at 0.08 and 0.10 against two held-out recordings. Those are the 2 confirmed copies that the name and same-outing rules had not caught (M in D13). No account was saved by the exemption alone in this run.
- **Reopen if:** a held-out recordist's account is found whose files match one held-out recording only.

### D22. Same-outing rule falls back to the country (9 Dec)

Where a held-out recording has no coordinates, the same-outing rule falls back to the country.

- **Chosen:**
  - With coordinates on both sides, the same-outing rule uses the distance.
  - Where either side has none, the same country, or a country that is not known, counts as near: on the same date, or within 3 days of a held-out recording longer than 60 s.
  - The account goes, as on any same-outing hit.
- **Given up:** 30 accounts with 1,610 files are hit only through the country, and no other rule removes 1,305 of those files (313, 263, 177 and 177 in the four largest accounts). The rule cannot tell a held-out recordist from someone who recorded the same species in the same country on the same day.
- **Why:**
  - 602 of the 625 ECO-test recordings have no coordinates, and so do 87 test and 16 val recordings. Without the fallback the same-outing rule would not see them.
  - 127 ECO-test recordings also have no fingerprint, which would leave the name rule alone for those.
- **Reopen if:** coordinates are obtained for the held-out recordings that lack them.

### D23. Removal is not passed along account links (9 Dec)

- **Chosen:** a leak rule removes the account it hits. An account that only shares a recordist unit with a removed account keeps its files.
- **Given up (the named residual):**
  - 24 selected accounts share a unit with a removed account. They hold 661 selected files (622 iNaturalist, 39 xeno-canto; the two largest 284 and 133).
  - If a removed account was a held-out recordist's, a linked account may be the same person, or someone who recorded beside them.
- **Why:**
  - A link says two accounts are drawn and scored as one recordist unit. It is made on a shared outing, a copy or a name. 178 of the 278 linking pairs are shared outings between two accounts.
  - A removal says a leak rule has evidence against that account. Passing removal along would remove accounts no rule has evidence against, and units chain.
  - Each linked account was still screened by every rule on its own files.
- **Reopen if:** one of the 24 accounts is shown to be a held-out recordist; or the residual grows on a rerun.

### D24. Duplicate audio among the new files (9 Dec)

A species conflict removes every copy. Otherwise one copy stays.

- **Chosen:**
  - Byte-identical files (same sha256 and size) that are filed under two species are all removed: 184 files (182 iNaturalist, 2 BioAcoustica; 89 groups span species).
  - Of byte-identical files of one species, the lowest id stays: 165 removed (158 iNaturalist, 7 BioAcoustica).
  - Of two selected files of different accounts that match by fingerprint, on the evidence a link needs (D30), the lowest id stays: 22 files removed (15 iNaturalist, 7 xeno-canto).
- **Given up:** the 184 conflict files, some of which carry the right species; and, for a fingerprint copy, any choice of the better of the two files.
- **Why:**
  - One clip under two species gives the network one input with two answers, and nothing in the files says which is right.
  - A second copy of a kept file adds no recording and counts twice toward the cap (D33). Across the two parts it would put a dev recording in training.
- **Reopen if:** the species of the conflict groups is settled from the observations themselves.

### D25. Species names mapped through the GBIF backbone (9 Dec)

Source species names are mapped to the class list through the GBIF backbone, synonyms and spelling variants included.

- **Chosen:**
  - The 203 class names were matched to the GBIF backbone (203 keys, no clashes).
  - iNaturalist rows are matched by the backbone species key GBIF already carries (all 14,796 class rows).
  - BioAcoustica names are matched by name: 1,424 rows exactly, 122 through a GBIF synonym, 42 through a fuzzy match (spelling variants) and 2 through an accepted name.
  - The source name and the kind of match stay in the manifest (experiments/sourcing/DOWNLOADS.md).
- **Given up:** a check of each mapping against the literature.
  - Four synonym mappings merge names that some authors keep apart: Ephippiger cunii and E. cruciger to E. diurnus, Omocestus kaestneri to O. viridulus, Polionemobius mikado to P. taprobanense, Bicolorana kuntzeni to B. kraussi.
  - 13 selected tapes come in through them (11 Ephippiger, 2 Omocestus).
  - 6 selected tapes carry an uncertain identification in the source name.
- **Why:** the museum tapes carry the names of their time. Without synonyms and spelling variants 164 class-species rows would not map, 97 of them selected (for example Metrioptera bicolor for Bicolorana bicolor, Conocephalus discolor for C. fuscus, Steropleurus catalaunicus for Sorapagus catalaunicus).
- **Reopen if:** a merged name is split in the class list (D7); or a merged species does worse after the addition in the per-species results.

### D26. Deferred BioAcoustica files are not fetched (9 Dec)

The 260 deferred BioAcoustica files stay unfetched.

- **Chosen:**
  - 260 listed files stay unfetched (20.69 GB). The first pass took every class-species recording with a thermometer reading, then the smallest of the rest.
  - 178 of them have a thermometer reading on a species outside the 203 classes, and 82 are on a class species with no reading.
- **Given up:** at most 82 recordings for the naming network.
- **Why:**
  - The class list stays at 203 (D7), so the 178 can train neither network.
  - The 82 have no thermometer reading, so they would add naming recordings only, from the same few tape recordists.
- **Consequence:** the 82 count as class-species rows still to arrive, so BioAcoustica is never complete on disk and the ceiling on lone fingerprint hits does not look at it (D31). One BioAcoustica file is removed by a lone hit and no other rule.
- **Reopen if:** the class list grows (D7); or the per-species results show the tape recordists carrying a naming gain. To fetch: `uv run --offline python -I data/fetch_bioacoustica.py download floor=70` (DOWNLOADS.md).

### D27. Name rule: given name plus initials, Cyrillic and Greek, name groups (9 Dec)

The name rule also matches a given name plus surname initials, converts Cyrillic and Greek names to Latin letters, and treats a held-out person as every name of their group.

- **Chosen,** three additions to the name rule of D12:
  - A login or name that is a held-out recordist's given name followed by letters that start with the initial of one of their surnames (at most four letters, or the beginning of that surname) is a match when a second fact supports it:
    - a file of the account lies in a country where that recordist has held-out rows, or
    - a country is not known, or
    - a file of the account matches a recording of the project by fingerprint.
    The whole account is then out.
  - Cyrillic and Greek names are written in Latin letters by one fixed table before any comparison.
  - The held-out names are rebuilt from the person groups of create_splits.people. Every spelling and joint credit of a held-out person is held out, including those that only dropped rows carry.
- **As run:**
  - The name rule removes 489 iNaturalist files (247 on an exact match, 242 on a possible one), 140 BioAcoustica and 2 xeno-canto. 43 of these matches are to an ECO-test name.
  - 15 accounts with 232 files match by given name and initial and are out, 12 of them also by another reading of the name.
  - 3 accounts match this way and are kept, having no file in a country where the recordist has held-out rows.
  - 60 accounts have a Cyrillic or Greek name that is converted to Latin letters.
- **Stated limit:** a name in any other script gives the rule nothing to compare. That is 17 accounts, 14 of them with selected files. Their logins are still compared.
- **Given up:** the 3 accounts (9 files) that only this clause removes, if they are other people; and a held-out recordist under a given name and initial with no supporting fact, who stays in.
- **Why:**
  - A login often shortens a name this way, and the earlier readings did not see it: accounts whose login is a held-out recordist's given name plus surname initials were found by this clause alone.
  - A given name and one letter is weak evidence, so a second fact decides.
  - A person's other spellings and joint credits are the same person (D2).
- **Reopen if:** a held-out recordist is found under a login or a script the rule cannot read.

### D28. Files close to a held-out recording are removed on their own (9 Dec)

A file close to a held-out recording in species, time and place is removed on its own.

- **Chosen:**
  - A file of the same species within 3 days and 30 km of any held-out recording is removed.
  - Where a place is missing on either side, the test is the same species within 1 day in the same country.
  - Only the file goes.
  - The same-outing rule, which removes the account, stays narrower: the same date within 5 km, and 3 days and 30 km only against held-out recordings longer than 60 s.
- **Given up:** 17 files (14 iNaturalist, 3 xeno-canto), 6 of which no other rule removes.
- **Why:** the same-outing rule is exact on the date. A recording made a day or two later at the same site, by the held-out recordist under a login or by a companion, would pass it and could hold the same animals on the same equipment. That is too little to remove an account and enough not to train on the file.
- **Reopen if:** a file kept just outside the margin is shown to be a held-out recordist's.

### D29. iNaturalist accounts tied to training are not dev accounts (9 Dec)

An iNaturalist account with any tie to a training recordist or to a held-out recording is not a dev account.

- **Chosen:**
  - An account stays out of the dev part, without being linked to anyone, when any of these holds:
    - its login or name loosely matches a training recordist's (any reading of the name rule, D27's included: 88 accounts);
    - one of its files shares a date and a place (5 km) with a training recording of any species (13);
    - two or more of its files match training recordings by fingerprint, whatever their date and place (37);
    - one of its files has a lone fingerprint hit against a held-out recording (60).
  - As before, an account listed as a recordist of records.csv (45) or with a same-species shared outing with a training recording (19) is not dev either.
  - After the draw, a dev unit that shares a date and a place with a selected training file moves to training (4 units), and a dev file that matches a training file of another unit is removed (10 files).
- **Given up:**
  - The dev part shrank from 1,664 to 1,048 selected files and from 60 to 52 species.
  - 13 accounts that the draw had picked train instead, with 621 selected files. One of them, with 447, would have been 27% of the dev part.
- **Why:**
  - Weak evidence is not enough to name an account as a training recordist, because a wrong link merges two people (D30). It is enough not to measure on that account.
  - The dev part carries the "kept" outcome (E5), and a training recordist under a login in it would turn the evaluation into accuracy on a known recordist.
- **Reopen if:** D11's clause fires; or the dev part proves too small to give a range that excludes zero for a real gain.

### D30. Fingerprint links need a score of 0.30 or agreeing date and place (9 Dec)

A fingerprint pair links two accounts, or names an account as a training recordist, only at a score of 0.30 or when date and place both agree.

- **Chosen:**
  - A link between two new accounts, and the naming of a new account as an existing training recordist, need a fingerprint score of 0.30 or more, or a pair that agrees in date (3 days) and in place (30 km).
  - Against the held-out set the rule stays looser on purpose: agreement in date or in place confirms a copy (D12, D21), because there the cautious direction is removal.
- **Given up:** 31 pairs at the threshold that agree in date or in place only are not links (15 against training recordings, 16 between new accounts).
  - If such a pair is a real copy, two accounts of one person stay two units.
  - Against training the new file is still removed as a copy.
  - Between two new accounts both files stay, unless one is dev and the other trains: then the dev file is removed (D29).
- **Why:**
  - A link merges two people, and every file of the account is then drawn and scored as that recordist.
  - With date or place at the gate's threshold, 457 files had been put under one training recordist's name on scores of 0.08 to 0.14 between recordings made over 1,000 km apart. Scores that low are what a regular song gives (D18).
  - 0.30 lies above every best score of an ECO-train recording against fold-1 train except one pair at 0.61 that scores like a copy (the next is 0.16). It lies below the 5th percentile of every re-encoding at the gate (0.44 to 0.56).
- **As run:** one link was refused because it would have joined two training recordists. 16 units are existing training recordists, and 3,202 units are distinct in all.
- **Reopen if:** two units are shown to be one person; or copies of training recordings are found that score under 0.30 and disagree in date or place.

### D31. The selection is frozen (9 Dec)

A rerun of the screen only adds rows.

- **Chosen:**
  - The first selection and its removed list are kept as the base (experiments/expand_data/frozen/). A rerun takes them with `--freeze` and `--freeze-removed`.
  - Frozen rows are written back with their part, unit and priority and are never removed or drawn again. Files that the earlier run screened and removed stay removed.
  - A new row is never dev and comes after the frozen rows of its source and species.
  - A new file that would join or link to a frozen dev unit is removed.
  - The ceiling on lone fingerprint hits (D12) is computed only for sources whose files are all on disk.
  - If a leak rule now hits a frozen row, the must-be-zero checks stop the run.
- **Given up:** a late file cannot change an earlier decision even where it is evidence. It cannot link two frozen units or move a frozen dev unit to training; it is removed. Files that arrive late never join the dev part.
- **Why:** files arrive over time (950 of the 2,035 xeno-canto rows were on disk when the selection was frozen), and caches and runs are built on the selection as it stands. Unfrozen, one chance-level pair from a late xeno-canto file could have moved a whole dev unit into training and changed the priority of thousands of rows, so that a cache already built no longer matched the selection.
- **Reopen if:** a frozen row is hit by a leak rule; or a new source needs dev observers of its own.

### D32. BioAcoustica thermometer fields (9 Dec)

What is parsed from the thermometer fields and what is refused.

- **Chosen:**
  - A reading is taken only when its unit is degrees Celsius and it lies between 0 and 50. Any other unit or value gives no label.
  - The label is the mean of the start and end readings (D17), or the one reading given. A start and an end more than 5 °C apart give no label.
  - A recording is lamp-lit when the light field names a lamp or a bulb (not a street lamp) or is a bare wattage, or when the thermometer note or the biotic-factors field names a lamp.
  - Sun is read from the light field and cage from the substrate field.
- **As run,** on the 1,024 selected tapes:
  - 808 have a label (806 means, 2 single readings). 2 are refused for a start and end too far apart, none for unit or range.
  - Lamp-lit 257 (5 of them through the biotic-factors field alone), sun 353, caged 463.
  - In the cache: 767 recordings with a label on 106 species, 11 to 37 °C.
- **Given up:** the 2 recordings whose readings differ by more than 5 °C.
- **Why:**
  - No one temperature describes a recording during which the thermometer moved more than 5 °C.
  - A lamp that is named only in the biotic-factors field is still a lamp for the lamp analysis (D17).
  - The trainer refuses an extra-cache temperature outside 0 to 50 as implausible, so the parse does not write one.
- **Lossless files only for temperature:** D17, unchanged. All 808 labelled selected tapes are lossless.
- **Reopen if:** a source gives readings in another unit; or D8's lamp test is run and needs a finer lamp flag.

### D33. Cap of 200 and dev limit of 30 counted at cache build (9 Dec)

The cap of 200 and the dev limit of 30 are counted when the cache is built, over recordings that have a song window.

- **Chosen:**
  - `model/cache_ext.py --train-cap 200 --dev-limit 30` walks each species' selected recordings of a part in priority order (the seeded observer rounds of D10, ties by recording id).
  - A recording with at least one song window is taken until 200 train recordings, or 30 dev recordings, of that species are in.
  - A recording with no song window or a decode failure is not taken and uses none of the cap.
  - Only the iNaturalist cache is built with a cap and a limit. The BioAcoustica cache is built with neither, and the launch script builds the xeno-canto cache with neither.
- **As run:**
  - Train: 4,454 recordings used (111 species, 1,382 units, 14,368 windows) and 4,060 over the cap.
  - Dev: 452 recordings used (52 species, 211 units, 1,440 windows) and 594 over the dev limit. 18 selected recordings have no song window.
  - 9 species reach the cap and 6 reach the dev limit.
  - The BioAcoustica cache, built with neither: 981 tapes used and 7,695 windows. With its drop list a tape counts as having a song window only if one is left after the flagged windows and after the song rule against the speech-free background (D20), so 37 selected tapes have no song window and 6 have none left.
- **Given up:** the 4,060 and the 594 recordings. They stay selected and prepared.
- **Why:**
  - Whether a file has a song window is known only after it is prepared, so a cap counted on the selection would be 200 files, some of them empty.
  - Because the order is observer rounds, the first 200 are spread over as many units as the species has (D10).
- **Reopen if:** D10's clauses fire.

### D34. Spectrogram shards deleted after cache verification (9 Dec)

Spectrogram shards are deleted once the cache built from them is verified.

- **Chosen:**
  - The shards a prepare step writes are an intermediate. When a cache has been built from them and has passed its sanity check, the shards go.
  - Done so far for ECOSoundSet: `data/.cache/eco/spectrograms/` is deleted. Its raw audio (`data/.cache/eco/audio/`), `clips.csv`, `decoded.csv`, the v3 cache and the ECO-train fingerprint store are kept.
- **Given up:** whatever reads shards directly needs them rebuilt first: `model.cache_eco`, and `data/fingerprint.py` for a new ECO-train store.
- **Why:** disk. The trainer and the scorers read caches, never shards, and the shards can be made again from audio that is kept.
- **Rebuild:**
  - Move `data/.cache/eco/clips.csv` and `decoded.csv` aside first, because a rerun counts every recording listed in `clips.csv` as done.
  - Then run the ECO prepare step as it was run:

```
uv run --offline python data/prepare_data.py --w 256 --h 64 --records data/.cache/eco/records_prep.csv \
    --out data/.cache/eco/spectrograms --clips data/.cache/eco/clips.csv --decoded data/.cache/eco/decoded.csv \
    --failures data/.cache/eco/prepare_failures.csv --failure-log data/.cache/eco/prepare_failures_log.csv \
    --workers 6 --max-gb 60
```

  - The new `decoded.csv` carries the SHA-256 of each decoded signal, to be compared with the one moved aside.
- **Reopen if:** a model or a check needs a representation the caches do not hold (D1).
- **Update, 10 Dec:** the iNaturalist and xeno-canto shards stay for now, until the naming decision is recorded and the final xeno-canto cache is built. That way a cache defect found before then does not cost a second download.
- **Update, 10 Dec:** the hold on the iNaturalist and xeno-canto shards also lasts until D9's pass over them is done. That pass pools windows under D9's rule and writes each cached recording's background, level and median band levels beside the caches. The cache with the late xeno-canto rows is built before the shards go.

### D35. Frozen reruns never stop on a late file (9 Dec)

The match threshold is pinned, and a late file that brings evidence is removed.

- **Chosen:**
  - Under `--freeze` the fingerprint threshold is the frozen run's value (0.0825, `--freeze-threshold`). The 2% ceiling is still computed and reported but moves nothing.
  - Where a late file brings held-out evidence against an account that has frozen rows, every late file of that account is removed (`new_row_held_hit`). The frozen rows stay, and the account is listed in the report under `freeze.frozen_accounts_with_evidence_from_new_files`.
  - A link that only late files carry and that reaches a frozen dev unit is not made. The carrying files are removed (`would_link_frozen_dev`).
  - A late file with a frozen row's audio and another species is removed (`new_row_species_conflict`).
  - Reruns chain: each freezes the output pair of the one before.
  - `not_downloaded` and `no_fingerprint` are the only removals a later run decides again.
- **Given up:**
  - The screen does not decide what happens to the frozen rows of an account that a late file gives evidence against. It writes its three outputs, names the account in the report and ends with exit code 3. Whatever was to train on the output does not start until the account has been judged by hand.
  - With a threshold pinned below what a complete source would choose, the screen removes a few more files than it must.
- **Why:**
  - A rerun runs unattended between two training runs. Before this, one late xeno-canto file tied to a frozen account stopped the run, and a source becoming complete could loosen the threshold for rows already screened at the tighter one.
  - On the rerun tried at 1,400 of 2,035 xeno-canto files the list of frozen accounts with new evidence was empty and 409 rows were added, all xeno-canto training rows.
- **Reopen if:**
  - A run ends with exit code 3 (the account's frozen rows are judged by hand; freezing the held-out run's output pair settles the late files as removed and clears the hold).
  - A threshold other than 0.0825 is passed, since a gate step with recall under 0.99 switches on the widened outing rule against frozen rows.

### D36. Rules added after the freeze apply to late rows only (9 Dec)

- **Chosen:** three additions to the screen act on rows that arrive after the freeze. For frozen rows they are reported, not applied.
  1. The name rule reads four more Cyrillic letters both ways and lets any word of three or more letters in a held-out name be the given name.
  2. An iNaturalist account whose name loosely matches a recordist of the selected xeno-canto or BioAcoustica rows is never a dev account.
  3. Two xeno-canto files with the same decoded audio count as copies where no file hash exists.
- **Given up:** the frozen base keeps what these rules would have changed.
  - Rule 1: nothing (0 accounts).
  - Rule 2: 2 dev accounts with 31 dev files stay dev rows. They are left out of the dev evaluation instead (D37).
  - Rule 3: 10 pairs of identical xeno-canto recordings stay selected, each pair in one unit and one species, so those 10 recordings are drawn twice as often in training.
- **Why:** the naming run's caches were built on the frozen rows. Applying the rules to the base would move 31 dev files into training and shift priorities under a cache that is already verified. Once the 31 files are excluded from the dev evaluation, the held-out results gain nothing from it.
- **Reopen if:** the selection is rebuilt without `--freeze`. Such a run applies all three and no longer reproduces the base.

### D37. Dev evaluation excludes recordings tied to training (9 Dec)

The dev evaluation leaves out dev recordings with a close tie to training.

- **Chosen:**
  - `experiments/expand_data/dev_exclude_ids.txt` lists 48 dev rows of the selection:
    - 16 recorded within 1 day and 5 km (30 km where the place is obscured) of a selected training file of another account,
    - 1 more of an account whose removed file matches two training files of one account,
    - the 31 of D36.
  - `model/score_dev.py --exclude-ids` drops them before any number is computed and records the list's hash in the output.
  - 30 of the 48 are in the dev cache, so the evaluation has 422 recordings from 203 units on 52 species (141 lossless).
- **Given up:** 30 recordings and 8 units of a dev set that is already half its planned size, among them one of the two largest units (21 recordings).
- **Why:** a dev recording made at the same place and time as a training recording, or by a probable training recordist, can be named from the site or the equipment. The rows stay in the selection so that the cache and the frozen base are unchanged. Only the evaluation changes, and the list is fixed before any network trained on the new data is scored.
- **Reopen if:** the list is edited after a network has been scored on the dev set (then every evaluation is rerun with the new list and both are reported).

### D38. Late rows scored against every held-out fingerprint (10 Dec)

Late rows are also scored against every held-out fingerprint, outside the screen, and a hit is removed through a hand list.

- **Chosen:**
  - The screen scores a new file against held-out recordings of the same genus and the 20 nearest spectra.
  - After a rerun, every added row is scored against every held-out fingerprint in a separate pass. An id at or above the threshold goes into `experiments/expand_data/drop_ids.txt`, which the screen removes with the rule `listed_by_hand`.
  - A listed id that is a frozen selected row stops the run.
  - The list holds one id: a xeno-canto file at 0.0835 against a locked-test recording by another recordist, decades and thousands of km apart.
- **Given up:** the wider scoring is not part of the screen, so it is a step someone has to run; and a file that is almost certainly a chance match is lost. Of 2.29 million pairs scored this way, 2 were at or above 0.08.
- **Why:** rule b removes a lone hit at the threshold whatever the metadata says, and the candidate search had not scored this pair. Changing the candidate search for every source would change which frozen rows the rules see.
- **Reopen if:** the selection is rebuilt without `--freeze` (then the candidate search can score every held-out recording for every file); or the wider pass finds more than a handful of hits.

### D39. BioAcoustica thermometer recordings not used for temperature (10 Dec)

- **Chosen:** v3_s0 stays the temperature network. TB (seed 1, the 767 museum recordings with a thermometer label added, D17) gets 3.700 °C recordist-balanced error on fold-1 val against 3.264 for its control T0: +0.436 °C, range +0.118 to +0.776. E5 rejects a change whose range on the first seed pair is wholly on the worse side, so TB0 is not run.
- **Given up:** 767 thermometer labels on 106 species, the only added temperature data.
  - Pooled and species-balanced error moved little (+0.071 and +0.059 °C, ranges including zero).
  - With the true species given, TB is 0.144 °C better (range including zero), so there may be a way to use these labels that this recipe does not find.
- **Why:**
  - The rule was fixed before the run. The main measure moved by twice the seed gap in the wrong direction.
  - The rule is kept although the difference rests on few recordings. The 28 one-recording recordists carry +0.389 of it, the 13 recordists with five or more recordings change by +0.024, and the control's final pass is the lowest of six same-seed runs on those 28. Changing a rule after the result is seen is what the rule exists to prevent.
- **Known since** (experiments/expand_data/README.md):
  - The loss is a flatter response outside 21 to 30 °C (slope on truth 0.415 to 0.284; four other seed-1 runs without museum data 0.388 to 0.431).
  - T0's predictions do not follow the museum labels (within-species slope +0.053, +0.239 on val).
  - One seed. The size rests on 28 one-recording recordists, the direction does not.
- **Reopen if:** one of these is run, each a new experiment under E3 and not a rerun of TB, none of them planned:
  - the museum draws matched to fold-1 train's share per temperature band (56% between 21 and 30 °C against the museum's 74%), or given a per-source offset or a reduced weight;
  - a control with the 50 tier D labels left out, 1,860 batches a pass and no museum data, which separates the tapes from the other two changes;
  - the seed-0 pair (TB0 against v3_s0), which E5 does not allow;
  - a recipe that reads temperature without passing through the species posterior.

### D40. Expanded set and xd_N1 are the current naming data and network (10 Dec)

The expanded set is the current naming training set and xd_N1 the current naming network.

- **Evaluated under E5** (experiments/expand_data/screen_N1.json, screen_N1b.json, dev_scores.json; experiments/ensembles/pair_results.json). Fold-1 val, species-balanced top-1, new minus control:
  - Seed 0: +2.8 points (63.6 against 60.7, range -1.2 to +10.0).
  - Seed 1: +4.3 (64.6 against 60.4, range -1.4 to +8.6).
  - d, the mean of the two: +3.6 (range +0.1 to +8.0).
  - Without Poveda d is +4.3 (range -0.8 to +9.1) and both pairs are positive (+6.0 and +2.5).
- **Outcome:** shown better by the rule, unchanged.
  - d is above +2.0, the range excludes zero at the rule's 2,000 draws, both pairs are positive and the sign holds without Poveda.
  - The lower end of the range sits on the bar: +0.1 at 2,000 draws and 0.0 at 20,000 draws of the same bootstrap.
  - The outcome does not rest on that end, because the conditions of "kept for coverage" hold by a wide margin. On the iNaturalist dev set (422 recordings, 203 units, species_s0's prior on every network) recordist-balanced top-1 rises by +32.0 points at seed 0 (86.1 against 54.1, range +25.9 to +38.0) and by +28.0 at seed 1 (85.9 against 57.8, range +22.2 to +34.2). On its lossless files alone the mean of the two pairs is +16.2 (range +8.9 to +24.4).
- **Chosen:**
  - xd_N1 (seed 0) replaces species_s0 as the naming network: fold-1 val 73.2 pooled, 63.6 species-balanced, 78.8 recordist-balanced top-1, 87.9 top-5 (species_s0: 70.4, 60.7, 70.5, 84.3).
  - The set it trained on, the frozen selection plus the 725 xeno-canto rows of the first frozen rerun (D31, D35), is the current training set.
  - The temperature network is unchanged (v3_s0; D39).
- **Given up:** fold-1 val and the iNaturalist dev set as evidence untouched by a decision. Both have now selected a network, so a number on either is development evidence. The locked sets stay the only test (E1).
- **What it does not show:**
  - A gain on xeno-canto val that is clear of zero for one network (each pair's range includes zero) or for the two-seed averages (+2.7, range -2.1 to +7.1; R10).
  - The dev gain is a gain on a source the controls never trained on: the new networks saw 4,454 iNaturalist recordings from other observers, the controls none. It is larger on lossy files (+34.1) than on lossless ones (+16.2), so part of it is the codec (D6).
- **Update, 10 Dec (R12 as read):** with the third pair, d is +4.3 (range +0.9 to +8.5), all three pairs positive,
  +5.6 without Poveda (range +0.3 to +9.6). The expanded set is shown better on xeno-canto val by E5 without the
  caveat on the range's lower end.
- **Reopen if:** a third seed pair moves d's range off the bar in either direction; or the locked test sets, evaluated once at the end, disagree with fold-1 val.

### D41. New audio only from sources that allow AI training (10 Dec)

What is already held stays.

- **Finding:** three sources the project uses say otherwise.
  - www.inaturalist.org's robots.txt sets `Content-Signal: search=yes,ai-train=no` for every agent as a rights reservation (its API and file hosts carry no such line).
  - xeno-canto.org's robots.txt disallows AI crawler user agents from the whole site.
  - observation.org's robots.txt disallows the same AI crawler user agents and its file host serves a bot check.
  - The recordings themselves carry their recordists' licences, most of which allow reuse.
- **Chosen:**
  - Every recording already downloaded and cached stays, including the 94 iNaturalist uploads listed through the API since the 23 Nov export and the late xeno-canto rows already on disk.
  - Nothing further is fetched from inaturalist.org, xeno-canto.org or observation.org, by any host or route.
  - A new source is used only if all of these hold:
    - its robots.txt allows the path for AI crawler user agents and for `*`;
    - it sends no `ai-train=no` content signal or equivalent reservation (robots.txt, HTTP headers, page meta, terms of use);
    - its terms do not forbid automated download or machine-learning use;
    - each file's licence allows derivative use (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA, public domain);
    - it needs no account, key or bot check.
- **Given up:** the remaining xeno-canto rows (386 listed, not fetched), further iNaturalist uploads and observation.org records. Fold-1 val and test and the iNaturalist dev set are unchanged.
- **Why:** the platforms have stated they do not want their sites used for AI training. Data held before the reservation was read is kept so the current networks and their evaluation sets stay comparable.
- **Reopen if:** a platform publishes an AI-training permission or a data release for this use, or the reservation is withdrawn.
- **Update, 10 Dec:** enforced in code by a gate every host passes before any fetch (D43).

### D42. Late rows go in caches of their own, unused by any network yet (10 Dec)

- **Chosen:**
  - 621 training recordings sit in three caches beside the v3 caches, each its own extra cache:
    - `xc/v4_late`: 340, xeno-canto rows on disk that the N1 rerun had listed as not downloaded (held under D41);
    - `inat_late/v4`: 94, iNaturalist uploads listed through the API since the 23 Nov export (held under D41);
    - `gbif_media/v4`: 187, from GBIF sound datasets.
  - The v3 caches and their shards are untouched. Every new row is train (D31).
  - D10's cap of 200 counts across caches: `model/cache_ext.py --cap-used` counts the v3 cache's used iNaturalist
    train rows first, so the 9 species already at 200 take no late row.
  - GBIF sound datasets are screened as a login source (rule d and the home range apply). The account is the
    dataset and the person credited for the file. The licence is the file's own (D5), the species is the backbone
    key (D25), and altered-audio words in a media description or remark flag the file (D19).
  - No speech drop list on the late iNaturalist and GBIF caches: they are field clips, as iNaturalist's are under
    D20.
  - A late file with a held-out fingerprint hit goes on the D38 hand list: INAT53587861_122424, 0.0879 against an
    ECO-test recording.
  - Date, time, place and any thermometer value sit in each cache's `meta_rows.csv` (`data/cache_meta.py`), not
    in records.csv.
- **Given up:**
  - 682 late iNaturalist files with no licence or a no-derivatives licence.
  - GBIF datasets whose files are not served on https from their own host (Tierstimmenarchiv, both ZFMK sets),
    and the 1,139 ZFMK DORSA files credited to held recordists.
  - One cache per source.
- **Why:**
  - The networks of record trained on the v3 caches. Caches of their own leave those byte-identical and let a run
    add the late rows as one arm.
  - D10 is a cap per source, so two caches of one source must not double it.
  - The trainer reads records.csv. A sidecar adds fields without changing its contract.
- **Reopen if:** a run adds the late caches (E5 then judges them); or D10 is reopened.

### D43. D41 in code: a host passes a gate before any fetch (10 Dec)

- **Chosen:** `data/source_policy.check_host` runs before any request to a host beyond its robots.txt and terms
  pages. Verdicts are appended to `data/.cache/policy/verdicts.jsonl`. A host is blocked when any of these holds:
  - it is under a domain D41 shuts;
  - its robots.txt disallows the path for ClaudeBot, Claude-Web, anthropic-ai or `*` (RFC 9309: a User-agent line is
    matched on its product token; up to 5 redirects are followed and one still unresolved blocks; a robots.txt
    that answers 4xx has no rules, a 5xx or no answer blocks);
  - robots.txt, a header, a page meta tag or `/.well-known/tdmrep.json` reserves AI training or text and data
    mining (Content-Signal `ai-train=no`, X-Robots-Tag `noai`, `tdm-reservation` 1);
  - it answers a generic agent with a bot check or filter: a challenge page or header (Cloudflare, AWS WAF), a
    Mod_Security refusal, or a file answer of 401, 403, 406 or 429;
  - its terms have not been read, or they forbid automated download or machine-learning use (the TERMS table,
    read by hand).
  - The licence is checked per file (D5).
- **Allowed:** api.gbif.org, s3.hpc.ut.ee (PlutoF), ans-images.ansp.org (ANSP), datadryad.org (one request every
  5 s), and data.meteostat.net for station temperatures only (CC BY 4.0; its terms bar only automated account
  creation).
- **Given up,** each host blocked:
  - Wikimedia Commons: its User-Agent policy asks automated clients for a contact address. The 2 files fetched
    before its 429s are deleted.
  - Further BioAcoustica files, the 260 deferred ones included: files.audioblast.org disallows the Claude agents
    and sets `ai-train=no`.
  - By robots.txt: OSF, the NHM data portal, ScienceBase, the ALA biocache, Mendeley Data, and six Dataverse
    installations (`/api/` disallowed for every agent).
  - By terms: Figshare (no robots or scripts without written authorisation), DataCite (asks for a contact user
    agent), songsofinsects.com (all rights reserved), Mendeley Data (no bot-like system; text and data mining and
    AI training reserved).
  - By a bot check or filter: Zenodo (a bot check page), Harvard Dataverse and figshare.com (AWS WAF), and SINA
    (Mod_Security answers 406), although SINA's CC BY-SA 4.0 licence and its per-recording air temperatures
    would pass.
  - With no route or unread terms: Internet Archive, Tierstimmenarchiv, ZFMK. iDigBio's API is retired and its
    data is served through the GBIF API, so nothing is lost there.
- **Why:** a host passes only on evidence, so an unread term or an unanswered robots.txt is a block. The requests
  carry a generic user agent, which is not changed to get past a filter or to add a contact address.
- **Reopen if:** a host publishes a permission for automated or machine-learning use, or drops its bot check; or
  a decision allows a contact address in the user agent.

### D44. A duplicate filter for new data; held training data is left unchanged (10 Dec)

- **Chosen:**
  - `data/dedup.py check` runs before caching, and `model/cache_ext.py --dedup-pass` refuses to build a cache
    unless every row it adds passed. A candidate is a duplicate of a held recording when it has:
    - the same id: the same recording id, file sha256 or decoded audio (sha256 and sample count), or a URL or
      text that names a held recording of another source;
    - the same content: a fingerprint score at the threshold (0.0825) against a held-out recording, or against a
      training recording by D30's copy rule (a score of 0.30, or dates within 3 days, or places within 30 km, 55
      km when an iNaturalist place is obscured);
    - the same session: the same recordist, date, species and place (within 1 km), with a fingerprint score of
      0.30 (with no fingerprint, the same start minute and a length within 2 s).
  - The held copy is kept, so a duplicate never enters as a new recordist. `dedup register` adds a built cache.
  - The audit (`data/dedup.py audit`, `data/.cache/dedup/audit/`) removes nothing. Training data stays as it is.
- **As run:** 24,379 held rows: fold-1 train 7,594, val 856 and test 4,353; ECO train 2,913 and ECO-test 521; the
  expansion caches' 7,690 train and 452 dev rows. Held-out rows are read as ids, decoded-audio hashes and
  fingerprints only.
  - No id match crosses a split. 44 fingerprint hits do, all scoring 0.083 to 0.148, and are listed as
    `held_out_hit` in `split_crossing.csv`: 20 ECO-test and 11 fold-1 val or test against fold-1 train, 9 ECO-test,
    3 fold-1 val or test and 1 dev against ECO train.
  - 358 removals of train rows are proposed in `proposed_removals.csv`, by direct hits only (a row linked only
    through a removed row stays). 315 pair two training rows (70 by id, 245 by content) and 43 are training rows
    with a `held_out_hit`. By cache: ECO train 179, fold-1 train 125, xeno-canto 26, iNaturalist 23,
    BioAcoustica 5.
- **Given up:**
  - 315 duplicate training rows are still drawn, and 43 training rows with a lone held-out hit stay, although
    D38's rule b would remove such a row if it arrived new.
  - Against training, a new copy that scores under 0.30 and agrees in neither date nor place passes the filter.
- **Why:**
  - A duplicate within training only wastes training. It puts no held-out recording into training.
  - Removing rows would change the data of the networks of record (xd_N1, v3_s0) and of results already reported
    (D31, D36).
  - The 44 hits score under D30's copy level of 0.30, in the range a regular song gives between different
    recordings (D18).
- **Locked rows:** data/records.csv holds the locked test rows.
  - During the audit, `dedup.read_cols` read one fold-1 test row's species, recordist, date and place from it,
    outside data/TEST_LOCK's guarded path. No temperature was read, nothing trained or chosen used it, and the
    claim made from it was withdrawn.
  - `dedup.guard_locked` now stops before data/records.csv is opened when a locked id is asked for or no id list
    is given. `data/make_attribution_more.py` and `data/inhouse_labels.py` read it through the guard, and
    `make_attribution.read_columns` can keep only a cache's own ids. tests/test_dedup.py proves the refusal.
- **Reopen if:** a training set is rebuilt from scratch (the proposed removals then apply); or a hand listening
  check finds a real copy among the 44 split-crossing hits.

### D45. In-house temperature labels sit beside the typed column, unread by training (10 Dec)

- **Chosen:** `data/inhouse_labels.py` writes `label_kind`, `label_c` and `label_detail` into each cache's
  `meta_rows.csv`, never into `temperature_c`. A row's label is the first kind that gives one:
  - typed_field: an iNaturalist observation field for air temperature;
  - remark_explicit: one number with a unit in the recordist's text, or a range of at most 5 °C (its mean);
    Fahrenheit is converted;
  - remark_read: a stated number read by hand (`data/.cache/labels/remark_read.csv`, 18 rows);
  - station: R15's rule unchanged, the v3 caches taking R15's labels as built; 16 more station-years came from
    data.meteostat.net through the D43 gate;
  - paper_table: a temperature per recording id from a published table. None was found, so it is empty.
  - A row with a typed `temperature_c` gets none, and no label comes from the song.
  - A bare "degrees" on one American collector's ANSP tapes is read as °F from 61 to 76 and as °C from 20 to 30.6.
- **As run:** inat (v3) 6 typed_field, 22 remark_explicit, 6 remark_read, 519 station; xc (v3) 107 station;
  inat_late 6 station; gbif 5 remark_explicit, 12 remark_read, 17 station.
- **Given up:** vague phrases ("warm evening") and numbers outside 0 to 50 °C.
- **Why:**
  - The parser agrees with the typed value on 946 fold-1 and xeno-canto train remarks (mean absolute error
    0.04 °C, 2 of them over 2 °C off).
  - Kinds stay apart so that a later decision can admit them one at a time, and the trainer does not read them
    until one does.
  - On the ANSP tapes, a reading of 20 to 30.6 as °F would be below freezing, so it is °C; one above 50 as °C
    would be outside the range, so it is °F.
- **Reopen if:** a decision admits a kind into training.

### D46. Sourcing stops: open data is exhausted under D41 (10 Dec)

- **Finding:**
  - Every remaining host read is blocked under D41 (D43). Each host that holds class-species song audio with open
    files is already in use or blocked.
  - Dryad: 409 datasets from 45 song and temperature queries, 6 with audio (46 files), none of a class species
    and none with a temperature per recording.
  - Out-of-class species against a bar of 20 recordings from 3 recordists (D7 states none): 0 species on hosts
    that pass D41; 2 grasshoppers (57 recordings) with the BioAcoustica tapes already on disk; 85 species (43 of
    them crickets) only when rows on blocked hosts count, 6,733 of their 6,968 recordings being there.
- **Chosen:**
  - Continuous sourcing stops. The allowed hosts are re-scanned only occasionally for new files.
  - The class list stays (D7, N5). `data/.cache/expand/candidates/v1/` holds the species table and an empty fetch
    list. Nothing trains on it.
- **Not decided:** whether the 57 tapes of *Chorthippus yersini* and *Euchorthippus pulvinatus* already on disk
  may enter a candidate cache, since D41 keeps held data but their file host fails it.
- **Why:** no audio is recorded in-house, so new audio comes only from open hosts, and the open hosts have
  been read through. The out-of-class rows on allowed hosts are ANSP tapes by one recordist, mostly named to genus
  only.
- **Reopen if:** a host that passes D41 lists class-species or out-of-class recordings from several recordists;
  or a blocked host publishes a permission (SINA is the nearest source for N5's North American widening).

## Documentation

### P1. Docs are technical only (standing)

No clock times, compute hours, run durations or budgets, and no person or account names other than Poveda, the collector cleared in D14, the dataset-citation authors a licence requires, the authors of cited published work and the licence holder in LICENSE. Writing style is P4.

- Decisions and their reasons go here.
- Results go in each experiment's README.
- Open questions go in notes/RESEARCH_QUESTIONS.md.

### P2. Online-account-to-person outputs stay out of the repository (9 Dec)

Outputs that pair online accounts with people stay out of the repository.

- **Chosen:**
  - `selection.csv`, `removed.csv`, `leak_report.json` and `frozen/` under experiments/expand_data are git-ignored.
  - The repository carries the code, the tests, the counts in experiments/expand_data/README.md and, when the runs are done, a list of the recordings used with licence and rights holder for attribution (D5).
  - Docs describe a case by its pattern and a count. They name no login and never put an online account beside a person's name.
- **Given up:** a reader of the repository alone cannot repeat the checks on the selection. That takes the downloads and a run of the screen.
- **Why:** the screen's working files say which login may be which named recordist. That is inference about people from public profiles. It is needed to keep the held-out set clean and has no use published.
- **Reopen if:** a release needs the selection itself. It would then go out as recording ids with licence and rights holder, without the columns that tie accounts to people.

### P3. Invented names in tests, comments and examples (10 Dec)

Tests, comments and examples use invented names and logins. Lines that act on a published credit keep it.

- **Chosen:**
  - A test fixture, a docstring example or a comment never carries a real login or a real recordist's name. Each invented value keeps the property its test needs (initials, hyphenation, script, accents, word order).
  - A line that selects or groups rows by a published credit keeps the credited name: the split's same-person list, the ECO split, the temperature-label rules, the gate's filters, the cleared recordist of D14, and Poveda throughout.
- **Given up:** fixtures that a reader can trace to the real case that prompted them.
- **Why:** a credit published with a recording is attribution, and a rule that acts on it has to name it. A real login beside a real name in a test is the pairing P2 keeps out, and a real name in a fixture adds nothing the invented one does not.
- **Reopen if:** a rule that names a credited recordist can be driven from a data file instead of code.

### P4. Writing style, checked in the test suite (10 Dec)

Docs state what was done and what it showed: "Trained xd_N1 at seed 0. Scored 73.2% top-1 (range ...)."

- **Chosen:**
  - No first person (`I`, `we`, `our`) and no third person: no sentence about who decided, asked or cleared a step.
  - Nothing about how the work was organised or checked.
  - No em dashes and no step numbers.
  - No stock filler words or hedging filler. `robust` only in its statistical sense.
  - Bold marks a template label or one key number, never a sentence. A first line does not restate its header.
  - Robots.txt facts stay as written: the tokens `ClaudeBot`, `Claude-Web` and `anthropic-ai`, and `agent` after
    `generic`, `every`, `Claude` or `user`.
  - `tools/check_docs.py` checks the mechanical part, including that every backticked repository path and markdown
    link exists. `tests/test_docs.py` runs it in the test suite.
- **Given up:** a few phrasings that read naturally but match a rule (a dataset name containing a pronoun goes in
  backticks).
- **Why:** the docs are read by people new to the project; direct statements carry the result, and a check keeps
  later edits to the same standard.
- **Reopen if:** a rule's false positives cost more edits than its true hits.
