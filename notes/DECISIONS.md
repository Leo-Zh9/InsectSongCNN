# Design decisions and trade-offs

One entry per decision: the choice, what it gives up, why, and what would reopen it. Read this before
re-arguing a choice. New entries go at the end of their section, dated. Evidence lives in the linked files; this
file only records the choice. IDs never change: a superseded entry keeps its heading and one line naming its
successor. Sections: Evaluation (E), Networks (N), Training recipe (R), Data (D), Documentation (P).

Goal: the most accurate networks on recordists they have never heard, using all suitable audio a search can find.

## Contents

| ID | Decision |
|---|---|
| [E1](#e1-development-set-is-fold-1-val-test-sets-stay-locked-standing) | Development set is fold-1 val; test sets stay locked |
| [E2](#e2-main-measures-standing) | Main measures |
| [E3](#e3-what-counts-as-a-difference-9-dec) | What counts as a difference |
| [E4](#e4-unsuccessful-experiments-show-limits-of-the-method-not-the-data-9-dec) | Unsuccessful experiments show limits of the method, not the data |
| [E5](#e5-a-data-change-has-three-outcomes-9-dec) | A data change has three outcomes |
| [E6](#e6-spread-beside-every-average-and-the-targets-12-dec) | Spread beside every average, and the targets |
| [N1](#n1-two-networks-one-names-species-one-predicts-temperature-8-dec) | Two networks: one names species, one predicts temperature |
| [N2](#n2-temperature-passes-through-the-species-probabilities-standing) | Temperature passes through the species probabilities |
| [N3](#n3-backbone-the-imagenet-resnet-18-stays-9-dec) | Backbone: the ImageNet ResNet-18 stays |
| [N4](#n4-a-weather-station-lookup-is-a-metadata-baseline-for-temperature-10-dec) | A weather-station lookup is a metadata baseline for temperature |
| [N5](#n5-scope-all-203-classes-stay-with-crickets-as-the-headline-group-the-scope-widens-as-data-allows-10-dec) | Scope: all 203 classes stay, with crickets as the headline group; the scope widens as data allows |
| [N6](#n6-place-and-season-stay-outside-the-naming-network-12-dec) | Place and season stay outside the naming network |
| [N7](#n7-the-release-package-repeats-the-inference-code-and-holds-it-to-the-reads-on-record-13-dec) | The release package repeats the inference code and holds it to the reads on record |
| [R1](#r1-both-networks-keep-the-current-recipe-9-dec) | Both networks keep the current recipe |
| [R2](#r2-no-early-stopping-or-checkpoint-picking-9-dec) | No early stopping or checkpoint picking |
| [R3](#r3-untested-training-changes-9-dec) | Untested training changes |
| [R4](#r4-no-ensemble-for-now-9-dec) | No ensemble for now |
| [R5](#r5-the-species-prior-stays-at-full-strength-at-decision-time-9-dec) | The species prior stays at full strength at decision time |
| [R6](#r6-on-the-expanded-set-a-pass-keeps-the-trainers-default-length-9-dec) | On the expanded set a pass keeps the trainer's default length |
| [R7](#r7-the-three-new-sources-enter-the-naming-run-together-9-dec) | The three new sources enter the naming run together |
| [R8](#r8-not-run-in-the-expanded-data-runs-hierarchical-draws-temperature-balanced-draws-ultrasound-rate-mix-9-dec) | Not run in the expanded-data runs: hierarchical draws, temperature-balanced draws, ultrasound rate mix |
| [R9](#r9-runs-launch-with-the-loaders-worker-status-check-at-02-s-the-arithmetic-is-unchanged-9-dec) | Runs launch with the loader's worker status check at 0.2 s; the arithmetic is unchanged |
| [R10](#r10-two-seed-average-as-a-possible-naming-model-10-dec) | Two-seed average as a possible naming model |
| [R11](#r11-training-stays-on-this-machine-10-dec) | Training stays on this machine |
| [R12](#r12-a-third-seed-of-each-condition-xd_n1c-then-xd_c2-10-dec) | A third seed of each condition: xd_N1c, then xd_C2 |
| [R13](#r13-more-seeds-join-the-naming-average-on-the-measured-step-from-two-members-to-three-10-dec) | More seeds join the naming average on the measured step from two members to three |
| [R14](#r14-recipe-variants-judged-on-the-inaturalist-dev-set-with-fold-1-val-as-a-guard-10-dec) | Recipe variants judged on the iNaturalist dev set, with fold-1 val as a guard |
| [R15](#r15-weather-station-temperatures-label-extra-rows-for-the-temperature-network-in-one-arm-10-dec) | Weather-station temperatures label extra rows for the temperature network, in one arm |
| [R16](#r16-temperature-from-the-expanded-naming-backbone-in-one-arm-10-dec) | Temperature from the expanded naming backbone, in one arm |
| [R17](#r17-a-cricket-readings-head-for-temperature-judged-on-cricket-val-with-an-all-class-guard-10-dec) | A cricket readings head for temperature, judged on cricket val with an all-class guard |
| [R18](#r18-noise-mixing-reopened-on-fold-1-val-after-its-seed-0-stop-post-hoc-10-dec) | Noise mixing reopened on fold-1 val after its seed-0 stop, post hoc |
| [R19](#r19-noise-mixing-one-deciding-seed-judged-alone-11-dec) | Noise mixing, one deciding seed judged alone |
| [R20](#r20-weather-station-labels-read-through-nz4s-posterior-on-fresh-seeds-12-dec) | Weather-station labels read through NZ4's posterior, on fresh seeds |
| [R21](#r21-an-out-of-fold-pass-over-the-training-recordists-measures-worst-cases-12-dec) | An out-of-fold pass over the training recordists measures worst cases |
| [R22](#r22-station-labels-on-lossy-inaturalist-files-at-full-dose-aligned-to-the-fold-1-level-13-dec) | Station labels on lossy iNaturalist files at full dose, aligned to the fold-1 level |
| [R23](#r23-species-tempered-draws-judged-on-the-out-of-fold-set-13-dec) | Species-tempered draws judged on the out-of-fold set |
| [R24](#r24-no-temperature-run-from-the-data-on-disk-tw23-stays-beside-a-four-seed-read-13-dec) | No temperature run from the data on disk; TW23 stays beside a four-seed read |
| [R25](#r25-no-distillation-the-release-runs-the-six-networks-13-dec) | No distillation: the release runs the six networks |
| [R26](#r26-a-difference-loss-inside-station-cells-with-half-the-cells-held-out-to-read-tracking-13-dec) | A difference loss inside station cells, with half the cells held out to read tracking |
| [D1](#d1-raw-audio-stays-off-disk-standing) | Raw audio stays off disk |
| [D2](#d2-no-val-or-test-leakage-into-new-training-data-9-dec) | No val or test leakage into new training data |
| [D3](#d3-naming-network-trains-on-recordings-without-a-temperature-label-9-dec) | Naming network trains on recordings without a temperature label |
| [D4](#d4-new-audio-from-inaturalist-and-bioacoustica-first-9-dec) | New audio from iNaturalist and BioAcoustica first |
| [D5](#d5-licences-allowed-for-training-data-9-dec) | Licences allowed for training data |
| [D6](#d6-lossy-files-accepted-for-the-naming-network-9-dec) | Lossy files accepted for the naming network |
| [D7](#d7-class-list-stays-at-the-current-203-species-9-dec) | Class list stays at the current 203 species |
| [D8](#d8-temperature-labels-drop-non-measurements-keep-caged-9-dec) | Temperature labels: drop non-measurements, keep caged |
| [D9](#d9-sampling-tempered-versions-only-9-dec) | Sampling: tempered versions only |
| [D10](#d10-inaturalist-capped-at-200-files-per-species-9-dec) | iNaturalist capped at 200 files per species |
| [D11](#d11-second-dev-set-of-held-out-inaturalist-observers-9-dec) | Second dev set of held-out iNaturalist observers |
| [D12](#d12-leak-rules-for-sources-where-the-uploader-is-a-login-9-dec) | Leak rules for sources where the uploader is a login |
| [D13](#d13-fingerprint-recall-under-99-run-at-measured-recall-and-report-misses-9-dec) | Fingerprint recall under 99%: run at measured recall and report misses |
| [D14](#d14-bioacoustica-rows-with-no-person-out-fer-willemse-in-9-dec) | BioAcoustica: rows with no person out, Fer Willemse in |
| [D15](#d15-low-rate-and-very-short-files-left-out-9-dec) | Low-rate and very short files left out |
| [D16](#d16-unused-xeno-canto-rows-added-as-a-subset-9-dec) | Unused xeno-canto rows added as a subset |
| [D17](#d17-bioacoustica-temperature-labels-9-dec) | BioAcoustica temperature labels |
| [D18](#d18-fingerprint-design-sign-of-the-double-difference-9-dec) | Fingerprint design: sign of the double difference |
| [D19](#d19-files-described-as-altered-audio-left-out-9-dec) | Files described as altered audio left out |
| [D20](#d20-museum-tapes-speech-avoiding-60-s-span-flagged-windows-dropped-9-dec) | Museum tapes: speech-avoiding 60 s span, flagged windows dropped |
| [D21](#d21-fingerprint-hits-against-two-different-held-out-recordings-9-dec) | Fingerprint hits against two different held-out recordings |
| [D22](#d22-same-outing-rule-falls-back-to-the-country-9-dec) | Same-outing rule falls back to the country |
| [D23](#d23-removal-does-not-pass-along-account-links-9-dec) | Removal does not pass along account links |
| [D24](#d24-duplicate-audio-among-the-new-files-9-dec) | Duplicate audio among the new files |
| [D25](#d25-species-names-mapped-through-the-gbif-backbone-9-dec) | Species names mapped through the GBIF backbone |
| [D26](#d26-deferred-bioacoustica-files-stay-unfetched-9-dec) | Deferred BioAcoustica files stay unfetched |
| [D27](#d27-name-rule-given-name-plus-initials-cyrillic-and-greek-name-groups-9-dec) | Name rule: given name plus initials, Cyrillic and Greek, name groups |
| [D28](#d28-files-close-to-a-held-out-recording-go-on-their-own-9-dec) | Files close to a held-out recording go on their own |
| [D29](#d29-inaturalist-accounts-tied-to-training-are-not-dev-accounts-9-dec) | iNaturalist accounts tied to training are not dev accounts |
| [D30](#d30-fingerprint-links-need-a-score-of-030-or-agreeing-date-and-place-9-dec) | Fingerprint links need a score of 0.30 or agreeing date and place |
| [D31](#d31-the-selection-stays-frozen-9-dec) | The selection stays frozen |
| [D32](#d32-bioacoustica-thermometer-fields-9-dec) | BioAcoustica thermometer fields |
| [D33](#d33-cap-of-200-and-dev-limit-of-30-counted-at-cache-build-9-dec) | Cap of 200 and dev limit of 30 counted at cache build |
| [D34](#d34-spectrogram-shards-deleted-after-cache-verification-9-dec) | Spectrogram shards deleted after cache verification |
| [D35](#d35-frozen-reruns-never-stop-on-a-late-file-9-dec) | Frozen reruns never stop on a late file |
| [D36](#d36-rules-added-after-the-freeze-apply-to-late-rows-only-9-dec) | Rules added after the freeze apply to late rows only |
| [D37](#d37-dev-evaluation-excludes-recordings-tied-to-training-9-dec) | Dev evaluation excludes recordings tied to training |
| [D38](#d38-late-rows-scored-against-every-held-out-fingerprint-10-dec) | Late rows scored against every held-out fingerprint |
| [D39](#d39-bioacoustica-thermometer-recordings-not-used-for-temperature-10-dec) | BioAcoustica thermometer recordings not used for temperature |
| [D40](#d40-expanded-set-and-xd_n1-are-the-current-naming-data-and-network-10-dec) | Expanded set and xd_N1 are the current naming data and network |
| [D41](#d41-new-audio-only-from-sources-that-allow-ai-training-10-dec) | New audio only from sources that allow AI training |
| [D42](#d42-late-rows-go-in-caches-of-their-own-unused-by-any-network-yet-10-dec) | Late rows go in caches of their own, unused by any network yet |
| [D43](#d43-d41-in-code-a-host-passes-a-gate-before-any-fetch-10-dec) | D41 in code: a host passes a gate before any fetch |
| [D44](#d44-a-duplicate-filter-for-new-data-held-training-data-stays-unchanged-10-dec) | A duplicate filter for new data; held training data stays unchanged |
| [D45](#d45-in-house-temperature-labels-sit-beside-the-typed-column-unread-by-training-10-dec) | In-house temperature labels sit beside the typed column, unread by training |
| [D46](#d46-sourcing-stops-open-data-runs-out-under-d41-10-dec) | Sourcing stops: open data runs out under D41 |
| [P1](#p1-docs-are-technical-only-standing) | Docs are technical only |
| [P2](#p2-online-account-to-person-outputs-stay-out-of-the-repository-9-dec) | Online-account-to-person outputs stay out of the repository |
| [P3](#p3-invented-names-in-tests-comments-and-examples-10-dec) | Invented names in tests, comments and examples |
| [P4](#p4-writing-style-checked-in-the-test-suite-10-dec) | Writing style, checked in the test suite |
| [P5](#p5-one-wording-across-the-texts-14-dec) | One wording across the texts |

## Evaluation

### E1. Development set is fold-1 val; test sets stay locked (standing)

- **Chosen:** every comparison, checkpoint choice and design decision uses fold-1 val (794 scored recordings, 59
  recordists, none in train). The iNaturalist dev set (D11) is a second development set for naming under E5, for
  recipe variants (R14) and for seed counts (R13); fold-1 val stays the main measure and guards every variant. Fold-1
  test and ECO-test serve once, at the end.
- **Given up:** a larger or cleaner development set. Val is more than half one recordist (Poveda, 443 recordings), and
  48 of its 91 species have a single recordist.
- **Why:** a test set that has guided decisions no longer measures accuracy on new recordists.
- **Reopen if:** another recordist-disjoint development set becomes available (D2).

### E2. Main measures (standing)

- **Chosen:** species-balanced top-1 for naming, recordist-balanced error for temperature. Report pooled measures
  beside them; they lean on Poveda. R14 may adopt a recipe variant on unit-balanced top-1 of the iNaturalist dev
  set, with species-balanced top-1 on fold-1 val as its guard; record such a variant as not shown on the main
  measure.
- **Why:** the networks are for any species and any recordist, not for the most common ones.

### E3. What counts as a difference (9 Dec)

- **Chosen:** a difference counts only with a recordist bootstrap range that excludes zero, the same sign without
  Poveda, and the same sign in a second population or seed. Most results are therefore description.
- **Why:** two seeds of one recipe differ by about 0.21 °C for temperature, more than most effects tested. For naming,
  C1 (the species recipe at seed 1) minus species_s0 on fold-1 val (794 recordings, paired recordist bootstrap, 2,000
  draws; experiments/expand_data/seed_gap_naming.json):
  - species-balanced top-1 -0.4 points (60.4 against 60.7, range -4.2 to +6.0), about 10 points wide;
  - pooled -0.5 (69.9 against 70.4, range -3.0 to +4.0); recordist-balanced +1.5 (72.0 against 70.5, range -7.0 to
    +9.6);
  - top-5 +1.8 (86.0 against 84.3, range +0.8 to +4.0): two seeds of one recipe can give a range that excludes zero,
    which is what the second-seed condition is for.
  - This replaces a preliminary 2.9 points taken from two joint networks.
  - A within-cell range whose cells come from fewer than 2 bootstrap units decides nothing: in the val dry run one
    recordist holds every exp1_fold1 cell and the range collapses to a point.
- **Reopen if:** more seeds measure the seed gaps more tightly.

### E4. Unsuccessful experiments show limits of the method, not the data (9 Dec)

- **Chosen:** a method that does not help shows a limit of that method under those conditions. Docs state what they
  measure, with what method, on what population.

### E5. A data change has three outcomes (9 Dec)

- **Chosen** (fixed before the runs in experiments/expand_data/PLAN.md): final pass against final pass on fold-1 val,
  paired recordist bootstrap, 2,000 draws. d is the mean of the matched seed pairs' differences (new minus control),
  with the paired bootstrap of that mean.
  - **Shown better:** naming d of +2.0 points or more in species-balanced top-1, or temperature d of -0.10 °C or lower
    in recordist-balanced error; the range excludes zero, every pair has the same sign, and the sign holds without
    Poveda. The new network replaces the old.
  - **Kept for coverage, naming:** d of -1.0 or more with the range not wholly below zero; on the iNaturalist dev set
    (D11, recordist-balanced top-1) a win with a range excluding zero in each seed pair; on its lossless files a
    positive mean with a range excluding zero. Both dev conditions use species_s0's prior on both networks, so class
    counts alone cannot meet them.
  - **Kept for coverage, temperature:** d of 0 °C or less and the range not wholly above zero, on fold-1 val alone.
  - When kept, the expanded set and its seed-0 network become current, recorded as "used, not shown better on
    xeno-canto val".
  - **Rejected:** anything else, or a range wholly on the worse side after the first seed pair. The old network
    stays and the audio stays on disk.
- **Given up:** a shown gain on fold-1 val as the only way in. Estimated rates at which "kept" admits a worse network,
  from a run-pair spread of 2.5 points (a rough figure from the preliminary 2.9-point gap; the one measured pair in E3,
  -0.4 with range -4.2 to +6.0, neither confirms nor replaces it) and the 0.21 °C seed gap:
  - naming truly 2 points worse, about 29% if it meets the dev conditions; 3 points worse, about 13%;
  - temperature 0.10 °C worse about 30%, 0.20 °C worse about 15%, no change about half the time.
- **Why:** fold-1 val is narrow (E1) and the seed gap exceeds most effects (E3), so a change that widens coverage (more
  recordists, phone recordings, thermometer labels) can be real and not show there. The dev conditions need the gain
  outside xeno-canto, on lossless files, with class counts fixed, so a codec, source or class-count cue cannot meet
  them.
- **Limit:** the dev conditions assume controls that never train on the dev set's source, and xd_N1 and its seeds
  do. A further data retrain first rewrites them (a held-out part of the new audio's recordists, on the classes that
  gained) and needs at least 20 thin classes (under 100 training recordings; 149 of the 203) at 20 recordings each by
  recordist names new to the project, at least 10 of them from 3 or more such names. No listed archive reaches it
  (D4, D46).
- **Reopen if:** more seeds tighten the spread (E3), or a recordist-disjoint set with thermometer labels gives
  temperature a second dev set.

### E6. Spread beside every average, and the targets (12 Dec)

- **Chosen:** every headline average comes with its best and worst cases (experiments/spread).
  - Naming: top-1 per species over species with 20 or more val recordings, the same over 5 or more, top-1 by training
    recordings of the true species, and top-1 by confidence.
  - Temperature: error percentiles, the share within 3 and 5 °C, error by true-temperature band, and per recordist.
  - **Targets:** naming top-1 above 90% with every species of 20 or more val recordings at 85% or above; temperature
    error well under 3 °C in every band. NZ4 has 11 of 16 such species at 85% or above and v3_s0 errs 6.7 to 9.2 °C
    below 16 °C and at 32 °C or above.
- **Given up:** a floor over all 91 val species. 48 have fewer than 5 val recordings, where one recording moves a
  species by 20 points or more.
- **Why:** 78.8% top-1 covers a species at 0 of 28, and 3.06 °C covers errors of 7 to 9 °C at the ends of the range.
- **Reopen if:** a larger development set gives more species 20 recordings.

## Networks

### N1. Two networks: one names species, one predicts temperature (8 Dec)

- **Given up:** one joint network, which is simpler to ship.
- **Why:** naming alone scores 65.2% against 54.7% for the joint network on the same data
  (experiments/split_networks). The temperature loss pulls hard on the shared layers (experiments/diagnostics), and
  halving it raises the joint network's naming by 4.1 points (T3, one seed).
- **Reopen if:** evidence shows a shared backbone with separate heads matching both.

### N2. Temperature passes through the species probabilities (standing)

- **Chosen:** T = species intercept + species slope applied to 16 shared readings.
- **Given up:** any path from the audio to temperature that bypasses the species. A hedged species guess pulls the
  prediction toward the mean, and the within-species slope is weak (0.19 to 0.23).
- **Why:** species identity explains most of the temperature a song can tell, and the readout stays interpretable.
  A better namer's posterior in v3_s0's reader does not help (experiments/temp_posterior):
  - xd_N1's posterior gives 3.134 against 3.059 recordist-balanced, +0.075 (range -0.175 to +0.373); xd_N1b's
    +0.073; tm_T0's readings +0.110 and +0.120.
  - The true species is worse too (+0.120): a one-hot posterior applies the full species slope and loses inside 21 to
    30 °C. The readings train against the reader's own hedged posterior.
- **Not run (12 Dec):** a reader trained on NZ4's posterior. v3_s0's reader already trains on near-true species (last
  pass train error 0.890 degC through its posterior, 0.876 through the true species), and val error barely moves
  with the posterior (NZ4 -0.023, true species +0.120). Out-of-fold NZ4 posteriors cost about 94 GPU-hours. The gap
  from 0.89 on train to 3.4 on val comes from 26 label recordists, and a posterior adds none; R20 tests more of them.
- **Reopen if:** a direct path from the audio to temperature beats it, or out-of-fold naming posteriors exist.

### N3. Backbone: the ImageNet ResNet-18 stays (9 Dec)

- **Chosen:** the ImageNet ResNet-18 on the project's own 0 to 22 kHz input. Do not fine-tune PANNs Cnn14
  (pretrained on AudioSet) or download fold-1 raw audio again. Skip a ResNet-34: nothing predicts its effect on the
  dev set (R14), and one seed pair there cannot tell +0.75 points from nothing.
- **Excluded on purpose:** models pretrained on xeno-canto (BirdNET, Perch, BioLingual). Their pretraining sees the
  project's val and test recordings.
- **Why** (frozen linear probes, fit on fold-1 train, scored on fold-1 val; experiments/pretrained_probe):
  - On equal log-mel input the two tie. Cnn14 minus ResNet-18: +0.3 pooled (range -5.1 to +2.9), -2.6
    species-balanced (-7.4 to +0.7), -7.0 recordist-balanced (-16.9 to +1.8).
  - Cnn14's input stops at 14 kHz. Against the ResNet-18 on the project's input it is 9.7 lower pooled (-14.3 to
    -4.9) and 12.7 lower species-balanced (-17.3 to -8.9); on the 34 val species singing mainly above 14 kHz it names
    5.3% against 33.5%.
  - On native ECO-train audio: 21.3% against 23.7% pooled (-2.4, range -5.3 to +1.7).
  - AudioSet comes from YouTube, and nothing can check it for copies of the project's recordings.
- **Given up:** whether a fine-tuned Cnn14 would beat the fine-tuned ResNet-18; a frozen probe cannot show it.
- **Reopen if:** an audio-pretrained model reaches 22 kHz with training data shown to exclude val and test; or a
  larger backbone gets an estimate of its dev-set effect, or nothing with one remains to run. The naming gap to new
  recordists persists after the expansion: 99% of training recordings named against 73.2% pooled on val (99.9% and
  70.4% before).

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
- **Given up:** Open-Meteo (its API hosts disallow every agent) and NASA POWER (disallows /api/ and one AI crawler
  user agent) (D41).
- **Reopen if:** a network beats the blend on the same subset.
- **Settled, 13 Dec:** the release takes no place, date or hour, as an optional input or otherwise. The goal is a
  network that reads species and temperature from the song, and a lookup departs from it.

### N5. Scope: all 203 classes stay, with crickets as the headline group; the scope widens as data allows (10 Dec)

- **Read** (train, fold-1 val and iNaturalist dev rows; no locked label read):
  - 190 of the 203 classes are European by where most of their recordings come from, 7 Asian, 4 North American.
  - In the 30 cricket classes (Gryllidae, Trigonidiidae, Gryllotalpidae: 4,287 train recordings from 908 recordists)
    xd_N1 scores 78.4 species-balanced on val and 81.3 on dev (all classes 63.6 and 75.9). v3_s0 scores 2.71 degC
    against the species-mean baseline's 2.82; the typed labels' within-species slope against the weather station is
    0.84 (all classes 0.58, Acrididae 0.34).
  - In Oecanthus (4 classes) v3_s0 scores 2.12 against 2.84 (-0.72, range -1.39 to +0.01).
  - Masking v3_s0's guess to the cricket classes changes nothing (2.72 against 2.71, +0.02, range -0.08 to +0.11;
    Oecanthus 2.10), and the true species gives 2.78. A cricket readout needs readings trained on cricket rows
    (experiments/scope/temperature_mask.json, paired recordist bootstrap).
  - Song rate is close to linear in air temperature for tree and field crickets (Dolbear 1897; Walker 1962, 1975;
    Doherty 1985; Martin, Gray and Cade 2000); grasshopper song follows thoracic temperature.
- **Chosen:** the networks keep all 203 classes. The 30 cricket classes are the headline group: report results for
  them as well as for all classes, lean sourcing toward them, and Oecanthus is the headline temperature subset.
  Aims inside the group, not adoption bars: naming 85 on val and 88 on dev, at most 1% of other species accepted into
  the group, temperature MAE 2.2 degC or less with a within-species slope of 0.6 or more.
- **Given up:** a North American scope (4 classes; new audio would need a source D41 allows), and a cricket-only
  network, which would drop naming for 173 classes.
- **Why:** crickets are where both networks can be good with the data held, and keeping all classes loses nothing.
- **Reopen if:** sourcing widens the headline group (a second family, or a region), or a cricket-only head beats the
  full network inside the group.

### N6. Place and season stay outside the naming network (12 Dec)

- **Finding** (experiments/geo_prior): a prior from training metadata (0.05 for species with no training recording
  within 500 km, times the month share to the power 0.5) moves NZ4 from 78.8 to 80.1 top-1 on val (+1.3, range +0.0
  to +2.8) and from 89.3 to 92.1 on dev (+2.8, +0.9 to +5.0). Where the true species has no training recording within
  500 km it lowers top-1: 67.0 to 65.9 on val (88 recordings) and 90.9 to 81.8 on dev (22).
- **Chosen:** report it as a reference line beside the audio score, with the in-range and out-of-range rows. NZ4's
  audio-only score stays the headline and no adoption rule applies.
- **Given up:** about 1 point for a caller who supplies coordinates and a date.
- **Why:** the variant is the best of ten, picked after reading both sets; cross-picked it reads +1.2 on val (-0.4 to
  +2.8) and +1.0 on dev (+0.1 to +2.8). It penalises a species recorded outside its training range, and neither set
  holds many such recordings.
- **Reopen if:** a development set from regions outside the training range exists, or the out-of-fold pass (R21)
  holds enough out-of-range recordings to judge it.
- **Reopened on the out-of-fold set, 13 Dec** (`experiments/geo_prior/out_of_fold.json`): the same fixed variant,
  each fold's prior from that fold's training recordings. Floor measure +1.85 points (range +1.10 to +2.35), pooled
  68.0 to 70.2, floor species at 85% from 16 to 23. On 836 recordings whose true species has no training recording
  within 500 km, 54.1 to 43.9. The gain holds and so does the out-of-range loss, larger than on val or dev. It stays
  a reference line and audio alone is the headline.
- **Settled, 13 Dec:** the release takes no place or date, as an optional input or otherwise (N4).

### N7. The release package repeats the inference code and holds it to the reads on record (13 Dec)

- **Chosen:** `chirp_thermometer/` runs NZ4 and TW23 from one local audio file and imports nothing from `model/` or
  `data/`. `tools/export_release.py` loads each of the six runs through the scorer's own route and saves plain
  tensors with a manifest of hashes in `data/.cache/release/v1/`. `tools/release_parity.py` compares the package
  with the reads on record, stage by stage.
  - `predict(path)` and `python -m chirp_thermometer FILE` return the likeliest species with probabilities, the
    temperature, a low-confidence flag under a top probability of 0.5, and warnings.
  - Fold-1 val, from cache rows: the package's own outputs read 78.8, 72.6 and 2.801.
  - Dev, from audio: the 452 iNaturalist dev recordings on disk match the caches at every stage. Decode, windows
    and song statistics match exactly, logits within 1e-4, temperature within 2e-4 degC.
- **Given up:** one copy of the code. The package repeats `model/flagship.py`, `model/cache_v3.py`,
  `data/prepare_data.py` and `data/song_rule.py`. `chirp_thermometer/sources.json` holds each file's sha256; tests
  compare with the live originals while the hashes match and with stored outputs always. An edit to an original
  leaves the package on the released behaviour until the next export.
- **Limits in code:** local files only; the first 60 s; no place, date or hour (N4, N6); no speech scan.
  - Refusals with a reason code: no such file, unreadable, no ffmpeg, a declared rate above 500 kHz, under 5 s of
    audio, no song window.
  - Warnings: a lossy codec, a native rate under 44.1 kHz, a file longer than the read, an ffmpeg other than the
    manifest's.
- **Not shown:** the front end on val's own audio, which stays off disk (D1); native rates under 44.1 kHz; more
  than two channels; other ffmpeg versions; other machines.
- **Why:** an import from the training code ties a release to a tree that keeps changing and to its caches. A copy
  held to stored outputs fails a test when it drifts.
- **Reopen if:** a release needs one set of weights (R25), or a hosted surface: a local playlist file can name
  another local file, so a hosted surface needs a container allow-list first.

## Training recipe

### R1. Both networks keep the current recipe (9 Dec)

- **Chosen:** stages of 4, 4 and 10 passes, final-pass weights.
  - Six alternatives screened in experiments/train_method (no middle stage, an adaptive learning rate, joint training
    from the start, half-weight temperature loss, one continuous schedule, species-tempered draws throughout) all have
    ranges including zero: inconclusive, not shown worse.
  - A network stopped after stage 1 scores like the final one on fold-1 val (+0.8 species-balanced, range -2.5 to
    +4.5) but lower on the dev set (-1.9; two-seed averages -4.0, range -6.6 to -1.3; experiments/naming_checks/evidence.md,
    section 1), so the run length stays.
- **Given up:** the possible small gains inside those ranges.
- **Reopen if:** a variant passes R14, or the data or backbone changes enough to re-tune the schedule.

### R2. No early stopping or checkpoint picking (9 Dec)

- **Chosen:** none; use the final pass. Cross-fitted gain is positive in 2 of 5 temperature runs and 1 of 2
  species runs.
- **Given up:** 0.14 to 0.24 °C in the two runs that overfit late.
- **Why:** it costs the other runs, and a rule that helps only sometimes adds a way to overfit val.
- **Reopen if:** a new recipe peaks early and drifts in every run.

### R3. Untested training changes (9 Dec)

- **Chosen:** not run, recorded as untested: reduce-on-plateau for naming (S2), a 6.25 times higher learning rate,
  dropout 0.2 with weight decay 0.05 (S4), and a sweep of the sampling exponent alpha.
- **Why:** the measured failure is transfer to new recordists: 99% of training recordings named against 73.2% on val
  (99.9% and 70.4% before the expansion), and from the end of stage 1 to the final pass the log probability of the
  true val species falls by 0.21 and 0.26 nats. On the dev set more fitting helps (R1), so none of the four has a
  mechanism on the only set that could evaluate it (R14). One alpha comparison exists: 0.5 throughout against 0.5
  then 1.0, -0.5 points, inside the seed gap.
- **Reopen if:** a development set for thin classes exists.

### R4. No ensemble for now (9 Dec)

Superseded by R10, R12 and R13: no average of networks is the naming model. Evidence:
experiments/ensembles/README.md.

### R5. The species prior stays at full strength at decision time (9 Dec)

- **Why:** weakening it moves species-balanced top-1 by under 1 point and not reliably (experiments/cheap_reads).

### R6. On the expanded set a pass keeps the trainer's default length (9 Dec)

- **Chosen:** a pass is as many windows as the train set holds. On the expanded set (about 117,000 windows) a run
  draws each recording about as often as the control does (28 against 31 times), and takes about 1.6 times the
  control's optimiser steps.
- **Given up:** a step-matched control. "More steps" is a named confound in any gain over the controls, bounded by
  species_s0's final train top-1 (0.992) and by C1's val curve: 70.0% pooled at the sixth pass of the last stage and
  68.3% at the tenth and last, so not rising.
- **Why:** a shorter pass would draw each recording less often than the control does, which is a different change.
  The confound does not touch E5's decision on which network stays.
- **Reopen if:** a claim needs the data's share separated from the step count.

### R7. The three new sources enter the naming run together (9 Dec)

- **Chosen:** one run per seed (N1 and N1b in experiments/expand_data/PLAN.md) adds the three sources at once. As
  built: 4,454 iNaturalist recordings from 1,382 recordist units (1,406 accounts), 981 BioAcoustica recordings from 17
  units and 1,634 xeno-canto recordings from 41 units, 7,069 beside the controls' 10,507. The xeno-canto part comes
  from the frozen rerun, which sees 1,690 of the 2,035 rows and selects 1,652 (D31, D35). The listings suggested
  about 5,500 iNaturalist recordings from 1,530 observers and 940 BioAcoustica.
- **Given up:** a measured share for each source.
- **Why:** the three are one change (more recordings and recordists of the same species); single-source runs would be
  three runs per seed for the same decision.
- **Reopen if:** E5 rejects a bundle and the per-species comparison points at one source.

### R8. Not run in the expanded-data runs: hierarchical draws, temperature-balanced draws, ultrasound rate mix (9 Dec)

- **Chosen:** none of these runs in the expanded-data runs; first evaluate the data alone against a control per
  seed. D9 governs any draw added later. Evidence: experiments/naming_checks/evidence.md, section 3.
  - **Hierarchical draws** (species, then recordist): worked out on 60 recordists; the expanded set has about 1,650.
    Reopen after recomputing the table on it.
  - **Temperature-balanced draws:** best case 0.16 °C, inside the 0.21 °C seed gap (E3). Reopen on a tighter
    measure of the seed gap.
  - **Ultrasound cut-off mix:** the new data moves the as-recorded 44.1 or 48 kHz share of training from 31% to about
    52% (val 71%), and low-rate val recordings do not score lower: 44.1 or 48 kHz 75.0% (81.0% without Poveda), 96 kHz
    84.7%, above 96 kHz 59.3% (two recordists hold 116 of the 145).
  - **Tempered recordist draws:** species whose training recordings concentrate in one recordist score 46.1%
    against 59.0% (difference range -33.9 to +8.3), and only fold-1 val could evaluate the variant (R14).

### R9. Runs launch with the loader's worker status check at 0.2 s; the arithmetic is unchanged (9 Dec)

- **Chosen:** expanded-data runs set torch's worker status check interval
  (`torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL`) to 0.2 s in place of 5 s, in the launch line before importing
  the trainer. C1 and earlier runs launch without it.
- **Measured:** the default costs about 86 s per pass waiting for loader workers to shut down. On a 3-batch check the
  loss matches to the last digit with and without it. 96% of a training step is the forward pass, the backward pass
  and the optimiser on the GPU.
- **Given up:** mixed precision and other changes to the arithmetic: they act on the 96% and change results.
- **Why:** E5 compares expanded-data runs with controls trained on the present arithmetic (species_s0, C1, T0,
  v3_s0). A setting that changes no number keeps those pairs valid.
- **Reopen if:** a new control pair trains anyway, or the loader becomes a measurable share of a step.

### R10. Two-seed average as a possible naming model (10 Dec)

Superseded by R12 and R13 (the two-seed average misses its bar; xd_N1 stays, D40). Rule and results:
experiments/ensembles/README.md, experiments/ensembles/pair_results.json, experiments/naming_checks/evidence.md.

### R11. Training stays on this machine (10 Dec)

- **Chosen:** every run trains on one local GPU, one at a time.
- **Given up:** several seeds or recipes at once, and backbones larger than N3's.
- **Why:** E3 and E5 pair a run with a control trained on the same device and arithmetic (R9). A move would mean
  training species_s0, C1, T0, v3_s0, xd_N1, xd_N1b and xd_N1c again first. The open questions are about data,
  answered with a handful of runs, and the caches fit on local disk.
- **Reopen if:** controls would need retraining anyway (many seeds per condition, or a larger backbone), or local
  disk cannot hold the caches. R13 allows up to six seeds without retraining a control, and trains none.

### R12. A third seed of each condition: xd_N1c, then xd_C2 (10 Dec)

- **Chosen:** seed 2 of the expanded recipe (xd_N1c, on xd_N1's caches), then seed 2 of the control recipe (xd_C2,
  fold-1 train and ECO-train), each compared with its matched seed.
- **Rule, fixed before either run starts:** d becomes the mean of three matched-seed differences (E5). D40 stands
  whatever the result.
  - d of +2.0 or more with a range excluding zero, all three pairs positive and the same sign without Poveda: D40's
    "shown better" loses its caveat. A range including zero: relabel D40 "kept for coverage".
  - The three-seed average of the expanded networks becomes the naming model if it beats xd_N1 by 2.0 points or more
    species-balanced with a range excluding zero, the same sign without Poveda, and a positive difference against each
    other member (R10's method).
- **Given up:** this slot for a recipe change (R3, R8). The 345 xeno-canto rows that arrived after the first frozen
  rerun stay out, so no seed mixes with a change of data.
- **Why:** d's range sits on the bar with two pairs (D40), and averaging two seeds gives +3.4 points species-balanced
  over one network in the expanded condition and +3.8 in the control (R10).
- **Result** (experiments/expand_data/screen_N1c.json, experiments/ensembles/pair_results3.json; species-balanced top-1
  on fold-1 val, 2,000 paired recordist draws):
  - Seed-2 pair: xd_N1c 65.7 against xd_C2 59.9, +5.8 (range +1.3 to +11.0). d over the three pairs (+2.8, +4.3,
    +5.8) is +4.3 (range +0.9 to +8.5), +5.6 without Poveda (+0.3 to +9.6). D40's "shown better" holds without its
    caveat.
  - Three-seed average 67.8 against xd_N1's 63.6: +4.3 (range -0.6 to +5.0), +1.8 without Poveda (-1.5 to +3.7);
    against xd_N1b +3.2, against xd_N1c +2.1. Not met: xd_N1 stays the naming network of record.
  - Dev set (species_s0's prior, unit-balanced; dev_scores6.json): average 86.9, xd_N1 86.1 (+0.8, range -1.3 to
    +3.2); expanded average minus control average +28.4 (+22.5 to +34.5).
- **Reopen if:** superseded by R13, which sets the number of further seeds. It gives none, so this bar gets no
  second evaluation.

### R13. More seeds join the naming average on the measured step from two members to three (10 Dec)

- **Chosen** (rule fixed before evaluating the measurement): the number of further full-length seeds of the
  expanded recipe follows the step from two members to three in the expanded condition (the three-seed average minus
  the mean of the three two-seed averages), species-balanced on fold-1 val and unit-balanced on the dev set.
  - +0.5 or more on val and +0.25 or more on dev: three seeds (3, 4, 5). Positive on both but under that: one seed
    (3). Otherwise none. Measure the control condition's step for the record only.
  - Leave a member out only if its val score is more than 3.3 points and its dev score more than 1.9 points below
    the mean of the three finals.
  - The larger average faces R12's bar again, recorded as a second evaluation of it, and must also not be lower than
    xd_N1 on dev (or than a current three-seed average on val and dev). If it misses: the seeds stay on disk, train
    no further seed, and record "not adopted: range includes zero".
- **Result** (experiments/naming_checks/step_expanded.json): the step is +1.46 species-balanced on val (range -0.96 to
  +2.90; +1.70 without Poveda) and -0.72 unit-balanced on dev (range -2.05 to +0.54). Members score 86.1, 85.8 and
  87.0 on dev, the mean of the pairs 87.67 and the three together 86.94. The dev step is below zero, so no
  seed trains.
- **Why:** averaging has a known direction, and nothing else tested adds as much (R12). It meets the bar in the
  control condition only (+3.6, range +0.8 to +6.4; expanded +3.5, range -1.7 to +4.1).
  - A fit of G(1 - 1/K) at two members predicts +1.0 to +1.3 on val and +0.5 on dev for the third member. The one
    curve past two members on disk (four control-data networks, three sharing a seed) gives +0.65 for the third (range
    -0.4 to +1.7; fit +0.94) and +0.10 for the fourth (range -0.4 to +2.0; fit +0.47).
  - The thresholds are half the fit. The step's sd is near 0.6 points on val, and 0.7 to 1 from three members on.
- **What the bar has done:** the average of all six naming networks on disk scores 69.1 against xd_N1's 63.6, +5.5
  (range -0.4 to +6.6): not met, and 85.7 on dev where the two expanded seeds score 87.5. Averages of two to four
  control-data networks meet it against species_s0 with lower ends of +0.1 to +1.1.
- **Given up:** six (or four) times the inference of one network; these runs for a recipe variant (R14); shorter
  members. A second seed stopped after stage 1 adds +3.1 and +0.8 on val and +1.5 and +0.7 on dev where a full one
  adds +3.5 and +2.4, +1.4 and +1.7, at the same inference cost.
- **Evidence:** experiments/naming_checks/evidence.md, sections 2 and 9.
- **Reopen if:** an average becomes the model or a release (then weigh distilling it); training runs become the
  scarce cost (then evaluate short members: two finals plus a third seed's stage-1 pass against two finals plus its
  final, three rotations, holding at half the full member's step on val and dev); or a seventh member comes under
  consideration (the fit puts it at +0.14 to +0.18 on val).

### R14. Recipe variants judged on the iNaturalist dev set, with fold-1 val as a guard (10 Dec)

- **Chosen** (rule fixed before any variant runs): a variant changes one thing against xd_N1c's launch line and trains
  at seeds 0, 1 and 2 against xd_N1, xd_N1b and xd_N1c; train no control. The dev measure is unit-balanced
  top-1 as `dev_scores.npz` holds it (species_s0's prior, D37's exclude list).
  - Seed 0 first. The variant stops unless its dev difference is +1.0 point or more and its val range is not wholly
    below zero.
  - Adopt it if the mean of the three dev differences has a range excluding zero, all three are positive, and fold-1
    val d (E5) is -1.0 or more with a range not wholly below zero. Record it as "adopted on the dev set, not shown on
    xeno-canto val".
  - An adopted variant's three-seed average replaces the current model only if it is not lower in point value on dev
    and on val (R10's method); otherwise the model stays until the variant has as many seeds as the model has members.
  - Eligible: noise mixing (D9), if its probe passes, and nothing else (N3). A variant costs one run if it stops at
    seed 0 and three if it goes through.
- **What the rule does** (experiments/naming_checks/evidence.md, section 9; simulated from a dev pair sd of 1.16 and a val
  three-pair sd of 1.93):
  - It adopts a true +2 variant 45 to 49% of the time, +1 14 to 15%, +0.75 9%, and no effect 1 to 2%.
  - Seed 0 stops a variant with no effect four times in five and a true +2 variant one time in five.
  - The val guard rejects 30% of variants that do nothing on val and passes one truly 2 points worse 30% of the
    time, 3 points worse 15%.
- **Given up:** a recipe change shown on the main measure (E2). A variant may be about 2 points worse on thin classes
  (under 100 training recordings) without the guard seeing it, and this rule cannot judge a variant aimed at thin
  classes. The dev set also selects D40, so its numbers are development evidence.
- **Why:** fold-1 val needs about 5.4 points with three seed pairs and 3.5 with any number of seeds (four cases in
  five, species-balanced). The dev set detects about 2 points with the three networks already trained, and it is
  phone recordings of common species, which is most of what is online. Ask E3's conditions on it: a range
  excluding zero, the same sign in every seed, and no Poveda recording in it.
- **Reopen if:** a development set for thin classes exists, or the dev set widens.

### R15. Weather-station temperatures label extra rows for the temperature network, in one arm (10 Dec)

Superseded by R20: on fresh seeds, through NZ4's posterior, the station labels pass and form TW23.

- **Read before the arm** (N4): within species, station temperature tracks typed labels with slope 0.58 on train and
  0.64 on val, against 0.21 for v3_s0. Typed labels come from 26 train recordists.
- **Chosen:** one arm, xd_TW: T0's launch (v3 recipe, seed 1, 3.264 degC) with two extra caches,
  `data/.cache/expand/inat/wx` and `data/.cache/expand/xc/wx`, whose records carry a station label.
  - The label is the station value minus 0.40 degC (the train mean difference, station minus typed), with no slope: a
    fitted slope would shrink the within-species spread the network lacks.
  - A row qualifies only if: the station is within 50 km; the hour is an observation; the label is in 0 to 50 degC;
    the recording's time uses its own UTC offset; the source does not obscure its location; xeno-canto subset rows
    are tier A; and no link ties its unit to a fold-1 train recordist. The last condition keeps the arm a test of more
    recordists: two fold-1 recordists would otherwise carry most of the added rows, one typing labels 2.5 degC below
    the station and the other's labels looking copied from one.
  - As built (experiments/weather_labels/r15_labels.json): 539 iNaturalist rows from 194 units and 108 xeno-canto
    subset rows from 26 units, all lossless train rows. No typed value remains to check the labels against.
- **Read:** full fold-1 val with typed labels, recordist-balanced MAE, d = TW minus T0, paired recordist bootstrap
  (E5). Also: error with the true species fed in; the within-species slope; and (TW minus T0) per recording regressed
  on a train-fitted month, latitude and hour model and on its residual, to separate song from place and season.
- **Adopt:** E5's "shown better" over seed 1 and a seed-0 pair, and a residual slope whose range excludes zero. There
  is no "kept for coverage" outcome for this arm.
- **Stop:** if d is 0 or above after seed 1, nothing further runs; record the arm as rejected.
- **Given up:** a per-cache loss weight (the trainer has none; `--temp-w` also scales the fold-1 terms).
- **Reopen if:** hourly reanalysis on a host allowed under D41 becomes available, or typed labels from new recordists
  arrive.
- **Result** (experiments/weather_labels/scores_TW_pairs.json): rejected. The two-pair mean d is +0.03 degC (range
  -0.28 to +0.35); seed 1 is -0.25 and seed 0 +0.31, and the residual slope range includes zero.

### R16. Temperature from the expanded naming backbone, in one arm (10 Dec)

- **Read before the arm:** naming training helps temperature (experiments/split_networks: a temperature-only network
  is worse by +0.23 to +0.28 degC pooled, ranges excluding zero), and the temperature network's stage 1 sees only
  fold-1 train (7,594 rows, 26 recordists). xd_N1b's stage-1 end sees 17,576 rows from 1,480 recordists. Against
  it: adding ECO-train leaves temperature unchanged (+0.01), and xd_N1's posterior in v3_s0's reader does not help
  (N2).
- **Chosen:** xd_TI1. Stages 2 and 3 of the current temperature recipe at seed 1 start from
  `data/.cache/flagship/xd_N1b/passes/p03.pt` (`--init-from`, parameters only, never the `fam`, `A0` or `log_prior`
  buffers; `--passes 0,4,10`). The comparison is the temperature recipe current when it runs (T0, or xd_TW if R15
  adopts it); seed 0 starts from xd_N1's p03.pt against v3_s0 (or xd_TW0), so train no new control.
- **Confounds named and not separated:** the start uses EMA weights where T0 enters stage 2 from raw ones, fresh
  AdamW moments where T0 carries one optimiser across stages, and p03's recomputed BatchNorm statistics. Skip the
  exact control (the same `--init-from` on tm_T0/passes/p03.pt): stage 1 ends at the cosine floor, stage 2 restarts
  its warmup, and the decision is about the recipe as it would run.
- **Read:** fold-1 val, recordist-balanced MAE, d = arm minus comparison, paired recordist bootstrap (E5).
- **Stop:** if d is 0 or above after seed 1.
- **Adopt:** E5's "shown better" over both pairs: mean d -0.10 or lower, range excluding zero, both pairs negative,
  same sign without Poveda. No "kept" outcome. Simulated (a seed component of sd 0 to 0.25 included): the rule
  adopts an arm with no effect 2 to 14% of the time, a true -0.3 degC 59 to 82%.
- **Reopen if:** the trainer saves a raw-weight stage-1 end, which would allow the exact control cheaply.
- **Result** (experiments/temp_init/scores_TI1.json): seed 1 does not stop, so xd_TI0 runs. d -0.144 degC (range -0.512
  to +0.200), -0.146 without Poveda; pooled -0.102 (-0.399 to -0.007); true species -0.244; slope 0.216 against 0.190.
- **Result, seed 0** (experiments/temp_init/scores_TI_pairs.json): NOT ADOPTED; v3_s0 stays the temperature network.
  Seed 0 d +0.393 degC (range +0.073 to +0.737), worse; two-pair mean +0.125 (-0.097 to +0.352) with opposite signs
  (seed 1 -0.144). The two-seed average reads 3.123 on val against v3_s0's 3.059.

### R17. A cricket readings head for temperature, judged on cricket val with an all-class guard (10 Dec)

- **Read before the arm (N5):** inside the 30 cricket classes a decision-time mask changes nothing (+0.02) and the true
  species gives 2.78 against 2.71, so a cricket gain has to come from training.
- **Chosen:** xd_CK1. A second Linear of 16 readings for the cricket classes (Gryllidae, Trigonidiidae,
  Gryllotalpidae); the temperature readout uses the cricket readings for the posterior's cricket part and the shared
  readings for the rest, so all 203 classes keep a temperature. The code builds the head after every existing module, so with the
  flag off the shared weights at a seed are unchanged. Comparison: the temperature recipe current when it runs, at seed 1.
- **Read:** recordist-balanced MAE on cricket val (325 recordings, 28 recordists), d = arm minus comparison, paired
  recordist bootstrap, 2,000 draws.
- **Stop after seed 1:** if cricket d is 0 or above, or the non-cricket val range (469 recordings, 43 recordists) is
  wholly above zero.
- **Adopt after seed 0:** cricket mean d -0.10 or lower with a range excluding zero; both pairs negative; the same sign
  without Poveda; the cricket within-species slope not lower in point value; on non-cricket val the two-pair mean's
  range not wholly above zero; and on all val (E2's measure) the two-pair mean 0 or lower in point value, so the
  others do not pay for any class. Record it as "shown on cricket val, not on the main measure (E2)".
- **What the rule does** (simulated, seed component included): it adopts an arm with no effect 2 to 9% of the time,
  a true -0.5 degC (N5's aim) 73 to 90%, a true -0.3 41 to 49%.
- **Reopen if:** cricket val grows enough to resolve -0.3 degC more than half the time.
- **Result, seed 1** (experiments/cricket_head/scores_CK1.json): neither stop fires, so xd_CK0 runs. Cricket d -0.031
  degC (range -0.340 to +0.282); non-cricket +0.174 (-0.442 to +0.787); all val +0.086. Cricket within-species slope
  0.389 against 0.339 (+0.050, range +0.028 to +0.223).
- **Result, seed 0** (experiments/cricket_head/scores_CK_pairs.json): NOT ADOPTED; v3_s0 stays the temperature
  network. Seed 0 cricket d +0.443 degC (range +0.013 to +0.908), all val +0.484; the two-pair cricket mean is +0.206
  (-0.117 to +0.518) with the pairs on opposite sides. Read through NZ4's posterior, CK0 is still +0.380 on cricket
  val, so the loss sits in its cricket readings, not its naming.

### R18. Noise mixing reopened on fold-1 val after its seed-0 stop, post hoc (10 Dec)

- **Read before:** xd_NZ0 stops under R14 (dev d +0.9 against a +1.0 gate), while its fold-1 val species-balanced
  d is +8.3 (range +2.2 to +10.3), about 3.3 seed-gap standard deviations (E3). D9's reopen condition holds.
  This rule is post hoc: written after seed 0's val result and triggered by it. No other variant stopped under R14
  gets this path.
- **Chosen:** xd_NZ1, xd_N1b's launch line at seed 1 plus `--noise-mix data/.cache/noise_d9`, against xd_N1b alone.
  Leave seed 0 out of the pool.
  - Counts if fold-1 val species-balanced d has a range excluding zero, the same sign without Poveda and a point value
    of +2.0 or more; pooled and recordist-balanced d are not wholly below zero; and dev d (R14's measure) is not
    wholly below zero.
  - If it counts, xd_NZ2 (seed 2, against xd_N1c) under the same conditions. Adopt on the E5 mean of seeds 1 and 2
    (seed 0 left out): mean d +2.0 or more with a range excluding zero, both pairs positive. Replacement under R14's
    third bullet.
  - If it does not count, noise mixing closes.
- **What the rule does** (seed-gap sd about 2.5 points per pair): the range condition binds, not +2.0, and needs a d
  of about +4.5. With no effect, seed 1 counts about 3% of the time and seeds 1 and 2 together about 0.1%. Seed 1 is
  independent of seed 0, so choosing the arm on seed 0 does not raise these rates. A true +3 passes seed 1 about 27%
  of the time.
- **Given up:** R14's dev-first judgement for this one variant; dev is a guard here, not the gate.
- **Reopen if:** seed 1 reaches a verdict.
- **Result** (experiments/noise_mix/scores_NZ1.json): seed 1 meets every condition, so xd_NZ2 runs. Val
  species-balanced d +5.0 points (range +0.9 to +8.5), +7.4 without Poveda; pooled +1.3 (-0.4 to +6.6);
  recordist-balanced +5.3 (+0.7 to +11.5); dev +0.9 (-1.7 to +3.5).
- **Result, seed 2** (experiments/noise_mix/scores_NZ2.json, scores_NZ_pairs.json): xd_NZ2 against xd_N1c, val
  species-balanced d +3.9 (range -0.4 to +6.5), so seed 2 alone does not count. The E5 mean of seeds 1 and 2 is +4.4
  (+0.7 to +7.1), both pairs positive, +5.3 without Poveda. R19 settles the two readings.

### R19. Noise mixing, one deciding seed judged alone (11 Dec)

- **Read before:** all three seeds favour noise mixing (+8.3, +5.0, +3.9 points species-balanced), and the mean of
  seeds 1 and 2 meets R18's adoption bullet. R18 reads two ways: that bullet sets the two-seed mean as the bar, while
  its stated false-adopt rate (about 0.1%) holds only if each seed counts alone, and seed 2 alone does not.
- **Chosen:** one deciding seed, fixed before it runs. xd_N1d is xd_N1b's launch line at seed 3; xd_NZ3 is the same
  line plus `--noise-mix data/.cache/noise_d9`. Adopt noise mixing if both hold: xd_NZ3 against xd_N1d has val
  species-balanced d above zero, with the same sign without Poveda; and the E5 mean of seeds 1 to 3 is +2.0 or more
  with a range excluding zero. Its four-seed average then replaces xd_N1 under R14's third bullet. Otherwise noise
  mixing closes.
- **What the rule does:** with no effect, the whole R18 and R19 path adopts under 1% of the time (seed 1 counts about
  3% of the time, then seeds 2 and 3 must both come out positive and the three-seed mean must clear zero). A true +4
  passes about 75% of the time; judging seed 3 alone under R18's seed-1 conditions would pass it only about 40% of
  the time, since the range binds near +4.5 with a seed-gap sd of about 2.5.
- **Given up:** the lenient reading of R18, which adopts now; about 9.5 GPU hours for the pair.
- **Reopen if:** never for this variant; seed 3 is the last.
- **Result** (experiments/noise_mix/scores_NZ_pairs.json): ADOPTED. Seed 3 d +1.2 points species-balanced (range
  -3.3 to +4.4), +0.1 without Poveda; the mean of seeds 1 to 3 is +3.4 (+0.2 to +5.4), +3.6 without Poveda. Under R14's
  third bullet the average of xd_NZ0 to xd_NZ3 (NZ4) replaces xd_N1: val species-balanced 72.6 against 63.6 (+9.0,
  +3.8 to +10.9), dev 89.3 against 86.1 (+3.2, -0.0 to +6.7). Against the four plain networks averaged, noise gives
  +3.6 (-0.1 to +7.2); averaging gives the rest.

### R20. Weather-station labels read through NZ4's posterior, on fresh seeds (12 Dec)

- **Read before:** R15's two arms lose through their own species posterior. Through NZ4's posterior (the reader of
  experiments/temp_posterior/analyse.py), xd_TW minus tm_T0 is -0.301 degC (range -0.687 to +0.080) and xd_TW0 minus
  v3_s0 is +0.089 (-0.220 to +0.403); the mean is -0.106 (-0.383 to +0.154), against +0.029 through their own. The
  museum arm of D39 moves from +0.436 to +0.026 (-0.251 to +0.306) the same way, so it shows no gain to test. These
  reads follow the results they re-score: a reason to test, not evidence (experiments/weather_labels/swap_NZ4.json).
- **Chosen:** a new experiment on fresh seeds, every temperature through NZ4's posterior. xd_TC2 is T0's launch line
  at seed 2; xd_TW2 is the same line plus R15's two station caches. A seed-3 pair (xd_TC3, xd_TW3) runs only if seed 2
  passes the stop.
- **Read:** fold-1 val, recordist-balanced MAE, d = station arm minus its control, both through NZ4's posterior,
  paired recordist bootstrap of 2,000 draws.
- **Stop after seed 2:** if d is 0 or above, nothing further runs and station labels close.
- **Adopt after seed 3:** mean d of the two fresh pairs -0.10 degC or lower with a range excluding zero; both pairs
  negative; the same sign without Poveda. R15's pairs stay out of the mean. The average of xd_TW2 and xd_TW3 through
  NZ4 then replaces v3_s0 only if its val error is not above v3_s0's 3.059.
- **Given up:** power. Two pairs find a true -0.2 degC about one time in three, since the seed gap alone is 0.21
  degC (E3). With no effect the path adopts under 3% of the time.
- **Why:** station labels are the only added temperature labels from new recordists that D41 allows, and 26 train
  recordists type all the others. No other run is ready for the GPU.
- **Reopen if:** typed labels from new recordists arrive, or a reader trained on NZ4's posterior exists (N2).
- **Result, seed 2** (experiments/weather_labels/scores_fresh_2.json): xd_TW2 minus xd_TC2 through NZ4's posterior is
  -0.257 degC (range -0.571 to +0.057), -0.260 without Poveda; 2.852 against 3.109. d is below zero, so the seed-3
  pair runs.
- **Result, seed 3** (experiments/weather_labels/scores_fresh_2_3.json): xd_TW3 minus xd_TC3 is -0.294 degC (range
  -0.610 to +0.028); 2.932 against 3.226. Mean d of the two fresh pairs is -0.276 (range -0.542 to -0.014), both
  pairs are negative, and without Poveda the mean is -0.279 (-0.540 to -0.029). The result meets the rule: station
  labels become the recipe.
- **Network of record:** TW23, the mean of xd_TW2's and xd_TW3's readings through NZ4's posterior, replaces v3_s0.
  Fold-1 val recordist-balanced MAE 2.801 degC (range 2.277 to 3.383) against v3_s0's 3.059; pooled 3.270 against
  3.383; within-species slope 0.255 against 0.225 (experiments/weather_labels/scores_TW23.json). The same mean of
  the two controls reads 3.117, so averaging two networks does not make the gain.
- **Given up by adopting:** TW23 minus v3_s0 is -0.258 with a range that includes zero (-0.581 to +0.079). The gain
  sits in katydids (2.903 against 3.461, d -0.558, range -1.042 to -0.062) and grasshoppers (3.350 against 3.695);
  crickets read 2.879 against v3_s0's 2.707 (d +0.173, range -0.372 to +0.815). The worst recordist with 5 or more
  recordings reads 5.78 against 4.51 (experiments/spread/spread.json). Inference runs two temperature networks
  beside NZ4's four.

### R21. An out-of-fold pass over the training recordists measures worst cases (12 Dec)

- **Read before:** fold-1 val cannot decide E6's floor or a thin-class variant. 11 of its species have 20 or more
  recordings from 3 or more recordists, NZ4's 78.8% has a range of 73.6 to 85.8, and one site holds 28 of the 168
  errors. No method on disk has a gain large enough for val to show: a place-and-season prior reads about +1 point
  post hoc, tempered recordist draws and a ResNet-50 have no estimate above +2, and a range excluding zero needs about
  +4.5 (R18).
- **Chosen:** three networks of the NZ recipe at seed 0 (xd_OF0 to xd_OF2), each trained without one third of the
  training recordist units, each scoring only its held-out third at the final pass. Folds keep linked units and
  duplicate training pairs (D44) together and balance recordings. The union gives every training recording a
  prediction from a network that never heard its recordist.
- **Read:** top-1 per species over species with 20 or more held-out recordings from 3 or more units, unit-balanced;
  the floor table of E6 on those species; top-1 by training recordings.
- **Use:** a third development set, for worst cases and for thin-class variants (the reopen clauses of R3 and R14).
  No network of the pass ships, and the pass adopts nothing by itself. A variant judged on it trains its own three
  folds.
- **Given up:** the GPU time of three naming runs with no gain of their own. Levels read low, since each network
  trains on two thirds of the recordists; species whose recordings sit mostly in one unit read lowest. The
  predictions come from single networks, not from NZ4.
- **Why:** the targets of E6 are per species, and the only set with enough recordists per species is the training
  set. Fold-1 val, the iNaturalist dev set and the locked tests stay as they are.
- **Reopen if:** a development set with 20 or more recordings from 3 or more recordists for most species arrives
  from new audio.
- **Result** (`experiments/out_of_fold/report.json`, `clauses.json`): 17,309 recordings, 1,472 units, 198 species;
  top-1 68.0% pooled and 84.2% unit-balanced. Of 139 floor species, 16 reach 85%; worst 0%, 10th percentile 24.4%,
  median 66.3%. Top-1 runs from 24.2% under 20 training recordings to 81.9% at 200 or more (46.0% to 84.0% without
  the five pinned units). Species with half or more of their recordings in one unit read 41.0% against 68.9%, with a
  median of 24 training recordings against 64. Five units hold 8,212 recordings and read 56.5% against 78.5%. xd_OF0 resumed after a full disk without its saved random state.

### R22. Station labels on lossy iNaturalist files at full dose, aligned to the fold-1 level (13 Dec)

- **Read before:** R20 adopts station labels on 647 lossless rows. Lossy iNaturalist train rows that pass R15's other
  rules number about 2,297 from 833 units, up to 782 of them new label recordists: 664 with station files on disk,
  about 1,633 after 1,881 more station-year files (about 174 MB, data.meteostat.net, D43). A 664-row arm expects a d
  near zero and decides nothing.
  - TW23 reads 0.47 degC cooler than TC23 on val, alike across recorder kinds, bands and species; the readings term
    carries it. TW23 warmed by 0.47 reads 2.750 against 2.801, 4.25 against 4.69 at 28 degC or above, and 6.70
    against 6.30 below 16 degC.
  - Station labels sit 2.0 degC under their species' typed fold-1 train mean. The gap is weather, not a label bias:
    station rows lie 3.0 degrees of latitude north, the gap is -0.82 in June to August and -3.56 otherwise, and
    phone-row station labels sit 2.04 under fold-1 station labels of the same species.
- **Chosen:** xd_TL2 is xd_TW2's launch line plus every lossy iNaturalist row that R15's other rules label after the
  fetch, at most 100 rows a unit by a seeded draw. Every station row, R15's 647 included, gets one offset of about
  +2.0: minus the mean of label minus the species' typed fold-1 train mean over the arm's station rows. The offset
  aligns station rows to the fold-1 climate; it is no calibration of stations. One trainer flag admits lossy rows
  with a temperature, off by default, with flag-off draws identical to the old code; the edit lands once, after the
  out-of-fold chain. xd_TL3 runs only if seed 2 passes the stop. xd_TW2 and xd_TW3 are the networks to beat; no new
  control.
- **Read:** fold-1 val, recordist-balanced MAE through NZ4's posterior, d = TL minus TW at the same seed, 2,000
  paired recordist draws. Beside it, with no rule: E6's bands, the within-species slope, the groups, d against TW
  warmed by 0.47, and MAE and signed error against the true station label on the dev recordings that carry one.
- **Stop after seed 2:** d of 0 or above closes this arm as built.
- **Adopt after seed 3:** R20's rule, plus two guards fixed before xd_TL2 trains.
  - Hot end: TL23's pooled error at 28 degC or above at most 0.25 above TW23's 4.69; same-recipe seeds differ there
    by 0.25 and 0.15.
  - Codec: on the dev set's 32 species with both file kinds, the within-species mean of TL minus TC on lossy minus
    on lossless recordings. Pass needs its absolute value at most 0.966 degC at each seed and the absolute mean of
    the two seeds at most 0.694. Both bounds come from the same statistic for TW3 minus TW2 and TC3 minus TC2 under
    2,000 unit draws (`experiments/weather_labels/codec_guard.json`). The comparator is the control, not TW: TW3
    minus TC3 reads +1.117 (range +0.518 to +1.532), so a comparison with TW fails an arm that removes that gap.
  - TL23 then replaces TW23 if it reads 2.801 or lower. Its output means temperature at the fold-1 climate level.
- **Given up:** D6's lossless rule in this arm. Attribution: dose and offset move together, and a split costs 5.2
  GPU-hours for an offset worth about 0.05. True station levels: phone recordings read about 2 degC warm against
  their own station, and the cold end reads about 0.4 worse than TW23 (inferred). Power: val adopts only near -0.27
  and the expected d is about -0.2, so adoption comes about one time in three (inferred). The level choice follows
  val numbers already seen, so adoption with no effect is nearer 6% than 3%.
- **Why:** new label recordists are the only change that has moved temperature. Unhandled, three times the station
  share cools the output further and costs 0.06 to 0.33 (inferred), as much as the dose can gain. One offset for
  every station row leaves no level for a file kind to predict. The cooling in TW23 is uniform, so the level acts
  like a constant on the output and a later choice of level needs no retraining.
- **As built** (`experiments/weather_labels/r22_labels.json`): 2,517 station rows from 973 label recordists, 754
  of them new; 1,870 lossy rows; offset +2.10 degC; the cap counts both file kinds of a unit together and leaves out
  246 rows. A unit that matches a val, test or dev recordist gets no label.
  - The trainer draws 10,111 recordings against 8,241, so a pass grows about 23%. xd_TW2's launch line trains both
    tasks, so the added rows also feed the naming loss and the prior; the read takes temperature through NZ4's
    posterior.
  - Codec bounds (`codec_guard.py`, 279 lossy and 135 lossless dev recordings, 203 units): the same-recipe pairs
    read +0.396 (TW3 minus TW2) and -0.398 (TC3 minus TC2). The per-seed bound is the 97.5th percentile of the
    absolute statistic over both pairs' draws. The two-seed bound takes the half sum and the half difference of
    the two pairs draw by draw, because a pair's order is arbitrary; the half sum alone gives 0.521 and depends on
    that order. The bounds are wide: a gap near 0.5 passes.
  - Caveat on TW23: TW minus TC reads +0.322 at seed 2 and +1.117 at seed 3, mean +0.720, outside both bounds. TW
    reads about 1.25 degC cooler than TC on lossless dev files and 0.36 to 0.75 cooler on lossy ones. R20's station
    rows are lossless and sit about 2 degC under the typed level, so TW can read a file kind as a level. R20's
    adoption stands on val; this arm labels both kinds at one level.
  - One limit: TC hears no station row, so TL can part from it on lossy files by reading them better. Only
    station labels on dev recordings by file kind can separate the two.
- **Reopen if:** hot-climate labels from new recordists exist, or a development set of phone recordings with
  thermometer labels can judge the level.
- **Result** (`experiments/weather_labels/scores_TL_2.json`): CLOSED at the stop after seed 2. xd_TL2 reads 2.995
  degC against xd_TW2's 2.852: d +0.143 (range -0.219 to +0.505), +0.145 without Poveda. xd_TL3 does not run and
  TW23 stays the temperature network.
  - xd_TL2 sits between xd_TW2 and the control xd_TC2 (3.109). Four times the station rows keep under half of the
    gain that 647 lossless rows show at this seed.
  - By group, d against xd_TW2: katydids +0.347 (range -0.119 to +0.786), crickets +0.010, tree crickets -0.203,
    grasshoppers -0.127. Katydids carry TW23's gain (R20), and the larger set loses it there.
  - The level does what the plan says: mean signed error -0.879 against -1.342, and 4.62 against 4.83 at 28 degC
    or above. Below 16 degC it reads 6.23 against 6.07, and the within-species slope stays at 0.249 against 0.254.
  - Against xd_TW2 warmed by 0.47, d is +0.198 (range -0.166 to +0.556). The codec statistic against xd_TC2 reads
    +0.268, inside the 0.966 bound.
  - Dose and offset move together in this arm, so the result does not say which of the two costs the 0.14. Lossy
    station rows as labelled here add no gain over R15's 647.

### R23. Species-tempered draws judged on the out-of-fold set (13 Dec)

- **Read before:** val top-1 follows the true species' training recordings (61% under 20, 88% at 200 or more), and
  14 of 18 passes draw by recording. Val's one comparison of tempered draws reads -0.5, inside the seed gap (R3).
  R14 cannot judge thin classes.
- **Chosen:** `--draws-all-tempered` on xd_NZ0's line, in its own three folds (R21), fold 0 first. The out-of-fold
  report decides whether it runs:
  - top-1 flat across training-recording bins: nothing runs;
  - species with half or more of their recordings in one unit read 10 points under equally supplied ones:
    species-then-recordist tempered draws (R8) run in its place;
  - the species under 85% have ample recordings and lose to a congener: no draw variant applies;
  - the report's range on the floor measure exceeds 2 points: the threshold resets first.
- **Read:** species-balanced top-1 over the report's floor species, variant minus xd_OF, paired unit bootstrap.
- **Stop after fold 0:** d of 0 or below.
- **Pass after three folds:** d of +2.0 points or more with a range excluding zero, positive in each fold, pooled
  top-1 at most 1.0 lower, no fewer species at 85%.
- **Adopt:** after a pass the variant trains at seeds 0 to 3 on the full set against xd_NZ0 to xd_NZ3, seed 0 first,
  and stops if its val or dev range is wholly below zero. The four-seed average replaces NZ4 if the mean val
  species-balanced d and the mean dev d each have a range not wholly below zero and val d is -1.0 or more. The
  record then reads "adopted on the out-of-fold set, not shown on val or dev".
- **Given up:** up to 9.6 GPU-hours for the folds and 12.8 for the seeds, for a gain val and dev cannot confirm.
- **Why:** E6's floor rests on thin and one-recordist species, which val and dev cannot measure.
- **Reopen if:** the report names another cause for the low species.
- **Result** (`experiments/out_of_fold/clauses.json`): no draw variant runs.
  - The first clause does not fire: top-1 runs from 24.2% to 81.9% across the bins.
  - The second fires. One-unit species read under the others in every bin they share (16.9 against 48.2, 45.8
    against 55.0, 53.8 against 73.8), and by 14.9 points (range 6.9 to 23.4) at equal training recordings.
  - The third does not apply: 22.2% of the errors of ample floor species under 85% name a congener.
  - The fourth fires as written: the floor measure reads 59.3% with a range 8.7 points wide. That range is a level
    range and cancels in a paired read, so +2.0 with a range excluding zero stays the pass.
  - Species-then-recordist draws need a new sampler mode; `--draws recordist` halves the draws of one-unit species
    and is not the clause's variant. A draw weight that counts as much as a real recordist gives about +1.9 on the
    measure (inferred), under the pass, and a true +2.0 passes about 40% of the time (inferred). Expected d is about
    +0.5 (inferred), for 3.2 to 9.6 GPU-hours and 12.8 more after a pass.
  - Skipping a run adopts nothing. The second clause stays on record as fired and not run.
  - The report's cause for the low species is supply: recordings and recordists per species. No draw, loss or
    network change adds a recordist, so no naming run follows; the GPU goes to temperature (R22).

### R24. No temperature run from the data on disk; TW23 stays beside a four-seed read (13 Dec)

- **Read before** (`experiments/weather_labels/scores_all_seeds.json`): R22 closes at its stop. Four seeds of
  R20's recipe sit on disk, alike in every setting but the seed: xd_TW0, xd_TW, xd_TW2 and xd_TW3.
  - Single runs read 3.125, 2.982, 2.852 and 2.932. The six pairs average 2.860, the four triples 2.810, and all
    four read 2.774. TW23's 2.801 is the lowest of the six pairs. All four minus TW23 is -0.026 (range -0.136 to
    +0.078).
  - Station labels over all four seed pairs: mean d -0.191 (range -0.387 to -0.004). R15's two pairs read -0.106
    (range -0.383 to +0.154) and R20's two -0.276.
  - Averaging leaves the ends alone: 4.66 against 4.69 at 28 degC or above, 6.46 against 6.30 below 16.
  - Inside cells of one recordist and one species, with 3 or more val recordings spanning 2 degC or more, TW23's
    prediction has a slope of +0.008 on the typed label off Poveda (range -0.145 to +0.206 by cell draws; 129
    recordings, 19 cells, 8 recordists) against 0.292 in Poveda's cells. On the 60 of those recordings with an
    hour-matched station value (5 cells, 2 recordists) the station's slope is +1.092 (range +1.011 to +1.258) and
    TW23's -0.091. The read shows no tracking off Poveda; it cannot tell a slope of 0 from one of 0.2.
  - xd_TL2's slope there is +0.106: +0.206 above xd_TC2 (range +0.122 to +0.347) and +0.093 above xd_TW2 (range
    -0.038 to +0.247), one seed.
- **Chosen:** no temperature run from the data on disk. TW23 stays the temperature network, and the four-seed read
  stands beside it wherever TW23's 2.801 appears as a headline.
- **Not run:**
  - A further seed. A third member beside TW23 reads 2.757 with xd_TW and 2.843 with xd_TW0, either side of 2.801.
  - The four-seed mean as the temperature network. Its range against TW23 includes zero, the bar that left larger
    naming averages unadopted (R12, R13), and it runs eight networks a recording in place of six.
  - R15's 647 rows at the fold-1 level with no added rows. xd_TW2 warmed by 0.47 reads 2.797 against 2.852
    (`scores_TL_2.json`), so the expected d is about -0.05 (inferred), and the level trades the cold end for the
    hot end.
  - Station labels on the lossless xeno-canto rows of fold-1 train units. No new recordist; expected d 0.00
    (inferred).
  - A difference loss inside unit-and-species cells of station rows: untried. Label differences inside one unit's
    cell cancel the station's level, the climate gap and the file kind, so only tracking remains to learn. Expected
    in-cell slope about +0.1 and main measure 0.00 to -0.05 (inferred), for 5.4 GPU-hours and edits to three
    trainer files. Temperature-balanced draws also stay unrun (R8).
- **Given up:** idle GPU-hours, and the -0.026 of the four-seed mean.
- **Why:** two seed pairs resolve about 0.26 on val, the half-width of R20's mean d, and no candidate expects a
  fifth of that. The ends hold across seeds, rows and averages, and an offset trades one for the other (R22). The
  one read that could show tracking rests on 19 cells from 8 recordists.
- **Reopen if:** typed or thermometer labels exist from recordists outside the 26, at 28 degC or above or below
  16; or a development set can judge tracking inside a species.

### R25. No distillation: the release runs the six networks (13 Dec)

- **Read before:** NZ4 and TW23 are six networks for one recording, and R13 says to weigh distilling an average once
  it becomes the model.
  - The four naming members read 73.4 to 75.3% top-1 on val at their last pass
    (`experiments/noise_mix/scores_NZ0.json` to `scores_NZ3.json`) against NZ4's 78.8.
  - One station-label seed through NZ4 reads 2.852 to 3.125 degC against TW23's 2.801
    (`experiments/weather_labels/scores_all_seeds.json`).
  - Every naming-mix recording is a training row for all four naming members, so their outputs there make no
    honest soft label; the out-of-fold networks name those rows at 68.0% (R21).
- **Chosen:** no distillation run. The release is one package that runs the six networks and says so.
- **Not run:** a frozen naming member with a new temperature branch that learns TW23's readings. Its naming equals
  one member's by construction, a few points under NZ4. Its temperature can at best match TW23 through one member,
  and one naming member with one station seed already sits on disk with no training.
- **Given up:** one file of weights and about five sixths of the compute. Six networks take about 0.2 s for 19 s
  of sound on a laptop CPU (inferred).
- **Why:** the priority is accuracy on new recordists, and every one-network outcome reads under the six on both
  tasks. No val read could show a distilled student matching them.
- **Reopen if:** a release needs one set of weights or a smaller footprint. The lean form then caches the frozen
  member's window features and trains the branch from one script, with no trainer edit.

### R26. A difference loss inside station cells, with half the cells held out to read tracking (13 Dec)

- **Read before:** off Poveda, TW23 shows no tracking inside a recordist-and-species cell while a weather station
  tracks at 1.09 on the same recordings (R24). R22's lossy station rows moved level, naming loss, prior and file
  kind together and closed at their stop.
  - A pair loss on typed cells did not help the first-round network, 3.16 against 3.10 degC (`notes/METHOD.md`):
    every pair row there already holds an absolute label.
  - Runs that never drew R22's lossy rows track them no better with R15's station rows than without. On the 140
    cells those rows form alone the same-recipe pairs read slopes of 0.134 and 0.143 with station rows and 0.139
    and 0.154 without (`cell_read.py --dry`).
- **Chosen:** xd_TD2 is xd_TW2's launch line plus one pair in each batch of the last two stages. A pair is two
  station-labelled recordings of one unit and one species whose labels span 2 degC or more, from a cell with at
  least one row the base run gives no absolute label: 156 cells, 688 rows, 90 units
  (`experiments/weather_labels/cell_halves.json`).
  - The term is the L1 distance between the pair's reading gap, taken with the true species, and its label gap,
    at 0.25 times the temperature weight. The species level and the label offset cancel in the gap.
  - A pair row takes no absolute label, no naming loss and no part in the prior, the train list, the pass length
    or the BatchNorm windows. Every ordinary draw equals xd_TW2's.
  - A seeded split deals the 71 units with no row in the base run into halves A (66 cells, 276 rows) and B (63
    cells, 306 rows). xd_TD2 holds A out of every term and trains on 90 cells; xd_TD3 holds B out and trains on 93.
  - xd_TW2 and xd_TW3 are the networks to beat; no control trains.
- **Read:** each xd_TD against xd_TW at its seed (`experiments/weather_labels/cell_read.py`).
  - Tracking on held cells: the slope of the true-species reading on the station label inside the run's held
    cells, run minus base, 2,000 unit draws. Beside it the held pair loss and the correlation of each network.
  - Headline: recordist-balanced MAE on fold-1 val through NZ4's posterior, d = TD minus TW, 2,000 paired
    recordist draws, with and without Poveda. Beside it, with no rule: the error at 28 degC or above and below 16,
    and the slope inside val's off-Poveda cells by R24's rule.
- **Stop after seed 2:** xd_TD3 runs only if the held slope d is +0.04 or more, the run's held pair loss is not
  above the base's, and the headline d is under +0.15.
- **Adopt after seed 3:** TD23 replaces TW23 only if all hold.
  - Tracking, pooled over both held halves: slope d of +0.07 or more, a range excluding zero, and the runs' held
    pair loss not above the bases'. The loss clause stops a pass by wider gaps alone: doubling a network's gaps
    doubles its slope and raises its pair loss.
  - R20's rule on the headline: mean d of the two pairs -0.10 or lower with a range excluding zero, both pairs
    negative, the same sign without Poveda.
  - R22's codec statistic for TD minus TW at the same seed, inside 0.966 at each seed and 0.694 for the absolute
    mean. The comparator is TW, since the flag is the only change; against the control TW23 itself falls outside.
  - TD23 reads 2.801 or lower.
  - Tracking without the headline adopts nothing. Its record then reads: tracking carries to unseen units on lossy
    phone files against station labels, with no gain on val.
- **Given up:** half of the new cells in each run, the price of a read on unseen units. Typed cells and the 50
  cells of R15 rows alone, where every row already holds an absolute label. A weight of 1.0, about 12 times an
  ordinary row's share of the gradient (inferred), untried. An even dose: cells draw uniformly, so a row of a
  two-row cell enters about 270 times against about 24 for an ordinary row (inferred). Scoring recomputes BatchNorm statistics on lossless
  windows while lossy pair rows shape training. Six GPU-hours for an expected headline d of 0.00 to -0.05
  (inferred): the headline cannot tell that from zero, so adoption comes under one time in ten (inferred).
- **Why:** this is the one use of the lossy station rows that R22 left untested, and the only untried change aimed
  at tracking. The held halves make the mechanism readable: same-recipe networks differ on a held half by -0.030
  (range -0.088 to +0.057) and -0.025 (range -0.055 to +0.040) (`cell_read.py --dry`), where a difference inside
  val's 19 off-Poveda cells carries a range of about 0.14 either side (R24).
- **Result** (`experiments/weather_labels/scores_TD_2.json`): CLOSED at the stop after seed 2. All three clauses
  fail, so xd_TD3 does not run and TW23 stays the temperature network.
  - Tracking on held cells falls: slope 0.100 against xd_TW2's 0.158, d -0.058 (range -0.120 to +0.010). The held
    pair loss reads 5.857 against 5.709 and the correlation 0.300 against 0.381 (66 cells, 276 rows, 36 units).
  - Headline: xd_TD2 reads 3.056 degC against xd_TW2's 2.852, d +0.204 (range -0.126 to +0.513), +0.206 without
    Poveda. At 28 degC or above 4.68 against 4.83; below 16 degC 6.52 against 6.07.
  - Inside val's off-Poveda cells the slope reads -0.069 against +0.013, d -0.082 (range -0.153 to +0.033 by cell
    draws).
  - The term fits its own pairs: the training pair loss falls from 3.57 to 0.58 over the run (inferred, from the
    run's history). The fit does not carry to units the run never draws, as the read before the run suggests.
  - The naming stage draws no pair, and its four passes differ from xd_TW2's by at most 0.007 in loss, so part of
    any same-seed difference is the device's own run-to-run noise.
- **Reopen if:** typed or thermometer labels from recordists outside the 26 exist, or a development set can judge
  tracking inside a species.

## Data

### D1. Raw audio stays off disk (standing)

- **Chosen:** store no raw xeno-canto audio. Decode the first 60 s while streaming, and skip mp3.
- **Given up:** later parts of long recordings, the 1,075 mp3 recordings, and any representation that needs the
  waveform (for example a pretrained model's own front end) for fold-1.
- **Why:** disk space, and a clean recorder cue (mp3 encoders cut the top band). Approximating a pretrained front end
  from the project's spectrograms costs about 2 points in the frozen probe, which finds no advantage for that model on
  native audio either (N3).
- **Reopen if:** a model that needs the waveform becomes the chosen backbone.

### D2. No val or test leakage into new training data (9 Dec)

- **Chosen:** new training data never includes a val or test recordist, a val or test recording, or a duplicate of
  one.
- **Given up:** every extra recording by those recordists, including Poveda's.
- **Why:** E1. Accuracy on new recordists needs them to stay new.
- **Enforcement and its reach:** D12 (the rules) and D13 (the audio match runs at a measured recall, so "never"
  is a rule with a reported residual, not a proof).

### D3. Naming network trains on recordings without a temperature label (9 Dec)

- **Chosen:** the naming network may train on recordings that have no temperature label. data/records.csv lists 9,659
  recordings of species already in train that the temperature task leaves out only because it needs a label.
- **Given up:** one shared training set for both networks.
- **Why:** species with 100+ training recordings score about 39 points higher than species with under 20.
- **Evidence and source list:** experiments/sourcing.

### D4. New audio from iNaturalist and BioAcoustica first (9 Dec)

Superseded by D41 and D46. iNaturalist (about 13,600 recordings, about 3,500 new observers) and BioAcoustica (about
1,100 tapes) come first. Survey: experiments/sourcing/ and experiments/naming_checks/evidence.md.

### D5. Licences allowed for training data (9 Dec)

- **Chosen:** use CC0, CC BY, CC BY-SA, CC BY-NC and CC BY-NC-SA, and not no-derivatives or unlicensed media.
- **Given up:** about a fifth of iNaturalist's sound files and most of observation.org.
- **Consequence:** the trained networks are for non-commercial use, and a release must carry attribution for every
  source recording (each manifest keeps licence, rights holder and source URL per file).
- **Reopen if:** commercial use of the networks ever becomes a goal. They would need retraining without NC material.

### D6. Lossy files accepted for the naming network (9 Dec)

- **Chosen:** accept lossy files (m4a, mp3) from new sources for the naming network. The temperature network takes
  lossless files only.
- **Given up:** the clean recorder cue for the new material, and the promise that the encoder band edge is never a cue.
  It gets a measurement instead; no simulated cut-off on lossless training recordings exists.
- **Why:** three quarters of iNaturalist's files are lossy, and phone recordings are what the network meets in use.
  E5's "kept" needs the gain on the lossless dev files, about a fifth of the dev set, where a codec cue cannot act.
- **Measured** (experiments/naming_checks/evidence.md, section 7): the dev gain is +34.1 points on lossy files against
  +16.2 on lossless (D40). Imposing a 16 kHz edge on lossless dev recordings at scoring finds a cue of at most 1 to 2
  points on the 141 lossless dev files (+1.9 and +0.5 for the two seeds; 15 recordings change), under what those files
  can show.
- **Reopen if:** naming accuracy on lossless val falls when lossy data joins training, or a lossless dev set large enough to
  measure 2 points exists.

### D7. Class list stays at the current 203 species (9 Dec)

- **Chosen:** the class list stays at the current 203 species while the data grows.
- **Given up:** 16 to 47 further species that would become trainable for naming without the temperature rule, and
  iNaturalist's other Orthoptera.
- **Why:** one change at a time. The measured weakness is recordist transfer on the species already in the class list.
- **Reopen when:** the expanded-data networks finish training. Out-of-list recordings are also the natural material for
  rejecting unknown input.

### D8. Temperature labels: drop non-measurements, keep caged (9 Dec)

- **Chosen:** drop labels that are not measurements, and keep caged recordings. Lamp-heated recordings at reduced
  weight await a test, not an assumption (experiments/temp_labels).
  - 50 train labels are not measurements. One recordist's "temperature unknown" entries are only 15, 20 or 25 and sit
    2.9 °C below that recordist's other labels for the same species.
  - 396 have a manipulated temperature (382 lamp-heated, 5 cooled, 9 held in sun). The data cannot show whether they
    carry a shift. Caged recordings show no shift.
- **Given up:** nothing measurable for the 50. Dropping lamp-heated recordings would cut three grasshopper species by
  half or more, so the reduced-weight test stays open; the expanded-data runs train lamp-lit rows at full weight.
- **Why:** the larger constraint is recordists. Temperature training has 26, five of them holding 97%.

### D9. Sampling: tempered versions only (9 Dec)

- **Chosen:** tempered sampling only (power 0.5). Fully recordist-balanced draws repeat single recordings 49 to 89
  times per pass and fully temperature-balanced draws 39 times; the tempered versions stay at or under the 14 of stage
  1 (experiments/diversity, experiments/temp_labels).
- **Given up:** the full-balance variants.
- **Noise mixing** (rules fixed before looking at any result; full rules and counts in
  experiments/naming_checks/evidence.md, sections 8 and 9):
  - Reason: both seeds miss the same 51 dev and 166 val recordings, 47% and 42% of them in the faint third by song
    level, and the networks still name a loud song turned down 12 dB at scoring like a loud one. What a faint recording holds
    besides the song may be the lever.
  - Stored low-song windows (9.5 to under 12 dB by the song rule, prominence under 6 dB, at most 30 per recordist)
    come mostly from two recordists (85% of the first pool, about 18% of its windows still carrying a steady song).
    About 290 windows stay, noise in 3.5% of training windows at 14 draws a window: too few for a training variant.
    The uncached rows in that count are iNaturalist only: the xeno-canto count (883 stratum windows) is of cached
    rows, so xeno-canto train rows with a build line and no song window give no donor, and the pool pass only prints
    their stratum count.
  - The built kind is the second, stationary noise with the spectrum of a train donor's background.
- **Probe at scoring** (experiments/naming_checks/noise_probe.json; experiments/naming_checks/noise_probe.py, data/noise_pool.py): noise brings
  the loud third of the dev set to the faint third's median song level. A kind passes if the loud third's top-1 falls
  at least half way to the faint third's in both seeds (from 87.2 to 83.7 and to 81.2).
  - The stationary kind passes: 70.1 (xd_N1) and 68.9 (xd_N1b). The pool keeps 239 windows (15.8% cut by prominence).
  - The stored-window kind stays unbuilt: 5 of the 83 iNaturalist pool windows sit at or above the 19.44 dB target, so
    its uniform draws and its target conflict. It reopens only with 2,100 windows from 70 or more recordists, which
    needs noise from outside the training sources.
  - Control: the same noise 10 dB lower leaves song at 25.8 dB and top-1 at 77.5 and 77.6, against 87.1 and 88.6 for
    real middle-third recordings. The networks are fragile to this noise at any level, so the probe does not show
    that it reproduces what makes faint recordings hard; the variant's dev result under R14 tests that. Envelope-only
    noise moves top-1 by 1 to 2 points.
- **Input code:** model/noise_mix.py behind `--noise-mix PATH`, off by default (with it off, training batches are
  bit-identical to before). P_MIX 0.35 and a target song level uniform in 14.7 to 23.0 dB (the 5th and 33.3rd
  percentiles of training groups), fixed before any run. The code synthesises noise per window from a train donor's
  background through the project's spectrogram and envelope code; a mixed group loses its ultrasound channels as the
  trainer's 32 kHz cut does. The arm is xd_NZ0 under R14.
- **xd_NZ0 under R14** (experiments/noise_mix): stopped at seed 0. Dev d +0.9 points (range -2.9 to +4.8) against the
  +1.0 the gate needs. Fold-1 val species-balanced d +8.3 (+2.2 to +10.3), +8.6 without Poveda (+1.1 to +11.3);
  pooled +2.4 (-0.6 to +5.8), recordist-balanced +1.9 (-5.5 to +9.5). Reopened through R18.
- **Reopen if:** R14 decides xd_NZ0, or new recordists enlarge the stored-window pool.

### D10. iNaturalist capped at 200 files per species (9 Dec)

- **Chosen:** at most 200 files with a song window per species, in a seeded order of observer rounds (one file per
  observer per round), frozen before any training (experiments/expand_data/selection.csv). Counted at cache build
  (D33): 4,060 selected recordings fall over the cap and 9 species reach 200. A cache of late rows keeps the cap of
  the source as a whole (`model/cache_ext.py --cap-used`): a late row comes after the frozen rows of its species,
  which the earlier cache already took.
- **Given up:** the recordings over the cap (about 8,000 downloaded files before the screen removes 5,218), nearly all
  from 17 common species. Nothing tests sensitivity to the cap.
- **Why:** 17 species have 200 or more files, and one (Pterophylla camellifolia, 19 train recordings) has 3,070,
  against 387 for the largest class. Uncapped, a few common species would hold most of the new files and shift the
  decision-time prior (R5). The cap is also one of the checks against reading a class-count cue as a gain.
- **Reopen if:** a run measures cap sensitivity, or the class list grows (D7).

### D11. Second dev set of held-out iNaturalist observers (9 Dec)

- **Chosen:** 15% of iNaturalist observer units, picked by a seeded hash after linking accounts (D12), at most 30
  files per species, never trained on. An observer known to train is never in it. Evaluate each network once, at the
  final pass, as a paired difference against a control (recordist-balanced top-1).
  - As drawn (D29, D33): 454 of the 3,039 eligible units; 1,048 selected files on 52 species from 451 units; after the
    limit of 30, 452 recordings from 211 units, 144 of them lossless. The listing suggested about 890 files on 90
    species. D37 trims the evaluation to 422.
- **Given up:** those observers for training, including about 20 files of species under 20 train recordings.
- **Why:** fold-1 val is more than half one recordist (E1). The dev set carries E5's "kept" outcome, and its lossless
  part is where a codec cue cannot act (D6).
- **Limits:** temperature has no second dev set. Nothing checks community species labels; wrong ones lower a gain and
  cannot raise fold-1 val.
- **Reopen if:** a dev recording shares a linked unit or a fingerprint match with a training recording, or a
  recordist-disjoint set with thermometer labels becomes available.

### D12. Leak rules for sources where the uploader is a login (9 Dec)

- **Chosen** (full rules: experiments/expand_data/PLAN.md; counts as run: experiments/expand_data/README.md): the
  held-out set is fold-1 val and test plus ECO-test (23 queued iNaturalist files carry an ECO-test recordist's name).
  - **A file is out** when its name or login matches a held-out recordist, exact or possible (178 possible matches
    against fold-1 names, 14 against ECO-test names); when it fingerprint-matches a held-out recording; when it is
    the same species and date within 5 km of a held-out recording (30 km when the source obscures the place; 3 days
    and 30 km against the 1,121 held-out recordings longer than 60 s); or when it has no place (4 files).
  - **A whole account is out** on a same-outing hit; on a confirmed copy (a fingerprint hit agreeing in date within 3
    days or place within 30 km, or two hits against one held-out recordist, D21); or on an uncleared home range (half
    or more of a held-out recordist's located rows, three minimum, within 5 km on any date, with no shared date more
    than 30 km apart).
  - A lone fingerprint hit removes only that file, up to 2% of a source's files. Above that, the threshold moves to
    the score that halves the ECO-train flag rate, and the recall measurement repeats.
  - Match new files against train and ECO-train (keeping the existing copy) and against each other (132
    observers in 175 linking pairs on the listing). Linked accounts are one recordist unit.
  - GBIF sound datasets (data/fetch_more.py) and Wikimedia Commons also count as login sources: several GBIF datasets
    credit a platform user id rather than a name, and Commons credits uploaders, often by user name.
- **Given up:** a few hundred files by people who are probably not held-out recordists.
- **Why:** D2. A login is not a name (1,714 iNaturalist accounts, 3,959 files, show no user name). A lone hit removes
  one file, so false hits cannot empty the largest accounts (1,033, 495 and 370 files).
- **Changed since:** D21 (two hits), D22 (country fallback), D23 (removal and links), D27 (name rule), D28 (file
  margin), D29 (dev accounts), D30 (links). The counts above come from the listings; D13 has the screen as run.
- **Reopen if:** a source provides verified identities for its logins, or the lone hits or the home-range table in
  experiments/expand_data/leak_report.json show a held-out recordist these rules left in.

### D13. Fingerprint recall under 99%: run at measured recall and report misses (9 Dec)

- **Chosen** (fixed before measuring): r is the lowest per-encoding recall on the held-back half of 300 ECO-train
  recordings re-encoded four ways; M is the confirmed copies the name and same-outing rules do not catch; expected
  missed copies E = (M + 1)(1 - r) / r.
  - r of 0.99 or more: the screen runs as designed. Under 0.99 with E of 1 or less: it runs at the measured recall and
    records the residual. E above 1: the widened same-outing rule (3 days, 30 km) applies against every held-out
    recording.
- **Measured** (experiments/expand_data/fingerprint_gate.json, experiments/expand_data/leak_report.json; D18):
  - 150 of 150 for mp3 at 64k, aac at 48k and a copy 6 dB quieter trimmed by 11.7 s; 149 of 150 at 22.05 kHz trimmed by
    3.3 s. r is 0.9933, so the screen runs as designed; one recording in 150 decides the side of 0.99. The threshold
    0.0825 flags 29 of 2,952 ECO-train recordings (0.98%).
  - 95 new files hit a held-out recording: 9 confirmed copies and 86 lone hits (63 iNaturalist, 12 BioAcoustica, 11
    xeno-canto), 53 of them removed by no other rule. M is 2 and E is 0.02.
  - The 2% ceiling does not fire. On iNaturalist, the one source complete on disk (D31), such lone hits are 0.28% of
    files, so the threshold stays.
  - Whole accounts removed: 42 on a same-outing hit (2,215 files), 4 on a confirmed copy (48), 11 on an uncleared home
    range (306). Of 18 home-range pairs, 3 clear on shared dates 46, 744 and 988 km apart.
  - Exposed set: 1,576 accounts with no user name hold 2,816 selected files, 2,307 train and 439 dev on val species.
  - Held-out recordings with no fingerprint: 61 val, 26 test, 127 ECO-test. Longer than 60 s: 235 val, 886 test (1,121
    in all), 32 ECO-test.
- **Not covered by E:** a held-out recordist posting different recordings under a login, and copies cut from beyond the
  first 60 s. For those the screen has the exposed set, the home-range table and the widened rule.
- **Given up:** certainty that training sees no copy of a held-out recording. D2's "never" holds to the measured recall.
- **Why:** a naive fingerprint gives a median score of 0.81 for mp3 at 64k and 0.95 or more for the other encodings,
  so nothing assures 99% recall.
- **Reopen if:** a missed copy turns up in training, or a fingerprint reaches 99% recall on every encoding.

### D14. BioAcoustica: rows with no person out, Fer Willemse in (9 Dec)

- **Chosen:** leave out the 243 class-species rows that name no person, as ECO's "unverifiable recordist" rule does.
  Use the 110 rows by Fer Willemse and still fingerprint them against the held-out set; match the 186 rows by a train
  recordist against train, keeping the existing copy (D12). As built: 323 candidate rows hit the rule (279 on a class
  species); the selection takes 109 Fer Willemse rows and, of the train recordist's 187, takes 118 and removes 55 as
  copies (experiments/expand_data/README.md).
- **Why:** nothing can check a row with no person against held-out recordists (D2), and each such row is an account of
  its own: what one shows says nothing about the next. Fer Willemse's tapes date from 1986
  to 1989; the 4 xeno-canto rows of the held-out recordist who shares the surname are from 2024 to 2025, 35 years
  apart, with no shared date.
- **Reopen if:** a Fer Willemse file matches a held-out recording, or the rows with no person gain a recordist.

### D15. Low-rate and very short files left out (9 Dec)

- **Chosen:** leave out files with a native rate under 44.1 kHz and files under 4.9 s. This is the rule ECO already
  uses, applied to every new source before preparation.
- **Given up:** about 3.6% (low rate) and about 6% (short) of iNaturalist's files.
- **Why:** a file under 4.9 s cannot hold a 5 s window, and a file recorded below 44.1 kHz cannot fill the 0 to 22 kHz
  input. One rule for all added sources keeps them comparable.
- **Reopen if:** the rate-mix question reopens (R8).

### D16. Unused xeno-canto rows added as a subset (9 Dec)

- **Chosen:** add the unused xeno-canto rows as a subset, not in full. Of the unused wav rows in data/records.csv
  (D4), those from a recordist new to the species (771) plus those of species under 50 train recordings: 2,087 rows,
  2,035 after dropping the 52 no-derivatives rows (D5).
- **Given up:** 2,128 rows by two recordists already in train, on species that are well covered.
- **Why:** the recording count per species is the one finding in the diversity analysis (experiments/diversity). More
  recordings from the same two recordists on well-covered species add no recordist new to a species and nothing to the
  thinly covered species.
- **Reopen if:** the per-species results of the expanded-data run show well-covered species still gaining from
  recording count.

### D17. BioAcoustica temperature labels (9 Dec)

Superseded by D39: temperature training does not use BioAcoustica thermometer labels (listing estimate 716 recordings by
new people, 242 lamp-lit, 378 caged, 94 species; as built in D32 and experiments/expand_data/README.md).

### D18. Fingerprint design: sign of the double difference (9 Dec)

- **Chosen:** the sign of the time-and-band double difference of dB band energy; a pair matches at a normalised
  cross-correlation of 0.0825 or more over 4 s of overlap. Design, settings and limits:
  experiments/expand_data/FINGERPRINT.md.
- **Given up:** the planned median-subtracted form, under which a regular song's rhythm dominates the score. With signs,
  only bit-identical audio scores 0.99 or more, so the plan's found-copy rule finds exact duplicates only.
- **Blind to:** anything past 60 s, a shared part under 4 s, a copy that lost its song's band, and another tape speed
  (unmeasured; a train recordist's own tapes match at 0.08 to 0.84).
- **Reopen if:** a copy scores under the threshold, or the screen has to see past 60 s.

### D19. Files described as altered audio left out (9 Dec)

- **Chosen:** remove an iNaturalist file whose description mentions a bat detector, heterodyne or time expansion
  before the leak rules: 136 rows, 91 of them by this rule first (experiments/expand_data/README.md).
- **Why:** such a file does not hold the song at the frequency and tempo produced, and the input takes both as recorded.
  The xeno-canto pool already leaves altered recordings out (data/select_xc_subset.py). The flag comes from the text;
  nothing checks the audio itself.
- **Reopen if:** a conversion restores altered files, or the flag turns out to catch mostly plain recordings.

### D20. Museum tapes: speech-avoiding 60 s span, flagged windows dropped (9 Dec)

- **Chosen** (experiments/expand_data/SPEECH.md): museum tapes train from a 60 s span chosen to avoid speech; drop
  windows flagged as speech (voiced frames in the 300 to 1000 Hz band). The iNaturalist drop list exists but stays
  unapplied (precision 0.04 on phone recordings).
  - In a recording with a flagged window, a song window stays only if it still passes the song rule against the
    background of the unflagged windows. A spoken announcement is quieter than the field recording after it, so
    against prepare's all-window background steady field noise can pass. The cache recomputes the background (each
    bin's median over the live frames) and `prepare_data.excess_p99` from the stored float16 windows; prepare takes
    the median before rounding, so the two statistics can differ by the background's rounding.
- **Given up:** the first minute of 837 tapes, 36 tapes with no song window left in the span, and song windows taken for
  speech (precision 0.91).
- **Why:** most tapes open with a spoken announcement of the species, the place and the thermometer reading (915 of 975
  have a flagged window in their first 60 s), and speech must not reach either network. The flag finds 31 of 31
  held-back speech windows.
- **Reopen if:** speech turns up in a cached window, or a flag with usable precision on phone recordings exists.

### D21. Fingerprint hits against two different held-out recordings (9 Dec)

- **Chosen:** D12's two-hit clause needs two files of one account matching two different recordings of one held-out
  recordist. It never confirms an xeno-canto account whose recordist field is, to the letter, a fold-1 train or
  ECO-train recordist. Agreement in date or place still confirms a copy for every account.
- **Why:** several floor-level hits on one recording are one piece of evidence from a regular song (D18). Applied to any
  two files, the clause would remove 560 of 590 rows of one training recordist on floor-level scores (0.08 to 0.10).
  Counts as run: experiments/expand_data/README.md. The split keeps recordists apart, so a training recordist is never
  a held-out one; that account's hit files still go by the fingerprint rule, and only the comparison against the
  held-out set applies the clause, which the plan states for held-out recordists only.
- **Reopen if:** a held-out recordist's account turns up whose files match one held-out recording only.

### D22. Same-outing rule falls back to the country (9 Dec)

- **Chosen:** where either side lacks coordinates, the same country, or an unknown one, counts as near for the
  same-outing rule. The account goes.
- **Given up:** 30 accounts with 1,610 files hit only through the country, 1,305 of them removed by no other rule
  (313, 263, 177 and 177 in the four largest).
- **Why:** 602 of the 625 ECO-test recordings have no coordinates, nor do 87 test and 16 val recordings
  (experiments/expand_data/README.md).
- **Reopen if:** those held-out recordings gain coordinates.

### D23. Removal does not pass along account links (9 Dec)

- **Chosen:** a leak rule removes the account it hits. An account that only shares a recordist unit with a removed
  account keeps its files.
- **Given up:** 24 selected accounts sharing a unit with a removed account, 661 selected files
  (experiments/expand_data/README.md, named residual risks).
- **Why:** a link says two accounts score as one unit; a removal says a rule has evidence against that account.
  Passing removal along would remove accounts no rule has evidence against, and units chain.
- **Reopen if:** one of the 24 proves to be a held-out recordist, or the residual grows on a rerun.

### D24. Duplicate audio among the new files (9 Dec)

- **Chosen:** remove all byte-identical files filed under two species (184, in 89 groups). Of byte-identical files of
  one species the lowest id stays (165 removed), and so for fingerprint copies across accounts on D30's evidence (22).
  Counts: experiments/expand_data/README.md.
- **Why:** one clip under two species is one input with two answers. A second copy adds no recording, counts twice
  toward the cap (D33), and across the two parts would put a dev recording in training. Where a source gives no
  sha256 (xeno-canto), the hash and length of the decoded audio stand in, because two uploads of one file decode to
  the same samples.
- **Reopen if:** the observations settle the species of the conflict groups.

### D25. Species names mapped through the GBIF backbone (9 Dec)

- **Chosen:** map source names to the 203 classes through the GBIF backbone, synonyms and spelling variants
  included (BioAcoustica: 1,424 exact). Source name and match kind stay in the manifest
  (experiments/sourcing/DOWNLOADS.md, species mapping).
- **Given up:** a literature check of each mapping. Four synonym mappings merge names some authors keep apart and bring
  in 13 selected tapes.
- **Why:** museum tapes carry the names of their time. Without synonyms 164 class-species rows would not map, 97 of
  them selected.
- **Reopen if:** the class list splits a merged name (D7), or a merged species does worse after the addition.

### D26. Deferred BioAcoustica files stay unfetched (9 Dec)

Superseded by D41 and D43: files.audioblast.org fails the source gate. experiments/sourcing/DOWNLOADS.md lists the
260 deferred files.

### D27. Name rule: given name plus initials, Cyrillic and Greek, name groups (9 Dec)

- **Chosen,** three additions to D12's name rule: a given name followed by surname initials matches when a second fact
  (country, unknown country, or a fingerprint match) supports it; one fixed table converts Cyrillic and Greek names to
  Latin letters; rebuild held-out names from the person groups of create_splits.people, so every spelling and joint
  credit of a held-out person stays held out.
- **Given up:** the 3 accounts (9 files) only this clause removes, if they are other people; possible matches (242
  iNaturalist files) go with exact ones. Names in other scripts compare by login only (counts:
  experiments/expand_data/README.md).
- **Why:** logins often shorten a name this way. A given name and one letter is weak evidence, so a second fact decides.
- **Reopen if:** a held-out recordist turns up under a login or a script the rule cannot read.

### D28. Files close to a held-out recording go on their own (9 Dec)

- **Chosen:** remove a file of the same species within 3 days and 30 km of any held-out recording (where a place is
  missing, within 1 day in the same country). Only the file goes; the same-outing rule that removes accounts stays
  narrower.
- **Given up:** 17 files, 6 of which no other rule removes (experiments/expand_data/README.md).
- **Why:** a recording a day or two later at the same site could hold the same animals on the same equipment: too
  little to remove an account, enough not to train on the file.
- **Reopen if:** a file kept just outside the margin proves to be a held-out recordist's.

### D29. iNaturalist accounts tied to training are not dev accounts (9 Dec)

- **Chosen:** an iNaturalist account with any tie to a training recordist (a loose name match, a shared date and place,
  two or more fingerprint matches to training) or a lone hit against a held-out recording is not a dev account, and
  gets no link either. Rules and counts: experiments/expand_data/README.md, the dev set.
- **Given up:** the dev part shrinks from 1,664 to 1,048 selected files and from 60 to 52 species; 13 accounts the
  draw picks for dev train instead (621 files); one, with 447, would be 27% of the dev part. 88 accounts are out by
  name alone.
- **Why:** weak evidence is not enough to link an account to a training recordist (D30) but is enough not to measure on
  it. A training recordist in the dev part would turn E5's "kept" evaluation into accuracy on a known recordist.
- **Reopen if:** D11's clause fires, or the dev part is too small to give a range excluding zero for a real gain.

### D30. Fingerprint links need a score of 0.30 or agreeing date and place (9 Dec)

- **Chosen:** a link between two new accounts, or naming a new account as a training recordist, needs a fingerprint
  score of 0.30 or more, or agreement in date (3 days) and place (30 km). Against the held-out set, date or place alone
  still confirms a copy (D12, D21), because there removal is the cautious direction.
- **Why:** a link puts every file of an account under one recordist. The looser rule would put 457 files under one
  training recordist on scores of 0.08 to 0.14 between recordings over 1,000 km apart. 0.30 lies above every best
  ECO-train score against fold-1 train except one copy-like pair at 0.61 (the next is 0.16), and below the 5th
  percentile of every re-encoding at the gate (0.44 to 0.56).
- **Given up:** 31 threshold pairs agreeing in date or place only are not links (15 against training, 16 between new
  accounts). As run, 3,202 units are distinct.
- **Reopen if:** two units prove to be one person, or copies of training recordings score under 0.30 and disagree
  in date or place.

### D31. The selection stays frozen (9 Dec)

- **Chosen:** the first selection and its removed list are the base (experiments/expand_data/frozen/), passed to
  reruns with `--freeze` and `--freeze-removed`. No rerun removes or redraws a frozen row; a new row is never dev and
  comes after the frozen rows of its species; a leak-rule hit on a frozen row stops the run. Compute the lone-hit
  ceiling (D12) only for sources whose files are all on disk.
- **Given up:** a late file cannot change an earlier decision even where it is evidence.
- **Why:** files arrive over time (950 of the 2,035 xeno-canto rows are on disk at the freeze), and caches and runs
  build on the selection as it stands.
- **Reopen if:** a leak rule hits a frozen row, or a new source needs dev observers of its own.

### D32. BioAcoustica thermometer fields (9 Dec)

- **Chosen:** take a BioAcoustica reading only in degrees Celsius between 0 and 50; the label is the mean of the
  start and end readings, and none when they differ by more than 5 °C. Lamp, sun and cage come from the light,
  substrate, note and biotic-factors fields.
- **As run** (1,024 selected tapes): 808 labelled (806 means), lamp-lit 257, sun 353, caged 463; cached, 767 labelled
  recordings on 106 species, 11 to 37 °C (experiments/expand_data/README.md).
- **Why:** no one temperature describes a recording during which the thermometer moves more than 5 °C, and the trainer
  refuses an extra-cache temperature outside 0 to 50.
- **Reopen if:** a source gives readings in another unit, or D8's lamp test needs a finer lamp flag.

### D33. Cap of 200 and dev limit of 30 counted at cache build (9 Dec)

- **Chosen:** `model/cache_ext.py --train-cap 200 --dev-limit 30` walks each species' selected recordings in D10's
  order and takes a recording with a song window until 200 train or 30 dev recordings are in. Only the iNaturalist
  cache has a cap and a limit. As run: 4,454 train and 452 dev recordings used, 4,060 and 594 over
  (experiments/expand_data/README.md).
- **Why:** only preparation shows whether a file has a song window, so a cap counted on the selection would count
  empty files.
- **Reopen if:** D10's clauses fire.

### D34. Spectrogram shards deleted after cache verification (9 Dec)

Delete spectrogram shards once the cache built from them passes verification.

- **Chosen:**
  - The shards a prepare step writes are an intermediate. Once a cache built from them passes its sanity check, the
    shards go.
  - Done so far for ECOSoundSet: `data/.cache/eco/spectrograms/` is gone; its raw audio (`data/.cache/eco/audio/`),
    `clips.csv`, `decoded.csv`, the v3 cache and the ECO-train fingerprint store stay.
- **Given up:** whatever reads shards directly needs them rebuilt first: `model.cache_eco`, and `data/fingerprint.py`
  for a new ECO-train store.
- **Why:** disk. The trainer and the scorers read caches, never shards, and the kept audio can make the shards again.
- **Rebuild:**
  - Move `data/.cache/eco/clips.csv` and `decoded.csv` aside first, because a rerun counts every recording listed in `clips.csv` as done.
  - Then rerun the ECO prepare step with its original flags:

```
uv run --offline python data/prepare_data.py --w 256 --h 64 --records data/.cache/eco/records_prep.csv \
    --out data/.cache/eco/spectrograms --clips data/.cache/eco/clips.csv --decoded data/.cache/eco/decoded.csv \
    --failures data/.cache/eco/prepare_failures.csv --failure-log data/.cache/eco/prepare_failures_log.csv \
    --workers 6 --max-gb 60
```

  - The new `decoded.csv` carries the SHA-256 of each decoded signal, to compare with the one moved aside.
- **Reopen if:** a model or a check needs a representation the caches do not hold (D1).
- **Held:** the iNaturalist and xeno-canto shards stay until the naming decision is on record, the final xeno-canto
  cache with the late rows exists, and D9's pass over them finishes. That pass pools windows under D9's rule and
  writes each cached recording's background, level and median band levels beside the caches. A cache defect found
  before then costs no second download.

### D35. Frozen reruns never stop on a late file (9 Dec)

- **Chosen:** under `--freeze` pin the fingerprint threshold at the frozen run's 0.0825; report the 2% ceiling, which
  moves nothing. A late file with held-out
  evidence against an account that has frozen rows removes every late file of that account (`new_row_held_hit`) and
  lists the account; make no link that only late files carry to a frozen dev unit; reruns chain.
- **Given up:** the screen does not decide the frozen rows of such an account. It exits with code 3, and nothing
  trains on the output until the account gets a judgment by hand.
- **Why:** reruns run unattended between training runs. The rerun tried at 1,400 of 2,035 xeno-canto files finds no
  such account and adds 409 training rows. No left-out link moves an account into or out of a group that holds a
  frozen dev account, so which links the screen leaves out does not depend on the order it reads them in.
- **Reopen if:** a run exits with code 3, or a rerun passes a threshold other than 0.0825 (a gate recall under 0.99
  switches on the widened outing rule).

### D36. Rules added after the freeze apply to late rows only (9 Dec)

- **Chosen:** three screen additions (four more Cyrillic letters and any word of three or more letters as the given
  name; no dev account whose name matches a selected xeno-canto or BioAcoustica recordist; identical decoded
  xeno-canto audio as a copy) act on rows that arrive after the freeze. For frozen rows, report them and do not apply
  them.
- **Given up:** rule 1 changes no frozen account (0); under rule 2, 2 dev accounts (31 dev files) stay dev rows and
  leave evaluation instead (D37); under rule 3, 10 identical xeno-canto pairs stay, so training draws those 10
  recordings twice as often.
- **Why:** the naming caches rest on the frozen rows.
- **Reopen if:** the selection rebuilds without `--freeze`, which applies all three.

### D37. Dev evaluation excludes recordings tied to training (9 Dec)

- **Chosen:** `experiments/expand_data/dev_exclude_ids.txt` lists 48 dev rows tied to training (16 within 1 day and 5
  km of a training file of another account, 1 by a fingerprint tie, the 31 of D36). `model/score_dev.py --exclude-ids`
  drops them before scoring and records the list's hash. The evaluation has 422 recordings from 203 units on 52
  species (141 lossless).
- **Given up:** 30 cached recordings and 8 units, among them one of the two largest units (21 recordings).
- **Why:** a network can name a dev recording made at the place and time of a training recording from the site or
  the equipment. The list predates scoring any network trained on the new data.
- **Reopen if:** an edit to the list follows a dev-set score (then rerun every evaluation with the new list and
  report both).

### D38. Late rows scored against every held-out fingerprint (10 Dec)

- **Chosen:** after a rerun, score every added row against every held-out fingerprint outside the screen. An id at
  or above the threshold goes into `experiments/expand_data/drop_ids.txt`, which the screen removes as
  `listed_by_hand`; a listed frozen row stops the run.
- **Given up:** an extra step to run outside the screen. Of 2.29 million pairs scored, 2 are at or above 0.08.
- **Why:** the screen scores a file only against same-genus and nearest-spectrum held-out recordings, and changing that
  would change which frozen rows the rules see.
- **Reopen if:** the selection rebuilds without `--freeze`, or the wider pass finds more than a handful of hits.

### D39. BioAcoustica thermometer recordings not used for temperature (10 Dec)

Superseded in part by R20: TW23 is the temperature network. The museum labels stay unused.

- **Chosen:** v3_s0 stays the temperature network. TB (seed 1, the 767 museum recordings with a thermometer label added, D17) gets 3.700 °C recordist-balanced error on fold-1 val against 3.264 for its control T0: +0.436 °C, range +0.118 to +0.776. E5 rejects a change whose range on the first seed pair is wholly on the worse side, so TB0 does not run.
- **Given up:** 767 thermometer labels on 106 species, the only added temperature data.
  - Pooled and species-balanced error move little (+0.071 and +0.059 °C, ranges including zero).
  - With the true species given, TB is 0.144 °C better (range including zero), so there may be a way to use these labels that this recipe does not find.
- **Why:**
  - The rule predates the run. The main measure moves by twice the seed gap in the wrong direction.
  - Keep the rule although the difference rests on few recordings. The 28 one-recording recordists carry +0.389 of it, the 13 recordists with five or more recordings change by +0.024, and the control's final pass is the lowest of six same-seed runs on those 28. Changing a rule after seeing the result is what the rule exists to prevent.
- **Known since** (experiments/expand_data/README.md):
  - The loss is a flatter response outside 21 to 30 °C (slope on truth 0.415 to 0.284; four other seed-1 runs without museum data 0.388 to 0.431).
  - T0's predictions do not follow the museum labels (within-species slope +0.053, +0.239 on val).
  - One seed. The size rests on 28 one-recording recordists, the direction does not.
- **Reopen if:** one of these runs, each a new experiment under E3 and not a rerun of TB, none of them planned:
  - the museum draws matched to fold-1 train's share per temperature band (56% between 21 and 30 °C against the museum's 74%), or given a per-source offset or a reduced weight;
  - a control with the 50 tier D labels left out, 1,860 batches a pass and no museum data, which separates the tapes from the other two changes;
  - the seed-0 pair (TB0 against v3_s0), which E5 does not allow;
  - a recipe that reads temperature without passing through the species posterior.

### D40. Expanded set and xd_N1 are the current naming data and network (10 Dec)

- **Evaluated under E5** (experiments/expand_data/screen_N1.json, screen_N1b.json, dev_scores.json;
  experiments/ensembles/pair_results.json). Fold-1 val, species-balanced top-1, new minus control, 2,000 draws:
  - seed 0 +2.8 points (63.6 against 60.7, range -1.2 to +10.0); seed 1 +4.3 (64.6 against 60.4, range -1.4 to +8.6);
  - d +3.6 (range +0.1 to +8.0; the lower end is 0.0 at 20,000 draws); without Poveda +4.3 (range -0.8 to +9.1), both
    pairs positive (+6.0 and +2.5);
  - with the third pair (R12) d is +4.3 (range +0.9 to +8.5), all three pairs positive, +5.6 without Poveda (+0.3 to
    +9.6). Shown better, d above +2.0, with no caveat on the range's lower end.
- **Dev set** (422 recordings, 203 units, species_s0's prior on every network): recordist-balanced top-1 +32.0 at seed
  0 (86.1 against 54.1, range +25.9 to +38.0) and +28.0 at seed 1 (85.9 against 57.8, range +22.2 to +34.2). On
  lossless files the mean is +16.2 (range +8.9 to +24.4), on lossy +34.1, so part of the gain is the codec (D6), and
  it is a gain on a source the controls never trained on (the new networks see 4,454 iNaturalist recordings).
- **Chosen:** xd_N1 (seed 0) replaces species_s0 as the naming network: fold-1 val 73.2 pooled, 63.6
  species-balanced, 78.8 recordist-balanced, 87.9 top-5 (species_s0: 70.4, 60.7, 70.5, 84.3). Its training set, the
  frozen selection plus the 725 xeno-canto rows of the first frozen rerun (D31, D35), is current. The temperature
  network stays v3_s0 (D39).
- **Given up:** fold-1 val and the dev set as evidence untouched by a decision; the locked sets stay the only test
  (E1). Neither a single seed pair nor the two-seed averages (+2.7, range -2.1 to +7.1; R10) is clear of zero alone.
- **Reopen if:** the locked test sets, evaluated once at the end, disagree with fold-1 val.

### D41. New audio only from sources that allow AI training (10 Dec)

- **Finding:** www.inaturalist.org's robots.txt sets `Content-Signal: search=yes,ai-train=no` for every agent as a
  rights reservation (its API and file hosts carry no such line). xeno-canto.org's robots.txt disallows AI crawler
  user agents from the whole site; observation.org's disallows the same user agents, and its file host serves a bot
  check. The recordings carry their recordists' licences, most of which allow reuse.
- **Chosen:** every recording already downloaded and cached stays, including the 94 iNaturalist uploads listed through
  the API since the 23 Nov export and the late xeno-canto rows on disk. Fetch nothing further from inaturalist.org,
  xeno-canto.org or observation.org, by any host or route; the code that listed inaturalist.org is gone. The
  iNaturalist listing (`data/.cache/inat/listing.csv`) is the GBIF copy exported 23 Nov 2026, and the late
  uploads, listed from api.inaturalist.org/v1 before D41, sit in `data/.cache/inat_late/`. Use a new source only if
  all hold:
  - its robots.txt allows the path for AI crawler user agents and for `*`;
  - it sends no `ai-train=no` content signal or equivalent reservation (robots.txt, HTTP headers, page meta, terms);
  - its terms do not forbid automated download or machine-learning use;
  - each file's licence allows derivative use (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA, public domain);
  - it needs no account, key or bot check.
  - A gate in code, which every host passes before any fetch, enforces this (D43).
- **Given up:** the remaining xeno-canto rows (386 listed, not fetched), further iNaturalist uploads and observation.org
  records. Fold-1 val and test and the iNaturalist dev set are unchanged.
- **Why:** the platforms have stated they do not want their sites used for AI training. Data already held
  when the reservation came to light stays, so the current networks and their evaluation sets stay comparable.
- **Reopen if:** a platform publishes an AI-training permission or a data release for this use, or withdraws the
  reservation.

### D42. Late rows go in caches of their own, unused by any network yet (10 Dec)

- **Chosen:** 621 training recordings sit in three extra caches beside the v3 caches, all train (D31):
  - `xc/v4_late`: 340 xeno-canto rows on disk that the N1 rerun lists as not downloaded;
  - `inat_late/v4`: 94 iNaturalist uploads listed through the API since the 23 Nov export (both held under D41);
  - `gbif_media/v4`: 187 from GBIF sound datasets, screened as a login source (rule d and the home range apply; the
    account is the dataset and the credited person), with the file's own licence (D5), the backbone key (D25) and
    altered-audio words as a flag (D19). No speech drop list: these are field clips (D20).
  - D10's cap counts across caches (`model/cache_ext.py --cap-used` counts the v3 cache's used iNaturalist train rows
    first), so the 9 species already at 200 take no late row.
  - A late file with a held-out hit goes on the D38 hand list: INAT53587861_122424, 0.0879 against an ECO-test
    recording.
  - Date, time, place and any thermometer value sit in each cache's `meta_rows.csv` (`data/cache_meta.py`), not in
    records.csv, so the trainer's contract is unchanged.
- **Given up:** 682 late iNaturalist files with no licence or a no-derivatives licence; GBIF datasets whose own host
  does not serve their files on https (Tierstimmenarchiv, both ZFMK sets), and the 1,139 ZFMK DORSA files
  credited to held recordists; one cache per source.
- **Why:** the networks of record train on the v3 caches, which stay byte-identical, and a run can add the late rows
  as one arm. D10 is a cap per source, so two caches of one source must not double it.
- **Reopen if:** a run adds the late caches (E5 then judges them), or D10 reopens.

### D43. D41 in code: a host passes a gate before any fetch (10 Dec)

- **Chosen:** `data/source_policy.check_host` runs before any request to a host beyond its robots.txt and terms pages,
  and appends its verdict to `data/.cache/policy/verdicts.jsonl`. The gate blocks a host when:
  - it is under a domain D41 shuts;
  - its robots.txt disallows the path for any token of `AGENTS` in `data/source_policy.py`, three AI crawler user
    agents and `*` (RFC 9309: a User-agent line matches on its product token; up to 5 redirects; a robots.txt that
    answers 4xx has no rules, a 5xx or no answer blocks);
  - robots.txt, a header, a page meta tag or `/.well-known/tdmrep.json` reserves AI training or text and data mining
    (Content-Signal `ai-train=no`, X-Robots-Tag `noai`, `tdm-reservation` 1);
  - it answers a generic agent with a bot check or filter (a Cloudflare or AWS WAF challenge, a Mod_Security refusal,
    or a file answer of 401, 403, 406 or 429);
  - its terms are unread or forbid automated download or machine-learning use (the TERMS table, read by hand).
  - Check the licence per file (D5).
- **Allowed:** api.gbif.org, s3.hpc.ut.ee (PlutoF), ans-images.ansp.org (ANSP), datadryad.org (one request every 5 s),
  and data.meteostat.net for station temperatures only (CC BY 4.0; its terms bar only automated account creation).
- **Blocked** (per-host verdicts in experiments/sourcing/DOWNLOADS.md, third to fifth rounds):
  - Wikimedia Commons, whose User-Agent policy asks for a contact address; the 2 files fetched before its 429s are
    gone.
  - files.audioblast.org (disallows AI crawler user agents, sets `ai-train=no`), so no further BioAcoustica files,
    the 260 deferred ones included.
  - By robots.txt: OSF, the NHM data portal, ScienceBase, the ALA biocache, Mendeley Data and six Dataverse
    installations. By terms: Figshare, DataCite, songsofinsects.com, Mendeley Data. By a bot check or filter: Zenodo,
    Harvard Dataverse, figshare.com and SINA (406), although SINA's CC BY-SA 4.0 licence and per-recording air
    temperatures would pass.
  - With no route or unread terms: Internet Archive, Tierstimmenarchiv, ZFMK. iDigBio has retired its API, and the
    GBIF API serves its data.
- **Why:** a host passes only on evidence, so an unread term or an unanswered robots.txt is a block. Requests carry a
  generic user agent; never change it to get past a filter or to add a contact address.
- **Reopen if:** a host publishes a permission for automated or machine-learning use or drops its bot check, or
  adding a contact address to the user agent becomes allowed.

### D44. A duplicate filter for new data; held training data stays unchanged (10 Dec)

- **Chosen:** `data/dedup.py check` runs before caching, and `model/cache_ext.py --dedup-pass` refuses to build a cache
  unless every row it adds passes. A candidate duplicates a held recording by:
  - id: the same recording id, file sha256 or decoded audio (sha256 and sample count), or a URL or text that names a
    held recording of another source;
  - content: a fingerprint score of 0.0825 against a held-out recording, or D30's copy rule against a training
    recording (0.30, or dates within 3 days, or places within 30 km, 55 km when iNaturalist obscures a place);
  - session: the same recordist, date, species and place (within 1 km) with a score of 0.30 (with no fingerprint, the
    same start minute and a length within 2 s). Two cuts of one singer on one evening score like a regular song,
    0.08 to 0.14, hence the copy level; the audit lists a lower same-session pair as `session_chance`. Clock overlap
    alone does not show that the audio overlaps, since one evening's cuts share a start time. The screen never scores
    two files of one account against each other, so only this rule catches a session one person uploads twice.
  - Keep the held copy, so a duplicate never enters as a new recordist. `dedup register` adds a built cache. The
    audit (`data/dedup.py audit`, `data/.cache/dedup/audit/`) removes nothing.
- **As run:** 24,379 held rows (fold-1 train 7,594, val 856, test 4,353; ECO train 2,913, ECO-test 521; the expansion
  caches' 7,690 train and 452 dev rows); the audit reads held-out rows as ids, decoded-audio hashes and fingerprints
  only.
  - No id match crosses a split. 44 fingerprint hits do, scoring 0.083 to 0.148 (`held_out_hit` in
    `split_crossing.csv`): 20 ECO-test and 11 fold-1 val or test against fold-1 train; 9 ECO-test, 3 fold-1 val or test
    and 1 dev against ECO train.
  - `proposed_removals.csv` proposes 358 removals of train rows by direct hits only: 315 pair two training rows
    (70 by id, 245 by content) and 43 carry a `held_out_hit`. By cache: ECO train 179, fold-1 train 125, xeno-canto 26,
    iNaturalist 23, BioAcoustica 5.
- **Given up:** training still draws the 315 duplicate training rows, and the 43 rows with a lone held-out hit stay, although
  D38's rule b would remove such a row if it arrived new. Against training, a new copy under 0.30 that agrees in
  neither date nor place passes.
- **Why:** a duplicate within training wastes training and puts no held-out recording into it. Removing rows would
  change the data of the networks of record (xd_N1, v3_s0) and of reported results (D31, D36). The 44 hits score under
  D30's copy level, in the range a regular song gives between different recordings (D18).
- **Locked rows:** during the audit `dedup.read_cols` read one fold-1 test row's species, recordist, date and place
  from data/records.csv outside data/TEST_LOCK's guarded path. It read no temperature, nothing used it, and the claim
  made from it no longer stands. `dedup.guard_locked` now stops before opening the file when a caller asks for a
  locked id or gives no id list; `data/make_attribution_more.py` and `data/inhouse_labels.py` read through it,
  `make_attribution.read_columns` can keep only a cache's own ids, and tests/test_dedup.py proves the refusal.
- **Reopen if:** a training set gets a rebuild from scratch (the proposed removals then apply), or a listening check finds a
  real copy among the 44 split-crossing hits.

### D45. In-house temperature labels sit beside the typed column, unread by training (10 Dec)

- **Chosen:** `data/inhouse_labels.py` writes `label_kind`, `label_c` and `label_detail` into each cache's
  `meta_rows.csv`, never into `temperature_c`. A row's label is the first kind that gives one:
  - typed_field: an iNaturalist observation field for air temperature;
  - remark_explicit: one number with a unit in the recordist's text, or a range of at most 5 °C (its mean);
    convert Fahrenheit;
  - remark_read: a stated number read by hand (`data/.cache/labels/remark_read.csv`, 18 rows);
  - station: R15's rule unchanged, the v3 caches taking R15's labels as built; 16 more station-years come from
    data.meteostat.net through the D43 gate;
  - paper_table: a temperature per recording id from a published table. A search finds none, so it is empty.
  - A row with a typed `temperature_c` gets none, and no label comes from the song.
  - Read a bare "degrees" on one American collector's ANSP tapes as °F from 61 to 76 and as °C from 20 to 30.6.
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

### D46. Sourcing stops: open data runs out under D41 (10 Dec)

- **Finding:**
  - D41 blocks every remaining host read (D43). Each host that holds class-species song audio with open files
    already serves the project or fails the gate.
  - Dryad: 409 datasets from 45 song and temperature queries, 6 with audio (46 files), none of a class species
    and none with a temperature per recording.
  - Out-of-class species against a bar of 20 recordings from 3 recordists (D7 states none): 0 species on hosts
    that pass D41; 2 grasshoppers (57 recordings) with the BioAcoustica tapes already on disk; 85 species (43 of
    them crickets) only when rows on blocked hosts count, 6,733 of their 6,968 recordings being there.
- **Chosen:**
  - Continuous sourcing stops. Re-scan the allowed hosts only occasionally for new files.
  - The class list stays (D7, N5). `data/.cache/expand/candidates/v1/` holds the species table and an empty fetch
    list. Nothing trains on it.
- **Not decided:** whether the 57 tapes of *Chorthippus yersini* and *Euchorthippus pulvinatus* already on disk
  may enter a candidate cache, since D41 keeps held data but their file host fails it.
- **Why:** the project records no audio in-house, so new audio comes only from open hosts, and the reading of the
  open hosts is complete. The out-of-class rows on allowed hosts are ANSP tapes by one recordist, mostly named to genus
  only.
- **Re-scan (12 Dec):** nothing new passes with material worth training on. The Internet Archive passes and holds
  28 mp3 soundscapes that name a class species, 20 of them *Oecanthus pellucens*, with no temperature. PANGAEA and
  the Pensoft journals pass and hold no class-species audio. Zenodo, Figshare, Edinburgh DataShare, the CSIRO portal
  and the museum archives each fail a gate condition. No host offers thermometer-labelled audio of a class species.
  A written permission from an archive stays the only route to more (Tierstimmenarchiv, ZFMK, xeno-canto, FonoZoo).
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
  - git ignores `selection.csv`, `removed.csv`, `leak_report.json` and `frozen/` under experiments/expand_data.
  - The repository carries the code, the tests, the counts in experiments/expand_data/README.md and, once the runs finish, a list of the recordings used with licence and rights holder for attribution (D5).
  - Docs describe a case by its pattern and a count. They name no login and never put an online account beside a person's name.
- **Given up:** a reader of the repository alone cannot repeat the checks on the selection. That takes the downloads and a run of the screen.
- **Why:** the screen's working files say which login may be which named recordist. That is inference about people from public profiles. The screen needs it to keep the held-out set clean, and it has no use published.
- **Reopen if:** a release needs the selection itself. It would then go out as recording ids with licence and rights holder, without the columns that tie accounts to people.

### P3. Invented names in tests, comments and examples (10 Dec)

Tests, comments and examples use invented names and logins. Lines that act on a published credit keep it.

- **Chosen:**
  - A test fixture, a docstring example or a comment never carries a real login or a real recordist's name. Each invented value keeps the property its test needs (initials, hyphenation, script, accents, word order).
  - A line that selects or groups rows by a published credit keeps the credited name: the split's same-person list, the ECO split, the temperature-label rules, the gate's filters, the cleared recordist of D14, and Poveda throughout.
- **Given up:** fixtures that a reader can trace to the real case that prompted them.
- **Why:** a credit published with a recording is attribution, and a rule that acts on it has to name it. A real login beside a real name in a test is the pairing P2 keeps out, and a real name in a fixture adds nothing the invented one does not.
- **Reopen if:** a data file instead of code can drive a rule that names a credited recordist.

### P4. Writing style, checked in the test suite (10 Dec)

Docs speak in one voice: subjectless, active, present tense.

- **Chosen:**
  - An action is a subjectless present-tense verb: "Train xd_NZ0 at seed 0 with noise mixing." "Keep the ImageNet
    ResNet-18: a frozen probe cannot separate it from Cnn14."
  - A result takes its natural subject, the network, run or measure: "xd_N1 scores 73.2% top-1."
  - No first person (`I`, `we`, `our`), no sentence about who decided, asked or cleared a step, no passive (`is`,
    `are`, `was`, `were`, `be` or `been` with a participle).
  - Nothing about the organisation or checking of the work. No em dashes, no step numbers, no stock or hedging filler;
    `robust` only in its statistical sense.
  - Bold marks a template label or one key number, never a sentence. A first line does not restate its header.
  - No name of an AI assistant, its maker or its crawler tokens, in prose or in a code span. A robots.txt fact reads
    "AI crawler user agents"; the tokens stand in `data/source_policy.py` and its tests. `agent` passes after
    `generic`, `every` or `user`.
  - `tools/check_docs.py` checks the mechanical part, including that every backticked repository path and markdown
    link exists; `tests/test_docs.py` runs it.
- **Given up:** a few phrasings that read naturally but match a rule (a dataset name containing a pronoun goes in
  backticks); dated entries in notes/PROGRESS.md carry their date instead of a past tense.
- **Why:** readers new to the project get direct statements of what to do and what it shows; a check keeps later
  edits to the same standard.
- **Reopen if:** a rule's false positives cost more edits than its true hits.

### P5. One wording across the texts (14 Dec)

Each idea has one term, and each file keeps one register.

- **Chosen:**
  - Reader pages (README.md and the model card) say "validation", "the iNaturalist observers" and "mean error", and
    name a run by a phrase with its id: "the expanded-data network (xd_N1)", "the combined network (v3_s0)". Each
    gives the record term once, at first use: "(val in the records and file names)", "(dev in the records)", "mean
    absolute error (MAE)".
  - Record files (notes/, experiments/, data/README.md) say "val", "dev" or "the dev set", "MAE" and bare run ids.
  - In every file: "recordist" ("observer" only for iNaturalist people, "recorder" only for the device); "top-1"
    ("accuracy" only for another paper's metric); "species-balanced" and "recordist-balanced", with the gloss "each
    weighted equally" once on a reader page; "network" for one trained net, "model" for NZ4, TW23 and the card; "the
    study" for the work and "the report" for the README.
  - Form: "N °C" in prose and `degC` in code and keys; "%" for a level and "points" for a difference; one minus sign
    per file; British spelling; sentence-case headings. On a reader page a range reads `[a, b]` in a table and "(range
    a to b)" in prose; a record file keeps the form it has.
  - No verb stands in for the passive P4 bans ("gets", "sits", "stays", "holds" in that use): the sentence takes
    its real actor as subject. A subject does only what it can do: Dolbear describes a pattern, a law does not.
- **Given up:** rewording the dated records (this file, notes/PROGRESS.md, the two PLAN.md). They change for an error
  or for a term this entry retires, and for nothing else.
- **Why:** two names for one set or one score make a reader stop to check whether two things differ.
- **Reopen if:** a new reader page needs a term neither register covers.
