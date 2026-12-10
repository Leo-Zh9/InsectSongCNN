# Expanded training data: iNaturalist, BioAcoustica and more xeno-canto

Question: does adding recordings from many new recordists (iNaturalist observers, museum tapes from BioAcoustica,
and the unused xeno-canto rows) make the naming network better on recordists it has not heard, and do the
BioAcoustica thermometer readings make the temperature network better?

**Status: the data is built and screened; the runs that answer the question are pending.** This page holds what
was added, how leakage is controlled, the dev set, the measured seed gap and the commands. The "Results" section
is a skeleton until the runs finish.

Plan: `PLAN.md`. Fingerprint: `FINGERPRINT.md`, `fingerprint_gate.json`. Speech flag: `SPEECH.md`,
`speech_validation.json`. Seed gap: `seed_gap_naming.json`. Decisions: `notes/DECISIONS.md` D10 to D34, E3, E5,
R6, R7, R9, P2.

Code: `data/fetch_inat.py`, `data/fetch_bioacoustica.py`, `data/select_xc_subset.py`, `data/prepare_ext.py`,
`data/speech_flag.py`, `data/fingerprint.py`, `data/fingerprint_gate.py`, `data/build_expansion.py`,
`model/cache_ext.py`, `model/score_dev.py`, and the tests of the same names under `tests/`.

Not in the repository (DECISIONS P2): `selection.csv`, `removed.csv`, `leak_report.json` and `frozen/`. They tie
online accounts to people. Every count below that is not from a tracked file comes from `leak_report.json` as
written by the first, freezing run of the screen, or from the caches under `data/.cache/expand/`.

## Results

**Temperature: rejected. Naming: pending.** The temperature run with the BioAcoustica thermometer recordings (TB) is
worse than its control on the main measure, with a range wholly on the worse side, so v3_s0 stays the temperature
network and the second seed pair is not run. The naming rows are filled from `screen_N1.json` and `dev_scores.json`
when those runs are done. Each difference is new minus control, final pass
against final pass, with a paired recordist bootstrap (2,000 draws) on fold-1 val (794 recordings, 59 recordists,
91 species).

Naming (top-1 in points; main measure: species-balanced):

| Pair | Pooled | Species-balanced | Recordist-balanced | Top-5 | Same sign without Poveda | iNaturalist dev, recordist-balanced | Dev, lossless files only |
|---|---|---|---|---|---|---|---|
| N1 minus species_s0 (seed 0) | pending | pending | pending | pending | pending | pending | pending |
| N1b minus C1 (seed 1) | pending | pending | pending | pending | pending | pending | pending |
| Mean of the two pairs (d) | pending | pending | pending | pending | pending | pending | pending |

Temperature (error in °C; main measure: recordist-balanced):

| Pair | Pooled | Species-balanced | Recordist-balanced | Same sign without Poveda | Within-species slope |
|---|---|---|---|---|---|
| TB minus T0 (seed 1) | +0.071 (-0.032 to +0.280) | +0.059 (-0.115 to +0.360) | **+0.436 (+0.118 to +0.776)** | not read | -0.002 (-0.095 to +0.045) |
| TB0 minus v3_s0 (seed 0) | not run | not run | not run | not run | not run |
| Mean of the two pairs (d) | one pair only | | | | |

TB against T0 on fold-1 val (`screen_TB.json`): recordist-balanced error 3.700 against 3.264 °C (species-mean
baseline 3.411), pooled 3.703 against 3.632, species-balanced 3.717 against 3.659. With the true species given to
both networks the difference is -0.144 °C recordist-balanced (-0.477 to +0.185), so what TB loses, it loses in the
read through its own species posterior. TB's own naming is 5.0 points higher pooled (+0.9 to +15.0) and unchanged
species-balanced (+0.1, -4.9 to +5.8).

Outcome per network (rules in `PLAN.md` "Rules, fixed now" and DECISIONS E5):

| Network | Outcome (shown better, kept for coverage, rejected) | On what |
|---|---|---|
| Naming | pending | pending |
| Temperature | rejected | TB minus T0, recordist-balanced error +0.436 °C, range wholly on the worse side (E5, first pair alone) |

What the temperature difference rests on (descriptions from the saved final-pass predictions, no ranges):

- **A few recordings.** 28 of the 59 val recordists have one recording. Those 28 carry +0.389 of the +0.436; the 44
  recordists with three or fewer recordings (65 recordings) carry +0.398. The five largest contributors (7 recordings)
  carry +0.262, and without them the difference is +0.191. The 13 recordists with five or more recordings (721
  recordings) change by +0.024 on average. Without Poveda the difference is +0.443, the same sign.
- **The control's final pass is a low one.** On the 28 one-recording recordists T0 has the lowest error of the six
  seed-1 temperature runs (2.952 °C; the others 3.111 to 3.521, TB 3.773). Four other recipes at the same seed, none
  with museum data, read +0.007 to +0.214 against T0 on the main measure. TB is still above all of them (3.700 against
  3.264 to 3.478).
- **It appears in the last stage.** The two runs are level after the second stage (3.400 and 3.407). Over the ten
  passes of the last stage T0 stays between 3.21 and 3.38 and TB climbs to 3.700. Pooled, TB is below T0 at 15 of the
  18 passes.
- **It sits where TB names the species wrong.** Recordings TB names wrong carry +0.332 of the +0.436. Recordings whose
  top species differs between the two networks (310) go from 4.088 to 4.262 °C pooled; the other 484 do not change
  (3.340 to 3.345). This fits the read with the true species given, where TB is not worse.
- **Where the labels are.** 74% of the museum labels lie between 21 and 30 °C (56% of fold-1 train, 63% of val), and
  two recordist units hold 763 of the 767. On val TB is better from 21 to 30 °C and worse below 21 and at 30 and
  above. Predictions did not move toward the museum means of a species (correlation -0.10 over 60 species).
- **Lamp-lit recordings.** Val species that gained lamp-lit tapes (36 species, 265 recordings) change by +0.241 at
  species level, species that gained only other tapes (24, 247) by -0.083, species that gained none (31, 282) by
  -0.043. The lamp group's excess rests on two species with two val recordings each (+0.061 without them), and TB does
  not read lamp species lower, as it would if a lamp had warmed the insect above the thermometer.
- **What cannot be told apart.** TB differs from T0 in three things at once: the 767 tapes, the 50 tier D labels left
  out, and passes 11% longer. And no read on saved predictions separates "the control was low on a few one-recording
  recordists" from "the tapes hurt the read through the posterior". The seed-0 pair would, and the rule fixed before
  the run says not to train it.

Descriptions to add with the results: the per-species change on fold-1 val against what each source added; N1's
saved logits scored with species_s0's prior; lossy minus lossless on the dev set; TB minus T0 on val species that
gained lamp-lit recordings against those that gained only other BioAcoustica recordings.

## What was added and from where

- **iNaturalist**: research-grade sound observations of the 203 class species, listed from the GBIF copy of
  iNaturalist and fetched from iNaturalist's own file hosts. Recordings by 3,636 accounts, most of them lossy
  files.
- **BioAcoustica**: the Natural History Museum tape collection (files on files.audioblast.org). Tapes by a few
  recordists, many with a thermometer reading, nearly all lossless.
- **xeno-canto subset**: rows of `data/records.csv` that are in no part of the fold-1 split, taken when the
  recordist has no train recording of that species or the species has fewer than 50 train recordings (D16). Their
  audio is decoded while streaming, and the subset was not complete when the selection was frozen.

The training sets these join: fold-1 train (7,594 recordings, 203 species, 26 recordists) and ECO-train (2,913
recordings with a song window, 99 species, 34 recordists).

Counts per source at each stage. A removed file is counted once, under the first rule that hits it.

| Stage | iNaturalist | BioAcoustica | xeno-canto subset |
|---|---|---|---|
| Rows in the listing | 23,493 | 3,700 | 2,035 |
| Candidates (rows on a class species; for BioAcoustica also every fetched row) | 14,796 | 2,014 | 2,035 |
| Files on disk when the screen ran | 14,536 | 1,714 | 950 |
| Removed: not usable | 2,275 | 603 | 1,085 |
| Removed: names no person (D14) | | 179 | |
| Removed: rules against held recordists and held recordings | 2,430 | 141 | 12 |
| Removed: copies and species conflicts | 513 | 67 | 11 |
| Removed in all | 5,218 | 990 | 1,108 |
| Selected, train | 8,530 | 1,024 | 927 |
| Selected, dev | 1,048 | 0 | 0 |
| Species, train / dev | 111 / 52 | 139 / 0 | 116 / 0 |
| Recordist units, train / dev | 2,713 / 451 | 18 / 0 | 24 / 0 |
| Units that are existing training recordists | 9 | 2 | 8 |
| Lossless among the selected, train / dev | 1,511 / 280 | 1,023 / 0 | 927 / 0 |
| Used in the cache, train | 4,454 recordings, 14,368 windows | 981 recordings, 7,695 windows | cache not built yet |
| Used in the cache, dev | 452 recordings, 1,440 windows | | |

What "not usable" holds:

| First rule | iNaturalist | BioAcoustica | xeno-canto subset |
|---|---|---|---|
| Native rate under 44.1 kHz (D15) | 1,595 | 7 | |
| Under 4.9 s (D15) | 534 | 12 | |
| Description says the audio was altered (D19) | 91 | | |
| No fingerprint, so the copy rule cannot see it | 33 | | |
| Licence outside D5 | 19 | 73 | |
| Species outside the 203 classes (fetched for its thermometer reading) | | 424 | |
| File not on disk (for xeno-canto: shards not complete) | 3 | 87 | 1,085 |

From selected to used:

- **iNaturalist** (cap of 200 train recordings and limit of 30 dev recordings per species, counted at cache build
  over recordings with a song window, D33): 4,454 train recordings used on 111 species from 1,382 units, 916 of
  them lossless; 4,060 over the cap; 16 with no song window. 452 dev recordings used; 594 over the dev limit; 2
  with no song window. 9 species reach the cap. 9 of the train units, with 152 recordings, are existing training
  recordists.
- **BioAcoustica** (no cap): 981 tapes used on 137 species from 17 units, 980 lossless; 37 selected tapes have no
  song window and 6 have no window left once the speech windows are dropped. 540 song windows of the tapes used
  are dropped as speech. A tape's backgrounds come from its windows that are not flagged, and 65 further windows,
  in 44 tapes, are left out because they fail the song rule against that speech-free background; no tape loses
  every window to it. The cache holds 7,695 windows (D20, `SPEECH.md`). 2 of the units, with 117 tapes, are
  existing training recordists.
- **BioAcoustica thermometer labels**: 767 of the 981 tapes carry a label, on 106 species, 11 to 37 °C, all
  lossless, from 6 units new to temperature training. Two of those units hold 763 of the 767 (660 and 103). 235
  are lamp-lit, 339 in sun and 419 caged (D17, D32).
- **xeno-canto subset**: 927 of the 950 rows on disk are selected. The other 1,085 rows are screened by a rerun
  with the first selection frozen (D31) before the cache is built, and the counts of this column are replaced
  then.

Species: the iNaturalist train part and the BioAcoustica cache together cover 159 of the 203 classes; with the
927 selected xeno-canto rows, 180.

Licences of the recordings used: iNaturalist CC BY-NC 3,734, CC BY 1,000, CC0 122, CC BY-SA 40, CC BY-NC-SA 10;
BioAcoustica CC BY 797, CC BY-SA 184; selected xeno-canto rows CC BY-SA 785, CC BY-NC-SA 142.

## How leakage is controlled

The held set is fold-1 val and test plus ECO-test. Of a held recording the screen reads the id, recordist, date,
place, species and genus, for exclusion only; never a temperature. The screen (`data/build_expansion.py`) removes
new files and accounts that could be a held recordist's or a copy of a held recording, removes copies of training
recordings, links accounts into recordist units, and draws the dev part. The fingerprint it uses is described in
`FINGERPRINT.md` (D18).

### The rules

Counts are files hit by the rule, whatever else hits them, as iNaturalist / BioAcoustica / xeno-canto subset.

| Rule | A file or account is out when | Removes | Files hit | Decision |
|---|---|---|---|---|
| Name | its name or login matches a held recordist, exactly or possibly, ECO-test included; every spelling and joint credit of a held person counts; Cyrillic and Greek are read in Latin letters | every file under that name | 489 / 140 / 2 | D12, D27 |
| Given name and initial | its login or name is a held recordist's given name plus surname initials, and a country or a fingerprint match supports it | the account (15 accounts, 232 files; counted in the row above) | | D27 |
| No place | an iNaturalist file has no coordinates | the file | 4 / 0 / 0 | D12 |
| Same outing | same species and date within 5 km of a held recording (30 km when the place is obscured); within 3 days and 30 km of a held recording longer than 60 s; by country where coordinates are missing | the account (42 accounts, 2,215 files) | 66 / 2 / 0 | D12, D22 |
| File margin | same species within 3 days and 30 km of any held recording; within 1 day and the same country where a place is missing | the file | 14 / 0 / 3 | D28 |
| No fingerprint | the file has no whole 5 s window or did not decode, so the fingerprint rule cannot see it | the file | 587 / 29 / 0 | D12 |
| Fingerprint | it matches a held recording at 0.0825 or more | the file | 71 / 13 / 11 | D12, D18 |
| Confirmed copy | a fingerprint hit agrees with the held recording in date (3 days) or place (30 km), or two files of the account match two different recordings of one held recordist | the account (4 accounts, 48 files) | | D12, D21 |
| Home range | the account covers half or more of a held recordist's located recordings and no shared date puts the two over 30 km apart | the account (11 accounts, 306 files) | | D12, D13 |
| Copy of a training recording | it fingerprint-matches a fold-1 train or ECO-train recording | the new file | 262 / 68 / 8 | D12 |
| Same bytes, two species | byte-identical files are filed under two species | every file of the group | 182 / 2 / 0 | D24 |
| Same bytes, one species | a second copy of a kept file | all but the lowest id | 158 / 7 / 0 | D24 |
| Copy between two accounts | two selected files of different accounts match by fingerprint at 0.30 or more, or match and agree in both date and place | all but the lowest id | 15 / 0 / 7 | D24, D30 |
| Dev file matches training | a dev file matches a selected training file of another unit | the dev file | 10 / 0 / 0 | D29 |

Of the 95 new files with a fingerprint hit against a held recording, 9 are confirmed copies and 86 are lone hits
(a score at or above the threshold with no agreement in date or place). 53 of the lone hits are removed by no
other rule. A lone hit removes its file and nothing else.

After the removals:

- **Units.** Accounts are linked into recordist units on a shared outing, a name, a copy or a joint credit (278
  linking pairs, 178 of them shared outings). A fingerprint pair links two accounts, or names an account as an
  existing training recordist, only at a score of 0.30 or when date and place both agree (D30). The selection has
  3,202 distinct units; 16 are existing training recordists. One link was refused because it would have joined two
  training recordists.
- **Dev part.** 15% of the iNaturalist units go to dev by a seeded hash. An account with any tie to a training
  recordist or to a held recording is never dev (D29).
- **Freeze.** The selection is frozen. A rerun adds rows and changes none (D31).

### Must-be-zero checks

The screen stops unless each of these counts is 0 on the written selection. All 21 were 0.

| Check | Count |
|---|---|
| Selected file that the name, fingerprint, same-outing or no-place rule hits (four checks) | 0 |
| Selected file of an account that is out | 0 |
| Selected file that any other rule hits | 0 |
| Selected id that is a held or dropped id, or is already in a set (two checks) | 0 |
| Removed row that is also selected | 0 |
| Copy between two selected files | 0 |
| Dev unit that shares a unit with training, is linked to training, or has an account in both parts (three checks) | 0 |
| Dev file that shares an outing or a file with training, or fingerprint-matches training (two checks) | 0 |
| Dev account with a fingerprint doubt | 0 |
| Unit that carries a held recordist's name | 0 |
| Unit of an existing training recordist that is not that person; account with two units (two checks) | 0 |
| With a freeze: frozen row changed; new row in dev (two checks) | 0 |

### Fingerprint gate, as measured

| Quantity | Value |
|---|---|
| Lowest recall over the four re-encodings, on the held-back half (r) | 0.9933 (149 of 150 for 22.05 kHz with a 3.3 s trim; 150 of 150 for mp3 64k, aac 48k, and -6 dB with an 11.7 s trim) |
| Threshold | 0.0825 |
| ECO-train recordings flagged against fold-1 train at the threshold | 29 of 2,952 (0.98%) |
| Confirmed copies that the name and same-outing rules had not caught (M) | 2 |
| Expected missed copies, E = (M + 1)(1 - r) / r | 0.02 |
| Ceiling of 2% on files removed by a lone hit alone | not reached: 0.28% of iNaturalist files, the one source whose files were all on disk |

### Named residual risks

- **Copies the fingerprint misses.** 0.02 expected at the measured recall. The fingerprint does not see past the
  first 60 s of a file, a shared part under 4 s, a copy that lost the band its song is in, or a copy at another
  tape speed. 1,153 held recordings are longer than 60 s (235 val, 886 test, 32 ECO-test). 214 held recordings
  have no fingerprint (61 val, 26 test, 127 ECO-test); for those only the name, same-outing and margin rules
  act.
- **A held recordist who posts other recordings under a login.** No copy rule can find this. What stands against
  it: the name rule, the same-outing rule, the home-range rule and the file margin. The exposed set is the
  selected files of accounts with no user name: 1,576 accounts, 2,816 files, of which 2,307 train and 439 dev files
  are on val species.
- **Accounts linked to a removed account.** 24 selected accounts share a unit with a removed account and keep
  their 661 files (622 iNaturalist, 39 xeno-canto; the two largest 284 and 133). Removal is not passed along a
  link (D23).
- **Names the rule cannot read.** 17 accounts have a name in a script other than Latin, Cyrillic or Greek; 14 have
  selected files. Their logins are still compared.
- **Given name and initial without support.** 3 accounts match a held recordist this way and are kept (8 files),
  because no file of theirs is in a country where that recordist has held recordings.
- **Home range cleared on one date.** 18 pairs of an account and a held recordist met the home-range test; 3 were
  cleared by a shared date that put the two 46, 744 and 988 km apart.
- **Held recordings without coordinates.** 602 of the 625 ECO-test recordings, 87 test and 16 val recordings have
  none. The same-outing rule falls back to the country for them, which removes 30 accounts with 1,610 files on a
  country match alone (D22). 7 test and 56 ECO-test recordings have no date.
- **The xeno-canto subset is partly screened.** 1,085 of its 2,035 rows were not on disk. They pass the same
  rules in the frozen rerun, where the 2% ceiling is not computed for a source that is incomplete.
- **Late files.** A rerun under `--freeze` adds late xeno-canto files as training rows and never changes a frozen
  row. If a late file shows that a frozen training account is a held recordist, the late files are removed and the
  account is named in the report, but its frozen rows still train until someone acts on the report (D35).
- **Rules newer than the freeze.** 10 pairs of identical xeno-canto recordings stay selected and are drawn twice as
  often. Two dev accounts that a later name rule would keep out of dev stay dev rows and are left out of the dev
  read (D36, D37).
- **An independent recount of the nameless-login risk.** A second review estimated about 10 selected files (0 to
  40) from held recordists who post under a login with no name, out of about 11,500 selected files.
- **Species labels are taken as given.** 550 train and 34 dev selected iNaturalist files carry an identification
  suggested by the app. Four BioAcoustica synonym mappings merge names some authors keep apart (13 selected
  tapes, D25).
- **Speech.** The BioAcoustica spans and drop list keep spoken announcements out (precision 0.91 on labelled
  flagged windows inside spans). The iNaturalist drop list is not applied (precision 0.04), so speech in
  iNaturalist windows is not removed (D20).

## The dev set

- **Size.** 452 recordings (1,440 windows) on 52 species from 211 recordist units. 144 recordings are lossless
  (60 units, 38 species). Before the limit of 30 per species: 1,048 selected files from 451 units.
- **How it was drawn.** A seeded hash puts 15% of the iNaturalist units that may be drawn into dev: 454 of 3,039
  units, 451 of them with a selected file. Units that are existing training recordists, and accounts with any tie
  to a training recordist or a held recording, are never drawn (D29). 4 drawn units moved to training because
  they share a date and place with a selected training file. Per species, recordings are taken in the seeded
  order of observer rounds until 30 have a song window (D33).
- **Shape.** 22 species have 5 or more recordings from 3 or more units. 11 species have one recording. 6 species
  reach the limit of 30. The largest unit has 21 recordings.
- **What it can show.** Naming accuracy on observers no run trains on, on the kind of recording iNaturalist holds
  (308 of the 452 are lossy files). Every read is a paired difference between two networks on the same
  recordings, with species_s0's prior on both, so class counts alone cannot produce a gain. The lossless files
  give a read that a codec cue cannot produce.
- **What it cannot show.** Nothing about temperature: it has no thermometer labels. Nothing about 151 of the 203
  classes. Nothing about xeno-canto recordists: fold-1 val stays the measure of record (E1, E2). It is the same
  source as most of the added training data, so a gain on it can be a gain on that source's recording conditions
  and not on the species. Its labels are community identifications that were not checked. With 211 units and 11
  one-recording species, per-species reads on it are descriptions.
- It is read once per network, at the final pass (`model/score_dev.py`). No run trains on it and no setting is
  chosen on it.
- **What the read leaves out.** 30 of the 452 recordings are dropped by `dev_exclude_ids.txt` before any number is
  computed: 8 recorded within a day and 5 km of a training file of another account, and 22 from two accounts whose
  name loosely matches a recordist of the added xeno-canto or BioAcoustica rows, one of them among the largest
  units. The read has 422 recordings from 203 units on 52 species, 141 of them lossless (D37).

## The measured seed gap

C1 is species_s0's recipe at seed 1: same data, same settings, no expansion data. The pair gives the difference
two seeds of one recipe produce. Scored by `model.score_split` on fold-1 val, final pass against final pass,
paired recordist bootstrap, 2,000 draws (`seed_gap_naming.json`).

| Top-1 or top-5, fold-1 val | species_s0 (seed 0) | C1 (seed 1) | C1 minus species_s0 | Range |
|---|---|---|---|---|
| Species-balanced top-1 (main measure) | 60.7 | 60.4 | -0.4 | -4.2 to +6.0 |
| Pooled top-1 | 70.4 | 69.9 | -0.5 | -3.0 to +4.0 |
| Recordist-balanced top-1 | 70.5 | 72.0 | +1.5 | -7.0 to +9.6 |
| Pooled top-5 | 84.3 | 86.0 | +1.8 | +0.8 to +4.0 |

- On the main measure the two seeds differ by 0.4 points and the range is about 10 points wide. A data arm is read
  against that width.
- Top-5 differs by 1.8 points with a range that excludes zero, between two seeds of one recipe. A range that
  excludes zero on one seed pair is therefore not enough, which is what the second-seed condition of E3 is for.
- One pair gives one difference and its bootstrap range. It is not a spread of seed gaps.
- C1's val curve (pooled top-1, the trainer's per-pass read) is 70.0% at the sixth pass of the last stage and
  68.3% at the tenth and last, so the run was not still rising at its end (R6).

## The runs

| Run | Network | What it adds | Seed | Compared with | Status |
|---|---|---|---|---|---|
| C1 | naming | nothing: species_s0's recipe (fold-1 train plus ECO-train) | 1 | species_s0, as the seed gap | done: 69.9 pooled, 60.4 species-balanced, 72.0 recordist-balanced top-1, 86.0 top-5 on fold-1 val |
| N1 | naming | the iNaturalist train part (4,454 recordings, 14,368 windows), the BioAcoustica cache (981 recordings, 7,695 windows) and the xeno-canto subset cache (built from the frozen rerun) | 0 | species_s0 | pending |
| N1b | naming | as N1 | 1 | C1 | pending |
| TB | temperature | the 767 BioAcoustica recordings with a thermometer label (the other 214 of the cache are left out); the 50 tier D labels excluded | 1 | T0 | done: rejected (3.700 against 3.264 °C recordist-balanced) |
| TB0 | temperature | as TB | 0 | v3_s0 | not run: TB was rejected on the first pair |

- The three sources enter the naming run together (R7). A pass keeps the trainer's default length (R6), so N1
  takes more optimiser steps than its control: a named confound.
- N1b runs unless N1 alone is rejected, and TB0 unless TB alone is rejected (`PLAN.md`).
- C1 and every earlier run were launched without the loader setting of R9; the expanded-data runs are launched
  with it. It changes no batch.

## Caveats

- Every count on this page for the xeno-canto subset is from a screen that saw 950 of its 2,035 rows.
- The xeno-canto cache the naming runs read was built from a frozen rerun that saw 1,690 of the 2,035 rows: 1,652
  selected, 1,634 with a song window (11,533 windows, 133 species, 41 recordist units). Two units hold 1,448 of the
  1,634 recordings, so this part adds recordings and species counts more than recordist variety. The 345 rows not on
  disk at that rerun are in no run on this page. After the rerun every added row was scored against every held
  fingerprint: 725 rows, none at or above the threshold (D38).
- `selection_sha256` in a cache's `meta.json` is the hash of the selected rows of that cache's source, in the
  builder's own nine-column form, and not the hash of the selection file.
- The BioAcoustica cache is built from the frozen selection (1,024 tapes), with backgrounds from the windows
  that are not flagged and the song rule applied again against them (D20).
- The planning figures in `PLAN.md` (about 5,500 iNaturalist recordings from 1,530 observers, 940 BioAcoustica,
  about 820 thermometer recordings, a dev set with about a fifth lossless) were estimates made on the listings.
  The table above replaces them: for example 32% of the dev recordings used are lossless.
- The fingerprint in `PLAN.md` is the planned form; the one used is D18's.

## Reproduce

Python runs offline. Scripts that read downloaded files run with `-I`. Nothing here needs the GPU except the
training runs.

Download and list (network; details in `experiments/sourcing/DOWNLOADS.md`):

```
uv run --offline python -I data/fetch_inat.py list
uv run --offline python -I data/fetch_inat.py download
uv run --offline python -I data/fetch_inat.py manifest
uv run --offline python -I data/fetch_bioacoustica.py list
uv run --offline python -I data/fetch_bioacoustica.py download
uv run --offline python -I data/fetch_bioacoustica.py manifest
uv run --offline python data/select_xc_subset.py
uv run --offline python -I data/select_xc_subset.py prepare
```

Spectrogram shards, then the speech flag, spans and drop lists (`SPEECH.md`):

```
uv run --offline python -I data/prepare_ext.py records inat
uv run --offline python -I data/prepare_ext.py prepare inat
uv run --offline python -I data/prepare_ext.py records bioacoustica
uv run --offline python -I data/prepare_ext.py prepare bioacoustica
uv run --offline python -I data/speech_flag.py scan bioacoustica
uv run --offline python -I data/speech_flag.py scan inat
uv run --offline python -I data/speech_flag.py validate
uv run --offline python -I data/speech_flag.py spans
uv run --offline python -I data/prepare_ext.py respan bioacoustica --stop-free-gb 42
uv run --offline python -I data/speech_flag.py flags bioacoustica
uv run --offline python -I data/speech_flag.py flags inat
```

The fingerprint gate, then the screen. `FINGERPRINT.md` shows how the stores of the held and training recordings
are made. The screen fingerprints the new files its stores lack, writes `selection.csv`, `removed.csv` and
`leak_report.json`, and stops if a must-be-zero check fails:

```
uv run --offline python -I data/fingerprint_gate.py sample
uv run --offline python -I data/fingerprint_gate.py encode
uv run --offline python -I data/fingerprint_gate.py fine
uv run --offline python -I data/fingerprint_gate.py explore
uv run --offline python -I data/fingerprint_gate.py explore --refine
uv run --offline python -I data/fingerprint_gate.py choice
uv run --offline python -I data/fingerprint_gate.py final
uv run --offline python -I data/fingerprint_gate.py record
uv run --offline python -I data/build_expansion.py
```

A later run of the screen, with the first selection frozen (D31):

```
uv run --offline python -I data/build_expansion.py --freeze experiments/expand_data/frozen/selection.csv \
    --freeze-removed experiments/expand_data/frozen/removed.csv
```

Caches (the xeno-canto cache is built after the frozen rerun):

```
uv run --offline python -I model/cache_ext.py --name inat --source inaturalist --train-cap 200 --dev-limit 30
uv run --offline python -I model/cache_ext.py --name bioacoustica --source bioacoustica \
    --selection experiments/expand_data/frozen/selection.csv \
    --drop-windows data/.cache/expand/bioacoustica/speech_windows.csv \
    --temperature-column temp_mean_c --temperature-lossless-only
# the selection a frozen rerun wrote once the xeno-canto files were on disk (without --selection the frozen base is read)
uv run --offline python -I model/cache_ext.py --name xc --source xeno-canto \
    --selection experiments/expand_data/selection.csv
```

The cache's `temperature_c` equals the selection's `temp_mean_c` on all 767 labelled tapes. The BioAcoustica
cache was built with the line above; `--temperature-lossless-only` is D17's rule and changes nothing here,
because every labelled tape is lossless. `--selection` defaults to the frozen file. A cache built from now on
records the hash of its selection rows and its temperature and drop options in `meta.json`; the iNaturalist and
BioAcoustica caches were built before that and do not carry those two fields.

Runs. C1 as launched. The others are launched with the loader setting of R9; `TRAIN` below stands for this
command:

```
uv run --offline python -c "import torch.utils.data._utils as u; u.MP_STATUS_CHECK_INTERVAL = 0.2; \
from model import train_flagship as t; t.main()"
```

```
uv run --offline python -m model.train_flagship --task naming --eco-cache data/.cache/eco/v3 --seed 1 \
    --out data/.cache/flagship/xd_C1 --device mps
TRAIN --seed 1 --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 \
    --exclude-ids experiments/temp_labels/tier_d_train_ids.txt --out data/.cache/flagship/xd_TB --device mps
TRAIN --task naming --eco-cache data/.cache/eco/v3 --extra-cache inat=data/.cache/expand/inat/v3 \
    --extra-cache bioacoustica=data/.cache/expand/bioacoustica/v3 --extra-cache xc=data/.cache/expand/xc/v3 \
    --seed 0 --out data/.cache/flagship/xd_N1 --device mps
```

N1b is the N1 line with `--seed 1`, and TB0 the TB line with `--seed 0`.

Reads (CPU):

```
uv run --offline python -m model.score_split species_s0=data/.cache/flagship/species_s0 \
    C1=data/.cache/flagship/xd_C1 --device cpu --out experiments/expand_data/seed_gap_naming.json
uv run --offline python -m model.score_split T0=data/.cache/flagship/tm_T0 TB=data/.cache/flagship/xd_TB \
    --device cpu --out experiments/expand_data/screen_TB.json
uv run --offline python -m model.score_split species_s0=data/.cache/flagship/species_s0 \
    N1=data/.cache/flagship/xd_N1 --device cpu --out experiments/expand_data/screen_N1.json
uv run --offline python -m model.score_dev species_s0=RUN_FOLDER n1=RUN_FOLDER c1=RUN_FOLDER n1b=RUN_FOLDER \
    --dev-cache data/.cache/expand/inat/v3 --prior species_s0 --pair species_s0,n1 --pair c1,n1b \
    --out experiments/expand_data/dev_scores.json
```

Tests:

```
uv run --offline --with pytest pytest tests/test_fingerprint.py tests/test_build_expansion.py \
    tests/test_cache_ext.py tests/test_prepare_ext.py tests/test_speech_flag.py tests/test_select_xc_subset.py \
    tests/test_fetch_sources.py tests/test_golden_batches.py
```
