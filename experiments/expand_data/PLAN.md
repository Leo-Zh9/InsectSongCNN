# Plan: training on the expanded data (fixed before the runs)

This is the plan for training on newly downloaded recordings, written before any run on the new audio. It sets how
the downloads become training data without touching val or test, which runs use them, and the rules their results
are judged under. It is a plan, not a result.

It was written before the build. Where it disagrees with what was built, `README.md` in this folder and
`notes/DECISIONS.md` are right. Known differences:

- the fingerprint design (D18);
- the leak rules added during the build (D21 to D30);
- the frozen selection and its reruns (D31, D35, D36);
- 260 deferred BioAcoustica files, not 266 (D26);
- every count and estimate;
- the claims that spectrogram shards are already deleted (D34).

The control run of the species recipe at seed 1 (C1, `data/.cache/flagship/xd_C1`) was started before the data
work because it needs no new code or data.

The counts below come from the partial listings `data/.cache/{inat,bioacoustica}/listing.csv` and
`state.jsonl`.

## What the listings show (drives the plan)

- iNaturalist: 14,536 files queued, 132 class species, 3,614 observers (2,430 with one file), median 15 s, 79% m4a
  or mp3, 94% at 44.1 or 48 kHz, 3.6% below 44.1 kHz, 7% under 6 s. Every file has a date; 4 have no place; 1,714
  accounts (3,959 files) show no user name. The largest accounts hold 1,033, 495 and 370 files. Pterophylla
  camellifolia (19 train recordings) has 3,070 files; 17 species have 200 or more. Largest train class: 387.
- The fetcher's held-out list is fold-1 val and test only. **23 queued iNaturalist files carry an ECO-test recordist's
  name (9 exact, 14 possible)**; 616 carry the name of a recordist in `records.csv` or ECO-train.
- BioAcoustica: 1,759 files are downloaded or queued. A further 266 listed files are not downloaded
  (`data/.cache/bioacoustica/deferred.json`). Class-species rows: 837 by a named new person (the two largest tape
  collectors 419 and 284), 243 with no person, 186 by a train recordist, 110 Fer Willemse; 716 of the new-person rows
  carry a thermometer reading (58 val species; lamp-lit 242, sun 299, caged 378).
- Fer Willemse (tapes 1986 to 1989) and a held-out xeno-canto recordist of the same surname (4 xeno-canto rows, 2024
  to 2025) share no date: different people.
- Unused xeno-canto rows that the subset rule takes (wav, and either from a recordist new to the species or of a
  species under 50 train recordings): 2,087, of which 771 are from a recordist new to the species and 52 are
  no-derivatives; about 17,300 windows. They are not on disk (D1) and are streamed.

## Steps, in order

One commit per step; each needs its tests green.

**No file the trainer imports is edited in the working tree while a GPU run is active** (the loader's workers
re-import the modules at every pass). The trainer change is written in a separate git worktree and merged between
runs. A worktree has no `data/.cache`, so the golden test and the trainer tests take the cache root from one
environment variable (default: the repo's own), set to the main tree's cache when run from the worktree; no
symlink, and the worktree writes run output only under its own folder. The fetch scripts and their test stay
untracked while the downloads run and are committed when the downloads finish; the leak screen, which imports
`fetch_common`, is not written before that.

| Step | What it does | Touches | Verified by |
|---|---|---|---|
| Pin the control | Hashes of the first 20 batches (draws and tensors) of each of the three stages, for the species_s0 and T0 configurations, taken on the commit C1 runs on | `tests/test_golden_batches.py` (new) | passes on the code C1 runs on, and in the worktree after the trainer change, before the merge |
| Fingerprint | A fingerprint tolerant of re-encoding, resampling, gain and trimming: band energies over time, each band minus its median, peak normalised cross-correlation over lags, 4 s or more of overlap. New audio is decoded by ffmpeg through `prepare_data.Spec` (imported); fold-1 val and test come from the shards in `data/spectrograms`. Gate and fallback: see "The fingerprint's gate" | `data/fingerprint.py`, `tests/test_fingerprint.py` (new); fingerprints in `data/.cache/expand/fp/` | the gate; fingerprint from audio equals fingerprint from shards on ECO |
| Manifest check | Waits for the download manifests (`records.csv` per source) and `DOWNLOADS.md`; asserts the column lists (`fetch_common.COMMON_COLUMNS` plus each source's) | read only | row counts equal `state.jsonl` ok rows |
| Leak screen | Removes new files and accounts that could be a held-out recordist or a copy of a held-out recording, then links new accounts to train recordists and to each other. Rules: see "The leak screen's rules" | `data/build_expansion.py`, `tests/test_build_expansion.py` (new); `experiments/expand_data/leak_report.json` | **must be 0:** selected recordings violating rule a, b, c or d; selected ids that are val or test xeno-canto ids; dev recordings that share a linked unit or a fingerprint match with a training recording |
| Priority lists | Frozen before any training: a seeded order per species (observer rounds) for train and for dev; the first 250 (train) and 40 (dev) of each species go to "Prepare and cache" | same script; `experiments/expand_data/selection.csv` (id, source, part, priority, species, recordist key, licence, rights holder, URL) | seeded and repeatable; licences within D5 |
| Trainer change | In a worktree: `Joint` takes several extra caches (`--extra-cache name=path`, `--eco-cache` kept); a held-out part is never drawn; `--exclude-ids`; labelled extras allowed for `--task both`. The dev part is named per cache and only `inat` has one. `model/score_dev.py` scores a run's weights on the iNaturalist dev part (paired bootstrap, prior-swap evaluation) | `model/finetune_eco.py`, `model/train_flagship.py`, `model/score_split.py`, new scorer, tests | the golden-batch test of "Pin the control"; tests that no held-part row reaches a training batch, that no `eco_test` row reaches `predict` in any read, and that `score_dev.py` refuses a cache whose records carry `eco_part` and calls `baselines.check_lock` |
| Prepare and cache | One source at a time: `prepare_data.py` unchanged with `--records --out --clips --decoded --failures --failure-log` all under `data/.cache/expand/<source>/` and `--min-free-gb 40` (the records file gives the ffprobe container as `audio_format`, so mp3 is not skipped, per D6; files under 4.9 s left out beforehand as for ECO; containers and codecs on an allow-list). `model/cache_ext.py` (as `cache_eco.py`, v3 standardisation). Python runs with `-I`. **The cap and the dev limit are applied here, in priority order, to files that have a song window**; `selection.csv` gains a `used` column and is frozen before the runs | `data/.cache/expand/` only | cache sanity check as v3; files with no song window or a decode failure counted per source; 30 BioAcoustica first windows viewed as images for spoken tape announcements (if common, window 0 leaves the cache plan). iNaturalist and BioAcoustica shards are deleted after their cache verifies |
| Runs | The runs of the "Runs" section, each logged in `experiments/train_method/ledger.tsv` | `data/.cache/flagship/xd_*` | |
| Evaluation and docs | `experiments/expand_data/README.md`, DECISIONS entries, RESEARCH_QUESTIONS rows | docs | numbers regenerate from saved predictions |

### The leak screen's rules

Held-out set H = fold-1 val and test plus ECO-test: shards, ids, recordist, date, place, **and species and genus, used
for exclusion only** (as `data/eco_records.py` does; never temperature; never written to a file a trainer or
scorer reads).

A new file is out when:

- (a) its name or login matches an H recordist, exact or possible, ECO-test names included;
- (b) it fingerprint-matches an H recording (**that file only**);
- (c) it is the same species and date within 5 km of an H recording (30 km when the place is obscured): the same
  outing. Against the 1,121 held-out recordings longer than the 60 s the shards hold (235 val, 886 test), which rule
  (b) cannot screen past 60 s, this widens to 3 days either side and 30 km;
- (d) it has no place (4 files).

**A whole account is out** on:

- a (c) hit;
- a **confirmed copy**: a (b) hit that agrees with the matched recording in date within 3 days or in place within
  30 km, or two (b) hits against one held-out recordist;
- an uncleared home range: the account covers half or more of a held-out recordist's located rows (three rows minimum,
  within 5 km on any date) and no shared date puts the two more than 30 km apart.

A lone (b) hit with no agreement is listed, and removes nothing else.

Then new against train and ECO-train: the existing copy is kept; the account is linked to that recordist on a
confirmed copy. Then new against new: accounts are linked on a confirmed copy or on rule (c) between two accounts
(a count on the listing found 132 observers in 175 such pairs).

### The fingerprint's gate and what follows from each result

Fixed now. Every result has a set consequence, so the build never waits on the gate.

- Positives: 300 ECO-train recordings of 20 s or more, stratified by genus, each re-encoded four ways (mp3 64k; aac
  48k; 22.05 kHz plus 3.3 s trim; -6 dB plus 11.7 s trim). Half A chooses the energy scale, the top of the band (6,
  8 or 16 kHz) and the frame length; half B gives the recall per encoding. A probe of a naive fingerprint (dB, to
  16 kHz) on ECO-train audio gave a median score of 0.81 for mp3 and 0.95 or more for the other encodings; with the
  band cut at 6 kHz the mp3 median was 0.94.
- Threshold: the lowest score at which 1% or less of ECO-train recordings are flagged against fold-1 train over
  their full candidate set (same genus plus the 20 nearest by a coarse spectrum). Pairs scoring 0.99 or more are
  listed as found copies and left out of that count. Takes of one session are not negatives.
- Ceiling on rule (b) acting alone: files removed by a lone hit (no agreement in date or place) may be at most 2%
  of a source's files. Above that, the threshold moves to the score that halves the ECO-train flag rate, recall is
  measured again on half B, and this repeats until the ceiling holds. The rule is mechanical and needs no judgment.
- r = the lowest per-encoding recall on half B. M = **confirmed copies** of held-out recordings that rules (a) and (c)
  had not already caught. Expected missed copies E = (M + 1)(1 - r) / r, reported as copies.
  - r of 0.99 or more: the screen runs as designed.
  - r under 0.99 and E of 1 or less: the screen runs at the measured recall; the residual is recorded.
  - E above 1: rule (c) in its widened form (3 days, 30 km) applies against every held-out recording for login sources.
    The residual is recorded as an accepted risk. The build does not stop.
- `leak_report.json` and DECISIONS carry, at every level: r per encoding, M, E; files and accounts removed by each
  rule; the lone hits; the tail counts (235 val, 886 test recordings longer than 60 s); the exposed set (selected
  files from accounts with no user name, per val species); the home-range table (each account covering half or
  more of a held-out recordist's rows, with the shared-date distance that clears it or not; a count on the listing
  found seven such accounts, the three strongest 46, 65 and 988 km from the recordist on a shared date); and how
  many of the 616 known-name iNaturalist files and the train recordist's 186 tapes match train.
- E does not cover a held-out recordist who posts different recordings under a login, nor copies cut from beyond 60 s.
  The exposed set, the home-range table and the widened rule (c) are what the plan has for those, and DECISIONS
  says so.

## Runs

N1, N1b, TB and TB0 use the trainer's own pass length (a pass is as many windows as the train set holds), so a
recording is drawn about as often as in the control (28 against 31 times). N1 then takes about 1.6 times the
control's optimiser steps. **Named confound: more steps**, bounded by species_s0's final train top-1 (0.992) and
C1's saved val curve; it does not touch the decision, which is about which network is kept.

| Run | Network | Differs from its control by | Seed | Control | Runs when |
|---|---|---|---|---|---|
| C1 | naming | nothing (species_s0's recipe, with the val evaluation) | 1 | | started before the data work |
| N1 | naming | train set adds about 5,500 iNaturalist (1,530 observers), 940 BioAcoustica, 2,035 xeno-canto recordings; about 117,000 windows | 0 | species_s0 | always |
| N1b | naming | as N1 | 1 | C1 | unless N1 alone is rejected |
| TB | temperature | adds about 820 BioAcoustica thermometer recordings (lossless files only, as D6 keeps for temperature); the 50 tier D labels left out | 1 | T0 | always |
| TB0 | temperature | as TB | 0 | v3_s0 | unless TB alone is rejected |

No screen stands between the first and second seed of a data variant. The three sources are bundled in N1 because they
are one change, single-source runs would be three runs per seed in place of one, and the decision is the same for
all three; if N1 is rejected, its change is examined per val species against what each source added.

### Rules, fixed now

Final pass against final pass, scored on the CPU, 2,000 recordist draws, paired. d = the mean of the two seed
pairs' differences; its range comes from the paired bootstrap of that mean.

| Outcome | Naming (species-balanced top-1, fold-1 val) | Temperature (recordist-balanced error, fold-1 val) | What happens |
|---|---|---|---|
| Shown better (E3 unchanged) | d of +2.0 or more, range excludes zero, both pairs positive, same sign without Poveda | d of -0.10 °C or lower, same three conditions | the new network replaces the old |
| Kept for coverage | not shown better, d of -1.0 or more and the range not wholly below zero; **and** on the iNaturalist dev set (recordist-balanced top-1) N1 beats its control with a range excluding zero in each seed pair; **and** on the dev set's lossless files alone the mean of the two pairs is positive with a range excluding zero. **Both dev conditions are evaluated with species_s0's prior on both networks**, so class counts alone cannot meet them | not shown better, d of 0 °C or less and the range not wholly above zero | the expanded set becomes the current training set and the seed-0 network the current network; DECISIONS says "used, not shown better on xeno-canto val" |
| Rejected | anything else; or, on the first pair alone, a range wholly on the worse side | the same | the old network stays; the audio stays on disk |

- species_s0 and C1 are scored on the dev set from their weights (they never trained on it), so every dev result is
  a paired difference. The dev set is evaluated once per network, at the final pass.
- A codec cue cannot act on the lossless dev files (about a fifth). The lossy-minus-lossless gain is reported; a
  large gap makes D6's guard the next run. Fold-1 val is all lossless (D6's reopen test).
- Prior-swap evaluation on fold-1 val (description): N1's saved logits scored with species_s0's prior.
- Known cost of "kept" (estimated from a run-pair spread of 2.5 points for naming and the 0.21 °C seed gap for
  temperature; recorded in E5): a network truly 2 points worse on fold-1 val is kept about 29% of the time if it
  also meets the dev conditions, 3 points worse about 13%; a temperature network truly 0.10 °C worse about 30%,
  0.20 °C worse about 15%, and one with no real change about half the time.
- Temperature has no second dev set; "kept" there rests on fold-1 val alone and on what was added (labelled
  recordists 26 to 29, thermometer labels for 94 species). Reported as description: within-species slope, and TB
  minus T0 on val species that gained lamp-lit rows against those that gained only other BioAcoustica rows (the
  lamp comparison).

## The candidate changes and what happens to each

| Candidate change | In these runs | Why |
|---|---|---|
| Second dev set of held-out iNaturalist observers | keep | E1's reopen condition; it carries the "kept" outcome |
| Per-species cap on iNaturalist | keep, at 200 | it also bounds the decision-time prior (R5) |
| xeno-canto subset | keep both clauses (a recordist new to the species; a species under 50 train recordings) | the recording count is the one finding in the diversity analysis |
| Ultrasound cut-off mix (the rate-mix change) | drop for now | the new data moves the as-recorded 44.1/48 kHz share from 31% to about 52% (val 71%), and the diversity analysis found no sign that low-rate val recordings are harder; rechecked on N1's predictions, which needs no extra run |
| Codec edge simulation | not built for these runs | see the D6 row of the decisions table |
| Species then recordist draws (hierarchical draws) | drop from these runs | the arithmetic was done on 60 recordists and the set now has about 1,650; the table is recomputed (CPU) and whether to run it is decided after these runs |
| Temperature | change to one variant (TB, two seeds) | tier D removal rides with it (D8 decided it, 0.7% of labels, val cannot measure it); temperature-balanced draws are not run (best case 0.16 °C, inside the seed gap) |
| Sequence | keep | the data is tested alone, against a control per seed, before anything is stacked on it |

## Decisions fixed by this plan

Each row is an entry in `notes/DECISIONS.md`.

| Decision | Entry | Default | Given up |
|---|---|---|---|
| Three outcomes for a data change | E5 | as the rules table; E3 still defines "shown better"; E5 carries the error rates above | a network can become the current one without a shown gain on fold-1 val, at the stated rates |
| iNaturalist cap | D10 | 200 files with a song window per species, one per observer per round (seeded) | about 8,000 downloaded files, nearly all from 17 common species; cap sensitivity untested |
| Second dev set | D11 | 15% of iNaturalist observer units (seeded hash, after linking), 30 files per species at most, never trained; about 890 files on 90 species | those observers for training (about 20 files of species under 20 train recordings) |
| Login sources | D12 | a fingerprint hit removes the file; an account goes on a same-outing hit, a confirmed copy or an uncleared home range; "possible" name matches out (178 fold-1, 14 ECO-test); the 4 files with no place out; ECO-test recordists added to the held-out list; observers known to train never in the dev set | a few hundred files by people who are probably not held-out recordists |
| Fingerprint below 99% recall | D13 | proceed at the measured recall; E, the tails and the exposed set recorded (levels in "The fingerprint's gate") | certainty; replaced by a count of expected missed copies, with the paths it does not cover named |
| BioAcoustica people | D14 | rows with no person out (243), as ECO's "unverifiable recordist" rule; Fer Willemse in (35 years apart from the held-out recordist of the same surname), still fingerprinted | 243 recordings; the surname rule is reversed for one name |
| Low-rate and short files | D15 | native rate under 44.1 kHz and files under 4.9 s out (ECO's rule) | about 3.6% and 6% of iNaturalist |
| xeno-canto subset | D16 | 2,035 rows after dropping no-derivatives | 2,128 rows by two recordists already in train, on well-covered species |
| BioAcoustica temperatures | D17 | mean of start and end readings; caged and lamp-lit rows at full weight | if the lamp warms the insect above the thermometer, 242 labels read low; the lamp comparison is the only view of it |
| D6's guard | D6 (edited) | not built now; the lossless dev evaluation stands in for it. **Reopens D6's guard clause** | the promise that the band edge is never a cue; measured instead |
| Pass length | R6 | the trainer's default on the larger set | a step-matched comparison; "more steps" stays a named confound |
| Three sources in one run | R7 | N1 adds iNaturalist, BioAcoustica and the xeno-canto subset together | a per-source comparison from training runs; if N1 is rejected, a per-val-species comparison stands in |
| Deferred draws and rate mix | R8 | hierarchical draws, temperature-balanced draws and the rate-mix change are not run in these runs | whatever each would add; reasons in the candidate-changes table |

## Risks that would make a result unreadable

| Risk | Check |
|---|---|
| A held-out recordist under a login, or a re-encoded copy of a held-out recording | rules (a) and (c) on every file; the fingerprint at its measured recall; the home-range table; the leak screen's zeros; E, tails and exposed set reported |
| False fingerprint hits emptying the large accounts | a hit removes one file; accounts go only on confirmed copies; the 2% ceiling |
| The dev set shares a person, an outing or a recording with training | linking by confirmed copy and by rule (c) before the draw; the dev zero |
| ECO-test scored by the new prediction path | the trainer change's two tests |
| Codec, source or class-count cue mistaken for a gain | it cannot raise fold-1 val; the cap; "kept" needs the gain on lossless dev files, under species_s0's prior |
| Trainer edits change the control | golden batches in all three stages, run in the worktree before the merge; no edits while a run is active |
| More steps mistaken for more data | named, bounded by C1's curve, not decisive for the outcome |
| Val reused again | one final-pass evaluation per run; rules above; per-pass curves saved, not used |

## Blocked or not doable

- Everything from the manifest check through the runs waits for the download manifests, and the leak screen's code
  waits for the fetch scripts' commit. Pinning the control and the fingerprint do not wait; the trainer change
  merges after C1 ends.
- The xeno-canto subset has to be streamed before it can be prepared. 266 BioAcoustica files are not downloaded.
- Val has no lamp-lit or "temperature unknown" recording, and temperature has no second dev set. No recording is
  checked by ear: tape speech is checked by image, and wrong community labels on iNaturalist are not checked (they
  lower the gain; they cannot inflate fold-1 val).

## Not in these runs

New species (D7), a PANNs fine-tune (N3), hierarchical and temperature-balanced draws, the rate-mix change, the
codec edge simulation, a step-matched control, background-noise mixing, ensembles (R4), early stopping (R2),
learning-rate and regularisation variants (R3), ECO air temperatures for the temperature network, cap sensitivity,
observation.org and the other blocked sources, and any evaluation of the locked test set or ECO-test.
