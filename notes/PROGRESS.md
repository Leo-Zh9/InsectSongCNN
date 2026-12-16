# Progress log

One entry per result, newest first. Each entry gives the number, the decision in `notes/DECISIONS.md` that records
it, and the commit or file that holds it. A new result goes at the top of its date, with a new date heading when
needed.

Main measures (E2): species-balanced top-1 on fold-1 val for naming, recordist-balanced error for temperature. Dev is
the held-out iNaturalist observers (422 recordings, 203 units; D11). Ranges are 95% paired recordist bootstrap
ranges.

## 16 Dec

- **Final test, read once.** Fold-1 test, 4,094 recordings of 174 species from 22 recordists (one holds 3,424).
  Temperature, recordist-balanced: TW23 3.855 °C [2.955, 4.986], chirp-rate rule 4.655, species mean 4.799; TW23
  minus the rule −0.80 [−1.43, −0.23], and −0.80 [−1.47, −0.22] without the largest recordist. Per recordist with
  5+ recordings TW23 runs 1.24 to 6.33 °C, the rule 2.91 to 5.90. Naming: species-balanced top-1 55.8% [54.5, 63.8],
  top-1 60.7%, top-5 79.8%; per species 0% to 100%, median 58%. The gap to the rule held; every level sits below
  val's. E1; `experiments/final_test/`.
- **One command from a fresh machine.** `uvx --from git+https://github.com/Leo-Zh9/InsectSongCNN chirp-thermometer
  FILE` installs the package, fetches the weights from Hugging Face revision 699cc40 (checked against the manifest)
  and reads the file. With uv and ffmpeg present and empty caches, the first reading took 88 s and each later one
  8 s. `chirp_thermometer/fetch.py`, `tests/test_package_fetch.py`; README Quick start.
- **A frozen final test read.** `experiments/final_test/` fixes set, measures and bootstrap before the lock
  comes off; on val's cache the same script reproduces 2.801 °C, 3.477 °C and 78.8%. ECO-test stays out: it
  decided the ECOSoundSet adoption. E1; commit 52dcf4c.

## 15 Dec

- **Weights public.** The six networks of release v1 on Hugging Face (Leo-Zh9/chirp-thermometer, revision 699cc40)
  under CC BY-NC-SA 4.0, with credits for every training recording. The card states the licence gaps: 100 CC
  BY-NC-ND training recordings, and CC BY-SA's same-licence condition unmet. `tools/build_hf_release.py`,
  `chirp_thermometer/MODEL_CARD.md`.
- **The temperature study as a paper.** `paper/main.pdf`: TW23 against a chirp-rate rule fitted on the same
  training data and given the true species, on new recordists: 2.80 °C against 3.48 recordist-balanced (d -0.68,
  range -1.25 to -0.14), a tie pooled, slope 0.26 against 0.10. `paper/make_figures.py` rebuilds every number.

## 13 Dec

- **The tracking loss closes at its stop.** xd_TD2 adds a difference loss on pairs of station-labelled recordings
  inside one unit and species, with half the cells held out. On the held cells the slope reads 0.100 against
  xd_TW2's 0.158 (d -0.058, range -0.120 to +0.010) and on fold-1 val 3.056 °C against 2.852 (d +0.204, range
  -0.126 to +0.513). xd_TD3 does not run and TW23 stays. R26; `experiments/weather_labels/scores_TD_2.json`.
- **What xeno-canto still holds.** 2,426 usable untaken recordings on class species, 2,303 of them by 15
  recordists already in training and 123 by 45 new recordists, all mp3. None carries a typed temperature. No audio
  of them sits on disk and D41 bars a fetch. `experiments/sourcing/xc_untaken.json`.
- **The package reads as the scorers do.** `chirp_thermometer/` runs the six networks from one audio file with no
  import from the training code. Its own outputs give 78.8, 72.6 and 2.801 on fold-1 val, and the 452 dev
  recordings on disk match the caches at every stage from audio. N7; `tools/release_parity.py`.
- **Error by predicted temperature.** TW23 reads coolest where it predicts 20 to 22 °C (mean error 4.021, truth
  2.076 higher) and closest at 28 or above (2.613, truth 0.453 lower). `experiments/spread/spread.json`.
- **Song only.** The release takes no place, date or hour, optional or not; the station blend and the
  place-and-season prior stay reference lines. N4, N6.
- **No distillation.** A single network reads under the six on both tasks (naming members 73.4 to 75.3% against
  NZ4's 78.8; one station seed 2.852 to 3.125 °C against TW23's 2.801), so the release is one package that runs
  the six. R25.
- **No temperature run follows from the data on disk.** Four seeds of the station-label recipe read 2.774 together;
  TW23's 2.801 is the lowest of their six pairs (average 2.860), and the gain over all four seed pairs is -0.191
  °C (range -0.387 to -0.004). Off Poveda the prediction shows no tracking inside a recordist-and-species cell:
  slope +0.008 (range -0.145 to +0.206) on 129 recordings. TW23 stays. R24;
  `experiments/weather_labels/scores_all_seeds.json`.
- **The full dose of station labels closes at its stop.** xd_TL2 reads 2.995 °C against xd_TW2's 2.852: d +0.143
  (range -0.219 to +0.505). It sits between xd_TW2 and the control (3.109); katydids give back the gain (+0.347).
  xd_TL3 does not run and TW23 stays. R22; `experiments/weather_labels/scores_TL_2.json`.
- **The out-of-fold pass measures 139 species.** 68.0% top-1 over 17,309 recordings, 84.2% unit-balanced; 16 of 139
  floor species reach 85%, the 10th percentile reads 24.4%. Top-1 follows training recordings (24.2% under 20, 81.9%
  at 200 or more), and species held by one unit read 41.0% against 68.9%. R21;
  `experiments/out_of_fold/README.md`.
- **No naming run follows the report.** R23's second clause fires, and the variant it names has a ceiling near +1.9
  points against a +2.0 pass, so it stays unrun. The report's cause is supply of recordings and recordists. The
  place-and-season prior reads +1.85 on the floor measure and -10 points out of range; it stays a reference line
  (N6). The GPU goes to temperature. R23.
- **xd_TL2 trains** from 12:28 with `--temp-lossy` and the `wxl` caches: 2,517 station rows. R22.
- **R22's codec guard has its bounds.** Statistic at most 0.966 °C a seed and 0.694 for the two-seed mean, TL
  against the control at the same seed. TW23 itself reads outside them against its controls (+0.720 mean): about
  1.25 °C cooler than TC on lossless dev files, 0.36 to 0.75 on lossy ones. R22.
- **Order changes:** xd_TL2 starts when the out-of-fold chain ends; the naming variant follows the report.
- **R22's label set exists.** 1,881 more station-year files from Meteostat, behind the gate. `build_wx.py --lossy`
  writes the `wxl` caches: 2,517 station rows against 647, from 973 label recordists against 219, each label moved
  +2.10 °C to the fold-1 level. The trainer flag and xd_TL2 wait for the out-of-fold chain.
- **Next: a full dose of station labels, then tempered draws.** R22: xd_TL2 adds about 2,300 lossy
  iNaturalist rows with station labels, up to 782 new label recordists, with every station row moved to the fold-1
  level (about +2.0 °C), against xd_TW2; it needs 1,881 more station-year files and one trainer flag. R23:
  species-tempered draws in their own three folds, if the out-of-fold report leaves the variant standing. Order after
  the out-of-fold chain: naming fold 0, xd_TL2, xd_TL3, folds 1 and 2. R22, R23.
- **Station labels pass R20; TW23 is the temperature network.** Seed 3: xd_TW3 against xd_TC3 through NZ4's posterior,
  2.932 against 3.226 °C, d -0.294 (range -0.610 to +0.028). Mean d of the two fresh pairs -0.276 (-0.542 to
  -0.014), -0.279 without Poveda, both pairs negative: the result meets R20's rule. TW23, the mean of xd_TW2 and
  xd_TW3 through NZ4, reads 2.801 recordist-balanced (2.277 to 3.383) and 3.270 pooled against v3_s0's 3.059 and
  3.383; the mean of the two controls reads 3.117. Against v3_s0 the range includes zero (-0.581 to +0.079), and
  crickets read 2.879 against 2.707. R20; `experiments/weather_labels/scores_fresh_2_3.json`, `scores_TW23.json`;
  `experiments/spread/spread.json`.

## 12 Dec

- **Station labels, fresh seed 2: continues.** xd_TW2 against xd_TC2 through NZ4's posterior: 2.852 against 3.109
  °C, d -0.257 (range -0.571 to +0.057), -0.260 without Poveda. The seed-3 pair runs. R20;
  `experiments/weather_labels/scores_fresh_2.json`.
- **Place-and-season prior: a reference line.** NZ4 with the prior reads 80.1 top-1 on val (+1.3, range +0.0 to
  +2.8) and 92.1 on dev (+2.8, +0.9 to +5.0), and loses where the true species has no training recording within 500
  km (67.0 to 65.9 on val, 90.9 to 81.8 on dev). Cross-picked gains are about +1. N6;
  `experiments/geo_prior/results.json`.
- **Next GPU use: an out-of-fold pass.** Val holds 11 species with 20 or more recordings from 3 or more recordists;
  the training set holds 143, each scored by a network that never heard its recordist. R21.
- **Source re-scan: nothing new passes.** D46.
- **Spread behind the averages.** NZ4's 78.8% top-1 runs from 0% to 100% per species: 11 of the 16 species with 20
  or more val recordings reach 85%, and *Eugryllodes escalerae* is 0 of 28. v3_s0's errors run 6.7 to 9.2 °C below
  16 °C and at 32 °C or above, against 2.2 °C between 20 and 28. E6; `experiments/spread/spread.json`.
- **Why the added temperature labels lost: the arms' own naming.** Through NZ4's posterior the museum arm's loss
  falls from +0.436 °C to +0.026 (range -0.251 to +0.306), and the station arms' mean moves from +0.029 to -0.106
  (-0.383 to +0.154). Station labels get a fresh test under R20; the museum arm shows no gain to test.
  `experiments/weather_labels/swap_NZ4.json`.
- **Cricket readings head: rejected.** xd_CK0 against v3_s0: cricket d +0.443 °C (range +0.013 to +0.908), all
  val +0.484; the cricket mean over both seeds is +0.206 (-0.117 to +0.518). v3_s0 stays. R17;
  `experiments/cricket_head/scores_CK_pairs.json`.
- **Noise mixing adopted; NZ4 is the naming network.** Seed 3 (xd_NZ3 against xd_N1d) gives +1.2 points
  species-balanced (range -3.3 to +4.4) and +4.0 on dev; the mean of seeds 1 to 3 is +3.4 (+0.2 to +5.4). The average
  of xd_NZ0 to xd_NZ3 scores 72.6 species-balanced, 78.8 top-1 and 92.6 top-5 on val, and 89.3 on dev, against
  xd_N1's 63.6, 73.2, 87.9 and 86.1. R19; `experiments/noise_mix/scores_NZ_pairs.json`.

## 11 Dec

- **Temperature from the naming network: rejected.** Seed 0 is worse than v3_s0 by +0.393 °C (range +0.073 to
  +0.737); the two-seed mean is +0.125 with the seeds on opposite sides. v3_s0 stays at 3.06 °C. R16;
  `experiments/temp_init/scores_TI_pairs.json`.
- **Cricket readings head, seed 1: continues to seed 0.** xd_CK1 against tm_T0: cricket d -0.031 °C (range -0.340
  to +0.282), non-cricket +0.174, all val +0.086; the cricket slope rises from 0.339 to 0.389. Far from R17's adoption
  bar of -0.10. R17; `experiments/cricket_head/scores_CK1.json`.
- **Noise mixing, seed 2: one deciding seed.** xd_NZ2 against xd_N1c, species-balanced d +3.9 (range -0.4 to
  +6.5); the mean of seeds 1 and 2 is +4.4 (+0.7 to +7.1). Seed 2 alone falls short, so R19 runs one deciding seed (xd_N1d
  and xd_NZ3). The three-seed noise average scores 72.0 on val and 89.5 on dev, against xd_N1's 63.6 and 86.1.
  R18, R19; `experiments/noise_mix/scores_NZ_pairs.json`.
- **Naming backbone for temperature, seed 1: continues.** xd_TI1 against tm_T0, recordist-balanced
  error 3.121 against 3.264 °C, d -0.144 (range -0.512 to +0.200), -0.146 without Poveda; pooled -0.102 (-0.399 to
  -0.007); true species -0.244. Training takes 2.0 hours instead of 2.5, since stage 1 comes from xd_N1b. R16;
  `experiments/temp_init/scores_TI1.json`.
- **Noise mixing, seed 1: continues to seed 2.** xd_NZ1 against xd_N1b: fold-1 val species-balanced 69.7 against
  64.6, d +5.0 points (range +0.9 to +8.5), +7.4 without Poveda; pooled +1.3, recordist-balanced +5.3; dev +0.9 (range
  -1.7 to +3.5). Adoption rests on the mean of seeds 1 and 2 (xd_NZ2). R18; `experiments/noise_mix/scores_NZ1.json`.
- **Weather-station labels: rejected under R15.** Over both seeds, recordist-balanced error d +0.03 °C (range -0.28
  to +0.35), +0.03 without Poveda; seed 1 -0.25, seed 0 +0.31, so the pairs disagree in sign. True species -0.17
  (-0.43 to +0.08); residual slope -0.01 (-0.06 to +0.08). Temperature keeps T0's recipe.
  `experiments/weather_labels/scores_TW_pairs.json`.
- **Weather-station labels, seed 1: continues to seed 0.** xd_TW against tm_T0, recordist-balanced error d -0.25 °C
  (range -0.71 to +0.19), -0.25 without Poveda; pooled -0.05; true species -0.35 (-0.71 to +0.00). Within-species
  slope 0.21 against 0.19; the residual slope on month, latitude and hour does not move (+0.02, -0.06 to +0.12).
  R15 stops only at d of 0 or above, so seed 0 (xd_TW0) runs; adoption stays unmet. R15;
  `experiments/weather_labels/scores_TW.json`.

## 10 Dec

- **Noise mixing, seed 0: stopped under R14, reopened under R18.** xd_NZ0 against xd_N1: dev +0.9 points (range
  -2.9 to +4.8), under the +1.0 gate. Fold-1 val species-balanced 71.8 against 63.6, +8.3 (+2.2 to +10.3), +8.6
  without Poveda; pooled +2.4 (-0.6 to +5.8). Seed 1 (xd_NZ1) decides under R18. D9, R18;
  `experiments/noise_mix/scores_NZ0.json`.

- **Sourcing recorded; open data runs out under D41.** 621 late training recordings in three caches of their
  own (xeno-canto 340, iNaturalist 94, GBIF 187), used by no network yet. Every host passes a D41 gate before any
  fetch, and every remaining host fails it, so continuous sourcing stops. A duplicate filter runs before caching;
  the audit of 24,379 held rows finds no id match across a split and 44 cross-split fingerprint hits (0.083 to
  0.148), and removes nothing. In-house temperature labels sit in `meta_rows.csv`, unread by training. D42 to D46;
  `experiments/sourcing/DOWNLOADS.md`, `data/.cache/dedup/audit/summary.json`.
- **Locked-test read, guarded.** During the audit, `dedup.read_cols` read one fold-1 test row's species,
  recordist, date and place from data/records.csv, outside data/TEST_LOCK's guarded path. It read no temperature,
  nothing trained or chosen used it, and the claim made from it no longer stands. `dedup.guard_locked` now refuses
  data/records.csv before opening it when a caller asks for a locked id or gives no id list; tests in
  `tests/test_dedup.py`. D44.
- **Three seed pairs:** the expanded naming data meets E5's "shown better"; xd_N1 stays. d over three pairs +4.3 points
  (range +0.9 to +8.5), all pairs positive (+2.8, +4.3, +5.8), +5.6 without Poveda. The three-seed average scores
  67.8 against xd_N1's 63.6 (+4.3, range −0.6 to +5.0), so it misses its bar; on dev 86.9 against 86.1. R12, D40;
  `3d72fd6`, `experiments/ensembles/pair_results3.json`.
- **Scope:** all 203 classes stay, crickets are the headline group. Crickets (30 classes): xd_N1 78.4 on val and
  81.3 on dev species-balanced (all classes 63.6 and 75.9); v3_s0 2.71 °C against the species mean's 2.82
  (range includes zero). Oecanthus: 2.12 °C against 2.84 (-0.72, range -1.39 to +0.01, includes zero;
  `experiments/scope/temperature_mask.json`). N5; `98af841`;
  `experiments/scope/results.json`.
- **Weather-station baseline for temperature.** On 218 val recordings from 43 recordists with a station hour, the
  station blended with the species mean scores 2.35 °C against v3_s0's 3.00 (d −0.65, range −1.21 to −0.11).
  Station labels built for 647 recordings (539 iNaturalist, 108 xeno-canto) for one temperature arm. N4, R15;
  `d17fadb`, `experiments/weather_labels/results.json`, `experiments/weather_labels/r15_labels.json`.
- **New audio only from sources that allow AI training.** Nothing further from inaturalist.org, xeno-canto.org or
  observation.org; 386 listed xeno-canto rows stay unfetched. D41; `0af1fb4`.
- **Noise probe passes (stationary kind).** The loud third of dev falls from 87.2 to 70.1 (xd_N1) and 68.9
  (xd_N1b), against marks of 83.7 and 81.2. Control 10 dB lower: 77.5 and 77.6 against 87.1 and 88.6 for real
  middle-third recordings. The training variant runs under R14. D9, R14; `ba87054`,
  `experiments/naming_checks/noise_probe.json`.
- **No further naming seed.** The step from two members to three is +1.46 on val (range −0.96 to +2.90) and −0.72
  on dev (range −2.05 to +0.54). R13; `f3ec7de`, `experiments/naming_checks/step_expanded.json`.
- **Thin-class survey: floor not reached.** 143 fetchable recordings by new names on 24 thin classes, 1 class at
  20; no data retrain. D4, E5; `d0ff1c3`, `experiments/sourcing/thin_class_survey.md`.
- **Temperature through xd_N1's posterior: no gain.** v3_s0's recordist-balanced error 3.134 against 3.059
  (+0.075, range −0.175 to +0.373). N2; `5833389`, `experiments/temp_posterior/`.
- **Expanded data adopted; xd_N1 is the naming network.** 63.6 against species_s0's 60.7; d over two pairs +3.6
  (range +0.1 to +8.0). Dev recordist-balanced 86.1 against 54.1 (+32.0, range +25.9 to +38.0). Two-seed average
  67.0 against xd_N1's 63.6, short of its bar. D40, R10; `8320aa1`, `experiments/expand_data/screen_N1.json`,
  `experiments/ensembles/pair_results.json`.
- **Museum thermometer labels rejected for temperature.** TB 3.700 °C against its control T0's 3.264 (+0.436,
  range +0.118 to +0.776). D39; `ddc2be7`, `experiments/expand_data/screen_TB.json`.

## 9 Dec

- **Naming seed gap measured.** C1 minus species_s0: −0.4 points (range −4.2 to +6.0). E3; `83c504b`,
  `experiments/expand_data/seed_gap_naming.json`.
- **Backbone: the ImageNet ResNet-18 stays.** A frozen AudioSet Cnn14 is 12.7 points lower species-balanced than a
  frozen ResNet-18 on the project's input (range −17.3 to −8.9). N3; `df91f86`, `experiments/pretrained_probe/`.
- **Training-method round closed.** None of six candidate recipes reached the entry bar; both networks keep the
  current recipe. R1; `44a47df`, `experiments/train_method/README.md`.
- **Data plan for the expansion.** iNaturalist (about 13,600 recordings of class species from about 3,500 new
  observers) and BioAcoustica first, with the licence, label and sampling rules. D4 to D9; `c48cdd8`,
  `experiments/sourcing/README.md`. The cap, the dev set and the three outcomes of a data change followed in `59745c6` (D10, D11, E5;
  `experiments/expand_data/PLAN.md`).

## 8 Dec

- **Temperature seed gap measured.** T0 (seed 1) 3.26 °C against v3_s0 3.06: a gap of 0.21 °C. E3; `7c32256`,
  `experiments/train_method/seed_gap_temp.json`.
- **species_s0: naming-only plus ECOSoundSet-train.** 70.4 top-1, 60.7 species-balanced, +5.2 points over the
  naming-only network. Rule in `experiments/species_specialist/README.md`, superseded by D40; `03ce0a5`.
- **Two networks, one per task.** Naming-only 65.2 top-1 against 54.7 for the combined network (+10.6, range +4.8
  to +12.4). N1; `dcc98f3`, `experiments/split_networks/README.md`.
- **ECOSoundSet fine-tune.** ECO-test naming +9.2 points against a matched control (range +7.3 to +12.5). No
  decision entry; `c546a0f`, `experiments/eco_finetune/README.md`.
- **Starting point: v3_s0.** Naming 54.7 top-1 (44.4 species-balanced); temperature 3.38 °C pooled, 3.06
  recordist-balanced, within-species slope 0.23. The first CNN, trained from scratch, named 19.5%. N2;
  `notes/METHOD.md`.
