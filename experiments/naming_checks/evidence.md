# Evidence for the next naming runs

Question: can cheaper or different training choices (shorter runs, averaging, more audio) improve the expanded
naming network? Short answer: on fold-1 validation (val) the main measure, species-balanced top-1, is flat from the
end of the first stage, but the iNaturalist development set (dev) says the later stages still help, so runs keep
their full length. Averaging passes or weights is not stable across seeds, and all the audio listed but not yet used
is worth only a small gain.

Everything here runs on CPU. It uses saved files: the per-pass val predictions
(`data/.cache/flagship/<run>/passes/pNN_val.npz`), `history.jsonl`, `experiments/expand_data/dev_scores.npz`, and the
caches' index and records files. Where a line says so, it also uses forward passes of saved pass files (sections 1,
2 and 7), each checked against the saved predictions first. Read no test label and score no ECO-test.

Scoring follows the scorer: argmax of mean logits + log prior per recording. Reloading the final passes gives
73.2 / 63.6 / 78.8 / 87.9 for xd_N1 and 73.6 / 64.6 / 74.8 / 88.3 for xd_N1b, matching the saved results. Ranges
come from paired recordist bootstraps (2,000 draws unless stated). This analysis draws them, not the scorer, so
their ends differ from the logged ranges by a few tenths. Scripts and raw outputs are beside this file (`a_val` to
`y_codec_power`, `.py` and `.out`). Columns "P / S / R / T5" give pooled, species-balanced, recordist-balanced top-1
and pooled top-5, in %.

Used: every pass of xd_N1, xd_N1b, xd_C1. Not used: any pass of xd_N1c after its third (only the trainer's
`val_top1` of passes 0 to 2), and nothing of xd_C2. Their stage-1 passes are the unseen check of section 1.

## 1. Training curves: fold-1 val is flat on the main measure from the end of stage 1

Scripts: `b_curves.py` (per-pass curves) and `c_stage.py` (end of stage 1 against the final pass), with their
`.out` files.

Stage 1 = passes 0 to 3 (species-tempered draws, one warmup and cosine), stage 2 = passes 4 to 7, stage 3 = passes
8 to 17 (both recording-uniform draws, each a restart). Naming task: every stage is cross-entropy only.

| pass (stage, lr at end) | train top-1 | xd_N1 P / S / R / T5 | xd_N1b P / S / R / T5 | xd_C1 P / S / R / T5 |
|---|---|---|---|---|
| p00 (1, 9e-4) | 34 | 57.9 / 53.3 / 68.1 / 81.1 | 59.8 / 51.2 / 68.7 / 85.1 | 51.6 / 41.7 / 57.1 / 83.6 |
| p01 (1) | 70 | 66.1 / 59.0 / 70.3 / 89.4 | 68.0 / 61.2 / 72.8 / 88.7 | 64.4 / 56.7 / 67.5 / 87.8 |
| p02 (1) | 84 | 71.0 / 63.6 / 75.6 / 90.2 | 71.0 / 64.1 / 77.1 / 90.1 | 68.0 / 60.8 / 72.1 / 87.0 |
| **p03 (1, 1e-5)** | 90 | 70.7 / 64.4 / 75.0 / 89.9 | 72.4 / 65.4 / 75.6 / 89.9 | 66.1 / 59.3 / 68.4 / 86.6 |
| p07 (2, 1e-5) | 95 | 72.2 / 63.7 / 71.5 / 89.5 | 72.4 / 64.6 / 74.4 / 89.3 | 66.5 / 56.6 / 71.4 / 87.2 |
| p08 (3, 1e-3) | 87 | 72.0 / 62.6 / 70.4 / 89.4 | 75.9 / 66.7 / 76.2 / 90.2 | 68.4 / 59.0 / 73.2 / 88.2 |
| p11 (3) | 93 | 73.6 / 64.2 / 75.6 / 90.1 | 73.7 / 65.3 / 76.0 / 88.3 | 70.3 / 63.4 / 75.2 / 87.3 |
| p15 (3) | 98 | 73.9 / 65.6 / 78.8 / 88.4 | 73.3 / 64.5 / 74.4 / 87.5 | 70.5 / 60.3 / 73.0 / 86.3 |
| **p17 (3, 1e-5), final** | 99 | 73.2 / 63.6 / 78.8 / 87.9 | 73.6 / 64.6 / 74.8 / 88.3 | 69.9 / 60.4 / 72.0 / 86.0 |

Species-balanced over the ten passes of stage 3: xd_N1 62.6 to 65.6 (sd of the last five 1.0), xd_N1b 64.1 to 66.7
(0.6), xd_C1 58.8 to 63.4 (1.2). No trend in any of the three.

End of stage 1 minus final pass (p03 - p17), paired:

| run | species-balanced | pooled | recordist-balanced | top-5 | species-bal. without Poveda |
|---|---|---|---|---|---|
| xd_N1 | +0.9 (-3.2 to +5.0) | -2.5 (-5.0 to +2.1) | -3.7 (-9.4 to +1.9) | +2.0 (+0.7 to +5.0) | +2.8 |
| xd_N1b | +0.7 (-3.0 to +5.1) | -1.1 (-4.7 to +7.0) | +0.8 (-5.5 to +6.7) | +1.6 (-3.2 to +4.2) | +1.8 |
| mean of the two | +0.8 (-2.5 to +4.5) | | | | |
| xd_C1 (control data) | -1.1 (-3.8 to +2.6) | -3.8 (-5.5 to +0.2) | -3.6 (-8.2 to +1.5) | +0.6 (-2.7 to +2.2) | +0.5 |

Summary: in the two expanded runs the 14 passes after stage 1 (78% of the run) move the main measure by -0.8, raise
pooled top-1 by 1 to 2.5 points and lower top-5 by about 2, while train top-1 goes from 90% to 99%. No bin of
species by train count moves the same way in both runs (under 50: 39.6 against 46.4 in xd_N1, 46.6 against 43.4 in
xd_N1b; 200 and over: 81.7 against 80.9, 81.4 against 84.0). With two runs this is a description only. The dev set
tells a different story (below).

The probabilities are better at the end of stage 1 in all three runs: the species-balanced mean log-probability of
the true species is higher at p03 than at the final pass by 0.21, 0.26 and 0.17 nats (value over sd 2.9, 3.1 and
3.1). The later passes make the networks more confident without making them more often right.

(This check comes before the dev-set result rules out shorter runs.) A run launched with `--passes 4,0,0` is stage 1
alone. The stage has its own warmup and cosine (`train_flagship.lr_factor`), its own draws and its own loss. The
draws depend on seed, stage and pass only (`flagship.GroupBatches`). So it is the same recipe as p03, though not
byte-identical: two runs of one seed already differ at p00 on this GPU (tm_T0 against tm_T1, `pass_sha`). Four
passes are 22% of a run.

The dev set does not agree that the later stages are idle (`l_dev_p03.py`, `n_dev_p03_read.out`). This uses forward
passes of p03 and p17 on the dev part, with species_s0's prior and the exclude list applied (422 recordings). As a
check, p17 reproduces dev_scores.npz to 2.4e-5. The guard for "a 4-pass network is as good" predates this
comparison: a unit-balanced difference of -1.5 or more.

| dev set, p03 minus final | unit-balanced | species-balanced | pooled | lossless files |
|---|---|---|---|---|
| xd_N1 | -3.0 (-5.8 to +0.0) | -2.9 (-6.3 to +2.3) | 82.2 against 84.8 | 78.7 against 81.6 |
| xd_N1b | -0.7 (-3.1 to +1.6) | -2.6 (-5.9 to +2.3) | 82.7 against 83.6 | 76.6 against 77.3 |
| mean of the two runs | -1.9 (-4.1 to +0.3) | | | |
| two-seed average of p03 against two-seed average of finals | -4.0 (-6.6 to -1.3) | | | |

So stage 1 (species-tempered draws) settles the species-balanced result on fold-1 val, and stages 2 and 3
(recording-uniform draws) add on common species, which shows in the dev set and pooled val. The guard fails, so runs
keep their full length.

R6 names a confound: the expanded runs take more optimiser steps. Comparing the expanded networks at the end of
stage 1 (13,188 batches) with the controls' final passes (40,446 batches) gives +3.7 (-1.2 to +12.5) at seed 0 and
+5.0 (-1.1 to +9.7) at seed 1, species-balanced, mean +4.4 (+0.1 to +9.9). The data gain is there with a third of
the controls' steps.

## 2. Averaging: what the saved passes say

Script: `f_combo.py` (`f_combo.out`), the averages of finals and saved passes.

Reference: xd_N1 final (73.2 / 63.6 / 78.8 / 87.9). "vs ref" is species-balanced, paired.

| average of probabilities | P / S / R / T5 | vs ref | without Poveda |
|---|---|---|---|
| two seeds, final passes (R10's B) | 75.6 / 67.0 / 76.5 / 90.1 | +3.5 (-1.6 to +4.1) | +0.8 |
| **two seeds, p03 only (8 passes in all)** | 74.3 / 66.2 / 78.6 / 91.4 | +2.7 (-1.3 to +4.7) | +2.4 |
| two seeds, p03 and p17 each | 75.9 / 66.6 / 75.7 / 91.7 | +3.1 (-2.4 to +4.0) | +0.5 |
| two seeds, last 5 passes each | 75.1 / 67.9 / 78.1 / 89.7 | +4.3 (-0.6 to +5.0) | +2.0 |
| two seeds, all 10 passes of stage 3 each | 75.1 / 65.1 / 75.7 / 91.1 | +1.6 (-2.5 to +2.8) | -0.8 |
| two seeds, p03 to p17 each (30 networks) | 75.7 / 67.5 / 78.2 / 91.4 | +3.9 (-0.7 to +5.3) | +2.9 |
| one seed (xd_N1), last 5 passes | 73.3 / 64.2 / 78.8 / 88.3 | +0.6 (0.0 to +1.0) | |
| one seed (xd_N1), 10 passes of stage 3 | 73.8 / 65.5 / 79.1 / 89.4 | +2.0 (-0.3 to +2.7) | +2.0 |
| one seed (xd_N1b), last 5 / 10 of stage 3, against its own final | 73.4 / 64.6 and 75.8 / 68.1 | -0.1 and +3.4 (+0.1 to +6.1) | +4.5 |
| one seed (xd_C1), last 5 / 10 of stage 3, against its own final | 70.4 / 61.3 and 70.4 / 61.4 | +1.0 and +1.0 | +1.2 |

- Two 4-pass networks look like two full runs on fold-1 val (2 x p03 minus 2 x p17: -0.8 species-balanced, -3.0 to
  +3.6; +1.4 top-5; -1.3 pooled) but not on the dev set (-4.0, -6.6 to -1.3; section 1).
- Averaging passes inside a run is not stable: +2.0 and +3.4 for the 10 passes of stage 3 in the two expanded runs,
  but stacked on two seeds it falls below the two final passes (65.1 against 67.0). Every two-seed variant lies
  between 65.1 and 67.9, so the ranges cannot tell any of them from the plain two-seed average.
- Top-1 agreement: xd_N1 against xd_N1b 81.9% of recordings; p17 against p16 of one run 98.0%, against p12 88.5%.
  91 of 794 recordings change between right and wrong from one seed to the other (100 for the two controls).

Averaged weights, one network (R10's reopen clause; `d_swa.py`, `m_swa_read.py`, `u_swa_stack.py`, `v_swa_dev.py`).
Fix the sets before looking at results. W10 is the mean of the weights of p08 to p17 (all of stage 3) and W5
is the mean of p13 to p17. Recompute BatchNorm statistics the trainer's way. As a check, the reloaded final pass
matches the saved predictions (largest logit difference 2.5e-5).

| comparison (species-balanced on val; unit-balanced on dev) | W5 minus final | W10 minus final |
|---|---|---|
| xd_N1, val | +0.4 (-0.3 to +0.9) | +0.4 (-1.2 to +1.6) |
| xd_N1b, val | -0.4 (-2.1 to +0.5) | +2.5 (-1.1 to +5.0) |
| mean of the two runs, val | -0.2 (-1.1 to +0.6) | +1.2 (-0.7 to +3.0) |
| two-seed average of averaged weights minus two-seed average of finals, val | +0.9 (-0.4 to +2.1) | -1.7 (-3.0 to +0.0) |
| xd_N1, dev | +0.6 (-0.6 to +1.6) | +1.0 (-0.5 to +2.5) |
| xd_N1b, dev | -0.7 (-2.0 to +0.6) | +1.0 (-0.6 to +2.5) |
| two-seed average, dev | -0.4 (-1.0 to +0.4) | +1.0 (-0.2 to +1.8) |

No range excludes zero, and the two sets disagree in sign in the two-seed average (W10: +1.2 on single runs,
-1.7 on the pair). The analysis leaves xd_C1 out and goes no further: the script stops on a missing field of that
run.

Stage-end snapshots and mixed-length members (`t_mixed.out`). The three stage-end passes of one run averaged
(p03, p07, p17) against its final pass: +0.5, +2.5, +2.2 (xd_N1, xd_N1b, xd_C1; ranges include zero); on top of
the two-seed average: -0.0 (-1.8 to +1.4). The pair with both p03 added: -0.4 (sd 0.7). One member of the pair
replaced by its p03: -0.3 (-2.0 to +2.9) and -1.6 (-3.1 to +0.6).

## 3. Where xd_N1 fails on fold-1 val

Scripts: `a_val.py` (the val table and family map), `g_rate.py` and `h_fam.py` (by native rate and family), and
`i_units.py` (the regression over val species; keep no output, because one line prints recording ids).

Shape of val: 794 recordings, 91 species, 59 recordists. 22 species have one val recording and 34 have one or two;
48 have one recordist. One recording of a one-recording species is 1.1 points of the main measure; those 22 species
carry 24% of it.

By train recordings of the species in the expanded set (species-balanced inside the bin):

| train recordings | val species | val recordings | xd_N1 | xd_N1b | controls (mean of two) | xd_N1 top-5 | median train recordist units | share of the main measure's error |
|---|---|---|---|---|---|---|---|---|
| under 20 | 5 | 44 | 27.9 | 25.3 | 40.1 | 76.7 | 3 | 11% |
| 20 to 49 | 13 | 80 | 53.5 | 50.4 | 38.4 | 66.9 | 5 | 18% |
| 50 to 99 | 28 | 203 | 60.4 | 55.4 | 55.0 | 76.4 | 11 | 33% |
| 100 to 199 | 20 | 158 | 61.8 | 72.5 | 68.3 | 86.1 | 18 | 23% |
| 200 and over | 25 | 309 | 80.9 | 84.0 | 76.1 | 87.7 | 72 | 14% |

- 46 of the 91 val species have under 100 train recordings and carry 62% of the error. 149 of the 203 classes have
  under 100, 99 under 50, 50 under 20.
- Change against the controls by what the species gained (mean of the two seed pairs, species level): gained 1 to
  19 recordings (33 species) -3.4 points; gained 20 to 99 (33) +7.1; gained 100 or more (22) +7.5.
- Pooled 73.2 against species-balanced 63.6: the ten largest val species (294 recordings) are at 7% to 96%, seven of
  them at 73% or more; 16 species (23 recordings) are at 0%, 12 of them at 0% in both seeds; 24 species are at 100%.
  By val recordings of the species: one recording 45.5%, two or three 63.7%, four to nine 62.8%, ten or more 76.4%.
- Errors (213): the named species is in the true genus in 23% and in the true family in 69%; the true species is in
  the top 5 in 55% (top-5: 87.9 pooled, 80.3 species-balanced). In 67% of errors the named species has more train
  recordings than the true one (median 136 against 76). 68 of 91 val species have a congener among the classes.
- Families (mean of the two seeds, species-balanced): Tettigoniidae 53.8 (45 species, median 91 train recordings),
  Acrididae 69.5 (24), Trigonidiidae 67.7 (5), Gryllidae 79.7 (14), Gryllotalpidae 96.7 (3). At equal train count
  Tettigoniidae are lower: under 50, 32.8 (11 species) against 63.8 (7); 50 to 99, 45.9 (14) against 69.8 (14); 100
  to 199, 61.7 against 72.6; 200 and over, 79.9 against 84.2. Regression over the 91 species: +8.6 points per
  doubling of train recordings (+2.8 to +14.3), Tettigoniidae -14.9 (-27.4 to -1.7), effective recordists +3.0 per
  doubling (-5.4 to +9.3; correlation 0.68 with count, so the two do not separate).
- Concentration inside a species (`ac_conc.out`): under 100 train recordings, the 22 val species where one recordist
  unit holds over half of the train recordings score 46.1%, the other 24 score 59.0%; difference -12.9,
  species-bootstrap range -33.9 to +8.3. They also have fewer recordings (median 46 against 70) and fewer units (4
  against 12). 100 of the 203 classes are of the first kind. The range cannot tell it from zero, nor separate it from
  count.
- Native rate (R8's clause asks whether low-rate recordings score lower; they do not): 44.1 or 48 kHz 75.0% (564
  recordings; without Poveda 81.0%, 121), 96 kHz 84.7% (85), above 96 kHz 59.3% (145 recordings, 14 recordists, 52
  species). The last group does not gain from the expansion (57.2 expanded against 61.0 control, mean of two seeds; the
  rest without Poveda 82.0 against 76.7), and for the 32 species recorded in val at both kinds of rate it is 61.0%
  against 84.1%. Two recordists hold 116 of the 145, so these data cannot separate rate from recordist; one of them (45
  recordings, 4 species, median 21 train recordings) falls from 80% to 56%.
- Short recordings (xd_N1): 1 to 3 song windows 66.6% (204 recordings), 4 or more 75.4% (590). At equal train
  count, mean of the two seeds: under 100, 47.7% against 63.1%; 100 and over, 78.6% against 85.0%.
- Prior at decision time (R5 holds for the expanded networks): full / half / none gives 63.6 / 63.6 / 61.2 for
  xd_N1 and 64.6 / 65.4 / 64.5 for xd_N1b; with species_s0's prior 63.7 and 65.1. Poveda's recordings 73.4%, the
  others 72.9%.

## 4. The iNaturalist dev set (422 recordings, 203 units, 52 species, species_s0's prior)

Script: `e_dev.py` (`e_dev.out`).

- xd_N1: 84.8 pooled, 77.0 species-balanced, 86.1 unit-balanced, top-5 92.7. xd_N1b: 83.6, 73.9, 85.8, 92.2.
  Lossless 81.6% (141), lossy 86.5% (281) for xd_N1; 77.3% and 86.8% for xd_N1b.
- 359 of the 422 recordings are of species with 200 or more train recordings (85.7% species-balanced there); 13
  species with 50 to 99 score 69.2%, 13 with 100 to 199 score 71.9%. 214 recordings are of the 9 species at the
  iNaturalist cap. 39 of the 52 species are val species.
- Errors (64): true genus 20%, true species in the top 5 52%.
- Seed against seed (xd_N1b minus xd_N1): unit-balanced -0.3 (-2.4 to +2.0, sd 1.16); species-balanced -3.1 (-6.0
  to +1.8, sd 1.98). The two-seed average is 87.5 unit-balanced.
- On the same power as section 5 (range excluding zero four times in five): 3.2 points with one pair, 1.9 to 2.6
  with three pairs against xd_N1, xd_N1b, xd_N1c (half the time: 2.3, and 1.3 to 1.8), for pair correlations of 0
  to 0.5 (`b6_dev.out`; the two null pairs' draws correlate at 0.00). Common species recorded by phone.

## 5. What fold-1 val can show

Script: `j_power.py` (`j_power.out`).

| contrast (species-balanced top-1) | value | sd over recordist draws |
|---|---|---|
| expanded minus control, seed 0 | +2.8 | 3.04 |
| expanded minus control, seed 1 | +4.3 | 2.60 |
| mean of the two pairs (d) | +3.6 | 2.19 |
| same recipe, two seeds: xd_N1b minus xd_N1 | +1.1 | 2.01 |
| same recipe, two seeds: xd_C1 minus species_s0 | -0.4 | 2.61 |

- The two pairs' bootstrap draws correlate at 0.20, so the sd of d falls slowly with more pairs: projected 1.93 for
  3 pairs, 1.79 for 4, 1.55 for 8, and not below 1.26 for any number. The smallest true effect whose range excludes
  zero in half of the cases (1.96 sd) / in four cases of five (2.8 sd): 4.3 / 6.1 points with 2 pairs, 3.8 / 5.4 with
  3, 3.5 / 5.0 with 4, 3.0 / 4.3 with 8. The 0.20 comes from one contrast; R12's third pair re-estimates it.
- Comparing a network with an average that contains it gives a tighter range (R10: A minus mean of A +3.8, range +1.3
  to +5.0; B minus xd_N1 +3.5, range -1.7 to +4.1).
- Other measures are no sharper. Over 12 contrasts with a known sign (a later stage-1 pass against an
  earlier one in three runs, expanded against control in two seeds, a two-seed average against each member), value
  over bootstrap sd averages 2.5 for species-balanced top-1 and 2.6 for species-balanced mean reciprocal rank; top-3
  and log-probability are lower or erratic (`o_measure.out`). Reciprocal rank is ahead only on the data contrast
  (2.2 and 2.4 against 1.0 and 1.6). No case for a second measure.
- Holding out train recordists as an extra evaluation set would add 83 xeno-canto or ECOSoundSet units outside the
  five largest (2,912 recordings, 155 species) and 1,376 iNaturalist units. Pooled with val that is 142 units of
  the val kind. By the square root (arithmetic only, no script) the smallest detectable effect would be about 3.5
  points for four cases of five, at a cost of four more runs per recipe.

## 6. Listed audio outside training

Script: `k_mp3.py` (`k_mp3.out`) for the unused mp3 rows.

| pool | recordings | on the 46 thin val species | note |
|---|---|---|---|
| late xeno-canto rows | 345 | 48 (11 species; one gains 10 or more) | 316 by two recordists already in train; median gain per species +2% |
| iNaturalist over the cap | 4,060 | 0 | 9 species, all val species, at 90.8% on val and 85.5% on dev |
| other usable xeno-canto wav (D16's left-out part) | about 2,180 | under 139 | 2,222 of the 2,493 unused wav and mp3 rows of the survey's pool are by two train recordists |
| xeno-canto mp3, name screen only | 304 | 29 (17 species) | 50 recordists new to training hold 155 |
| BioAcoustica deferred (D26) | 82 | not counted | 20 GB to fetch |
| DORSA, ZFMK DORSA, ZFMK Sound Laboratory (survey listing) | 2,449 on class species, every recordist; 618 by names new to the project (590 / 28 / 0) | 426 listed; 102 to 106 by new names | (`b2_sources.out`, `b7_dorsa_upper.out`): thin classes reaching 20 or more recordings are 20 of 149 with no screen and 2 by new names; thin val species 5 of 46 and 1. One host no longer resolves; the files need a request to the institution |
| observation.org (survey listing) | 3,535 | 370 | 456 on thin classes, 78 of them with derivatives allowed (D5) |

- Unused xeno-canto wav rows of 4.9 to 6 s fall out because the pool uses a 6 s floor where D15 uses 4.9 s. There are
  1,122 on thin val species, on 2 species (573 and 522 rows) by two train recordists (`b5_short.out`).
- By the formula of section 3 (val species gaining 20 or more x 7 / 91) everything listed together is worth about
  +0.5 to +0.8 on the main measure. No listed source reaches the thin classes.
- Of the 46 thin val species, 13 have no iNaturalist train recording and 38 have under 10. iNaturalist lists 831
  recordings on the 149 thin classes and training already uses 461.

## 7. Is the codec band edge a cue? (D6's guard)

Scripts: `q_codec.py`, `r_codec_probe.py` and `s_codec_read.py` (`s_codec_read.out`), with the control in
`w_codec_ctrl.py` and `x_codec_ctrl_read.py`.

D6 names a simulated cut-off on lossless training recordings as the first run of this phase if the
lossy-minus-lossless gap is large (dev gain over the controls: +34.1 on lossy files, +16.2 on lossless ones; D40).
A direct probe on CPU, final passes of xd_N1 and xd_N1b (`q_codec.out`, `r_codec_probe.py`, `w_codec_ctrl.py`,
`x_codec_ctrl_read.out`, `y_codec_power.out`):

- The edge is in the input. Of the lossy iNaturalist train files, 33% have a band ending under 20 kHz and 25% under
  17 kHz; of the lossless ones 6% and 2%; of fold-1 train none.
- Probe, fixed before looking at results: at scoring, replace bins from 16.0 kHz upward (the median edge of the cut
  lossy files) on lossless recordings with the values cut lossy files have there ("codec look"). Control: the same bins
  replaced by the value the training-time frequency mask uses ("mask"): the same information removed, without the look
  of a codec.

| fold-1 val (794 recordings, all lossless) | P / S / R / T5 | expected lossy share of the predicted species |
|---|---|---|
| xd_N1 plain | 73.2 / 63.6 / 78.8 / 87.9 | 19.0% |
| xd_N1 codec look | 67.4 / 61.4 / 74.4 / 86.5 | 21.8% |
| xd_N1 mask | 65.6 / 59.7 / 73.4 / 85.8 | 22.2% |
| xd_N1b plain | 73.6 / 64.6 / 74.8 / 88.3 | 19.2% |
| xd_N1b codec look | 67.9 / 63.6 / 75.9 / 86.1 | 22.1% |
| xd_N1b mask | 64.7 / 56.2 / 73.9 / 83.9 | 23.0% |

- Removing the top band moves predictions toward species whose train recordings are lossy (+2.8 and +2.9 points of
  expected lossy share with the codec look, ranges excluding zero), but the mask moves them further (+3.1 and +3.8;
  codec look minus mask -0.4 and -0.9, ranges excluding zero). So the shift comes from what the removal takes away (a
  song without its top band looks like a species phones record), not from the look of the codec.
- Top-1 with the codec look against plain: pooled -5.8 (-7.3 to -1.3) and -5.7 (-8.5 to +2.9); species-balanced
  -2.1 and -1.0, ranges including zero; without Poveda species-balanced +0.5 and +3.9. The loss comes from one
  recordist's recordings.
- Lossless dev files (141 recordings): unit-balanced +1.9 (+0.0 to +3.3) and +0.5 (+0.0 to +0.8) with the codec
  look, 7 and 4 recordings gained, 3 and 1 lost; with the mask +1.1 and -0.7. Fifteen changed recordings in all.
- Summary: no sign that the networks use the codec's look. The control is not perfect, because the mask is wider
  than any mask seen in training (36 bins against 8 at most). What a simulated cut-off could remove is at most the 1
  to 2 points seen on 141 dev files, and no evaluation here could detect that (same-recipe networks differ by sd 1.4
  to 2.4 on these comparisons).

## 8. Errors both seeds make, song level, and a song-level probe

`z_snr.out`, `aa_gain_probe.py`, `ab_gain_read.out`. Song level of a recording: median over its first four windows
of the 99th percentile of channel 0 (dB above the recording's background).

- Shared errors: on the dev set xd_N1 misses 64, xd_N1b 69, both 51, the two-seed average 63; on fold-1 val 213,
  210, 166 and 194. Of the dev recordings both miss, 73% are on species with 200 or more train recordings, the true
  species is in the average's top five for 47%, and the average gives its wrong answer a mean probability of 0.55.

| top-1 by third of song level | faint | middle | loud |
|---|---|---|---|
| dev, xd_N1 / xd_N1b (thirds at 23 and 29 dB) | 80.1 / 75.2 | 87.1 / 88.6 | 87.2 / 87.2 |
| fold-1 val, xd_N1 / xd_N1b (thirds at 22 and 31 dB) | 66.4 / 64.9 | 75.0 / 73.9 | 78.1 / 81.9 |
| fold-1 val without Poveda | 63.2 / 59.8 | 75.2 / 68.4 | 80.3 / 83.8 |

  47% of the dev recordings both seeds miss, and 42% of the val ones, are in the faint third. Recordings with 1 to
  3 windows: val 66.7 against 75.4 (xd_N1); on the dev set no difference (85.8 against 82.5).
- Probe, fixed before looking at results: at scoring the trainer's own song gain at -12 dB on channel 0 (training uses
  -6 to +6 dB), nothing else changes.

| song 12 dB fainter | fold-1 val P / S | val by third, plain to fainter | dev unit-balanced | dev by third |
|---|---|---|---|---|
| xd_N1 | +0.5 / -1.4 (-2.0 to +0.1) | 66.4 to 68.7, 75.0 to 73.9, 78.1 to 78.5 | -1.0 (-2.4 to +0.4) | 80.1 to 73.8, 87.1 to 85.7, 87.2 to 87.2 |
| xd_N1b | -0.8 / -1.4 (-2.6 to +0.0) | 64.9 to 64.2, 73.9 to 74.2, 81.9 to 80.0 | -2.9 (-4.7 to -1.0) | 75.2 to 70.2, 88.6 to 87.1, 87.2 to 84.4 |

- Summary: the networks still name a loud recording turned down by 12 dB like a loud one (78 to 87%), not like a
  recording that really is faint (65 to 80%). So the level this augmentation controls is not what makes faint recordings
  hard. Only the already faint dev recordings lose (5 to 6 points) when pushed further. A wider gain range is therefore
  a weak option. What real faint recordings contain besides the song (D9's noise mixing) is the open lever.
- Noise probe (`experiments/naming_checks/noise_probe.py`; D9 fixes what follows each outcome). Donors come from
  iNaturalist train rows only. The stored kind draws one of that source's kept pool windows uniformly. The stationary
  kind draws a recordist with weight proportional to the square root of their recordings, then uniformly one of their
  cached recordings with background prominence under 6 dB. The thirds are the dev thirds above (`z_snr.py`, cuts at
  23 and 29 dB). Before any noisy read the probe recomputes each network's dev read from its weights as
  `model.score_dev` does (EMA weights, BatchNorm on the run's own train mix) and checks every measure, subset and
  prior, value and range, against `experiments/expand_data/dev_scores.json`, the plain thirds above included. Noise
  enters the dB spectrogram, the envelope and the octave bands; the rebuild computes backgrounds over all of a
  recording's stored windows, and the probe scores the rebuilt recording's cached windows.

## 9. Member count, the bar on larger averages, the dev rule's rates, and the low-song pool

Script for R13's step: `step_two_to_three.py` (`step_expanded.json`).

Member-count curve (`b10_curve.out`): fold-1 val, species-balanced, mean over all subsets of the networks named.

| members | four control-data networks: gain over the mean member | step (range) | fit at two members: step | all six on disk, control and expanded mixed: step (range) | fit: step |
|---|---|---|---|---|---|
| 2 | +2.83 | +2.83 (+0.8 to +3.8) | +2.83 | +3.82 (+2.2 to +4.5) | +3.82 |
| 3 | +3.48 | +0.65 (-0.4 to +1.7) | +0.94 | +1.34 (+0.5 to +1.9) | +1.27 |
| 4 | +3.58 | +0.10 (-0.4 to +2.0) | +0.47 | +1.18 (+0.3 to +1.7) | +0.64 |
| 5 | | | | +0.87 (-0.0 to +1.3) | +0.38 |
| 6 | | | | +0.61 (-0.6 to +1.3) | +0.25 |

- The four control-data networks are two seeds of the recipe and two recipe variants at seed 1, so three share a
  seed and the curve leans low. It is the only curve past two members in one condition. The fit is gain(K) =
  G(1 - 1/K) with G from the two-member gain: G is 5.8 to 7.6 points on val (pair gains +2.9 expanded, +3.8
  control) and 3.1 on the dev set (+1.55), which puts the step from two members to three at +1.0 to +1.3 and +0.5,
  member four at +0.48 to +0.63 and +0.26, five at +0.29 to +0.38 and +0.16, six at +0.19 to +0.25 and +0.10,
  seven at +0.14 to +0.18 and +0.07.
- The mixed average beats the fit because its members differ in data, but it falls on the dev set: 85.7 for two
  expanded and two control seeds against 87.5 for the two expanded seeds (xd_N1 alone 86.1).

R12's form on the averages that exist (`b11_bar.out`; +2.0 or more species-balanced, range excluding zero, same
sign without Poveda):

| average | against | difference (range) | without Poveda | form |
|---|---|---|---|---|
| two control seeds | species_s0 | +3.6 (+0.6 to +6.2) | +4.6 | met |
| three control-data networks | species_s0 | +2.5 (+0.1 to +4.4) | +2.4 | met |
| three, other variant | species_s0 | +3.4 (+1.1 to +5.8) | +4.5 | met |
| four control-data networks | species_s0 | +2.7 (+0.3 to +6.8) | +4.9 | met |
| two expanded seeds | xd_N1 | +3.5 (-1.6 to +4.1) | +0.8 | not met |
| all six on disk | xd_N1 | +5.5 (-0.4 to +6.6) | +4.5 | not met |

Ranges here come from this analysis's own draws and differ from the logged ones by a few tenths (R10 has +0.8 to
+6.4 and -1.7 to +4.1 for the two-seed rows).

Rates of the dev rule (`b8_gate_sim.out`), simulated from a dev pair sd of 1.16 and a val three-pair sd of 1.93.
Seed 0 goes on at +1.0 or more on dev. Adopt a variant if the three-pair dev range excludes zero with all three
positive and val d is -1.0 or more. Adopted: a true +2 variant 45 to 49%, +1 14 to 15%, +0.75 9%, no effect 1 to 2%.
Seed 0 stops a variant with no effect four times in five and a true +2 variant one time in five. The val guard
rejects 30% of variants that do nothing on val and passes a variant truly 2 points worse 30% of the time, 3 points
15%.

The low-song pool, counted from the index files (`ad_pool.out`, `ae_pool_check.out`, `af_pool_all.out`; open no
shard). A pool window is a stored window of a cached train recording that fails the song rule (score under 13 dB)
and is not mostly digital silence; the stratum is 9.5 to under 12 dB (experiments/diversity, Part 3).

| source | stored windows of cached train recordings | score under 13 | recordists | two largest | score 9.5 to under 12 | recordists | two largest |
|---|---|---|---|---|---|---|---|
| fold-1 train | 60,898 | 7,445 | 13 | 85.9% | 5,438 | 9 | 87.5% |
| iNaturalist | 14,553 | 185 (99 recordings) | 59 | 29.2% | 90 (54 recordings) | 35 | 28.9% |
| added xeno-canto rows | 12,947 | 1,413 | 7 | 98.8% | 883 | 5 | 99.1% |
| all three | | 9,043 | 74 | 85.1% | 6,411 | 46 | 87.0% |

- iNaturalist recordings are short (median 2 stored windows) and nearly all song: 1.3% of the stored windows of
  cached train recordings score under 13, against 12.3% for fold-1 train and 10.9% for the xeno-canto rows.
- Uncached train rows of iNaturalist add 71 windows under 13 from rows over the cap and 31 from rows
  with no song window; in the stratum 28 and 13. So the stratum holds 131 iNaturalist windows of 81 recordings.
- With at most 30 windows a recordist the stratum keeps 248 windows of cached rows (two largest 24.2%), about 290
  with the uncached train rows. At 14 draws of one window a pass and 117,000 windows a pass that is noise in 3.5%
  of training windows. All counts are before the narrow-band prominence cut, which removes about 16% of the stratum.
