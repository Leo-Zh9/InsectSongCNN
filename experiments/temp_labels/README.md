# Temperature labels, within-species temperature balance, and the T4 true-species comparison

Question: how far can the recordist-typed air temperature labels be trusted, would balancing temperature inside
each species change what the network sees, and does the newer training variant beat the baseline when the true species is fed in? Short answer: the
labels fall into four tiers, A to D, and most train recordings carry no caveat; full balancing would cut the
effective train size roughly in half; and the newer variant is not reliably better than the baseline with the true species, so that
result stays a description.

This is a description of development data (fold-1 train and fold-1 val). Nothing here trains a network, selects a
pass, threshold or setting, or uses a locked test label.

Code: `model/temp_labels.py` (`predict`, then `read`); tests: `tests/test_temp_labels.py`. Numbers:
`results.json`. Tables: the `.csv` files in this folder. Logs: `logs/`.

## Inputs and rules

- Population: the scorer's fold-1 train (7,594 recordings, 203 species, 26 recordists) and val (794 recordings,
  91 species, 59 recordists). Five recordists hold 7,358 of the train recordings. Below they are described by
  train size: the largest (3,137), the 2nd-largest (2,224), the 3rd-largest (791), the 4th-largest (705) and the
  5th-largest (501) train recordist.
- Label: xeno-canto's `airTemperatureInCelsius`, typed by the recordist. Remark text from `data/records.csv`.
- Val predictions: v3_s0 (seed 0, `data/.cache/analysis/temp/v3_s0_val.npz`); tm_T0 and tm_T4 (seed 1), run on
  the CPU through `per_species_temp.predict` (the scorer's path, full network and true species fed in) into
  `data/.cache/analysis/temp_labels/`. Each inference equals its run's own final pass file to 0.00002 °C.
- Gates passed: the earlier label counts (402 / 81 / 44), the earlier label audit in
  `data/.cache/v3/song_eval.json` (84.3% whole degrees, 24.6% multiples of 5, 9,602 same-hour pairs, 67.6%
  identical, mean difference 0.57 °C), and `experiments/train_method/screen_T4.json` (T0 3.264, T4 3.370,
  T0 with true species 3.464, T4 with true species 3.223 °C).
- Recordist = person with every Poveda name as one. Ranges: 2,000 recordist draws, 95% percentile, paired.
  Where a group sits inside one recordist the range is over species instead, and says so.
- A finding needs a range excluding zero, the same sign without Poveda and the same sign in a second network or
  seed. Everything else is description.

## Part 1: label reliability

### The earlier counts, reproduced

| Earlier rule (case-insensitive) | Train | Val | Recordists (train) | Species (train) |
|---|---|---|---|---|
| `lamp\|bulb` | 402 | 0 | 3rd-largest 350, 2nd-largest 52 | 37; Chorthippus mollis 118, C. biguttulus 105, C. brunneus 58 |
| `cage` | 81 | 7 | 5th-largest 67, 2nd-largest 14 | 24; Isophya modestior 14, Ancistrura nigrovittata 10 |
| `temperature unknown` | 44 | 0 | 4th-largest 44 | 21; at most 4 per species |

No recording carries two of the three (all overlaps 0; 527 in total). Two corrections to the earlier note:

- **Caged recordings are in val**: 7 (two val recordists, 6 and 1). The note said none.
- **Lamp absent:** 23 of the 402 "lamp" recordings say the lamp was absent or remote: the 2nd-largest train recordist's Dutch
  "z.lamp" (zonder, without; 16), "geen lamp" (3), "niet onder lamp" (2), and the 3rd-largest's "bulb but sitting
  remote from it" (2).

Every distinct phrasing was read (templates with numbers masked):

- Lamp or bulb. 3rd-largest: "light: 60 W bulb for heat" (348), "light: 60 W bulb but sitting remote from it"
  (2). 2nd-largest, lamp present (31): "onder lamp", "in bak+lamp", "in kooitje+lamp", "bakje m.lamp", "bakje met lamp",
  "na opwarmen onder lamp" (after warming under the lamp), "warmer door lamp", "lamp net uit" (just off),
  "lamp 5 min. uit". 2nd-largest, lamp absent (21): as above.
- Cage. 5th-largest: "2 males in a cage", "males in the cage, one sings", "duetting in a cage", "other males sing
  from neighbouring cages". 2nd-largest: "in cages outside, with windshields", "animal in cage on camping
  elsewhere", "males in separate cages", "recorded in polystyrene cage". The word misses the 2nd-largest's
  "kooitje" (29), "bak" or "bakje" (21), "studio" (19), "lab room" (4), "huiskamer" (3) and the largest train
  recordist's file-name tag "capt" (742).
- Unknown. 4th-largest: "Temperature unknown." (43), "Time and temperature unknown" (1). The field then holds
  25 (23 recordings), 20 (17) or 15 (4): every one a multiple of 5.

### Proposed tiers

The highest letter wins. Rules are the regular expressions `SIGNALS` in `model/temp_labels.py`.

| Tier | Meaning | Rule on the remark text | Train | Val |
|---|---|---|---|---|
| A | no caveat stated | none of the below | 6,232 (82.1%) | 785 |
| B | unusual condition, label still describes the air around the insect | held captive: `cage`, `kooi`, `bak(je)`, `cup`, `plywood box`, `studio`, `lab room`, `huiskamer`, `at home` (158 signals); the largest train recordist's file name holds `capt` (742); reared: `collected as nym`, `instar`, `moulted` (44); lamp stated absent or remote (23) | 916 (12.1%) | 8 |
| C | label does not describe what the insect experienced | heat on the animal: `bulb for heat`, `opwarmen`, `warmer door lamp`, or `lamp` not stated absent (382); cooled: `ijsblok` (5); held and in stated sun (9) | 396 (5.2%) | 0 |
| D | not a measurement | `temperature unknown` (44); bound or drift: `>25°C`, `T=20 dropping to 15C` (4); estimate: `temp. wsch.`, `approximately 22 degrees` (1 train, 1 val); weather-report line: `Weather: 14° C, wind 4 kn ...` (1) | 50 (0.7%) | 1 |

By recordist (train): B is largest 733, 5th-largest 105, 2nd-largest 75, 3rd-largest 2, a small train recordist 1;
C is 3rd-largest 348, 2nd-largest 39, largest 9; D is 4th-largest 44, 2nd-largest 4, another small train
recordist 1, 5th-largest 1. Val: B is two val recordists, 7 and 1; D is one val recordist, 1.
Per species: `tiers_by_species_train.csv`; every non-A row: `tier_rows.csv`.

Five examples per tier:

- A. XC968473 (largest, 21 °C) "nocturnal song, original filename: P-falx-laticauda-n21_Lespignan-34_...";
  XC825649 (4th-largest, 24 °C) "Same individual as XC825648. High-pass filtered."; XC865361 (3rd-largest, 23 °C)
  "Filename: 1378.wav; tape: S-MES90; filter: microphone filter below 100 Hz."; XC907761 (5th-largest, 23 °C)
  "male duets with Parnassiana"; XC912646 (a small train recordist, 17 °C) "Singing from ground level in Clematis".
- B. XC907394 (5th-largest, 25 °C) "2 males in the cage"; XC752042 (2nd-largest, 18 °C) "18°C, animal in cage on
  camping elsewhere"; XC967686 (largest, 17 °C) "...L-boscii-n17_capt-Lenzima-IT_..."; XC751673 (2nd-largest,
  20.7 °C) "1m bakje z. lamp, avond, 30cm, 20,7°C"; XC907665 (5th-largest, 18 °C) "collected as nymph from
  mesophytic scrub. Male calling".
- C. XC865758 (3rd-largest, 22 °C) "light: 60 W bulb for heat"; XC752095 (2nd-largest, 26 °C) "m,ind.1,roep, 10cm,
  in bak+lamp, 26°C"; XC752384 (2nd-largest, 21 °C) "m,roep, warmer door lamp, meer aaneengesloten zang, 21°C";
  XC751939 (2nd-largest, 18 °C) "ijsblok op kooitje, 18°C" (ice block on the cage); XC969199 (largest, 24 °C)
  "diurnal song in the sun, ...R-azami-azami-ds24_capt-Aix-13_...".
- D. XC779460 (4th-largest, 25 °C) "Temperature unknown. High-pass filtered."; XC751467 (2nd-largest, 20 °C)
  "temp. wsch. 20°C" (probably 20); XC751820 (2nd-largest, 25 °C) "collected as nymf, >25°C"; XC907760
  (5th-largest, 20 °C) "T=20 dropping to 15C"; XC1185840 (another small train recordist, 14 °C) "Weather: 14° C,
  wind 4 kn ne, fair sky, 1029 hPa".

### Judgement calls

1. **Tier A is "nothing said", not "measured".** No train remark names a thermometer; one names a measuring
   height ("temp. op 1,50m"). One val remark names a device ("Temperature taken with Garmin Tempe").
2. "capt" in the largest train recordist's file names (742) is taken to mean a captured animal. The data don't
   define the tag. It marks a different condition: that recordist's tagged labels are 1.9 °C cooler than the
   untagged ones for the same species (range over 64 species −2.9 to −0.9). It is placed in B, not excluded.
3. **"z." taken as "zonder"** (2nd-largest, 16 recordings), supported by the paired "m.lamp" (met). If wrong, 16 move B
   to C.
4. **Lamp just switched off** ("lamp net uit", "lamp 5 min. uit"; 2) and **"na opwarmen"** (after warming; 11)
   are kept in C.
5. The 2nd-largest's lamp recordings carry a decimal temperature in the remark that equals the field (for example
   "na opwarmen onder lamp, 12cm, 26,7°C"), so the air in the box was probably measured. They are in C because
   a lamp heats the body above the air, not because the air value is wrong. The 3rd-largest's bulb labels are whole or
   half degrees in a 21 to 33 °C band, which also looks like a measured room value.
6. **The 3rd-largest's "bulb but sitting remote from it" (2)** is B.
7. **Stated sun is a signal, not a tier** (train 179: 3rd-largest "light: sunshine" 112, largest "in the sun" 34,
   2nd-largest "zon" 33; val 36, one val recordist 33). A free insect in sun is the normal field condition for every
   recordist who wrote nothing; flagging only those who wrote it would penalise the careful ones. Sun is C only
   together with held or "capt" (9, all the largest train recordist's).
8. **Bounds and drift as D** (">25°C" twice, ">30°C", "T=20 dropping to 15C"): the field holds an end point.
   "27,5->28°C" (0.5 °C drift) stays A.
9. **The weather-report line (1)** could be a hand-held meter; it is D because it reads like a copied report.
10. **"reared" as B** ("collected as nymphs", "last instar"; 44, 5th-largest 42): the animal was raised, the place
    and date may be the collection's.
11. Rules match the phrasings seen in four languages. An unseen phrasing falls to A.

### Other signals (train unless stated; per recordist in `recordist_signals_train.csv` and `_val.csv`)

| Signal | Rule | Count |
|---|---|---|
| Whole degree | label equals its rounding | 84.3% (val 93.2%); largest and 4th-largest 100%, 3rd-largest 81%, 5th-largest 69%, 2nd-largest 60% |
| Multiple of 5 | label mod 5 is 0 | 24.6% (val 25.6%); 29.2% of whole-degree labels against 20% if even; 2nd-largest 33%, 4th-largest 30%, largest 20%, 5th-largest 11% |
| One value over a session | recordist plus date with 3 or more recordings, a single label | 296 of 854 sessions (1,378 recordings, 18% of train); val 28 of 71 (203 recordings) |
| The same, sessions spanning 3 h or more | clock times 3 h apart or more | 35 of 355 sessions (217 recordings: 2nd-largest 150, 4th-largest 36, largest 18). The 3rd-largest gives no times (58 of 116 sessions hold one value) |
| Same person, place and hour, different values | `song_features.label_audit` rule | 3,115 of 9,602 pairs differ; 1,116 by 2 °C or more; 178 by 5 °C or more (128 recordings; 2nd-largest 131 pairs, 4th-largest 24, largest 17). Val: 98 of 488 differ, 1 by 5 °C or more |
| Extreme | label under 5 or over 40 °C | 7 (2nd-largest 3 at 3.5 °C, largest 2, 4 and 42 °C, a small train recordist 3 °C); val 0. The 42 is repeated in the file name ("d42") |
| Far from other recordists | same month (shifted 6 months south of the equator), 5° latitude band and day part (08 to 20 h, night, or no time); reference needs 30 labels from 3 other recordists; far = 10 °C and 3 robust SDs from its median | 49 of the 3,010 train recordings that have a reference (15 warm, 34 cool; largest 29, 4th-largest 11, 2nd-largest 7, 5th-largest 2); val 0 of 154. The 3rd-largest has no reference (no times) |
| One value over a recordist's whole output | 5 or more recordings, one label | train none; val: one recordist (5). No train recordist with 10 or more has one value on half their recordings |
| Temperature also in the text | remark or file-name number equals the field | 4,057 of 4,061 that carry one (largest 3,128, 2nd-largest 925). Mismatches: 2nd-largest 24,4 against 24.6; three of the largest's files "ds31" against 32 |

No outside weather data was used. The far rule has a reference for 40% of train because 26 recordists cannot
fill most cells with three others.

### Does a tier matter?

**Val side** (v3_s0, with T0 as the second seed): nothing reaches a finding. Val holds 9 non-A recordings, so the
tiers themselves can't be evaluated there.

| Contrast (recordist-balanced \|error\|, °C) | n | v3_s0 | T0 | B1 | Label |
|---|---|---|---|---|---|
| multiple of 5 minus other labels | 203 / 591 | −0.70 [−1.77, +0.36] | −0.57 [−1.75, +0.56] | −0.51 [−1.62, +0.62] | description |
| the same, inside recordists holding both (13) | | −0.84 [−2.47, +0.58] | −0.20 [−1.55, +1.18] | −0.29 | description |
| whole degree minus half or decimal | 740 / 54 | +0.05 [−1.81, +1.61] | +0.32 [−0.72, +1.44] | +0.60 | description |
| one-value session minus varied session | 203 / 430 | +0.89 [−0.84, +3.02] | +1.00 [−1.38, +4.08] | +1.39 [−0.64, +3.81] | description |
| sun stated minus not | 36 / 758 | −0.35 [−1.25, +0.48] | −0.59 [−1.68, +0.53] | −0.88 | description |
| tier B or D minus A | 9 / 785 | −0.48 [−1.86, +1.01] | +0.20 [−1.68, +3.14] | −0.85 | description |

B1 moves the same way as v3_s0 in every row, so the differences follow which recordings sit in each class, not
how the network treats them. Without Poveda no range excludes zero either.

**Train side:** label minus the species' train mean computed without the recording's own recordist (needs 3
recordings from others; 6,727 of 7,594 have one):

| Group | n | Mean | Median | SD | Mean of species means [range over species] |
|---|---|---|---|---|---|
| Tier A | 5,609 | +0.18 | +0.31 | 5.77 | +0.34 [−0.06, +0.75] |
| Tier B | 696 | −3.03 | −2.54 | 5.90 | −2.31 [−3.23, −1.36] |
| of which "capt" tag | 549 | −3.95 | −3.75 | 5.94 | −3.98 [−5.05, −2.96] |
| of which cage words | 127 | +0.41 | +0.53 | 4.36 | +0.54 [−0.78, +1.98] |
| Tier C | 373 | −1.05 | −1.68 | 2.55 | −0.14 [−1.09, +0.75] |
| Tier D | 49 | −2.50 | −1.51 | 4.34 | −1.70 [−3.29, −0.11] |
| Sun stated | 164 | −2.17 | −2.88 | 4.45 | −2.18 [−3.30, −1.10] |

Inside one recordist, per species holding both kinds (flagged minus the recordist's own unflagged labels):

| Contrast | Species | Label difference, °C [range over species] |
|---|---|---|
| 3rd-largest: bulb minus no bulb | 5 | +1.12 [−0.14, +2.48] |
| 2nd-largest: lamp or warmed minus other | 7 | −0.57 [−3.76, +2.72] |
| 4th-largest: "unknown" minus other | 11 | −2.89 [−5.90, −0.41] |
| 5th-largest: cage words minus other | 10 | +0.31 [−2.12, +2.19] |
| largest: "capt" minus other | 64 | −1.88 [−2.87, −0.90] |

Interpretation:

- **Direction for tier C.** A bulb-heated insect is warmer than the air around it. If the label is the air, it
  is too low for the temperature the song reflects, and a network fitted to it learns to answer too low for
  that song. The label residual can't show this, because it compares labels with labels. What it shows is that
  bulb labels sit in a narrow warm-room band (SD 2.55 against 5.77) with no consistent offset from other
  recordists' labels for the same species.
- A song-side check was tried: per species, the stored pulse rate (`song_features` "fast") regressed on the label
  using other recordists' A and B rows, then the residual of flagged rows. The 3rd-largest's bulb rows minus that
  recordist's own no-bulb rows: −0.04 log units [−0.14, +0.04] over 4 species, so no sign of faster song under the
  bulb. The check has little power: the reference slopes have a median of 0.005 log units per °C, and 315 of the 348
  bulb recordings are grasshoppers, for which the earlier report found no usable pulse measure. These data can't
  show whether bulb labels are shifted. The same check gives +0.08 [0.00, +0.17] (10 species) for the 4th-largest's
  "unknown" rows and +0.16 [0.00, +0.41] (3 species) for the 3rd-largest's sunshine rows: both sing faster than their
  labels imply, as a too-low label would. Description only.
- **Tier D has the clearest signature**: the field holds 15, 20 or 25 only, and those values are 2.9 °C below
  the same recordist's other labels for the same species.
- Cage words alone show no shift. That supports not excluding caged recordings.

### What each exclusion rule costs (fold-1 train; per species in `exclusion_cost_by_species.csv`)

| Rule | Removed | Share | Species touched | Emptied | Fall under 10 | Lose half their recordings | Lose a quarter of their range |
|---|---|---|---|---|---|---|---|
| Drop D | 50 | 0.7% | 26 | 0 | 0 | 0 | 1 |
| Drop C | 396 | 5.2% | 33 | 1 | 2 | 4 | 3 |
| Drop C and D | 446 | 5.9% | 50 | 1 | 2 | 4 | 4 |
| Drop B, C and D | 1,362 | 17.9% | 136 | 4 | 17 | 21 | 31 |
| Drop C, D and stated sun | 616 | 8.1% | 62 | 2 | 2 | 6 | 4 |
| Drop C, D and far from others | 494 | 6.5% | 67 | 1 | 2 | 4 | 9 |
| Drop multiples of 5 | 1,869 | 24.6% | 183 | 2 | 18 | 21 | 33 |
| Drop one-value sessions over 3 h | 217 | 2.9% | 58 | 0 | 2 | 2 | 2 |
| Earlier lamp, cage, unknown words | 527 | 6.9% | 67 | 1 | 5 | 6 | 6 |

- **Drop D is nearly free**: no species loses more than 4 recordings.
- **Drop C falls on three grasshoppers**: Chorthippus mollis 169 to 51, C. brunneus 96 to 38, C. biguttulus 221
  to 117, plus C. rubratibialis 13 to 1 and Modestana ebneri 2 to 0, Bicolorana kraussi 10 to 8. Their
  temperature range barely moves (mean loss 0.33 °C over the touched species), because bulb labels sit in the
  middle of each species' range.
- **Drop B, C and D** empties 4 species and sends 17 under 10 recordings (for example Ephippiger persicarius 15
  to 0, Anonconotus baracunensis 10 to 2, Leptophyes albovittata 21 to 5).
- Down-weighting instead of dropping (for example C at half weight, D at zero) removes 3.3% of train weight and
  empties nothing.

## Part 2: within-species temperature-balanced sampling

Scheme simulated: the species keeps its current share of draws (recording-uniform); inside a species a 2 °C bin
([0, 2), [2, 4), ...) is drawn with probability proportional to (its recordings) to a power, then a recording
uniformly inside the bin. Power 1 is the current draw, 0.5 is "tempered", 0 is "balanced". A pass is 13,352 draws
over 7,594 recordings (1.8 per recording). Per species: `species_sampling_train.csv` (histogram, range, modal
share, bins held by one recordist or session, effective size and largest ratio per scheme).

**Train histograms.** Median range 15 °C and 6 occupied bins per species. The modal bin holds 39% of a species'
recordings on average (31% weighted by recordings). 18 species (101 recordings) have fewer than 3 occupied bins,
where balancing does nothing; 36 species have fewer than 10 recordings. Of the 1,390 species-bin cells, 894
(64%) hold a single recordist, 525 (38%) a single session and 317 (23%) a single recording; the top recordist
holds 90% of an average bin and the top session 72%. Between-recordist differences carry 20% of the label
variance inside species.

| | Uniform (current) | Tempered (0.5) | Balanced (0) |
|---|---|---|---|
| Effective sample size, all train | 7,594 | 6,411 (84%) | 3,367 (44%) |
| Effective size over n, median species | 1.00 | 0.89 | 0.61 |
| Species under half their effective size | 0 | 0 | 58 |
| Largest draw ratio for one recording | 1.0 | 5.4 | 22.1 |
| Expected draws of that recording per pass | 1.8 | 9.5 | 38.9 |
| Recordings drawn 5 times as often or more | 0 | 3 | 116 |
| Recordings drawn under half as often | 0 | 0 | 2,207 |
| Draw share on bins of one recording | 4.2% | 8.8% | 17.2% |
| Draw share on bins of one session | 12.8% | 19.0% | 29.0% |
| Draw share on bins of one recordist | 38.1% | 45.2% | 55.3% |
| Draw share on tier C / on far-from-others labels | 5.2% / 0.7% | 4.5% / 0.9% | 3.4% / 1.2% |
| Pooled train temperature: mean, SD | 23.4, 5.65 | 23.3, 6.21 | 23.3, 6.94 |
| Pooled share under 14 °C / 30 °C or over | 4.5% / 13.6% | 6.1% / 15.9% | 8.5% / 19.4% |
| Mean distance from the species' train median | 3.44 °C | 4.20 °C | 5.17 °C |

The largest ratios are the big grasshoppers and katydids with a lone recording in an end bin: Chorthippus
biguttulus (221 recordings, 10 bins, 22.1), C. mollis (18.8), Phaneroptera nana (17.2).

**Where the val errors are** (description; v3_s0, recordist-balanced; T0 agrees in sign in every row). The bin a
val recording falls in, by how the balanced draw would change that bin's weight for its species:

| Val recording's bin | n | Recordists | v3_s0 error | B1 error | v3_s0 − B1 | Share of the distance to the train median left uncovered |
|---|---|---|---|---|---|---|
| drawn less often (factor under 1) | 391 | 43 | 2.11 | 1.98 | +0.12 [−0.32, +0.53] | 0.43 |
| factor 1 to 2 | 159 | 26 | 3.49 | 4.20 | −0.71 [−1.80, +0.45] | 0.46 |
| factor 2 or more | 129 | 20 | 3.87 | 5.35 | −1.48 [−2.39, −0.45] | 0.61 [0.46, 0.76] |
| no train recording of the species in the bin | 115 | 9 | 6.90 | 8.50 | −1.61 [−2.85, −0.12] | 0.59 [0.50, 1.06] |

- The contrast "factor 2 or more, or empty, minus drawn less" in v3_s0 − B1 is −1.63 [−2.57, −0.59], the same sign
  without Poveda and for T0. It meets the three-part rule, but it is the construction effect already recorded in
  `experiments/per_species/temperature` (outside minus inside −2.38, of which −1.72 appears for predictions shuffled
  inside species, excess −0.67 [−1.53, +0.19]): B1's error grows with distance from the median, so any spread
  prediction gains there. It is not evidence that the network follows temperature in sparse bins.
- In the bins balancing would up-weight, the network still leaves about 60% of the distance to the species'
  train median uncovered (B1 leaves 100%). The overall within-species slope is 0.23.
- Within-species slope by how even the species' train histogram already is (tertiles of balanced effective size
  over n): uneven 0.23, middle 0.26, even 0.13; even minus uneven −0.10 [−0.44, +0.31], sign flips without
  Poveda. Description: species whose training temperatures are already even are not read with a steeper slope.

**What a balanced-sampling run could and could not change.**

- Could: the pull toward the species median in the 129 val recordings (16%) whose bins would be drawn at least
  twice as often, where v3_s0's error is 3.87 °C against 2.11 °C in the dense bins. A 1 °C gain there with no
  loss elsewhere moves the pooled error by about 0.16 °C, the same size as the gap between the two seeds of the
  current recipe (3.06 and 3.26 °C).
- Could not: the 115 val recordings (14%) in bins with no train recording of their species; the 18 species with
  fewer than 3 bins; label noise (rounding, one value per session), which balancing weights up when it sits in
  the tails.
- Risks. Full balancing halves the effective sample (44%), shows single recordings up to 39 times per pass, and
  moves the share of draws from single-recordist bins from 38% to 55%, so "temperature inside a species" becomes
  easier to learn as "which recordist or session". It also draws 2,207 recordings under half as often, and those
  are the dense middle bins where 49% of val sits and the network is already level with B1. The tempered draw
  keeps 84% of the effective sample and caps one recording at 5.4 times.
- A single run at one seed cannot separate an effect of this size from the seed gap. The readable outcome is
  the within-species slope and the error in the up-weighted bins, paired against the same seed.

## Part 3: T4 with the true species

Screening: T4 with the true species fed in was 0.24 °C better than T0 with the true species (recordist-balanced,
range −0.63 to +0.15). The same rows, per recording:

| True species fed in | Recordist-balanced | Pooled | Species-balanced | Within-species slope |
|---|---|---|---|---|
| v3_s0 (seed 0) | 3.18 | 3.22 | 3.48 | 0.245 |
| T0 (seed 1) | 3.46 | 3.31 | 3.59 | 0.239 |
| T4 (seed 1) | 3.22 | 3.45 | 3.71 | 0.258 |
| T4 − T0 | −0.24 [−0.65, +0.14] | +0.14 [−0.36, +0.30] | +0.12 [−0.30, +0.26] | +0.019 [−0.03, +0.13] |
| T4 − v3_s0 | +0.04 [−0.35, +0.40] | +0.23 [−0.06, +0.32] | +0.24 [−0.20, +0.42] | +0.013 [−0.04, +0.08] |
| T4 − T0, without Poveda | −0.25 [−0.67, +0.13] | −0.16 [−0.42, +0.10] | −0.02 [−0.37, +0.13] | +0.066 [−0.04, +0.17] |
| T0 − v3_s0 | +0.29 [+0.02, +0.58] | +0.10 [−0.04, +0.47] | +0.12 [+0.01, +0.34] | −0.005 |

**Label: description, on every measure.** No range excludes zero; the recordist-balanced gain has the opposite
sign pooled and species-balanced; against the seed-0 network it is +0.04.

- **It is a weighting effect.** 29 recordists favour T4 and 30 favour T0 (sign test p = 1.0). The 46 recordists
  with fewer than 5 recordings average −0.34 and carry 109% of the balanced difference; the 13 with 5 or more
  average +0.10. The five largest gains are recordists with 1 to 3 recordings (142% of the difference).
  Poveda alone (443 recordings) is +0.37, T4 worse. Leaving any one recordist out keeps the balanced difference
  between −0.29 and −0.15. Table: `t4_by_recordist.csv`.
- **Much of it comes from T0 doing poorly with the true species.** T0 with the true species is 0.29 °C worse than v3_s0 with the
  true species [+0.02, +0.58], the same recipe at another seed. T4's 3.22 equals v3_s0's 3.18.
- **Spread:** not concentrated in a few species, and not a species-level gain. 50 species favour T4, 41 favour T0; summed
  over recordings T4 is worse (+108 °C in total: gains −212, losses +321). The five largest gains are 34% of
  the gains (Polionemobius taprobanense, Pteronemobius lineolatus, Eugryllodes escalerae, Acheta hispanicus,
  Euchorthippus elegantulus). The largest losses are Svercus palmetorum, Dociostaurus jagoi, Natula averni,
  Chorthippus vagans and Gryllus campestris. Of 30 species with a range, 5 lie below zero and 5 above.
  Table: `t4_by_species.csv`.
- **Not tied to naming.** The recordist-balanced difference is −0.23 where both name the species (354
  recordings), −0.30 where only T0 does (79), −0.42 where only T4 does (66) and −0.34 where neither does (295);
  every range spans zero and the pooled differences are 0.00 to +0.29.
- **Not better inside species either.** Error after removing each species' mean offset is 2.40 °C for both; T4's
  species offsets are larger (2.25 against 2.04 °C). The slope with the true species is +0.019 higher.

### Temperature error by naming confidence (top probability of the full network)

| Confidence | v3_s0: n | Named | Error | B1 error | T0: n | Named | Error | B1 error |
|---|---|---|---|---|---|---|---|---|
| under 0.3 | 211 | 18% | 4.54 | 4.64 | 224 | 22% | 4.17 | 4.55 |
| 0.3 to 0.5 | 191 | 46% | 3.01 | 3.66 | 154 | 38% | 3.75 | 3.38 |
| 0.5 to 0.7 | 125 | 64% | 3.19 | 3.31 | 141 | 65% | 3.07 | 3.50 |
| 0.7 to 0.9 | 130 | 75% | 2.87 | 3.21 | 149 | 78% | 2.44 | 2.90 |
| 0.9 or more | 137 | 96% | 2.45 | 3.49 | 126 | 94% | 3.34 | 3.76 |

Recordist-balanced. Under 0.5 minus 0.5 or more: v3_s0 +0.92 [−0.05, +1.97] (description: the range touches
zero), T0 +1.05 [+0.08, +2.17] (meets the rule with T0 first: same sign without Poveda and in v3_s0). Inside
recordists holding both: +0.46 [−0.61, +1.71] and +0.78 [−0.08, +1.69].

The gradient is not the cost of naming errors. Measured against B1 it vanishes (v3_s0 −0.07 [−0.91, +0.85], T0
+0.18 [−0.80, +1.09]): the recordings the namer is unsure about are ones whose temperature is far from their
species' mean, hard for B1 too. With the true species fed in, the error in the lowest bin falls by 0.42
[−0.45, +1.17] for v3_s0 and by 0.18 [−0.63, +1.01] for T0; in the 0.5 to 0.7 bin it rises (0.36 and 0.52).

## Caveats

- Train has 26 recordists and each tier is mostly one of them (C: 3rd-largest 88%; D: 4th-largest 88%; B:
  largest 80%). A tier effect cannot be separated from a recordist effect in these data.
- Val holds 9 non-A recordings and no lamp or "unknown" recording, so no val number can say what excluding or
  down-weighting a tier would do. Only a training run can.
- The sampling numbers are arithmetic on draw probabilities, not a training result. Bin edges at even degrees
  and a 2 °C width are choices; whole-degree labels make the histograms sensitive to them.
- T4 exists at one seed. The second-network check varies only the baseline (T0 and v3_s0).
- Per-species ranges with 2 to 4 recordists are coarse. Ranges over species treat species as exchangeable.
- The far-from-others rule and the extreme limits use no outside data and cover 40% of train.

## Files

- `results.json`: every number above.
- `recordist_signals_train.csv`, `recordist_signals_val.csv`: rounding, sessions, pairs, tiers per recordist.
- `tiers_by_species_train.csv`, `tier_rows.csv`: tiers per species, every flagged row.
- `exclusion_cost_by_species.csv`: recordings, range and recordists before and after each rule, per species.
- `species_sampling_train.csv`: histogram and sampling numbers per species.
- `t4_by_species.csv`, `t4_by_recordist.csv`: the T4 comparison.
- `logs/predict.log`, `logs/read.log`.
- Per-recording val rows: `data/.cache/analysis/temp_labels/val_rows.npz`, `tm_T0_val.npz`, `tm_T4_val.npz`
  (git-ignored).
