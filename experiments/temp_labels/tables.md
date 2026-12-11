# Temperature labels: tables

Fold-1 train and val. Ranges are 95% paired recordist-bootstrap ranges (2,000 draws) unless they say "over
species". Recordists are named by train size as in [README.md](README.md).

## The earlier word rules and the remark phrasings

| Earlier rule (case-insensitive) | Train | Val | Recordists (train) | Species (train) |
|---|---|---|---|---|
| `lamp\|bulb` | 402 | 0 | 3rd-largest 350, 2nd-largest 52 | 37; Chorthippus mollis 118, C. biguttulus 105, C. brunneus 58 |
| `cage` | 81 | 7 | 5th-largest 67, 2nd-largest 14 | 24; Isophya modestior 14, Ancistrura nigrovittata 10 |
| `temperature unknown` | 44 | 0 | 4th-largest 44 | 21; at most 4 per species |

No recording carries two of the three (527 in total). Two corrections: caged recordings are in val (7, from two val
recordists, 6 and 1), and 23 of the 402 "lamp" recordings say the lamp was absent or remote (the 2nd-largest's
Dutch "z.lamp", zonder, without, 16; "geen lamp" 3; "niet onder lamp" 2; the 3rd-largest's "bulb but sitting remote
from it" 2).

Every distinct phrasing was read, with numbers masked. The 3rd-largest writes "light: 60 W bulb for heat" (348) or
"... but sitting remote from it" (2). The 2nd-largest's lamp-present phrasings (31) include "onder lamp", "in
bak+lamp", "in kooitje+lamp", "bakje m.lamp", "na opwarmen onder lamp" (after warming), "warmer door lamp", "lamp
net uit" (just off) and "lamp 5 min. uit"; lamp absent 21. The word "cage" misses the 2nd-largest's "kooitje" (29),
"bak" or "bakje" (21), "studio" (19), "lab room" (4), "huiskamer" (3) and the largest's file-name tag "capt" (742).
"Temperature unknown." (43) and "Time and temperature unknown" (1) are all the 4th-largest's, with the field at 25
(23 recordings), 20 (17) or 15 (4).

Examples: A, XC968473 (largest, 21 °C) "nocturnal song" and XC912646 (a small recordist, 17 °C) "Singing from ground
level in Clematis"; B, XC907394 (5th-largest, 25 °C) "2 males in the cage", XC751673 (2nd-largest, 20.7 °C) "1m
bakje z. lamp, avond, 30cm, 20,7°C" and XC907665 (5th-largest, 18 °C) "collected as nymph"; C, XC865758
(3rd-largest, 22 °C) "light: 60 W bulb for heat", XC752095 (2nd-largest, 26 °C) "in bak+lamp", XC751939
(2nd-largest, 18 °C) "ijsblok op kooitje" (ice block on the cage) and XC969199 (largest, 24 °C) "diurnal song in the
sun, ..._capt-..."; D, XC779460 (4th-largest, 25 °C) "Temperature unknown.", XC751467 (2nd-largest, 20 °C) "temp.
wsch. 20°C" (probably 20), XC907760 (5th-largest, 20 °C) "T=20 dropping to 15C" and XC1185840 (another small
recordist, 14 °C) "Weather: 14° C, wind 4 kn ne, fair sky, 1029 hPa". Five per tier, with remarks in full:
`tier_rows.csv`.

## Other signals

Train unless stated; per recordist in `recordist_signals_train.csv` and `recordist_signals_val.csv`.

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

No outside weather data was used here. The far rule has a reference for 40% of train because 26 recordists cannot
fill most cells with three others.

## Does a tier matter?

**Val side** (v3_s0, T0 as the second seed): nothing reaches a finding. Val holds 9 non-A recordings, so the tiers
themselves cannot be evaluated there.

| Contrast (recordist-balanced \|error\|, °C) | n | v3_s0 | T0 | B1 | Label |
|---|---|---|---|---|---|
| multiple of 5 minus other labels | 203 / 591 | −0.70 [−1.77, +0.36] | −0.57 [−1.75, +0.56] | −0.51 [−1.62, +0.62] | description |
| the same, inside recordists holding both (13) | | −0.84 [−2.47, +0.58] | −0.20 [−1.55, +1.18] | −0.29 | description |
| whole degree minus half or decimal | 740 / 54 | +0.05 [−1.81, +1.61] | +0.32 [−0.72, +1.44] | +0.60 | description |
| one-value session minus varied session | 203 / 430 | +0.89 [−0.84, +3.02] | +1.00 [−1.38, +4.08] | +1.39 [−0.64, +3.81] | description |
| sun stated minus not | 36 / 758 | −0.35 [−1.25, +0.48] | −0.59 [−1.68, +0.53] | −0.88 | description |
| tier B or D minus A | 9 / 785 | −0.48 [−1.86, +1.01] | +0.20 [−1.68, +3.14] | −0.85 | description |

B1 moves the same way as v3_s0 in every row, so the differences follow which recordings sit in each class, not how
the network treats them. Without Poveda no range excludes zero either.

**Train side:** label minus the species' train mean without the recording's own recordist (needs 3 recordings from
others; 6,727 of 7,594 have one):

| Group | n | Mean | Median | SD | Mean of species means [range over species] |
|---|---|---|---|---|---|
| Tier A | 5,609 | +0.18 | +0.31 | 5.77 | +0.34 [−0.06, +0.75] |
| Tier B | 696 | −3.03 | −2.54 | 5.90 | −2.31 [−3.23, −1.36] |
| of which "capt" tag | 549 | −3.95 | −3.75 | 5.94 | −3.98 [−5.05, −2.96] |
| of which cage words | 127 | +0.41 | +0.53 | 4.36 | +0.54 [−0.78, +1.98] |
| Tier C | 373 | −1.05 | −1.68 | 2.55 | −0.14 [−1.09, +0.75] |
| Tier D | 49 | −2.50 | −1.51 | 4.34 | −1.70 [−3.29, −0.11] |
| Sun stated | 164 | −2.17 | −2.88 | 4.45 | −2.18 [−3.30, −1.10] |

Inside one recordist, flagged minus that recordist's unflagged labels, per species holding both: 3rd-largest bulb
+1.12 [−0.14, +2.48] (5 species); 2nd-largest lamp or warmed −0.57 [−3.76, +2.72] (7); 4th-largest "unknown" −2.89
[−5.90, −0.41] (11); 5th-largest cage words +0.31 [−2.12, +2.19] (10); largest "capt" −1.88 [−2.87, −0.90] (64).

## Within-species sampling: draw arithmetic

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

The largest ratios are big grasshoppers and katydids with a lone recording in an end bin: Chorthippus biguttulus
(221 recordings, 10 bins, 22.1), C. mollis (18.8), Phaneroptera nana (17.2).

## Where the val errors are

**Where the val errors are** (description; v3_s0, recordist-balanced; T0 agrees in sign in every row), by how the
balanced draw would change the weight of the val recording's bin:

| Val recording's bin | n | Recordists | v3_s0 error | B1 error | v3_s0 − B1 | Share of the distance to the train median left uncovered |
|---|---|---|---|---|---|---|
| drawn less often (factor under 1) | 391 | 43 | 2.11 | 1.98 | +0.12 [−0.32, +0.53] | 0.43 |
| factor 1 to 2 | 159 | 26 | 3.49 | 4.20 | −0.71 [−1.80, +0.45] | 0.46 |
| factor 2 or more | 129 | 20 | 3.87 | 5.35 | −1.48 [−2.39, −0.45] | 0.61 [0.46, 0.76] |
| no train recording of the species in the bin | 115 | 9 | 6.90 | 8.50 | −1.61 [−2.85, −0.12] | 0.59 [0.50, 1.06] |

## Temperature error by naming confidence (top probability of the full network)

| Confidence | v3_s0: n | Named | Error | B1 error | T0: n | Named | Error | B1 error |
|---|---|---|---|---|---|---|---|---|
| under 0.3 | 211 | 18% | 4.54 | 4.64 | 224 | 22% | 4.17 | 4.55 |
| 0.3 to 0.5 | 191 | 46% | 3.01 | 3.66 | 154 | 38% | 3.75 | 3.38 |
| 0.5 to 0.7 | 125 | 64% | 3.19 | 3.31 | 141 | 65% | 3.07 | 3.50 |
| 0.7 to 0.9 | 130 | 75% | 2.87 | 3.21 | 149 | 78% | 2.44 | 2.90 |
| 0.9 or more | 137 | 96% | 2.45 | 3.49 | 126 | 94% | 3.34 | 3.76 |
