# Temperature labels, within-species temperature balance, and the T4 true-species comparison

**Questions.** How far to trust the recordist-typed air temperature labels? Would balancing temperature inside
each species change what the network sees? Does the newer training variant T4 beat the baseline with the true
species fed in?

**Answers.** The labels fall into four tiers, A to D, and 82.1% of train recordings carry no caveat. Full balancing
would cut the effective train size to 44%. T4 is not reliably better than the baseline with the true species
(−0.24 °C [−0.65, +0.14] against T0), so the study treats that result as description.

Description of development data (fold-1 train and val). Nothing here trains a network, selects a pass, threshold or
setting, or uses a locked test label.

## Inputs and rules

- **Population:** the scorer's fold-1 train (7,594 recordings, 203 species, 26 recordists) and val (794 recordings,
  91 species, 59 recordists). Five recordists account for 7,358 of the train recordings; name them by train size: the
  largest (3,137), 2nd-largest (2,224), 3rd-largest (791), 4th-largest (705) and 5th-largest (501).
- **Label:** xeno-canto's `airTemperatureInCelsius`, typed by the recordist. Remark text from `data/records.csv`.
- **Val predictions:** v3_s0 (seed 0, `data/.cache/analysis/temp/v3_s0_val.npz`); tm_T0 and tm_T4 (seed 1), run on
  the CPU through `per_species_temp.predict` (the scorer's path, full network and true species fed in) into
  `data/.cache/analysis/temp_labels/`. Each inference equals its run's own final pass file to 0.00002 °C.
- **Reproduced first:** the earlier label counts (402 / 81 / 44), the earlier label audit in
  `data/.cache/v3/song_eval.json` (84.3% whole degrees, 24.6% multiples of 5, 9,602 same-hour pairs, 67.6%
  identical, mean difference 0.57 °C), and `experiments/train_method/screen_T4.json` (T0 3.264, T4 3.370, T0 with
  true species 3.464, T4 with true species 3.223 °C).
- **Ranges:** 2,000 recordist draws, 95% percentile, paired; recordist = person, every Poveda name as one. Where a
  group comes from one recordist the range is over species instead, and says so.
- **Finding:** a range excluding zero, the same sign without Poveda and in a second network or seed. Everything
  else is description.

## Part 1: label reliability

### The earlier word rules, reproduced

`lamp|bulb` (402 train), `cage` (81 train, 7 val) and `temperature unknown` (44 train) reproduce; no recording
carries two of them (527 in total). Two corrections: caged recordings are in val (7, from two val recordists), and
23 of the 402 "lamp" recordings say the lamp is absent or remote. The word rules miss most held-animal phrasings,
such as the 2nd-largest's "kooitje" (29) and the largest's file-name tag "capt" (742). Rules, phrasings and
examples: [tables.md](tables.md).

### Tiers

The highest letter wins. Rules are the regular expressions `SIGNALS` in `model/temp_labels.py`.

| Tier | Meaning | Rule on the remark text | Train | Val |
|---|---|---|---|---|
| A | no caveat stated | none of the below | 6,232 (82.1%) | 785 |
| B | unusual condition, label still describes the air around the insect | held captive: `cage`, `kooi`, `bak(je)`, `cup`, `plywood box`, `studio`, `lab room`, `huiskamer`, `at home` (158 signals); the largest train recordist's file name holds `capt` (742); reared: `collected as nym`, `instar`, `moulted` (44); lamp stated absent or remote (23) | 916 (12.1%) | 8 |
| C | label does not describe what the insect experienced | heat on the animal: `bulb for heat`, `opwarmen`, `warmer door lamp`, or `lamp` not stated absent (382); cooled: `ijsblok` (5); held and in stated sun (9) | 396 (5.2%) | 0 |
| D | not a measurement | `temperature unknown` (44); bound or drift: `>25°C`, `T=20 dropping to 15C` (4); estimate: `temp. wsch.`, `approximately 22 degrees` (1 train, 1 val); weather-report line: `Weather: 14° C, wind 4 kn ...` (1) | 50 (0.7%) | 1 |

By train recordist: B is largest 733, 5th-largest 105, 2nd-largest 75, 3rd-largest 2, a small recordist 1; C is
3rd-largest 348, 2nd-largest 39, largest 9; D is 4th-largest 44, 2nd-largest 4, another small recordist 1,
5th-largest 1. Val: B is two recordists, 7 and 1; D is one, 1. Per species: `tiers_by_species_train.csv`; every
non-A row: `tier_rows.csv`.

Five examples per tier, with remark text: [tables.md](tables.md).

Choices behind the tiers:
- **Tier A:** "nothing said", not "measured". No train remark names a thermometer; one names a measuring height
  ("temp. op 1,50m"); one val remark names a device ("Temperature taken with Garmin Tempe").
- **"capt"** (742): read it as a captured animal; the data do not define the tag. That recordist's tagged labels are
  1.9 °C cooler than the untagged ones for the same species (range over 64 species −2.9 to −0.9). Place it in B.
- **"z.":** read as "zonder" (16), supported by the paired "m.lamp" (met). If wrong, 16 move from B to C.
- **Lamp just off** (2) and **"na opwarmen"** (11) go in C. The 2nd-largest's lamp remarks carry a decimal
  temperature equal to the field (for example "na opwarmen onder lamp, 12cm, 26,7°C"), so the recordist probably
  measures the box air; they are C because a lamp heats the body above the air. The 3rd-largest's bulb labels are whole or half
  degrees in a 21 to 33 °C band, also like a measured room value.
- **Sun:** a signal, not a tier (train 179: 3rd-largest "light: sunshine" 112, largest "in the sun" 34,
  2nd-largest "zon" 33; val 36, one val recordist 33). Sun is the normal field condition for recordists who write
  nothing; it is C only together with held or "capt" (9, all the largest's).
- **Bounds and drift:** D (">25°C" twice, ">30°C", "T=20 dropping to 15C"): the field holds an end point.
  "27,5->28°C" (0.5 °C drift) is A. The weather-report line (1) is D because it reads like a copied report.
- **Reared:** B ("collected as nymphs", "last instar"; 44, 5th-largest 42): place and date may be the
  collection's.
- Rules match the phrasings seen in four languages; an unseen phrasing falls to A.

### Other signals (table in [tables.md](tables.md))

84.3% of train labels are whole degrees (val 93.2%) and 24.6% multiples of 5. 296 of 854 sessions (1,378 recordings,
18% of train) hold one value across 3 or more recordings. 3,115 of 9,602 same person, place and hour pairs differ,
178 by 5 °C or more. 7 labels lie under 5 or over 40 °C. 49 of the 3,010 train recordings with a reference lie far
from other recordists' labels (val 0 of 154). The temperature typed in the text matches the field for 4,057 of
4,061. Use no outside weather data here. The far rule has a reference for 40% of train because 26 recordists
cannot fill most cells with three others.

### Does a tier matter?

**Val side** (v3_s0, T0 as the second seed): nothing reaches a finding, and val holds only 9 non-A recordings. The
largest contrasts, multiple of 5 minus other labels (−0.70 [−1.77, +0.36]) and one-value session minus varied
(+0.89 [−0.84, +3.02]), move the same way for B1, so they follow which recordings fall in each class, not how the
network treats them.

**Train side** (label minus the species' train mean without the recording's own recordist): tier A +0.18, tier B
−3.03 (the "capt" tag −3.95, cage words +0.41), tier C −1.05 with SD 2.55, tier D −2.50, sun stated −2.17 °C. Inside
one recordist, per species holding both, the 4th-largest's "unknown" labels minus that recordist's other labels are
−2.89 [−5.90, −0.41] and the largest's "capt" labels −1.88 [−2.87, −0.90]. Tables: [tables.md](tables.md).

- **Tier C.** A bulb-heated insect is warmer than the air, so an air label is too low for the song, and a network
  fitted to it answers too low. Labels compared with labels cannot show this; they show bulb labels in a narrow
  warm-room band (SD 2.55 against 5.77) with no consistent offset from other recordists' labels.
- **Song-side check.** Per species, the check regresses the stored pulse rate (`song_features` "fast") on the label using other
  recordists' A and B rows, then takes the residual of flagged rows. The 3rd-largest's bulb rows minus its no-bulb rows:
  −0.04 log units [−0.14, +0.04] over 4 species, no sign of faster song under the bulb. The check has little power:
  reference slopes have a median of 0.005 log units per °C, and 315 of the 348 bulb recordings are grasshoppers,
  with no usable pulse measure in the earlier report. The 4th-largest's "unknown" rows give +0.08 [0.00, +0.17] (10
  species) and the 3rd-largest's sunshine rows +0.16 [0.00, +0.41] (3): both sing faster than their labels imply,
  as a too-low label would. Description only.
- **Tier D:** the clearest signature, only 15, 20 or 25, and 2.9 °C below the same recordist's other labels for
  the same species.
- Cage words alone show no shift, which supports keeping caged recordings.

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

- **Drop D:** nearly free; no species loses more than 4 recordings. Training with `--exclude-ids tier_d_train_ids.txt`
  moves 194 of 203 species bases: by 0.90 °C at most for the 26 species that lose a label, and by 0.034 °C at most
  for the rest, which move only through the family mean.
- **Drop C:** falls on three grasshoppers, Chorthippus mollis 169 to 51, C. brunneus 96 to 38, C. biguttulus 221 to
  117, plus C. rubratibialis 13 to 1, Modestana ebneri 2 to 0, Bicolorana kraussi 10 to 8. Their temperature range
  barely moves (mean loss 0.33 °C over the touched species): bulb labels fall mid-range.
- **Drop B, C and D** empties 4 species and sends 17 under 10 recordings (Ephippiger persicarius 15 to 0,
  Anonconotus baracunensis 10 to 2, Leptophyes albovittata 21 to 5).
- Down-weighting instead (C at half weight, D at zero) removes 3.3% of train weight and empties nothing.

## Part 2: within-species temperature-balanced sampling

Simulated scheme: each species keeps its current share of draws (recording-uniform); inside a species, draw a 2 °C bin
([0, 2), [2, 4), ...) with probability proportional to its recordings to a power, then a recording uniformly
inside the bin. Power 1 is the current draw, 0.5 "tempered", 0 "balanced". A pass is 13,352 draws over 7,594
recordings (1.8 per recording). Per species: `species_sampling_train.csv`.

**Train histograms.** Median range 15 °C and 6 occupied bins per species. The modal bin holds 39% of a species'
recordings on average (31% weighted by recordings). 18 species (101 recordings) have fewer than 3 occupied bins,
where balancing does nothing; 36 species have fewer than 10 recordings. Of 1,390 species-bin cells, 894 (64%) hold a
single recordist, 525 (38%) a single session and 317 (23%) a single recording; the top recordist accounts for 90% of an
average bin and the top session for 72%. Between-recordist differences carry 20% of the label variance inside species.

Effective sample size, all train: 7,594 uniform, 6,411 (84%) tempered, 3,367 (44%) balanced. Under the balanced
draw the largest draw ratio for one recording is 22.1 (38.9 draws per pass), 116 recordings come up 5 times as
often or more, 2,207 under half as often, and the draw share on bins of one recordist rises from 38.1% to 55.3%.
Full comparison of the three schemes: [tables.md](tables.md).

**Where the val errors are** (description; table in [tables.md](tables.md)). Val recordings whose bin the balanced
draw would weight at least twice as heavily (129, 20 recordists) have v3_s0 error 3.87 °C against 5.35 for B1;
those in bins with no train recording of their species (115) 6.90 against 8.50; those drawn less often (391) 2.11
against 1.98.
- "Factor 2 or more, or empty, minus drawn less" in v3_s0 − B1 is −1.63 [−2.57, −0.59], the same sign without Poveda
  and for T0. It meets the rule, but it is the construction effect already recorded in
  `experiments/per_species/temperature` (outside minus inside −2.38, of which −1.72 appears for predictions shuffled
  inside species, excess −0.67 [−1.53, +0.19]): B1's error grows with distance from the median, so any spread
  prediction gains there. It is not evidence that the network follows temperature in sparse bins.
- In the bins balancing would up-weight, the network still leaves about 60% of the distance to the species' median
  uncovered (B1 leaves 100%). The overall within-species slope is 0.23.
- By how even the species' train histogram already is (tertiles of balanced effective size over n) the
  within-species slope is 0.23 uneven, 0.26 middle, 0.13 even; even minus uneven −0.10 [−0.44, +0.31], sign flips
  without Poveda. Description.

**Effect of a balanced run.** A balanced run acts on the pull toward the species median in the 129 val recordings (16%) whose bins
the balanced draw would pick at least twice as often, where v3_s0's error is 3.87 °C against 2.11 in dense bins. A 1 °C gain there
with no loss elsewhere moves the pooled error about 0.16 °C, the size of the gap between the current recipe's two
seeds (3.06 and 3.26 °C). It cannot reach the 115 val recordings (14%) in bins with no train recording of their
species, the 18 species with fewer than 3 bins, or label noise (rounding, one value per session), which balancing
weights up in the tails. Full balancing halves the effective sample, shows single recordings up to 39 times per
pass, and moves the draw share on single-recordist bins from 38% to 55%, so "temperature inside a species" becomes
easier to learn as "which recordist or session". It also draws 2,207 recordings under half as often: the dense
middle bins where 49% of val lies and the network is already level with B1. The tempered draw keeps 84% of the
effective sample and caps one recording at 5.4 times. A single run at one seed cannot separate an effect this size
from the seed gap; the readable outcome is the within-species slope and the error in up-weighted bins, paired at
the same seed.

## Part 3: T4 with the true species

The screen has T4 with the true species 0.24 °C better than T0 with the true species (recordist-balanced, range
−0.63 to +0.15). The same rows, per recording:

| True species fed in | Recordist-balanced | Pooled | Species-balanced | Within-species slope |
|---|---|---|---|---|
| v3_s0 (seed 0) | 3.18 | 3.22 | 3.48 | 0.245 |
| T0 (seed 1) | 3.46 | 3.31 | 3.59 | 0.239 |
| T4 (seed 1) | 3.22 | 3.45 | 3.71 | 0.258 |
| T4 − T0 | −0.24 [−0.65, +0.14] | +0.14 [−0.36, +0.30] | +0.12 [−0.30, +0.26] | +0.019 [−0.03, +0.13] |
| T4 − v3_s0 | +0.04 [−0.35, +0.40] | +0.23 [−0.06, +0.32] | +0.24 [−0.20, +0.42] | +0.013 [−0.04, +0.08] |
| T4 − T0, without Poveda | −0.25 [−0.67, +0.13] | −0.16 [−0.42, +0.10] | −0.02 [−0.37, +0.13] | +0.066 [−0.04, +0.17] |
| T0 − v3_s0 | +0.29 [+0.02, +0.58] | +0.10 [−0.04, +0.47] | +0.12 [+0.01, +0.34] | −0.005 |

**Label:** description on every measure. No range excludes zero; the recordist-balanced gain has the opposite sign pooled
and species-balanced; against the seed-0 network it is +0.04.

- **Weighting effect.** 29 recordists favour T4 and 30 T0 (sign test p = 1.0). The 46 recordists with fewer than 5
  recordings average −0.34 and carry 109% of the balanced difference; the 13 with 5 or more average +0.10. The five
  largest gains are recordists with 1 to 3 recordings (142%). Poveda alone (443 recordings) is +0.37, T4 worse.
  Leaving out any one recordist keeps the difference between −0.29 and −0.15 (`t4_by_recordist.csv`).
- **T0.** Much of it is T0 doing poorly: T0 with the true species is 0.29 °C worse than v3_s0 with it [+0.02, +0.58],
  the same recipe at another seed; T4's 3.22 equals v3_s0's 3.18.
- **Species.** Not a species-level gain: 50 species favour T4, 41 T0; summed over recordings T4 is worse (+108 °C: gains
  −212, losses +321). The five largest gains are 34% of the gains (Polionemobius taprobanense, Pteronemobius
  lineolatus, Eugryllodes escalerae, Acheta hispanicus, Euchorthippus elegantulus); the largest losses are Svercus
  palmetorum, Dociostaurus jagoi, Natula averni, Chorthippus vagans and Gryllus campestris. Of 30 species with a
  range, 5 lie below zero and 5 above (`t4_by_species.csv`).
- **Naming.** Not tied to naming: the recordist-balanced difference is −0.23 where both name the species (354 recordings),
  −0.30 where only T0 does (79), −0.42 where only T4 does (66) and −0.34 where neither does (295); every range
  spans zero and the pooled differences are 0.00 to +0.29.
- **Inside species.** Not better: error after removing each species' mean offset is 2.40 °C for both; T4's species
  offsets are larger (2.25 against 2.04 °C).

### Temperature error by naming confidence (top probability of the full network; table in [tables.md](tables.md))

Recordist-balanced, under 0.5 minus 0.5 or more: v3_s0 +0.92 [−0.05, +1.97] (description), T0 +1.05 [+0.08, +2.17]
(meets the rule with T0 first: same sign without Poveda and in v3_s0). Inside recordists holding both: +0.46 [−0.61,
+1.71] and +0.78 [−0.08, +1.69]. The gradient is not the cost of naming errors: against B1 it vanishes (v3_s0 −0.07
[−0.91, +0.85], T0 +0.18 [−0.80, +1.09]), because recordings the namer is unsure about have temperatures far from
their species' mean, hard for B1 too. With the true species the error in the lowest bin falls by 0.42 [−0.45,
+1.17] for v3_s0 and 0.18 [−0.63, +1.01] for T0; in the 0.5 to 0.7 bin it rises (0.36 and 0.52).

## What it means and its limits

- Dropping tier D is nearly free and removes labels that are not measurements; dropping C empties one species and
  thins three grasshoppers; dropping B as well costs 17.9% of train. No val number can say what excluding or
  down-weighting a tier would do: val holds 9 non-A recordings and no lamp or "unknown" recording. Only a training
  run can.
- Train has 26 recordists and each tier is mostly one of them (C: 3rd-largest 88%; D: 4th-largest 88%; B: largest
  80%), so nothing separates a tier effect from a recordist effect.
- The sampling numbers are arithmetic on draw probabilities, not a training result. Bin edges at even degrees and a
  2 °C width are choices; whole-degree labels make the histograms sensitive to them.
- T4 exists at one seed; the second-network check varies only the baseline (T0 and v3_s0).
- Per-species ranges with 2 to 4 recordists are coarse, and ranges over species treat species as exchangeable. The
  far-from-others rule and the extreme limits use no outside data and cover 40% of train.

## Files

Code: `model/temp_labels.py` (`predict`, then `read`); tests: `tests/test_temp_labels.py`.

- `results.json`: every number above.
- `recordist_signals_train.csv`, `recordist_signals_val.csv`: rounding, sessions, pairs, tiers per recordist.
- `tiers_by_species_train.csv`, `tier_rows.csv`: tiers per species, every flagged row.
- `exclusion_cost_by_species.csv`: recordings, range and recordists before and after each rule, per species.
- `species_sampling_train.csv`: histogram, range, modal share, bins held by one recordist or session, effective size
  and largest ratio per scheme, per species.
- `t4_by_species.csv`, `t4_by_recordist.csv`: the T4 comparison.
- `logs/predict.log`, `logs/read.log`.
- Per-recording val rows: `data/.cache/analysis/temp_labels/val_rows.npz`, `tm_T0_val.npz`, `tm_T4_val.npz`
  (git-ignored).
