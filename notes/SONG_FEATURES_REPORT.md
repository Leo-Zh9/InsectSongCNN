# What in the song carries temperature?

A follow-up to the warming-twin result. Instead of training another network, this measures 25 song features by
hand, tries species reference templates and multi-feature regression with the true species given, checks where
the labels come from, and asks which features and species actually carry temperature. CPU only, on the existing
cache.

**Short answer:** almost all of the signal these measures find is in pulse rate, and mostly in crickets. The other
24 measures together add under 0.1 °C.

## How it was tested

- Fold-1 **training set only** (7,594 recordings). Validation wasn't used, so nothing here was tuned on it. The test
  set stays locked.
- 5-fold cross-validation with whole recordists (and leak groups) held out. Every model is fitted only on the
  training folds; settings are picked on inner folds of the training part.
- **One caveat shapes every number:** train has only 26 recordists, and five of them hold 97% of it
  (3,137, 2,224, 791, 705 and 501 recordings; below "the largest" to "the fifth-largest" train recordist, in
  that order). The cross-validation is in effect
  "learn from four big recordists, predict the fifth". Errors are higher than on val (species mean 4.5 °C here vs
  3.7 °C on val) because a held-out recordist's species and places are often new.
- 25 measures per recording (median over up to 8 windows of 5 s): rhythm (pulse rate, chirp rate, the strongest
  repetition rate in four bands from 0.4 to 250 Hz), timing (pulse and chirp duration, pause, pulses per chirp,
  duty, singing share), variability (rhythm regularity, period spread, window-to-window rate spread), spectrum
  (carrier, centroid, bandwidth, second harmonic) and amplitude (where a pulse peaks, level change in a chirp).
- Code: `model/song_features.py`. Raw: `data/.cache/v3/song_eval.json`, predictions `song_cv_pred.npz`.

## 1. The other hand-made measures add little beyond pulse rate

| Model (true species given) | Mean error °C | Within-species slope |
|---|---|---|
| M0 species average | 4.54 | 0.00 |
| M1 pulse rate only (the chirp-formula baseline, B2-style) | 4.44 | 0.04 |
| M2 all 25 measures, ridge regression | 4.49 | 0.02 |
| M3 nearest same-species recordings | 4.47 | 0.05 |
| M4 reference templates, family-shared changes per °C | 4.45 | 0.04 |
| **M5 reference templates, species-specific changes per °C** | **4.37** | **0.07** |

- M5 vs species average: -0.17 °C [-0.26, -0.04]. A real but small gain.
- M5 vs pulse rate only: -0.07 °C [-0.17, +0.03]. **A tie.** The 24 other measures together are worth
  under 0.1 °C in these models.
- Settings picked on inner folds were stable (templates: shrinkage 1,000, inflation 4, in all five folds).

## 2. Which characteristics carry temperature

Correlation with temperature inside one species recorded by one person (this removes recorder, site and
personal habits), with recordist-bootstrap ranges:

| Characteristic | r | Range |
|---|---|---|
| Pulse rate | **0.17** | 0.03 to 0.22 |
| Where a pulse peaks (rise share) | 0.11 | 0.01 to 0.19 |
| Repetition rate 10 to 50 Hz | 0.10 | 0.02 to 0.12 |
| Spectral centroid | 0.08 | 0.04 to 0.14 |
| Duty (share of time sounding) | 0.07 | 0.01 to 0.10 |
| Bandwidth | 0.07 | 0.01 to 0.13 |
| Second harmonic level | 0.06 | 0.02 to 0.12 |
| Chirp rate, pulse and chirp duration, pause, pulses per chirp, regularity, carrier | about 0 | include 0 |

Dropping a whole group from M5: rhythm costs 0.10 °C (range excludes 0), spectrum 0.05 and amplitude 0.03
(both exclude 0), timing and variability nothing. Among these 25 hand-made measures, pulse rate has the largest
correlation, and even it explains only about 3% of the within-species variation in the label. This ranks the
measures as computed here, not everything the song might hold.

The physiology says pulse and chirp duration should shrink when warm. Here they show nothing, so either they
don't track these labels or 5 s windows with one fixed threshold measure them poorly. This is the clearest
case where the measurement may be at fault, though it could apply to the others too.

## 3. Which species have enough reliable examples

87 species have at least 20 train recordings from at least 3 recordists.

- 18 gain more than 0.5 °C over their species average (M5), 2 lose more than 0.5 °C.
- The gains are crickets and a few katydids: Pteronemobius heydenii 7.4 -> 5.0, Gryllus campestris 4.9 -> 4.0,
  Gryllus bimaculatus 4.7 -> 3.4 (pulse rate alone), Uromenus rugosicollis 5.3 -> 4.1.
- Grasshoppers gain nothing from these measures.
- Gain does not grow steadily with sample size (20-40 recordings: 0.14 °C; 40-80: 0.10; 80-160: 0.44; 160+: 0.17).
  The gain follows the family (table below), not the recording count. No run varied the count for a fixed
  species, so more recordings might still help.

| Family | Species average | Best | Slope |
|---|---|---|---|
| Small crickets (Trigonidiidae) | 5.70 | 4.65 | 0.17 |
| Crickets (Gryllidae) | 4.89 | 4.38 | 0.17 |
| Mole crickets (Gryllotalpidae) | 4.04 | 3.88 | 0.13 |
| Katydids (Tettigoniidae) | 4.63 | 4.51 | 0.04 |
| Grasshoppers (Acrididae) | 3.75 | 3.73 | 0.01 |

## 4. Where the labels come from, and how reliable they are

- **Source:** xeno-canto's air-temperature field, typed in by the recordist. They are not weather-station
  values. Records whose remarks name a weather-service look-up (4,100) were already excluded. How each
  recordist measured is not recorded.
- **Rounding:** 84% are whole degrees; 25% are multiples of 5 (about 17% expected), so many are rounded.
- **Consistency:** same person, place and hour: 68% of pairs carry the identical value, mean difference 0.6 °C.
  Recordists log one value per session.
- **Labels that are not the insect's temperature (train only; none in val):**
  - 402 recordings warmed under a lamp ("60 W bulb for heat"), 350 of them from the third-largest train recordist's
    1988-89 tapes;
  - 44 with "Temperature unknown" in the remarks but a value in the field (the fourth-largest train recordist);
  - 81 recorded in cages, mostly by the fifth-largest train recordist.
- **By recordist**, correlation of pulse rate with the label inside species:

| Train recordist, by size | Recordings | Whole degrees | All families | Crickets |
|---|---|---|---|---|
| Largest | 3,137 | 100% | 0.23 | **0.63** |
| Second | 2,224 | 60% | 0.11 | 0.42 |
| Fourth | 705 | 100% | 0.27 | 0.35 |
| Third | 791 | 81% | **-0.07** | too few |
| Fifth | 501 | 69% | **-0.03** | too few |

  For two of the five big recordists, the labels show no correlation with the measured pulse rate.
- **Removing them did not help these hand-feature models.** Dropping the flagged recordings plus the third- and
  fifth-largest train recordists from fitting, then predicting each reliable recordist held out, gave the same or worse
  error. For example, M5 on the second-largest went from 4.50 to 5.24 °C. A likely reason, not separated here, is that
  losing their species coverage costs more than their noise: the drop removes two whole recordists along with the
  flagged labels, so it does not test the flagged labels on their own. The network has never been trained without them.
- **Recordist offsets are small.** For the same species at the same pulse rate, the main recordists' labels differ
  by about ±1 °C. Allowing an offset per recordist cuts the remaining error only from 3.48 to 3.39 °C. With
  species, this pulse-rate measure and a recordist offset in the model, about 3.4 °C of error is left. This
  analysis does not separate how much of that is the insect (individual, body vs air temperature), how the
  label was taken, or what this pulse-rate measure misses.

## 5. The best case found

Inside one careful recordist's crickets (the largest train recordist, 550 recordings, leave-one-out per species), pulse
rate gives **3.04 °C** mean error (median 2.3 °C) against 4.22 °C for the species average. The second- and
fourth-largest give 3.00 and 2.96. This is the closest any of the measures tested here came to 2 °C, and it was reached
only with crickets, one recordist's consistent labels, and the species known.

## What this means

- **No convincing improvement and no clear new mechanism**, so by the rule set beforehand, no training run follows.
  The multi-feature fingerprint and the reference templates tie pulse rate alone.
- Among the 25 hand-made measures tested here, in train-only cross-validation (26 recordists, five of them
  holding 97% of the recordings), the temperature signal found sits almost entirely in pulse rate, and mostly in
  crickets. A network could still find more.
- Label problems are real (lamp-heated, "unknown", caged, two recordists whose labels do not correlate with
  measured pulse rate), but dropping them did not help these hand-feature models, and fitted recordist offsets
  are small. How much of the remaining error comes from the labels is not measured: about 3.4 °C is left
  unattributed (section 4), and the effect of these labels on the network was not tested.
- Under 2 °C isn't ruled out, but it was approached only for crickets with one recordist's consistent labels.
- Open: reporting temperature only for species with a measured signal (`notes/RESEARCH_QUESTIONS.md` Q6.6),
  duration measures from full-rate audio (the envelope already has 0.5 ms steps, so step size is not the limit;
  the 5 s windows or the single threshold may be), and labels from a thermometer at the insect. BioAcoustica's
  thermometer labels were tested and rejected for the temperature network (D39); its audio trains the naming
  network xd_N1 (D40; `experiments/expand_data/`).
- These train cross-validation numbers are not directly comparable with v3's val numbers (different population,
  harder held-out recordists). v3 remains the best temperature network.
