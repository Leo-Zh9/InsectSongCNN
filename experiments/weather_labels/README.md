# Weather-station temperatures against typed thermometer labels

**Question.** How well do recordist-typed air temperatures agree with the nearest weather station at the hour of
the recording, and can station values label recordings that carry no typed temperature?

**Answer.** Station and typed label differ by MAE 3.64 °C (r 0.70) on 5,422 fold-1 recordings with a clock time.
On fold-1 val the station value alone (W) scores 2.67 °C recordist-balanced against v3_s0's 3.00 on the same 218
recordings, a description (range includes zero). A blend of station and species mean (Wblend) scores 2.35, -0.65
(-1.21 to -0.11) against v3_s0. It reads place and hour, not the song, and DECISIONS N4 records it as a
reference line on that subset. The same station read builds the labels of training arm xd_TW (R15). On two fresh
seed pairs the labels cut the error by 0.28 °C, and the two station-label networks form the temperature network
TW23 (R20). A set of 2,517 station rows, lossy iNaturalist files included, reads 0.14 °C behind the 647-row network
at the same seed and stops there (R22).

Development data only (fold-1 train and val). Train no network; read no locked test row and no ECO-test row.

## Source

Meteostat hourly station dumps, `https://data.meteostat.net/hourly/{year}/{station}.csv.gz`, and its station list
`https://bulk.meteostat.net/v2/stations/full.json.gz`. No account or key. The hosts' robots.txt has no Disallow line
(D41). The data are CC BY 4.0: Source: Meteostat and its data providers (NOAA ISD and GHCN-Hourly, Deutscher
Wetterdienst, METAR and SYNOP). Requests carry a station id and a year only, one at a time, at least 1.1 s apart, with
the user agent "Mozilla/5.0". Not used: Open-Meteo, whose API hosts (`archive-api.`, `api.`,
`historical-forecast-api.open-meteo.com`) answer `User-agent: * / Disallow: /`, and NASA POWER, which disallows
`/api/` and names one AI crawler user agent.

Values are 2 m air temperature at the station, not a reanalysis grid. A dump mixes sources per hour; only station
observations count (`isd_lite`, `dwd_hourly`, `dwd_poi`, `metar`, `ghcnh`, `eccc_hourly`, `gsa_hourly`,
`gsa_synop`). Skip model values (`dwd_mosmix` and `metno_forecast` forecasts, `reanalysis` and `era5`, ERA5-Land) and pass
to the next station, up to three. An earlier version counted `metno_forecast` and `reanalysis` as
observations; there 734 train rows carry a model value, MAE 4.09 against the typed label. All numbers below come
after the fix.

## Method

- **Population:** the scorer's fold-1 train (7,594) and val (794), with tiers, rounding classes and signals from
  `model/temp_labels.py`. Recordist = person, every Poveda name as one.
- **Station:** the nearest within 100 km whose hourly inventory covers the date and has an observed value at the
  hour.
- **Time:** xeno-canto clock times are local; convert them to UTC with the station's IANA zone and interpolate the
  value between the two whole UTC hours. Reading them as UTC gives MAE 3.88 against 3.64, which supports
  the local reading. A recording with a date and no time gets the mean of its local day's 24 hours (at least 18
  present).
- **Within species:** typed and station values centred on their species mean (or species and recordist mean);
  least-squares slope both ways, and the correlation.
- **Predictors on val:** W, the station value; Wcal = a + b W; Wblend = a + b W + c times the species mean.
  Coefficients fit on train typed labels only. Wblend uses a leave-own-recordist-out species mean on train (three
  or more other labels) and B1 on val. Ranges: 95% paired recordist bootstrap, 2,000 draws.

## Coverage

Recordings with a date, time and coordinates: train 5,801 of 7,594 (1,438 more with a date and no time), val 342 of
794 (437). The largest val recordist (Poveda, 443 recordings) gives a time on 6, so val with a time is nearly val
without Poveda. Counts for the other sources (ECOSoundSet train 3,228, iNaturalist train 4,454 and dev 452,
BioAcoustica 981, xeno-canto subset 1,634) and their recordist units are in `results.json` (`step1_counts`).

Matched to an observed station hour: train 5,204 of 5,801 (median distance 31 km, 1,102 day-mean matches), val 218
of 342 (8 km; 199 day-mean matches, all from the largest val recordist).

## Typed label against the station

Recordings with a clock time:

| Population | Recordings | Recordists | Mean difference (W minus typed) | MAE | Recordist-balanced MAE | r | Within-species slope, typed on W | W on typed | Within-species r |
|---|---|---|---|---|---|---|---|---|---|
| train | 5,204 | 18 | +0.40 | 3.69 | 3.33 | 0.70 | 0.58 | 0.72 | 0.65 |
| val | 218 | 43 | +0.43 | 2.43 | 2.67 | 0.69 | 0.64 | 0.69 | 0.67 |
| val without Poveda | 212 | 42 | +0.46 | 2.40 | 2.65 | 0.70 | 0.64 | 0.69 | 0.67 |
| train and val | 5,422 | 61 | +0.40 | 3.64 | 2.86 | 0.70 | 0.58 | 0.72 | 0.65 |
| station within 25 km | 2,329 | 44 | -0.20 | 2.93 | 2.46 | 0.77 | 0.73 | 0.79 | 0.76 |

Inside species and recordist cells the slope of typed on W is 0.63 and r 0.68. The day mean is a poor stand-in when
the time is missing: train rows without a time read -5.1 °C, MAE 6.3, r 0.28 (mostly the 3rd-largest train
recordist's lamp-heated room and the 2nd-largest's indoor work); the largest val recordist's 199 rows +0.5, MAE 3.57,
r 0.42.

Per recordist (10 or more matched; [tables.md](tables.md)), train MAE runs from 1.92 to 5.23 °C. Two val recordists
sit within 0.5 °C of the station on 64% and 57% of their labels, against 3% to 22% elsewhere: values that read like
a weather service or a thermometer that agrees with one.

By label class ([tables.md](tables.md)):
- Multiples of 5 agree worst of the rounding classes (MAE 4.20, against 3.52 whole degrees, 3.34 half degrees and
  2.90 decimals), as rounding or guessing would.
- Tier D (15, 20 or 25 with "temperature unknown") sits 6.6 °C below the station (MAE 7.25), in line with
  `experiments/temp_labels`' reading that these labels are not measurements.
- Held animals ("capt" tag) agree worse than tier A (MAE 4.54 against 3.46).
- Tier C is nearly absent (10) because the lamp recordings carry no time; the one weather-report remark has none.
- The share of labels within 0.5 °C of the station flags possible copying better than remark text does.

## The station as a predictor on fold-1 val

Recordist-balanced MAE, °C, every column on the same recordings:

| Val population | Recordings, recordists | W | Wcal | Wblend | v3_s0 | B1 species mean | B2 formula |
|---|---|---|---|---|---|---|---|
| with a time and a station hour | 218, 43 | 2.67 (2.10 to 3.25) | 2.43 | 2.35 (1.80 to 2.98) | 3.00 (2.35 to 3.78) | 3.73 | 3.47 |
| the same, without Poveda | 212, 42 | 2.65 | 2.41 | 2.32 | 2.97 | 3.75 | 3.47 |
| any station value (day mean for the largest val recordist) | 417, 43 | 2.67 | 2.43 | 2.35 | 2.98 | 3.75 | 3.46 |
| all of val, reference | 794, 59 | | | | 3.06 | 3.41 | 3.48 |

Train fits: Wcal typed = 8.27 + 0.627 W; Wblend typed = 3.97 + 0.600 W + 0.211 times the species mean (4,486 train
rows).

| Paired difference | Val with a time | Without Poveda | Without the two recordists within 0.5 °C |
|---|---|---|---|
| W minus v3_s0 | -0.33 (-1.11 to +0.42) | -0.32 (-1.10 to +0.46) | -0.30 (-1.07 to +0.49) |
| Wblend minus v3_s0 | -0.65 (-1.21 to -0.11) | -0.64 (-1.21 to -0.11) | -0.72 (-1.28 to -0.20) |
| W minus B1 | -1.06 (-2.04 to -0.14) | -1.10 (-2.04 to -0.15) | -0.93 (-1.90 to +0.01) |

- W beats v3_s0 on 22 of the 43 recordists. On the largest val recordist's 199 day-mean rows W does worse (MAE 3.57
  against 3.34).
- v3_s0 scores 3.00 on the 218 matched rows and 3.29 on the 576 unmatched ones, so the matched rows are not the easier
  ones for it.
- Within species on the matched rows, the slope of prediction on typed is 0.21 for v3_s0 (r 0.27) and 0.69 for W
  (r 0.67); inside species and recordist cells -0.03 and 0.83.

**Reading (E3).** W against v3_s0 is description: the range includes zero. Wblend against v3_s0 excludes zero with
the same sign without Poveda, but has no second seed or population and covers 43 of 59 val recordists.

## R15 labels (`build_wx.py`, `r15_labels.json`)

Label = station value minus 0.40 °C, no slope. The 0.40 is the train mean difference in `results.json`, rounded to
2 decimals; `build_wx.py` stops if the two disagree. Candidates are the rows the temperature trainer draws from an
extra cache (part `train` and lossless, `model.finetune_eco.train_recordings`). Label a candidate only if:
- its unit is not a fold-1 train recordist, since the trainer would draw it as that recordist
  (`model.finetune_eco.link_units`) and add no recordist; checked with `finetune_eco.unit_key` on every fold-1 train
  person, each Poveda name as one (`train_flagship.recordist`);
- the station is within 50 km and the hour is an observation;
- the label is within 0 to 50 °C;
- iNaturalist times carry their own UTC offset (leave out rows without one); xeno-canto subset times are local,
  converted with the station's zone;
- iNaturalist does not obscure the location and the observation is not captive; xeno-canto subset rows are tier A.

The caches `data/.cache/expand/inat/wx` and `data/.cache/expand/xc/wx` link `index.csv`, `meta.json`, `spec.npy` and
`env.npy` to the `v3` cache beside them, with a `records.csv` equal to `v3`'s except `temperature_c`: the label on
labelled rows, blank elsewhere.

| Cache | Train lossless candidates (units) | Labelled (units, species) | Median station distance | Left out (first failing rule) |
|---|---|---|---|---|
| inat | 916 (279) | 539 (194, 61) | 14 km | no station within 50 km 197, obscured 56, no time with an offset 54, unit a fold-1 train recordist 38, no observed hour 32 |
| xc | 1,634 (41) | 108 (26, 41) | 16 km | unit a fold-1 train recordist 1,498, no station within 50 km 25, no coordinates 3 |

The fold-1 rule removes 1,536 candidates (1,522 labelled without it, at an offset of 0.64; 647 with it), mostly two
recordists: the 2nd-largest train recordist (732 rows, values close to the station's) and the 4th-largest (716 rows,
typed labels 2.5 °C below the station). With the xd_TW launch line the trainer draws 7,594 fold-1 train, 539 inat
and 108 xc recordings for temperature: exactly the labelled rows, none drawn as a fold-1 train recordist.

No labelled row carries a typed temperature: 519 of the xeno-canto subset's 522 typed rows belong to one unit that
is a fold-1 train recordist, and the other 3 are tier D. Before the fold-1 rule, 328 rows of that unit compared at
MAE 1.07, mean difference (label minus typed) -0.49 °C at an offset of 0.64, within-species slope 0.91, with 61%
within 0.5 °C of the station. That shows times, offsets and station matching work; it does not measure label
quality.

## R15 read: xd_TW against tm_T0, seed 1 (`scores_TW.json`)

Final passes (p17) on full fold-1 val (794 recordings, 59 recordists), scored on CPU with `model.score_split`'s
loaders; the predictions match the trainer's val files within 2e-5 °C. Ranges: paired recordist bootstrap, 2,000
draws. d = TW minus T0, °C; negative favours TW.

| Population | Recordings, recordists | T0 recordist-balanced | TW recordist-balanced | d recordist-balanced | d pooled |
|---|---|---|---|---|---|
| all val | 794, 59 | 3.264 | 3.016 | -0.249 (-0.706 to +0.189) | -0.052 (-0.186 to +0.181) |
| without Poveda | 351, 58 | 3.258 | 3.006 | -0.251 (-0.731 to +0.210) | +0.017 (-0.225 to +0.233) |
| cricket val | 325, 28 | 3.082 | 3.033 | -0.049 (-0.509 to +0.410) | -0.048 (-0.243 to +0.327) |
| non-cricket val | 469, 43 | 3.514 | 3.183 | -0.332 (-0.950 to +0.243) | -0.054 (-0.263 to +0.164) |

- **True species** fed in (N2's readout with a one-hot posterior): T0 3.464, TW 3.119 recordist-balanced, d -0.345
  (-0.708 to +0.001). As for v3_s0, the true species is worse than each run's own posterior (T0 +0.200, TW +0.103).
- **Within-species slope:** T0 0.190 (0.073 to 0.265), TW 0.213 (0.088 to 0.272), d +0.022 (-0.076 to +0.098). With
  the true species: 0.239 and 0.267.
- **Residual regression** (val rows with a month, latitude and local hour: 342 recordings, 55 recordists). A place
  model fitted on fold-1 train typed labels (5,801 rows; temperature = 47.94 - 0.829 month - 0.340 latitude - 0.328
  hours after 06:00) scores MAE 4.06 on these rows. Each run's prediction regressed on the place model P and its
  residual y - P:
  - slope on the residual: T0 0.222 (0.102 to 0.428), TW 0.244 (0.134 to 0.450), TW minus T0 +0.022 (-0.061 to
    +0.120); without Poveda +0.023 (-0.062 to +0.120);
  - slope on P: T0 0.365, TW 0.368, TW minus T0 +0.004 (-0.149 to +0.086).
  - Error (prediction minus typed) on month, latitude and hour, per unit: T0 +0.56, +0.04, -0.12; TW +0.51, +0.04,
    -0.11; TW minus T0 -0.05 (-0.38 to +0.16), +0.01 (-0.03 to +0.09), +0.01 (-0.06 to +0.09). Every range
    includes zero.
  - Month and latitude only (779 recordings): residual slope TW minus T0 +0.037 (-0.043 to +0.084).

**Reading (R15, E3).** d is below zero and past E5's -0.10 in point value, with the same sign without Poveda, but its
range includes zero, and the residual slope difference is +0.02 with a range including zero: the gain does not show
as closer tracking of the temperature that place and season leave unexplained. The gain sits in non-cricket val;
cricket val moves -0.05. The stop rule (d 0 or above) does not fire, so R15 continues to seed 0 (xd_TW0 against
v3_s0). Adoption still needs E5's "shown better" over both pairs and a residual slope range excluding zero.

## R15 adoption read: both seed pairs (`scores_TW_pairs.json`)

xd_TW0 is xd_TW's launch at seed 0 (settings equal apart from the seed; the code fingerprint differs from xd_TW's).
Pairs: xd_TW minus tm_T0 (seed 1) and xd_TW0 minus v3_s0 (seed 0), final passes, the same scorer and population as
above. One set of 2,000 recordist draws scores all four runs, so both pairs and their mean (E5's d) share one pairing. The
scored v3_s0 and xd_TW0 predictions match their saved val files within 2e-5 °C.

| Measure | Seed 1: TW minus T0 | Seed 0: TW0 minus v3_s0 | Mean d (E5) |
|---|---|---|---|
| recordist-balanced, all val | -0.249 (-0.706 to +0.189) | +0.306 (-0.125 to +0.846) | +0.029 (-0.283 to +0.352) |
| recordist-balanced, without Poveda | -0.251 (-0.731 to +0.210) | +0.310 (-0.133 to +0.821) | +0.030 (-0.273 to +0.344) |
| pooled | -0.052 (-0.186 to +0.181) | +0.333 (+0.056 to +1.059) | +0.141 (-0.038 to +0.590) |
| recordist-balanced, true species | -0.345 (-0.708 to +0.001) | +0.004 (-0.331 to +0.342) | -0.170 (-0.426 to +0.084) |
| within-species slope | +0.022 (-0.076 to +0.098) | +0.030 (-0.072 to +0.092) | +0.026 (-0.050 to +0.065) |
| recordist-balanced, cricket val (325, 28) | -0.049 (-0.509 to +0.410) | +0.023 (-0.386 to +0.458) | -0.013 (-0.323 to +0.303) |
| recordist-balanced, non-cricket val (469, 43) | -0.332 (-0.950 to +0.243) | +0.298 (-0.276 to +0.979) | -0.017 (-0.405 to +0.417) |

- Recordist-balanced MAE per run: T0 3.264, xd_TW 3.016, v3_s0 3.059, xd_TW0 3.365. Within-species slopes: 0.190,
  0.213, 0.225, 0.255.
- Residual regression (342 recordings, 55 recordists; the train-fitted place model above), slope of the prediction
  on the residual: v3_s0 0.235 (0.136 to 0.427), xd_TW0 0.200 (0.074 to 0.412). Difference per pair: seed 1 +0.022
  (-0.061 to +0.120), seed 0 -0.035 (-0.101 to +0.072), mean -0.007 (-0.062 to +0.078); without Poveda -0.005
  (-0.058 to +0.078). With month and latitude only (779 recordings): mean +0.050 (-0.045 to +0.078).
- Error on month, latitude and hour, mean of the two pairs' differences: +0.11 (-0.32 to +0.29), +0.02 (-0.02 to
  +0.07), -0.01 (-0.05 to +0.05).

**Reading (R15, E5).** The arm stays unadopted. Every condition fails: the mean d is +0.029, not -0.10 or lower; its range
includes zero; the seed-0 pair is positive (+0.306) where seed 1 is negative; the mean without Poveda is +0.030, of
the opposite sign to the improvement; and the residual slope range includes zero. The seed-1 gain does not repeat at
seed 0, which matches E3's seed gap of about 0.21 °C. E5 rejects the arm; the v3 recipe stays the
temperature recipe. The `wx` caches stay on disk.

## R20 read: fresh seeds through NZ4's posterior (`fresh_seeds.py`, `scores_fresh_2.json`, `scores_fresh_3.json`, `scores_fresh_2_3.json`)

xd_TC2 is T0's launch line at seed 2 and xd_TW2 the same line plus the two `wx` caches. Every temperature passes
through NZ4's posterior: per-group readings from `experiments/temp_posterior/extract.py`, weighted by the mean
posterior of xd_NZ0 to xd_NZ3. Fold-1 val, recordist-balanced MAE, one set of 2,000 recordist draws.

| Seed 2 | Control (xd_TC2) | Station labels (xd_TW2) | d |
|---|---|---|---|
| Through NZ4's posterior | 3.109 | 2.852 | -0.257 (-0.571 to +0.057) |
| Through NZ4, without Poveda | 3.104 | 2.844 | -0.260 (-0.579 to +0.049) |
| Through each run's own posterior | 3.199 | 2.970 | -0.230 (-0.580 to +0.128) |

**Reading (R20).** d is below zero, so the seed-3 pair (xd_TC3, xd_TW3) runs. The range includes zero; adoption
waits for the mean of the two fresh pairs.

| Seed 3 | Control (xd_TC3) | Station labels (xd_TW3) | d |
|---|---|---|---|
| Through NZ4's posterior | 3.226 | 2.932 | -0.294 (-0.610 to +0.028) |
| Through NZ4, without Poveda | 3.225 | 2.927 | -0.298 (-0.630 to +0.026) |
| Through each run's own posterior | 3.298 | 2.957 | -0.341 (-0.709 to +0.011) |

| Mean d of the two fresh pairs | All val | Without Poveda |
|---|---|---|
| Through NZ4's posterior | -0.276 (-0.542 to -0.014) | -0.279 (-0.540 to -0.029) |
| Through each run's own posterior | -0.285 (-0.586 to +0.003) | -0.290 (-0.615 to +0.006) |

**Reading (R20).** The mean d through NZ4 is below -0.10 with a range that excludes zero, both pairs are negative,
and the sign holds without Poveda: the result meets the rule, and R20 adopts station labels. Through each run's own
posterior the mean d is -0.285 with a range that includes zero.

## The temperature network TW23 (`scorecard.py`, `scores_TW23.json`)

TW23 is the mean of xd_TW2's and xd_TW3's readings through NZ4's posterior; TC23 is the same mean of the two
controls. `fresh_seeds.py 2 3` saves both to `data/.cache/analysis/temp/TW23_val.npz`. Fold-1 val, one set of 2,000
recordist draws; v3_s0 is its saved val predictions through its own posterior.

| All val (794 recordings, 59 recordists) | Recordist-balanced MAE | Pooled MAE | Within-species slope | Partial correlation |
|---|---|---|---|---|
| First CNN | 3.670 | 3.620 | 0.094 | 0.112 |
| Chirp-rate formula (B2) | 3.477 | 3.348 | 0.097 | 0.099 |
| Species mean (B1) | 3.411 | 3.728 | 0.000 | |
| v3_s0 | 3.059 (2.495 to 3.703) | 3.383 (2.963 to 3.579) | 0.225 (0.111 to 0.286) | 0.300 (0.172 to 0.414) |
| TC23 | 3.117 (2.579 to 3.722) | 3.322 (2.950 to 3.734) | 0.216 (0.099 to 0.273) | 0.318 (0.143 to 0.432) |
| TW23 | 2.801 (2.277 to 3.383) | 3.270 (2.836 to 3.834) | 0.255 (0.137 to 0.315) | 0.350 (0.163 to 0.493) |

| Recordist-balanced MAE, d = TW23 minus | All val | Without Poveda |
|---|---|---|
| TC23 | -0.316 (-0.600 to -0.027) | -0.321 (-0.601 to -0.048) |
| v3_s0 | -0.258 (-0.581 to +0.079) | -0.258 (-0.577 to +0.068) |
| Species mean | -0.610 (-1.157 to -0.026) | -0.612 (-1.169 to -0.048) |
| Chirp-rate formula | -0.677 (-1.252 to -0.137) | -0.688 (-1.258 to -0.129) |

| Group | Recordings, recordists | Species mean | v3_s0 | TC23 | TW23 | TW23 minus v3_s0 |
|---|---|---|---|---|---|---|
| Crickets | 325, 28 | 2.819 | 2.707 | 2.973 | 2.879 | +0.173 (-0.372 to +0.815) |
| Tree crickets (Oecanthus) | 57, 11 | 2.839 | 2.115 | 2.104 | 2.090 | -0.025 (-0.330 to +0.293) |
| Katydids | 261, 33 | 4.022 | 3.461 | 3.305 | 2.903 | -0.558 (-1.042 to -0.062) |
| Grasshoppers | 208, 24 | 3.641 | 3.695 | 3.534 | 3.350 | -0.345 (-0.806 to +0.129) |

**Reading (R20).** TW23's 2.801 is not above v3_s0's 3.059, so TW23 replaces v3_s0 as the temperature network. The
two-control mean reads 3.117: averaging two networks does not make the gain. Against v3_s0 itself the range includes
zero. Katydids carry the gain; crickets read 0.17 °C behind v3_s0 with a range that includes zero. Pooled over
recordings TW23 ties the formula (d -0.078, range -0.518 to +0.118).

## All four seeds, and the slope inside cells (`all_seeds.py`, `scores_all_seeds.json`)

R15's xd_TW0 and xd_TW share R20's recipe apart from the seed, so the recipe has four seeds on disk. Fold-1 val
through NZ4's posterior, one set of 2,000 recordist draws.

| | Recordist-balanced MAE |
|---|---|
| Single runs: xd_TW0, xd_TW, xd_TW2, xd_TW3 | 3.125, 2.982, 2.852, 2.932 |
| Controls: v3_s0, tm_T0, xd_TC2, xd_TC3 | 3.036, 3.283, 3.109, 3.226 |
| Six pair means, average | 2.860 |
| TW23, the lowest pair | 2.801 |
| Four triple means, average | 2.810 |
| All four | 2.774 |
| All four minus TW23 | -0.026 (-0.136 to +0.078) |

| d = station run minus its control | Recordist-balanced MAE |
|---|---|
| xd_TW0 | +0.089 (-0.220 to +0.403) |
| xd_TW | -0.301 (-0.687 to +0.080) |
| xd_TW2 | -0.257 (-0.571 to +0.057) |
| xd_TW3 | -0.294 (-0.610 to +0.028) |
| Mean, R15's two pairs | -0.106 (-0.383 to +0.154) |
| Mean, R20's two pairs | -0.276 (-0.542 to -0.014) |
| Mean, all four pairs | -0.191 (-0.387 to -0.004) |

All four read 4.66 at 28 °C or above and 6.46 below 16, against TW23's 4.69 and 6.30.

A cell is one recordist and one species with 3 or more val recordings whose typed labels span 2 °C or more. The
slope takes the prediction against the typed label, both centred on the cell's means: 1 tracks the label and 0
ignores it.

| Slope inside cells | Off Poveda (129 recordings, 19 cells, 8 recordists) | Poveda (396 recordings, 26 cells) |
|---|---|---|
| TW23 | +0.008 (-0.145 to +0.206 by cell draws, -0.137 to +0.067 by recordist draws) | 0.292 |
| xd_TW2 | +0.013 | 0.302 |
| xd_TC2 | -0.100 | 0.235 |
| xd_TL2 | +0.106 | 0.300 |
| xd_TL2 minus xd_TC2 | +0.206 (+0.122 to +0.347 by cell draws) | |
| xd_TL2 minus xd_TW2 | +0.093 (-0.038 to +0.247 by cell draws) | |

On the 60 off-Poveda recordings with an hour-matched station value that still form cells (5 cells, 2 recordists),
the station's slope is +1.092 (+1.011 to +1.258 by cell draws) and TW23's is -0.091.

**Reading (R24).** TW23 is the lowest of the six pairs, and the four-seed mean sits 0.026 under it with a range
that includes zero, so TW23 stays and the four-seed read stands beside it. Over all four pairs the station labels
gain 0.191. Off Poveda the read shows no tracking inside a cell, where the station follows the label; 19 cells
cannot tell a slope of 0 from one of 0.2. The larger station set of R22 lifts the slope above its control, and not
clearly above xd_TW2.

## R22 labels (`build_wx.py --lossy`, `r22_labels.json`)

R22 takes the lossy iNaturalist train rows as candidates too, under every other R15 rule. 1,881 more station-year
files come from data.meteostat.net behind the D43 gate (1,846 held, 35 answered 404), and the request list is empty.

| | R15 (`wx`) | R22 (`wxl`) |
|---|---|---|
| Station rows | 647 | 2,517 |
| iNaturalist lossless / lossy | 539 / 0 | 539 / 1,870 |
| xeno-canto subset | 108 | 108 |
| Label recordists | 219 | 973 |
| Species, iNaturalist rows | 61 | 97 |
| Largest unit | 100 | 100 |

- **Cap:** at most 100 station rows a unit, both file kinds counted together, lossless rows first and lossy ones by
  a seeded draw. The cap leaves out 246 rows and keeps all 647 of R15's.
- **Level:** every station row takes +2.10 degC, minus the mean of label minus the species' typed fold-1 train mean
  over the 2,517 kept rows. A `wxl` label is the `wx` label plus 2.10 for each of R15's rows.
- **Left out, iNaturalist:** 981 with no station within 50 km, 241 obscured, 226 with no observed hour, 220 with no
  time offset, 126 from a fold-1 train recordist, 3 from a val, test or dev recordist, 2 outside 0 to 50 degC.
- No kept row shares a recording id or a recordist with fold-1 val, the tests or the dev set.

The trainer draws a lossy row only with `--temp-lossy`; without it the `wxl` caches train as `wx` plus the level.

## R22 read (`r22_read.py`, `scores_TL_2.json`)

xd_TL2 is xd_TW2's launch line with the `wxl` caches and `--temp-lossy`. Fold-1 val through NZ4's posterior,
recordist-balanced MAE, 2,000 paired recordist draws; xd_TC2 is the control with no station row.

| | xd_TL2 | xd_TW2 | xd_TC2 |
|---|---|---|---|
| Recordist-balanced MAE | 2.995 | 2.852 | 3.109 |
| Without Poveda | 2.988 | 2.844 | 3.104 |
| Pooled MAE | 3.402 | 3.390 | 3.432 |
| Mean signed error | -0.879 | -1.342 | -0.779 |
| Within-species slope | 0.249 | 0.254 | 0.200 |
| Pooled MAE at 28 °C or above | 4.621 | 4.830 | 4.499 |
| Pooled MAE below 16 °C | 6.232 | 6.071 | 6.844 |

| d = xd_TL2 minus xd_TW2 | Recordist-balanced MAE |
|---|---|
| All val | +0.143 (-0.219 to +0.505) |
| Without Poveda | +0.145 (-0.228 to +0.514) |
| Against xd_TW2 warmed by 0.47 | +0.198 (-0.166 to +0.556) |
| Crickets | +0.010 (-0.504 to +0.516) |
| Tree crickets (Oecanthus) | -0.203 (-0.627 to +0.253) |
| Katydids | +0.347 (-0.119 to +0.786) |
| Grasshoppers | -0.127 (-0.869 to +0.512) |

**Reading (R22).** d is above zero, so the stop closes the arm: xd_TL3 does not run and TW23 stays. xd_TL2 sits
between xd_TW2 and the control. The level moves the mean signed error from -1.342 to -0.879 and the hot end from
4.83 to 4.62, and katydids, which carry TW23's gain, give most of it back. The codec statistic against xd_TC2 reads
+0.268, inside the 0.966 bound. No dev recording has a station label on disk, so that side read is empty.

## R26 read (`cell_labels.py`, `cell_read.py`, `scores_TD_2.json`)

xd_TD2 is xd_TW2's launch line plus one pair of station-labelled recordings in each batch of the last two stages:
two recordings of one unit and one species, with a loss on the gap between their readings against the gap between
their labels, at 0.25 times the temperature weight. `cell_labels.py` deals the 71 units with no row in the base run
into two halves (`cell_halves.json`); xd_TD2 holds half A out of every term.

| | xd_TD2 | xd_TW2 | d (range) |
|---|---|---|---|
| Slope inside the held cells (66 cells, 276 rows, 36 units) | 0.100 | 0.158 | -0.058 (-0.120 to +0.010) |
| Held pair loss | 5.857 | 5.709 | |
| Correlation inside the held cells | 0.300 | 0.381 | |
| Recordist-balanced MAE, fold-1 val through NZ4's posterior | 3.056 | 2.852 | +0.204 (-0.126 to +0.513) |
| Without Poveda | 3.050 | 2.844 | +0.206 (-0.122 to +0.539) |
| Pooled MAE at 28 °C or above | 4.678 | 4.830 | |
| Pooled MAE below 16 °C | 6.519 | 6.071 | |
| Slope inside val's off-Poveda cells (129 recordings, 19 cells) | -0.069 | +0.013 | -0.082 (-0.153 to +0.033) |

The held slope's range comes from 2,000 unit draws, the headline's from 2,000 paired recordist draws and the val
cells' from cell draws.

**Reading (R26).** Every clause of the stop fails: the held slope d sits under +0.04, the held pair loss rises and
the headline d passes +0.15. xd_TD3 does not run and TW23 stays. The pair term fits the cells it draws and
tracking on unseen units does not rise. The naming stage, which draws no pair, differs from xd_TW2's by at most
0.007 in loss, so the device's own noise sits inside each d.

## Files

Each script runs with `python -I` from the repository root (under `uv run --offline` when it imports numpy or the
model):

| File | Does |
|---|---|
| `population.py` | the scorer's fold-1 train and val through `model/temp_labels.load()`; recordists replaced by size ranks, coordinates rounded to 0.1 degree; v3_s0, B1 and B2 val predictions; label and place counts per source |
| `plan.py` | the three nearest stations within 100 km whose hourly inventory covers the date |
| `fetch.sh` | downloads the station-year dumps a list names, behind the D43 gate |
| `analyse.py` | matches each recording to an observed station hour, compares with the typed label, scores the station as a predictor |
| `checks.py` | the val checks above |
| `results.py` | writes `results.json` (counts and metrics only) |
| `build_wx.py` | R15 labels and the two `wx` caches (`r15_labels.json`); with `--lossy`, R22's `wxl` caches (`r22_labels.json`) |
| `common.py` | paths, the observation sources, station search, hourly series, time conversion |
| `fresh_seeds.py` | R20's read: station arms against same-seed controls through NZ4's posterior; saves TW23's readings |
| `codec_guard.py` | R22's codec guard: two networks' gap on lossy against lossless dev recordings, and the bounds in `codec_guard.json` |
| `r22_read.py` | R22's read: xd_TL against xd_TW and xd_TC through NZ4's posterior, the stop after seed 2 and the adopt rule after seed 3 |
| `cell_labels.py` | R26's cells: station rows of one unit and one species, and the seeded split of the free units into two held halves (`cell_halves.json`) |
| `cell_read.py` | R26's read: xd_TD against xd_TW at the same seed on the held cells and on fold-1 val, with the stop after seed 2 and the adopt rule after seed 3 |
| `all_seeds.py` | the four station-label seeds (xd_TW0, xd_TW, xd_TW2, xd_TW3) against their controls through NZ4's posterior: single runs, means of two, three and four, d per pair and over the pairs; the slope of the prediction on the typed label inside recordist-and-species cells (`scores_all_seeds.json`) |
| `scorecard.py` | TW23, its controls and v3_s0 on the temperature scorecard, all val and by group |

Order: `population.py`, `plan.py`, `fetch.sh data/.cache/weather/work/fetch_plan.txt`, `analyse.py`, then
`fetch.sh data/.cache/weather/work/fetch_more.txt` and `analyse.py` again until `fetch_more.txt` is empty,
`checks.py`, `results.py`. The read uses every station-year in `raw/`, including those fetched for `build_wx.py`,
because a later fetch can give a recording a nearer station; the files on disk reproduce `results.json`.

Git-ignored, under `data/.cache/weather/`: the downloaded files (`raw/`), the request log (`raw/fetch.log`), and
every table that holds coordinates or a station per recording (`work/`).
