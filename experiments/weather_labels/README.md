# Weather-station temperatures against typed thermometer labels

Description of development data (fold-1 train and fold-1 val) and the label build of arm xd_TW (R15). Nothing here
trains a network. Locked test rows and ECO-test are not read. The station read is recorded in DECISIONS N4, the
training arm in R15.

Code, in this folder, each run with `python -I` from the repository root:

| File | Does |
|---|---|
| `population.py` | the scorer's fold-1 train and val through `model/temp_labels.load()`; recordists replaced by size ranks, coordinates rounded to 0.1 degree; v3_s0, B1 and B2 val predictions; label and place counts per source |
| `plan.py` | the three nearest stations within 100 km whose hourly inventory covers the date |
| `fetch.sh` | downloads the station-year dumps a list names |
| `analyse.py` | matches each recording to an observed station hour, compares with the typed label, scores the station as a predictor |
| `checks.py` | the val checks listed under the val section below |
| `results.py` | writes `results.json` (counts and metrics only) |
| `build_wx.py` | R15 labels and the two `wx` caches; writes `r15_labels.json` |
| `common.py` | paths, the observation sources, station search, hourly series, time conversion |

The read uses every station-year in `raw/`, including those fetched for `build_wx.py`: a later fetch can give a
recording a nearer station with an observed hour, so `results.json` is reproduced from the files on disk.

Order: `population.py`, `plan.py`, `fetch.sh data/.cache/weather/work/fetch_plan.txt`, `analyse.py`, then
`fetch.sh data/.cache/weather/work/fetch_more.txt` and `analyse.py` again until `fetch_more.txt` is empty,
`checks.py`, `results.py`. Python that imports numpy or the model runs under `uv run --offline python -I`.

Not in the repository (git-ignored, under `data/.cache/weather/`): the downloaded files (`raw/`), the request log
(`raw/fetch.log`), and every table that holds coordinates or a station per recording (`work/`).

## Source

Meteostat hourly station dumps, `https://data.meteostat.net/hourly/{year}/{station}.csv.gz`, and its station list
`https://bulk.meteostat.net/v2/stations/full.json.gz`. No account or key. The hosts' robots.txt has no Disallow line
(D41). The data are CC BY 4.0: Source: Meteostat and its data providers (NOAA ISD and GHCN-Hourly, Deutscher
Wetterdienst, METAR and SYNOP). Requests carry a station id and a year only, one at a time, at least 1.1 s apart, with
the user agent "Mozilla/5.0".

Not used: Open-Meteo, whose API hosts (`archive-api.`, `api.`, `historical-forecast-api.open-meteo.com`) answer
`User-agent: * / Disallow: /`, and NASA POWER, which disallows `/api/` and names anthropic-ai.

The values are 2 m air temperature at the nearest weather station, not a reanalysis grid. A dump mixes sources per
hour. Only station observations count: `isd_lite`, `dwd_hourly`, `dwd_poi`, `metar`, `ghcnh`, `eccc_hourly`,
`gsa_hourly`, `gsa_synop`. Model values (`dwd_mosmix` and `metno_forecast` forecasts, `reanalysis` and `era5`,
ERA5-Land) are skipped: a model hour at the nearest station passes to the next station, up to three. An earlier
version of this read counted `metno_forecast` and `reanalysis` as observations. 734 train rows then carried a model
value, with MAE 4.09 against the typed label. The numbers below are after the fix.

## Method

- Population: fold-1 train (7,594) and val (794), the scorer's rows, with tiers, rounding classes and signals from
  `model/temp_labels.py`. Recordist = person, every Poveda name as one.
- Station: the nearest within 100 km whose hourly inventory covers the date and which has an observed value at the
  hour.
- Time: xeno-canto clock times are local. They are converted to UTC with the station's IANA time zone, and the value
  is interpolated between the two whole UTC hours. Reading the same times as UTC gives MAE 3.88 against 3.64 (train
  and val), which supports the local reading.
- A recording with a date and no clock time gets the mean of its local day's 24 hours (at least 18 present).
- Within species: typed and station values each centred on their species mean, or on the species and recordist
  mean. Least-squares slope both ways, and the correlation.
- Predictors on val:
  - W: the station value.
  - Wcal: a + b W.
  - Wblend: a + b W + c times the species mean.

  Coefficients are fitted on train typed labels only. Wblend uses a leave-own-recordist-out species mean on train
  (three or more other labels) and B1 on val. Ranges are 95% paired recordist bootstrap, 2,000 draws.

## Counts

| Source, part | Recordings | Typed temperature | Date, time and coordinates | Date and coordinates, no time |
|---|---|---|---|---|
| xeno-canto fold-1 scorer train | 7,594 | 7,594 | 5,801 | 1,438 |
| xeno-canto fold-1 scorer val | 794 | 794 | 342 | 437 |
| ECOSoundSet train | 3,228 | 744 air (795 substrate only) | 0 (no time field) | 2,021 |
| iNaturalist train part | 4,454 | 0 | 4,208 | 246 |
| iNaturalist dev part | 452 | 0 | 397 | 55 |
| BioAcoustica | 981 | 769 | 65 | 3 |
| xeno-canto subset | 1,634 | 522 | 1,467 | 123 |

Recordist units among the additions with a date, a time and coordinates:

| Source | Units | Species |
|---|---|---|
| iNaturalist train | 1,329 | 108 |
| iNaturalist dev | 201 | |
| xeno-canto subset | 40 | |
| BioAcoustica | 3 | |
| Fold-1 train (for comparison) | 26 | |

The largest val recordist (Poveda, 443 recordings) gives a clock time on 6. Every other val recording has one, so val
with a time is nearly val without Poveda.

Matched to an observed station hour:

| Part | Matched | Of | Median station distance | Day-mean matches |
|---|---|---|---|---|
| train | 5,204 | 5,801 with a time | 31 km | 1,102 |
| val | 218 | 342 with a time | 8 km | 199 (all from the largest val recordist) |

## Typed label against station temperature, recordings with a clock time

| Population | Recordings | Recordists | Mean difference (W minus typed) | MAE | Recordist-balanced MAE | r | Within-species slope, typed on W | W on typed | Within-species r |
|---|---|---|---|---|---|---|---|---|---|
| train | 5,204 | 18 | +0.40 | 3.69 | 3.33 | 0.70 | 0.58 | 0.72 | 0.65 |
| val | 218 | 43 | +0.43 | 2.43 | 2.67 | 0.69 | 0.64 | 0.69 | 0.67 |
| val without Poveda | 212 | 42 | +0.46 | 2.40 | 2.65 | 0.70 | 0.64 | 0.69 | 0.67 |
| train and val | 5,422 | 61 | +0.40 | 3.64 | 2.86 | 0.70 | 0.58 | 0.72 | 0.65 |
| station within 25 km | 2,329 | 44 | -0.20 | 2.93 | 2.46 | 0.77 | 0.73 | 0.79 | 0.76 |

Inside species and recordist cells (train and val), the slope of typed on W is 0.63 and r is 0.68.

The day mean is a poor stand-in when the time is missing:
- Train rows without a time: -5.1 degC, MAE 6.3, r 0.28. Most of these rows belong to the 3rd-largest train
  recordist (lamp-heated room) and the 2nd-largest (indoor work).
- The largest val recordist's 199 rows: +0.5, MAE 3.57, r 0.42.

Per train recordist with 10 or more matched recordings (described by train size):

| Train size | Matched | Mean difference | MAE | r | Within-species slope, typed on W | Labels within 0.5 degC of W |
|---|---|---|---|---|---|---|
| 3,137 | 2,996 | +0.71 | 3.45 | 0.71 | 0.70 | 12% |
| 2,224 | 1,177 | -1.60 | 4.58 | 0.68 | 0.37 | 6% |
| 791 | 14 | -0.86 | 3.10 | 0.44 | | 7% |
| 705 | 638 | +2.49 | 3.18 | 0.82 | 0.68 | 15% |
| 501 | 188 | -0.72 | 3.68 | 0.32 | 0.12 | 9% |
| 90 | 90 | +4.65 | 5.23 | 0.46 | 0.40 | 3% |
| 54 | 37 | +1.36 | 1.92 | 0.86 | 0.96 | 8% |
| 28 | 27 | -1.12 | 2.03 | 0.70 | 0.70 | 22% |

Val recordists with 10 or more matched recordings:

| Val size | Matched | MAE | r | Labels within 0.5 degC of W |
|---|---|---|---|---|
| 73 | 20 | 5.45 | 0.10 | 5% |
| 53 | 51 | 1.67 | 0.86 | 4% |
| 45 | 42 | 0.65 | 0.84 | 64% |
| 33 | 14 | 1.62 | -0.48 | 57% |

The last two read like values taken from a weather service or a thermometer that agrees with one.

Label classes (train and val, matched; classes from `experiments/temp_labels`):

| Class | Recordings | Mean difference | MAE | r |
|---|---|---|---|---|
| whole degree, not a multiple of 5 | 3,461 | +0.93 | 3.52 | 0.70 |
| multiple of 5 | 1,409 | -0.42 | 4.20 | 0.63 |
| half degree | 91 | +0.05 | 3.34 | 0.87 |
| decimal | 461 | -1.04 | 2.90 | 0.77 |
| tier A | 4,588 | +0.41 | 3.46 | 0.72 |
| tier B | 777 | -0.04 | 4.48 | 0.58 |
| of which "capt" tag | 723 | -0.02 | 4.54 | 0.57 |
| tier C | 10 | -0.94 | 4.64 | 0.37 |
| tier D | 47 | +6.57 | 7.25 | 0.67 |
| sun stated | 76 | +0.74 | 2.44 | 0.84 |
| night, 20 to 06 h | 2,864 | +0.27 | 3.48 | 0.64 |
| day, 08 to 18 h | 2,028 | +0.66 | 3.80 | 0.64 |

Reading:
- Multiples of 5 agree worst of the rounding classes, as rounding or guessing would.
- Tier D (15, 20 or 25 with "temperature unknown") sits 6.6 degC below the station, in line with
  `experiments/temp_labels`' reading that these labels are not measurements.
- Tier C is nearly absent here because the lamp recordings carry no time. The one weather-report remark has no time.
- Held animals ("capt" tag) agree worse than tier A (MAE 4.54 against 3.46).
- The share of labels within 0.5 degC of the station flags possible copying better than remark text does.

## The station as a temperature predictor on fold-1 val

Recordist-balanced MAE, degC, with ranges. Every column is read on the same recordings.

| Val population | Recordings, recordists | W | Wcal | Wblend | v3_s0 | B1 species mean | B2 formula |
|---|---|---|---|---|---|---|---|
| with a time and a station hour | 218, 43 | 2.67 (2.10 to 3.25) | 2.43 | 2.35 (1.80 to 2.98) | 3.00 (2.35 to 3.78) | 3.73 | 3.47 |
| the same, without Poveda | 212, 42 | 2.65 | 2.41 | 2.32 | 2.97 | 3.75 | 3.47 |
| any station value (day mean for the largest val recordist) | 417, 43 | 2.67 | 2.43 | 2.35 | 2.98 | 3.75 | 3.46 |
| all of val, reference | 794, 59 | | | | 3.06 | 3.41 | 3.48 |

Coefficients fitted on train:
- Wcal: typed = 8.27 + 0.627 W.
- Wblend: typed = 3.97 + 0.600 W + 0.211 times the species mean (4,486 train rows).

Paired differences:

| Contrast | Val with a time | Without Poveda | Without the two recordists within 0.5 degC |
|---|---|---|---|
| W minus v3_s0 | -0.33 (-1.11 to +0.42) | -0.32 (-1.10 to +0.46) | -0.30 (-1.07 to +0.49) |
| Wblend minus v3_s0 | -0.65 (-1.21 to -0.11) | -0.64 (-1.21 to -0.11) | -0.72 (-1.28 to -0.20) |
| W minus B1 | -1.06 (-2.04 to -0.14) | -1.10 (-2.04 to -0.15) | -0.93 (-1.90 to +0.01) |

Other checks:
- W beats v3_s0 on 22 of the 43 recordists.
- On the largest val recordist's day-mean rows (199), W does worse than v3_s0 (MAE 3.57 against 3.34).
- v3_s0's recordist-balanced error is 3.00 on the 218 matched val rows and 3.29 on the 576 unmatched rows. The
  matched rows are not the easier ones for it.
- Within species on the matched val rows:

  | | Slope, prediction on typed | r |
  |---|---|---|
  | v3_s0 | 0.21 | 0.27 |
  | W | 0.69 | 0.67 |

  Inside species and recordist cells, v3_s0's slope is -0.03 and W's 0.83.

Under E3, W alone against v3_s0 is description: the range includes zero. Wblend against v3_s0 has a range excluding
zero and the same sign without Poveda. It has no second seed or population, and it covers 43 of 59 val recordists.
DECISIONS N4 records it as a reference line on that subset. It reads place and hour, not the song.

## R15 labels (`build_wx.py`, `r15_labels.json`)

Label = station value minus 0.40 degC, no slope. The 0.40 is the train mean difference, station minus typed, in
`results.json` rounded to 2 decimals. `build_wx.py` stops if the two disagree.

Candidates are the rows the temperature trainer draws from an extra cache: part `train` and lossless
(`model.finetune_eco.train_recordings`). A candidate is labelled only if all of these hold:
- its unit is not a fold-1 train recordist. The trainer would draw such a unit as that recordist
  (`model.finetune_eco.link_units`), so its rows add no recordist. The comparison uses `finetune_eco.unit_key` on
  every fold-1 train person, each Poveda name counted as one (`train_flagship.recordist`);
- the station is within 50 km;
- the station hour is an observation;
- the label is within 0 to 50 degC;
- iNaturalist times are read with their own UTC offsets, and rows without an offset are left out;
- xeno-canto subset times are local, converted with the station's zone;
- the iNaturalist location is not obscured and the observation is not captive;
- xeno-canto subset rows are tier A.

The caches `data/.cache/expand/inat/wx` and `data/.cache/expand/xc/wx`:
- link `index.csv`, `meta.json`, `spec.npy` and `env.npy` to the `v3` cache beside them;
- carry a `records.csv` equal to `v3`'s, with `temperature_c` set to the label on labelled rows and blank on every
  other row.

| Cache | Train lossless candidates (units) | Labelled (units, species) | Median station distance | Left out (first failing rule) |
|---|---|---|---|---|
| inat | 916 (279) | 539 (194, 61) | 14 km | no station within 50 km 197, obscured 56, no time with an offset 54, unit a fold-1 train recordist 38, no observed hour 32 |
| xc | 1,634 (41) | 108 (26, 41) | 16 km | unit a fold-1 train recordist 1,498, no station within 50 km 25, no coordinates 3 |

Without the fold-1 rule (and at an offset of 0.64) 1,522 rows were labelled; with it, 647. The rule removes 1,536
candidates. Most belong to two recordists:
- the 2nd-largest train recordist (732 rows), whose values sit close to the station's;
- the 4th-largest (716 rows), whose typed labels run 2.5 degC below the station.

The trainer's view with the xd_TW launch line draws 7,594 fold-1 train, 539 inat and 108 xc recordings for
temperature. These are exactly the labelled rows of each cache, and none is drawn as a fold-1 train recordist.

Check against typed values: no labelled row carries a typed temperature. 519 of the xeno-canto subset's 522 typed
rows belong to one unit that is a fold-1 train recordist. The other 3 are tier D. Before that rule, 328 rows could be
compared, all from that unit:
- MAE 1.07;
- mean difference, label minus typed, -0.49 degC at an offset of 0.64;
- within-species slope 0.91.

61% of those typed values lay within 0.5 degC of the station, so the comparison showed that times, offsets and
station matching work. It does not measure label quality.
