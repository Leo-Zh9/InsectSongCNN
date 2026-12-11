# Weather-station temperatures: tables

Fold-1 train and val recordings matched to an observed station hour. W is the station value; differences are W
minus the typed label, °C. Method in [README.md](README.md).

## Per recordist, 10 or more matched recordings

Recordists go by train or val size.

| Train size | Matched | Mean difference | MAE | r | Within-species slope, typed on W | Labels within 0.5 °C of W |
|---|---|---|---|---|---|---|
| 3,137 | 2,996 | +0.71 | 3.45 | 0.71 | 0.70 | 12% |
| 2,224 | 1,177 | -1.60 | 4.58 | 0.68 | 0.37 | 6% |
| 791 | 14 | -0.86 | 3.10 | 0.44 | | 7% |
| 705 | 638 | +2.49 | 3.18 | 0.82 | 0.68 | 15% |
| 501 | 188 | -0.72 | 3.68 | 0.32 | 0.12 | 9% |
| 90 | 90 | +4.65 | 5.23 | 0.46 | 0.40 | 3% |
| 54 | 37 | +1.36 | 1.92 | 0.86 | 0.96 | 8% |
| 28 | 27 | -1.12 | 2.03 | 0.70 | 0.70 | 22% |

| Val size | Matched | MAE | r | Labels within 0.5 °C of W |
|---|---|---|---|---|
| 73 | 20 | 5.45 | 0.10 | 5% |
| 53 | 51 | 1.67 | 0.86 | 4% |
| 45 | 42 | 0.65 | 0.84 | 64% |
| 33 | 14 | 1.62 | -0.48 | 57% |

## By label class

Train and val matched; classes from `experiments/temp_labels`.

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
