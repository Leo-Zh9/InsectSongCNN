# Place-and-season prior: a reference line beside the audio score

Do the place and month of a recording help name the species? By about 1 point, and only inside the regions the
training audio comes from. The audio-only score remains the headline; this line shows what a caller who knows place
and date can add. No training.

- Code: `prior.py`, `out_of_fold.py`. Numbers: `results.json`, `out_of_fold.json`. Decision: `notes/DECISIONS.md`, N6.
- Sets: fold-1 validation (val; 794 recordings, 59 recordists) and the iNaturalist development set (dev; 422
  recordings, 203 units, scored with species_s0's prior as R14 does).

## The prior

Multiply NZ4's posterior by 0.05 for every species with no training recording within 500 km, and by the smoothed
share of that species' training recordings in the recording's month, to the power 0.5; then renormalise. It reads
training metadata only: 15,223 of the 17,576 training recordings carry coordinates and 17,303 a month. A recording
without coordinates or a month keeps that factor at 1.

## Result

| | NZ4 | With the prior | Difference |
|---|---|---|---|
| Val top-1 | 78.8% | 80.1% | +1.3 (range +0.0 to +2.8) |
| Val species-balanced top-1 | 72.6% | 74.3% | +1.7 (−0.2 to +2.7) |
| Val top-1 without Poveda | | | +1.4 (−0.2 to +3.5) |
| Dev top-1 | 87.2% | 89.3% | +2.1 (+0.3 to +4.1) |
| Dev unit-balanced top-1 | 89.3% | 92.1% | +2.8 (+0.9 to +5.0) |

On val the prior fixes 14 answers and breaks 4; on dev it fixes 12 and breaks 3.

The gain depends on whether the true species has a training recording within 500 km:

| True species | Set | Recordings | Before | After |
|---|---|---|---|---|
| Within 500 km of a training recording | Val | 691 | 80.9% | 82.5% |
| Not within 500 km | Val | 88 | 67.0% | 65.9% |
| Within 500 km | Dev | 400 | 87.0% | 89.8% |
| Not within 500 km | Dev | 22 | 90.9% | 81.8% |

## On the out-of-fold set (13 Dec)

`out_of_fold.py` applies the same fixed prior to the out-of-fold predictions (R21), each fold's prior built from the
recordings its network trained on (`out_of_fold.json`).

| | Recordings | Before | After |
|---|---|---|---|
| Every recording read | 17,309 | 68.0% | 70.2% |
| True species within 500 km of a training recording | 14,047 | 70.0% | 73.2% |
| Not within 500 km | 836 | 54.1% | 43.9% |
| No coordinates | 2,426 | 61.5% | 61.7% |

- Species-balanced top-1 over the 139 floor species: 59.3% to 61.1%, d +1.85 points (range +1.10 to +2.35 under
  paired unit draws); per fold +1.18, +2.03, +1.94. Species at 85% or above: 16 to 23; 27 species gain 5 points or
  more and 7 lose as much.
- The out-of-range loss is larger here than on val or dev: 10 points on 836 recordings.

## Why it is a reference line

- The variant is the best of ten on dev, picked after reading both sets. Picking on one set and judging on the other
  gives +1.2 top-1 on val (range −0.4 to +2.8) and +1.0 unit-balanced on dev (+0.1 to +2.8).
- It lowers top-1 where the species sings outside its training range, the case a new region brings. 87% of val
  rows and 95% of dev rows are inside the range, so neither set shows the cost to a recordist elsewhere.
- It needs coordinates and a date, which the audio does not carry.

## Reproduce

    nice -n 10 uv run --offline python -I experiments/geo_prior/prior.py
