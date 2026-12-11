# Warming twins vs a matched control

**Question:** if the network sees a song sped up as though it were warmer, does it learn to read
temperature better on real recordings?

**Answer:** no. The network learns to respond to the sped-up copies, but nothing carries over to real
recordings, and the regularisation used alongside it makes things worse.

## Setup

- Data: fold-1 validation (794 recordings, 91 species, 59 recordists). Every validation recordist is absent from
  training (checked), so the whole set measures generalisation to new recordists. The test set stays locked.
- Scoring: last pass, recording level, recordist bootstrap with shared draws across runs. Raw scores are in
  `data/.cache/flagship/compare_val.json`, compared with `experiments.warming_twins.compare_runs` (v3_s0, ctrl_s0, warm_s0).
- Three runs:
  - **v3:** the main network, unchanged.
  - **Control:** v3 plus recordist-balanced sampling, dropout 0.2 and weight decay 0.05.
  - **Twins:** the control plus the warming-twin loss.

  v3 → control isolates the regularisation; control → twins isolates the twins.

## Results

The twins make the network respond to artificial warming at 0.73 of the expected size (v3: 0.09, control: 0.07),
but twins and control tie on every real metric: within-species slope +0.001 [−0.07, +0.05]. The regularisation
costs 0.29 °C of pooled error [+0.08, +0.51]. v3 stays the best network.

| | v3 | Control | Twins | Chirp formula (B2) |
|---|---|---|---|---|
| Pooled error °C | **3.38** | 3.68 | 3.71 | 3.35 |
| Recordist-balanced °C | **3.06** | 3.32 | 3.30 | 3.48 |
| Within-species slope | **0.23** | 0.18 | 0.18 | 0.10 |
| Partial correlation (place/day/hour removed) | **0.30** | 0.22 | 0.18 | 0.10 |
| Naming top-1 | **54.7%** | 51.4% | 52.9% | |
| Twin transfer (3 °C twins, true species) | 0.09 | 0.07 | **0.73** | |

Paired differences (* = range excludes zero):
- Control − v3: pooled +0.29 *, recordist-balanced +0.26, slope −0.05, partial −0.08.
- Twins − control: pooled +0.03, recordist-balanced −0.02, slope +0.00, partial −0.04.
- Twins − v3: pooled +0.32 *, species-balanced +0.30 *, partial −0.12 *.

### By family

| Family (n) | Slope v3 / control / twins | Twin transfer (twins) | Pooled error v3 / control / twins |
|---|---|---|---|
| Crickets, Gryllidae (240) | 0.40 / 0.38 / 0.38 | 0.83 | 2.67 / 2.84 / 3.17 |
| Small crickets, Trigonidiidae (73) | 0.29 / 0.37 / 0.32 | 0.86 | 3.90 / 4.56 / 4.96 |
| Katydids, Tettigoniidae (261) | 0.24 / 0.16 / 0.17 | 0.59 | 3.44 / 3.83 / 3.82 |
| Grasshoppers, Acrididae (208) | −0.06 / −0.10 / −0.11 | 0.75 | 3.91 / 4.17 / 3.75 |

Crickets gain no more than grasshoppers, and no family gains in slope.

## A possible reason: measured pulse rate predicts little temperature

A training-set-only check. For each species with at least 10 measured training recordings spanning 4 °C,
predict temperature leave-one-out from the measured pulse rate alone, and compare with just using the
species' mean temperature:

| Family | Species mean °C | Pulse-rate fit °C | Median R² |
|---|---|---|---|
| Crickets | 4.02 | 3.25 | 0.32 |
| Small crickets | 4.66 | 2.95 | 0.46 |
| Katydids | 3.49 | 3.33 | 0.04 |
| Grasshoppers | 3.05 | 3.03 | 0.01 |
| All | 3.51 | 3.25 | |

Chirp rate (the slower rhythm) does even less (3.64 → 3.53).

Within a species, measured song speed varies much more with other things than with the temperature label.
Candidates, none of them tested yet: individual differences, body vs air temperature, how the recordist took the label, and
measurement noise. If the same is true of the speed the network reads, responding fully to speed adds noise as
often as signal. That would fit the twin result (the network responds, real error does not improve, and cricket
error rises), but the link stays untested. These numbers come from a simple envelope-autocorrelation rate fitted per
species, so they aren't a ceiling on what the song or a network could give.

## What this rules in and out

- **Out:** stronger or more elaborate warming of the same kind. The network already responds at 0.73 and no real
  metric moves, so there's no reason to expect a stronger response to help. This doesn't measure how much speed
  tells about air temperature in real data.
- **Out:** this regularisation recipe (recordist sampling, dropout and weight decay as configured). It costs 0.29 °C.
- **Open:** whether the labels themselves (air temperature typed in by the recordist, method unknown) allow under
  2 °C from song rate. Small crickets reach 2.95 °C from measured rate alone on training data, the best case found.
- Nothing here rules out under 2 °C. This tries only one measuring method and one training change.
