# Warming twins vs matched control: results (7 Dec 2026)

One paired read of fold-1 val (794 recordings, 91 species, 59 recordists), last pass, recording level, recordist
bootstrap with shared draws. Test stayed locked. Every val recordist is absent from training (checked), so the
whole val set measures generalisation to new recordists. Raw: `data/.cache/flagship/compare_val.json`.

Runs: v3 (as before); control = v3 + recordist-balanced draws, dropout 0.2, weight decay 0.05; twins = control +
the warming-twin loss. v3 -> control isolates the regularisation; control -> twins isolates the twins.

## Headline

The twins taught the network to respond to artificial warming (0.73 of the expected size on val recordings,
v3 0.09, control 0.07), but **nothing carried over to real recordings**: twins vs control is a tie on every real
metric, within-species slope +0.001 [-0.07, +0.05]. The regularisation recipe made things **worse**: control vs
v3 pooled error +0.29 °C [+0.08, +0.51]. v3 stays the best network.

## All val

| | v3 | Control | Twins | Chirp formula (B2) |
|---|---|---|---|---|
| Pooled error °C | **3.38** | 3.68 | 3.71 | 3.35 |
| Recordist-balanced °C | **3.06** | 3.32 | 3.30 | 3.48 |
| Within-species slope | **0.23** | 0.18 | 0.18 | 0.10 |
| Partial correlation (place/day/hour removed) | **0.30** | 0.22 | 0.18 | 0.10 |
| Naming top-1 | **54.7%** | 51.4% | 52.9% | |
| Twin transfer (3 °C twins, true species) | 0.09 | 0.07 | **0.73** | |

Paired differences (range excludes zero marked *):
- control - v3: pooled +0.29 *, recordist-balanced +0.26, slope -0.05, partial -0.08.
- twins - control: pooled +0.03, recordist-balanced -0.02, slope +0.00, partial -0.04.
- twins - v3: pooled +0.32 *, species-balanced +0.30 *, partial -0.12 *.

## By family (val)

| Family (n) | Slope v3 / ctrl / twins | Twin transfer twins | Pooled error v3 / ctrl / twins |
|---|---|---|---|
| Crickets, Gryllidae (240) | 0.40 / 0.38 / 0.38 | 0.83 | 2.67 / 2.84 / 3.17 |
| Small crickets, Trigonidiidae (73) | 0.29 / 0.37 / 0.32 | 0.86 | 3.90 / 4.56 / 4.96 |
| Katydids, Tettigoniidae (261) | 0.24 / 0.16 / 0.17 | 0.59 | 3.44 / 3.83 / 3.82 |
| Grasshoppers, Acrididae (208) | -0.06 / -0.10 / -0.11 | 0.75 | 3.91 / 4.17 / 3.75 |

Crickets did not gain more than grasshoppers; no family gained in slope.

## A candidate reason: a measured pulse rate predicts little temperature on train (train-only check)

Per species (at least 10 measured train recordings, 4 °C range), leave-one-out, predict temperature from the
measured pulse rate alone vs from the species' mean temperature:

| Family | Species mean | Pulse-rate fit | Median R² |
|---|---|---|---|
| Crickets | 4.02 | 3.25 | 0.32 |
| Small crickets | 4.66 | 2.95 | 0.46 |
| Katydids | 3.49 | 3.33 | 0.04 |
| Grasshoppers | 3.05 | 3.03 | 0.01 |
| All | 3.51 | 3.25 | |

Chirp rate (slow) is weaker still (3.64 -> 3.53). In these train recordings the measured song speed of one
species varies far more with things other than the air-temperature label (possible causes, not yet shown: individual, body vs air temperature, how the label was taken, measurement noise) than with
the label. If that holds for the network's own reading of speed, a full-size response to speed adds noise as
often as signal, which would fit the twin result: the twins made the network respond, but the real readout
gained nothing and cricket error rose. That link was not tested. Caveat: these numbers are what a per-species
fit on a crude envelope-autocorrelation rate reached on train. They are not a ceiling of the song, of the data,
or of what a network could read. (Corrected 9 Dec 2026: an earlier version headed this section "song rate
carries little temperature in this data" and gave it as the reason.)

## What this rules in and out

- Out: stronger or more elaborate warming of the same kind. The network already responds at 0.73 and no real
  metric moved (twins minus control: slope +0.001 [-0.07, +0.05]), so this run gives no reason to expect a gain
  from a stronger response of the same kind. It does not measure how much speed tells about air temperature in
  real data. (Corrected 9 Dec 2026: an earlier version said that was the limit.)
- Out: the regularisation recipe (recordist draws + dropout + weight decay) as configured; it cost 0.29 °C.
- In question: whether the labels themselves (air temperature typed by the recordist, method unknown, vs the insect's body temperature)
  allow under 2 °C from song rate. Small crickets reach 2.95 °C from the measured rate alone on train, the best
  case found with this measure.
- Not concluded: under 2 °C is not declared impossible. What was measured is one method (a per-species fit on an
  envelope-autocorrelation pulse rate, train recordings, leave-one-out) and one training intervention (the
  twins). Neither bounds rate-based reading in general, these labels, or what another model could reach.
  (Corrected 9 Dec 2026: an earlier version said this bounds rate-based reading with these labels.)
