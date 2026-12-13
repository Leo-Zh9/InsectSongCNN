# Spread: best and worst cases behind the averages

How far do the two networks of record stray from their headline averages? Far. The naming average of 78.8% covers
species from 0% to 100%, and the temperature average of 3.06 °C covers errors of 7 to 9 °C at the cold and hot ends.
No training; nothing here selects a network, pass or threshold.

- Code: `spread.py`. Numbers: `spread.json`. Set: fold-1 val, 794 recordings, 91 species, 59 recordists.
- Networks: NZ4 for naming, v3_s0 for temperature.
- Targets (`notes/DECISIONS.md`, E6): top-1 above 90% with every measurable species at 85% or above; temperature
  error well under 3 °C at every band.

## Naming (NZ4)

Top-1 78.8%, top-3 90.2%, top-5 92.6%.

| Top-1 per species | Species | Worst | Lowest tenth | Median | Best | At 85% or above |
|---|---|---|---|---|---|---|
| 5 or more val recordings | 43 | 0% | 56% | 86% | 100% | 22 |
| 20 or more val recordings | 16 | 0% | 61% | 90% | 100% | 11 |

The 16 species with 20 or more val recordings, lowest first:

| Species | Top-1 | Val recordings | Val recordists | Train recordings | Most often named as |
|---|---|---|---|---|---|
| *Eugryllodes escalerae* | 0% | 28 | 1 | 52 | *Eugryllodes pipiens* |
| *Chorthippus dorsatus* | 55% | 22 | 4 | 90 | *Myrmeleotettix maculatus* |
| *Dociostaurus jagoi* | 67% | 27 | 1 | 16 | *Chorthippus vagans* |
| *Euchorthippus elegantulus* | 76% | 29 | 2 | 76 | *Euchorthippus declivus* |
| *Platycleis intermedia* | 76% | 34 | 4 | 126 | *Platycleis sabulosa* |
| *Chorthippus biguttulus* | 87% | 23 | 3 | 543 | *Tettigonia cantans* |
| *Polionemobius taprobanense* | 88% | 26 | 1 | 21 | *Ruspolia nitidula* |
| *Gryllus bimaculatus* | 90% | 30 | 6 | 348 | *Acheta domesticus* |
| *Oecanthus dulcisonans* | 90% | 20 | 3 | 189 | *Oecanthus pellucens* |
| *Oecanthus pellucens* | 92% | 37 | 11 | 348 | *Decticus albifrons* |
| *Svercus palmetorum* | 93% | 27 | 2 | 130 | *Gryllus bimaculatus* |
| *Tettigonia viridissima* | 94% | 31 | 10 | 487 | *Nemobius sylvestris* |
| *Platycleis sabulosa* | 96% | 23 | 3 | 91 | *Platycleis albopunctata* |
| *Chorthippus vagans* | 100% | 25 | 3 | 220 | |
| *Eumodicogryllus bordigalensis* | 100% | 23 | 7 | 381 | |
| *Gryllus campestris* | 100% | 21 | 8 | 591 | |

*Eugryllodes escalerae* alone holds 28 of the 168 errors: with it right, top-1 reads 82.4%.

Accuracy follows the training recordings behind the true species:

| Train recordings of the species | Val species | Val recordings | Top-1 | Species-balanced top-1 |
|---|---|---|---|---|
| Under 20 | 5 | 44 | 61% | 30% |
| 20 to 49 | 13 | 80 | 78% | 68% |
| 50 to 99 | 28 | 203 | 66% | 66% |
| 100 to 199 | 20 | 158 | 84% | 80% |
| 200 or more | 25 | 309 | 88% | 86% |

Confidence tracks accuracy, so a caller can trade coverage for accuracy:

| Top probability at least | Share of recordings | Top-1 on them |
|---|---|---|
| 0.5 | 76% | 88% |
| 0.6 | 68% | 90% |
| 0.7 | 59% | 93% |
| 0.8 | 48% | 96% |
| 0.9 | 17% | 97% |

Per recordist with 5 or more recordings (13 recordists): worst 63%, median 80%, best 100%.

## Temperature (v3_s0)

Mean error 3.38 °C pooled and 3.06 °C with each recordist weighted equally. Always guessing the train mean gives
4.13 °C pooled.

| Error | Value |
|---|---|
| Median | 2.69 °C |
| 75th percentile | 4.81 °C |
| 90th percentile | 6.91 °C |
| 95th percentile | 8.25 °C |
| Worst recording | 17.0 °C |
| Within 1, 2, 3, 5 and 8 °C | 19%, 38%, 54%, 77% and 94% of recordings |

Val labels run from 9 to 40 °C; 90% lie between 16 and 31 °C. The error grows away from the middle, and the sign
shows a pull toward it:

| True temperature | Recordings | Recordists | Mean error | Mean signed error |
|---|---|---|---|---|
| Below 12 °C | 8 | 3 | 8.2 °C | +8.2 °C |
| 12 to 16 °C | 26 | 8 | 6.7 °C | +6.5 °C |
| 16 to 20 °C | 79 | 12 | 4.2 °C | +4.0 °C |
| 20 to 24 °C | 166 | 33 | 2.3 °C | +1.0 °C |
| 24 to 28 °C | 257 | 21 | 2.2 °C | −1.2 °C |
| 28 to 32 °C | 239 | 16 | 4.2 °C | −4.1 °C |
| 32 °C or above | 19 | 8 | 9.2 °C | −9.2 °C |

Per recordist with 5 or more recordings (13 recordists): best 1.9 °C, median 3.3 °C, worst 4.5 °C. Per species with
5 or more recordings (43 species): best 0.8 °C, median 3.4 °C, worst 7.7 °C.

## Limits

- 48 of the 91 val species have fewer than 5 val recordings, where one recording moves a species by 20 points or
  more. The floor counts only species with 20 or more.
- 48 val species have a single val recordist, and the lowest species above are mostly one recordist's. A low
  species can be one recordist's microphone or site.
- Every number is development evidence on one split.

## Reproduce

    uv run --offline python -I experiments/spread/spread.py
