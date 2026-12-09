## Reproduction

| network | top-1 | species-balanced top-1 | ECO-train top-1 |
|---|---|---|---|
| species_s0 | 70.4 | 60.7 |  |
| naming_s0 | 65.2 | 55.7 | 54.0 |
| v3_s0 | 54.7 | 44.4 | 47.8 |

## A. Per species (species_s0, eligible species: >= 5 val recordings)

| species | val n | val recordists | train n / recordists (fold-1 + ECO) | species_s0 top-1 [range] | naming_s0 | v3_s0 | species_s0 train top-1 (read) | v3_s0 train top-1 |
|---|---|---|---|---|---|---|---|---|
| Eugryllodes escalerae | 28 | 1 (one recordist) | 30 / 2 | 0.0  | 0.0 | 14.3 | 100.0 (10) | 100.0 |
| Acheta domesticus | 8 | 2 | 35 / 5 | 12.5 [0.0, 50.0] | 12.5 | 12.5 | 100.0 (10) | 90.0 |
| Omocestus panteli | 6 | 1 (one recordist) | 10 / 2 | 33.3  | 33.3 | 0.0 | 100.0 (10) | 90.0 |
| Chorthippus brunneus | 7 | 6 | 136 / 10 | 42.9 [0.0, 75.0] | 57.1 | 42.9 | 100.0 (10) | 90.0 |
| Eugryllodes pipiens | 18 | 2 | 75 / 3 | 50.0 [0.0, 52.9] | 66.7 | 33.3 | 100.0 (10) | 100.0 |
| Tessellana tessellata | 10 | 2 | 59 / 6 | 50.0 [25.0, 66.7] | 30.0 | 10.0 | 100.0 (10) | 90.0 |
| Gomphocerippus rufus | 6 | 2 | 34 / 6 | 50.0 [50.0, 50.0] | 0.0 | 0.0 | 100.0 (10) | 100.0 |
| Chorthippus apicalis | 15 | 2 | 9 / 4 | 53.3 [0.0, 57.1] | 46.7 | 46.7 | 100.0 (9) | 88.9 |
| Chorthippus dorsatus | 22 | 4 | 40 / 10 | 54.5 [50.0, 100.0] | 36.4 | 9.1 | 100.0 (10) | 100.0 |
| Euchorthippus elegantulus | 29 | 2 | 63 / 7 | 55.2 [0.0, 57.1] | 41.4 | 13.8 | 100.0 (7) | 100.0 |
| Pteronemobius lineolatus | 16 | 1 (one recordist) | 46 / 8 | 56.2  | 31.2 | 18.8 | 100.0 (10) | 100.0 |
| Gryllus bimaculatus | 30 | 6 | 169 / 11 | 60.0 [36.4, 100.0] | 60.0 | 40.0 | 100.0 (10) | 100.0 |
| Gryllotalpa vineae | 5 | 1 (one recordist) | 78 / 8 | 60.0  | 60.0 | 60.0 | 100.0 (10) | 100.0 |
| Platycleis falx | 8 | 1 (one recordist) | 73 / 7 | 62.5  | 62.5 | 62.5 | 100.0 (10) | 100.0 |
| Thyreonotus bidens | 14 | 1 (one recordist) | 16 / 1 | 64.3  | 85.7 | 14.3 | 100.0 (10) | 100.0 |
| Ruspolia nitidula | 12 | 7 | 122 / 9 | 66.7 [50.0, 100.0] | 66.7 | 66.7 | 100.0 (10) | 90.0 |
| Platycleis intermedia | 34 | 4 | 108 / 10 | 73.5 [0.0, 100.0] | 70.6 | 58.8 | 100.0 (10) | 90.0 |
| Dociostaurus jagoi | 27 | 1 (one recordist) | 10 / 3 | 74.1  | 48.1 | 44.4 | 100.0 (8) | 100.0 |
| Phaneroptera nana | 12 | 6 | 276 / 16 | 75.0 [33.3, 100.0] | 50.0 | 50.0 | 100.0 (10) | 100.0 |
| Tettigonia viridissima | 31 | 10 | 265 / 18 | 77.4 [50.0, 88.9] | 83.9 | 83.9 | 100.0 (10) | 100.0 |
| Bicolorana bicolor | 9 | 3 | 101 / 10 | 77.8 [0.0, 100.0] | 77.8 | 55.6 | 100.0 (10) | 90.0 |
| Euchorthippus declivus | 5 | 4 | 36 / 9 | 80.0 [50.0, 100.0] | 60.0 | 40.0 | 100.0 (10) | 100.0 |
| Nemobius sylvestris | 5 | 3 | 122 / 9 | 80.0 [0.0, 100.0] | 60.0 | 40.0 | 100.0 (10) | 100.0 |
| Tylopsis lilifolia | 5 | 2 | 50 / 6 | 80.0 [0.0, 100.0] | 0.0 | 0.0 | 100.0 (10) | 100.0 |
| Acheta hispanicus | 11 | 1 (one recordist) | 10 / 1 | 81.8  | 90.9 | 36.4 | 100.0 (10) | 100.0 |
| Conocephalus fuscus | 11 | 4 | 80 / 9 | 81.8 [0.0, 100.0] | 81.8 | 72.7 | 100.0 (10) | 100.0 |
| Gryllodes sigillatus | 11 | 1 (one recordist) | 15 / 5 | 81.8  | 81.8 | 81.8 | 100.0 (9) | 88.9 |
| Platycleis albopunctata | 11 | 4 | 236 / 9 | 81.8 [0.0, 100.0] | 72.7 | 63.6 | 100.0 (10) | 100.0 |
| Thyreonotus corsicus | 11 | 1 (one recordist) | 58 / 6 | 81.8  | 100.0 | 90.9 | 100.0 (10) | 100.0 |
| Chorthippus biguttulus | 23 | 3 | 269 / 11 | 82.6 [72.7, 100.0] | 82.6 | 60.9 | 100.0 (10) | 100.0 |
| Oecanthus dulcisonans | 20 | 3 | 74 / 7 | 85.0 [50.0, 90.9] | 90.0 | 70.0 | 100.0 (10) | 100.0 |
| Pseudochorthippus parallelus | 14 | 7 | 145 / 12 | 85.7 [50.0, 100.0] | 85.7 | 85.7 | 100.0 (10) | 100.0 |
| Oecanthus pellucens | 37 | 11 | 142 / 12 | 86.5 [72.7, 95.0] | 83.8 | 83.8 | 100.0 (10) | 100.0 |
| Svercus palmetorum | 27 | 2 | 72 / 5 | 88.9 [87.0, 100.0] | 92.6 | 70.4 | 100.0 (10) | 100.0 |
| Decticus albifrons | 10 | 4 | 177 / 6 | 90.0 [0.0, 100.0] | 80.0 | 70.0 | 100.0 (10) | 100.0 |
| Gryllus campestris | 21 | 8 | 372 / 13 | 90.5 [58.3, 100.0] | 85.7 | 90.5 | 100.0 (10) | 100.0 |
| Platycleis sabulosa | 23 | 3 | 75 / 6 | 91.3 [0.0, 100.0] | 69.6 | 73.9 | 100.0 (10) | 100.0 |
| Natula averni | 13 | 1 (one recordist) | 58 / 4 | 92.3  | 100.0 | 100.0 | 100.0 (10) | 100.0 |
| Pteronemobius heydenii | 13 | 4 | 198 / 10 | 92.3 [87.5, 100.0] | 76.9 | 69.2 | 100.0 (10) | 100.0 |
| Polionemobius taprobanense | 26 | 1 (one recordist) | 11 / 2 | 100.0  | 73.1 | 69.2 | 100.0 (10) | 100.0 |
| Chorthippus vagans | 25 | 3 | 84 / 9 | 100.0 [100.0, 100.0] | 96.0 | 100.0 | 100.0 (10) | 100.0 |
| Eumodicogryllus bordigalensis | 23 | 7 | 175 / 9 | 100.0 [100.0, 100.0] | 95.7 | 91.3 | 100.0 (10) | 100.0 |
| Chorthippus mollis | 5 | 1 (one recordist) | 201 / 9 | 100.0  | 100.0 | 100.0 | 100.0 (10) | 90.0 |

species_s0: train subsample top-1 99.9, 1890 train recordings read over 203 species; under 90% on train: 0 species (). Share of val errors in them: 0.0 [0.0, 0.0] (without Poveda 0.0); share of val recordings in them 0.0.

v3_s0: train subsample top-1 96.0, 2088 train recordings read over 203 species; under 90% on train: 17 species (Acrometopa servillea, Barbitistes serricauda, Chorthippus apicalis, Conocephalus concolor, Ephippiger terrestris, Gryllodes sigillatus, Leptophyes boscii, Montana stricta, Omocestus raymondi, Platycleis escalerai, Poecilimon laevissimus, Poecilimon obesus, Poecilimon schmidtii, Poecilimon thoracicus, Pycnogaster inermis, Stethophyma grossum, Tessellana orina). Share of val errors in them: 3.9 [1.5, 6.1] (without Poveda 4.0); share of val recordings in them 3.8.

Per-species changes over the eligible species (description): naming_s0 vs v3_s0: 25 higher, 14 equal, 4 lower; species_s0 vs naming_s0: 21 higher, 13 equal, 9 lower; species_s0 vs v3_s0: 29 higher, 10 equal, 4 lower.

## B. Recordist-balanced top-1 by train coverage

### By train recordists

| network | population | 1 | 2 | 3-4 | 5-7 | 8+ | 8+ - 1 | label |
|---|---|---|---|---|---|---|---|---|
| species_s0 | all | 74.0 [50.0, 100.0] (n 28, 5 sp, 3 rec) | 46.1 [6.2, 100.0] (n 84, 13 sp, 5 rec) | 15.8 [0.0, 35.7] (n 88, 12 sp, 12 rec) | 48.9 [26.3, 71.9] (n 192, 23 sp, 15 rec) | 80.8 [71.6, 88.9] (n 402, 38 sp, 49 rec) | +6.8 [-20.6, +33.9] | description (range includes zero) |
| species_s0 | without_poveda | 75.0 [50.0, 100.0] (n 3, 3 sp, 2 rec) | 53.1 [0.0, 100.0] (n 40, 7 sp, 4 rec) | 10.9 [0.0, 32.3] (n 17, 10 sp, 11 rec) | 46.7 [23.7, 70.9] (n 71, 20 sp, 14 rec) | 80.9 [71.5, 89.2] (n 220, 36 sp, 48 rec) | +5.9 [-25.5, +36.2] |  |
| naming_s0 | all | 20.2 [0.0, 81.0] (n 46, 6 sp, 4 rec) | 43.3 [14.9, 69.9] (n 215, 24 sp, 10 rec) | 59.8 [45.9, 73.8] (n 264, 39 sp, 36 rec) | 74.4 [62.6, 85.2] (n 238, 21 sp, 38 rec) | 74.1 [45.0, 98.6] (n 31, 1 sp, 10 rec) | +53.8 [-3.5, +91.7] | description (an end bin holds one species; range includes zero) |
| naming_s0 | without_poveda | 0.0 [0.0, 0.0] (n 4, 4 sp, 3 rec) | 42.2 [14.1, 72.0] (n 58, 13 sp, 9 rec) | 59.5 [45.1, 73.4] (n 130, 37 sp, 35 rec) | 74.5 [62.0, 85.8] (n 149, 21 sp, 37 rec) | 72.2 [40.0, 100.0] (n 10, 1 sp, 9 rec) | +72.2 [+40.0, +100.0] |  |
| naming_s0 | eco_train | 18.5 [3.3, 40.0] (n 56, 3 sp, 6 rec) | 50.9 [35.7, 65.6] (n 249, 15 sp, 18 rec) | 42.9 [30.2, 56.1] (n 1359, 42 sp, 27 rec) | 51.2 [37.0, 64.6] (n 1083, 28 sp, 25 rec) | 52.0 [26.5, 78.1] (n 140, 1 sp, 9 rec) | +33.5 [+2.9, +67.3] |  |
| v3_s0 | all | 7.1 [0.0, 28.6] (n 46, 6 sp, 4 rec) | 22.8 [6.7, 39.8] (n 215, 24 sp, 10 rec) | 50.6 [37.3, 64.8] (n 264, 39 sp, 36 rec) | 62.9 [49.0, 76.0] (n 238, 21 sp, 38 rec) | 79.0 [50.0, 100.0] (n 31, 1 sp, 10 rec) | +71.9 [+40.0, +100.0] | description (an end bin holds one species) |
| v3_s0 | without_poveda | 0.0 [0.0, 0.0] (n 4, 4 sp, 3 rec) | 19.9 [3.3, 37.7] (n 58, 13 sp, 9 rec) | 50.6 [35.8, 64.3] (n 130, 37 sp, 35 rec) | 62.9 [49.0, 76.5] (n 149, 21 sp, 37 rec) | 77.8 [50.0, 100.0] (n 10, 1 sp, 9 rec) | +77.8 [+50.0, +100.0] |  |
| v3_s0 | eco_train | 14.7 [0.0, 36.7] (n 56, 3 sp, 6 rec) | 45.3 [29.1, 61.4] (n 249, 15 sp, 18 rec) | 39.8 [28.4, 51.9] (n 1359, 42 sp, 27 rec) | 46.6 [33.7, 59.9] (n 1083, 28 sp, 25 rec) | 40.6 [16.7, 67.9] (n 140, 1 sp, 9 rec) | +25.8 [+3.3, +52.8] |  |

### By train recordings

| network | population | <20 | 20-49 | 50-99 | 100+ | 100+ - <20 | label |
|---|---|---|---|---|---|---|---|
| species_s0 | all | 32.1 [4.1, 61.0] (n 130, 17 sp, 9 rec) | 48.2 [23.5, 73.3] (n 113, 19 sp, 12 rec) | 57.5 [37.2, 76.4] (n 234, 28 sp, 18 rec) | 79.0 [68.6, 88.2] (n 317, 27 sp, 45 rec) | +47.0 [+15.7, +77.5] | finding |
| species_s0 | without_poveda | 27.7 [2.5, 60.7] (n 57, 12 sp, 8 rec) | 49.5 [23.1, 75.0] (n 42, 14 sp, 11 rec) | 56.1 [36.0, 76.0] (n 55, 23 sp, 17 rec) | 79.0 [68.3, 88.4] (n 197, 27 sp, 44 rec) | +51.3 [+16.4, +80.2] |  |
| naming_s0 | all | 31.5 [6.9, 57.1] (n 161, 20 sp, 11 rec) | 55.7 [36.8, 74.2] (n 211, 31 sp, 23 rec) | 77.4 [64.8, 88.2] (n 282, 26 sp, 33 rec) | 70.2 [55.6, 84.1] (n 140, 14 sp, 29 rec) | +38.7 [+11.0, +66.1] | finding |
| naming_s0 | without_poveda | 29.0 [2.4, 57.1] (n 60, 15 sp, 10 rec) | 56.0 [36.5, 74.6] (n 71, 24 sp, 22 rec) | 77.4 [64.2, 89.1] (n 122, 23 sp, 32 rec) | 69.7 [54.2, 83.4] (n 98, 14 sp, 28 rec) | +40.6 [+10.6, +67.6] |  |
| naming_s0 | eco_train | 20.1 [7.2, 33.7] (n 190, 9 sp, 13 rec) | 44.8 [31.2, 59.0] (n 926, 39 sp, 22 rec) | 54.9 [40.5, 69.0] (n 763, 25 sp, 23 rec) | 59.5 [43.9, 74.4] (n 1008, 16 sp, 21 rec) | +39.4 [+21.7, +56.9] |  |
| v3_s0 | all | 28.7 [5.5, 54.8] (n 161, 20 sp, 11 rec) | 42.0 [23.1, 60.3] (n 211, 31 sp, 23 rec) | 68.3 [55.1, 80.7] (n 282, 26 sp, 33 rec) | 60.1 [43.7, 75.7] (n 140, 14 sp, 29 rec) | +31.3 [-0.8, +58.3] | description (range includes zero) |
| v3_s0 | without_poveda | 28.7 [2.0, 55.8] (n 60, 15 sp, 10 rec) | 42.1 [22.8, 62.0] (n 71, 24 sp, 22 rec) | 68.2 [53.7, 81.5] (n 122, 23 sp, 32 rec) | 59.3 [42.6, 74.9] (n 98, 14 sp, 28 rec) | +30.6 [-2.4, +61.9] |  |
| v3_s0 | eco_train | 14.7 [6.8, 23.1] (n 190, 9 sp, 13 rec) | 39.0 [26.7, 52.2] (n 926, 39 sp, 22 rec) | 54.8 [41.5, 68.1] (n 763, 25 sp, 23 rec) | 59.8 [45.7, 73.9] (n 1008, 16 sp, 21 rec) | +45.1 [+29.4, +60.6] |  |

### 2x2 (median split over val species), description

| network | cell | top-1 [range] | n | species |
|---|---|---|---|---|
| species_s0 | recordists <= 6, recordings <= 60 | 24.4 [7.9, 43.6] | 243 | 38 |
| species_s0 | recordists <= 6, recordings > 60 | 64.7 [38.3, 90.0] | 84 | 9 |
| species_s0 | recordists > 6, recordings <= 60 | 83.2 [65.2, 100.0] | 51 | 8 |
| species_s0 | recordists > 6, recordings > 60 | 79.4 [69.9, 88.0] | 416 | 36 |
| naming_s0 | recordists <= 3, recordings <= 44 | 31.4 [12.2, 52.4] | 251 | 34 |
| naming_s0 | recordists <= 3, recordings > 44 | 74.7 [55.6, 91.4] | 176 | 17 |
| naming_s0 | recordists > 3, recordings <= 44 | 56.6 [33.7, 78.8] | 85 | 13 |
| naming_s0 | recordists > 3, recordings > 44 | 76.8 [65.8, 86.8] | 282 | 27 |
| v3_s0 | recordists <= 3, recordings <= 44 | 16.9 [3.6, 34.5] | 251 | 34 |
| v3_s0 | recordists <= 3, recordings > 44 | 67.7 [48.8, 84.4] | 176 | 17 |
| v3_s0 | recordists > 3, recordings <= 44 | 54.0 [31.2, 77.5] | 85 | 13 |
| v3_s0 | recordists > 3, recordings > 44 | 62.5 [49.0, 75.2] | 282 | 27 |

## C. Confusion (description)

### species_s0: 235 val errors

Recordist-balanced top-1 70.5 [61.0, 80.1], genus 76.4 [67.2, 85.4], family 87.3 [79.8, 94.1]. Errors within the true genus: 18.7 [12.1, 22.9]; within the family: 71.9 [61.6, 75.2].

| true | predicted | recordings | recordists | same genus |
|---|---|---|---|---|
| Eugryllodes escalerae | Eugryllodes pipiens | 10 | 1 | yes |
| Eugryllodes escalerae | Gryllus bimaculatus | 6 | 1 | no |
| Eugryllodes escalerae | Gryllus campestris | 6 | 1 | no |
| Eugryllodes pipiens | Oecanthus pellucens | 6 | 1 | no |
| Gryllus bimaculatus | Gryllus campestris | 6 | 2 | yes |
| Chorthippus apicalis | Omocestus rufipes | 4 | 2 | no |
| Chorthippus dorsatus | Myrmeleotettix maculatus | 4 | 1 | no |
| Dociostaurus jagoi | Pseudochorthippus parallelus | 4 | 1 | no |
| Euchorthippus elegantulus | Chorthippus brunneus | 4 | 1 | no |
| Euchorthippus elegantulus | Euchorthippus declivus | 4 | 2 | yes |
| Platycleis intermedia | Platycleis sabulosa | 4 | 1 | yes |
| Acheta domesticus | Svercus palmetorum | 3 | 1 | no |
| Tettigonia viridissima | Platycleis sabulosa | 3 | 1 | no |

### naming_s0: 276 val errors

Recordist-balanced top-1 67.9 [58.2, 78.1], genus 74.5 [65.0, 83.7], family 87.8 [79.9, 94.7]. Errors within the true genus: 21.7 [10.7, 26.2]; within the family: 71.0 [54.7, 76.7].

| true | predicted | recordings | recordists | same genus |
|---|---|---|---|---|
| Eugryllodes escalerae | Gryllus campestris | 12 | 1 | no |
| Euchorthippus elegantulus | Euchorthippus declivus | 10 | 2 | yes |
| Eugryllodes escalerae | Eugryllodes pipiens | 10 | 1 | yes |
| Dociostaurus jagoi | Chorthippus vagans | 8 | 1 | no |
| Gryllus bimaculatus | Gryllus campestris | 8 | 1 | yes |
| Polionemobius taprobanense | Gampsocleis glabra | 7 | 1 | no |
| Chorthippus apicalis | Omocestus rufipes | 5 | 1 | no |
| Chorthippus dorsatus | Myrmeleotettix maculatus | 5 | 1 | no |
| Platycleis intermedia | Platycleis sabulosa | 5 | 1 | yes |
| Pteronemobius lineolatus | Tarbinskiellus portentosus | 5 | 1 | no |
| Anonconotus alpinus | Poecilimon jonicus | 4 | 1 | no |
| Chorthippus dorsatus | Pseudochorthippus parallelus | 4 | 2 | no |
| Eugryllodes escalerae | Omocestus rufipes | 4 | 1 | no |
| Tylopsis lilifolia | Isophya rhodopensis | 4 | 1 | no |
| Acheta domesticus | Gryllodinus kerkennensis | 3 | 1 | no |
| Acheta domesticus | Pholidoptera littoralis | 3 | 1 | no |
| Dociostaurus jagoi | Chorthippus mollis | 3 | 1 | no |
| Euchorthippus elegantulus | Chorthippus brunneus | 3 | 1 | no |
| Gryllus campestris | Gryllus bimaculatus | 3 | 3 | yes |
| Oecanthus pellucens | Oecanthus dulcisonans | 3 | 2 | yes |
| Platycleis sabulosa | Platycleis intermedia | 3 | 1 | yes |
| Tessellana tessellata | Antaxius spinibrachius | 3 | 1 | no |
| Tessellana tessellata | Metrioptera brachyptera | 3 | 1 | no |

## F. Confidence against accuracy (description)

| network | population | ECE (15 bins) | mean confidence | top-1 | recordist top-1 at most confident 50% | 75% | 100% |
|---|---|---|---|---|---|---|---|
| species_s0 | all | 6.3 [4.9, 15.0] | 64.8 | 70.4 | 90.9 [77.1, 97.8] | 82.5 [73.3, 91.1] | 70.5 [61.0, 80.1] |
| naming_s0 | all | 6.0 [3.9, 14.8] | 59.5 | 65.2 | 89.0 [79.6, 97.2] | 79.5 [70.5, 90.5] | 67.9 [58.2, 78.1] |
| v3_s0 | all | 5.1 [4.7, 12.3] | 53.9 | 54.7 | 83.0 [71.9, 93.4] | 67.9 [55.5, 80.8] | 55.2 [44.3, 66.5] |
| species_s0 | without_poveda | 9.0 [6.5, 16.5] | 62.1 | 70.1 | 87.3 [75.6, 98.1] | 82.7 [72.7, 91.5] | 70.5 [60.6, 79.8] |
| naming_s0 | without_poveda | 6.9 [5.3, 17.1] | 58.4 | 65.0 | 89.6 [78.9, 98.1] | 80.0 [69.7, 91.2] | 68.0 [57.5, 77.6] |
| v3_s0 | without_poveda | 5.5 [5.5, 13.7] | 56.9 | 57.3 | 84.9 [72.2, 94.3] | 70.8 [57.0, 83.6] | 55.2 [43.7, 65.5] |

Paired ECE differences (points): species_s0 - naming_s0: +0.3 [-2.4, +3.3]; species_s0 - v3_s0: +1.2 [-2.8, +5.7]; naming_s0 - v3_s0: +0.9 [-3.9, +5.3]

Reliability species_s0 (all val):

| confidence | n | mean confidence | top-1 | top-1 minus confidence |
|---|---|---|---|---|
| 0.0 to 0.2 | 69 | 13.1 | 26.1 | +13.0  |
| 0.2 to 0.3 | 53 | 24.3 | 34.0 | +9.7  |
| 0.3 to 0.4 | 68 | 35.0 | 42.6 | +7.7  |
| 0.4 to 0.5 | 48 | 44.5 | 58.3 | +13.8  |
| 0.5 to 0.6 | 51 | 54.6 | 62.7 | +8.1  |
| 0.6 to 0.7 | 70 | 65.4 | 75.7 | +10.3  |
| 0.7 to 0.8 | 87 | 74.9 | 75.9 | +0.9  |
| 0.8 to 0.9 | 196 | 86.3 | 90.3 | +4.0  |
| 0.9 to 1.0 | 152 | 91.8 | 90.8 | -1.0  |

Reliability naming_s0 (all val):

| confidence | n | mean confidence | top-1 | top-1 minus confidence |
|---|---|---|---|---|
| 0.0 to 0.2 | 106 | 14.5 | 23.6 | +9.1  |
| 0.2 to 0.3 | 63 | 25.2 | 42.9 | +17.7  |
| 0.3 to 0.4 | 82 | 35.3 | 43.9 | +8.6  |
| 0.4 to 0.5 | 71 | 45.2 | 50.7 | +5.5  |
| 0.5 to 0.6 | 48 | 54.8 | 60.4 | +5.6  |
| 0.6 to 0.7 | 56 | 64.9 | 60.7 | -4.2  |
| 0.7 to 0.8 | 69 | 75.6 | 85.5 | +9.9  |
| 0.8 to 0.9 | 178 | 86.3 | 88.2 | +1.9  |
| 0.9 to 1.0 | 121 | 92.0 | 95.0 | +3.0  |

Reliability v3_s0 (all val):

| confidence | n | mean confidence | top-1 | top-1 minus confidence |
|---|---|---|---|---|
| 0.0 to 0.2 | 98 | 15.3 | 10.2 | -5.1  |
| 0.2 to 0.3 | 113 | 24.5 | 23.9 | -0.6  |
| 0.3 to 0.4 | 97 | 34.9 | 42.3 | +7.3  |
| 0.4 to 0.5 | 94 | 44.9 | 50.0 | +5.1  |
| 0.5 to 0.6 | 71 | 54.8 | 66.2 | +11.4  |
| 0.6 to 0.7 | 54 | 65.3 | 61.1 | -4.2  |
| 0.7 to 0.8 | 60 | 75.0 | 73.3 | -1.7  |
| 0.8 to 0.9 | 70 | 85.3 | 75.7 | -9.6  |
| 0.9 to 1.0 | 137 | 95.4 | 96.4 | +1.0  |

