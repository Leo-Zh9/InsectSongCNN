# Diversity read: tables

Ranges are 95% recordist-bootstrap ranges (2,000 draws). Contrasts in points.

## Part 1: stratified contrasts

| contrast | network | all val | without Poveda | label |
|---|---|---|---|---|
| D: more effective recordists at fixed recordings | species_s0 | +13.4 [-1.4, +31.9] | +13.7 [-3.5, +34.1] | description (range includes zero) |
| D: more effective recordists at fixed recordings | naming_s0 | +15.5 [+1.5, +30.9] | +18.2 [+2.3, +34.0] | second network |
| Q: more recordings at fixed effective recordists | species_s0 | +15.7 [-0.5, +32.7] | +19.0 [-0.1, +35.9] | description (range includes zero) |
| Q: more recordings at fixed effective recordists | naming_s0 | +24.3 [+6.2, +41.4] | +25.5 [+4.7, +44.0] | second network |
| D, eligible species, species-balanced | species_s0 | +2.3 [-10.4, +24.3] | +1.8 [-15.3, +30.2] | description (range includes zero) |
| D, eligible species, species-balanced | naming_s0 | +13.3 [-2.1, +36.3] | +24.1 [+6.9, +41.0] | second network |
| Q, eligible species, species-balanced | species_s0 | +12.0 [-0.9, +28.1] | +21.6 [+5.0, +31.4] | description (range includes zero) |
| Q, eligible species, species-balanced | naming_s0 | +52.5 [+24.9, +61.1] | +43.3 [+20.9, +66.3] | second network |
| top minus bottom tertile of effective recordists, unstratified | species_s0 | +45.8 [+20.8, +69.2] | +47.2 [+20.7, +71.3] | finding |
| top minus bottom tertile of effective recordists, unstratified | naming_s0 | +26.7 [+3.8, +50.5] | +27.9 [+2.9, +55.3] | second network |
| recordings 100+ minus <20, unstratified | species_s0 | +47.0 [+15.7, +77.5] | +51.3 [+16.4, +80.2] | finding |
| recordings 100+ minus <20, unstratified | naming_s0 | +38.7 [+11.0, +66.1] | +40.6 [+10.6, +67.6] | second network |
| val recordings above 48 kHz minus those at 44.1/48 kHz | species_s0 | +3.8 [-14.0, +21.6] | +3.9 [-15.2, +22.0] | description (range includes zero; sign differs in the second network) |
| val recordings above 48 kHz minus those at 44.1/48 kHz | naming_s0 | -14.5 [-33.3, +4.1] | -14.7 [-33.8, +4.4] | second network |

### Per band (all val; cells: species / val recordings / val recordists)

species_s0, contrast D (bands of train recordings):

| band | above minus rest | above | rest |
|---|---|---|---|
| <20 | -5.5 [-37.2, +37.5] | 8 / 66 / 7 | 9 / 64 / 6 |
| 20-49 | +43.5 [+16.0, +74.8] | 9 / 58 / 10 | 10 / 55 / 6 |
| 50-99 | +3.1 [-29.3, +38.7] | 14 / 127 / 14 | 14 / 107 / 9 |
| 100+ | +12.4 [-4.0, +28.9] | 13 / 170 / 36 | 14 / 147 / 23 |

species_s0, contrast Q (bands of effective recordists):

| band | above minus rest | above | rest |
|---|---|---|---|
| <2.04 | +11.0 [-31.5, +50.4] | 15 / 97 / 10 | 15 / 103 / 6 |
| 2.04-3.68 | +34.5 [+8.6, +59.2] | 15 / 177 / 19 | 16 / 97 / 11 |
| >=3.68 | +1.5 [-15.8, +20.4] | 15 / 216 / 40 | 15 / 104 / 17 |

naming_s0, contrast D (bands of train recordings):

| band | above minus rest | above | rest |
|---|---|---|---|
| <20 | -12.7 [-43.1, +25.2] | 10 / 71 / 11 | 10 / 90 / 4 |
| 20-49 | +50.8 [+29.5, +74.2] | 15 / 86 / 20 | 16 / 125 / 8 |
| 50-99 | +7.5 [-18.1, +34.5] | 13 / 167 / 28 | 13 / 115 / 12 |
| 100+ | +16.5 [-8.9, +40.9] | 7 / 73 / 24 | 7 / 67 / 14 |

naming_s0, contrast Q (bands of effective recordists):

| band | above minus rest | above | rest |
|---|---|---|---|
| <1.73 | +32.4 [-10.6, +70.3] | 15 / 113 / 10 | 15 / 107 / 6 |
| 1.73-2.33 | +21.7 [-5.7, +50.1] | 15 / 156 / 20 | 15 / 81 / 12 |
| >=2.33 | +18.9 [-1.4, +39.3] | 14 / 207 / 38 | 17 / 130 / 21 |

Balance of the stratified cells (mean over bands of above minus rest, in doublings; all val species):

| network | contrast | gap in effective recordists | gap in train recordings |
|---|---|---|---|
| species_s0 | D | +1.07 | +0.13 |
| species_s0 | Q | +0.08 | +1.93 |
| naming_s0 | D | +0.81 | -0.04 |
| naming_s0 | Q | +0.05 | +2.04 |

Recordist-balanced top-1 by the val recording's native rate (all val):

| network | 44.1/48 kHz | above 48 kHz |
|---|---|---|
| species_s0 | 68.9 [56.6, 81.1] | 72.7 [57.8, 85.9] |
| naming_s0 | 73.5 [61.6, 85.1] | 59.0 [42.5, 74.3] |

## Part 1: logistic model (log-odds per doubling; rate_common per 0/1 step)

| model | term | network | all val | without Poveda | label |
|---|---|---|---|---|---|
| full | x_n | species_s0 | +0.29 [+0.06, +0.75] | +0.32 [-0.02, +0.84] | finding |
| full | x_n | naming_s0 | +0.38 [+0.06, +0.67] | +0.30 [-0.01, +0.74] | second network |
| full | x_eff | species_s0 | +0.05 [-0.34, +0.67] | -0.03 [-0.49, +0.77] | description (range includes zero; sign differs without Poveda; sign differs in the second network) |
| full | x_eff | naming_s0 | -0.01 [-0.26, +1.32] | +0.53 [-0.09, +1.50] | second network |
| full | common | species_s0 | -0.18 [-0.69, +0.35] | -0.39 [-0.80, +0.51] | description (range includes zero) |
| full | common | naming_s0 | -0.33 [-0.92, +0.17] | -0.44 [-1.07, +0.18] | second network |
| count_only | x_n | species_s0 | +0.29 [-0.01, +0.82] | +0.27 [-0.08, +0.92] | description (range includes zero) |
| count_only | x_n | naming_s0 | +0.37 [+0.12, +0.64] | +0.32 [+0.07, +0.71] | second network |
| eff_only | x_eff | species_s0 | +0.38 [-0.24, +1.06] | +0.30 [-0.36, +1.17] | description (range includes zero) |
| eff_only | x_eff | naming_s0 | +0.25 [+0.01, +1.27] | +0.70 [-0.00, +1.42] | second network |
| full_share | share | species_s0 | -0.32 [-2.44, +0.82] | -1.25 [-2.85, +1.00] | description (range includes zero) |
| full_share | share | naming_s0 | -0.50 [-1.46, +0.66] | -0.73 [-1.68, +0.46] | second network |
| full_balanced | x_n | species_s0 | +0.42 [-0.10, +0.95] | +0.43 [-0.09, +0.98] | description (range includes zero) |
| full_balanced | x_n | naming_s0 | +0.36 [-0.10, +0.79] | +0.36 [-0.10, +0.81] | second network |
| full_balanced | x_eff | species_s0 | +0.76 [-0.04, +1.76] | +0.80 [-0.02, +1.79] | description (range includes zero) |
| full_balanced | x_eff | naming_s0 | +0.88 [-0.19, +2.11] | +0.93 [-0.25, +2.24] | second network |
| full_balanced | common | species_s0 | +0.37 [-0.63, +1.51] | +0.39 [-0.59, +1.52] | description (range includes zero; sign differs in the second network) |
| full_balanced | common | naming_s0 | -0.56 [-1.63, +0.44] | -0.55 [-1.61, +0.45] | second network |

## Part 1: how far the predictors move together

| population, network | species | r of logs over species | r over val recordings | variance inflation | median split (both high / count only / effective only / both low) | rate_common share | r(rate_common, high-rate) |
|---|---|---|---|---|---|---|---|
| all, species_s0 | 91 | 0.526 | 0.602 | 1.568 | 30 / 15 / 15 / 31 | 0.369 | 0.283 |
| all, naming_s0 | 91 | 0.248 | 0.28 | 1.085 | 23 / 21 / 22 / 25 | 0.283 | 0.726 |
| no_poveda, species_s0 | 76 | 0.463 | 0.523 | 1.376 | 25 / 13 / 13 / 25 | 0.496 | 0.24 |
| no_poveda, naming_s0 | 76 | 0.183 | 0.285 | 1.088 | 18 / 20 / 20 / 18 | 0.533 | 0.726 |

## Part 1: per val species

Train columns: combined (fold-1 train plus ECO-train), then fold-1 train alone in brackets. Top-1 only for species with 5 or more val recordings; * marks one val recordist.

| species | recordings | recordists | effective recordists | top recordist share | dates | sites | 44.1/48 kHz share | val n | val recordists | species_s0 | naming_s0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gryllus campestris | 372 (178) | 13 (7) | 5.80 (3.35) | 0.29 (0.37) | 151 (80) | 69 (52) | 0.62 (0.24) | 21 | 8 | 90.5 | 85.7 |
| Phaneroptera nana | 276 (224) | 16 (6) | 3.38 (2.29) | 0.44 (0.55) | 129 (100) | 72 (64) | 0.13 (0.08) | 12 | 6 | 75.0 | 50.0 |
| Chorthippus biguttulus | 269 (221) | 11 (7) | 2.17 (1.51) | 0.66 (0.80) | 99 (81) | 70 (57) | 0.21 (0.11) | 23 | 3 | 82.6 | 82.6 |
| Tettigonia viridissima | 265 (125) | 18 (9) | 5.87 (3.63) | 0.24 (0.34) | 144 (68) | 78 (66) | 0.39 (0.10) | 31 | 10 | 77.4 | 83.9 |
| Platycleis albopunctata | 236 (154) | 9 (4) | 4.16 (2.33) | 0.39 (0.60) | 117 (87) | 103 (86) | 0.29 (0.07) | 11 | 4 | 81.8 | 72.7 |
| Chorthippus mollis | 201 (169) | 9 (5) | 2.04 (1.48) | 0.68 (0.81) | 80 (72) | 51 (46) | 0.10 (0.07) | 5 | 1* | 100.0 | 100.0 |
| Pteronemobius heydenii | 198 (132) | 10 (3) | 3.75 (1.86) | 0.44 (0.67) | 66 (45) | 46 (35) | 0.37 (0.14) | 13 | 4 | 92.3 | 76.9 |
| Metrioptera saussuriana | 190 (121) | 9 (4) | 4.56 (2.54) | 0.33 (0.52) | 49 (28) | 43 (29) | 0.29 (0.07) | 1 | 1* |  |  |
| Decticus albifrons | 177 (109) | 6 (3) | 3.68 (1.86) | 0.43 (0.70) | 59 (37) | 47 (37) | 0.17 (0.06) | 10 | 4 | 90.0 | 80.0 |
| Eumodicogryllus bordigalensis | 175 (68) | 9 (3) | 5.13 (2.70) | 0.34 (0.43) | 99 (41) | 58 (41) | 0.63 (0.23) | 23 | 7 | 100.0 | 95.7 |
| Gryllus bimaculatus | 169 (84) | 11 (6) | 3.87 (2.76) | 0.41 (0.51) | 95 (50) | 47 (37) | 0.56 (0.18) | 30 | 6 | 60.0 | 60.0 |
| Uromenus rugosicollis | 155 (113) | 7 (3) | 3.03 (1.93) | 0.49 (0.67) | 67 (44) | 27 (24) | 0.28 (0.07) | 2 | 1* |  |  |
| Roeseliana roeselii | 153 (106) | 10 (7) | 4.04 (2.65) | 0.39 (0.56) | 67 (55) | 48 (32) | 0.24 (0.15) | 1 | 1* |  |  |
| Decticus verrucivorus | 146 (109) | 11 (6) | 4.83 (3.01) | 0.31 (0.41) | 62 (48) | 48 (37) | 0.34 (0.31) | 4 | 3 |  |  |
| Pseudochorthippus parallelus | 145 (78) | 12 (7) | 5.37 (2.58) | 0.31 (0.58) | 67 (43) | 59 (43) | 0.48 (0.22) | 14 | 7 | 85.7 | 85.7 |
| Oecanthus pellucens | 142 (90) | 12 (5) | 5.08 (2.56) | 0.34 (0.53) | 91 (58) | 48 (43) | 0.51 (0.30) | 37 | 11 | 86.5 | 83.8 |
| Chorthippus brunneus | 136 (96) | 10 (6) | 3.45 (1.95) | 0.48 (0.69) | 75 (53) | 48 (36) | 0.35 (0.17) | 7 | 6 | 42.9 | 57.1 |
| Tettigonia cantans | 132 (104) | 11 (5) | 3.91 (2.63) | 0.40 (0.51) | 59 (50) | 37 (32) | 0.34 (0.31) | 4 | 3 |  |  |
| Omocestus rufipes | 125 (31) | 8 (3) | 3.64 (2.13) | 0.38 (0.48) | 60 (16) | 44 (14) | 0.60 (0.48) | 2 | 2 |  |  |
| Nemobius sylvestris | 122 (51) | 9 (4) | 5.18 (2.48) | 0.28 (0.49) | 65 (26) | 35 (18) | 0.49 (0.23) | 5 | 3 | 80.0 | 60.0 |
| Ruspolia nitidula | 122 (46) | 9 (4) | 5.40 (2.52) | 0.29 (0.52) | 61 (34) | 19 (17) | 0.39 (0.11) | 12 | 7 | 66.7 | 66.7 |
| Pholidoptera femorata | 118 (106) | 8 (5) | 2.42 (1.98) | 0.61 (0.68) | 58 (51) | 37 (35) | 0.00 (0.00) | 2 | 1* |  |  |
| Roeseliana azami | 115 (89) | 5 (2) | 1.64 (1.02) | 0.77 (0.99) | 48 (44) | 13 (10) | 0.09 (0.00) | 1 | 1* |  |  |
| Platycleis affinis | 112 (78) | 10 (4) | 3.31 (1.86) | 0.49 (0.70) | 68 (47) | 46 (40) | 0.31 (0.05) | 2 | 1* |  |  |
| Platycleis intermedia | 108 (65) | 10 (3) | 3.65 (1.73) | 0.43 (0.71) | 61 (43) | 51 (46) | 0.31 (0.08) | 34 | 4 | 73.5 | 70.6 |
| Bicolorana bicolor | 101 (76) | 10 (5) | 4.57 (2.92) | 0.33 (0.43) | 43 (35) | 21 (17) | 0.22 (0.17) | 9 | 3 | 77.8 | 77.8 |
| Sepiana sepium | 100 (64) | 9 (4) | 4.62 (2.60) | 0.30 (0.47) | 51 (35) | 37 (29) | 0.39 (0.09) | 1 | 1* |  |  |
| Saga hellenica | 88 (88) | 2 (2) | 1.20 (1.20) | 0.91 (0.91) | 11 (11) | 10 (10) | 0.00 (0.00) | 1 | 1* |  |  |
| Leptophyes punctatissima | 85 (73) | 8 (4) | 3.04 (2.32) | 0.51 (0.59) | 32 (26) | 24 (23) | 0.18 (0.20) | 1 | 1* |  |  |
| Chorthippus vagans | 84 (40) | 9 (5) | 5.48 (3.11) | 0.24 (0.47) | 43 (26) | 32 (22) | 0.39 (0.30) | 25 | 3 | 100.0 | 96.0 |
| Stauroderus scalaris | 83 (51) | 9 (4) | 5.44 (2.68) | 0.29 (0.47) | 35 (23) | 30 (23) | 0.52 (0.31) | 2 | 2 |  |  |
| Conocephalus fuscus | 80 (69) | 9 (5) | 2.75 (2.08) | 0.55 (0.64) | 46 (39) | 36 (29) | 0.47 (0.51) | 11 | 4 | 81.8 | 81.8 |
| Gryllotalpa vineae | 78 (31) | 8 (2) | 3.98 (1.07) | 0.39 (0.97) | 31 (9) | 20 (8) | 0.61 (0.03) | 5 | 1* | 60.0 | 60.0 |
| Isophya modestior | 77 (77) | 3 (3) | 1.98 (1.98) | 0.64 (0.64) | 34 (34) | 15 (15) | 0.18 (0.18) | 1 | 1* |  |  |
| Chorthippus binotatus | 76 (23) | 6 (3) | 2.02 (2.12) | 0.67 (0.61) | 32 (12) | 12 (11) | 0.71 (0.04) | 1 | 1* |  |  |
| Eugryllodes pipiens | 75 (44) | 3 (1) | 1.98 (1.00) | 0.59 (1.00) | 35 (16) | 13 (7) | 0.40 (0.00) | 18 | 2 | 50.0 | 66.7 |
| Platycleis sabulosa | 75 (62) | 6 (2) | 1.86 (1.29) | 0.72 (0.87) | 38 (32) | 34 (31) | 0.07 (0.00) | 23 | 3 | 91.3 | 69.6 |
| Oecanthus dulcisonans | 74 (55) | 7 (4) | 3.82 (2.40) | 0.41 (0.55) | 43 (34) | 38 (31) | 0.27 (0.09) | 20 | 3 | 85.0 | 90.0 |
| Platycleis falx | 73 (54) | 7 (2) | 1.88 (1.08) | 0.71 (0.96) | 41 (33) | 25 (20) | 0.15 (0.00) | 8 | 1* | 62.5 | 62.5 |
| Gryllotalpa gryllotalpa | 73 (67) | 7 (4) | 1.89 (1.60) | 0.71 (0.78) | 28 (25) | 15 (15) | 0.16 (0.09) | 3 | 1* |  |  |
| Svercus palmetorum | 72 (63) | 5 (2) | 2.26 (1.76) | 0.60 (0.68) | 29 (24) | 29 (24) | 0.19 (0.14) | 27 | 2 | 88.9 | 92.6 |
| Stenobothrus lineatus | 68 (37) | 11 (6) | 5.85 (3.15) | 0.27 (0.49) | 36 (22) | 28 (19) | 0.63 (0.49) | 4 | 3 |  |  |
| Metrioptera brachyptera | 65 (61) | 5 (3) | 1.94 (1.72) | 0.68 (0.72) | 31 (28) | 23 (23) | 0.25 (0.20) | 2 | 2 |  |  |
| Euchorthippus elegantulus | 63 (7) | 7 (3) | 2.48 (2.33) | 0.59 (0.57) | 29 (5) | 11 (5) | 0.70 (0.29) | 29 | 2 | 55.2 | 41.4 |
| Chorthippus jacobsi | 63 (37) | 9 (5) | 6.15 (3.22) | 0.29 (0.49) | 28 (17) | 28 (19) | 0.30 (0.00) | 2 | 2 |  |  |
| Myrmeleotettix maculatus | 60 (43) | 10 (5) | 5.11 (3.02) | 0.30 (0.42) | 28 (22) | 21 (18) | 0.35 (0.28) | 1 | 1* |  |  |
| Tessellana tessellata | 59 (47) | 6 (4) | 2.92 (2.06) | 0.49 (0.62) | 45 (37) | 43 (39) | 0.17 (0.02) | 10 | 2 | 50.0 | 30.0 |
| Natula averni | 58 (53) | 4 (2) | 2.35 (1.98) | 0.50 (0.55) | 24 (22) | 28 (26) | 0.10 (0.09) | 13 | 1* | 92.3 | 100.0 |
| Thyreonotus corsicus | 58 (48) | 6 (3) | 2.47 (1.74) | 0.60 (0.73) | 34 (27) | 22 (18) | 0.17 (0.00) | 11 | 1* | 81.8 | 100.0 |
| Conocephalus dorsalis | 58 (43) | 5 (3) | 3.19 (2.10) | 0.45 (0.60) | 23 (19) | 11 (8) | 0.50 (0.33) | 1 | 1* |  |  |
| Eupholidoptera schmidti | 57 (57) | 3 (3) | 1.28 (1.28) | 0.88 (0.88) | 15 (15) | 12 (12) | 0.23 (0.23) | 1 | 1* |  |  |
| Rhacocleis annulata | 56 (50) | 4 (3) | 2.05 (1.67) | 0.66 (0.74) | 26 (26) | 19 (17) | 0.04 (0.04) | 4 | 2 |  |  |
| Omocestus viridulus | 54 (45) | 7 (5) | 2.33 (1.69) | 0.63 (0.76) | 25 (20) | 17 (14) | 0.80 (0.76) | 3 | 2 |  |  |
| Pterolepis spoliata | 52 (52) | 2 (2) | 1.70 (1.70) | 0.71 (0.71) | 21 (21) | 19 (19) | 0.00 (0.00) | 2 | 1* |  |  |
| Tylopsis lilifolia | 50 (22) | 6 (3) | 2.97 (2.28) | 0.50 (0.55) | 24 (17) | 18 (12) | 0.24 (0.50) | 5 | 2 | 80.0 | 0.0 |
| Gryllotalpa africana | 48 (44) | 6 (3) | 2.14 (1.81) | 0.62 (0.68) | 14 (11) | 13 (9) | 0.10 (0.02) | 4 | 1* |  |  |
| Eupholidoptera chabrieri | 47 (19) | 4 (2) | 2.16 (1.23) | 0.57 (0.90) | 25 (12) | 9 (8) | 0.62 (0.05) | 1 | 1* |  |  |
| Platycleis grisea | 46 (42) | 6 (4) | 2.38 (2.01) | 0.59 (0.64) | 26 (24) | 18 (16) | 0.04 (0.02) | 4 | 3 |  |  |
| Pteronemobius lineolatus | 46 (33) | 8 (2) | 2.71 (1.50) | 0.56 (0.79) | 18 (9) | 16 (8) | 0.30 (0.03) | 16 | 1* | 56.2 | 31.2 |
| Gomphocerus sibiricus | 43 (26) | 11 (4) | 5.45 (2.50) | 0.35 (0.58) | 24 (15) | 17 (11) | 0.72 (0.58) | 2 | 1* |  |  |
| Chorthippus dorsatus | 40 (21) | 10 (5) | 7.08 (3.71) | 0.20 (0.38) | 25 (16) | 17 (13) | 0.47 (0.38) | 22 | 4 | 54.5 | 36.4 |
| Conocephalus conocephalus | 38 (38) | 2 (2) | 1.11 (1.11) | 0.95 (0.95) | 14 (14) | 15 (15) | 0.05 (0.05) | 3 | 1* |  |  |
| Euthystira brachyptera | 36 (19) | 9 (4) | 6.48 (3.14) | 0.19 (0.37) | 19 (12) | 15 (13) | 0.39 (0.16) | 1 | 1* |  |  |
| Euchorthippus declivus | 36 (21) | 9 (4) | 5.79 (2.88) | 0.28 (0.48) | 21 (14) | 20 (14) | 0.56 (0.43) | 5 | 4 | 80.0 | 60.0 |
| Acheta domesticus | 35 (24) | 5 (3) | 3.01 (1.88) | 0.46 (0.67) | 13 (9) | 11 (8) | 0.54 (0.33) | 8 | 2 | 12.5 | 12.5 |
| Gomphocerippus rufus | 34 (25) | 6 (2) | 2.22 (1.27) | 0.65 (0.88) | 17 (11) | 11 (6) | 0.79 (0.88) | 6 | 2 | 50.0 | 0.0 |
| Stenobothrus stigmaticus | 33 (22) | 8 (5) | 4.88 (2.78) | 0.36 (0.55) | 17 (9) | 14 (8) | 0.52 (0.41) | 1 | 1* |  |  |
| Antaxius hispanicus | 33 (32) | 4 (3) | 1.29 (1.21) | 0.88 (0.91) | 15 (14) | 11 (10) | 0.03 (0.00) | 1 | 1* |  |  |
| Eugryllodes escalerae | 30 (30) | 2 (2) | 1.92 (1.92) | 0.60 (0.60) | 12 (12) | 3 (3) | 0.00 (0.00) | 28 | 1* | 0.0 | 0.0 |
| Chrysochraon dispar | 29 (25) | 6 (4) | 3.06 (2.34) | 0.41 (0.48) | 16 (13) | 14 (12) | 0.55 (0.48) | 1 | 1* |  |  |
| Pterolepis cordubensis | 28 (28) | 2 (2) | 1.15 (1.15) | 0.93 (0.93) | 16 (16) | 5 (5) | 0.00 (0.00) | 4 | 1* |  |  |
| Steropleurus andalusius | 26 (26) | 2 (2) | 2.00 (2.00) | 0.50 (0.50) | 13 (13) | 10 (10) | 0.00 (0.00) | 3 | 1* |  |  |
| Poecilimon ornatus | 23 (22) | 5 (4) | 4.23 (3.90) | 0.26 (0.27) | 14 (13) | 8 (8) | 0.26 (0.23) | 2 | 2 |  |  |
| Ctenodecticus bolivari | 20 (20) | 2 (2) | 1.22 (1.22) | 0.90 (0.90) | 7 (7) | 9 (9) | 0.10 (0.10) | 1 | 1* |  |  |
| Pterophylla camellifolia | 19 (19) | 1 (1) | 1.00 (1.00) | 1.00 (1.00) | 11 (11) | 5 (5) | 1.00 (1.00) | 1 | 1* |  |  |
| Ducetia japonica | 18 (18) | 3 (3) | 2.66 (2.66) | 0.44 (0.44) | 11 (11) | 6 (6) | 0.17 (0.17) | 1 | 1* |  |  |
| Neocallicrania selligera | 18 (18) | 3 (3) | 1.74 (1.74) | 0.72 (0.72) | 8 (8) | 9 (9) | 0.00 (0.00) | 2 | 2 |  |  |
| Thyreonotus bidens | 16 (16) | 1 (1) | 1.00 (1.00) | 1.00 (1.00) | 7 (7) | 6 (6) | 0.00 (0.00) | 14 | 1* | 64.3 | 85.7 |
| Gryllodes sigillatus | 15 (9) | 5 (3) | 4.25 (2.31) | 0.33 (0.56) | 9 (6) | 5 (4) | 0.67 (0.44) | 11 | 1* | 81.8 | 81.8 |
| Ephippiger persicarius | 15 (15) | 1 (1) | 1.00 (1.00) | 1.00 (1.00) | 14 (14) | 1 (1) | 0.00 (0.00) | 1 | 1* |  |  |
| Anonconotus alpinus | 15 (15) | 2 (2) | 1.99 (1.99) | 0.53 (0.53) | 7 (7) | 5 (5) | 0.00 (0.00) | 4 | 1* |  |  |
| Eumodicogryllus theryi | 14 (14) | 2 (2) | 1.96 (1.96) | 0.57 (0.57) | 6 (6) | 5 (5) | 0.00 (0.00) | 1 | 1* |  |  |
| Stethophyma grossum | 14 (5) | 4 (2) | 3.63 (1.92) | 0.36 (0.60) | 7 (3) | 4 (3) | 0.64 (0.80) | 4 | 3 |  |  |
| Velarifictorus micado | 13 (13) | 2 (2) | 1.90 (1.90) | 0.61 (0.61) | 10 (10) | 8 (8) | 0.85 (0.85) | 3 | 1* |  |  |
| Loxoblemmus equestris | 12 (12) | 2 (2) | 1.18 (1.18) | 0.92 (0.92) | 8 (8) | 3 (3) | 1.00 (1.00) | 2 | 1* |  |  |
| Polionemobius taprobanense | 11 (11) | 2 (2) | 1.20 (1.20) | 0.91 (0.91) | 8 (8) | 3 (3) | 0.82 (0.82) | 26 | 1* | 100.0 | 73.1 |
| Omocestus panteli | 10 (10) | 2 (2) | 1.47 (1.47) | 0.80 (0.80) | 6 (6) | 5 (5) | 0.00 (0.00) | 6 | 1* | 33.3 | 33.3 |
| Acheta hispanicus | 10 (10) | 1 (1) | 1.00 (1.00) | 1.00 (1.00) | 6 (6) | 3 (3) | 0.00 (0.00) | 11 | 1* | 81.8 | 90.9 |
| Dociostaurus jagoi | 10 (8) | 3 (2) | 1.85 (1.28) | 0.70 (0.88) | 5 (4) | 5 (4) | 0.70 (0.62) | 27 | 1* | 74.1 | 48.1 |
| Chorthippus apicalis | 9 (9) | 4 (4) | 3.24 (3.24) | 0.44 (0.44) | 6 (6) | 7 (7) | 0.22 (0.22) | 15 | 2 | 53.3 | 46.7 |
| Poecilimon superbus | 1 (1) | 1 (1) | 1.00 (1.00) | 1.00 (1.00) | 1 (1) | 1 (1) | 0.00 (0.00) | 1 | 1* |  |  |

## Part 2: draws per recording per pass

### fold-1 train plus ECO-train: 10507 recordings, 203 species, 60 recordists, 967 species-recordist pairs; 971 recordings (9.2%) from a recordist with under 5 of that species

| scheme | relative to uniform: median / p95 / max | expected draws: p95 / max | recordings drawn over 5 / over 10 (mean of simulated passes) | expected over 5 / over 10 | distinct recordings in a pass (share) | effective recordings | draw share to small recordists | mean draws of a small-recordist recording | recordists per batch of 8 | effective recordists | top recordist's draw share | effective recordists inside a val species (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recording-uniform (stages 2, 3 now) | 1.00 / 1.00 / 1.0 | 1.7 / 1.7 | 87 / 0 | 0 / 0 | 8608 (81.9%) | 10507 | 9.2% | 1.71 | 5.04 | 6.2 | 29.9% | 2.75 |
| species n^0.5, recording uniform (stage 1 now) | 0.90 / 2.17 / 8.2 | 3.7 / 14.0 | 301 / 11 | 83 / 2 | 8040 (76.5%) | 8085 | 12.6% | 2.33 | 4.93 | 5.8 | 30.8% | 2.75 |
| species n^0.5, recordist m^0.5 | 0.75 / 2.55 / 8.2 | 4.4 / 14.0 | 472 / 38 | 307 / 24 | 7536 (71.7%) | 6523 | 24.3% | 4.50 | 5.46 | 7.7 | 23.9% | 4.65 |
| species n^0.5, recordist uniform | 0.48 / 3.62 / 28.7 | 6.2 / 49.1 | 734 / 247 | 716 / 240 | 6043 (57.5%) | 2788 | 43.9% | 8.12 | 6.05 | 11.0 | 19.2% | 6.00 |
| species uniform, recording uniform | 0.62 / 3.62 / 51.8 | 6.2 / 88.5 | 689 / 178 | 649 / 123 | 6556 (62.4%) | 2976 | 19.0% | 3.52 | 4.75 | 5.4 | 30.6% | 2.75 |
| species uniform, recordist m^0.5 | 0.51 / 3.64 / 51.8 | 6.2 / 88.5 | 744 / 199 | 804 / 168 | 6213 (59.1%) | 2722 | 29.4% | 5.45 | 5.15 | 6.6 | 25.0% | 4.65 |
| species uniform, recordist uniform | 0.32 / 4.31 / 51.8 | 7.4 / 88.5 | 854 / 302 | 876 / 274 | 5113 (48.7%) | 1798 | 45.8% | 8.48 | 5.61 | 8.4 | 23.3% | 6.00 |
| recordist n^0.5, recording uniform (GroupBatches 'recordist') | 0.52 / 2.56 / 24.6 | 4.4 / 42.0 | 437 / 178 | 362 / 164 | 7254 (69.0%) | 3048 | 29.5% | 5.47 | 6.64 | 17.4 | 13.1% | 3.87 |

### fold-1 train: 7594 recordings, 203 species, 26 recordists, 588 species-recordist pairs; 533 recordings (7.0%) from a recordist with under 5 of that species

| scheme | relative to uniform: median / p95 / max | expected draws: p95 / max | recordings drawn over 5 / over 10 (mean of simulated passes) | expected over 5 / over 10 | distinct recordings in a pass (share) | effective recordings | draw share to small recordists | mean draws of a small-recordist recording | recordists per batch of 8 | effective recordists | top recordist's draw share | effective recordists inside a val species (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recording-uniform (stages 2, 3 now) | 1.00 / 1.00 / 1.0 | 1.8 / 1.8 | 71 / 0 | 0 / 0 | 6285 (82.8%) | 7594 | 7.0% | 1.76 | 3.71 | 3.6 | 41.3% | 1.98 |
| species n^0.5, recording uniform (stage 1 now) | 0.86 / 1.97 / 6.8 | 3.5 / 12.0 | 206 / 6 | 41 / 2 | 5925 (78.0%) | 6119 | 10.7% | 2.68 | 3.80 | 3.7 | 39.6% | 1.98 |
| species n^0.5, recordist m^0.5 | 0.80 / 2.23 / 6.8 | 3.9 / 12.0 | 306 / 23 | 189 / 6 | 5665 (74.6%) | 5156 | 19.0% | 4.77 | 4.12 | 4.3 | 33.6% | 2.65 |
| species n^0.5, recordist uniform | 0.56 / 3.04 / 32.1 | 5.3 / 56.5 | 472 / 145 | 440 / 124 | 4780 (62.9%) | 2246 | 34.5% | 8.64 | 4.62 | 5.4 | 28.3% | 3.00 |
| species uniform, recording uniform | 0.60 / 3.12 / 37.4 | 5.5 / 65.8 | 479 / 93 | 482 / 65 | 4990 (65.7%) | 2726 | 17.4% | 4.37 | 3.92 | 4.0 | 36.3% | 1.98 |
| species uniform, recordist m^0.5 | 0.58 / 3.32 / 37.4 | 5.8 / 65.8 | 512 / 112 | 509 / 93 | 4809 (63.3%) | 2510 | 25.4% | 6.35 | 4.16 | 4.4 | 31.4% | 2.65 |
| species uniform, recordist uniform | 0.42 / 3.74 / 37.4 | 6.6 / 65.8 | 568 / 195 | 580 / 199 | 4143 (54.6%) | 1646 | 38.8% | 9.73 | 4.53 | 5.2 | 30.1% | 3.00 |
| recordist n^0.5, recording uniform (GroupBatches 'recordist') | 0.69 / 1.45 / 32.5 | 2.5 / 57.1 | 243 / 91 | 236 / 92 | 5575 (73.4%) | 2102 | 21.7% | 5.44 | 5.25 | 7.2 | 24.0% | 2.14 |

## Part 3: noise pool by score threshold

| set | windows kept | windows | recordings | recordists | effective recordists | top recordist's window share | 44.1/48 kHz windows (share) | 44.1/48 kHz recordings / recordists (effective) | windows from recordings with no song window | species with own windows (2+ recordists) |
|---|---|---|---|---|---|---|---|---|---|---|
| fold-1 train | score < 13 | 8072 | 1789 | 13 | 2.65 | 46% (fold-1's 2nd-largest train recordist) | 2252 (28%) | 444 / 9 (1.05) | 627 | 171 (103) |
| fold-1 train | score < 12 | 7324 | 1641 | 10 | 2.54 | 47% (fold-1's 2nd-largest train recordist) | 2121 (29%) | 427 / 6 (1.04) | 611 | 167 (96) |
| fold-1 train | score < 11 | 5949 | 1448 | 8 | 2.41 | 51% (fold-1's 2nd-largest train recordist) | 1857 (31%) | 400 / 2 (1.04) | 461 | 155 (82) |
| fold-1 train | 9.5 <= score < 12 | 5988 | 1400 | 9 | 2.55 | 47% (fold-1's 3rd-largest train recordist) | 1483 (25%) | 301 / 6 (1.06) | 550 | 161 (89) |
| fold-1 train | score < 9.5 | 1336 | 399 | 7 | 1.51 | 81% (fold-1's 2nd-largest train recordist) | 638 (48%) | 180 / 1 (1.0) | 61 | 97 (21) |
| ECO-train | score < 13 | 768 | 307 | 18 | 4.35 | 37% (ECO-train's largest recordist) | 640 (83%) | 228 / 10 (3.49) | 93 | 64 (42) |
| ECO-train | score < 12 | 486 | 211 | 15 | 4.42 | 35% (ECO-train's largest recordist) | 402 (83%) | 158 / 8 (3.57) | 77 | 59 (32) |
| ECO-train | score < 11 | 226 | 109 | 9 | 4.26 | 34% (ECO-train's largest recordist) | 190 (84%) | 86 / 5 (3.51) | 39 | 47 (17) |
| ECO-train | 9.5 <= score < 12 | 453 | 198 | 15 | 4.44 | 34% (ECO-train's largest recordist) | 376 (83%) | 149 / 8 (3.6) | 75 | 57 (30) |
| ECO-train | score < 9.5 | 33 | 22 | 3 | 2.56 | 52% (ECO-train's largest recordist) | 26 (79%) | 18 / 3 (2.02) | 2 | 15 (1) |
| combined | score < 13 | 8840 | 2096 | 31 | 3.16 | 42% (fold-1's 2nd-largest train recordist) | 2892 (33%) | 672 / 19 (1.69) | 720 | 171 (120) |
| combined | score < 12 | 7810 | 1852 | 25 | 2.89 | 44% (fold-1's 2nd-largest train recordist) | 2523 (32%) | 585 / 14 (1.46) | 688 | 170 (114) |
| combined | score < 11 | 6175 | 1557 | 17 | 2.59 | 49% (fold-1's 2nd-largest train recordist) | 2047 (33%) | 486 / 7 (1.25) | 500 | 159 (104) |
| combined | 9.5 <= score < 12 | 6441 | 1598 | 24 | 2.95 | 44% (fold-1's 3rd-largest train recordist) | 1859 (29%) | 450 / 14 (1.63) | 625 | 165 (106) |
| combined | score < 9.5 | 1369 | 421 | 10 | 1.58 | 79% (fold-1's 2nd-largest train recordist) | 664 (48%) | 198 / 4 (1.08) | 63 | 103 (29) |

Score percentiles of the pool (dB):

| set | p1 | p5 | p25 | p50 | p75 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| fold-1 train | 0.56 | 6.23 | 10.06 | 10.62 | 11.03 | 12.45 | 12.88 |
| ECO-train | 7.41 | 9.69 | 10.85 | 11.62 | 12.29 | 12.86 | 12.98 |
| combined | 0.64 | 6.5 | 10.13 | 10.67 | 11.16 | 12.55 | 12.91 |

## Part 3: mixing simulation

| SNR (dB) | still song | still song, weaker half | median score (dB) | noise over the recording's own background (dB, median) | pooled-mix error: mean abs / p95 abs / mean signed (dB) |
|---|---|---|---|---|---|
| 30 | 100.0% | 100.0% | 29.5 | -21.7 | 0.30 / 0.98 / -0.30 |
| 20 | 99.5% | 99.0% | 29.2 | -11.7 | 0.41 / 1.35 / -0.41 |
| 15 | 98.5% | 97.0% | 28.2 | -6.7 | 0.45 / 1.40 / -0.45 |
| 10 | 98.5% | 97.0% | 27.4 | -1.7 | 0.47 / 1.54 / -0.47 |
| 5 | 98.0% | 96.0% | 25.6 | +3.3 | 0.45 / 1.59 / -0.45 |
| 0 | 95.5% | 92.0% | 22.1 | +8.3 | 0.39 / 1.49 / -0.39 |
| -5 | 88.5% | 80.0% | 18.6 | +13.3 | 0.30 / 1.27 / -0.30 |
| -10 | 68.5% | 51.0% | 14.9 | +18.3 | 0.21 / 0.96 / -0.21 |

| windows | n | median prominence (dB) | share at 6 dB or more | share at 10 dB or more |
|---|---|---|---|---|
| all | 400 | 0.66 | 18% | 10% |
| 9.5 <= score < 12 | 264 | 0.56 | 16% | 9% |
| score < 9.5 | 52 | 0.3 | 6% | 2% |
| score >= 12 | 84 | 2.38 | 31% | 21% |
| recording has no song window | 21 | 0.62 | 0% | 0% |
| song windows (scale) | 200 | 3.17 | 34% | 18% |

## Part 3: ultrasound signature of draws (which of the 16-32k, 32-64k, 64-128k envelope channels are live)

| set, draws | stage | like 44.1/48 kHz | like 96 kHz | all three live | all three empty |
|---|---|---|---|---|---|
| combined, recording-uniform draws | before | 31.1% | 25.8% | 43.2% | 0.0% |
| combined, recording-uniform draws | after | 34.8% | 24.9% | 30.2% | 10.0% |
| combined, tempered draws | before | 29.0% | 27.2% | 43.8% | 0.0% |
| combined, tempered draws | after | 33.2% | 26.1% | 30.6% | 10.0% |
| fold-1 train, recording-uniform draws | before | 15.5% | 28.7% | 55.8% | 0.0% |
| fold-1 train, recording-uniform draws | after | 22.4% | 28.5% | 39.1% | 10.0% |
| fold-1 train, tempered draws | before | 17.0% | 29.4% | 53.6% | 0.0% |
| fold-1 train, tempered draws | after | 23.6% | 28.8% | 37.6% | 10.0% |
| ECO-train, recording-uniform draws | before | 71.6% | 18.2% | 10.2% | 0.0% |
| ECO-train, recording-uniform draws | after | 67.3% | 15.6% | 7.1% | 10.0% |
| ECO-train, tempered draws | before | 70.0% | 20.1% | 9.9% | 0.0% |
| ECO-train, tempered draws | after | 66.0% | 17.1% | 6.9% | 10.0% |
| fold-1 val (no augmentation), recordings | as recorded | 71.0% | 10.7% | 18.3% | 0.0% |
