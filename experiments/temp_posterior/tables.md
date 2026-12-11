# Temperature posterior swap: tables

Fold-1 val, 794 recordings, 59 recordists. Recordist-balanced MAE in °C unless named. Ranges are 95% recordist
bootstrap ranges (2,000 draws, seed 0, one set of draws for all columns). "Difference" is the posterior's error
minus the network's own. Rows 1 to 7 are the posteriors defined in [README.md](README.md).

## v3_s0's predictions, group-level posteriors (primary)

| Posterior | Recordist-balanced MAE | Difference to own (range) | Without Poveda | Difference (range) | Pooled | Difference | Species-balanced | Difference | Within-species slope | Difference |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 own (reference) | 3.059 |  | 3.051 |  | 3.383 |  | 3.602 |  | 0.225 |  |
| 2 xd_N1 | 3.134 | +0.075 (-0.175 to +0.373) | 3.129 | +0.078 (-0.168 to +0.408) | 3.351 | -0.032 (-0.129 to +0.322) | 3.459 | -0.143 (-0.219 to +0.137) | 0.230 | +0.004 (-0.029 to +0.028) |
| 3 xd_N1b | 3.132 | +0.073 (-0.193 to +0.372) | 3.127 | +0.076 (-0.189 to +0.403) | 3.398 | +0.015 (-0.091 to +0.401) | 3.447 | -0.154 (-0.228 to +0.135) | 0.229 | +0.004 (-0.036 to +0.026) |
| 4 mean of xd_N1 and xd_N1b | 3.129 | +0.070 (-0.176 to +0.367) | 3.125 | +0.074 (-0.177 to +0.402) | 3.361 | -0.022 (-0.124 to +0.357) | 3.442 | -0.159 (-0.234 to +0.136) | 0.229 | +0.004 (-0.031 to +0.025) |
| 5a species_s0 | 3.062 | +0.003 (-0.197 to +0.238) | 3.056 | +0.005 (-0.185 to +0.241) | 3.352 | -0.030 (-0.106 to +0.191) | 3.505 | -0.097 (-0.193 to +0.112) | 0.221 | -0.004 (-0.041 to +0.020) |
| 5b xd_C1 | 3.105 | +0.046 (-0.170 to +0.290) | 3.101 | +0.050 (-0.174 to +0.299) | 3.316 | -0.066 (-0.152 to +0.196) | 3.507 | -0.095 (-0.192 to +0.141) | 0.215 | -0.011 (-0.044 to +0.012) |
| 6 true species | 3.179 | +0.120 (-0.247 to +0.472) | 3.178 | +0.127 (-0.231 to +0.517) | 3.216 | -0.167 (-0.253 to +0.124) | 3.475 | -0.126 (-0.296 to +0.270) | 0.245 | +0.019 (-0.044 to +0.065) |
| 7 mean of own and xd_N1 | 3.077 | +0.019 (-0.106 to +0.170) | 3.072 | +0.021 (-0.101 to +0.187) | 3.334 | -0.049 (-0.101 to +0.142) | 3.501 | -0.101 (-0.145 to +0.043) | 0.228 | +0.002 (-0.014 to +0.014) |
| extra: naming_s0 (fold-1 data only; pipeline gate) | 3.369 | +0.310 (+0.009 to +0.669) | 3.368 | +0.317 (+0.020 to +0.687) | 3.406 | +0.024 (-0.074 to +0.358) | 3.529 | -0.073 (-0.145 to +0.206) | 0.207 | -0.018 (-0.097 to +0.003) |
| extra: the other temperature network's | 3.040 | -0.019 (-0.161 to +0.148) | 3.032 | -0.019 (-0.164 to +0.169) | 3.433 | +0.050 (-0.035 to +0.291) | 3.532 | -0.070 (-0.126 to +0.098) | 0.230 | +0.004 (-0.016 to +0.031) |

## tm_T0's predictions, group-level posteriors

| Posterior | Recordist-balanced MAE | Difference to own (range) | Without Poveda | Difference (range) | Pooled | Difference | Species-balanced | Difference | Within-species slope | Difference |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 own (reference) | 3.264 |  | 3.258 |  | 3.632 |  | 3.659 |  | 0.190 |  |
| 2 xd_N1 | 3.375 | +0.110 (-0.089 to +0.325) | 3.374 | +0.117 (-0.095 to +0.336) | 3.464 | -0.168 (-0.229 to +0.077) | 3.485 | -0.174 (-0.250 to +0.033) | 0.207 | +0.017 (-0.050 to +0.043) |
| 3 xd_N1b | 3.384 | +0.120 (-0.075 to +0.335) | 3.383 | +0.125 (-0.070 to +0.339) | 3.499 | -0.133 (-0.201 to +0.122) | 3.487 | -0.172 (-0.237 to +0.043) | 0.212 | +0.021 (-0.039 to +0.039) |
| 4 mean of xd_N1 and xd_N1b | 3.377 | +0.113 (-0.073 to +0.326) | 3.377 | +0.119 (-0.074 to +0.330) | 3.472 | -0.160 (-0.224 to +0.084) | 3.470 | -0.188 (-0.256 to +0.031) | 0.209 | +0.019 (-0.044 to +0.040) |
| 5a species_s0 | 3.274 | +0.009 (-0.170 to +0.205) | 3.270 | +0.013 (-0.162 to +0.200) | 3.465 | -0.167 (-0.215 to -0.039) | 3.533 | -0.125 (-0.226 to +0.032) | 0.198 | +0.008 (-0.043 to +0.026) |
| 5b xd_C1 | 3.370 | +0.105 (-0.050 to +0.263) | 3.369 | +0.111 (-0.041 to +0.267) | 3.453 | -0.179 (-0.230 to +0.015) | 3.548 | -0.110 (-0.188 to +0.047) | 0.180 | -0.011 (-0.054 to +0.008) |
| 6 true species | 3.464 | +0.200 (-0.211 to +0.598) | 3.470 | +0.212 (-0.191 to +0.625) | 3.313 | -0.319 (-0.458 to +0.119) | 3.592 | -0.066 (-0.323 to +0.345) | 0.239 | +0.049 (-0.021 to +0.074) |
| 7 mean of own and xd_N1 | 3.279 | +0.014 (-0.099 to +0.118) | 3.275 | +0.017 (-0.096 to +0.132) | 3.517 | -0.115 (-0.147 to +0.016) | 3.537 | -0.122 (-0.164 to -0.010) | 0.199 | +0.008 (-0.025 to +0.022) |
| extra: naming_s0 (fold-1 data only; pipeline gate) | 3.578 | +0.314 (+0.020 to +0.669) | 3.579 | +0.322 (+0.027 to +0.676) | 3.538 | -0.094 (-0.147 to +0.083) | 3.583 | -0.075 (-0.163 to +0.112) | 0.184 | -0.006 (-0.111 to +0.019) |
| extra: the other temperature network's | 3.273 | +0.009 (-0.161 to +0.168) | 3.268 | +0.010 (-0.167 to +0.167) | 3.496 | -0.136 (-0.347 to -0.040) | 3.640 | -0.018 (-0.156 to +0.037) | 0.187 | -0.003 (-0.045 to +0.012) |

## v3_s0's predictions, recording-level posteriors

| Posterior | Recordist-balanced MAE | Difference to own (range) | Without Poveda | Difference (range) | Pooled | Difference | Species-balanced | Difference | Within-species slope | Difference |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 own (reference) | 3.094 |  | 3.087 |  | 3.385 |  | 3.613 |  | 0.223 |  |
| 2 xd_N1 | 3.140 | +0.046 (-0.207 to +0.346) | 3.136 | +0.049 (-0.202 to +0.383) | 3.351 | -0.034 (-0.134 to +0.310) | 3.460 | -0.153 (-0.231 to +0.125) | 0.229 | +0.006 (-0.024 to +0.035) |
| 3 xd_N1b | 3.151 | +0.057 (-0.215 to +0.363) | 3.146 | +0.059 (-0.210 to +0.389) | 3.406 | +0.021 (-0.090 to +0.389) | 3.454 | -0.159 (-0.234 to +0.124) | 0.226 | +0.002 (-0.036 to +0.028) |
| 4 mean of xd_N1 and xd_N1b | 3.142 | +0.048 (-0.202 to +0.347) | 3.138 | +0.051 (-0.202 to +0.375) | 3.365 | -0.020 (-0.125 to +0.347) | 3.446 | -0.166 (-0.242 to +0.123) | 0.227 | +0.004 (-0.030 to +0.029) |
| 5a species_s0 | 3.058 | -0.036 (-0.253 to +0.209) | 3.052 | -0.035 (-0.235 to +0.211) | 3.359 | -0.026 (-0.096 to +0.168) | 3.501 | -0.111 (-0.206 to +0.093) | 0.221 | -0.003 (-0.037 to +0.024) |
| 5b xd_C1 | 3.113 | +0.019 (-0.205 to +0.269) | 3.109 | +0.023 (-0.207 to +0.282) | 3.318 | -0.068 (-0.147 to +0.185) | 3.501 | -0.112 (-0.203 to +0.120) | 0.212 | -0.011 (-0.045 to +0.013) |
| 6 true species | 3.179 | +0.085 (-0.296 to +0.451) | 3.178 | +0.092 (-0.291 to +0.493) | 3.216 | -0.170 (-0.255 to +0.117) | 3.475 | -0.137 (-0.307 to +0.258) | 0.245 | +0.022 (-0.040 to +0.073) |
| 7 mean of own and xd_N1 | 3.098 | +0.004 (-0.122 to +0.156) | 3.093 | +0.006 (-0.120 to +0.172) | 3.335 | -0.050 (-0.104 to +0.134) | 3.507 | -0.106 (-0.151 to +0.039) | 0.226 | +0.003 (-0.012 to +0.017) |
| extra: naming_s0 (fold-1 data only; pipeline gate) | 3.369 | +0.275 (-0.021 to +0.620) | 3.368 | +0.281 (-0.003 to +0.626) | 3.408 | +0.023 (-0.069 to +0.346) | 3.530 | -0.083 (-0.156 to +0.194) | 0.207 | -0.016 (-0.089 to +0.004) |
| extra: the other temperature network's | 3.052 | -0.042 (-0.191 to +0.132) | 3.044 | -0.043 (-0.206 to +0.152) | 3.430 | +0.044 (-0.043 to +0.282) | 3.525 | -0.088 (-0.141 to +0.073) | 0.230 | +0.007 (-0.013 to +0.038) |

Recording-level own posterior minus group-level own posterior: +0.035 (+0.004 to +0.073).

## tm_T0's predictions, recording-level posteriors

| Posterior | Recordist-balanced MAE | Difference to own (range) | Without Poveda | Difference (range) | Pooled | Difference | Species-balanced | Difference | Within-species slope | Difference |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 own (reference) | 3.276 |  | 3.269 |  | 3.622 |  | 3.646 |  | 0.190 |  |
| 2 xd_N1 | 3.376 | +0.101 (-0.101 to +0.313) | 3.376 | +0.107 (-0.102 to +0.328) | 3.469 | -0.153 (-0.210 to +0.078) | 3.484 | -0.162 (-0.235 to +0.028) | 0.205 | +0.015 (-0.051 to +0.043) |
| 3 xd_N1b | 3.387 | +0.111 (-0.081 to +0.323) | 3.385 | +0.116 (-0.082 to +0.330) | 3.508 | -0.115 (-0.180 to +0.124) | 3.487 | -0.159 (-0.219 to +0.041) | 0.208 | +0.018 (-0.041 to +0.035) |
| 4 mean of xd_N1 and xd_N1b | 3.379 | +0.104 (-0.082 to +0.313) | 3.379 | +0.109 (-0.086 to +0.319) | 3.478 | -0.144 (-0.204 to +0.083) | 3.469 | -0.177 (-0.238 to +0.025) | 0.207 | +0.017 (-0.044 to +0.037) |
| 5a species_s0 | 3.263 | -0.013 (-0.197 to +0.187) | 3.259 | -0.010 (-0.190 to +0.186) | 3.468 | -0.154 (-0.222 to -0.046) | 3.519 | -0.127 (-0.230 to +0.022) | 0.198 | +0.008 (-0.042 to +0.026) |
| 5b xd_C1 | 3.394 | +0.118 (-0.041 to +0.277) | 3.393 | +0.124 (-0.031 to +0.284) | 3.458 | -0.164 (-0.216 to +0.020) | 3.549 | -0.097 (-0.174 to +0.047) | 0.177 | -0.012 (-0.058 to +0.005) |
| 6 true species | 3.464 | +0.189 (-0.210 to +0.584) | 3.470 | +0.200 (-0.198 to +0.608) | 3.313 | -0.309 (-0.449 to +0.120) | 3.592 | -0.054 (-0.315 to +0.352) | 0.239 | +0.050 (-0.021 to +0.075) |
| 7 mean of own and xd_N1 | 3.284 | +0.009 (-0.104 to +0.113) | 3.280 | +0.011 (-0.101 to +0.127) | 3.514 | -0.108 (-0.140 to +0.016) | 3.530 | -0.116 (-0.158 to -0.014) | 0.198 | +0.008 (-0.025 to +0.021) |
| extra: naming_s0 (fold-1 data only; pipeline gate) | 3.583 | +0.307 (+0.018 to +0.648) | 3.583 | +0.314 (+0.029 to +0.651) | 3.542 | -0.080 (-0.135 to +0.084) | 3.581 | -0.065 (-0.153 to +0.110) | 0.184 | -0.006 (-0.111 to +0.019) |
| extra: the other temperature network's | 3.306 | +0.030 (-0.139 to +0.193) | 3.301 | +0.032 (-0.153 to +0.195) | 3.501 | -0.122 (-0.332 to -0.027) | 3.653 | +0.007 (-0.132 to +0.060) | 0.184 | -0.006 (-0.049 to +0.011) |

Recording-level own minus group-level own: +0.011 (-0.008 to +0.034).

## Where the change sits (description; xd_N1's posterior minus own, group level)

v3_s0's predictions:

| Cell | Recordings | Recordists | Pooled mean change | Recordist-balanced inside the cell, own to other | Part of the difference |
|---|---|---|---|---|---|
| all | 794 | 59 | -0.032 | 3.059 to 3.134 | +0.075 |
| top species the same as xd_N1's | 461 | 40 | +0.021 | 2.892 to 2.926 | -0.021 |
| same and right | 397 | 39 | -0.002 | 2.926 to 2.966 | -0.023 |
| same and wrong | 64 | 10 | +0.168 | 2.752 to 2.969 | +0.002 |
| top species differ | 333 | 37 | -0.106 | 3.525 to 3.777 | +0.096 |
| own wrong, xd_N1 right | 184 | 26 | -0.423 | 3.423 to 3.647 | +0.091 |
| own right, xd_N1 wrong | 37 | 9 | +1.040 | 3.099 to 4.091 | +0.069 |
| both wrong, different species | 112 | 17 | +0.036 | 4.661 to 4.505 | -0.064 |
| recordists with one recording | 28 | 28 | +0.091 | 2.703 to 2.793 | +0.043 |
| recordists with 2 to 4 | 45 | 18 | -0.024 | 3.555 to 3.553 | -0.001 |
| recordists with 5 or more, not Poveda | 278 | 12 | +0.109 | 3.108 to 3.279 | +0.035 |
| Poveda | 443 | 1 | -0.129 | 3.509 to 3.379 | -0.002 |
| true temperature under 15 | 20 | 6 | -0.129 | 9.486 to 9.013 | -0.006 |
| 15 to 21 | 167 | 22 | -0.032 | 3.560 to 3.447 | -0.034 |
| 21 to 30 | 497 | 42 | -0.047 | 2.342 to 2.523 | +0.087 |
| 30 and over | 110 | 14 | +0.052 | 4.952 to 5.046 | +0.028 |

tm_T0's predictions:

| Cell | Recordings | Recordists | Pooled mean change | Recordist-balanced inside the cell, own to other | Part of the difference |
|---|---|---|---|---|---|
| all | 794 | 59 | -0.168 | 3.264 to 3.375 | +0.110 |
| top species the same as xd_N1's | 465 | 45 | -0.068 | 3.262 to 3.290 | -0.000 |
| same and right | 405 | 44 | -0.065 | 3.344 to 3.365 | -0.008 |
| same and wrong | 60 | 9 | -0.088 | 4.309 to 4.441 | +0.008 |
| top species differ | 329 | 33 | -0.310 | 3.877 to 4.008 | +0.111 |
| own wrong, xd_N1 right | 176 | 21 | -0.653 | 3.352 to 3.355 | +0.084 |
| own right, xd_N1 wrong | 28 | 8 | +0.587 | 3.234 to 3.711 | +0.034 |
| both wrong, different species | 125 | 18 | -0.026 | 4.656 to 4.793 | -0.008 |
| recordists with one recording | 28 | 28 | +0.217 | 2.952 to 3.170 | +0.103 |
| recordists with 2 to 4 | 45 | 18 | +0.020 | 3.738 to 3.733 | -0.001 |
| recordists with 5 or more, not Poveda | 278 | 12 | -0.111 | 3.249 to 3.313 | +0.013 |
| Poveda | 443 | 1 | -0.247 | 3.659 to 3.412 | -0.004 |
| true temperature under 15 | 20 | 6 | -0.437 | 7.936 to 7.853 | +0.013 |
| 15 to 21 | 167 | 22 | +0.017 | 3.706 to 3.778 | +0.003 |
| 21 to 30 | 497 | 42 | -0.192 | 2.502 to 2.636 | +0.077 |
| 30 and over | 110 | 14 | -0.290 | 5.615 to 5.646 | +0.016 |

v3_s0's predictions, the true species minus own (cells split by v3_s0's and xd_N1's top species):

| Cell | Recordings | Recordists | Pooled mean change | Recordist-balanced inside the cell, own to other | Part of the difference |
|---|---|---|---|---|---|
| all | 794 | 59 | -0.167 | 3.059 to 3.179 | +0.120 |
| top species the same as xd_N1's | 461 | 40 | -0.009 | 2.892 to 3.088 | +0.083 |
| same and right | 397 | 39 | -0.018 | 2.926 to 3.092 | +0.063 |
| same and wrong | 64 | 10 | +0.047 | 2.752 to 3.125 | +0.020 |
| top species differ | 333 | 37 | -0.387 | 3.525 to 3.504 | +0.037 |
| own wrong, xd_N1 right | 184 | 26 | -0.435 | 3.423 to 3.476 | +0.059 |
| own right, xd_N1 wrong | 37 | 9 | +0.168 | 3.099 to 3.699 | +0.074 |
| both wrong, different species | 112 | 17 | -0.490 | 4.661 to 3.844 | -0.096 |
| recordists with one recording | 28 | 28 | +0.386 | 2.703 to 3.089 | +0.183 |
| recordists with 2 to 4 | 45 | 18 | -0.236 | 3.555 to 3.306 | -0.076 |
| recordists with 5 or more, not Poveda | 278 | 12 | -0.029 | 3.108 to 3.197 | +0.018 |
| Poveda | 443 | 1 | -0.282 | 3.509 to 3.227 | -0.005 |
| true temperature under 15 | 20 | 6 | -0.528 | 9.486 to 9.314 | -0.017 |
| 15 to 21 | 167 | 22 | -0.224 | 3.560 to 3.160 | -0.097 |
| 21 to 30 | 497 | 42 | +0.009 | 2.342 to 2.725 | +0.245 |
| 30 and over | 110 | 14 | -0.812 | 4.952 to 4.695 | -0.011 |

## Per-recordist parts of the difference

`extra.py` prints these and does not store them in `results.json`:

```
v3_s0 readings, xd_N1 posterior minus own: total +0.075 over 59 recordists; 28 recordists worse, 31 better
  five largest worsenings (part of the difference, recordings of that recordist): [(0.102, 1), (0.055, 1), (0.024, 2), (0.023, 1), (0.021, 1)]
  five largest improvements: [(-0.016, 1), (-0.017, 1), (-0.022, 1), (-0.03, 1), (-0.031, 1)]
  without the single most-worsened recordist the total is -0.028; without the two most-worsened -0.082
  28 one-recording recordists: mean change +0.091, sd 1.53, standard error 0.29, median -0.163
  own top-1 wrong and xd_N1 right: n=184; Poveda n=111 mean change -0.639; others n=73 mean change -0.094; one-recording recordists among them n=10 mean change +0.500
v3_s0 readings, xd_N1b posterior minus own: total +0.073 over 59 recordists; 27 recordists worse, 32 better
  five largest worsenings (part of the difference, recordings of that recordist): [(0.1, 1), (0.069, 1), (0.023, 2), (0.021, 45), (0.021, 1)]
  five largest improvements: [(-0.022, 1), (-0.025, 1), (-0.03, 1), (-0.031, 1), (-0.034, 2)]
  without the single most-worsened recordist the total is -0.027; without the two most-worsened -0.096
  28 one-recording recordists: mean change +0.132, sd 1.57, standard error 0.30, median -0.075
  own top-1 wrong and xd_N1b right: n=187; Poveda n=119 mean change -0.452; others n=68 mean change -0.133; one-recording recordists among them n=8 mean change +0.349
tm_T0 readings, xd_N1 posterior minus own: total +0.110 over 59 recordists; 31 recordists worse, 28 better
  five largest worsenings (part of the difference, recordings of that recordist): [(0.043, 1), (0.04, 1), (0.035, 1), (0.035, 1), (0.026, 3)]
  five largest improvements: [(-0.015, 1), (-0.016, 2), (-0.025, 2), (-0.026, 1), (-0.029, 1)]
  without the single most-worsened recordist the total is +0.067; without the two most-worsened +0.027
  28 one-recording recordists: mean change +0.217, sd 1.05, standard error 0.20, median -0.040
  own top-1 wrong and xd_N1 right: n=176; Poveda n=94 mean change -0.849; others n=82 mean change -0.429; one-recording recordists among them n=8 mean change +0.672
tm_T0 readings, xd_N1b posterior minus own: total +0.120 over 59 recordists; 26 recordists worse, 33 better
  five largest worsenings (part of the difference, recordings of that recordist): [(0.05, 1), (0.038, 1), (0.029, 3), (0.027, 1), (0.023, 1)]
  five largest improvements: [(-0.014, 1), (-0.016, 2), (-0.017, 1), (-0.019, 1), (-0.023, 2)]
  without the single most-worsened recordist the total is +0.070; without the two most-worsened +0.032
  28 one-recording recordists: mean change +0.302, sd 0.97, standard error 0.18, median -0.031
  own top-1 wrong and xd_N1b right: n=183; Poveda n=106 mean change -0.705; others n=77 mean change -0.407; one-recording recordists among them n=6 mean change +0.585
```
