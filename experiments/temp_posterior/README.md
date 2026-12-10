# v3_s0's temperature predictions mixed through other networks' species posteriors (fold-1 val)

Nothing trained, no test label used (data/TEST_LOCK in place; every script
calls baselines.check_lock("val") and reads val rows only). CPU only.

## Answer

Question: does a better species posterior from a naming network improve the temperature network's error?

**No.** With xd_N1's posterior in place of its own, v3_s0's recordist-balanced MAE is 3.134 against 3.059:
+0.075 (-0.175 to +0.373). The bar is not met. The point difference is on the worse side for both naming seeds, for
both temperature networks, with and without Poveda, at both posterior levels, and every range includes zero.

## Choices fixed before any number (written before the first forward pass)

- Level. v3_s0 forms the posterior per group of 4 consecutive song windows (softmax of the group's
  logits + log prior; `flagship.Scorer.forward`), predicts T per group and averages T over the recording's groups
  (`score_flagship.predict`). Naming is scored per recording (argmax of the mean logits + log prior). All seven
  networks are the same architecture, run on the same 1,609 groups of the 794 recordings, so the level does not
  differ between networks. Primary = group level (what v3_s0 uses, and what `score_split.combo` does). Recording
  level (softmax of the recording's mean logits + log prior, one posterior for all its groups) is reported beside
  it with its own recording-level reference.
- mix(own,N1) is the plain mean of the temperature network's own posterior and xd_N1's, equal weights. Not the product: each
  posterior already holds its own log prior, so a product counts a prior twice and needs a choice of which to
  remove. T is linear in p, so the mean equals the average of the two temperature predictions.
- N1+N1b is the plain mean of the two probability vectors, as experiments/ensembles does.
- Each network keeps its own log prior. No temperature scaling, weights or thresholds.

## Gates (all passed)

The MAE and naming values are in `results.json`; the two maximum gaps (1.4e-05, 1.9e-05) are printed by
`analyze.py` and are not stored in it.

| Check | Here | Reference |
|---|---|---|
| v3_s0, own posterior, recordist-balanced MAE and range | 3.059 (2.495 to 3.703) | score.json 3.059 (2.495 to 3.703) |
| v3_s0 pooled / species-balanced / within-species slope | 3.383 / 3.602 / 0.225 | 3.383 / 3.602 / 0.225 |
| v3_s0, true species | 3.179 | 3.179 |
| tm_T0, own posterior | 3.264 | 3.264; per-recording T equals the trainer's saved final pass to 1.4e-05 |
| naming_s0's posterior into v3_s0's predictions (the project's saved combo) | 3.369, +0.310 (+0.009 to +0.669) | scores_combos.json 3.369, +0.310 (+0.009 to +0.669) |
| T rebuilt from saved group logits and readings against the scorer's own T | max gap 1.9e-05 | |
| Naming, pooled / species-balanced / recordist-balanced / top-5 | xd_N1 73.2 / 63.6 / 78.8 / 87.9; species_s0 70.4 / 60.7 / 70.5 / 84.3; xd_C1 69.9 / 60.4 / 72.0 / 86.0; naming_s0 65.2 / 55.7 / 67.9 / 83.5; xd_N1b species-balanced 64.6 | the same (D40, E3, split_networks) |

## The bar (E3), xd_N1's posterior minus own, recordist-balanced MAE

| Condition | Group level (primary) | Recording level |
|---|---|---|
| Difference of -0.10 or lower | no: +0.075 (-0.175 to +0.373) | no: +0.046 (-0.207 to +0.346) |
| Range excludes zero | no | no |
| Same sign without Poveda | same sign, the wrong one: +0.078 (-0.168 to +0.408) | +0.049 (-0.202 to +0.383) |
| Same sign with xd_N1b's posterior | same sign, the wrong one: +0.073 (-0.193 to +0.372) | +0.057 (-0.215 to +0.363) |
| Same sign on tm_T0's predictions | same sign, the wrong one: +0.110 (-0.089 to +0.325) | +0.101 (-0.101 to +0.313) |
| Bar met | no | no |

The four signs agree with each other, all positive (worse). The bar asks for a fall, so conditions 3 and 4 are not
met as a gain.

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

Recording-level own posterior minus group-level own posterior: +0.035 (+0.004 to +0.073). The level
itself costs v3_s0 a little; this is why the recording-level differences are about 0.03 smaller.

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

Recording-level own minus group-level own: +0.011 (-0.008 to +0.034). The recording-level reference 3.276 is
the figure the earlier posterior-swap table gave for T0.

Pooled, species-balanced and slope levels and paired differences without Poveda, with ranges, are in `results.json`
(`subsets`, `without Poveda`, `temperature` and its `delta`).

## Naming of each posterior on val (recording level, as the scorer ranks; points)

| Posterior | Top-1 pooled | Species-balanced | Recordist-balanced | Top-5 | Mean top confidence | Mean probability on the true species |
|---|---|---|---|---|---|---|
| v3_s0 | 54.7 | 44.4 | 55.2 | 78.6 | 0.539 | 0.402 |
| tm_T0 | 54.5 | 47.3 | 60.9 | 77.3 | 0.541 | 0.400 |
| xd_N1 | 73.2 | 63.6 | 78.8 | 87.9 | 0.699 | 0.579 |
| xd_N1b | 73.6 | 64.6 | 74.8 | 88.3 | 0.710 | 0.582 |
| species_s0 | 70.4 | 60.7 | 70.5 | 84.3 | 0.648 | 0.529 |
| xd_C1 | 69.9 | 60.4 | 72.0 | 86.0 | 0.648 | 0.530 |
| naming_s0 | 65.2 | 55.7 | 67.9 | 83.5 | 0.595 | 0.474 |
| N1+N1b | 75.6 | 67.0 | 76.5 | 90.1 | 0.687 | 0.581 |
| mix(v3_s0,N1) | 72.4 | 61.1 | 77.7 | 87.3 | 0.574 | 0.491 |
| mix(tm_T0,N1) | 71.3 | 60.9 | 76.6 | 87.9 | 0.574 | 0.490 |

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

Printed by `extra.py` (not stored in `results.json`):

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

What these tables show:
- The change sits where the two networks name different species (333 recordings, +0.096 of +0.075); where they
  agree it is -0.021.
- Where xd_N1 corrects v3_s0's name (184 recordings) the pooled error falls by 0.42, most of it in Poveda's
  recordings (111, -0.64); the other 73 fall by 0.09, and the 10 one-recording recordists among them rise by 0.50,
  which is what the recordist-balanced measure counts. Where xd_N1 breaks a name v3_s0 had right (37 recordings)
  the error rises by 1.04.
- One-recording recordists carry +0.043, recordists with five or more (not Poveda) +0.035, Poveda -0.002 of the
  +0.075. One one-recording recordist carries +0.102; without that recording the total is -0.028, without the two
  largest -0.082. The 28 one-recording changes have mean +0.091, standard error 0.29, median -0.163. On tm_T0's
  predictions no single recordist decides the sign (+0.067 without the largest).
- By true temperature: 21 to 30 +0.087, 30 and over +0.028, 15 to 21 -0.034, under 15 -0.006. The same shape, much
  stronger, with the true species given: 21 to 30 +0.245, 15 to 21 -0.097.
- The posterior moves single predictions a lot (mean |change| 0.85 degC per recording, printed by `analyze.py`) and the
  changes cancel.

## The true species is not an upper bound on the main measure

With the true species given, v3_s0 scores 3.179 recordist-balanced, +0.120 (-0.247 to +0.472) against its own posterior,
and tm_T0 3.464, +0.200 (-0.211 to +0.598). Pooled it is better: -0.167 (-0.253 to +0.124) and -0.319 (-0.458 to
+0.119). A one-hot posterior applies each species' slope at full strength: the spread of the prediction rises from 3.69 to
4.61 degC and its slope on the true temperature from 0.425 to 0.600 (both printed by `analyze.py`), which helps outside
21 to 30 degC and costs inside it, where most recordists' recordings are. The hedged posterior works as shrinkage, so a
sharper and more accurate posterior has nothing to give on recordist-balanced error with these predictions. On pooled error
the room is 0.17 degC for v3_s0 and xd_N1's posterior takes 0.03 of it.

## What makes the swap fair or unfair

- Species list: the same 203 names in the same order in all seven networks (asserted). Windows: the same 1,609
  groups for every network (asserted). Prior: each posterior holds its own log prior once (the scorer's logits
  already include it; nothing is added again; the naming numbers reproduce). The three priors differ because the
  train mixes differ (fold-1; fold-1 + ECOSoundSet; expanded).
- It is a plug-in test only. v3_s0's predictions, bases and slopes were trained with its own posterior in the loss
  (stage 3: L1 of T through the predicted posterior), never with a naming network's. "A reader trained on the
  naming network's probabilities" (README, N2's reopen clause) is still untested.
- xd_N1 became the current naming network based on a fold-1 val comparison (D40), so val slightly favours it.
- The difference rests on few recordings (above). The ranges are about 0.5 degC wide; a true effect of 0.10 either
  way cannot be told from zero here.
- Not monotone in naming accuracy: naming_s0 (65.2 top-1) +0.310, species_s0 (70.4) +0.003, xd_C1 (69.9) +0.046,
  xd_N1 (73.2) +0.075, xd_N1b (73.6) +0.073, their mean (75.6) +0.070; the other temperature seed's posterior
  (54.5) -0.019. Only naming_s0's range excludes zero. So neither "a naming-only posterior" nor "the expanded
  data" shows as a cause of a change; all but naming_s0 sit inside the 0.21 degC seed gap.

## Files and commands (run from the repo root)

    D=experiments/temp_posterior
    nice -n 10 uv run --offline python -I $D/extract.py
    nice -n 10 uv run --offline python -I $D/analyze.py
    nice -n 10 uv run --offline python -I $D/extra.py

- `extract.py`: forward passes of last.pt through `score_split.load_run` (EMA weights, own prior, BatchNorm
  recomputed on the run's own train mix), val groups fed as `score_flagship.predict` feeds them. Writes
  `groups_<run>.npz` beside itself (git-ignored; per group: owner, T, logits + log prior, 16 readings; per run: A,
  slope, log prior, species).
- `analyze.py`: every table above except the `extra.py` block; the gates and description lines it prints are not
  stored. Metrics `metrics.mae`, `metrics.balanced_mae`, `metrics.within_species_slope`;
  ranges `score_flagship.boot_table`, 2,000 recordist draws, seed 0, one set of draws for all columns, run once on
  all val and once without Poveda (as the scorecard does). Writes `results.json`.
- `extra.py`: per-recordist parts of the difference (sizes only, no names).
