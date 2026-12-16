# Species specialist: naming-only network on fold-1 train plus ECOSoundSet-train

Train a network that only names species, on fold-1 train plus ECOSoundSet-train recordings.
It reaches 70.4% top-1 on fold-1 val (60.7% species-balanced), 5.2 points above `naming_s0`, so by the rule set
in advance it replaces `naming_s0` as the species network. xd_N1 later replaces it (notes/DECISIONS.md
D40).

It follows `experiments/split_networks/` and `experiments/diagnostics/`.

## Design

Species and temperature come from two independent paths:
- **Species** comes from a naming-only network (this run, if it passes the rule below; otherwise `naming_s0`).
- **Temperature** comes from v3, unchanged, with its own internal species probabilities.

Keep the species network's probabilities out of v3's temperature reader. Feeding `naming_s0`'s probabilities
in makes the recordist-balanced error worse: 3.37 vs 3.06 °C, +0.31, range +0.01 to +0.67
(`experiments/split_networks/`).

## Run (fixed before it starts)

`species_s0`: `model.train_flagship --task naming --eco-cache data/.cache/eco/v3 --no-val`, seed 0.

- **Data:** fold-1 train (7,594 recordings) plus ECO-train (2,913 cached recordings, 34 recordists). That is
  10,507 recordings, 71,891 windows and 2,247 batches per pass (v3: 1,669).
- **Never trained on:** ECO-test (491 recordings, 12 recordists) and fold-1 val. The locked test set is
  untouched.
- **Species list, families and bases:** from fold-1 train alone (identical to v3 and `naming_s0`). The
  species prior covers the combined train.
- **Schedule:** v3's fixed 4/4/10 passes with its restarts and draws. Keep the final pass, with no
  per-pass val evaluation, no early stopping, and no selection. This is a controlled comparison and does
  not claim that 18 passes is optimal.
- **Kept as they are:** the run keeps `naming_s0` as the classification baseline and leaves v3_s0 and the raw
  audio in place.
- **Plateau check:** before the val evaluation, check the train-side per-pass log (loss, train top-1) for a
  normal plateau. If it has not plateaued, report that beside the verdict, and do not repeat the run.

## Evaluation and decision rule (set before results)

Run one paired evaluation of fold-1 val (794 recordings, 59 recordists) with `model.score_split`. It covers
v3, `naming_s0` and `species_s0`, with one recordist bootstrap shared across columns. Report top-1 pooled,
species-balanced and recordist-balanced, and top-5.

- **Rule:** `species_s0` replaces `naming_s0` as the species network unless it is worse than `naming_s0` with a
  range excluding zero, on top-1 or species-balanced top-1. It trains on strictly more data, so the burden is on
  showing harm.
- **Seed caveat:** there is one seed, and run-to-run spread is about 2 to 3 points of naming. Every verdict
  carries that caveat.
- **ECO-test:** report naming on ECO-test as description only and as development evidence. `species_s0`
  trains on ECO-train and `naming_s0` does not, so ECO-test would credit that exposure. No rule uses it. If it
  ever influences a later choice, it counts as development data, not independent evidence.

## Run notes

- **Training:** 18 passes, no val evaluation during training. Train loss flattens at the end (0.919 then 0.914
  over the last two passes; train top-1 99.2%). Logs: logs/1_history.jsonl, logs/1_train.log.
- **Scoring:** score under the label `specialist` (logs/3_rescore.log, scores.json). A first scoring under
  the label `species` overwrites each row's species field and no longer counts. `score_split` now refuses a label that
  matches a record field (`check_labels`, with a test).

## Results

Fold-1 val: 794 recordings, 59 recordists, 91 species. Ranges are 95% recordist-bootstrap ranges, and deltas are
paired.

| | top-1 | species-balanced top-1 | recordist-balanced top-1 | top-5 |
|---|---|---|---|---|
| v3 (seed 0) | 54.7% | 44.4% | 55.2% | 78.6% |
| naming_s0 | 65.2% | 55.7% | 67.9% | 83.5% |
| species_s0 | 70.4% | **60.7%** | 70.5% | 84.3% |
| species_s0 minus naming_s0 | +5.2 [+2.2, +7.8] | +5.0 [+1.2, +6.6] | +2.5 [-5.0, +10.0] | +0.8 [-2.9, +2.9] |

**Verdict by the rule:** `species_s0` replaces `naming_s0` as the species network (xd_N1 later replaces it,
notes/DECISIONS.md D40). It is not worse on top-1 or species-balanced top-1. It is ahead on both, with ranges
excluding zero.

Caveats and context:
- **One seed each.** The ranges cover val sampling, not training noise. Two runs with identical settings
  differ by up to 4.6 points (ctrl_s0 vs warm_s0, stage 1). So "ahead by about 5" is suggestive, not shown
  beyond training noise.
- **Calibration is unchanged:** expected calibration error 0.063 vs 0.060.
- **What the +5.2 is:** adding ECO-train to the naming-only network, together with what comes with it. That is
  2,247 batches per pass instead of 1,669, a species prior over the combined train, BatchNorm statistics
  recomputed on the combined mix at scoring, and no val evaluation during training, which changes dropout noise.
  The run does not separate these. The earlier change, v3 to `naming_s0` (54.7% to 65.2%), separates the networks on the
  same data.
- **A naming gain only.** `naming_s0`'s probabilities fed into v3's temperature reader make the
  recordist-balanced error worse (+0.31 °C, range +0.01 to +0.67). No run tests `species_s0`'s there.
  Temperature comes from v3 and its own probabilities.

### ECO-test (description only)

This is development evidence, and no rule uses it. It covers 491 recordings from 12 recordists
(eco_test_description.json, from eco_test_read.py run at the repo root). `species_s0` trains on ECO-train and
`naming_s0` does not, so this credits that exposure:

| | species_s0 | naming_s0 |
|---|---|---|
| Top-1 | 66.8% | 55.2% |
| Species-balanced | 62.4% | 51.6% |
| Recordist-balanced | 61.8% | 51.6% |

experiments/train_method/ then screens its training recipe (no candidate reaches the entry bar).
