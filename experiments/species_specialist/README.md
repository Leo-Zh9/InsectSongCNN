# Species specialist: naming-only network on fold-1 train plus ECOSoundSet-train

Chosen 8 Dec 2026 (option (c) of the diagnostics step-5 proposal, after `experiments/split_networks/` and
`experiments/diagnostics/`). The design going forward is two independent paths:
- **species** from a naming-only network (this run, if it passes the rule below; otherwise `naming_s0`);
- **temperature** from v3, unchanged, with its own internal species probabilities. The species network's
  probabilities are not fed into v3's temperature reader (naming_s0's probabilities there made the
  recordist-balanced error worse: 3.37 vs 3.06 C, +0.31, range +0.01 to +0.67, `experiments/split_networks/`).

## Run (fixed before it starts)

`species_s0`: `model.train_flagship --task naming --eco-cache data/.cache/eco/v3 --no-val`, seed 0.
- Data: fold-1 train (7,594 recordings) plus ECO-train (2,913 cached recordings, 34 recordists): 10,507 in all,
  71,891 windows, 2,247 batches per pass (v3: 1,669).
  ECO-test (491 recordings, 12 recordists) and fold-1 val are never trained on. The locked test set is untouched.
- Species list, families and bases from fold-1 train alone (identical to v3 and naming_s0); the species prior
  covers the combined train.
- Schedule: v3's fixed 4/4/10 passes with its restarts and draws, final pass kept, no per-pass val read, no
  early stopping, nothing selected. This is a controlled comparison; it does not claim 18 passes is optimal.
- `naming_s0` stays as the classification baseline; v3_s0 and the raw audio are kept.
- Before the read: the train-side per-pass log (loss, train top-1) is checked for a normal plateau; if it has not
  plateaued, that is reported beside the verdict, and the run is not repeated.

## Read (once) and decision rule (set before results)

One paired read of fold-1 val (794 recordings, 59 recordists) with `model.score_split`, runs v3, naming_s0 and
species_s0, recordist bootstrap shared across columns. Reported: top-1 pooled, species-balanced and
recordist-balanced, and top-5.

- **Rule:** species_s0 replaces naming_s0 as the species network unless it is worse than naming_s0 with a
  range excluding zero, on top-1 or species-balanced top-1. (It trains on strictly more data, so the burden is on
  showing harm.)
- One seed: run-to-run spread is about 2 to 3 points of naming; every verdict carries that caveat.
- ECO-test naming is reported as description only and as development evidence: species_s0 trained on ECO-train
  and naming_s0 did not, so ECO-test would credit that exposure; no rule uses it, and if it ever influences a
  later choice it counts as development data, not independent evidence.

## Progress

- Trained 8 Dec (18 passes, no val reads). Train loss flattened at the end
  (0.919 then 0.914 over the last two passes; train top-1 99.2%). Log: logs/1_history.jsonl, logs/1_train.log.
- The chain's first read (logs/2_score.log) labelled this run `species`. score_split copies each run's
  predictions into the scored rows under its label, so the label overwrote every row's species field and the
  species-balanced figures silently equalled pooled top-1. That read is discarded (kept outside the repo).
  score_split now refuses labels that match a record field (`check_labels`, with a test), and the read was redone
  with the label `specialist` (logs/3_rescore.log, scores.json). Pooled and recordist-balanced figures were
  unaffected; only the species-balanced columns change.

## Results

Fold-1 val, 794 recordings, 59 recordists, 91 species; 95% recordist-bootstrap ranges, deltas paired.

| | top-1 | species-balanced top-1 | recordist-balanced top-1 | top-5 |
|---|---|---|---|---|
| v3 (seed 0) | 54.7% | 44.4% | 55.2% | 78.6% |
| naming_s0 | 65.2% | 55.7% | 67.9% | 83.5% |
| species_s0 | **70.4%** | **60.7%** | **70.5%** | **84.3%** |
| species_s0 minus naming_s0 | +5.2 [+2.2, +7.8] | +5.0 [+1.2, +6.6] | +2.5 [-5.0, +10.0] | +0.8 [-2.9, +2.9] |

- **Verdict by the rule: species_s0 replaces naming_s0 as the species network.** It is not worse on top-1 or
  species-balanced top-1; it is ahead on both with ranges excluding zero.
- One seed each. The ranges cover val sampling, not training noise, and two runs with identical settings have
  differed by up to 4.6 points (ctrl_s0 vs warm_s0, stage 1). So "ahead by about 5" is suggestive, not shown
  beyond training noise.
- Calibration is unchanged (expected calibration error 0.063 vs 0.060).
- What the +5.2 is: adding ECO-train to the naming-only network, together with what came with it (2,247
  batches per pass instead of 1,669, a species prior over the combined train, BatchNorm statistics recomputed on
  the combined mix at scoring, and no val reads, which changes dropout noise). These were not separated. The
  earlier step, v3 to naming_s0 (54.7% to 65.2%), is separating the networks on the same data.
- A naming gain only. naming_s0's probabilities fed into v3's temperature reader made the recordist-balanced
  error worse (+0.31 C, range +0.01 to +0.67); species_s0's were not tried there. Temperature stays with v3 and
  its own probabilities.

**ECO-test, description only (development evidence; no rule uses it).** 491 recordings, 12 recordists
(eco_test_description.json, from eco_test_read.py run at the repo root). species_s0 trained on ECO-train and naming_s0 did not, so this credits that
exposure: top-1 66.8% vs 55.2%, species-balanced 62.4% vs 51.6%, recordist-balanced 61.8% vs 51.6%.

Next: the species network's training recipe is tested in experiments/train_method (continuous schedule,
species-balanced sampling); species_s0 is its baseline.
