# Species specialist: naming-only network on fold-1 train plus ECOSoundSet-train

Approved 8 Dec 2026 (Leo + GPT, option (c) of the step-5 proposal, after `experiments/split_networks/` and
`experiments/diagnostics/`). The design going forward is two independent paths:
- **species** from a naming-only network (this run, if it passes the rule below; otherwise `naming_s0`);
- **temperature** from v3, unchanged, with its own internal species probabilities. The species network's
  probabilities are not fed into v3's temperature reader (that made temperature worse: 3.37 vs 3.06 C).

## Run (fixed before it starts)

`species_s0`: `model.train_flagship --task naming --eco-cache data/.cache/eco/v3 --no-val`, seed 0.
- Data: fold-1 train (7,594 recordings) plus ECO-train (2,913 cached recordings, 34 recordists): 10,507 in all,
  71,891 windows, 2,247 batches per pass (v3: 1,669), so about 35% more compute than naming_s0.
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
