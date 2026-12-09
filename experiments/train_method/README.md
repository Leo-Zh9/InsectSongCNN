# Training method: which way of training gives the most accurate networks

The approved plan, with every rule fixed before the first run, is PLAN.md (v2 with the four amendments and the
final safeguards at its end; those override anything earlier in it). Approved 8 Dec 2026.

- Goal: accuracy on new recordists. Species network: species-balanced top-1. Temperature network:
  recordist-balanced error. Compute is a 35 GPU-hour cap, with 14.2 h held for confirmation runs.
- Every run saves each pass's evaluated weights and per-recording val predictions (`passes/`). Checkpoint
  selection, the cross-fit and the live-stop simulation come from `model/select_pass.py`, never from the
  `val_top1` field in history.jsonl (that one ignores the species prior).
- Locked fold-1 test and ECO-test: untouched.

## Runs

| Job | Network | What changes | Command flags | Baseline |
|---|---|---|---|---|
| lr_range | species | learning-rate range test, train loss only | `model.lr_range` | |
| T0 | temperature | v3 recipe, seed 1 (variability, baseline) | `--seed 1` | v3_s0 (seed gap) |
| T1 | temperature | drop stage 2 | `--seed 1 --passes 4,0,10` | T0 |
| T5 | temperature | adaptive learning rate in the joint stage | `--seed 1 --passes 4,0,10 --lr-plateau` | T0 and T1 |
| S1 | species | one continuous schedule | `--seed 0 --task naming --eco-cache ... --schedule single` | species_s0 |
| S3 | species | species-balanced draws throughout | S1 plus `--draws-all-tempered` | species_s0 |
| T4 | temperature | joint from the start | `--seed 1 --passes 0,0,8` | T0 |
| T3 | temperature | temperature loss at half weight | `--temp-w 0.5` on the better of T0's and T1's recipe | T0 |
| S4 | species | dropout 0.2, weight decay 0.05 | S1 plus `--dropout 0.2 --wd 0.05`; only if the budget allows | species_s0 |

Run folders: data/.cache/flagship/tm_<job>. GPU time per job: ledger.tsv (all GPU time, scoring included).

## Known limits of the code

- A run resumed from a mid-pass checkpoint (only after a crash) does not repeat bit for bit: the transformer's
  dropout draws from torch's global random state, which the data loader also consumes. Resumes from a pass end
  are exact. Any resumed run is noted in the ledger.
- On CPU the val read also consumes that random state, so a run with val reads has different dropout noise from
  a `--no-val` run (species_s0) even with identical batches. Batches, schedule and draws are unaffected.

## Progress

- **8 Dec 19:00, learning-rate range test: no answer.** 500 batches with the learning rate ramped 0.01x to 100x
  of the current (1e-5 to 1e-1 for the non-ResNet group). The smoothed loss stayed at chance level (about 5.4,
  the log of the number of species) the whole way and only drifted up to 1.09x its minimum at the top: the network
  learns too little in 500 batches from its start for a rise to show, so no edge was found. The rule for the
  learning-rate arm needs an edge, so it is not triggered by this. A longer test (about 3,000 batches, 0.3 GPU h)
  is queued after the screening chain, since the learning-rate arm comes after confirmations anyway.
  0.05 GPU h.
- **8 Dec 19:02:** T0 started.
