# experiments/naming_checks

This folder holds the scripts and raw outputs for a round of checks on the expanded naming network and its
control runs: training curves, averaging, error patterns, codec and loudness cues, and audio not yet used. The
checks run on CPU from saved files, and none of them scores a test part.

It is the evidence behind DECISIONS R13, R14, D4, D6 and D9. `evidence.md` is the write-up. The
scripts and their raw outputs are beside it, and the scripts that sections 4, 6 and 9 cite as `b2_sources`,
`b5_short`, `b6_dev`, `b7_dorsa_upper`, `b8_gate_sim`, `b10_curve` and `b11_bar` are in `B/`.

## Running

From the repo root, CPU only (the forward-pass scripts set four torch threads):

    nice -n 10 uv run --offline python -I experiments/naming_checks/NAME.py > experiments/naming_checks/NAME.out

`python -I` leaves the script's folder off the import path, so each script adds the folder of `common.py` itself.
Each script takes the repo root from its own file location. Order: `build_tables.py` first, then the scripts in
alphabetical order (`a_val` to `z_snr`, then `aa_gain_probe` to `af_pool_all`), then `B/` in number order. That
order satisfies every dependency below. `common.py` is the shared helper; do not run it.

- `d_swa.py` takes one run name: run it with `xd_N1` and again with `xd_N1b`. With `xd_C1` it stops on a field
  that run's `run.json` lacks (evidence section 2).
- `b_curves.py` reads the per-pass curves; `b_curves.out` is its output.
- `noise_probe.py` is outside the run order: `python -m experiments.naming_checks.noise_probe` runs it (its
  docstring gives the arguments), and it writes `noise_probe.json`.
- Keep no `i_units.out`: one line of it prints recording ids. `i_units.py` is here.
- `build_tables.py` and the five scripts that only make an intermediate (`d_swa`, `l_dev_p03`, `r_codec_probe`,
  `w_codec_ctrl`, `aa_gain_probe`) print progress and gate lines only and have no `.out` here.

## Intermediates

Each script writes its intermediates in its own folder, and git ignores them (`*.npz`, `*.pkl`). None is in the repo:
make them.

| file | made by | used by |
|---|---|---|
| `tables.pkl` | `build_tables.py` | `common.py`, so every script except the eight named under this table |
| `val_species.pkl` | `a_val.py` | `e_dev.py` |
| `swa_xd_N1.npz`, `swa_xd_N1b.npz` | `d_swa.py` | `m_swa_read.py`, `u_swa_stack.py`, `v_swa_dev.py` |
| `dev_p03.npz` | `l_dev_p03.py` | `n_dev_p03_read.py`, `B/b6_dev.py` |
| `codec_profiles.npz` | `q_codec.py` | nothing |
| `codec_probe.npz` | `r_codec_probe.py` | `s_codec_read`, `w_codec_ctrl`, `x_codec_ctrl_read`, `y_codec_power` |
| `codec_ctrl.npz` | `w_codec_ctrl.py` | `x_codec_ctrl_read.py` |
| `snr.npz` | `z_snr.py` | `ab_gain_read.py` |
| `gain_probe.npz` | `aa_gain_probe.py` | `ab_gain_read.py` |

Eight scripts do not import `common.py` and so run without `tables.pkl`: `build_tables.py`, `d_swa.py`,
`l_dev_p03.py`, `r_codec_probe.py`, `w_codec_ctrl.py` (it needs `codec_probe.npz`), `aa_gain_probe.py`,
`af_pool_all.py` and `B/b8_gate_sim.py` (a simulation; it reads no file).

Inputs outside this folder: `data/.cache/` (caches, run folders, `analysis/naming/species_s0_val.npz`),
`data/records.csv`, `data/clips.csv`, `data/splits/exp1_fold1.csv`, `experiments/sourcing/*.csv` and
`experiments/expand_data/` (`dev_scores.npz`, `dev_exclude_ids.txt`, `xc_subset.csv`, `selection.csv`,
`removed.csv`). `data/.cache/`, `dev_scores.npz`, `selection.csv` and `removed.csv` are not in git.

## What data the scripts touch

Train, fold-1 validation (val) and iNaturalist development (dev) rows. No script scores a test part, ECO-test
included, or uses a test temperature. Each kind of script keeps to that in its own way:

- Saved predictions (`common.load_pass` and the dev scores): the scripts open only `passes/pNN_val.npz` of
  a run, `species_s0_val.npz` and `dev_scores.npz` less `dev_exclude_ids.txt`. All hold val or dev rows only.
- `build_tables.py` keeps index rows whose part is `train` or `val`, and of the ECO and added caches the part
  `train` only. Its records come from `baselines.load_rows()`, which sets the temperature of every locked test row
  to None while `data/TEST_LOCK` exists (`baselines.locked_test_ids`). It keeps no temperature in `tables.pkl`.
- Forward passes (`d_swa`, `l_dev_p03`, `r_codec_probe`, `w_codec_ctrl`, `aa_gain_probe`) ask
  `finetune_eco.Joint.recordings` for the parts `val` and `inat_dev` only (`d_swa` also `train`, for BatchNorm
  statistics). ECO-test is the part `eco_test` of that view, and no script ever asks for it. `z_snr.py` reads cache
  windows for the ids of the saved val and dev predictions. `q_codec` and `r_codec_probe` take their per-bin statistics
  from train recordings.
- No script reaches `baselines.check_lock`: that check guards a scorer's `--eval test`, which nothing here calls.

Three scripts touch more than train, val and dev rows. None prints a value of a test row:

- `k_mp3.py` and `B/b5_short.py` open `data/splits/exp1_fold1.csv` and `data/records.csv` whole, not through
  `load_rows()`. Of val and test rows they use the split value and the recordist name, to leave those recordists out of
  the candidate pool (`B/b5_short.py` also prints the number of rows per split value). The candidate rows are xeno-canto
  rows in no split part; only of those do the scripts use a temperature (a count in `k_mp3.py`, the commonest values in
  `B/b5_short.py`).
- `a_val.py` takes the species to family table from every row of `data/records.csv`.
- `b_curves.py` opens `history.jsonl` of xd_N1c (the trainer's own `val_top1`) and prints passes 0 to 2 only, the
  passes section 1 uses.
