# Experiments

One folder per experiment. Each README gives the question, the answer, the numbers with 95% recordist-bootstrap
ranges, the method and how to reproduce it. All numbers are on fold-1 validation (val) unless a README says
otherwise; none touches the locked test sets. Dev is the second development set, the held-out iNaturalist observers.
Decision IDs refer to `notes/DECISIONS.md`.

| Folder | Question | Answer | Decisions |
|---|---|---|---|
| `dataset_feasibility/` | Can other public datasets add new recordists and better temperature labels? | For temperature only just, through ECOSoundSet; for naming, no | |
| `warming_twins/` | Does training on songs sped up as if warmer teach temperature? | No: the network responds to the sped-up copies, but nothing carries to real recordings | |
| `song_features/` | Which hand-measured song features carry temperature? | Almost all of it is pulse rate, mostly in crickets | |
| `diagnostics/` | Gradients, feature probes, calibration and curves of the existing networks | They name no split point for sharing between the tasks | N1 |
| `split_networks/` | Would naming or temperature do better with its own network? | Sharing helps temperature and hurts naming | N1, R16 |
| `cheap_reads/` | Would a weaker species prior, or the native sample rate, change naming? | No reliable gain | R5 |
| `eco_finetune/` | Does ECOSoundSet fine-tuning help v3? | Yes for naming, not for temperature | |
| `species_specialist/` | Naming-only network on fold-1 train plus ECOSoundSet train | 70.4% top-1, 60.7% species-balanced | |
| `train_method/` | Which training method gives the most accurate networks? | None of six candidates reaches the entry bar; no change to the recipe | R1 |
| `ensembles/` | Does averaging networks already trained beat the best single one? | Small naming gains; no ensemble from these runs adopted (NZ4 averages four later networks, R19) | R4, R10, R12, D40 |
| `pretrained_probe/` | Do frozen AudioSet Cnn14 features beat ImageNet ResNet-18? | No | N3 |
| `diversity/` | Does naming depend on recording count or recordist count? | These data cannot separate the two | D9, D16 |
| `per_species/naming/` | Where do the naming networks miss? | Per-species tables of misses on new recordists | |
| `per_species/temperature/` | Where does v3_s0 beat the species mean on temperature? | Lower recordist-balanced error than the species mean, range includes zero | |
| `spread/` | How far do the networks of record stray from their averages? | Naming runs from 0% to 100% per species; temperature errs 6 to 8 °C at the cold and hot ends | E6 |
| `geo_prior/` | Does the place and month of a recording help name the species? | About 1 point, only inside the training regions; a reference line | N6 |
| `out_of_fold/` | How does each species score on unheard recordists, with enough recordists to read a floor? | 68.0% top-1 on unheard recordists; 16 of 139 species reach 85%, and species held by one recordist score lowest | R21, E6 |
| `temp_labels/` | How far to trust typed temperature labels? | Label tiers and balance; no change to training | D8, D9 |
| `temp_posterior/` | Do better species probabilities lower temperature error? | No | N2 |
| `sourcing/` | Where can more training audio come from? | iNaturalist and BioAcoustica first; open hosts now exhausted | D3, D4, D25, D46 |
| `expand_data/` | Do iNaturalist, BioAcoustica and more xeno-canto recordings improve the networks? | Naming adopted (xd_N1), temperature rejected | D40, D39, E5 and others |
| `naming_checks/` | Checks on the expanded naming network: curves, averaging, errors, codec and loudness cues | Evidence for more seeds, the dev-set rule and noise mixing | R13, R14, D9 |
| `weather_labels/` | Weather-station temperatures against typed labels | Station blended with the species mean beats the CNN on 43 recordists; station labels on 647 extra recordings cut the error by 0.28 °C over two seed pairs and give the temperature network TW23; 2,517 station rows with lossy files do not beat it | N4, R15, R20, R22 |
| `scope/` | Which group of species can both networks be good on? | Both keep all 203; crickets are the headline group | N5 |
| `noise_mix/` | Does mixing background noise into training help naming? | Yes, adopted under R19: seeds 1 to 3 average +3.4 species-balanced on val (+0.2 to +5.4); the four-seed average replaces xd_N1 | D9, R14, R18, R19 |
| `temp_init/` | Does starting the temperature network from the expanded naming backbone help temperature? | No: seed 1 -0.14 °C, seed 0 +0.39; two-pair mean +0.13 (range -0.10 to +0.35), rejected | R16, E5 |
| `cricket_head/` | Does a cricket readings head lower temperature error on cricket val? | No: cricket d seed 1 -0.03 °C, seed 0 +0.44; two-pair mean +0.21 (range -0.12 to +0.52), rejected | R17, N5 |

## Settled research questions

These leave notes/RESEARCH_QUESTIONS.md: each is either a method already in use or a run deliberately not made.

- **Q2.1** How to determine the optimal initial learning rate? Untested. A 3,000-batch range test puts the edge at
  62.5 times the current rates (the current rate is 1.6% of it, below the plan's one-twentieth trigger; a 500-batch
  test finds no edge). No run tries the variant it points to, S1 at 6.25 times the rate (`train_method/`).
- **Q2.6** Can longer training at lower learning rates improve accuracy without increasing overfitting? Untested. The
  one slot goes to S2 (reduce-on-plateau, up to 24 passes), which has not run; v3_s0's stage 3 recovers from 3.54 to
  3.38 °C as the cosine rate falls.
- **Q2.7** Would stronger regularisation (dropout 0.2, weight decay 0.05) improve the species network? Untested. S4
  has not run. The one run with those settings, the joint network's control, also changes the draws and scores worse
  (+0.29 °C pooled, range +0.08 to +0.51; `warming_twins/`).
- **Q8.1** Should species-balanced top-1 remain the primary classification metric? Method, in use
  (`notes/DECISIONS.md` E2). It is noisy: 22 val species have one recording, each worth about 1.1 points.
- **Q8.2** How to show improvements consistent across recordists? Method: recordist-disjoint val, recordist-bootstrap
  ranges, recordist-balanced measures and results without Poveda, who holds 460 of the 856 val rows before the
  song-window filter (`notes/DECISIONS.md` E3). 71.0% of val recordings are at 44.1 or 48 kHz against 15.5% of
  train, and Poveda is 79% of val's low-rate group, so rate confounds recordist (`cheap_reads/`).
- **Q8.5** How to optimise hyperparameters efficiently within the available compute? Method: one screening run per
  candidate at a matched seed, an entry bar of half the threshold, then a fresh confirmation pair; per-pass saves
  replay selection on CPU. Six candidates face the screen; none passes. Use no grid, random, Bayesian or
  successive-halving search.
- **Q8.6** How to keep repeated experimentation from overfitting the validation set? Method: rules fixed before
  each evaluation, a second development set (`notes/DECISIONS.md` E1, R14), and the locked fold-1 test and ECO-test
  untouched. Fold-1 val is development data; the ensemble analysis alone adds 18 naming and 18 temperature
  differences on it (`ensembles/`).
