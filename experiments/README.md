# Experiments

One folder per experiment. Each README gives the question, the answer, the numbers with 95% recordist-bootstrap
ranges, the method and how to reproduce it. All numbers are on fold-1 validation unless a README says otherwise;
the locked test sets were not used. Decision IDs refer to `notes/DECISIONS.md`.

| Folder | Question | Answer | Decisions |
|---|---|---|---|
| `dataset_feasibility/` | Can other public datasets add new recordists and better temperature labels? | For temperature only just, through ECOSoundSet; for naming, no | |
| `warming_twins/` | Does training on songs sped up as if warmer teach temperature? | No: the network responds to the sped-up copies, nothing carries to real recordings | |
| `song_features/` | Which hand-measured song features carry temperature? | Almost all of it is pulse rate, mostly in crickets | |
| `diagnostics/` | Gradients, feature probes, calibration and curves of the existing networks | They name no split point for sharing between the tasks | N1 |
| `split_networks/` | Would naming or temperature do better with its own network? | Sharing helps temperature and hurts naming | N1, R16 |
| `cheap_reads/` | Would a weaker species prior, or the native sample rate, change naming? | No reliable gain | R5 |
| `eco_finetune/` | Does ECOSoundSet fine-tuning help v3? | Yes for naming, not for temperature | |
| `species_specialist/` | Naming-only network on fold-1 train plus ECOSoundSet train | 70.4% top-1, 60.7% species-balanced | |
| `train_method/` | Which training method gives the most accurate networks? | None of six candidates reached the entry bar; the recipe stays | R1 |
| `ensembles/` | Does averaging networks already trained beat the best single one? | Small naming gains; no ensemble adopted | R4, R10, R12, D40 |
| `pretrained_probe/` | Are frozen AudioSet Cnn14 features better than ImageNet ResNet-18? | No | N3 |
| `diversity/` | Does naming depend on recording count or recordist count? | The two cannot be separated with these data | D9, D16 |
| `per_species/naming/` | Where do the naming networks miss? | Per-species tables of misses on new recordists | |
| `per_species/temperature/` | Where does the temperature network beat the species mean? | Lower recordist-balanced error than the species mean, range includes zero | |
| `temp_labels/` | How far can typed temperature labels be trusted? | Label tiers and balance; no change to training | D8, D9 |
| `temp_posterior/` | Does a better species posterior lower temperature error? | No | N2 |
| `sourcing/` | Where can more training audio come from? | iNaturalist and BioAcoustica first; open hosts now exhausted | D3, D4, D25, D46 |
| `expand_data/` | Do iNaturalist, BioAcoustica and more xeno-canto recordings improve the networks? | Naming adopted (xd_N1), temperature rejected | D40, D39, E5 and others |
| `next_runs/` | Checks on the expanded naming network: curves, averaging, errors, codec and loudness cues | Evidence for more seeds, the dev-set rule and noise mixing | R13, R14, D9 |
| `weather_labels/` | Weather-station temperatures against typed labels | Station blended with the species mean beats the CNN on 43 recordists | N4, R15 |
| `scope/` | Which group of species can both networks be good on? | All 203 stay; crickets are the headline group | N5 |
