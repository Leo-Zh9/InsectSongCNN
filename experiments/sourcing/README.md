# Audio sourcing survey: what exists, how much, under what licence

Where can more training audio come from, especially from recordists the project has never heard? The unused
xeno-canto rows add many wav recordings, but most are by recordists already in train. iNaturalist is the largest
pool of new recordists, and BioAcoustica is the best new temperature source. The weakest species stay weak
whatever the source.

Metadata only: download no audio (HEAD requests check the file links), and read no locked-test temperatures.
Measure everything against fold 1 (`data/splits/exp1_fold1.csv`): 7,766 train recordings of 203
species by 32 recordists, and 108 recordists held out in val or test.

- Script: `experiments/sourcing/source_survey.py` (subcommands `pool`, `gbif`, `gbifdetail`, `inat`, `insectset`, `ecoonline`,
  `xcgap`, `bioacoustica`, `write`).
- Numbers: `results.json`. Per-species tables: the `.csv` files in this folder. Raw metadata:
  `data/.cache/sourcing/` (72 MB, git-ignored). The download that follows: `DOWNLOADS.md`.

## Headline

- **Unused xeno-canto rows** in `data/records.csv` add **4,215 wav recordings** to the 203 train species (+54%),
  but 3,880 are by the 2nd- and 4th-largest train recordists. Only 771 come from a recordist new to that species;
  94 species gain at least one new recordist and 44 gain two or more.
- **iNaturalist** is the largest pool of new recordists: 12,938 research-grade, licensed sound records on 130 of
  the 203 species, under 3,498 recordist names xeno-canto does not have; 96 species gain three or more names. Only
  2,779 files are wav (the rest m4a or mp3), and 81% are CC BY-NC.
- **BioAcoustica** (Natural History Museum tapes of two tape collectors) is the best new temperature source: 1,163
  usable recordings with a thermometer reading logged at the start (most also at the end), CC BY 4.0, wav, 688 of
  them on 93 train species.
- **The weakest species stay weak.** Of the 79 species with under 20 train recordings, 24 gain three or more new
  recordists from any surveyed source and 25 gain none.

## Part 1: rows of data/records.csv that are not in the split

Funnel for the 203 train species (`pool_train203_species.csv`, `pool_addable_ids.csv`):

| Step | Left |
|---|---|
| Rows outside the split, species in fold-1 train | 9,659 |
| Not time-expanded, not in `altered_recordings.csv`, no exclude override | 9,561 |
| At least 6 s | 5,809 |
| Recordist not in val or test (`create_splits.people` grouping, Poveda as one) | 4,574 |
| Not in a leak group with a val or test recording (`create_splits.leak_groups` on the union) | 4,528 |
| wav | **4,215** (mp3: 313 more) |

- **Dropped:** 3,755 rows are under 6 s (2nd-largest train recordist 2,792; largest held-out recordist 514), 1,733
  of them 5 s long. Before the other filters, six held-out recordists hold 564 (the largest), 508, 193, 98, 71 and
  65 rows.
- **Who:** of the 4,215, the 2nd-largest train recordist has 2,225, the 4th-largest 1,655, the 3rd-largest 76,
  then 58 smaller recordists. 45 of the 61 recordists are not in train at all, but they hold few recordings.
- **Temperature:** 2,472 have none, 1,738 a weather-service value, 5 a recordist value. This pool is for naming
  only.
- **Licences:** CC BY-SA 2,297; CC BY-NC-SA 1,860; CC BY-NC-ND 53; CC0 5.

| Subset of train species | Species | Train rec. | Addable wav | From a recordist new to the species | Species gaining 1+ / 2+ new recordists | mp3 |
|---|---|---|---|---|---|---|
| All | 203 | 7,766 | 4,215 | 771 | 94 / 44 | 313 |
| Under 20 train recordings | 79 | 838 | 398 | 149 | 21 / 3 | 19 |
| Under 50 train recordings | 149 | 2,985 | 1,865 | 549 | 57 / 19 | 133 |
| 1 or 2 train recordists | 98 | 2,112 | 620 | 306 | 30 / 7 | 28 |
| The 92 val species (`pool_val92_species.csv`) | 92 | 5,145 | 2,950 | 404 | 62 / 32 | 241 |

- **Largest additions:** Pholidoptera griseoaptera +292, Tettigonia viridissima +194 (11 new recordists),
  Chorthippus biguttulus +120, Leptophyes punctatissima +117, Ruspolia nitidula +96.
- **Size:** streaming the first 60 s as `prepare_data.py` does, 172,551 s of audio, about 82 GB (bitrate taken
  from the same recordist and device in `decoded.csv` for 3,641 rows). The mp3 option is under 0.5 GB. Native
  rates (2,730 of the 4,215 listed by ECOSoundSet): 192 kHz 730, 256 kHz 669, 44.1 kHz 584, 96 kHz 405, 384 kHz
  301; none under 44.1 kHz.
- **Fold 1 only:** against other folds' held-out recordists the 4,215 shrink to 4,191 (fold 2), 1,964 (fold 3),
  4,123 (fold 4) and 2,530 (fold 5), because the 2nd- and 4th-largest fold-1 train recordists are test
  recordists there.
- **New species** naming could take on without the temperature rule (`pool_new_species.csv`, wav, 6 s or more,
  held-out recordists removed): 16 species at 20 recordings and 3 recordists (542 recordings), 24 at 10 and 3.
  Counting val and test recordists too, xeno-canto holds 47 such species (1,929 recordings).

## What xeno-canto still holds

Counts of `data/records.csv` against every place a recording sits: `xc_untaken.py` writes `xc_untaken.json`, each
count with its rule. None of the untaken audio is on disk: raw audio stays off disk (D1), and no cache holds a
window of these rows. D41 and the robots file of xeno-canto.org bar a fetch.

- **The listing:** 37,137 recordings of 1,080 named species by 370 recordists. 30,596 carry a temperature, 4,100 of
  those a weather-service value, and 13,594 are eligible.
- **In use:** 7,594 recordings in the fold-1 train cache, 794 in the val cache and 4,353 in the locked test (the
  split table's count; nothing else of those rows enters the count). The added subset has 1,634 in its cache and
  340 in the late cache (D42).
- **In a table, in no cache:** 172 eligible train rows (110 of them mp3, which D1 skips), 62 val rows, 619 rows the
  split drops, 18 subset rows with no song window, and 43 selected rows that the leak screen takes out or, for 5,
  that have no file on disk.
- **Untaken:** 21,508 rows sit in no table and no cache. 7,624 name one of the 203 class species, and the
  selection's own steps (`select_xc_subset.py`, mp3 kept) leave 2,426 on 88 species by 60 recordists.

| Step | Left |
|---|---|
| Untaken rows that name a class species | 7,624 |
| Not time-expanded, altered or excluded by an override | 7,526 |
| An audio link and 6 s or more | 3,774 |
| Recordist not in val or test | 2,539 |
| No leak group shared with a val or test recording | 2,493 |
| Licence allows derived works (D5), recordist not in ECO-test | **2,426** (wav 2,127, mp3 299) |

- **Who:** 2,303 of the 2,426 come from 15 recordists a training cache already has. The other 123, by 45 new
  recordists, are all mp3. The selection rule takes none of the 2,127 wav rows: each comes from a recordist with
  a fold-1 train recording of its species, on a species with 50 or more.
- **Thin species:** 15 of the 79 class species under 20 train recordings gain rows, 19 in all; 41 of the 149 under
  50 gain 128. Every one of those rows is mp3.
- **Temperature:** the untaken files add almost nothing. No usable row on a class species carries a temperature its
  recordist typed: 1,195 carry a weather-service value, all from one recordist, 1,229 carry none and 2 a value
  outside the range. The typed labels left on class species are the 172 uncached train rows, 18 of them by 6
  recordists outside the fold-1 train cache.
- **Outside the 203:** 13,354 untaken rows name 877 other species, and 530 name none. The same steps leave 6,242.
  16 species reach 20 recordings from 3 recordists (551 recordings); with val, test and ECO-test recordists counted,
  47 do (1,911). 9,322 rows pass the row rule of `fetch_records.py` on species that fail its species rule: 297
  species have 10 or more such rows, and 282 of those have under 3 recordists. The steps leave 4,662 of the 9,322,
  120 of them by 18 recordists outside the fold-1 train cache.

## Part 2: other sources

| Source | Orthoptera sound holdings | On class species | Files | Field or lab | Temperature | Licence | Download | Leak risk | Blocker |
|---|---|---|---|---|---|---|---|---|---|
| xeno-canto, GBIF copy | 37,137, unchanged since the fetch (published 11 Nov 2026) | all | wav 36,062, mp3 1,075 | both | recordist-entered, air | CC BY-SA, BY-NC-SA mostly | per-file URLs, alive | is the project's data | none |
| xeno-canto, not on GBIF | GBIF copy is a subset (recordists must opt in). Of 16,386 xeno-canto recordings ECOSoundSet lists, 427 (2.6%) are missing, 399 of them NC-ND | 369 on 37 train species, 45 new names (one recordist 264) | wav | both | as xeno-canto | NC-ND mostly | API v3 | low | API key |
| iNaturalist | 71,063 sound observations; 27,853 research grade; 22,805 with a licence that allows derivatives (4,302 without NC); 4,844 all rights reserved; 204 ND. GBIF lists 21,798 | 13,639 on 134 train species (84 val species); 12,938 by 3,498 names new to the project | m4a 53%, wav 26%, mp3 21% of files; 44.1 kHz 58%, 48 kHz 33%, 7% under 44.1 kHz | field, phones | none (about 150 observations carry a temperature field) | CC BY-NC 81%, CC BY 15%, CC0 3% | per-file URLs via GBIF or API, alive | 196 records under a held-out recordist's name; logins hide others | none |
| observation.org | 3,628 on GBIF | 3,535 on 88 train species (58 val), 602 users | mp3 2,947, wav 870 | field, phones | none | **NC-ND 3,206**, NC 396, NC-SA 184, SA 21 | per-file URLs, alive | user ids only | licence |
| BioAcoustica | 3,700 recordings, 1,043 species, 127 GB | 1,424 on 181 train species (82 val); 1,090 usable on 136 | wav, 44.1 kHz (2,744), 96 kHz (565) | cage and field, tape | **start temperature on 1,526**, end on 1,361, cage or substrate noted | CC BY 2,075, CC BY-SA 1,388, none 232 | per-file URLs on files.audioblast.org, alive; tables on GitHub | largest held-out recordist 429 (test); 3rd-largest train recordist 469, probably repeating that recordist's xeno-canto uploads | none |
| DORSA (SysTax) | 3,367 records, 12,004 wav | 1,565 on 170 train species; 590 by 53 new names | wav | lab and field | not in GBIF | CC BY (record) | hosts down | largest held-out recordist 614, 3rd-largest train recordist 1,277, a museum collector | host down |
| ZFMK DORSA, ZFMK Sound Laboratory | 1,634 + 1,069 | 638 + 246 | mp3 | lab and field | 66 "estimated" notes | CC BY-SA | links 404 | largest held-out recordist 1,139; 3rd-largest train recordist 1,167 | links dead |
| Borror Lab (Ohio State) | 1,764 | 91 on 3 train species | mp3 | 60% captive | **1,441 with a temperature**, 92 species, 19 species with 10+ recordings over 8 C (1,199 recordings, mostly Oecanthus); units scrambled in the export | "Copyright Borror Lab" on media | host does not resolve | none (two research series, 1954 to 1957) | host, rights |
| ANSP (Otte tapes) | 4,008 clips, median 5.2 s | 59 on 5 train species | mp3 | field | spoken on tape for 2,034 clips; 250 named to species, 37 of those 6 s or longer | CC BY-NC | per-file URLs, alive | none | clip length |
| Tierstimmenarchiv | 145 on GBIF | 124 on 26 train species | mp3 "short" versions | field | none | CC BY-NC-SA | new host times out | none | host |
| PlutoF, Estonian Naturalists' Society, SNSB | 144 + 54 + 26 + 18 | about 210 | mp3 and wav | field | none | BY-SA, BY-NC | per-file URLs | none | none |
| InsectSet459 (Zenodo 18554693) | 14,221 Orthoptera files, 310 species: xeno-canto 7,228, iNaturalist 6,985 | iNaturalist part: 4,947 on 100 train species, 1,411 contributors | wav 8,825, mp3 5,396 | field | 4,908, all copied from xeno-canto | record CC BY 4.0, but 52% of Orthoptera files are NC by their own licence column | 3 zips, 83.7 GB | **1,032** of its xeno-canto files are in the project's val or test; 2,363 are in its train | none |
| InsectSet66 / 47 (Zenodo 8252141), InsectSet32 (7072196) | 2,887 files / 335 files, cut and resampled to 44.1 kHz mono | subset of the above plus the 2nd-largest train recordist's private files | wav | field | none | CC BY 4.0 | zips, 5.2 GB / 0.3 GB | edited copies of xeno-canto files: fingerprint check will not match | none |
| ECOSoundSet list of other platforms | 28,658 links: xeno-canto 16,386, iNaturalist 9,251, observation.org 2,469, MKB 270, MinIO 222, SNSB 18 | gives sample rate and licence per file | | | none | per file | links | | MKB links expired |
| Orthoptera Species File | about 2,050 sounds; audioBlast lists 202 | not counted | mp3 119, wav 83 | lab and field | in the title of 116 of the 202 | none stated on 198 | TaxonWorks | 3rd-largest train recordist, largest held-out recordist | API token |
| SINA | 265 wav of 203 North American species | 11 files on 5 train species; 57 species are in `records.csv` | wav, about 1.7 MB each | lab and field | not verified | CC BY-NC 3.0 | per-file URLs, alive | none | site unreachable from the survey host |
| Macaulay Library | not counted (search is behind a bot check) | | | | | request only, no self-service download | ticket | | account, request |
| Field cricket set (Zenodo 20596912) | 138 recordings, 48 marked males, one species not ours | 0 | wav, 782 MB | field | 24.3 to 32.7 C, to 0.1 C | CC BY 4.0 | one zip | none | none |
| UK field recordings (Zenodo 20625750) | 113 GB of 15 s AudioMoth clips at 96 kHz, mostly unlabelled | not counted | wav | field, passive | none | CC BY 4.0 | zip archives | none | none |
| Dryad cricket studies | spreadsheets of song measurements, not audio | | | | rearing or playback temperature | CC0 | | | |

- `gbif_sound_datasets.csv` lists all 18 GBIF datasets holding Orthoptera sound media (74,515 occurrences);
  `gbif_new_recordists_per_species.csv` and `inat_per_species.csv` give counts per species.
- **iNaturalist** concentrates on common species: of the 79 species under 20 train recordings, 30 are on
  iNaturalist with a median of 3 records. One, Pterophylla camellifolia (19 train recordings), has 2,860 records
  by 1,754 names. It also holds 73 species outside the 203 with 20 or more licensed sound observations, mostly
  North American (Hapithus saltator 596, Microcentrum rhombifolium 492, Gryllus pennsylvanicus 482, Oecanthus
  fultoni 305).
- **BioAcoustica temperatures:** 11 to 37 C, 94% whole degrees, by the two tape collectors, 625 and 385. 15 train
  species have 10 or more labelled recordings spanning 8 C or more (Chorthippus brunneus 50 over 18 C,
  C. biguttulus 47 over 21 C, C. mollis 28 over 17 C). Older names (Metrioptera roeselii, Conocephalus discolor)
  make class-species counts a lower bound. The two tape collectors and the museum are not among xeno-canto
  recordists.
- **Borror temperatures:** 1,248 of the 1,260 values marked °F lie between 10 and 35, and 141 of the 250 marked °C
  lie below 5. The counts treat them as Celsius, an assumption to check against the Borror catalogue.

## Part 3: inputs for a choice

`combined_per_species.csv` puts the three reachable naming sources side by side for each of the 203 species.

| Subset | Species | Pool wav (Part 1) | Species where the pool adds a recordist | iNaturalist records (wav) | Species with 3+ iNaturalist names | BioAcoustica usable | Species with 3+ new recordists from any | Species with none |
|---|---|---|---|---|---|---|---|---|
| All | 203 | 4,215 | 94 | 12,938 (2,779) | 96 | 1,090 | 124 | 34 |
| 92 val species | 92 | 2,950 | 62 | 12,176 (2,511) | 71 | 796 | 79 | 4 |
| Under 20 train recordings | 79 | 398 | 21 | 3,493 (613) | 16 | 134 | 24 | 25 |
| Under 50 train recordings | 149 | 1,865 | 57 | 4,834 (1,030) | 52 | 616 | 74 | 32 |
| 1 or 2 train recordists | 98 | 620 | 30 | 3,671 (692) | 22 | 222 | 36 | 30 |

### Naming network, by expected value

| Rank | Source | Adds for class species | Effort and size | Licence risk | Leak control it needs | Blocker |
|---|---|---|---|---|---|---|
| 1 | iNaturalist | 12,938 records, 3,498 new names, 96 species with 3+ | new fetch list from GBIF; roughly 10 GB (files are short); iNaturalist asks for throttled media downloads | 81% NC; 16 ND to drop | drop records whose name matches a val or test recordist (196); names are often logins, so also fingerprint against val and test audio; one observer can be many records: cap per observer and group by observer for any internal split | none |
| 2 | xeno-canto pool (Part 1) | 4,215 wav, 771 from new recordists, 94 species gain one | existing pipeline; 82 GB streamed | as in the current set; 53 NC-ND | already applied: recordist rule, leak groups; after decoding rerun `find_duplicates.py` over old and new | none |
| 3 | BioAcoustica | 1,090 usable on 136 species, about 30 recordists (the two tape collectors 358 and 255) | new fetch list; 10 GB for the first 60 s (47 GB whole) | CC BY, CC BY-SA | drop the largest held-out recordist by name; the 3rd-largest train recordist's files (173) likely repeat train audio: fingerprint, keep one | none |
| 4 | observation.org | 3,535 records, 602 users; 556 allow derivatives; 800 wav | per-file | 84% NC-ND | no way to match user ids to names: fingerprint | licence |
| 5 | InsectSet459 | the iNaturalist part is a filtered subset of rank 1 (6,985 files) | 83.7 GB in three zips | mixed per file | drop every file whose name holds an XC id in val or test (1,032) and every held-out recordist | none |
| 6 | xeno-canto beyond GBIF | at least 369 records, 45 names | API | NC-ND mostly | as Part 1 | API key |
| 7 | DORSA | 590 records by 53 new names on 119 species, wav | unknown | CC BY | drop the largest held-out recordist; fingerprint the 3rd-largest train recordist | hosts down |
| 8 | PlutoF, Estonian, SNSB, Tierstimmenarchiv | about 330 | per-file | mixed | name rule | host for TSA |

### Temperature network, by expected value

| Rank | Source | Labelled recordings | How measured | Class species | Format, licence | Blocker |
|---|---|---|---|---|---|---|
| 1 | BioAcoustica | 1,163 usable (213 species) | thermometer at start and end of the recording; cage or free insect noted; whole degrees | 688 on 93 train species; 15 species with 10+ over 8 C | wav 44.1 kHz from tape, CC BY | none |
| 2 | ECOSoundSet | already downloaded | air and substrate | see `experiments/dataset_feasibility/README.md` | wav, CC BY-NC | none |
| 3 | Borror Lab | 1,441 (92 species) | per recording, 60% captive; two 1950s research series | 19 species with 10+ over 8 C, mostly Oecanthus; 1 of the 19 is a train species | mp3, rights unclear | host, rights, units |
| 4 | Field cricket set | 138 | to 0.1 C, 48 marked males | none | wav, CC BY | none |
| 5 | ANSP Otte | 37 usable of 2,034 | spoken on tape | none | mp3 clips, CC BY-NC | clip length |
| 6 | Orthoptera Species File | 116 of the 202 listed | in the title, lab and field | not counted | mp3, no licence | API token |
| 7 | xeno-canto pool, iNaturalist, InsectSet459 | none new | weather service, none, or copies of xeno-canto | | | |

A thermometer reading at the calling insect exists at scale in two places: BioAcoustica (reachable) and Borror
(not reachable at the survey). Both are valuable for species outside the class list too: BioAcoustica has 475 labelled
recordings on 120 species outside the 203, Borror 1,199 on 19 well-covered species.

A thermometer reading at the calling insect exists at scale in two places: BioAcoustica (reachable) and Borror
(not reachable at the survey). Both also cover species outside the class list: BioAcoustica 475 labelled
recordings on 120 species outside the 203, Borror 1,199 on 19 well-covered species.

### Leak-control rules, by source

- **Every source:** drop a recording whose recordist matches a fold-1 val or test recordist after
  `create_splits.name_key` (joint credits split, Poveda as one); drop every xeno-canto id present in val or test.
- **Login sources** (iNaturalist, observation.org): the name rule cannot see a held-out recordist posting under a
  login. `find_duplicates.py` matches identical samples or truncated copies only, not re-encoded copies (m4a, mp3,
  resampled), so trust these only after a tolerant fingerprint check.
- **Re-publishers** of xeno-canto recordists (BioAcoustica, DORSA, OSF, InsectSet): the largest held-out recordist
  is a test recordist; the 2nd-, 3rd- and 5th-largest train recordists' files may be the same audio as train rows.
- **Other folds:** the Part 1 pool is clean for fold 1 only.
- **ECO-test:** no Part 1 recording is by an ECO-test recordist.

### Open choices

- **Non-commercial material.** 81% of the iNaturalist records and 45% of the Part 1 pool are NC; the current
  train set already holds NC-SA recordings. Whether a published model trained on NC audio counts as non-commercial
  use is a legal question this survey does not settle.
- **No-derivatives material.** observation.org is 84% NC-ND; 53 Part 1 rows and 16 iNaturalist rows are ND.
  Whether training is a derivative remains unsettled; storing spectrogram shards of ND audio is a closer case.
- **Lossy files.** mp3 stays out because the encoder cuts the top band, and 79% of the iNaturalist records are
  m4a or mp3: wav only leaves 2,779 records, all formats 12,938.
- **Share-alike.** CC BY-SA is the largest licence in the current train set and in BioAcoustica.
- **Recordings under 6 s.** 3,755 rows of train species drop out for length; 1,733 are 5 s long.
- **Class balance.** iNaturalist would add 2,860 records to one species that has 19 in train.
- **Fer Willemse** (232 BioAcoustica recordings): the surname rule drops this recordist because a held-out
  recordist shares the surname; they are different people.
- **New species.** 16 xeno-canto species and 73 iNaturalist species outside the 203 pass a 20-recording bar.

## Blockers

- **xeno-canto beyond GBIF:** the API v3 needs a key (expected gain about 3% more recordings, mostly NC-ND).
- **xeno-canto web pages:** a proof-of-work visitor check answers scripted requests, so leave the site's own totals
  unused; file links under `/sounds/uploaded/` answer normally.
- **Macaulay Library:** sign-in plus a media request; Macaulay usually refuses requests over 40,000 assets or 100
  species.
- **Borror Lab:** the mp3 host named in GBIF (`osuc.osu.edu`) does not resolve; files and terms need a request.
- **DORSA:** the SysTax hosts are down and the ZFMK links return 404.
- **Orthoptera Species File:** the TaxonWorks API needs a project token.
- **SINA:** `orthsoc.org` refuses the survey host's TLS version; the wav files answer on
  `ifasgallery.ifas.ufl.edu`.

## Metadata files fetched by hand

- `https://zenodo.org/api/records/18554693/files/InsectSet459_Train_Val_Test_Annotation.csv/content`
- `https://zenodo.org/api/records/8252141/files/InsectSet66_Train_Val_Test_Annotation.csv/content`
- `https://zenodo.org/api/records/18636037/files/online_recordings_metadata.csv/content`
- `https://raw.githubusercontent.com/BioAcoustica/audioblast_ingest/main/{recordings.csv,details.csv,taxa.txt}`
- `https://zenodo.org/api/records/13312646/files/archive.zip/content` (SINA media list)
- `https://api.audioblast.org/data/recordings/?source=osf`

## Limits of this survey

- Match species by exact binomial, so the counts miss synonyms (for example Metrioptera roeselii for Roeseliana
  roeselii) and class-species counts are lower bounds outside GBIF, where the backbone resolves names.
- "New recordist name" means no name key or surname in common with any recordist in `records.csv`; a login is
  always new by this rule.
- Durations and sample rates of iNaturalist files come from ECOSoundSet's list (9,251 files), not the files.
- The xeno-canto gap (2.6%) comes from the species ECOSoundSet covers and from recordings up to mid 2025.
- The 82 GB estimate assumes new rows of a recordist have the bitrate of that recordist's decoded rows.
