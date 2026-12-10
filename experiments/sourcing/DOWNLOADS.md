# Downloads: iNaturalist and BioAcoustica raw audio

This file describes the raw audio downloaded from iNaturalist and BioAcoustica, with one manifest per source. It
holds 14,536 iNaturalist files (11.49 GB) and 1,714 BioAcoustica files (46.07 GB), and 260 BioAcoustica files
(20.69 GB) are listed but not fetched yet.

Nothing was preprocessed, capped or split, and no training set was built. Locked-test temperatures were not
read. It follows the survey in `README.md` (same folder).

## Summary

| | iNaturalist | BioAcoustica |
|---|---|---|
| Script | `data/fetch_inat.py` | `data/fetch_bioacoustica.py` |
| Manifest | `data/.cache/inat/records.csv` | `data/.cache/bioacoustica/records.csv` |
| Audio | `data/.cache/inat/audio/` | `data/.cache/bioacoustica/audio/` |
| Rows listed | 23,493 sound files (21,798 GBIF occurrences) | 3,700 Orthoptera recordings |
| Downloaded (`ok`) | 14,536 files, 11.49 GB, 75.0 h | 1,714 files, 46.07 GB, 75.2 h |
| Class species covered | 132 | 148 (120 of them with a thermometer reading) |
| Recordist keys | 3,614 | 36 |
| Failed | 0 | 1 (`BA51100`, a 4-byte file at the source) |
| Not fetched yet | none | 260 files, 20.69 GB (status `deferred_size_budget`) |

Shared code is `data/fetch_common.py`. Tests of the pure parts are `tests/test_fetch_sources.py` (no network).

Each source folder also holds `listing.csv` (the manifest before any download), `state.jsonl` (one line per
download attempt), `download.log`, and the cached name matches and API pages. All of it is git-ignored.

## What is not finished

- **260 BioAcoustica files (20.69 GB) are listed but not fetched.**
  - The first pass took every recording that has a thermometer reading and maps to a class species, then the
    smallest of the rest, so that both sources stayed under 60 GB together (they hold 57.56 GB).
  - The 260 files left are the largest of the rest (39 MB and up): 178 with a thermometer reading on a species
    outside the class list, and 82 on a class species without a reading. Their ids are in
    `data/.cache/bioacoustica/deferred.json`.
  - They are left out for now. The class list stays at 203 (notes/DECISIONS.md D7), so the 178 cannot train
    either network, and the 82 would add naming recordings only, from the same few tape recordists.
  - To fetch them (resumable, same filters, stops at the disk floor given):
    `uv run --offline python -I data/fetch_bioacoustica.py download floor=70`
- **4 BioAcoustica files over 1 GB are listed and skipped** (`skipped_over_1gb`): `BA47355` to `BA47358`,
  2.15 GB each, 11,179 s at 96 kHz, Leptophyes punctatissima, each with a thermometer reading.

## Filters

A file was fetched only when all of these held. Every other row is in the manifest with its reason in `status`.

| Rule | iNaturalist | BioAcoustica |
|---|---|---|
| Maps to a class species (the 203 species of fold-1 train rows) | required: 8,659 rows `skipped_not_class` | required unless the recording has a thermometer reading: 1,038 `skipped_not_class` |
| The file's own licence is CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA | 19 `skipped_licence` (17 CC BY-NC-ND, 1 CC BY-ND, 1 with none) | 232 `skipped_licence` (none stated) |
| Not by a fold-1 val or test recordist | 276 `held_recordist` (238 on class species; 16 held names, 15 on class species) | 451 `held_recordist` (Heller 430, Puskás 21; 140 on class species) |
| Still at the source | 3 `skipped_not_in_api` (observation deleted) | |
| One file at most 1 GB | | 4 `skipped_over_1gb` |

Status precedence: held recordist, then class, then licence (iNaturalist); held recordist, then licence, then
class (BioAcoustica). A row has one status, so a held recordist's unlicensed file counts as held.

### Licences of the downloaded files

| Licence | iNaturalist | BioAcoustica |
|---|---|---|
| CC BY-NC | 11,768 | 0 |
| CC BY | 2,247 | 1,439 |
| CC0 | 368 | 0 |
| CC BY-SA | 110 | 271 |
| CC BY-NC-SA | 43 | 4 |

The licence is the sound file's own (iNaturalist: the current value from the API; it agreed with the GBIF
copy on every class row). `licence`, `licence_url`, `rights_holder`, `source_record_url` and, for iNaturalist,
`attribution` carry what attribution needs. 99 downloaded BioAcoustica recordings state a licence but no
author and no rights holder.

## Held recordists

Held names are the recordists of fold-1 val and test rows (`data/splits/exp1_fold1.csv` joined to
`data/records.csv`), with every credit holding Poveda counted as held (`train_flagship.recordist`).

A name is **held** when any of these is true:
- it has the same `create_splits.name_key` as a held name or as one person of a joint credit;
- it has the same name tokens in any order;
- every token of one name is inside the other (two or more tokens);
- it has the same surname with compatible given names (K.-G. Heller and Klaus-Gerhard Heller).

Held rows are listed and not downloaded. `held_match` names the held recordist and the rule.

- **iNaturalist** checks the display name, the login, and the GBIF `recordedBy` and `rightsHolder`. Looser
  matches are flagged `possible_held` and still downloaded: a shared first or last name token, a held one-word
  name as a token, a login that contains a held surname or one-word name of six letters or more. **178
  downloaded rows carry `possible_held`** (319 in the whole listing). Most are first-name coincidences.
  `held_match` gives the rule so a later audio check can rank them.
- **BioAcoustica** checks every person of the author and rights-holder credits.
- **Fer Willemse is kept** (222 downloaded, flag `held_surname_other_person`). The held recordist is Luc
  Willemse. The given names differ, so the surname rule does not call them one person. The dates agree: the
  BioAcoustica recordings credited to Fer Willemse are from 1986 to 1989, with the Natural History Museum as
  rights holder, and every xeno-canto recording of Luc Willemse in `records.csv` is from 2024 or 2025.
- **The held list covers fold 1 val and test only.** Recordists of the ECO test set are a second held group.
  `held_match`, `held_recordist` and `possible_held` do not cover them, so a later leak screen has to.
- `known_recordist` names a recordist of `records.csv` that the row matches, with its fold-1 role. Train
  recordists are downloaded and may repeat audio we already have: S. Ingrisch 185 BioAcoustica files,
  Nelson Conceição and others 189 iNaturalist files.

## Species mapping

The 203 class names were matched to the GBIF backbone (`/v1/species/match`, order Orthoptera as a hint): 203
keys, no clashes. Three columns record the result: `species_source` is the name as the source gives it,
`species_mapped` is the class name or empty, and `species_match` says how it was matched.

- iNaturalist: all 14,796 class rows matched by the backbone species key GBIF already carries
  (`gbif species key`). 134 class species are listed, 132 downloaded.
- BioAcoustica: 1,590 rows on 183 class species, matched as follows:
  - `exact name`: 1,424.
  - `gbif synonym`: 122 (Chorthippus parallelus to Pseudochorthippus parallelus, Conocephalus discolor to C.
    fuscus, Metrioptera bicolor to Bicolorana bicolor and others).
  - `gbif fuzzy match`: 42 (spelling variants such as Metrioptera roeselli).
  - `gbif accepted name`: 2.

  Four synonym mappings merge names some authors keep apart and deserve a look: Ephippiger cunii and E.
  cruciger to E. diurnus, Omocestus kaestneri to O. viridulus, Polionemobius mikado to P. taprobanense,
  Bicolorana kuntzeni to B. kraussi. 58 downloaded rows are flagged `uncertain_id` (a question mark, cf. or sp.
  in the source name).

## iNaturalist

- Listing: the GBIF pages cached by the survey, nothing listed again.
- Details for the 13,639 class observations came from `api.inaturalist.org/v2`, 200 per request, 69 requests,
  one a second. They cover login, display name, description, observation fields, current grade, agreements,
  photos, app and sound licences.
- One row per sound file: `recording_id` is `INAT<observation id>_<sound id>`; `media_index` and
  `sounds_in_observation` are also given. 13,391 observations were downloaded; 948 have more than one sound.
- Files: m4a/AAC 7,674 (53%), mp3 3,619 (25%), wav 3,067 (21%), AAC under an mp3 name 176 (1%).
  Sample rate: 44.1 or 48 kHz 12,727 (88%), under 44.1 kHz 1,595 (11%, mostly 32 kHz), higher 214 (1%).
  Duration: median 13.9 s, 7.6% under 6 s, 2.7% over 60 s. Mono 9,362, stereo 5,174.
- All rows are still research grade. Agreeing identifications: one on 67% of observations, two on 29%.
- Text kept: `description`, `observation_fields` (JSON), `temperature_text` (299 rows mention a temperature,
  in free text and in either unit), `device_text`, `app`, `tags`.
- Media were fetched 4 at a time under a cap of 4 GB an hour, because iNaturalist asks for under 5 GB an hour.

### Things a later step should know

- **Levels are low.** In a random 300 files the median peak is -16 dBFS; 41% peak under -20 dBFS and 14% under
  -30 dBFS (BioAcoustica: median peak -6 dBFS, 5% under -20 dBFS).
- **The identification may not come from the sound.** 2,047 downloaded rows belong to observations that also
  have photos (`photos:N`), and 752 carry `vision_id` (the observer took the app's suggestion).
- **134 downloaded rows say the audio was altered** (`altered_audio_mentioned`): bat detector, heterodyne,
  time expansion. The whole listing has 136 rows with the flag. The other 2 are rows of held recordists, listed
  and not downloaded. Only iNaturalist rows carry the flag, so 136 is also the count over all sources in the
  screen's report (notes/DECISIONS.md D19).
- **573 files are byte-identical copies in 268 groups**; 113 groups span different observations, so one clip
  can carry two species labels. `sha256` finds them.
- One observer holds 1,033 of the files and the top ten hold 26%; Pterophylla camellifolia is 3,070 files.
  41 of the 132 species have under 5 files.
- 661 rows have obscured coordinates.

## BioAcoustica

- Listing: the tables the survey copied from `github.com/BioAcoustica/audioblast_ingest`. `bio.acousti.ca` was
  not called.
- Files came from `files.audioblast.org`, two streams, one request start a second.
- `recording_id` is `BA<node id>`. The listed size, sample rate and duration agreed with the files (one
  duration differs by more than 2 s).
- Files: wav 1,706, mp3 7, ogg 1. Sample rate: 44.1 or 48 kHz 1,461, higher (96 kHz) 205, under 44.1 kHz 48.
  Duration: median 114.6 s, 1.5% under 6 s, 70.6% over 60 s. 18 files are byte-identical copies in 8 groups.
- **Temperature:** 1,313 downloaded recordings have `temperature_start`, all in °C, 11 to 37. 1,185 also have
  `temperature_end`, and 889 are on class species (120 species). The fields are copied as given:
  `temperature_start`, `temperature_end`, `temperature_unit`, `humidity_start`, `humidity_end`,
  `humidity_unit`, `substrate_cage` (1,137 rows: cage or perch), and `temperature_where` (12 rows, text from
  other fields that mentions the thermometer, for example in the light of the bench lamp). `details` holds
  every field of the source as JSON.
- Recordists: W. J. Reynolds 553, D. R. Ragge 355, Fer Willemse 222, S. Ingrisch 185, G. H. Schmidt 59.
  `recordist_key` is surname and first initial for people, the whole name for organisations.

## Safety of the files

Files are untrusted:
- Names are built from our ids and a fixed list of extensions.
- Media hosts are checked against a list, and redirects elsewhere are refused.
- Partial files are `.part` until size and length agree.
- Only `ffprobe` and `ffmpeg` opened them, with the local-file protocol only.
- No account, key or sign-in was used, and requests carried a generic user agent and public ids only.
