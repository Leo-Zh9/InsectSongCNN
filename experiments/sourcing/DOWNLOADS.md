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

- **Not fetched:** 260 BioAcoustica files (20.69 GB) are listed but not fetched.
  - The first pass took every recording that has a thermometer reading and maps to a class species, then the
    smallest of the rest, so that both sources stayed under 60 GB together (they hold 57.56 GB).
  - The 260 files left are the largest of the rest (39 MB and up): 178 with a thermometer reading on a species
    outside the class list, and 82 on a class species without a reading. Their ids are in
    `data/.cache/bioacoustica/deferred.json`.
  - They are left out for now. The class list stays at 203 (notes/DECISIONS.md D7), so the 178 cannot train
    either network, and the 82 would add naming recordings only, from the same few tape recordists.
  - They are not fetched under D41: files.audioblast.org disallows Claude agents and sets `ai-train=no`.
- **4 BioAcoustica files over 1 GB are listed and skipped** (`skipped_over_1gb`): `BA47355` to `BA47358`,
  2.15 GB each, 11,179 s at 96 kHz, Leptophyes punctatissima, each with a thermometer reading.

## Filters

A file was fetched only when all of these held. Every other row is in the manifest with its reason in `status`.

| Rule | iNaturalist | BioAcoustica |
|---|---|---|
| Maps to a class species (the 203 species of fold-1 train rows) | required: 8,659 rows `skipped_not_class` | required unless the recording has a thermometer reading: 1,038 `skipped_not_class` |
| The file's own licence is CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA | 19 `skipped_licence` (17 CC BY-NC-ND, 1 CC BY-ND, 1 with none) | 232 `skipped_licence` (none stated) |
| Not by a fold-1 val or test recordist | 276 `held_recordist` (238 on class species; 16 held names, 15 on class species) | 451 `held_recordist` (two held recordists, 430 and 21; 140 on class species) |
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
- it has the same surname with compatible given names (initials against the spelled-out given names).

Held rows are listed and not downloaded. `held_match` names the held recordist and the rule.

- **iNaturalist** checks the display name, the login, and the GBIF `recordedBy` and `rightsHolder`. Looser
  matches are flagged `possible_held` and still downloaded: a shared first or last name token, a held one-word
  name as a token, a login that contains a held surname or one-word name of six letters or more. **178
  downloaded rows carry `possible_held`** (319 in the whole listing). Most are first-name coincidences.
  `held_match` gives the rule so a later audio check can rank them.
- **BioAcoustica** checks every person of the author and rights-holder credits.
- **Shared surname:** a recordist who shares a surname with a held recordist is kept (222 downloaded, flag
  `held_surname_other_person`). The given names differ, so the surname rule does not call them one person. The
  dates point to two people: the BioAcoustica recordings are from 1986 to 1989, with a natural history museum as
  rights holder, and every xeno-canto recording of the held recordist in `records.csv` is from 2024 or 2025.
- **The held list covers fold 1 val and test only.** Recordists of the ECO test set are a second held group.
  `held_match`, `held_recordist` and `possible_held` do not cover them, so a later leak screen has to.
- `known_recordist` names a recordist of `records.csv` that the row matches, with its fold-1 role. Train
  recordists are downloaded and may repeat audio already held: one recordist with 185 BioAcoustica files,
  and 189 iNaturalist files by several recordists.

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
- Recordists: the five largest credits hold 553, 355, 222, 185 and 59 files.
  `recordist_key` is surname and first initial for people, the whole name for organisations.

## Safety of the files

Files are untrusted:
- Names are built from the project's ids and a fixed list of extensions.
- Media hosts are checked against a list, and redirects elsewhere are refused.
- Partial files are `.part` until size and length agree.
- Only `ffprobe` and `ffmpeg` opened them, with the local-file protocol only.
- No account, key or sign-in was used, and requests carried a generic user agent and public ids only.

## Second round: late iNaturalist, GBIF sound datasets and late xeno-canto rows

This round added 621 training recordings in three caches of their own (`data/fetch_more.py`). Every new row is
train only (notes/DECISIONS.md D31). Nothing held before was rewritten.

- **Screen:** one frozen rerun of `data/build_expansion.py` with a fourth source, `gbif`. It froze
  `data/.cache/expand/snap/selection_for_N1.csv` and `removed_for_N1.csv`.
- **Late scan:** `data/scan_late_rows.py` scored every late row against every held fingerprint. One late
  iNaturalist file scored 0.0879 against an ECO-test fingerprint. It is on `data/.cache/expand2/drop_ids.txt`
  (the existing hand list plus that id), and the rerun removed it. It is also on the tracked D38 list,
  `experiments/expand_data/drop_ids.txt`, so a rerun with the default list removes it too.
- **Cap:** `model/cache_ext.py --cap-used` counts v3's used iNaturalist rows first, so no species passes 200
  (D10).
- **Attribution:** `data/make_attribution_more.py` writes `data/.cache/expand2/attribution_v4.csv`. It is
  git-ignored because it holds credits.
- **Raw audio:** deleted once the caches were built and checked. Listings, state and API pages are kept.

| Source | Read on 10 Dec | Listed | Downloaded | Prepared (D15) | Kept by the screen | In cache |
|---|---|---|---|---|---|---|
| xeno-canto rows not on disk at the N1 rerun | the 345 `not_downloaded` rows of the freeze pair; shards already on disk | 345 | 0 (none needed) | 344 | 340 | 340, `xc/v4_late` |
| iNaturalist uploads the 23 Nov export lacks | api.inaturalist.org/v1, research grade with sound, 128 class taxa under the cap | 951 files | 260 | 181 | 94 | 94, `inat_late/v4` |
| GBIF sound datasets | api.gbif.org occurrence search, order Orthoptera, media type Sound | 7,101 files | 271 | 233 | 188 | 187, `gbif_media/v4` |

- **iNaturalist:** 682 files had no licence or a no-derivatives licence, and 9 were by held recordists. 74 were
  under 44.1 kHz and 5 under 4.9 s. The screen removed 75 by the home range and 12 by other rules.
- **GBIF datasets in the cache:**
  - PlutoF `My naturesounds` (`cb6e66f1`): 114.
  - Estonian Naturalists' Society (`f1c4df18`): 36.
  - ANSP Entomology (`20524cf7`): 27.
  - PlutoF reference-based (`ca9b1ee0`): 10.
- **GBIF datasets with nothing in the cache:**
  - IBF Orthoptera monitoring (`6454fdd4`): all 18 removed by the screen.
  - Tierstimmenarchiv (`b7ec1bf8`): https redirects to another host.
  - ZFMK DORSA (`72309d40`): no https; 1,139 of its files are by held recordists.
  - ZFMK Sound Laboratory (`bc7c19ec`): no https.
- **Licences in the caches:**
  - xeno-canto: CC BY-NC-SA 335, CC BY-SA 5.
  - iNaturalist: CC BY-NC-SA 57, CC BY-NC 25, CC BY 6, CC BY-SA 5, CC0 1.
  - GBIF: CC BY-NC 117, CC BY-SA 70.
- **Caches:**

  | Cache | Size | Recordings | Windows | Species |
  |---|---|---|---|---|
  | `xc_late=data/.cache/expand/xc/v4_late` | 1.0 GB | 340 | 2,885 | 56 |
  | `inat_late=data/.cache/expand/inat_late/v4` | 118 MB | 94 | 324 | 24 |
  | `gbif=data/.cache/expand/gbif_media/v4` | 245 MB | 187 | 672 | 28 |

- **Thin classes (under 100 train recordings):** 269 of the 621 recordings, on 38 thin classes. 58 of them are
  by recordist names the project did not hold (15 names, 15 classes). The xeno-canto rows are all by known names.
- **Date, time and place:** each cache folder holds `meta_rows.csv` (`data/cache_meta.py`) with date, time,
  coordinates, country and any thermometer value.

  | Cache | Date, time and coordinates | Thermometer value |
  |---|---|---|
  | xc_late | 339 of 340 | 1 |
  | inat_late | 91 of 94 | 0 |
  | gbif | 150 of 187 | 1 |

  The GBIF dates include 14 that give only a year or a month.

## Third round: the D41 check of every host

D41 (notes/DECISIONS.md) allows new audio only from a host that passes all of these:
- its robots.txt lets ClaudeBot, Claude-Web, anthropic-ai and `*` fetch the path;
- it states no AI or text-and-data-mining reservation;
- its terms allow automated download;
- it needs no account or bot check;
- each file carries an open licence.

`data/source_policy.py` checks a host before `data/fetch_more.py` fetches from it. It reads robots.txt,
`/.well-known/tdmrep.json`, the headers of one file, and a table of terms read by hand. Verdicts are appended to
`data/.cache/policy/verdicts.jsonl`. No new recording reached a cache in this round.

| Host | Verdict | Why |
|---|---|---|
| api.gbif.org | allowed | open robots.txt; the GBIF API docs invite scripted use (the terms pages on www.gbif.org sit behind a bot check) |
| s3.hpc.ut.ee (PlutoF, Estonian Naturalists' Society) | allowed | robots.txt answers 403, so no rules apply; no restricting terms |
| ans-images.ansp.org (ANSP) | allowed | robots.txt answers 404; no terms page |
| datadryad.org | allowed, one request every 5 s | Crawl-delay 5; CC0 data |
| commons.wikimedia.org | blocked | the Wikimedia User-Agent policy (contact address) covers every Wikimedia host; robots.txt also disallows /w/ and the API for every agent |
| upload.wikimedia.org | blocked | its User-Agent policy asks for a contact address the project does not send; a generic agent is answered 429 |
| files.audioblast.org (BioAcoustica files) | blocked | robots.txt disallows Claude agents and sets `ai-train=no` |
| zenodo.org | blocked | answers 403 "unusual traffic" |
| archive.org | blocked | terms page not readable |
| suche.tierstimmenarchiv.de | blocked | no answer |
| www.tierstimmenarchiv.de | blocked | redirects to the museum site |
| biocase.zfmk.de, media.snsb.info | blocked | terms not read; ZFMK files answer 404 on https |
| inaturalist.org (every host), xeno-canto.org, observation.org | blocked | D41 |

- **Held data stays (D41).** The three hosts behind the second-round GBIF cache pass. What is held from
  BioAcoustica stays, but nothing more is fetched from its file host. This includes the 260 deferred files above.
- **GBIF:** a facet over every Orthoptera sound occurrence lists 18 datasets. Beyond those read in the second
  round, none adds class-species files under D41:
  - xeno-canto's copy (`ecce3417`) is under D41;
  - Borror (`f11db245`) is under copyright;
  - DORSA (`8ea44a78`) and three SINP datasets carry no media licence;
  - IAvH-CSA and NatureMapr have no class species.
- **Wikimedia Commons:** 507 file pages under Category:Audio_files_of_Orthoptera were read.
  - 414 are copies of BioAcoustica and 1 is a copy of an iNaturalist file. Copies are listed and not fetched.
  - 58 are on class species with an open licence: 23 species, 11 credited authors, 8 slowed or time-expanded.
  - 2 files were fetched before the 429s (`WMC4651458`, `WMC16233816`). Both are deleted, with their download
    lines in `data/.cache/commons/state.jsonl`. Nothing went to a cache.
- **Dryad:** 84 datasets were found by Orthoptera song queries. All are CC0. The six with large file sets hold
  tables, models and laser data, and none holds song audio.
- **Figshare:** the one class-species audio set has no licence.

## Fourth round: duplicate filter, in-house temperature labels, more hosts

No new recording reached a cache in this round. Every host that holds class-species song audio with open files is
either already in use or blocked by D41.

- **Duplicate filter (`data/dedup.py`).** It runs before caching. `model/cache_ext.py --dedup-pass` refuses to
  build a new cache unless every selected id passed `dedup check`.
  - A candidate is a duplicate of a held recording when any of these hold:
    - **same file:** the same file id on another mirror, or the same content hash;
    - **same audio:** a fingerprint match. Against val, dev or locked rows the threshold alone is enough. Against
      training rows it also needs D30 evidence (a score of 0.30, or dates within 3 days, or places within 30 km,
      55 km when an iNaturalist place is obscured);
    - **same session:** the same recordist, date, place (within 1 km) and species, with a score of 0.30 (with no
      fingerprint, the same start minute and a length within 2 s).
  - The held copy is kept.
  - The audit covers 24,379 held rows, the held-out sets included (read as ids, decoded-audio hashes and
    fingerprints only). It found:
    - no id match across a split;
    - 44 fingerprint hits across a split, all 0.083 to 0.148, listed as `held_out_hit` in `split_crossing.csv`;
    - 358 proposed removals of train rows, by direct hits only: 315 pair two training rows, 43 carry a
      `held_out_hit`.
  - Nothing is removed, and training data stays as it is; the filter applies to new data (notes/DECISIONS.md
    D44). The proposed removals are in `data/.cache/dedup/audit/proposed_removals.csv`, with every pair in
    `pairs.csv` and the counts in `summary.json`.
  - `data/records.csv` holds the locked test rows. `dedup.guard_locked` refuses it before it is opened when a
    locked id is asked for or no id list is given.
- **In-house temperature labels (`data/inhouse_labels.py`).** No label is drawn from the song.
  - The labels go in new columns `label_kind`, `label_c` and `label_detail` of each cache's `meta_rows.csv`.
    They never go in `temperature_c`, and the trainer does not read them.
  - The v3 inat, xc and bioacoustica caches now have a `meta_rows.csv` too.
  - Rows that already have a typed value get no label. The parser agrees with the typed value on 946 fold-1 or xc
    train remarks (mean absolute error 0.04 degC; 2 rows are over 2 degC off).

  | Cache | typed_field | remark_explicit | remark_read | station (R15) |
  |---|---|---|---|---|
  | inat (v3) | 6 | 22 | 6 | 519 (R15's wx labels as built) |
  | xc (v3) | 0 | 0 | 0 | 107 (R15's wx labels as built) |
  | inat_late | 0 | 0 | 0 | 6 |
  | gbif | 0 | 5 | 12 | 17 |

  - The 18 hand readings are in `data/.cache/labels/remark_read.csv`, each with its reason. A bare "degrees" on
    one American collector's ANSP tapes is read as degF from 61 to 76 and as degC from 20 to 30.6.
  - Station labels for the v4 caches use `experiments/weather_labels` unchanged. 16 more station-years came from
    data.meteostat.net through the gate (`inhouse_labels.py fetch-stations`).
  - No paper or dataset table gave a temperature per recording id, so `paper_table` is empty.
- **Hosts.**

  | Host | Verdict | Why |
  |---|---|---|
  | data.meteostat.net | allowed (station temperatures only) | no robots rules or content signal; terms bar only automated account creation; data CC BY 4.0 |
  | api.osf.io, files.osf.io, data.nhm.ac.uk, www.sciencebase.gov, biocache-ws.ala.org.au | blocked | robots.txt disallows Claude agents |
  | api.datacite.org | blocked | its docs ask scripted clients for a contact user agent |
  | orthsoc.org, sina.orthsoc.org, buzz.ifas.ufl.edu (SINA) | blocked | TLS failure and 406 to a generic agent; terms not read |
  | figshare.com, dataverse.harvard.edu, data.mendeley.com, idigbio, songsofinsects.com and others | blocked | terms not read, or all rights reserved |

- **Dryad** (`data/fetch_round4.py dryad list`, behind the gate, one request every 5 s): 409 datasets came from
  45 song and temperature queries. 6 hold audio, 46 files in all, and none is of a class species:
  - *Teleogryllus oceanicus*: 5 flatwing files and 1 synthetic chorus;
  - song models: 4 files;
  - Panama katydid soundscapes: 27 clips;
  - bumblebees: 8 archives;
  - a scorpion: 1 file.

  All are listed, none fetched. No dataset gives a temperature per recording.
- **Out of class, listed and not cached:** 5,147 open-licence GBIF sound files of 360 non-class names. All are on
  https.
  - 3,949 are ANSP, of which 584 carry an explicit temperature note and 1,133 a bare number.
  - 1,566 are crickets (130 species).
  - The counts per species are in `data/.cache/sourcing4/out_of_scope_gbif.csv`.

## Fifth round: the unread hosts, SINA, and out-of-class species

No new recording reached a cache in this round, and no audio was downloaded. Every host read this round is blocked
under D41, and no out-of-class species reaches the class bar on hosts that pass it.

- **Code:** `data/fetch_round5.py` (`hosts`, `candidates`), tests in `tests/test_fetch_round5.py` (no network).
  `hosts` runs `data/source_policy.check_host` with this round's terms added. The check blocks a host that answers
  a generic agent with an AWS WAF challenge or a Mod_Security refusal, or whose file answers 401, 403, 406 or 429
  (notes/DECISIONS.md D43). The verdicts are appended to `data/.cache/policy/verdicts.jsonl`.
- **Hosts.**

  | Host | Verdict | Deciding clause or answer |
  |---|---|---|
  | figshare.com, api.figshare.com, ndownloader.figshare.com | blocked | Acceptable Use bars "robots, scripts, or spiders" that "crawl, scrape, spider or mine" without written authorisation; figshare.com also answers an AWS WAF challenge, so its terms were read from a search index copy |
  | dataverse.harvard.edu | blocked | AWS WAF challenge on every path; its terms pages answer 403 |
  | borealisdata.ca, dataverse.nl, dataverse.no, entrepot.recherche.data.gouv.fr, data.inrae.fr, edmond.mpg.de (Dataverse) | blocked | robots.txt disallows `/api/` for every agent (the allow-list pattern Dataverse recommends) |
  | data.mendeley.com | blocked | robots.txt disallows `/api/`; terms 3.5: no "spider- or bot-like system" without written permission; the footer reserves "text and data mining, AI training" |
  | api.idigbio.org, search.idigbio.org, idigbio.gbif.us (iDigBio) | blocked, nothing lost | the API answers 410: it is retired and the data is served through the GBIF API, which the earlier rounds already searched; the new portal's robots.txt disallows `/occurrence` |
  | songsofinsects.com | blocked | footer "All Rights Reserved"; no licence on any file |
  | sina.orthsoc.org (SINA) | blocked | Mod_Security answers 406 to the generic agent on robots.txt and every path; licence and terms would pass |
  | orthsoc.org, entnemdept.ufl.edu, buzz.ifas.ufl.edu (other SINA routes) | blocked | orthsoc.org fails TLS; the old UF path redirects to orthsoc.org; buzz.ifas.ufl.edu no longer resolves |

- **SINA is the one lead with temperatures.** Read with the built-in page reader, not through the gate:
  - its FAQ allows reuse of its images and sounds under CC BY-SA 4.0, the licence of the Orthoptera Species File;
  - each recording's caption gives the place and the air temperature (for example four tree cricket recordings at
    12.5, 18.3, 24.8 and 30.3 degC, and a synchrony recording);
  - on class species it holds few recordings: 1 each of *Acheta domesticus* and *Gryllodes sigillatus* and 2 of
    *Gryllus assimilis*, each with a temperature (a third *G. assimilis* file is "used by permission" of another
    recordist);
  - most recordings come from one tape library, so a species seldom has 3 recordists;
  - its full archive copies sit at the Macaulay Library behind an account.
  Nothing was fetched. Using it needs either the site to accept the generic agent or a decision on another route.
- **Out-of-class species against the class bar** (`fetch_round5.py candidates`). D7 states no class criteria, so
  the bar is at least 20 recordings from at least 3 recordists. Only open-licence rows with a binomial name count.
  - The rows: 3,982 on hosts that pass D41 (ANSP and PlutoF through GBIF), 424 BioAcoustica tapes already on disk
    (file host blocked), and 9,790 listed on blocked hosts (the iNaturalist bucket, ZFMK, Tierstimmenarchiv).
  - Of the 3,982, 3,949 are ANSP tapes by one recordist and 3,308 are named only to genus or above.

  | Rows counted | Species at the bar | Recordings | Cricket species | Cricket recordings |
  |---|---|---|---|---|
  | hosts that pass D41 | 0 | 0 | 0 | 0 |
  | plus BioAcoustica tapes on disk | 2 | 57 | 0 | 0 |
  | plus rows on blocked hosts | 85 | 6,968 | 43 | 4,053 |

  - The two that reach the bar with held tapes are grasshoppers, *Chorthippus yersini* (36) and *Euchorthippus
    pulvinatus* (21), all on disk and 3 recordists each.
  - The 85 by family: Tettigoniidae 31, Gryllidae 26, Trigonidiidae 13, Acrididae 9, Gryllotalpidae 4, two others.
    By region: North and Central America 62, Asia 16, Europe 3, Oceania 3, unknown 1. The 43 cricket species are 32
    North American, 9 Asian and 2 from Oceania. 6,733 of their 6,968 recordings are on blocked hosts.
  - Near misses on hosts that pass D41: 4 ANSP grasshopper species have 24 to 55 recordings, all by one recordist,
    and *Barbitistes constrictus* has 23 from 2.
- **Candidate cache:** `data/.cache/expand/candidates/v1/` holds `candidates.csv` (one row per species, crickets
  first), `summary.json` and `to_cache.csv`, which is empty. With no species at the bar on an allowed host, no
  audio was fetched, deduplicated, screened or cached, and no attribution rows were written.
- **Temperature labels:** no new rows, so no new in-house labels of any kind.
- **Disk:** 40 GB free before and after.
