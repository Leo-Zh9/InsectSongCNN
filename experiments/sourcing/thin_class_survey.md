# Survey: public sound sources for the 149 thin classes

Metadata only. No audio was downloaded. Only public endpoints were read, without keys or tokens, and requests
carried species or group names only.

Question: can other public sound archives supply enough recordings by new recordists for the thin classes? Short
answer: no. The bar is not met under any way of counting, and the best case we could actually fetch reaches only one
class.

## Bottom line

**The floor is not reached under any way of counting.** The floor is 20 thin classes at 20 or more recordings by names
new to the project, 10 of them from 3 or more names.

| Counting rule | New-name recordings on thin classes | Thin classes with any | at 10+ | at 20+ | of those, 3+ names |
|---|---|---|---|---|---|
| Fetchable at the survey, licence allows derivatives | 143 | 24 | 5 | **1** | 1 |
| Everything listed with a usable licence (includes catalogue rows with no file link) | 285 | 28 | 7 | **4** | 4 |
| Upper bound: the above plus no-derivatives files and the DORSA/ZFMK rows counted earlier | 1,011 | 104 | 20 | **9** | 9 |
| Floor | | | | 20 | 10 |

The four classes that reach 20 are the least thin of the thin: Chorthippus dorsatus (90 train recordings),
Chrysochraon dispar (90), Myrmeleotettix maculatus (94), Gryllodes sigillatus (85). No class under 80 train
recordings reaches 20 from usable sources; in the upper bound two do (Pseudochorthippus montanus 41, Stethophyma
grossum 34), both through no-derivatives files.

## One row per source

"Total" is every recording the source lists on a thin class. "New" is the part by recordist names the project
does not hold. Counts are of thin classes (149) only.

| # | Source | Reachable or blocker | Total on thin classes | New names | Thin classes at 10 / at 20 / at 20 with 3+ names | Licences; training and a redistributed model | Format, sample rate | How fetched |
|---|---|---|---|---|---|---|---|---|
| 1 | iNaturalist, research grade with sound | Reachable (API v1, no key) | 998 observations on 83 classes; 831 are already in the project's listing; 167 are not, of which 63 (65 files) carry a usable licence | **19** (the other 44 are accounts the project already holds) | 0 / 0 / 0 | The file's own licence. Of the 65 usable files: CC BY-SA 34, CC BY-NC 16, CC BY-NC-SA 7, CC BY 6, CC0 2: derivatives allowed, the NC ones for non-commercial use only. 100 observations are all rights reserved and 3 CC BY-NC-ND: not usable (D5) | wav 34, mp3 19, m4a 12 files; rate and length are not in the listing | API for metadata; one URL per file on the iNaturalist file hosts (the project's fetch script) |
| 2 | Orthoptera Species File | audioBlast listing reachable (202 recordings, unchanged since the earlier survey). OSF itself: **blocker**, the TaxonWorks API answers 401 without a project token | 27 on 6 classes | **0** (3 rows name nobody) | 0 / 0 / 0 | None stated on all 27 (198 of the 202): not usable (D5) | mp3 20, wav 7; 44.1, 48 and 96 kHz | One short link per file on the TaxonWorks host |
| 3 | Tierstimmenarchiv (Berlin) | **Blocker: search host timed out** on three tries (as in the earlier survey). Counted from its GBIF copy | Catalogue: 187 on 12 classes, of 1,090 Orthoptera records. Only 47 (7 classes) have a file link | Catalogue **154**; with a file link **24** | Catalogue 4 / 2 / 2; with a file link 0 / 0 / 0 | Record CC BY 4.0; the linked files CC BY-NC-SA 4.0: derivatives allowed, non-commercial, share-alike | The linked files are mp3 "short" versions; originals not listed | 47 file URLs through GBIF; the other 140 need the archive's own site or a request |
| 4 | FonoZoo (Madrid) | **Blocker: the portal is out of service** (notice on its home page, contact by e-mail only). Its GBIF copy lists no file links | 0 (GBIF copy: 48 Orthoptera records, 6 on class species, none thin) | 0 | 0 / 0 / 0 | Not determined | Not listed | Request by e-mail |
| 5 | MNHN sound library (Paris) | **Blocker: bot check** (HTTP 403 challenge page). No MNHN sound dataset on GBIF | not counted | | | Not determined | | |
| 6 | British Library sound catalogue | **Blocker: audio not online.** The sounds host does not resolve; the interim catalogue says digital content is not accessible and listening is by appointment in the reading rooms | not counted | | | No open licence | | None |
| 7 | Freesound | **Blocker: terms and key.** robots.txt closes search, browse and the API to all crawlers; the API needs a token | not counted | | | Per sound (not read) | | API with a token |
| 8 | Wikimedia Commons | Reachable (MediaWiki API; one request per 6 s after a rate-limit answer) | 325 audio files on 66 classes; 303 are copies of BioAcoustica tapes the project already has | **0** (the other 22 files are by 5 names the project holds) | 0 / 0 / 0 | CC BY-SA 4.0 or 3.0 (the 22); CC BY 3.0 (the tape copies): allowed | ogg 19, wav 3; the tape copies are flac | API, one URL per file |
| 9 | Zenodo, Dryad, Figshare | Zenodo: **blocked** (HTTP 403 to scripted requests); read instead through DataCite and the 241 records the earlier survey cached. Dryad and Figshare reachable | Zenodo, InsectSet459: 2,693 files on 104 classes (2,418 from xeno-canto, 275 from iNaturalist; 7 not already in the project's listings). Dryad 0. Figshare 0 (one synthesised playback signal) | **3** | 0 / 0 / 0 | InsectSet459: CC BY 4.0 on the record, each file under its origin's licence | wav and mp3 | Bulk zips |
| 10 | Macaulay Library | **Blocker: the catalogue search page answers with a bot check**, so counts were not read there. Its GBIF copy can be read without sign-in | GBIF copy: 51 on 2 classes (8,840 Orthoptera records, 191 on class species) | **6** | 0 / 0 / 0 | Record CC0; the media by request only | Not listed | Request form |
| 11 | GBIF, datasets with Orthoptera sound media | Reachable. Same 18 datasets as in the earlier survey (74,515 records); **no source new to the project's record** | observation.org 456 on 43 classes; ANSP 11 on 1; IBF/SNSB 8 on 2; PlutoF two datasets 28; Estonian Naturalists' Society 18; Borror 2. Catalogue only: FNJV (Campinas) 8 on 1 | observation.org **456** (user ids, all count as new), **78** with derivatives allowed; ANSP 11; IBF 8; FNJV 6; PlutoF, Estonian, Borror 0 | observation.org 8 / 6 / 6, with derivatives allowed 3 / 1 / 1; ANSP 1 / 0 / 0; the rest 0 | observation.org: CC BY-NC-ND 378 (not usable, D5), CC BY-NC 51, CC BY-NC-SA 25, other 2. ANSP CC BY-NC. IBF CC BY-SA. FNJV record CC BY | observation.org mp3 351, wav 105; ANSP mp3 clips; IBF wav | One URL per file through GBIF; FNJV has no file link |
| | DORSA, ZFMK DORSA, ZFMK Sound Laboratory (not revisited; recounted from the earlier cache with the wider name set) | Hosts down (earlier survey) | 801 / 486 / 202 | 343 / 5 / 0 | DORSA 8 / 2 / 2 | CC BY, CC BY-SA | wav, mp3 | Request |

## iNaturalist: the date, the cap and the filters

- The project's listing came from GBIF's copy of iNaturalist, export dated 23 Nov 2026, read on 9 Dec; the
  selection was frozen on 9 Dec (D31). Only 11 usable observations on thin classes were uploaded on or after
  23 Nov.
- What the GBIF route left out: 45 usable observations whose observation licence is not one GBIF takes (the sound
  file's own licence is fine), and 7 more that gained research grade or a licence since.
- The cap of 200 (D10) touches no thin class: a capped species has 200 iNaturalist train recordings.
- Of the 910 files (831 observations) already listed on thin classes, 462 train, 31 are dev, and 417 were removed:
  285 by leak rules (name, outing, home range, fingerprint, copy of a training recording), 91 as short or low-rate
  (D15), 16 as altered audio (D19), and 25 as copies among the new files or files with no fingerprint. None of
  that is a new source.
- 976 more sound observations sit on these taxa at "needs ID": not research grade, not counted.
- The 63 are an upper bound: length and sample rate are not in the listing, so D15 is not applied.

## Method

- Thin classes: they are taken exactly as `experiments/next_runs/B/b2_sources.py` takes them: the class list
  of the xd_N1 val pass and `common.train_counts()` under 100 (149 of 203; 46 are val species).
- New names: the `known` rule of `data/source_survey.py` (`gbifdetail`), whose output `b2_sources.py` and
  `b7_dorsa_upper.py` use. A credit is known when one of its `create_splits.name_key` keys, or a surname of one of
  its people, is already in the project's set of names. Three changes move the counts, so they are stated here.
  (a) The set of known names is every name now in the project, not only `data/records.csv`: xeno-canto rows of every
  split, ECOSoundSet, the BioAcoustica listing, and display names and logins of every class row of the iNaturalist
  listing (train, dev, held-out, screened out). iNaturalist accounts add full names and logins but no surnames.
  (b) A credit that names nobody is not new. (c) "Surname, Given" is also treated as a surname. Effect on earlier
  figures: DORSA 422 to 343, ZFMK DORSA 19 to 5, PlutoF and Estonian 46 to 0, Tierstimmenarchiv files 47 to 24.
  Platform user ids (observation.org) always count as new, as before. Every credit that includes Poveda counts as
  known.
- Species: class names matched exactly, otherwise through the GBIF backbone (D25): 1,011 iNaturalist taxon names
  and the audioBlast names were matched; GBIF records by species key.
- A class reaches 20 "from 3 or more names" when its new-name recordings carry 3 or more distinct name keys.
- The combined rows add the sources per class and pool the names. "Fetchable at the survey": rows 1, 3 (file links),
  8, 9 and the GBIF datasets with files and a licence that allows derivatives. "Usable, listed" adds catalogue rows
  with no file link (Tierstimmenarchiv, Macaulay, FNJV). "Upper bound" adds every observation.org licence and
  DORSA/ZFMK.
- Hosts: at most one request a second each, slower after a rate-limit answer, stopped at a blocker.

## Files

- `thin_class_survey_per_class.csv` beside this file: one row per thin class: train count, new-name recordings per
  source, and the three combined counts with their distinct new names (numbers only).
- The listings as fetched, the name set and the fetch and count scripts hold recordist names and are not kept in the
  repo. The new-name rule is `data/source_survey.py`'s, with the three changes stated under Method.

## Not determined

- **Orthoptera Species File beyond the 202 audioBlast rows** (about 2,050 sounds). The TaxonWorks API root lists
  OSF as an open project and publishes its project token to anonymous callers. It was not used: the survey
  supplies no key or token of any kind. Of the 27 audioBlast rows on thin classes none is by a new name.
- Tierstimmenarchiv: whether the 140 catalogue rows without a link have files, their format, and their licence.
- FonoZoo, MNHN, British Library, Freesound, Macaulay: current holdings and terms. The GBIF copies of FonoZoo
  (registered 2012) and Macaulay (220,286 records) may be far from complete.
- Macaulay counts: behind a bot check, not read.
- Zenodo (blocked): the counts rest on DataCite and on the cached queries of the previous survey.
- Length and sample rate of the 65 new iNaturalist files.
- Synonyms on Commons, Dryad and Figshare: searched by class name only, so those counts are lower bounds.
