# Can other datasets fix chirp's data problem? Metadata-only check

Question: can other public datasets add new recordists and better temperature labels? Short answer: for
temperature, yes but only just: one source (ECOSoundSet) meets the species bar exactly. For naming,
no: the count misses the bar by a clear margin.

Before more training, check whether other datasets add the variety (new recordists) and
better temperature labels that the study's own data lacks. Download only metadata (about 18 MB).
No audio, no training. Read none of the study's test temperatures; compare only recording ids, recordist names, species and
dates of the study's records.

Files: `experiments/dataset_feasibility/dataset_feasibility.py` (the counting script; it loads the downloaded metadata from the folder in
CHIRP_EXTERNAL, default `external/`).

## Decision rules (fixed before looking)

- Naming bar: at least 30 of the 108 class species that have 4 or fewer recordists in the study's data gain 2 or more
  confirmed-new recordists.
- Temperature bar: at least 10 class species each gain 3 or more confirmed-new recordists whose temperature
  labels are new (not copied from xeno-canto) and span at least 6 °C.
- Cricket bar: a cricket source with temperature measured at recording time, spanning at least 6 °C across
  at least 3 individuals or recordists.
- Outcome: temperature bar met across families -> EXPAND; met only by crickets, or only the cricket bar ->
  SPECIALISE; neither -> PIVOT. Naming bar met -> add the recordings for naming.
- "Confirmed new" = name does not match anyone in the study's 37,137 fetched xeno-canto records after the same name
  clean-up the split code uses, and no shared surname. iNaturalist usernames and blanks don't count.

## Result

| Bar | Needed | Found | Met? |
|---|---|---|---|
| Naming (weak species gaining 2+ new recordists) | 30 | 23 | **No** |
| Temperature, air (species gaining 3+ new recordists, 6 °C+) | 10 | **10** (5 katydid, 3 grasshopper, 2 cricket species) | **Yes, exactly at the bar** |
| Temperature, substrate (separate quantity, for reference) | | 19 | |
| Cricket bar | 1 source | Field cricket set: 48 crickets, 24.3 to 32.7 °C | **Yes** |

By the rules: **EXPAND the thermometer; don't count on naming gains.** But the margin is thin (see below).

## Source by source

**ECOSoundSet** (Zenodo 18636037, CC BY-NC 4.0): the one source that matters.
- 11,224 own recordings by 91 people; 3,459 carry a temperature: 1,907 air, 2,321 substrate (the surface the insect sits
  on, up to 62 °C in sun), 769 both.
- 72 of the 91 people count as confirmed new to the study; 17 are already in its data (including two of fold-1's five largest train
  recordists).
- 175 recordings may be copies of the study's own recordings (same person, date and species) and drop out.
- On class species, from new people, single-species recordings: **1,057 with air temperature (93 species)** and
  1,346 with substrate temperature (74 species). For scale, fold-1 train has 7,594 recordings.
- Same concentration problem as in the study's data: two people hold 83% of the air labels (1,102 and 467). The larger
  one's air values are 96% whole degrees; their substrate values have decimals (a probe or IR thermometer). The data do
  not state how each person measured.
- Its 28,658 "online" links are other libraries (16,386 xeno-canto, 9,251 iNaturalist) with no temperatures;
  10,618 of the xeno-canto ones are already in the study's fetch.
- Audio comes only as 7 + 2 tar archives of 9 to 16 GB each (about 144 GB in all); the archives offer no
  way to pick single files.

**InsectSet459** (Zenodo 18554693): adds almost nothing. 7,218 of its 7,228 xeno-canto recordings are already in
the study's fetch, and all 4,908 of its temperatures are copies of the xeno-canto field. Its 19,057 iNaturalist
recordings have no temperature and unverifiable usernames (4,734 on class species): usable for naming only,
and only as unproven "new people".

**Field cricket set** (Zenodo 20596912, CC BY 4.0): 139 recordings of 48 marked crickets of one Indian species
(not a class species), 2 to 6 nights each, temperature to 0.1 °C. Range 24.3 to 32.7 °C overall, but only about
1.9 °C within one cricket (median). Good for one question: how much of song variation is the individual
rather than temperature. 782 MB of audio.

**Gryllus rubens** (Dryad): Dryad refuses automated downloads (403) at survey time, so the survey checks only that study's description.
It varies rearing temperature (cool vs warm), not air temperature at recording, so it fails the cricket bar.

**SINA** and **Rothamsted**: unchecked. orthsoc.org does not answer from the survey host at survey time, and data.rothamsted.ac.uk
does not resolve at survey time (the link may be wrong). Neither can add to the class species: SINA is North American, Rothamsted is aphid and
beetle wingbeats.

## What this means

- ECOSoundSet is the first source of temperature labels from people outside the study's five big recordists. That is
  the gap `experiments/song_features/README.md` finds.
- It is a small top-up, not a fix: 10 species clear the bar with 3 or 4 new people and 9 to 53 recordings each. Two
  people supply most labels, so their labelling habits will matter as much as fold-1's two largest recordists' do.
- Its best use may be as an independent check rather than bulk training: score the existing v3 thermometer on
  ECOSoundSet's air-labelled recordings by people it has never heard. That would show whether the 3.4 °C
  error holds up on someone else's labels, without retraining.
- Naming will gain little from it: only 23 of the 108 weak species get 2 or more new people. (Practice overturns this:
  adding ECO-train gives +9.2 points ECO-test naming in the fine-tune and +5.2 fold-1 val (validation) in species_s0,
  the latter with more steps per pass and a combined prior that also changes; `experiments/eco_finetune/`,
  `experiments/species_specialist/`.)
- The rules need no weather-matched labels, individual recognition, soundscapes or behaviour; the survey skips them.

## Outcome

The ECOSoundSet audio later goes into training (`experiments/eco_finetune/`, the ECO entries in `notes/DECISIONS.md`).
