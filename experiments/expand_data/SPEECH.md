# Spoken announcements: the speech flag, the tape spans and the window drop lists

This file describes how spoken announcements were found and kept out of the BioAcoustica data. A speech flag per
5 s window is precise on the museum tapes (31 of 31 speech windows flagged on the test half, no false flag) but
not on iNaturalist (precision 0.04), so the drop list is used for BioAcoustica only. Moving each tape's 60 s span
cut the first-song-window speech count in the 30-tape check from 20 to 2.

## Why it was needed

Most BioAcoustica tapes of the Natural History Museum Sound Archive open with a spoken announcement of the
species, the place and the thermometer reading. `data/prepare_data.py` reads the first 60 s of a recording, so
the first version of the BioAcoustica shards was largely speech: in a check of the first song window of 30
tapes (seed 0), 20 showed clear speech and 1 was unclear. Speech must not reach either network, so three
things were built:

1. a speech flag per 5 s window, computed from the audio (`data/speech_flag.py`);
2. for every BioAcoustica tape, a 60 s span chosen to avoid flagged windows, from which the shards were
   prepared again (`data/prepare_ext.py respan`);
3. a window drop list per source and a `--drop-windows` option in `model/cache_ext.py` that leaves the
   listed song windows out of a cache, takes a recording's backgrounds from its windows that are not flagged,
   and applies the song rule again against that background.

All numbers below are for the 1,271 BioAcoustica tapes and 12,407 iNaturalist recordings of the records files
under `data/.cache/expand/`.

## The flag

The audio is decoded by ffmpeg to mono at 8 kHz and band-passed to 300 to 1000 Hz (Butterworth, order 10,
zero phase). Nothing above about 1.2 kHz can therefore set the flag. Orthoptera song has almost no energy in
that band; voiced speech always has, because the harmonics of the voice pitch fill it.

The signal is cut into frames of 48 ms every 16 ms. A frame is voiced when

- its normalised autocorrelation has a peak at a lag between 1/300 s and 1/70 s, the range of a voice
  pitch, and
- its level is 6 dB or more above the window's quiet level, the 10th percentile of the levels of the
  window's frames (frames of digital silence are left out of the percentile).

The second condition removes sounds that are periodic but hold one level, such as mains hum and steady
tones. Each 5 s window gets two numbers, both a share of its frames lying in runs of voiced frames:

| number | autocorrelation peak | shortest run |
|---|---|---|
| `score` | 0.7 | 3 frames |
| `loose` | 0.5 | 2 frames |

A window is flagged when its `score` is 0.0817 or more, or when the window before or after it reaches that
score and its own `loose` is 0.03045 or more. The second clause catches speech that runs a fraction of a
second over a window edge. The two thresholds are in `experiments/expand_data/speech_rule.json`.

## Validation

### Labels

Three samples of windows were rendered as narrow-band spectrogram images (0 to 2.5 kHz, 32 ms frames, each
bin minus its median over the window) and labelled speech, not speech or unsure by eye. The images carry no
score; in samples 2 and 3 every window is known to be flagged. Uncertain tiles were looked at again
enlarged. The labels are in
`experiments/expand_data/speech_labels.csv` (column `stage` is the sample).

| sample | drawn from | windows | speech | not speech | unsure |
|---|---|---|---|---|---|
| 1 | 60 Natural History Museum tapes, two windows from the first 60 s and two from the rest of each tape | 238 | 64 | 169 | 5 |
| 1 | 30 tapes of the other BioAcoustica projects, two windows each | 58 | 0 | 57 | 1 |
| 1 | 60 iNaturalist recordings, one window each | 60 | 0 | 54 | 6 |
| 2 | flagged iNaturalist windows | 60 | 2 | 50 | 8 |
| 2 | flagged BioAcoustica windows that start 60 s or more into the tape | 36 | 6 | 26 | 4 |
| 3 | flagged windows inside the chosen BioAcoustica spans | 48 | 42 | 4 | 2 |

Samples 2 and 3 hold flagged windows only. They exist because speech is too rare outside the announcements
for sample 1 to measure precision there: sample 1 has no speech window at all from iNaturalist or from the
other BioAcoustica projects.

### Choice of the rule

Sample 1 was split in two by recording (a hash of the recording id), so no tape has windows on both sides.
The band, the two voicing settings and the two thresholds were chosen on the fit half of the BioAcoustica
windows only. A first version with a band of 200 to 900 Hz and a peak of 0.6 flagged fit windows that held
a pulsed hum near 240 Hz and missed short ends of speech; the band of 300 to 1000 Hz, the peak of 0.7 and
the neighbour clause came from that. The thresholds are the pair with the fewest errors among those with a
recall of 0.95 or more, taken in the middle of the range of equally good values. Windows labelled unsure took no part.

### Result on the other half

| half | source | windows | speech | flagged | true | false | missed | precision | recall |
|---|---|---|---|---|---|---|---|---|---|
| fit | Natural History Museum tapes | 116 | 33 | 33 | 33 | 0 | 0 | 1.00 | 1.00 |
| fit | other BioAcoustica projects | 37 | 0 | 0 | 0 | 0 | 0 | none flagged | no speech |
| fit | iNaturalist | 27 | 0 | 3 | 0 | 3 | 0 | 0.00 | no speech |
| test | Natural History Museum tapes | 117 | 31 | 31 | 31 | 0 | 0 | 1.00 | 1.00 |
| test | other BioAcoustica projects | 20 | 0 | 0 | 0 | 0 | 0 | none flagged | no speech |
| test | iNaturalist | 27 | 0 | 2 | 0 | 2 | 0 | 0.00 | no speech |

On the tapes the target (recall 0.95 or more with precision 0.85 or more) is met on the test half: 31 of 31
speech windows flagged, no false flag among 106 other windows. With 31 windows the one-sided 95 % lower
bound on recall is 0.91, so the measured 1.00 does not prove 0.95. Without the neighbour clause the fit half
misses 3 of its 33 speech windows and the test half 1 of its 31; in three of the four the speech takes
2 s or less at one edge of the window.

Of the 12 unsure windows of sample 1, 3 are flagged (two short harmonic calls on one tape, BA9349, and one
held tone on an iNaturalist recording).

### Precision where speech is rare

| population | flagged share | sample | speech | not speech | unsure | precision | precision if every unsure window were speech |
|---|---|---|---|---|---|---|---|
| iNaturalist, first 60 s | 2,158 of 39,167 windows (5.5 %) | 60 | 2 | 50 | 8 | 0.04 | 0.17 |
| BioAcoustica, 60 s or more into the tape | 289 of 31,818 (0.9 %) | 36 | 6 | 26 | 4 | 0.19 | 0.28 |
| BioAcoustica, inside the chosen spans | 668 of 12,985 (5.1 %) | 48 | 42 | 4 | 2 | 0.91 | 0.92 |

The flag is precise where announcements are (the first minute of the museum tapes and the spans that could
not be moved clear of them) and imprecise elsewhere. On iNaturalist it is far below 0.85, so the iNaturalist
drop list is written but not used.

### Confusions

What the flag takes for speech, from the notes on the not-speech windows of samples 2 and 3 (80 windows):

| what the window holds | iNaturalist | BioAcoustica, late in the tape | BioAcoustica, chosen spans |
|---|---|---|---|
| bird or other animal call with harmonics | 15 | 8 | 2 |
| steady harmonic tone that comes and goes (horn, beep, machine) | 10 | 9 | 0 |
| low thumps, handling or wind with energy up to about 500 Hz | 7 | 1 | 0 |
| hum lines that change level | 3 | 0 | 0 |
| insect pulse train with energy under 1 kHz and a pulse rate in the pitch range | 1 | 2 | 1 |
| music, codec artefact | 2 | 0 | 0 |
| nothing recognisable | 12 | 6 | 1 |

Wind and handling noise: none of the 12 such windows of sample 1 is flagged; in sample 2 they are 8 of the
76 false flags. Low-pitched singers: none of the 8 windows of sample 1 noted as a low-pitched pulse train is
flagged. The one clear case of song taken for speech is BA52192 (*Roeseliana roeselii*, not a museum tape,
25 s long): a dense pulse train with energy between 400 and 1000 Hz, flagged in 3 of its 5 windows.

### Species flagged most

In BioAcoustica no species has a flagged window in every one of its recordings, and none has every window
flagged, so the drop list removes no species wholesale. Species with the largest share of flagged windows
(10 windows or more):

| BioAcoustica, chosen spans | flagged windows | recordings with a flag |
|---|---|---|
| *Yersinella beybienkoi* | 7 of 15 | 1 of 2 |
| *Ducetia japonica* | 5 of 20 | 2 of 3 |
| *Pholidoptera femorata* | 6 of 25 | 2 of 4 |
| *Parasteropleurus martorellii* | 4 of 17 | 1 of 2 |
| *Barbitistes serricauda* | 6 of 27 | 1 of 4 |
| *Metrioptera brachyptera* | 11 of 50 | 2 of 6 |
| *Tettigonia caudata* | 6 of 28 | 2 of 4 |
| *Stenobothrus nigromaculatus* | 26 of 131 | 5 of 12 |
| *Poecilimon jonicus* | 7 of 37 | 2 of 4 |
| *Antaxius spinibrachius* | 17 of 93 | 2 of 8 |

| iNaturalist, first 60 s | flagged windows | recordings with a flag |
|---|---|---|
| *Eugryllodes escalerae* | 9 of 34 | 2 of 8 |
| *Lluciapomaresius asturiensis* | 4 of 17 | 1 of 3 |
| *Loxoblemmus equestris* | 8 of 47 | 3 of 11 |
| *Tettigonia caudata* | 36 of 216 | 6 of 34 |
| *Natula averni* | 13 of 89 | 6 of 38 |
| *Oecanthus euryelytra* | 6 of 42 | 2 of 14 |
| *Ducetia japonica* | 7 of 50 | 1 of 12 |
| *Ephippiger diurnus* | 7 of 50 | 3 of 18 |
| *Gryllodes sigillatus* | 36 of 297 | 14 of 101 |
| *Platycleis sabulosa* | 5 of 42 | 1 of 13 |

In iNaturalist three species have a single recording and that recording has a flagged window
(*Ephippiger persicarius*, every window flagged; *Polysarcus scutatus*; *Saga hellenica*). The iNaturalist
list is not applied, so nothing is removed there.

After the first minute the 289 flagged BioAcoustica windows lie in 89 tapes; the most in BA10810
(*Pycnogaster inermis*, 16 of 46 windows), BA9835 (*Platycleis albopunctata*, 14 of 175), BA9338
(*Chorthippus vagans*, 11 of 72), BA9484 (*Platycleis affinis*, 11 of 56) and BA9349 (*Myrmeleotettix
maculatus*, 11 of 33). These windows are outside the chosen spans unless the tape has no clean 60 s.

## Spans

For each BioAcoustica tape the flag was computed over every whole 5 s window of the first 20 minutes (6 tapes
are longer), 44,803 windows in all. One 60 s span on the 5 s grid was then chosen: the earliest span with no
flagged window, or, when there is none, the span with the fewest flagged windows (the earliest of those). A
tape with 12 whole windows or fewer keeps its start.

| | tapes | |
|---|---|---|
| tapes | 1,271 | 975 museum tapes, 296 from the other projects |
| with a flagged window anywhere | 930 | |
| museum tapes with a flagged window in the first 60 s | 915 of 975 | 5,804 of their 11,277 first-minute windows (51 %) |
| other tapes with a flagged window in the first 60 s | 12 of 296 | 42 of 1,708 windows (2.5 %) |
| span moved | 837 | all museum tapes; start 5 to 215 s, median 35 s, 90th percentile 50 s |
| a flagged window left in the span | 178 | 668 windows; 88 tapes have 12 windows or fewer, 90 have no clean 60 s |

`data/.cache/expand/bioacoustica/spans.csv` lists, per tape: `recording_id`, `tape_s` (length),
`windows_scanned`, `span_start_s`, `speech_windows_tape`, `speech_windows_span`.

## The shards prepared from the spans

A tape whose span starts at 0 is read from its own file. Any other is cut by ffmpeg from the span's start,
62 s long (the 60 s that `prepare_data.py` reads plus 2 s, so the last window is whole whatever the
rounding), into a wav at the tape's rate, channel count and sample format; a check on real tapes showed the
cut's samples equal to the tape's. `prepare_data.py` ran unchanged on the cuts under the tape's own id, in
batches of 200 tapes, and each batch's cuts were deleted after it. `prepare_records.csv` keeps the rows that
were read. In `clips.csv`, `start_s` counts from the span's start; `spans.csv` gives the offset. The first
version's `clips.csv`, `decoded.csv` and failure files are kept under `first60/`.

| BioAcoustica | first 60 s | chosen span |
|---|---|---|
| in the records file | 1,271 | 1,271 |
| prepared | 1,268 | 1,268 |
| failures | 3 (`too_short`) | 3 (`too_short`, the same tapes) |
| windows | 12,985 | 12,985 |
| song windows (the project's song rule) | 11,976 | 9,906 |
| song windows not flagged | 6,157 | 9,258 |
| tapes with no song window | 3 | 39 |
| tapes with a song window that is not flagged | 1,210 | 1,221 |
| shards on disk | 13.87 GB | 13.87 GB |

Of the first version's song windows 5,819 (49 %) were flagged. The spans give 3,101 more clean song windows (679 tapes
gain 3,259, 71 tapes lose 158).

Thirty-six tapes had a song window in the first version and have none now; 19 of them had a song window
that was not flagged. Those 36 tapes had 313 song windows before: 251 are flagged, and the other 62 were
looked at as images (0 to 2.5 kHz) and hold steady noise with no speech: a silent gap after the
announcement, then noise that sets in and stays. These 62 windows measured 13.1 to 36.9 dB of `excess_p99_db`
in the first version (median 22.0); the 59 of them inside the chosen span measured 7.5 to 12.7 dB now, nearly
the same value in every window of a tape, which is what steady noise gives against its own background. In
the first version the recording's background came mostly from the announcement, which has a lower noise
level than the field recording after it, so the field noise alone passed the song rule's 13 dB.
The count of song windows in the first version was inflated by this as well as by the speech itself. Over
all moved tapes the same window measures a median of 2.2 dB less than before (90th percentile 14.1 dB).

Whether these 36 tapes hold a quiet song under the noise was not examined; the song rule sees none in the
span. Seven of the 19 are *Leptophyes* tapes (*L. albovittata* 3, *L. punctatissima* 2, *L. boscii* 2),
quiet singers. *Leptophyes boscii* (2 tapes with an unflagged song window before) has none now, the only
species of 148 to drop out. The 19 are BA8999, BA9184, BA9190, BA9194, BA9198, BA9199, BA9300, BA9406,
BA9411, BA9416, BA9678, BA9754, BA9768, BA9787, BA9824, BA9825, BA9829, BA9840, BA9880.

### The 30-tape check again

The same 30 tapes (seed 0), first song window of each in the new shards:

| | first 60 s | chosen span |
|---|---|---|
| tapes with a song window | 30 | 27 (BA8999, BA9190, BA9419 have none) |
| first song window is clear speech | 20 | 2 (BA10819, BA9565) |
| unclear | 1 | 1 (BA9945) |
| insect song or noise only | 9 | 24 |

BA10819 and BA9945 are 61 s long and cannot move; BA9565 is 87 s long with speech in 7 of its windows. All
three windows are flagged, so the drop list removes them, and the first window that is song and not flagged
shows no speech in BA10819 and BA9565 and a faint trace under 0.5 s in BA9945. Two of the 24 hold the end of
the last spoken word at the very start of the window and are not flagged: about 0.2 s in BA9879 and under
0.1 s in BA10744. Tails this short are below what the neighbour clause catches.

## Drop lists and the cache option

`data/.cache/expand/<source>/speech_windows.csv` has one row per whole 5 s window of what was prepared:
`recording_id`, `start_s` (the clock of `clips.csv`), `flag` (1 or 0), `score`, `tape_start_s`.

| source | windows | flagged | recordings with a flag | prepared windows without a row |
|---|---|---|---|---|
| BioAcoustica, chosen spans | 12,985 | 668 (5.1 %) | 178 | 0 |
| iNaturalist, first 60 s | 39,167 (39,146 of them prepared) | 2,158 (5.5 %) | 894 | 0 |

`model/cache_ext.py --drop-windows FILE` does three things before the cap and the dev limit are counted:

- It leaves out every song window listed with flag 1.
- It takes a recording's backgrounds (the 10th percentiles the cache subtracts from the spectrogram and the
  envelopes) from its stored windows that are not flagged, song or not. An announcement has a lower noise
  level than the field recording after it, so a background that includes it is too low and the field noise
  is not subtracted. A recording whose every stored window is flagged would fall back to all of them; such
  a recording has no window to cache (7 prepared tapes).
- In a recording with a flagged window it keeps a song window only if the window still passes the song rule
  against the background of the unflagged windows. The rule's background (each bin's median over the live
  frames) and its statistic are recomputed from the stored windows with the functions of
  `data/prepare_data.py` and `data/song_rule.py`. The shards hold float16 values and prepare took the
  median before rounding, so the recomputed statistic can differ from prepare's: by at most 0.062 dB over
  3,057 windows of 300 tapes checked, with no change of the rule's result.

A recording with no song window left is written to `used.csv` as `no usable window` and uses none of the
cap. `used.csv` has the column `dropped_windows`, and `detail` says `rule_failed=N` where N song windows
fail the rule against the unflagged background. Every row of the list, flag 1 or 0, that names a prepared
recording must name one of its stored windows; a row that does not is what a list on the tape's clock looks
like, and the build stops on it unless `--allow-unmatched-drops` is given.

The BioAcoustica cache as built (frozen selection, 1,024 tapes, no cap):

| | with all stored windows as background | as built |
|---|---|---|
| tapes used | 981 | 981 |
| windows | 7,760 | 7,695 |
| tapes with a thermometer label | 767 | 767 |
| song windows dropped as flagged | 540 | 540 |
| tapes used that have a flagged stored window | 140 | 140 |
| flagged stored windows left out of the backgrounds | 0 | 551 |
| tapes whose background above 2 kHz is more than 3 dB from the unflagged one | 84 (80 with a label, 464 windows) | 0 |
| cached windows that fail the song rule against the unflagged background | 65, in 44 tapes | 0 (left out) |
| tapes that lose every window to that | | 0 |
| tapes whose backgrounds fall back to all stored windows | | 0 |
| selected tapes with no song window / with none left | 37 / 6 | 37 / 6 |

In the tapes where 25 to 50 % of the stored windows are flagged, the unflagged background above 2 kHz is a
median of 7.9 dB higher than the one over all windows. The 84 and the 65, and the zeros beside them, were
checked against each cache's arrays (the raw pooled window minus what the cache stored) and from the shards.

- BioAcoustica: the list is used. 137 species are in the cache.
- iNaturalist: do not use the list. Its precision there is 0.04, so it would remove 2,133 song windows, nearly
  all of them not speech, and leave 436 recordings with none.
- xeno-canto: no flag pass. That source is streamed during prepare and has no local audio; a pass would mean
  fetching every file again.

## Limits

- The flag answers to any voiced sound with a pitch of 70 to 300 Hz and energy between 300 and 1000 Hz that
  comes and goes: birds, mammals, horns and music are flagged like speech.
- Whispered or unvoiced speech, and speech high-pass filtered above 1 kHz, would not be flagged. None was
  seen in the samples.
- A piece of speech shorter than about 0.2 s at a window edge is not flagged.
- An insect whose pulse rate lies in the pitch range and whose pulses carry energy under 1 kHz is flagged
  (one tape seen, BA52192).
- The labels were made from images, not by listening. Twenty-six of the 500 labelled windows are unsure.
- The span choice looks at speech only. It does not look for song, so a span can be clean and empty.
- The song rule measures a window against the background of the 60 s that were prepared. With the
  announcement gone that background is the field recording's own, which is why some tapes that had song
  windows in the first version have none now.

## Files and commands

| file | holds |
|---|---|
| `data/speech_flag.py` | the flag, the samples, the rule choice, the spans, the drop lists |
| `data/prepare_ext.py` | `respan`: cut, prepare, delete; `windows --recordings FILE`: the image check |
| `model/cache_ext.py` | `--drop-windows FILE` |
| `tests/test_speech_flag.py`, `tests/test_cache_ext.py`, `tests/test_prepare_ext.py` | 38 tests |
| `experiments/expand_data/speech_labels.csv` | the 500 labelled windows |
| `experiments/expand_data/speech_rule.json` | the rule in use |
| `experiments/expand_data/speech_validation.json` | counts per half and source, the errors, the unsure windows |
| `data/.cache/expand/<source>/speech_features.csv` | `score` and `loose` of every scanned window |
| `data/.cache/expand/<source>/speech_windows.csv` | the drop list |
| `data/.cache/expand/bioacoustica/spans.csv` | the span of each tape |

```
uv run --offline python -I data/speech_flag.py scan bioacoustica
uv run --offline python -I data/speech_flag.py scan inat
uv run --offline python -I data/speech_flag.py sample --out DIR
uv run --offline python -I data/speech_flag.py validate
uv run --offline python -I data/speech_flag.py spans
uv run --offline python -I data/prepare_ext.py respan bioacoustica --stop-free-gb 42
uv run --offline python -I data/speech_flag.py flags bioacoustica
uv run --offline python -I data/speech_flag.py flags inat
uv run --offline python -I model/cache_ext.py --name bioacoustica --source bioacoustica \
    --selection experiments/expand_data/frozen/selection.csv \
    --temperature-column temp_mean_c --temperature-lossless-only \
    --drop-windows data/.cache/expand/bioacoustica/speech_windows.csv
```
