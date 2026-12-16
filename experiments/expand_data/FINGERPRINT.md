# Audio fingerprint for the leak screen

**Question.** Is a file a copy of a recording already held? `data/fingerprint.py` answers it for the leak screen:
it keeps copies of held-out recordings, from fold-1 validation (val), fold-1 test and ECO-test, out of training, and
second copies of training recordings out of the expanded set. It reads audio and ids only, never a label.

**Answer.** Yes, well enough to use. At the chosen threshold of 0.0825 it finds 150 of 150 re-encoded copies on
half B for mp3 64k, aac 48k and a copy 6 dB quieter trimmed by 11.7 s, and 149 of 150 at 22.05 kHz trimmed by 3.3 s.
r, the lowest recall of the four, is 0.9933: at or above 0.99, so by the plan's rule the screen can run. One
recording in 150 decides on which side of 0.99 the weakest encoding falls, so r is a count, not a fine measurement.
The threshold flags 29 of 2,952 ECO-train recordings against fold-1 train (0.98%). The coarse spectrum finds copies
filed under a wrong genus, 15 of 15 in every encoding. No pair scores 0.99 or more (found copies) and none shares
recordist and date (left out). `data/fingerprint_gate.py` chooses the settings and measures them; every number below
is in `experiments/expand_data/fingerprint_gate.json`.

## Design

- **Input.** The dB spectrogram `prepare_data.py` stores: 5 s windows, the first 60 s, whole windows only. ffmpeg
  decodes new audio, which then passes through `prepare_data.Spec` and the same float16 dB values, so a file and its
  shard give the same array: on all 498 ECO-test files that have shards, 498 identical, 0 different.
- **Stored form.** Band power in 44 bands of 344.5 Hz from 1,034 Hz to 16,193 Hz, one row every 23.3 ms. A store is a
  folder with `index.csv` (key, file size, frames, start row), `power.f32` and `meta.json`; keys are recording ids for
  shards and file names for audio files. The store redoes a file only when its name or size changes.
- **Fingerprint.** Band energy in dB over 46.5 ms frames, differenced in time (against the next frame that does not
  overlap it), then across neighbouring bands, keeping only the sign: 43 values of +1, 0 or -1 per stored frame.
  Gain, a tilted frequency response and a steady hum drop out of the double difference; a codec changes a minority of
  the signs.
- **Score.** The two fingerprints slide against each other. At every lag with 4 s or more of overlap the score is the
  normalised cross-correlation of the overlapping parts; the pair's score is the largest over lags. Unrelated
  recordings score near 0.03, an untouched copy 1.0. The lag says where one recording starts inside the other, and
  is right to within 0.002 s for every recalled copy.
- **Candidates.** Score a file against every reference of its genus plus the 20 references nearest by a coarse
  spectrum, so a wrong genus label does not hide a copy (the mean dB spectrum of each 5 s stretch; two recordings
  are as far apart as their two closest stretches, so a trimmed copy stays near its original). When the top of a
  file's band is empty (a low sample rate or a codec cut-off), the comparison stops 2 kHz under the highest band that
  still holds energy.

## Why these settings

The gate chooses the settings on half A of the positives (150 recordings, four encodings each) and a sample of
ECO-train negatives: the highest lowest-per-encoding recall at the threshold that flags 1% of the sampled negatives,
ties to the widest margin between that threshold and the 5th percentile of the weakest encoding. A first pass tries
117 settings against 150 negative queries (first two rows below), a second the best 15 against 600.

| Kind of fingerprint, best setting on half A | Threshold | Lowest recall |
|---|---|---|
| Energy minus each band's median (no differences), to 8 kHz | 0.887 | 0.887 |
| Sign of the time difference only, to 8 kHz | 0.340 | 0.973 |
| Sign of the time and band difference, to 8 kHz | 0.095 | 0.987 |
| Sign of the time and band difference, to 16 kHz, 689 Hz bands | 0.127 | 0.993 |
| Sign of the time and band difference, to 16 kHz, 344 Hz bands (chosen) | 0.074 | 0.993 |

- **The plain form does not separate.** Under band energy minus the median, the form first planned, unrelated
  recordings of a regular song correlate at 0.89 to 0.98 because the rhythm dominates, so the threshold must sit
  above many true copies. Signs of differences keep one recording's fine grain and drop the rhythm: unrelated pairs
  fall to a median of 0.035.
- **dB scale.** To 16 kHz a power-law scale (power to the 0.3) gives the same recall with a smaller margin.
- **16 kHz top.** Some recordings hold nothing between 1 and 8 kHz and have no fingerprint in a narrower band.
- **46.5 ms frame, 23.3 ms hop.** Longer frames lose one more copy. An 11.6 ms hop scores the same (margin 0.394
  against 0.392) for twice the storage and 1.7 times the scoring work. With every half-A copy cut half a hop later,
  the worst case, the lowest recall stays 0.993 and the weakest encoding's 5th percentile falls from 0.45 to 0.27,
  still three times the threshold.

## Gate numbers

Positives: 300 ECO-train recordings with a decoded length of 20 s or more, spread over genera in proportion, split
alternately into halves A and B; the gate files thirty under another genus. Negatives: all 2,952 ECO-train
recordings against their candidates in the 7,656 fold-1 train recordings, 721,020 pairs.

Scores of the true pair on half B:

| Encoding | lowest | 1% | 5% | 25% | median | 75% | highest |
|---|---|---|---|---|---|---|---|
| mp3 64k | 0.272 | 0.372 | 0.506 | 0.579 | 0.598 | 0.623 | 0.940 |
| aac 48k | 0.230 | 0.271 | 0.440 | 0.509 | 0.530 | 0.542 | 0.879 |
| 22.05 kHz, 3.3 s trimmed | 0.032 | 0.419 | 0.478 | 0.530 | 0.541 | 0.551 | 0.728 |
| 6 dB quieter, 11.7 s trimmed | 0.501 | 0.511 | 0.563 | 0.693 | 0.710 | 0.720 | 0.768 |

Best score of each ECO-train recording against fold-1 train (over all 721,020 pairs: median 0.035, 99.9th percentile
0.061):

| median | 90% | 95% | 99% | 99.5% | 99.9% | highest |
|---|---|---|---|---|---|---|
| 0.054 | 0.062 | 0.066 | 0.083 | 0.100 | 0.117 | 0.612 |

The one missed copy, ECO37471, has energy only above 12 kHz; it loses its whole signal at 22.05 kHz and scores 0.032.
Every other half-B copy scores 0.230 or more. Of the 29 flagged recordings, 18 are *Gryllus campestris* against
*Gryllus campestris* at 0.08 to 0.12, a very regular chirp. The highest, ECO37509 against XC752252 at 0.612 with a lag
of 0.09 s, is the same species under two recordist names and scores like a re-encoded copy; it counts as a flag,
because the found-copy rule asks for 0.99.

Halving the allowed flag rate step by step, with recall on half B each time (recall does not move until the threshold
passes 0.23):

| Flag rate allowed | Threshold | Flagged | r |
|---|---|---|---|
| 1% | 0.0825 | 29 | 0.9933 |
| 0.5% | 0.1007 | 14 | 0.9933 |
| 0.25% | 0.1105 | 7 | 0.9933 |
| 0.125% | 0.1166 | 3 | 0.9933 |
| 0.0625% | 0.1581 | 1 | 0.9933 |

**A natural check.** Score 175 downloaded BioAcoustica tapes by a recordist also in training against fold-1 train
and ECO-train (77,432 pairs): 55 tapes match, 60 pairs in all, each a training recording by the same
recordist of the same species. Scores run from 0.083 to 0.840, median 0.43, lower than re-encoded copies, with three
under 0.16. A separate digitisation of a tape gives weaker copies than a re-encoding, so raising the threshold costs
more on them than the table above shows.

## Stored sets

| Set | Recordings | With a fingerprint | No whole 5 s window | Silent in the band |
|---|---|---|---|---|
| `held_xc` (fold-1 val and test shards) | 5,122 | 5,122 | 0 | 0 |
| `eco_test` (ECO-test audio) | 625 | 498 | 127 | 0 |
| `xc_train` (fold-1 train shards) | 7,656 | 7,650 | 0 | 6 |
| `eco_train` (ECO-train shards) | 2,952 | 2,947 | 0 | 5 |
| `new_inat` (files on disk at the store build) | 14,299 | 13,717 | 582 | 0 |
| `new_bioacoustica` (files on disk at the store build) | 1,715 | 1,692 | 22 | 0 |

One BioAcoustica file fails to decode.

## What the fingerprint cannot see

- **Anything past the first 60 s.** Both sides stop at 60 s, so a copy cut from later in a held recording, or a
  long file whose shared part starts after its first minute, does not match.
- **A shared part under 4 s, and recordings under 5 s.** No whole 5 s window means no fingerprint: 127 of the 625
  ECO-test files, 582 of the iNaturalist files. A copy that short gives training no window either, but the screen
  misses a longer file that contains one of those 127.
- **Different recordings by the same person**, of the same animal or evening. They are not copies and score like any
  unrelated pair; the recordist rule removes them.
- **A copy that loses the band its song is in.** A song above 11 kHz is gone from a 22.05 kHz copy. Eleven training
  recordings are silent across the whole band and can match nothing.
- **A copy played at another speed.** A tape digitised twice at slightly different speeds drifts out of line over the
  overlap. Untested; the lower scores of the natural tape matches are consistent with it.
- **Near-copies at 0.99.** A re-encoded copy lands between 0.23 and 0.94, so the found-copy rule at 0.99 catches
  bit-identical audio only.

## How to run it

Store fingerprints (ffmpeg opens the audio, local files only, with `-I`). Running the first line again adds only
files that are new or whose size changed:

```
uv run --offline python -I data/fingerprint.py fingerprint --out data/.cache/expand/fp/new_inat \
    --audio-dir data/.cache/inat/audio --workers 4
uv run --offline python -I data/fingerprint.py fingerprint --out data/.cache/expand/fp/held_xc \
    --shards data/spectrograms --clips data/clips.csv --ids data/.cache/expand/fp/lists/held_xc.txt
```

Score one store against another and write the matches (query, reference, score, lag, candidates):

```
uv run --offline python -I data/fingerprint.py score --query data/.cache/expand/fp/new_inat \
    --ref data/.cache/expand/fp/held_xc --out matches.csv \
    --query-genus data/.cache/inat/listing.csv --ref-genus GENUS.csv --workers 4
```

A genus file is any csv with a `genus` column and a key column (`recording_id` unless `--query-key` or `--ref-key`
names another). The lookup tries a store key as it is, then without its extension, so `INAT1_2.wav` finds the listing
row `INAT1_2`; the run prints how many queries and references have a genus. Without genus the candidates are the 20
nearest spectra alone. `--threshold -1` writes every pair scored.

Repeat the measurement, then run the tests:

```
for s in sample encode fine explore "explore --refine" choice final record clean; do
    uv run --offline python -I data/fingerprint_gate.py $s; done
uv run --offline --with pytest pytest tests/test_fingerprint.py
```
