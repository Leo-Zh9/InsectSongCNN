# Audio fingerprint for the leak screen

`data/fingerprint.py` answers one question: is this file a copy of a recording we already hold? It keeps
copies of held-out recordings (fold-1 val and test, ECO-test) out of training, and second copies of training
recordings out of the expanded set. It reads audio and ids only, never a label.

`data/fingerprint_gate.py` chose its settings and measured it. All numbers below are in
`experiments/expand_data/fingerprint_gate.json`.

## Result

| | |
|---|---|
| Threshold | 0.0825 |
| ECO-train recordings flagged against fold-1 train at that threshold | 29 of 2,952 (0.98%) |
| Recall on half B, mp3 64k | 150 of 150 |
| Recall on half B, aac 48k | 150 of 150 |
| Recall on half B, 22.05 kHz and 3.3 s trimmed | 149 of 150 |
| Recall on half B, 6 dB quieter and 11.7 s trimmed | 150 of 150 |
| r, the lowest of the four | 0.9933 |
| Copies filed under a wrong genus, found through the coarse spectrum | 15 of 15 in every encoding |
| Pairs at 0.99 or more (found copies) | 0 |
| Pairs with the same recordist and date (left out) | 0 |

r is at or above 0.99, so by the plan's rule the screen runs as designed. One recording in 150 decides
which side of 0.99 the weakest encoding falls, so the figure is a count, not a fine measurement.

## Design

**What is compared.** A recording is the dB spectrogram `prepare_data.py` stores: 5 s windows, the first
60 s, whole windows only. New audio is decoded by ffmpeg and passed through `prepare_data.Spec` and the
same float16 dB values, so a file and its shard give the same array. This was checked on all 498 ECO-test
files that have shards: 498 identical, 0 different.

**Stored form.** Band power: 44 bands of 344.5 Hz from 1,034 Hz to 16,193 Hz, one row every 23.3 ms. A
store is a folder with `index.csv` (key, file size, frames, start row), `power.f32` and `meta.json`. Keys
are recording ids for shards and file names for audio files. A file is redone only when its name or size
changes.

**Fingerprint.** Band energy in dB over 46.5 ms frames, differenced in time (a frame against the next frame
that does not overlap it), then across neighbouring bands, and only the sign kept: 43 values of +1, 0 or -1
per stored frame. Gain, a tilted frequency response and a steady hum drop out of the double difference.
A codec changes a minority of the signs.

**Score.** Two fingerprints are slid against each other. At every lag where they overlap by 4 s or more the
score is the normalised cross-correlation of the overlapping parts, and the pair's score is the largest
over lags. The lag says where one recording starts inside the other. The lag was right to within 0.002 s
for every recalled copy.

**Candidates.** A file is scored against every reference recording of its genus plus the 20 references
nearest by a coarse spectrum. The coarse spectrum is the mean dB spectrum of each 5 s stretch. Two
recordings are as far apart as their two closest stretches, so a trimmed copy stays near its original.
When the top of a file's band is empty (a low sample rate or a codec's cut-off), the comparison stops
2 kHz under the highest band that still holds energy.

## Why the settings are what they are

Half A of the positives (150 recordings, four encodings each) and a sample of ECO-train negatives chose
them. The rule: the highest lowest-per-encoding recall at the threshold that flags 1% of the sampled
negatives, then the widest margin between that threshold and the 5th percentile of the weakest encoding.
A first pass tried 117 settings against 150 negative queries. A second pass tried the best 15 against 600.

| Kind of fingerprint, best setting on half A | Threshold | Lowest recall |
|---|---|---|
| Energy minus each band's median (no differences), to 8 kHz | 0.887 | 0.887 |
| Sign of the time difference only, to 8 kHz | 0.340 | 0.973 |
| Sign of the time and band difference, to 8 kHz | 0.095 | 0.987 |
| Sign of the time and band difference, to 16 kHz, 689 Hz bands | 0.127 | 0.993 |
| Sign of the time and band difference, to 16 kHz, 344 Hz bands (chosen) | 0.074 | 0.993 |

- **The plain form does not separate.** Band energy with the median removed is the form first planned.
  Unrelated recordings of a regular song correlate at 0.89 to 0.98 under it, because the song's rhythm
  dominates the score. The threshold then has to sit above many true copies. Signs of differences keep
  the fine grain of one particular recording and drop the rhythm: unrelated pairs fall to a median of 0.035.
- **Energy scale: dB.** To 16 kHz a power-law scale (power to the 0.3) gave the same recall with a
  smaller margin.
- **Top of the band: 16 kHz.** Some recordings hold nothing between 1 and 8 kHz. They have no fingerprint
  in a narrower band.
- **Frame: 46.5 ms, hop 23.3 ms.** Longer frames lost one more copy. An 11.6 ms hop scored the same
  (margin 0.394 against 0.392) for twice the storage and 1.7 times the scoring work, so the 23.3 ms hop
  was taken. A copy can start anywhere between two stored frames. With every half-A copy cut half a
  hop later, the worst case, the lowest recall stayed 0.993 and the 5th percentile of the weakest
  encoding fell from 0.45 to 0.27, still three times the threshold.

The first two rows of the table are from the first pass, the others from the second.

## Gate numbers

Positives are 300 ECO-train recordings whose decoded length is 20 s or more, spread over genera in
proportion, split alternately into halves A and B. Thirty are filed under another genus. Negatives are
all 2,952 ECO-train recordings against their candidates in the 7,656 fold-1 train recordings: 721,020
pairs.

Scores of the true pair on half B:

| Encoding | lowest | 1% | 5% | 25% | median | 75% | highest |
|---|---|---|---|---|---|---|---|
| mp3 64k | 0.272 | 0.372 | 0.506 | 0.579 | 0.598 | 0.623 | 0.940 |
| aac 48k | 0.230 | 0.271 | 0.440 | 0.509 | 0.530 | 0.542 | 0.879 |
| 22.05 kHz, 3.3 s trimmed | 0.032 | 0.419 | 0.478 | 0.530 | 0.541 | 0.551 | 0.728 |
| 6 dB quieter, 11.7 s trimmed | 0.501 | 0.511 | 0.563 | 0.693 | 0.710 | 0.720 | 0.768 |

Best score of each ECO-train recording against fold-1 train:

| median | 90% | 95% | 99% | 99.5% | 99.9% | highest |
|---|---|---|---|---|---|---|
| 0.054 | 0.062 | 0.066 | 0.083 | 0.100 | 0.117 | 0.612 |

Over all 721,020 pairs the median is 0.035 and the 99.9th percentile 0.061.

The one missed copy (ECO37471, a recording with energy only above 12 kHz) lost its whole signal at
22.05 kHz and scored 0.032. Every other half-B copy scored 0.230 or more.

Of the 29 flagged recordings, 18 are *Gryllus campestris* against *Gryllus campestris* at 0.08 to 0.12:
a very regular chirp. The highest, ECO37509 against XC752252 at 0.612 with a lag of 0.09 s, is the same
species under two recordist names and scores like a re-encoded copy. It was counted as a flag, because the
found-copy rule asks for 0.99.

Moving the threshold by halving the flag rate, with recall read on half B each time:

| Flag rate allowed | Threshold | Flagged | r |
|---|---|---|---|
| 1% | 0.0825 | 29 | 0.9933 |
| 0.5% | 0.1007 | 14 | 0.9933 |
| 0.25% | 0.1105 | 7 | 0.9933 |
| 0.125% | 0.1166 | 3 | 0.9933 |
| 0.0625% | 0.1581 | 1 | 0.9933 |

Recall on the re-encoded copies does not move until the threshold passes 0.23.

**A natural check.** 175 downloaded BioAcoustica tapes by a recordist who is also in training were scored
against fold-1 train and ECO-train (77,432 pairs). 55 tapes matched, 60 pairs in all. Every match is a
training recording by the same recordist of the same species. Scores run from 0.083 to 0.840 with a median
of 0.43, lower than the re-encoded copies, and three sit under 0.16. Copies that reach us through a
separate digitisation of a tape are weaker than a re-encoding, so raising the threshold costs more on them
than the table above shows.

## What is stored

| Set | Recordings | With a fingerprint | No whole 5 s window | Silent in the band |
|---|---|---|---|---|
| `held_xc` (fold-1 val and test shards) | 5,122 | 5,122 | 0 | 0 |
| `eco_test` (ECO-test audio) | 625 | 498 | 127 | 0 |
| `xc_train` (fold-1 train shards) | 7,656 | 7,650 | 0 | 6 |
| `eco_train` (ECO-train shards) | 2,952 | 2,947 | 0 | 5 |
| `new_inat` (files downloaded so far) | 14,299 | 13,717 | 582 | 0 |
| `new_bioacoustica` (files downloaded so far) | 1,715 | 1,692 | 22 | 0 |

One BioAcoustica file failed to decode. The two `new_` sets were stored to measure speed and save work
later. Nothing has been scored against the held set.

Speed with 4 worker processes: shards 205 to 270 recordings a second, audio files 24 to 55 a second (only
the first 60 s is decoded), scoring 8,239 pairs a second. The listings hold 18,546 new files. By their
genus counts the screen scores about 6.2 million pairs against training and about 3.4 million against the
held set.

## What the fingerprint cannot see

- **Anything past the first 60 s.** Both sides are stored to 60 s. A copy cut from later in a held
  recording, or a long file whose shared part starts after its first minute, does not match.
- **A shared part under 4 s, and recordings under 5 s.** A recording with no whole 5 s window has no
  fingerprint: 127 of the 625 ECO-test files, 582 of the iNaturalist files so far. A copy that short would
  give training no window either, but a longer file that contains one of those 127 is not caught.
- **Different recordings by the same person**, of the same animal or the same evening. Those are not copies
  and score like any unrelated pair. The recordist rule is what removes them.
- **A copy that lost the band its song is in.** A song above 11 kHz is gone from a 22.05 kHz copy. Eleven
  training recordings are silent across the whole band and can match nothing.
- **A copy played at another speed.** A tape digitised twice at slightly different speeds drifts out of
  line over the overlap. This was not measured. The lower scores of the natural tape matches are
  consistent with it.
- **Exact duplicates are the only pairs at 0.99.** Under this score a re-encoded copy lands between 0.23
  and 0.94, so the found-copy rule at 0.99 separates bit-identical audio only.

## How to run it

Store fingerprints (audio files are opened by ffmpeg only, local files only; run with `-I`):

```
uv run --offline python -I data/fingerprint.py fingerprint --out data/.cache/expand/fp/new_inat \
    --audio-dir data/.cache/inat/audio --workers 4
uv run --offline python -I data/fingerprint.py fingerprint --out data/.cache/expand/fp/held_xc \
    --shards data/spectrograms --clips data/clips.csv --ids data/.cache/expand/fp/lists/held_xc.txt
```

Running the first again adds only files that are new or whose size changed.

Score one stored set against another and write the matches (query, reference, score, lag, candidates):

```
uv run --offline python -I data/fingerprint.py score --query data/.cache/expand/fp/new_inat \
    --ref data/.cache/expand/fp/held_xc --out matches.csv \
    --query-genus data/.cache/inat/listing.csv --ref-genus GENUS.csv --workers 4
```

The genus files are any csv with a `genus` column and a key column (`recording_id` unless `--query-key` or
`--ref-key` names another). A store key is looked up as it is, then without its file extension, so
`INAT1_2.wav` finds the listing row `INAT1_2`. The run prints how many queries and references had a genus.
Without genus the candidates are the 20 nearest spectra alone. `--threshold -1` writes every pair scored.

Repeat the measurement:

```
uv run --offline python -I data/fingerprint_gate.py sample
uv run --offline python -I data/fingerprint_gate.py encode
uv run --offline python -I data/fingerprint_gate.py fine
uv run --offline python -I data/fingerprint_gate.py explore
uv run --offline python -I data/fingerprint_gate.py explore --refine
uv run --offline python -I data/fingerprint_gate.py choice
uv run --offline python -I data/fingerprint_gate.py final
uv run --offline python -I data/fingerprint_gate.py record
uv run --offline python -I data/fingerprint_gate.py clean
```

Tests: `uv run --offline --with pytest pytest tests/test_fingerprint.py`.
