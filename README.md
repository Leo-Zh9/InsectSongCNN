# chirp-thermometer

Can a model hear the air temperature in an insect's song?

Crickets and katydids chirp faster when it is warm, a pattern first written down
as Dolbear's law in 1897. This project tests whether a neural network can estimate
air temperature from recordings of singing insects, using 13,594 xeno-canto
recordings of 207 Orthoptera species whose recordists logged the temperature.

The main question is how far the skill carries: to recordists the model has never
heard, to species it has never heard, and to whole insect families held out from
training. Simple baselines (each species' average temperature, and a chirp-rate
formula) set the bar a model has to beat.

## Data

Recordings and their temperature labels come from xeno-canto, accessed through GBIF:

Vellinga W P, Planqué B, Vellinga W (2026). Xeno-canto - Orthoptera sounds from
around the world. Xeno-canto Foundation for Nature Sounds. Occurrence dataset
https://doi.org/10.15468/76yp6j accessed via GBIF.org on 2026-11-29.

Each recording keeps the licence its recordist chose (81% of those used are Creative
Commons BY-SA; the rest are BY-NC-SA, BY-NC-ND, BY-NC or BY). Recordings are not
redistributed in this repository.

The fine-tuning experiment (`data/eco_records.py`, `model/finetune_eco.py`) also uses
recordings from ECOSoundSet, made by David Funosas Planas and the entomologists who
contributed to it:

Funosas Planas D (2026). ECOSoundSet: a finely annotated dataset for the automated
acoustic identification of Orthoptera and Cicadidae in North, Central and temperate
Western Europe. Zenodo. https://doi.org/10.5281/zenodo.18636037

ECOSoundSet is licensed CC BY-NC 4.0. It is used here for non-commercial research only,
and its recordings are not redistributed in this repository.

## Data processing

`data/prepare_data.py` streams the first 60 s of each WAV recording once and keeps no
audio. The 197 MP3s are dropped, since MP3 encoders cut the top band in a way that
reveals the recorder. Each recording is decoded twice in one pass:

- At 44.1 kHz mono it is cut into 5 s windows, each stored as a dB spectrogram (window 256, hop 64, float16) with loudness statistics, a 2 kHz pulse envelope and a per-recording median background.
- At its native rate (up to 384 kHz) it gives eight octave-band power traces from 1 to 192 kHz at 2 kHz, so pulses above 22 kHz survive, plus a 1 kHz band profile. Bands a recording cannot have are stored as NaN.
- A window counts as song when its loudest bin above 2 kHz rises at least 13 dB over the background at the 99th percentile (`data/song_rule.py`). In the 200-recording pilot, 27 recordings had their main song above 22 kHz, 16.6% after family weighting; 24 of them still show song below it.
- `data/decoded.csv` keeps the SHA-256 of both decoded signals, so a file changed upstream is caught on any later download. All settings are in `config.json`.
