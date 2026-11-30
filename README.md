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
