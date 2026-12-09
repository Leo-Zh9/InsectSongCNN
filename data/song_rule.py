"""The one place the song rule lives: is a 5 s window song or background?

Rule R3 from the pilot (data/pilot.py): a window is song when excess_p99_db (per frame, the
loudest bin above 2 kHz minus the recording's background, smoothed over 3 frames, 99th
percentile over the window) reaches theta_db, unless the window is mostly digital silence.
"""
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config.json"


def load_rule(path=CONFIG):
    return json.loads(Path(path).read_text())["song_rule"]


def is_song(row, rule):
    return (float(row[rule["stat"]]) >= rule["theta_db"]
            and float(row["digital_silence_frac"]) < rule["silence_max"])


def kinds(clips_rows, rule=None):
    """"song" or "background" for each clips.csv row, in order."""
    rule = rule or load_rule()
    return ["song" if is_song(r, rule) else "background" for r in clips_rows]
