"""Collect the counts, the comparison and the checks into experiments/weather_labels/results.json (counts and
metrics only: no coordinates, station ids or recordist names).

    python3 -I experiments/weather_labels/results.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, WORK  # noqa: E402

counts = json.load(open(WORK / "counts.json"))
units = counts.pop("_units_with_date_time_coords")
out = {"weather_source": "Meteostat hourly station dumps (data.meteostat.net), CC BY 4.0; Open-Meteo not used "
                         "(robots.txt Disallow: / on its API hosts)",
       "step1_counts": counts, "recordist_units_with_date_time_coords_in_expanded_additions": units,
       **json.load(open(WORK / "metrics.json")), "checks": json.load(open(WORK / "checks.json"))}
text = json.dumps(out, indent=1)
if "Poveda" in text or '"lat"' in text or '"lon"' in text or '"station"' in text:
    raise SystemExit("results.json would hold a name, a coordinate or a station id")
(HERE / "results.json").write_text(text)
print(f"results.json: {len(text)} characters")
