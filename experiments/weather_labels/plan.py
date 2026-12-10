"""For each fold-1 train and val recording with a date and coordinates: the three nearest Meteostat stations within
100 km whose hourly inventory covers the date. Writes data/.cache/weather/work/plan.json and the first fetch list
(the nearest station's year for every recording), work/fetch_plan.txt, without the station-years already requested.

    python3 -I experiments/weather_labels/plan.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WORK, Stations, full_date, write_fetch_list  # noqa: E402

MAX_KM, K = 100.0, 3

pop = json.load(open(WORK / "pop.json"))
st = Stations()
plan, need = {}, set()
for r in pop:
    if not (full_date(r["date"]) and r["lat"] is not None and r["lon"] is not None):
        continue
    c = st.near(r["lat"], r["lon"], r["date"][:10], MAX_KM, K)
    plan[r["id"]] = c
    if c:
        need.add((c[0]["station"], r["date"][:4]))
json.dump({"plan": plan, "primary_station_years": sorted(need)}, open(WORK / "plan.json", "w"))
todo = write_fetch_list(WORK / "fetch_plan.txt", need)
print(f"located {len(plan)}, with a station within {MAX_KM:.0f} km {sum(1 for v in plan.values() if v)}, "
      f"station-years {len(need)}, not yet requested {todo}")
