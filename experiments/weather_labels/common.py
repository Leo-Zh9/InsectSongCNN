"""Shared paths and helpers for the weather-station study (README.md in this folder).

Downloaded files (Meteostat station list and hourly station-year dumps) live under data/.cache/weather/raw and are
read as untrusted data: only numbers and short source codes are taken from them. Working tables that hold
coordinates (rounded to 0.1 degree) or station ids per recording live under data/.cache/weather/work. Both are
git-ignored. Every script here runs with `python -I`.
"""
import csv
import gzip
import io
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WEATHER = ROOT / "data" / ".cache" / "weather"
RAW = WEATHER / "raw"
HOURLY = RAW / "meteostat" / "hourly"
STATIONS = RAW / "meteostat" / "stations_full.json.gz"
WORK = WEATHER / "work"

# Meteostat temperature sources that are station observations. Everything else in the dumps is a model value:
# dwd_mosmix and metno_forecast (forecasts), reanalysis and era5 (ERA5-Land).
OBS_SOURCES = frozenset({"isd_lite", "dwd_hourly", "dwd_poi", "metar", "ghcnh", "eccc_hourly", "gsa_hourly",
                         "gsa_synop"})


def r1(v):
    """A coordinate rounded to 0.1 degree, the only precision any file here holds."""
    return None if v in (None, "") else round(float(v), 1)


def full_date(s):
    return bool(s) and len(s) >= 10 and s[5:7] != "00" and s[8:10] != "00"


def km(a1, o1, a2, o2):
    p = math.pi / 180
    h = math.sin((a2 - a1) * p / 2) ** 2 + math.cos(a1 * p) * math.cos(a2 * p) * math.sin((o2 - o1) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1.0, h)))


class Stations:
    """Meteostat stations with an hourly inventory, indexed on a 1-degree grid."""

    def __init__(self, path=STATIONS):
        import json
        self.s, self.grid = [], {}
        for s in json.load(gzip.open(path)):
            inv = (s.get("inventory") or {}).get("hourly") or {}
            loc = s.get("location") or {}
            if not inv.get("start") or loc.get("latitude") is None:
                continue
            self.s.append((str(s["id"]), float(loc["latitude"]), float(loc["longitude"]), loc.get("elevation"),
                           s.get("timezone") or "", inv["start"], inv["end"]))
        for i, s in enumerate(self.s):
            self.grid.setdefault((math.floor(s[1]), math.floor(s[2])), []).append(i)

    def near(self, lat, lon, date, max_km, k=3):
        """The k nearest stations within max_km whose hourly inventory covers the date."""
        out = []
        for da in (-1, 0, 1):
            for do in range(-2, 3):
                for i in self.grid.get((math.floor(lat) + da, math.floor(lon) + do), []):
                    s = self.s[i]
                    if not (s[5] <= date <= s[6]):
                        continue
                    d = km(lat, lon, s[1], s[2])
                    if d <= max_km:
                        out.append((d, i))
        out.sort()
        return [{"station": self.s[i][0], "km": round(d, 1), "elev": self.s[i][3], "tz": self.s[i][4]}
                for d, i in out[:k]]


class Hourly:
    """Station-year hourly temperatures: (year, month, day, hour UTC) -> (degC, 'obs' or 'model')."""

    def __init__(self, root=HOURLY):
        self.root, self.cache = Path(root), {}

    def series(self, station, year):
        key = (station, str(year))
        if key in self.cache:
            return self.cache[key]
        f = self.root / f"{year}_{station}.csv.gz"
        out = None
        if f.exists():
            out = {}
            with gzip.open(f, "rt") as fh:
                for r in csv.DictReader(io.StringIO(fh.read())):
                    try:
                        t = float(r["temp"])
                        k = (int(r["year"]), int(r["month"]), int(r["day"]), int(r["hour"]))
                    except (TypeError, ValueError, KeyError):
                        continue
                    src = (r.get("temp_source") or "")[:40]
                    out[k] = (t, "obs" if src in OBS_SOURCES else "model")
        self.cache[key] = out
        return out

    def at(self, station, dt_utc):
        """(temp, kind) at a UTC time, linear between the bracketing whole hours; kind is 'model' if either hour
        is a model value. (None, ('missing_file', year)) or (None, ('no_value', None)) when it cannot."""
        h0 = dt_utc.replace(minute=0, second=0, microsecond=0)
        h1 = h0 + timedelta(hours=1)
        w = (dt_utc - h0).total_seconds() / 3600
        vals = []
        for h in (h0, h1):
            s = self.series(station, h.year)
            if s is None:
                return None, ("missing_file", str(h.year))
            v = s.get((h.year, h.month, h.day, h.hour))
            if v is None:
                if w == 0 and h is h1:
                    vals.append(vals[0])
                    continue
                return None, ("no_value", None)
            vals.append(v)
        t = vals[0][0] * (1 - w) + vals[1][0] * w
        return t, ("model" if "model" in (vals[0][1], vals[1][1]) else "obs")


def local_to_utc(date, hour, tz, lon):
    """A local clock time (fractional hours) on a date, converted with an IANA zone (or lon/15 if unknown)."""
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:10])
    hh = int(hour)
    mm = int(round((hour - hh) * 60))
    if mm == 60:
        hh, mm = hh + 1, 0
    base = datetime(y, m, d) + timedelta(hours=hh, minutes=mm)
    try:
        return base.replace(tzinfo=ZoneInfo(tz)).astimezone(timezone.utc)
    except Exception:
        return (base - timedelta(hours=round(lon / 15))).replace(tzinfo=timezone.utc)


def write_fetch_list(path, pairs, log=RAW / "fetch.log"):
    """station-years not yet requested (requests are logged with their HTTP code in raw/fetch.log)."""
    done = set()
    if log.exists():
        done = {tuple(x.split()[:2]) for x in log.read_text().splitlines() if len(x.split()) == 3}
    todo = sorted({(str(y), s) for s, y in pairs} - done)
    Path(path).write_text("".join(f"{y} {s}\n" for y, s in todo))
    return len(todo)
