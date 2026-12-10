#!/bin/bash
# Download Meteostat hourly station-year dumps listed in LIST ("year station" per line) into
# data/.cache/weather/raw/meteostat/hourly. One request at a time, at least 1.1 s apart, user agent "Mozilla/5.0";
# only the station id and the year are sent. Every request is logged with its HTTP code in raw/fetch.log, and a
# station-year already logged is not requested again.
#     experiments/weather_labels/fetch.sh data/.cache/weather/work/fetch_plan.txt
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LIST=$1
OUT="$ROOT/data/.cache/weather/raw/meteostat/hourly"
LOG="$ROOT/data/.cache/weather/raw/fetch.log"
mkdir -p "$OUT"
touch "$LOG"
while read -r y s; do
  [ -z "${y:-}" ] && continue
  case "$y$s" in *[!A-Za-z0-9]*) echo "skipped malformed line" >&2; continue;; esac
  f="$OUT/${y}_${s}.csv.gz"
  if [ -e "$f" ] || grep -q "^$y $s " "$LOG"; then continue; fi
  code=$(curl -s -m 60 -A "Mozilla/5.0" -o "$f.part" -w "%{http_code}" "https://data.meteostat.net/hourly/$y/$s.csv.gz")
  if [ "$code" = "200" ]; then mv "$f.part" "$f"; else rm -f "$f.part"; fi
  echo "$y $s $code" >> "$LOG"
  sleep 1.1
done < "$LIST"
