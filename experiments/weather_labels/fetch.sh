#!/bin/bash
# Download the Meteostat hourly station-year dumps LIST names ("year station" per line) into
# data/.cache/weather/raw/meteostat/hourly, behind the D43 host gate. One request at a time, at least 1.1 s apart;
# only the station id and the year are sent. Every request is logged with its HTTP code in raw/fetch.log, and a
# station-year already logged is not requested again.
#     experiments/weather_labels/fetch.sh data/.cache/weather/work/fetch_plan.txt
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$(cd "$(dirname "$1")" && pwd)"
LIST="$DIR/$(basename "$1")"
cd "$ROOT" && exec uv run --offline python -I data/inhouse_labels.py fetch-stations --list "$LIST"
