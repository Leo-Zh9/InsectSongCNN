"""In-house temperature labels for cached recordings that have no typed one. A label never comes from the song.

    uv run --offline python -I data/inhouse_labels.py label            # every held cache's meta_rows.csv
    uv run --offline python -I data/inhouse_labels.py review           # remarks the parser leaves to a reader
    uv run --offline python -I data/inhouse_labels.py compare          # parser against typed values (train only)
    uv run --offline python -I data/inhouse_labels.py fetch-stations   # network: the station-years `label` listed
                                                                       # (data/.cache/labels/fetch_stations.txt),
                                                                       # behind the D41 gate; then `label` again

Label kinds, each in the columns label_kind, label_c and label_detail of a cache's meta_rows.csv, never in
temperature_c (the typed column data/cache_meta.py writes). The trainer does not read them.
- typed_field: a temperature field the recordist filled in, which meta_rows does not already carry (an iNaturalist
  observation field named for air temperature). BioAcoustica's thermometer (D32) is the typed column of its cache.
- remark_explicit: one number with a unit (C or F, with or without a degree sign) in the recordist's free text, or
  a range of at most 5 degrees (its mean). parse_remark below; Fahrenheit is converted.
- remark_read: a remark read by hand (data/.cache/labels/remark_read.csv: recording_id, label_c, reading): a stated
  number only ("warm evening" stays unlabelled), unit settled from the text ("65 degrees" on an American tape is F).
- station: R15's weather-station rule (notes/DECISIONS.md): the nearest Meteostat station within 50 km with an
  observed hour, station value minus 0.40 degC, train-part lossless rows only, not a fold-1 train recordist, not
  obscured or captive, xeno-canto rows tier A (experiments/weather_labels' matching, imported unchanged); the v3
  iNaturalist and xeno-canto caches take these labels as built (expand/<name>/wx/records.csv).
- paper_table: a temperature per recording id from a paper's or dataset's table (data/.cache/labels/paper_table.csv).
A row's label is the first kind that gives one, in the order above. Rows with a typed temperature_c get none.
No song is read: no chirp rate, no network output, no listening. Reads CSV tables and station files only (-I).
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
CACHE = HERE / ".cache"
EXP = CACHE / "expand"
LABELS = CACHE / "labels"
REMARK_READ = LABELS / "remark_read.csv"
PAPER_TABLE = LABELS / "paper_table.csv"
LABEL_COLUMNS = ["label_kind", "label_c", "label_detail"]
KIND_ORDER = ("typed_field", "remark_explicit", "remark_read", "station", "paper_table")
RANGE_C = (0.0, 50.0)
MAX_SPREAD_C = 5.0                     # readings further apart give no one temperature

# cache name -> (folder, meta kind for data/cache_meta.py, manifest)
CACHES = {
    "inat": (EXP / "inat" / "v3", "inat", CACHE / "inat" / "records.csv"),
    "xc": (EXP / "xc" / "v3", "xc", EXP / "xc" / "records.csv"),
    "bioacoustica": (EXP / "bioacoustica" / "v3", "ba", CACHE / "bioacoustica" / "records.csv"),
    "xc_late": (EXP / "xc" / "v4_late", "xc", EXP / "xc" / "records.csv"),
    "inat_late": (EXP / "inat_late" / "v4", "inat", CACHE / "inat_late" / "records.csv"),
    "gbif": (EXP / "gbif_media" / "v4", "gbif", CACHE / "gbif_media" / "records.csv"),
}
TEXT_FIELDS = {"xc": ("remarks",), "inat": ("temperature_text", "description", "notes"),
               "gbif": ("notes", "media_description"), "ba": ("temperature_where", "description", "notes"),
               "commons": ("description",)}

# ----------------------------------------------------------------------------- the remark parser

_NUM = r"([+-]?\d{1,3}(?:[.,]\d{1,2})?)"
_LEFT = r"(?<![\w.,:/#°-])"
_DEG = r"(?:\s?(?:°|º|˚|deg(?:rees?|r[ée]s?)?\.?|grad(?:e|os)?))?"
_C = r"\s?(?:C(?![\w'’])|c(?![\w'’])|celsius|celcius|centigrade)"
_F = r"\s?(?:F(?![\w'’])|fahrenheit)"
_SEP = r"\s?(?:-|–|—|to|bis|à|a)\s?"
RANGE_C_RX = re.compile(_LEFT + _NUM + _DEG + r"?" + _SEP + _NUM + _DEG + _C, re.I)
RANGE_F_RX = re.compile(_LEFT + _NUM + _DEG + r"?" + _SEP + _NUM + _DEG + _F, re.I)
ONE_C = re.compile(_LEFT + _NUM + _DEG + _C, re.I)
ONE_F = re.compile(_LEFT + _NUM + _DEG + _F, re.I)
DEG_ONLY = re.compile(_LEFT + _NUM + r"\s?(?:°|º|˚|degrees?|degr[ée]s?|grad(?:e|os)?)(?!\s?[CF](?![\w'’]))"
                      r"(?!\s?(?:celsius|fahrenheit|[NSEW]\b|\d))", re.I)
TEMP_WORD = re.compile(r"\b(?:temp(?:erature|érature|eratur|eratura)?|t°|thermometer|air)\b\s*[:=]?\s*(?:is\s+|of\s+"
                       r"|ca\.?\s*|approx\.?\s*|aprox\.?\s*|~\s*)?" + _NUM + r"(?!\d|[.,]\d|:\d)", re.I)
NOT_AIR = re.compile(r"\b(?:water|wasser|eau|agua|soil|boden|sol|substrate|ground|body|thorax|leaf|surface|"
                     r"pond|river|sea|lake)\b", re.I)


def f_to_c(f):
    return (f - 32.0) * 5.0 / 9.0


def _num(s):
    return float(s.replace(",", "."))


def _context_not_air(text, start):
    return bool(NOT_AIR.search(text[max(0, start - 30):start]))


def parse_remark(text):
    """{'status': explicit | ambiguous | none, 'value': degC or None, 'detail': str}. Pure.

    explicit: every number with a unit (or a range with a unit) in the text agrees within 5 degC, inside 0 to 50,
    and none sits after a word for water, soil, substrate or body. ambiguous: a number that looks like a
    temperature without a unit (a degree sign alone, a temperature word), readings that disagree, or one outside
    the range; these go to a reader. none: no number that looks like a temperature."""
    t = text or ""
    vals, spans, notes = [], [], []
    for rx, conv in ((RANGE_C_RX, float), (RANGE_F_RX, f_to_c)):
        for m in rx.finditer(t):
            a, b = conv(_num(m.group(1))), conv(_num(m.group(2)))
            if _context_not_air(t, m.start()):
                notes.append("not air")
                continue
            vals.append((a + b) / 2 if abs(a - b) <= MAX_SPREAD_C else None)
            if abs(a - b) > MAX_SPREAD_C:
                notes.append(f"range {a:g} to {b:g}")
            spans.append(m.span())
    for rx, conv in ((ONE_C, float), (ONE_F, f_to_c)):
        for m in rx.finditer(t):
            if any(s <= m.start() < e for s, e in spans):
                continue
            if _context_not_air(t, m.start()):
                notes.append("not air")
                continue
            vals.append(conv(_num(m.group(1))))
            spans.append(m.span())
    loose = [m for m in list(DEG_ONLY.finditer(t)) + list(TEMP_WORD.finditer(t))
             if not any(s <= m.start(1) < e for s, e in spans)]
    if not vals and not notes:
        return {"status": "ambiguous" if loose else "none", "value": None,
                "detail": "number without a unit" if loose else ""}
    good = [v for v in vals if v is not None]
    if not good or len(good) < len(vals) or notes:
        return {"status": "ambiguous", "value": None, "detail": "; ".join(notes) or "readings disagree"}
    lo, hi = min(good), max(good)
    if hi - lo > MAX_SPREAD_C:
        return {"status": "ambiguous", "value": None, "detail": f"readings {lo:g} to {hi:g} disagree"}
    v = round(sum(good) / len(good), 2)
    if not RANGE_C[0] <= v <= RANGE_C[1]:
        return {"status": "ambiguous", "value": None, "detail": f"{v:g} degC outside 0 to 50"}
    return {"status": "explicit", "value": v,
            "detail": "one reading" if len(good) == 1 and hi == lo else f"{len(good)} readings, mean"}


# ----------------------------------------------------------------------------- typed fields the meta does not carry

INAT_TEMP_FIELD = re.compile(r"\b(?:air\s*)?temp(?:erature|érature|eratur)?\b", re.I)


def inat_field_temperature(fields_json):
    """(degC, field name) from iNaturalist observation fields named for (air) temperature, or None. Pure."""
    try:
        fields = json.loads(fields_json or "{}")
    except json.JSONDecodeError:
        return None
    items = fields.items() if isinstance(fields, dict) else []
    for name, value in items:
        if not INAT_TEMP_FIELD.search(str(name)) or re.search(r"water|soil|body|substrate", str(name), re.I):
            continue
        try:
            v = float(str(value).replace(",", ".").strip())
        except ValueError:
            continue
        if re.search(r"\(\s*°?\s*F\s*\)|fahrenheit", str(name), re.I):
            v = f_to_c(v)
        if RANGE_C[0] <= v <= RANGE_C[1]:
            return round(v, 2), str(name)
    return None


def ba_thermometer(m):
    """The mean of start and end in degC (or the one given), none if apart by more than 5 or out of range."""
    if (m.get("temperature_unit") or "").strip().lower() not in ("°c", "c", "degc", "celsius", "degrees celsius"):
        return None
    vals = []
    for c in ("temperature_start", "temperature_end"):
        try:
            vals.append(float(m.get(c) or ""))
        except ValueError:
            pass
    if not vals or max(vals) - min(vals) > MAX_SPREAD_C:
        return None
    v = round(sum(vals) / len(vals), 2)
    return v if RANGE_C[0] <= v <= RANGE_C[1] else None


def typed_field(kind, m):
    if kind == "inat":
        got = inat_field_temperature(m.get("observation_fields"))
        return (got[0], f"observation field {got[1]}") if got else None
    return None


# ----------------------------------------------------------------------------- one row

def read_csv(path):
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_table(path, value="label_c", detail="reading"):
    if not Path(path).exists():
        return {}
    out = {}
    for r in read_csv(path):
        try:
            v = float(r[value])
        except (KeyError, ValueError):
            continue
        if RANGE_C[0] <= v <= RANGE_C[1]:
            out[r["recording_id"]] = (round(v, 2), r.get(detail) or r.get("source") or "")
    return out


def label_row(meta_row, m, kind, read=None, station=None, paper=None):
    """The label columns of one meta row. m: the manifest row; read, station, paper: (degC, detail) or None.
    A row with a typed temperature_c gets no label. Pure."""
    empty = dict.fromkeys(LABEL_COLUMNS, "")
    if (meta_row.get("temperature_c") or "").strip():
        return empty
    got = typed_field(kind, m)
    if got:
        return {"label_kind": "typed_field", "label_c": f"{got[0]:g}", "label_detail": got[1]}
    p = parse_remark(" | ".join(m.get(c, "") for c in TEXT_FIELDS.get(kind, ())))
    if p["status"] == "explicit":
        return {"label_kind": "remark_explicit", "label_c": f"{p['value']:g}", "label_detail": p["detail"]}
    for k, got in (("remark_read", read), ("station", station), ("paper_table", paper)):
        if got:
            return {"label_kind": k, "label_c": f"{got[0]:g}", "label_detail": got[1]}
    return empty


# ----------------------------------------------------------------------------- station labels

def _wx():
    sys.path.insert(0, str(ROOT / "experiments" / "weather_labels"))
    import build_wx as bw                        # imported unchanged: the station rules and matching
    import common as wc
    return bw, wc


def r15_existing(name):
    """{id: (label, detail)} from the station-label cache of a v3 cache, as built (expand/<name>/wx/records.csv)."""
    p = EXP / name / "wx" / "records.csv"
    if not p.exists():
        return {}
    return {r["recording_id"]: (float(r["temperature_c"]), "R15 label as built (wx cache)")
            for r in read_csv(p) if (r.get("temperature_c") or "").strip()}


def r15_candidates(name, folder, kind, manifest):
    """Station-label candidates of a v4 cache, in build_wx.label's form (cache 'inat' reads utc, 'xc' a local hour)."""
    bw, wc = _wx()
    from model import temp_labels as tl
    raw = {r["recording_id"]: r for r in read_csv(manifest)}
    out = []
    for r in read_csv(Path(folder) / "records.csv"):
        if r["part"] != "train" or r["lossless"] != "1":
            continue
        m = raw.get(r["recording_id"], {})
        lat, lon = wc.r1(m.get("lat")), wc.r1(m.get("lon"))
        row = {"name": name, "id": r["recording_id"], "unit": r["unit"], "species": r["species"],
               "date": (m.get("date") or "")[:10], "lat": lat, "lon": lon, "typed": None}
        when = bw.inat_utc(m.get("date", ""), m.get("time", ""))
        if kind == "xc":
            tier = tl.tier(tl.signals(m.get("remarks", "")))
            hour = tl.hour(m.get("time"))
            why = ("tier " + tier if tier != "A" else "no time" if hour is None or not wc.full_date(row["date"])
                   else None)
            row.update(cache="xc", utc=None, hour=hour)
        elif when is not None:
            why = ("obscured" if m.get("obscured") == "True" else "captive" if m.get("captive") == "True" else None)
            row.update(cache="inat", utc=when)
        else:
            hour = tl.hour(m.get("time"))
            why = ("obscured" if m.get("obscured") == "True" else "captive" if m.get("captive") == "True"
                   else "no time" if hour is None or not wc.full_date(row["date"]) else None)
            row.update(cache="xc", utc=None, hour=hour)          # a local clock time: converted per station
        row["why"] = why or ("no coordinates" if lat is None or lon is None else None)
        out.append(row)
    return out


def r15_labels(rows):
    """Label the candidate rows in place with build_wx.label; returns the station-years still missing."""
    bw, wc = _wx()
    bw.check_offset()
    keys, unit_key = bw.fold1_train_keys()
    for r in rows:
        if r["why"] is None and unit_key(r["unit"]) in keys:
            r["why"] = "unit is a fold-1 train recordist"
    return bw.label(rows, wc.Stations(), wc.Hourly())


# ----------------------------------------------------------------------------- commands

def ensure_meta(name, folder, kind, manifest):
    """The cache's meta_rows.csv rows, made with data/cache_meta.py when the cache has none (xc and inat kinds)."""
    p = Path(folder) / "meta_rows.csv"
    if p.exists():
        return read_csv(p)
    if kind == "ba":                           # cache_meta has no BioAcoustica kind: the thermometer is typed
        ids = [r["recording_id"] for r in read_csv(Path(folder) / "records.csv")]
        raw = {r["recording_id"]: r for r in read_csv(manifest)}
        out = []
        for i in ids:
            m = raw.get(i, {})
            t = ba_thermometer(m)
            out.append({"recording_id": i, "date": m.get("date", ""), "time": m.get("time", ""),
                        "lat": m.get("lat", ""), "lon": m.get("lon", ""), "country": m.get("country", ""),
                        "temperature_c": "" if t is None else f"{t:g}", "temperature_from": "" if t is None
                        else "source"})
        return out
    import cache_meta
    return cache_meta.build(folder, manifest, kind)


def write_meta(folder, rows):
    cols = list(rows[0].keys())
    cols += [c for c in LABEL_COLUMNS if c not in cols]
    with open(Path(folder) / "meta_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cmd_label(a):
    read = read_table(REMARK_READ)
    paper = read_table(PAPER_TABLE, detail="source")
    report, missing_all = {}, set()
    for name, (folder, kind, manifest) in CACHES.items():
        if not (Path(folder) / "records.csv").exists():
            continue
        meta = ensure_meta(name, folder, kind, manifest)
        raw = {r["recording_id"]: r for r in read_csv(manifest)}
        if name in ("inat", "xc"):
            station = r15_existing(name)
        else:
            cands = r15_candidates(name, folder, kind, manifest)
            missing_all |= r15_labels(cands)
            station = {r["id"]: (r["label"], f"R15 station {r['km']} km") for r in cands if r["why"] is None}
        out = []
        for row in meta:
            rid = row["recording_id"]
            lab = label_row(row, raw.get(rid, {}), kind, read.get(rid), station.get(rid), paper.get(rid))
            out.append({**{k: v for k, v in row.items() if k not in LABEL_COLUMNS}, **lab})
        write_meta(folder, out)
        n_date = sum(bool(r.get("date") and r.get("time") and r.get("lat") and r.get("lon")) for r in out)
        report[name] = {"rows": len(out), "typed": sum(bool(r.get("temperature_c")) for r in out),
                        "labels": dict(Counter(r["label_kind"] for r in out if r["label_kind"])),
                        "date_time_place": n_date}
    report["station_years_missing"] = len(missing_all)
    if missing_all:
        LABELS.mkdir(parents=True, exist_ok=True)
        (LABELS / "fetch_stations.txt").write_text("".join(f"{y} {s}\n" for s, y in sorted(missing_all)))
    print(json.dumps(report, indent=1))


def cmd_review(a):
    """Remarks the parser leaves ambiguous, for a reader: data/.cache/labels/review.csv (holds no names)."""
    rows = []
    for name, (folder, kind, manifest) in CACHES.items():
        if not (Path(folder) / "meta_rows.csv").exists():
            continue
        meta = {r["recording_id"]: r for r in read_csv(Path(folder) / "meta_rows.csv")}
        for r in read_csv(manifest):
            mr = meta.get(r["recording_id"])
            if mr is None or (mr.get("temperature_c") or "").strip() or mr.get("label_kind") in ("typed_field",
                                                                                                "remark_explicit"):
                continue
            text = " | ".join(r.get(c, "") for c in TEXT_FIELDS.get(kind, ()))
            p = parse_remark(text)
            if p["status"] == "ambiguous":
                rows.append({"cache": name, "recording_id": r["recording_id"], "country": r.get("country", ""),
                             "detail": p["detail"], "text": re.sub(r"\s+", " ", text)[:600]})
    LABELS.mkdir(parents=True, exist_ok=True)
    with open(LABELS / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cache", "recording_id", "country", "detail", "text"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} remarks to read: {LABELS / 'review.csv'}")


def cmd_compare(a):
    """The parser on remarks that also have a typed value: xeno-canto train rows only (fold-1 train through the
    split file, and the expansion's xeno-canto rows); no val or test row is opened past its id."""
    import dedup
    split = {r["recording_id"]: r["split"] for r in read_csv(HERE / "splits" / "exp1_fold1.csv")}
    dedup.guard_locked(HERE / "records.csv", {i for i, p in split.items() if p == "train"})
    pairs = []
    for path, keep in ((HERE / "records.csv", lambda rid: split.get(rid) == "train"),
                       (EXP / "xc" / "records.csv", lambda rid: rid not in split)):
        csv.field_size_limit(sys.maxsize)
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            head = next(rd)
            i_id, i_t, i_r = head.index("recording_id"), head.index("temperature_c"), head.index("remarks")
            for r in rd:
                if not keep(r[i_id]):
                    continue                          # skipped before its temperature is looked at
                if not r[i_t].strip():
                    continue
                p = parse_remark(r[i_r])
                pairs.append((float(r[i_t]), p))
    exp = [(t, p["value"]) for t, p in pairs if p["status"] == "explicit"]
    diffs = [abs(t - v) for t, v in exp]
    out = {"typed_rows": len(pairs), "status": dict(Counter(p["status"] for _, p in pairs)),
           "explicit_vs_typed": {"n": len(exp), "mae": round(statistics.mean(diffs), 3) if diffs else None,
                                 "within_0.5": sum(d <= 0.5 for d in diffs), "within_1": sum(d <= 1 for d in diffs),
                                 "over_2": sum(d > 2 for d in diffs)}}
    print(json.dumps(out, indent=1))
    return out


def cmd_fetch_stations(a):
    """Station-years a list names ("year station" per line), from data.meteostat.net behind the host check."""
    import fetch_common as fc
    import source_policy as sp
    todo = [x.split() for x in (a.list or LABELS / "fetch_stations.txt").read_text().splitlines()]
    todo = [x for x in todo if len(x) == 2]
    v = sp.check_host("data.meteostat.net", ("/hourly/2020/00000.csv.gz",))
    if not v.allowed:
        raise SystemExit(f"D41 data.meteostat.net: {v.reasons}")
    bw, wc = _wx()
    wc.HOURLY.mkdir(parents=True, exist_ok=True)
    lim = fc.MinInterval(max(1.1, v.interval_s))
    log = wc.RAW / "fetch.log"
    done = {tuple(x.split()[:2]) for x in log.read_text().splitlines()} if log.exists() else set()
    import urllib.error
    import urllib.request
    failed = 0
    for y, s in todo:
        if not (re.fullmatch(r"\d{4}", y) and re.fullmatch(r"[A-Za-z0-9]+", s)) or (y, s) in done:
            continue
        dst = wc.HOURLY / f"{y}_{s}.csv.gz"
        if dst.exists():
            continue
        lim.wait()
        req = urllib.request.Request(f"https://data.meteostat.net/hourly/{y}/{s}.csv.gz", headers={"User-Agent": fc.UA})
        try:
            with fc.opener(("data.meteostat.net",)).open(req, timeout=60) as r:
                dst.with_suffix(".part").write_bytes(r.read())
            dst.with_suffix(".part").rename(dst)
            code = 200
        except urllib.error.HTTPError as e:
            if e.code != 404:                         # a refusal: stop, and leave the station-year unlogged
                raise SystemExit(f"data.meteostat.net answers {e.code} for {y} {s}")
            code = 404
        except (urllib.error.URLError, TimeoutError) as e:
            failed += 1
            if failed >= 5:
                raise SystemExit(f"5 requests without an answer ({type(e).__name__})")
            continue
        failed = 0
        with open(log, "a") as f:
            f.write(f"{y} {s} {code}\n")
    print(f"{len(todo)} station-years asked")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("label", "review", "compare", "fetch-stations"))
    ap.add_argument("--list", type=Path, help="fetch-stations: another list of station-years")
    a = ap.parse_args(argv)
    {"label": cmd_label, "review": cmd_review, "compare": cmd_compare, "fetch-stations": cmd_fetch_stations}[a.cmd](a)


if __name__ == "__main__":
    main()
