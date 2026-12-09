"""Raw audio and a manifest for BioAcoustica (bio.acousti.ca), the Natural History Museum tape collection.

The listing is the set of public tables data/source_survey.py already holds under
data/.cache/sourcing/bioacoustica/ (recordings.csv, details.csv, taxa.txt, copied from
github.com/BioAcoustica/audioblast_ingest). bio.acousti.ca itself is not called; the files sit on
files.audioblast.org.

    uv run --offline python -I data/fetch_bioacoustica.py list       # tables -> listing.csv
    uv run --offline python -I data/fetch_bioacoustica.py size       # bytes to fetch (the table's own sizes)
    uv run --offline python -I data/fetch_bioacoustica.py download [budget=GB] [floor=GB]   # resumable
    uv run --offline python -I data/fetch_bioacoustica.py manifest   # listing.csv + state.jsonl -> records.csv
    uv run --offline python -I data/fetch_bioacoustica.py summary

Listed: every Orthoptera recording. Fetched: a recording that maps to a class species or carries a
thermometer reading (start or end), whose licence is CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA, and whose
author and rights holder are not a fold-1 val or test recordist. A single file over 1 GB is listed and not
fetched. The temperature fields are copied as the source gives them, never parsed. `download` takes an optional size budget in GB (see plan()) and an optional
free-disk floor in GB (default 80). Writes only under data/.cache/bioacoustica/.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_common as fc  # noqa: E402

TABLES = HERE / ".cache" / "sourcing" / "bioacoustica"
OUT = HERE / ".cache" / "bioacoustica"
MEDIA_HOSTS = ("files.audioblast.org",)
ORGANISATION = re.compile(r"museum|society|press|university|singing insects|institut|library|archive", re.IGNORECASE)
THERMOMETER = re.compile(r"thermomet|temperat", re.IGNORECASE)
UNCERTAIN = re.compile(r"\?|\bcf\b|\baff\b|\bsp\b|\bnr\b", re.IGNORECASE)
GIANT_BYTES = 10**9

COLUMNS = fc.COMMON_COLUMNS + [
    "ba_id", "title", "taxon_rank", "author", "temperature_start", "temperature_end", "temperature_unit",
    "temperature_where", "humidity_start", "humidity_end", "humidity_unit", "substrate_cage", "biotic_factors",
    "air_movement", "light", "verbatim_species", "description", "project", "microphone_distance", "device",
    "locality", "listed_type", "listed_bytes", "listed_sample_rate", "listed_channels", "listed_duration_s",
    "gbif_species", "details"]


def read_tables():
    taxa = {t["taxon"]: t for t in csv.DictReader(open(TABLES / "taxa.txt", encoding="utf-8"))}
    recs = list(csv.DictReader(open(TABLES / "recordings.csv", encoding="utf-8")))
    details = defaultdict(list)
    for d in csv.DictReader(open(TABLES / "details.csv", encoding="utf-8")):
        if d["type"] == "recordings":
            details[d["id"]].append((d["name"], d["value"], d["unit"]))
    return taxa, recs, details


def in_orthoptera(name, taxa):
    """source_survey.bioacoustica: walk the parents of a taxon up to the order."""
    seen = 0
    while name in taxa and seen < 30:
        if name == "Orthoptera":
            return True
        name, seen = taxa[name]["parent_taxon"], seen + 1
    return name == "Orthoptera"


def binomial(name, taxa):
    """Genus and species epithet of a species or subspecies entry ('Chorthippus Glyptobothrus brunneus' is
    genus, subgenus, species); '' for higher ranks. As in source_survey.bioacoustica."""
    t = taxa.get(name)
    if not t or t["Rank"] not in ("Species", "Subspecies"):
        return ""
    u = [t[f"Unit name {i}"] for i in (1, 2, 3, 4) if t[f"Unit name {i}"]]
    if t["Rank"] == "Subspecies":
        u = u[:-1]
    return f"{u[0]} {u[-1]}" if len(u) >= 2 else ""


def family_of(name, taxa):
    seen = 0
    while name in taxa and seen < 30:
        if taxa[name]["Rank"] == "Family":
            return name
        name, seen = taxa[name]["parent_taxon"], seen + 1
    return ""


def recordist_key(author, rights_holder, known_keys=()):
    """Who made the recording, as a key: the author when given, else the rights holder. A person becomes
    surname and first initial; an organisation keeps its whole name key."""
    who = author or rights_holder
    if not who:
        return ""
    if ORGANISATION.search(who):
        return "org:" + fc.cs.name_key(who)
    return fc.credit_key(who, known_keys)


def held_check(held, author, rights_holder):
    """The strongest held-recordist reading over every person of the author and rights-holder credits."""
    best = ("", "", "")
    for credit in (author, rights_holder):
        for p in fc.split_credit(credit or ""):
            m = held.match(p)
            if m[0] == "held":
                return m
            if m[0] and not best[0]:
                best = m
    return best


def build_rows(recs, details, taxa, matches, classes, by_key, held, known):
    """One manifest row per Orthoptera recording. Pure: no network, no disk."""
    known_keys = set(known)
    rows = []
    for r in sorted((x for x in recs if in_orthoptera(x["taxon"], taxa)), key=lambda x: int(x["id"])):
        det = details.get(r["id"], [])
        first = {}
        for name, value, unit in det:
            first.setdefault(name, (value, unit))
        sp = binomial(r["taxon"], taxa)
        m = matches.get(sp) or {}
        mapped, how = fc.map_species(sp, classes, by_key, match=m) if sp else ("", "")
        lic = fc.licence_code(r["license"])
        verdict, held_name, rule = held_check(held, r["author"], r["rights_holder"])
        has_temp = bool(first.get("temperature_start", ("",))[0].strip()
                        or first.get("temperature_end", ("",))[0].strip())
        flags = []
        if has_temp:
            flags.append("temperature")
        if verdict == "held":
            flags.append("held_recordist")
        if verdict == "possible":
            flags.append("held_surname_other_person")
        if UNCERTAIN.search(r["taxon"]) or UNCERTAIN.search(first.get("verbatim_species", ("",))[0]):
            flags.append("uncertain_id")
        if r["NonSpecimen"]:
            flags.append(f"non_specimen:{fc.clean_text(r['NonSpecimen'])}")
        if not fc.host_ok(r["file"], MEDIA_HOSTS):
            status = "failed: media host not on the list"
        elif verdict == "held":
            status = "held_recordist"
        elif not fc.licence_ok(lic):
            status = "skipped_licence"
        elif not mapped and not has_temp:
            status = "skipped_not_class"
        elif int(r["size_raw"] or 0) > GIANT_BYTES:
            status = "skipped_over_1gb"
        else:
            status = "pending"
        who = r["author"] or r["rights_holder"]
        where = " | ".join(fc.clean_text(v) for n, v, _ in det
                           if n not in ("temperature_start", "temperature_end") and THERMOMETER.search(v))
        row = {
            "recording_id": f"BA{int(r['id'])}", "source": "bioacoustica",
            "source_record_url": r["info_url"], "media_url": r["file"],
            "species_source": r["taxon"], "species_mapped": mapped, "species_match": how,
            "genus": m.get("genus") or (sp.split()[0] if sp else ""),
            "family": m.get("family") or family_of(r["taxon"], taxa),
            "recordist": who, "recordist_key": recordist_key(r["author"], r["rights_holder"], known_keys),
            "date": r["Date"], "time": fc.clean_text(r["Time"]), "lat": r["lat"], "lon": r["lon"],
            "country": r["country"], "licence": lic, "licence_url": r["license"],
            "rights_holder": r["rights_holder"],
            "file_name": "", "bytes": "", "sha256": "", "format": "", "codec": "", "sample_rate": "",
            "channels": "", "bitrate": "", "duration_s": "",
            "status": status, "flags": ";".join(flags),
            "held_match": f"{verdict}: {held_name} ({rule})" if verdict else "",
            "known_recordist": fc.known_match(who, known) if who and not ORGANISATION.search(who) else "",
            "notes": "",
            "ba_id": r["id"], "title": fc.clean_text(r["Title"]), "taxon_rank": (taxa.get(r["taxon"]) or {}).get("Rank", ""),
            "author": r["author"],
            "temperature_start": first.get("temperature_start", ("", ""))[0],
            "temperature_end": first.get("temperature_end", ("", ""))[0],
            "temperature_unit": first.get("temperature_start", first.get("temperature_end", ("", "")))[1],
            "temperature_where": where,
            "humidity_start": first.get("humidity_start", ("", ""))[0],
            "humidity_end": first.get("humidity_end", ("", ""))[0],
            "humidity_unit": first.get("humidity_start", first.get("humidity_end", ("", "")))[1],
            "device": fc.clean_text(r["device"]), "locality": fc.clean_text(r["locality"]),
            "listed_type": r["type"], "listed_bytes": r["size_raw"], "listed_sample_rate": r["sample_rate"],
            "listed_channels": r["channels"], "listed_duration_s": r["Duration"],
            "gbif_species": m.get("species", ""),
            "details": json.dumps([[n, fc.clean_text(v), u] for n, v, u in det], ensure_ascii=False),
        }
        for k in ("substrate_cage", "biotic_factors", "air_movement", "light", "verbatim_species", "description",
                  "project", "microphone_distance"):
            row[k] = " | ".join(fc.clean_text(v) + (f" {u}" if u else "") for n, v, u in det if n == k)
        row["declared_type"] = r["type"]
        rows.append(row)
    return rows


def plan(rows, budget_bytes=None):
    """(ids to fetch, ids deferred) among pending rows, by the sizes the source lists.

    With no budget everything pending is fetched. With one, the order is: recordings that have a thermometer
    reading and map to a class species, smallest first; then every other pending recording, smallest first;
    files of 1 GB or more last. Rows are taken in that order until the next one would pass the budget; the
    rest are deferred (they stay pending in listing.csv, so a later run without a budget fetches them)."""
    pend = [r for r in rows if r["status"] == "pending"]
    if budget_bytes is None:
        return [r["recording_id"] for r in pend], []

    def order(r):
        size = int(r["listed_bytes"] or 0)
        both = "temperature" in r["flags"].split(";") and bool(r["species_mapped"])
        return (2 if size >= GIANT_BYTES else 0 if both else 1, size, r["recording_id"])
    take, defer, used, full = [], [], 0, False
    for r in sorted(pend, key=order):
        size = int(r["listed_bytes"] or 0)
        if not full and used + size <= budget_bytes:
            take.append(r["recording_id"])
            used += size
        else:
            full = True
            defer.append(r["recording_id"])
    return take, defer


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_list():
    OUT.mkdir(parents=True, exist_ok=True)
    classes, held, known = fc.load_project()
    taxa, recs, details = read_tables()
    names = {binomial(r["taxon"], taxa) for r in recs if in_orthoptera(r["taxon"], taxa)} - {""}
    matches = fc.gbif_matches(set(classes) | names, OUT / "gbif_match.json")
    by_key, unmatched, clash = fc.class_index(classes, matches)
    print(f"classes {len(classes)}, with a backbone key {len(by_key)}, unmatched {unmatched}, clashes {clash}")
    rows = build_rows(recs, details, taxa, matches, set(classes), by_key, held, known)
    fc.write_manifest(OUT / "listing.csv", COLUMNS + ["declared_type"], rows)
    pend = [r for r in rows if r["status"] == "pending"]
    print(json.dumps({
        "rows": len(rows), "status": Counter(r["status"] for r in rows),
        "match": Counter(r["species_match"] for r in rows),
        "on_class_species": sum(bool(r["species_mapped"]) for r in rows),
        "class_species": len({r["species_mapped"] for r in rows if r["species_mapped"]}),
        "pending_on_class": sum(bool(r["species_mapped"]) for r in pend),
        "pending_with_temperature": sum("temperature" in r["flags"].split(";") for r in pend),
        "pending_gb": round(sum(int(r["listed_bytes"] or 0) for r in pend) / 1e9, 2),
        "held": Counter(r["held_match"] for r in rows if r["held_match"]),
    }, indent=1, ensure_ascii=False))


def cmd_size():
    rows = read_csv(OUT / "listing.csv")
    pend = [r for r in rows if r["status"] == "pending"]

    def gb(v):
        return round(sum(int(r["listed_bytes"] or 0) for r in v) / 1e9, 2)
    cls = [r for r in pend if r["species_mapped"]]
    tmp = [r for r in pend if "temperature" in r["flags"].split(";")]
    print(json.dumps({"pending": len(pend), "pending_gb": gb(pend), "on_class_species": len(cls),
                      "on_class_species_gb": gb(cls), "with_temperature": len(tmp), "with_temperature_gb": gb(tmp),
                      "temperature_not_class_gb": gb([r for r in tmp if not r["species_mapped"]]),
                      "largest_mb": sorted(int(r["listed_bytes"] or 0) // 10**6 for r in pend)[-5:]}, indent=1))
    if len(sys.argv) > 2:
        take, defer = plan(rows, int(float(sys.argv[2]) * 10**9))            # size <GB>: preview a budget
        by = {r["recording_id"]: r for r in rows}
        print(json.dumps({"budget_gb": float(sys.argv[2]), "take": len(take), "take_gb": gb([by[i] for i in take]),
                          "defer": len(defer), "defer_gb": gb([by[i] for i in defer]),
                          "defer_with_temperature": sum("temperature" in by[i]["flags"].split(";") for i in defer),
                          "defer_on_class": sum(bool(by[i]["species_mapped"]) for i in defer),
                          "smallest_deferred_mb": min((int(by[i]["listed_bytes"] or 0) for i in defer),
                                                      default=0) // 10**6}, indent=1))


def cmd_manifest():
    listing = read_csv(OUT / "listing.csv")
    state = fc.load_state(OUT / "state.jsonl")
    deferred = set(json.loads((OUT / "deferred.json").read_text())) if (OUT / "deferred.json").exists() else set()
    rows = [fc.merge_state(r, state.get(r["recording_id"])) for r in listing]
    for r in rows:
        if r["status"] == "pending" and r["recording_id"] in deferred:
            r["status"] = "deferred_size_budget"
    fc.write_manifest(OUT / "records.csv", COLUMNS, rows)
    return rows


def cmd_download():
    listing = read_csv(OUT / "listing.csv")
    args = dict(a.split("=", 1) for a in sys.argv[2:])
    budget = int(float(args["budget"]) * 10**9) if "budget" in args else None
    floor = int(float(args.get("floor", fc.DISK_FLOOR_BYTES / 10**9)) * 10**9)
    take, defer = plan(listing, budget)
    (OUT / "deferred.json").write_text(json.dumps(defer))
    take = set(take)
    # one request start a second, two streams: the host is an archive server behind a proxy
    dl = fc.Downloader(OUT, MEDIA_HOSTS, workers=2, start_interval_s=1.0, max_bytes=GIANT_BYTES, floor_bytes=floor)
    dl.log(f"plan: {len(take)} to hold, {len(defer)} deferred, budget {budget}, disk floor {floor}")
    reason = dl.run([r for r in listing if r["recording_id"] in take])
    cmd_manifest()
    print(f"done: {dl.done} ok, {dl.failed} failed, {dl.bytes / 1e9:.2f} GB" + (f"; STOPPED: {reason}" if reason else ""))


def cmd_summary():
    rows = cmd_manifest()
    out = fc.summarize(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    temps = []
    for r in ok:
        for k in ("temperature_start", "temperature_end"):
            try:
                temps.append(float(r[k]))
            except ValueError:
                pass
    out["downloaded_with_temperature"] = sum(bool(r["temperature_start"].strip() or r["temperature_end"].strip())
                                             for r in ok)
    out["downloaded_with_temperature_start"] = sum(bool(r["temperature_start"].strip()) for r in ok)
    out["downloaded_with_temperature_on_class"] = sum(
        bool(r["species_mapped"]) and bool(r["temperature_start"].strip() or r["temperature_end"].strip()) for r in ok)
    out["temperature_range_as_numbers"] = [min(temps), max(temps)] if temps else None
    out["temperature_units"] = dict(Counter(r["temperature_unit"] for r in ok if r["temperature_start"].strip()))
    out["recordists_top"] = Counter(r["recordist"] for r in ok).most_common(10)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"list": cmd_list, "size": cmd_size, "download": cmd_download, "manifest": cmd_manifest,
     "summary": cmd_summary}.get(cmd, lambda: sys.exit(__doc__))()
