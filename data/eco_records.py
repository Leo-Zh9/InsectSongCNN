"""Pick the ECOSoundSet recordings used to fine-tune flagship v3, and split them by recordist.

    uv run --offline python data/eco_records.py

Input: data/.cache/eco/meta/recording_metadata.csv (ECOSoundSet, Zenodo 18636037, CC BY-NC 4.0), the study's
data/records.csv (recording id, species, recordist, date and place only; temperatures are never read), and the
species of flagship v3 (its last.pt).

A recording is kept when it holds exactly one species, that species is one v3 names, its sample rate is at
least 44.1 kHz, and its recordist is confirmed new: no part of the name matches anyone in records.csv after
create_splits.name_key, and no surname matches either. Also dropped: any recording sharing a date and species
with a records.csv recording within 5 km (a possible shared outing). Known recordists are dropped rather than slotted
into folds, so no locked-test or val person gains training data.

Split (fixed before any scoring): ECO-test = Forstmeier plus a seeded 25% draw of the other new recordists
except Massol (both large labellers stay apart; Massol trains). Everyone else is ECO-train.

Writes data/.cache/eco/records.csv (prepare_data's columns plus eco_part, air_c, substrate_c) and wanted.txt
(file names to keep from the archives). temperature_c holds the air temperature only; substrate is kept apart.
"""
import csv
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import create_splits as cs  # noqa: E402

ECO = HERE / ".cache" / "eco"
META = ECO / "meta" / "recording_metadata.csv"
AUDIO = ECO / "audio"
V3 = HERE / ".cache" / "flagship" / "v3_s0" / "last.pt"
MIN_SR = 44_100
SESSION_KM = 5
TEST_SHARE = 0.25
SEED = 0
FORCE_TEST = ("Wolfgang Forstmeier",)
FORCE_TRAIN = ("Elodie Massol",)
COLUMNS = ["recording_id", "species", "genus", "family", "temperature_c", "recordist", "date", "lat", "lon",
           "audio_url", "audio_format", "duration_s", "eligible", "eco_part", "file_name", "air_c", "substrate_c",
           "native_sr"]


def species2(s):
    t = re.split(r"[\s_]+", s.strip())
    return " ".join(t[:2]) if len(t) >= 2 else None


def name_keys(name):
    return {cs.name_key(p) for p in cs.JOINT.split(name) if p.strip()} | {cs.name_key(name)}


def surnames(name):
    out = set()
    for p in cs.JOINT.split(name):
        t = re.findall(r"[a-z]+", unicodedata.normalize("NFKD", p.translate(cs.SPELL)).encode("ascii", "ignore")
                       .decode().lower())
        if len(t) >= 2:
            out.add(t[-1])
    return out


def num(v):
    try:
        return float(str(v).replace(",", "."))
    except ValueError:
        return None


def model_species(path=V3):
    import torch
    return set(torch.load(path, map_location="cpu", weights_only=False)["info"]["species"]["species"])


def ours(path=cs.RECORDS):
    """The study's records without temperatures."""
    keep = ("recording_id", "species", "family", "recordist", "date", "lat", "lon")
    return [{k: r[k] for k in keep} for r in csv.DictReader(open(path, encoding="utf-8"))]


def select(eco, our, species):
    keys, sur = set(), set()
    session = {}
    for r in our:
        keys |= name_keys(r["recordist"])
        sur |= surnames(r["recordist"])
        session.setdefault((r["date"], r["species"]), []).append((num(r["lat"]), num(r["lon"])))
    family = {r["species"]: r["family"] for r in our}
    kept, why = [], Counter()
    for x in eco:
        sps = {species2(s) for s in x["recorded_species"].split(",") if species2(s)}
        if len(sps) != 1:
            why["not one species"] += 1
            continue
        sp = sps.pop()
        if sp not in species:
            why["species v3 does not name"] += 1
            continue
        a = x["author_name"]
        if not a.strip() or name_keys(a) & keys or surnames(a) & sur:
            why["recordist known or unverifiable"] += 1
            continue
        near = session.get((x["recording_date"], sp), [])
        la, lo = num(x["latitude"]), num(x["longitude"])
        if near and (la is None or any(p[0] is None or cs.km((la, lo), p) <= SESSION_KM for p in near)):
            why["possible shared outing"] += 1
            continue
        sr = num(x["sampling_rate"]) or 0
        if sr < MIN_SR:
            why["sample rate below 44.1 kHz"] += 1
            continue
        if not x["recording_file_name"].lower().endswith(".wav"):
            why["not wav"] += 1
            continue
        kept.append((x, sp, family[sp]))
    return kept, why


def split(people, seed=SEED):
    pool = sorted(p for p in people if p not in FORCE_TEST + FORCE_TRAIN)
    n = round(TEST_SHARE * len(pool))
    test = set(random.Random(seed).sample(pool, n)) | (set(FORCE_TEST) & set(people))
    return {p: ("test" if p in test else "train") for p in people}


def rows(kept, part):
    out = []
    for x, sp, fam in kept:
        air, sub = num(x["air_temperature"]), num(x["support_temperature"])
        dur = (num(x["duration_min"]) or 0) * 60 + (num(x["duration_sec"]) or 0)
        out.append({"recording_id": f"ECO{x['recording_id']}", "species": sp, "genus": sp.split()[0],
                    "family": fam, "temperature_c": "" if air is None else air, "recordist": x["author_name"],
                    "date": x["recording_date"], "lat": x["latitude"], "lon": x["longitude"],
                    "audio_url": str(AUDIO / x["recording_file_name"]), "audio_format": "audio/x-wav",
                    "duration_s": int(dur), "eligible": "True", "eco_part": part[x["author_name"]],
                    "file_name": x["recording_file_name"], "air_c": "" if air is None else air,
                    "substrate_c": "" if sub is None else sub, "native_sr": int(num(x["sampling_rate"]))})
    return out


def main():
    eco = list(csv.DictReader(open(META, encoding="utf-8-sig")))
    kept, why = select(eco, ours(), model_species())
    part = split({x["author_name"] for x, _, _ in kept})
    out = rows(kept, part)
    if len({r["file_name"] for r in out}) != len(out):
        raise SystemExit("two kept recordings share a file name")
    with open(ECO / "records.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(out)
    (ECO / "wanted.txt").write_text("".join(r["file_name"] + "\n" for r in out))
    for k, v in why.most_common():
        print(f"dropped, {k}: {v}")
    for p in ("train", "test"):
        sub = [r for r in out if r["eco_part"] == p]
        print(f"{p}: {len(sub)} recordings, {len({r['recordist'] for r in sub})} recordists, "
              f"{len({r['species'] for r in sub})} species, {sum(r['air_c'] != '' for r in sub)} with air temperature")
    print("test recordists:", sorted({r["recordist"] for r in out if r["eco_part"] == "test"}))


if __name__ == "__main__":
    main()
