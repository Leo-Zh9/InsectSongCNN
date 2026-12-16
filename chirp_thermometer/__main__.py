"""chirp-thermometer FILE [--top N] [--release DIR] | --species: prints the reading of one local audio file as JSON.

Exit status 0 with a reading, 1 with {"reading": null, "reason": code}, 2 for a wrong call or a missing release.
"""
import argparse
import json
import sys

from .reading import load, predict


def main(argv=None):
    ap = argparse.ArgumentParser(prog="chirp-thermometer",
                                 description="Species and air temperature from one recording of a singing insect. "
                                             "The first run fetches the weights (533 MB) from Hugging Face.")
    ap.add_argument("file", nargs="?", help="path of a local audio file (WAV or FLAC best; the first 60 s are read)")
    ap.add_argument("--top", type=int, default=5, help="how many species to list (default 5)")
    ap.add_argument("--release", help="release folder (default: the repository's own, else the local cache)")
    ap.add_argument("--species", action="store_true", help="list the 203 species classes and exit")
    a = ap.parse_args(argv)
    if a.species:
        try:
            rel = load(a.release)
        except (FileNotFoundError, ValueError) as stop:
            ap.error(str(stop))
        for name, family in zip(rel.species, rel.family):
            print(f"{name}\t{family}")
        return 0
    if a.file is None:
        ap.error("give the path of an audio file, or --species")
    try:
        out = predict(a.file, top=a.top, release=a.release)
    except (FileNotFoundError, ValueError) as stop:
        ap.error(str(stop))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 1 if "reason" in out else 0

if __name__ == "__main__":
    sys.exit(main())
