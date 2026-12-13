"""python -m chirp_thermometer FILE [--top N] [--release DIR]: prints the reading of one local audio file as JSON.

Exit status 0 with a reading, 1 with {"reading": null, "reason": code}, 2 for a wrong call or a missing release.
"""
import argparse
import json
import sys

from .reading import predict


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chirp_thermometer",
                                 description="Species and temperature from one recording of a singing insect.")
    ap.add_argument("file", help="path of a local audio file")
    ap.add_argument("--top", type=int, default=5, help="how many species to list (default 5)")
    ap.add_argument("--release", help="release folder (default: the repository's data/.cache/release/v1)")
    a = ap.parse_args(argv)
    try:
        out = predict(a.file, top=a.top, release=a.release)
    except (FileNotFoundError, ValueError) as stop:
        ap.error(str(stop))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 1 if "reason" in out else 0


if __name__ == "__main__":
    sys.exit(main())
