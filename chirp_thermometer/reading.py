"""One recording -> its reading: the likeliest species and the temperature, as a plain dict.

predict(path) takes the path of a local audio file and nothing else about the recording: no place, no date, no
address. A reading holds
- species: the `top` likeliest, each with name, family and probability (the mean over the naming members);
- temperature_c: the mean over the temperature seeds, in degC;
- low_confidence: True when the likeliest species sits under LOW_CONFIDENCE;
- song_windows: the 5 s windows that pass the song rule, and read_seconds: the audio read;
- warnings: lossy_source (a codec that discards sound), rate_under_44100 (a native rate no training recording
  has), first_60_s_only (the file runs longer than the 60 s read), ffmpeg_version_differs (the ffmpeg at hand is
  not the one the release's manifest names, so a lossy file can decode to other samples).
A file that gives no reading returns {"reading": None, "reason": code}: not_a_file, no_ffmpeg, unreadable,
rate_above_cap, too_short, no_song. A release folder that does not load raises ValueError, naming files by name only.
"""
import functools
from pathlib import Path

import numpy as np

from . import fetch, frontend, network

DEFAULT_RELEASE = Path(__file__).resolve().parents[1] / "data" / ".cache" / "release" / "v1"
LOW_CONFIDENCE = 0.5
REASONS = ("not_a_file", "no_ffmpeg", "unreadable", "rate_above_cap", "too_short", "no_song")
WARNINGS = ("lossy_source", "rate_under_44100", "first_60_s_only", "ffmpeg_version_differs")
COMPANDED = ("pcm_mulaw", "pcm_alaw")


@functools.lru_cache(maxsize=2)
def _load(folder, manifest_sha):
    try:
        return network.Release(folder)
    except ValueError:
        raise
    except Exception as stop:
        missing = getattr(stop, "filename", None)
        what = f"lacks {Path(missing).name}" if missing else "does not load"
        raise ValueError(f"the release folder {what}") from None


def load(release=None):
    """The release in folder `release`, kept between calls. With None: the repository's own folder when it holds a
    release, else the Hugging Face copy in the local cache, fetched on first use (fetch.py)."""
    if release is not None:
        folder = Path(release)
    elif (DEFAULT_RELEASE / "manifest.json").is_file():
        folder = DEFAULT_RELEASE
    else:
        folder = fetch.release_folder()
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("no release folder with a manifest.json: pass release=DIR")
    return _load(str(folder.resolve()), network.sha256_file(manifest))


def warnings(got, release):
    out = []
    if got["codec"] in COMPANDED or not frontend.lossless(got["codec"]):
        out.append("lossy_source")
    if got["native_rate_hz"] < frontend.SR:
        out.append("rate_under_44100")
    source = got["source_seconds"]
    if source > frontend.MAX_S + 0.01 if source is not None else got["read_seconds"] >= frontend.MAX_S:
        out.append("first_60_s_only")
    if frontend.ffmpeg_version() != release.manifest.get("versions", {}).get("ffmpeg"):
        out.append("ffmpeg_version_differs")
    return out


def predict(path, top=5, release=None):
    """The reading of the audio file at `path` from the release in folder `release`, or the reason for none."""
    if not isinstance(top, int) or isinstance(top, bool) or top < 1:
        raise ValueError("top is a whole number from 1")
    rel = load(release)
    try:
        frontend.ffmpeg_version()
        got = frontend.prepare(path)
    except frontend.NoReading as stop:
        return {"reading": None, "reason": stop.reason}
    out = rel.read(got["spec"], got["env"], got["mask"], got["cont"])
    p = out["probabilities"]
    best = np.argsort(-p, kind="stable")[:top]
    return {"species": [{"name": rel.species[i], "family": rel.family[i], "probability": round(float(p[i]), 6)}
                        for i in best],
            "temperature_c": round(out["temperature"], 4),
            "low_confidence": bool(p[best[0]] < LOW_CONFIDENCE),
            "song_windows": got["song_windows"],
            "read_seconds": round(got["read_seconds"], 2),
            "warnings": warnings(got, rel)}
