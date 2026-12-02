"""Find recordings that hold the same audio under different XC numbers (bug hunt B4).

Audio is not kept, so the check runs on what is stored:
- identical: the same sha256_44k in decoded.csv (the first 60 s at 44.1 kHz, sample for sample);
- truncated: every stored window of the shorter recording is byte-identical to a window of
  the longer one at one constant window offset (windows are 5 s, contiguous from 0 s, so a
  copy cut at the same start lines up window for window). Windows that are mostly digital
  silence are not used to propose a match, since silence is identical everywhere.
A re-encoded copy (different samples) is not caught.

Writes data/duplicates.csv: set_id, recording_id, kind, offset_windows, n_windows.
Run from the repo root (reads every stored spectrogram window once, a few minutes):

    python3 data/find_duplicates.py
"""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPECTRO = HERE / "spectrograms"
OUT = HERE / "duplicates.csv"
SILENT = 0.5            # digital_silence_frac above this: not used to propose a match


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, i):
        self.parent.setdefault(i, i)
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def window_hashes(clips):
    """recording_id -> [(window number, hash, silent)] in time order."""
    by_shard = defaultdict(list)
    for r in clips:
        by_shard[int(r["shard"])].append(r)
    out = defaultdict(list)
    for shard in sorted(by_shard):
        spec = np.load(SPECTRO / f"spec_{shard:05d}.npy", mmap_mode="r")
        for r in by_shard[shard]:
            h = hashlib.blake2b(np.ascontiguousarray(spec[int(r["index"])]).tobytes(), digest_size=16).hexdigest()
            out[r["recording_id"]].append((int(round(float(r["start_s"]) / 5)), h,
                                           float(r["digital_silence_frac"]) > SILENT))
    for v in out.values():
        v.sort()
    return out


def truncated_pairs(wins):
    """(short, long, offset) where every window of `short` equals window w + offset of `long`."""
    owners = defaultdict(set)
    for k, v in wins.items():
        for w, h, silent in v:
            if not silent:
                owners[h].add(k)
    cands = {tuple(sorted(s)) for s in owners.values() if len(s) > 1}
    pairs = set()
    for c in cands:
        for i, a in enumerate(c):
            for b in c[i + 1:]:
                short, long_ = (a, b) if len(wins[a]) <= len(wins[b]) else (b, a)
                hs = [h for _, h, _ in wins[short]]
                hl = [h for _, h, _ in wins[long_]]
                for off in range(len(hl) - len(hs) + 1):
                    if hl[off:off + len(hs)] == hs:
                        pairs.add((short, long_, off))
                        break
    return sorted(pairs)


def main():
    decoded = list(csv.DictReader(open(HERE / "decoded.csv")))
    clips = list(csv.DictReader(open(HERE / "clips.csv")))
    uf = UnionFind()
    kind, offset = {}, {}
    by_sha = defaultdict(list)
    for d in decoded:
        by_sha[d["sha256_44k"]].append(d["recording_id"])
    for ids in by_sha.values():
        for k in ids[1:]:
            uf.union(k, ids[0])
            kind[k] = kind[ids[0]] = "identical"
    wins = window_hashes(clips)
    pairs = truncated_pairs(wins)
    for short, long_, off in pairs:
        same = uf.find(short) == uf.find(long_)
        uf.union(short, long_)
        if not same:
            kind.setdefault(long_, "truncated")
            kind[short] = "truncated"
            offset[short] = off
    sets = defaultdict(list)
    for k in kind:
        sets[uf.find(k)].append(k)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "recording_id", "kind", "offset_windows", "n_windows"])
        for i, members in enumerate(sorted(sorted(v) for v in sets.values())):
            for k in members:
                w.writerow([i, k, kind[k], offset.get(k, 0), len(wins.get(k, []))])
    print(f"{len(sets)} duplicate sets, {len(kind)} recordings "
          f"({sum(1 for v in kind.values() if v == 'identical')} identical, "
          f"{sum(1 for v in kind.values() if v == 'truncated')} in truncated pairs)")


if __name__ == "__main__":
    main()
