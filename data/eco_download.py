"""Stream the ECOSoundSet "Whole recordings" archives and keep only the files in data/.cache/eco/wanted.txt.

    python3 -I data/eco_download.py [--workers 2]

Archives are never stored: each is read once over HTTPS through gzip and tar, its MD5 is checked against
Zenodo's while it streams, and only wanted regular files are written (by base name) to data/.cache/eco/audio/.
An archive whose MD5 does not match is reported and not marked done. Done archives are listed in
data/.cache/eco/audio/DONE and skipped on a rerun. Source: Zenodo record 18636037 (CC BY-NC 4.0).
"""
import argparse
import hashlib
import http.client
import json
import os
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ECO = HERE / ".cache" / "eco"
AUDIO = ECO / "audio"
RECORD = "https://zenodo.org/api/records/18636037"
CHUNK = 1 << 20
TIMEOUT_S = 120
MAX_RETRIES = 200


class Hashing:
    """A read-only HTTPS stream that hashes and counts what passes through. A stalled or dropped connection is
    reopened with a Range request from the next byte, so the gzip and tar readers above never see the break."""

    def __init__(self, url, label, size):
        self.url, self.md5, self.n, self.label, self.size, self.t0 = url, hashlib.md5(), 0, label, size, time.time()
        self.next_report, self.raw, self.retries = 0, None, 0
        self._open()

    def _open(self):
        headers = {"User-Agent": "research-download/1.0"}
        if self.n:
            headers["Range"] = f"bytes={self.n}-"
        r = urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=TIMEOUT_S)
        if self.n and r.status != 206:
            raise RuntimeError(f"{self.label}: server ignored the Range request (status {r.status})")
        self.raw = r

    def _raw_read(self, n):
        while True:
            try:
                return self.raw.read(n)
            except (OSError, http.client.HTTPException) as e:
                self.retries += 1
                if self.retries > MAX_RETRIES:
                    raise
                print(f"{self.label}: {type(e).__name__} at {self.n / 1e9:.2f} GB; reconnecting "
                      f"(retry {self.retries})", flush=True)
                try:
                    self.raw.close()
                except Exception:
                    pass
                time.sleep(min(60, 5 * self.retries))
                try:
                    self._open()
                except (OSError, http.client.HTTPException):
                    continue

    def read(self, n=-1):
        want = n if n and n > 0 else CHUNK
        b = self._raw_read(want)
        if not b and self.n < self.size:            # the server closed early: resume from here
            self.raw.close()
            self._open()
            b = self._raw_read(want)
        self.md5.update(b)
        self.n += len(b)
        if self.n >= self.next_report:
            mb_s = self.n / 1e6 / max(time.time() - self.t0, 1e-6)
            print(f"{self.label}: {self.n / 1e9:.1f} / {self.size / 1e9:.1f} GB, {mb_s:.0f} MB/s", flush=True)
            self.next_report += 2_000_000_000
        return b


def archives():
    with urllib.request.urlopen(RECORD, timeout=60) as r:
        files = json.load(r)["files"]
    return sorted((f for f in files if f["key"].startswith("Whole recordings")), key=lambda f: f["key"])


def one(f, wanted, done_path):
    try:
        return _one(f, wanted, done_path)
    except Exception as e:                  # one archive failing must not stop the others
        print(f"{f['key']}: FAILED {type(e).__name__}: {e}", flush=True)
        return f["key"], 0, False


def _one(f, wanted, done_path):
    label = f["key"]
    kept = 0
    h = Hashing(f["links"]["self"], label, f["size"])
    if True:
        with tarfile.open(fileobj=h, mode="r|gz") as tar:
            for m in tar:
                name = os.path.basename(m.name)
                if not m.isreg() or name not in wanted or name in (".", "..") or "/" in name:
                    continue
                if (AUDIO / name).exists() and (AUDIO / name).stat().st_size == m.size:
                    kept += 1               # kept by an earlier run; the stream still passes over it
                    continue
                src = tar.extractfile(m)
                tmp = AUDIO / (name + ".part")
                with open(tmp, "wb") as out:
                    while True:
                        b = src.read(CHUNK)
                        if not b:
                            break
                        out.write(b)
                tmp.replace(AUDIO / name)
                kept += 1
        while h.read(CHUNK):          # drain any tail so the MD5 covers the whole file
            pass
    h.raw.close()
    got, want = h.md5.hexdigest(), f["checksum"].split(":", 1)[1]
    if h.n != f["size"] or got != want:
        print(f"{label}: CHECK FAILED ({h.n} bytes, md5 {got}, expected {f['size']} / {want})", flush=True)
        return label, kept, False
    with open(done_path, "a") as d:
        d.write(label + "\n")
    print(f"{label}: done, {kept} files kept, md5 ok", flush=True)
    return label, kept, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    AUDIO.mkdir(parents=True, exist_ok=True)
    wanted = {l.strip() for l in (ECO / "wanted.txt").read_text().splitlines() if l.strip()}
    done_path = AUDIO / "DONE"
    done = set(done_path.read_text().split("\n")) if done_path.exists() else set()
    todo = [f for f in archives() if f["key"] not in done]
    print(f"{len(wanted)} wanted files; {len(todo)} archives to stream", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda f: one(f, wanted, done_path), todo))
    have = {p.name for p in AUDIO.glob("*") if p.name in wanted}
    print(f"have {len(have)} of {len(wanted)} wanted files; missing e.g. {sorted(wanted - have)[:5]}", flush=True)
    sys.exit(0 if all(ok for _, _, ok in results) else 1)


if __name__ == "__main__":
    main()
