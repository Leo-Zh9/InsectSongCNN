"""Build the ECOSoundSet cache (same layout as the v3 cache) from ECO spectrogram shards.

    uv run --offline python -m model.cache_eco

Input: data/.cache/eco/spectrograms/ and its clips.csv, written by data/prepare_data.py run on
data/.cache/eco/records.csv; the ECO split (eco_part) from that records file. ECO-train becomes the cache's
"train" part and ECO-test its "val" part (finetune_eco.Joint renames it eco_test). Song windows by the same rule
as v3 (model.data.clip_windows). Recordings without a song window are left out, as in v3.

After the build, meta.json's standardisation is replaced by v3's (its own is kept under "norm_eco"), so ECO
windows are scaled exactly as v3's training windows were.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import cache_v3  # noqa: E402
from model import data as md  # noqa: E402

ECO = ROOT / "data" / ".cache" / "eco"
SPECTRO = ECO / "spectrograms"
CLIPS = ECO / "clips.csv"
RECORDS = ECO / "records.csv"
OUT = ECO / "v3"
V3_META = cache_v3.OUT / "meta.json"


def eco_plan(clips=CLIPS, records=RECORDS):
    part = {r["recording_id"]: ("train" if r["eco_part"] == "train" else "val")
            for r in csv.DictReader(open(records, encoding="utf-8"))}
    wins = md.clip_windows(clips)
    stored, native = {}, {}
    for r in csv.DictReader(open(clips)):
        stored.setdefault(r["recording_id"], []).append((int(r["shard"]), int(r["index"])))
        native.setdefault(r["recording_id"], set()).add(int(r["native_sr"]))
    plan = []
    for p in ("train", "val"):
        for rid in sorted(k for k in part if part[k] == p and wins.get(k, {}).get("song")):
            if len(native[rid]) != 1:
                raise SystemExit(f"{rid} has native rates {sorted(native[rid])}")
            plan.append({"recording_id": rid, "part": p, "stored": stored[rid],
                         "song": [(s, i) for s, i, _ in wins[rid]["song"]], "native_sr": native[rid].pop()})
    return plan


def use_v3_norm(out, v3_meta=V3_META):
    meta = json.loads((Path(out) / "meta.json").read_text())
    v3 = json.loads(Path(v3_meta).read_text())
    if "norm_eco" not in meta:
        meta["norm_eco"] = meta["norm"]
    meta["norm"] = v3["norm"]
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=cache_v3.WORKERS)
    a = ap.parse_args(argv)
    plan = eco_plan()
    print(f"{sum(p['part'] == 'train' for p in plan)} train and {sum(p['part'] == 'val' for p in plan)} "
          f"test recordings with song windows", flush=True)
    source = {"eco_clips_sha256": cache_v3._sha(CLIPS.read_bytes()),
              "eco_records_sha256": cache_v3._sha(RECORDS.read_bytes())}
    cache_v3.build(a.out, SPECTRO, plan, source, workers=a.workers)
    use_v3_norm(a.out)


if __name__ == "__main__":
    main()
