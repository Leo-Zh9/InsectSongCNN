"""The fold-1 test cache: the scored test recordings' song windows, built exactly as model/cache_v3.py builds val.

    uv run --offline python -I experiments/final_test/build_test_cache.py

Writes data/.cache/v3_test/ (git-ignored). Same clips snapshot (model.score_flagship.CLIPS), song rule, stored
windows, p10 backgrounds and pooling as data/.cache/v3/. Its rows carry part "val", the held-out part
model.flagship.Cache reads; the folder holds fold-1 test and nothing else. Its per-channel statistics are the train
ones of data/.cache/v3/meta.json, equal to the release's norm.json. Reads no temperature and no species. Runs only
once data/TEST_LOCK is gone.
"""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model import baselines, cache_v3, data as md, score_flagship as sf  # noqa: E402

OUT = ROOT / "data/.cache/v3_test"
SPLIT = "exp1_fold1"


def test_plan():
    baselines.check_lock("test")
    split = {r["recording_id"]: r["split"] for r in csv.DictReader(open(md.SPLITS / f"{SPLIT}.csv"))}
    scored = [k for k in md.scored_ids(SPLIT, "test") if split.get(k) == "test"]
    wins = md.clip_windows(sf.CLIPS)
    stored, native = {}, {}
    for r in csv.DictReader(open(sf.CLIPS)):
        stored.setdefault(r["recording_id"], []).append((int(r["shard"]), int(r["index"])))
        native.setdefault(r["recording_id"], set()).add(int(r["native_sr"]))
    plan = []
    for rid in sorted(k for k in scored if wins.get(k, {}).get("song")):
        if len(native[rid]) != 1:
            raise SystemExit(f"{rid} has native rates {sorted(native[rid])} in the clips snapshot")
        plan.append({"recording_id": rid, "part": "val", "stored": stored[rid],
                     "song": [(s, i) for s, i, _ in wins[rid]["song"]], "native_sr": native[rid].pop()})
    return plan


def main():
    plan = test_plan()
    train_norm = json.loads((cache_v3.OUT / "meta.json").read_text())["norm"]
    cache_v3.norm_stats = lambda *a, **k: train_norm
    source = {"split": SPLIT, "part": "test (rows tagged val)", "clips": str(sf.CLIPS.relative_to(ROOT)),
              "clips_sha256": cache_v3._sha(sf.CLIPS.read_bytes())}
    print(f"{len(plan)} fold-1 test recordings with song windows")
    cache_v3.build(OUT, cache_v3.SPECTRO, plan, source)


if __name__ == "__main__":
    main()
