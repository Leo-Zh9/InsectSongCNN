"""Checks model/cache_ext.py on small synthetic shards: the extra-cache contract (window shapes, one records
row per recording, part agreement, dev rows only in the cache named inat), the cap and the dev limit applied
in priority order after the song filter, the window drop list applied before both (flagged windows out of
the cache and out of the backgrounds, and the song rule re-applied against the unflagged background), the
temperature switch and its checks, the refusals (a recording listed twice in clips.csv, drop rows that match
no stored window), a tape with a span that does not start at 0 followed from the flag rows to the cached
windows, every cached row against a recompute, and that the same inputs give the same files.

    uv run --offline --with pytest pytest tests/test_cache_ext.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import speech_flag as sf  # noqa: E402
from model import cache_ext as ce  # noqa: E402
from model import cache_v3 as cv  # noqa: E402

SPECIES = {"Aa aa", "Bb bb", "Cc cc"}
F, T, L = 129, 3442, 10000
SONG, QUIET = "20.0", "3.0"          # excess_p99_db above and below the song rule's threshold
V3_NORM = {"sample": 1, "seed": 0, "spec_mean": [1.0, 2.0], "spec_std": [3.0, 4.0],
           "env_mean": [0.5] * 8, "env_std": [2.0] * 8}
# recording -> excess of each stored window (clips order); 10 recordings per shard as prepare_data writes
RECS = {
    "IN01": [SONG, QUIET, SONG], "IN02": [QUIET, QUIET], "IN03": [SONG], "IN04": [QUIET, SONG],
    "IN05": [SONG, SONG], "IN06": [SONG], "IN07": [QUIET], "IN08": [SONG], "IN09": [SONG, QUIET],
    "IN10": [SONG], "IN11": [SONG], "IN12": [SONG, SONG],
}
FAILED = {"IN20": "length_mismatch", "IN21": "too_short"}
# recording, part, priority, species, unit, lossless, temperature
SELECTED = [
    ("IN02", "train", 1, "Aa aa", "u1", 1, ""),        # no song window: uses none of the cap
    ("IN20", "train", 2, "Aa aa", "u2", 0, ""),        # decode failure: uses none of the cap
    ("IN04", "train", 3, "Aa aa", "u4", 0, "21.5"),    # priority order is not id order
    ("IN01", "train", 4, "Aa aa", "u1", 1, "19"),
    ("IN03", "train", 5, "Aa aa", "u3", 1, ""),        # third with song: over a cap of 2
    ("IN05", "train", 1, "Bb bb", "u5", 1, "25.25"),
    ("IN06", "train", 1, "Bb bb", "u2", 0, ""),        # same priority: ties go by id
    ("IN07", "dev", 1, "Aa aa", "u7", 1, ""),          # no song window: uses none of the limit
    ("IN08", "dev", 2, "Aa aa", "u8", 0, ""),
    ("IN09", "dev", 3, "Aa aa", "u9", 1, ""),          # second with song: over a limit of 1
    ("IN10", "dev", 1, "Cc cc", "u8", 1, ""),
    ("IN21", "dev", 2, "Cc cc", "u9", 1, ""),
]
COLUMNS = ce.SELECTION_COLUMNS + ["temp_mean_c", "temp_parsed", "notes"]


def write_shards(folder, recs=RECS, failed=FAILED, f=F, t=T, length=L, seed=0):
    """A prepare folder: spectrograms/, clips.csv and prepare_failures.csv in prepare_data.py's layout."""
    rng = np.random.default_rng(seed)
    spectro = folder / "spectrograms"
    spectro.mkdir(parents=True)
    ids, clips = list(recs), []
    for shard in range(0, (len(ids) + 9) // 10):
        mine = ids[shard * 10:(shard + 1) * 10]
        n = sum(len(recs[k]) for k in mine)
        spec = rng.uniform(-90, -10, (n, f, t)).astype(np.float16)
        env = rng.uniform(0.001, 0.3, (n, length)).astype(np.float16)
        oenv = rng.uniform(-90, -20, (n, 8, length)).astype(np.float16)
        oenv[:, 5:] = np.nan                         # bands a 44.1 kHz file cannot hold
        i = 0
        for bg, k in enumerate(mine):
            for w, excess in enumerate(recs[k]):
                clips.append({"clip_id": f"{k}_{w:02d}", "recording_id": k, "shard": shard, "index": i,
                              "start_s": w * 5, "bg_index": bg, "native_sr": 44100, "native_channels": 1,
                              "p5_db": "-60.00", "med_db": "-50.00", "p95_db": "-30.00",
                              "digital_silence_frac": "0.0000", "excess_p99_db": excess, "clip_frac": "0.000000"})
                i += 1
        for kind, a in (("spec", spec), ("env", env), ("oenv", oenv)):
            np.save(spectro / f"{kind}_{shard:05d}.npy", a)
    with open(folder / "clips.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clips[0]))
        w.writeheader()
        w.writerows(clips)
    with open(folder / "prepare_failures.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["recording_id", "reason", "attempts", "detail"])
        w.writerows([k, why, 2, ""] for k, why in failed.items())
    return folder


def write_selection(path, selected=SELECTED, source="inaturalist", more=()):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for k, part, priority, species, unit, lossless, temp, *parsed in selected:
            w.writerow({"recording_id": k, "source": source, "part": part, "priority": priority,
                        "species": species, "unit": unit, "licence": "cc-by", "lossless": lossless,
                        "temp_mean_c": temp, "temp_parsed": parsed[0] if parsed else ("1" if temp else ""),
                        "notes": "x"})
        for row in more:
            w.writerow(row)
    return path


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("ext")
    (root / "v3_meta.json").write_text(json.dumps({"norm": V3_NORM}))
    other = {"recording_id": "BA1", "source": "bioacoustica", "part": "train", "priority": 1, "species": "Aa aa",
             "unit": "r", "licence": "cc-by", "lossless": 1, "temp_mean_c": "", "temp_parsed": "", "notes": ""}
    return {"root": root, "shards": write_shards(root / "inat"), "v3_meta": root / "v3_meta.json",
            "selection": write_selection(root / "selection.csv", more=[other])}


def build(world, out, name="inat", **kw):
    args = dict(source="inaturalist", train_cap=2, dev_limit=1, temperature_column="temp_mean_c",
                species=SPECIES, v3_meta=world["v3_meta"], workers=2, n_check=5, norm_n=5, quiet=True)
    args.update(kw)
    selection = args.pop("selection", world["selection"])
    return ce.build(name, args.pop("shards", world["shards"]), selection, out, **args)


@pytest.fixture(scope="module")
def cache(world):
    out = world["root"] / "inat" / "v3"
    return out, build(world, out)


def test_song_rule_is_v3s(world):
    from model import data as md
    sh = ce.read_shards(world["shards"])
    wins = md.clip_windows(world["shards"] / "clips.csv")
    assert {k: v for k, v in sh["song"].items()} == {k: [(s, i) for s, i, _ in w["song"]] for k, w in wins.items()}
    assert sh["song"]["IN01"] == [(0, 0), (0, 2)] and sh["song"]["IN02"] == []
    assert sh["stored"]["IN12"] == [(1, 1), (1, 2)] and sh["native"]["IN01"] == 44100
    assert sh["failed"] == FAILED


def test_cap_and_limit_in_priority_order_after_the_song_filter(cache):
    out, res = cache
    used = {r["recording_id"]: r for r in read(out / "used.csv")}
    assert list(used) == sorted(k for k, *_ in SELECTED)             # every selected recording of the source
    reason = {k: r["reason"] for k, r in used.items()}
    assert reason == {
        "IN02": ce.NO_SONG, "IN20": ce.FAILED, "IN04": ce.USED, "IN01": ce.USED, "IN03": ce.OVER_CAP,
        "IN05": ce.USED, "IN06": ce.USED,
        "IN07": ce.NO_SONG, "IN08": ce.USED, "IN09": ce.OVER_LIMIT, "IN10": ce.USED, "IN21": ce.FAILED}
    assert all((r["used"] == "1") == (r["reason"] == ce.USED) for r in used.values())
    assert used["IN20"]["detail"] == "length_mismatch" and used["IN21"]["detail"] == "too_short"
    assert used["IN01"]["song_windows"] == "2" and used["IN02"]["song_windows"] == "0"
    assert used["IN20"]["song_windows"] == ""
    assert res["reasons"] == {ce.FAILED: 2, ce.NO_SONG: 2, ce.OVER_CAP: 1, ce.OVER_LIMIT: 1, ce.USED: 6}


def test_choose_counts_per_species_and_breaks_ties_by_id():
    sel = [{"recording_id": k, "source": "s", "part": "train", "priority": p, "species": sp}
           for k, p, sp in (("R3", 1, "a"), ("R1", 1, "a"), ("R2", 1, "a"), ("R4", 0, "a"), ("R5", 9, "b"),
                            ("R6", 2, "a"))]
    song = {"R1": 1, "R2": 4, "R3": 2, "R4": 0, "R5": 1}
    got = {r["recording_id"]: r["reason"] for r in ce.choose(sel, song, {}, train_cap=2)}
    assert got == {"R4": ce.NO_SONG, "R1": ce.USED, "R2": ce.USED, "R3": ce.OVER_CAP, "R5": ce.USED,
                   "R6": ce.NOT_PREPARED}
    assert all(r["reason"] in (ce.USED, ce.NO_SONG, ce.NOT_PREPARED) for r in ce.choose(sel, song, {}))
    one = {r["recording_id"]: r["reason"] for r in ce.choose(sel, song, {}, train_cap=1)}
    assert [k for k, v in one.items() if v == ce.USED] == ["R1", "R5"]


def write_drops(path, rows, columns=("recording_id", "start_s", "flag", "score")):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        w.writerows([*r, "0.5"][:len(columns)] for r in rows)
    return path


def test_drop_list_removes_windows_before_the_cap_and_the_limit(cache, world):
    plain, _ = cache
    drops = write_drops(world["root"] / "drops.csv", [
        ("IN01", 0, 1),            # one of two song windows: the recording stays with the other
        ("IN01", "5.0", 1),        # a quiet window: nothing to drop
        ("IN04", 5, 1),            # its only song window: no usable window, so IN03 fits under the cap
        ("IN08", 0, 1),            # the same on the dev side: IN09 fits under the limit
        ("IN05", 0, 0),            # flag 0: kept
        ("IN05", 35, 1),           # no such window of a prepared recording
        ("ZZ99", 0, 1)])           # a recording that is not in clips.csv
    out = world["root"] / "inat_drop"
    with pytest.raises(SystemExit, match="1 rows of .* none of its stored windows"):
        build(world, out, drop_windows=drops)
    assert not (out / "index.csv").exists()
    res = build(world, out, drop_windows=drops, allow_unmatched_drops=True)
    assert json.loads((out / "meta.json").read_text())["options"]["allow_unmatched_drops"] is True
    used = {r["recording_id"]: r for r in read(out / "used.csv")}
    assert {k: r["reason"] for k, r in used.items()} == {
        "IN02": ce.NO_SONG, "IN20": ce.FAILED, "IN04": ce.NO_USABLE, "IN01": ce.USED, "IN03": ce.USED,
        "IN05": ce.USED, "IN06": ce.USED,
        "IN07": ce.NO_SONG, "IN08": ce.NO_USABLE, "IN09": ce.USED, "IN10": ce.USED, "IN21": ce.FAILED}
    assert [(used[k]["song_windows"], used[k]["dropped_windows"]) for k in ("IN01", "IN04", "IN05", "IN02", "IN20")] \
        == [("1", "1"), ("0", "1"), ("2", "0"), ("0", "0"), ("", "")]
    assert res["dropped_windows"] == 1 and res["drop_rows_unmatched"] == 1
    assert res["reasons"][ce.NO_USABLE] == 2 and res["recordings"] == 6

    index = read(out / "index.csv")
    mine = [r for r in index if r["recording_id"] == "IN01"]
    assert [(r["shard"], r["idx"], r["n_win"]) for r in mine] == [("0", "2", "1")]
    assert not [r for r in index if r["recording_id"] in ("IN04", "IN08")]
    # the window that stays has backgrounds taken over the stored windows that are not flagged (here only
    # itself), so it is not what the cache without the list holds
    before = [r for r in read(plain / "index.csv") if r["recording_id"] == "IN01" and r["idx"] == "2"]
    want = dict(zip(("spec.npy", "env.npy"), cv.recording_arrays(world["shards"] / "spectrograms", [(0, 2)], [(0, 2)])))
    for file in ("spec.npy", "env.npy"):
        a, b = np.load(plain / file, mmap_mode="r"), np.load(out / file, mmap_mode="r")
        assert np.array_equal(b[int(mine[0]["row"])], want[file][0])
        assert not np.array_equal(a[int(before[0]["row"])], b[int(mine[0]["row"])])
    # a recording without a flagged window is cached as without the list
    for k in ("IN05", "IN03"):
        i, j = ([int(r["row"]) for r in read(d / "index.csv") if r["recording_id"] == k] for d in (plain, out))
        if i:
            for file in ("spec.npy", "env.npy"):
                assert np.array_equal(np.load(plain / file, mmap_mode="r")[i], np.load(out / file, mmap_mode="r")[j])

    sh = ce.read_shards(world["shards"], ce.read_drops(drops))
    assert sh["song"]["IN01"] == [(0, 2)] and sh["stored"]["IN01"] == [(0, 0), (0, 1), (0, 2)]
    assert sh["flagged"]["IN01"] == [(0, 0), (0, 1)] and sh["background"]["IN01"] == [(0, 2)]
    assert sh["background"]["IN05"] == sh["stored"]["IN05"] and sh["fallback"] == ["IN08"]   # IN08: one window
    assert sh["dropped"] == {"IN01": 1, "IN04": 1, "IN08": 1} and sh["unmatched"] == 1
    assert res["flagged_windows_out_of_backgrounds"] == 2 and res["recordings_with_a_flagged_window"] == 1
    assert res["rule_failed_windows"] == 0 and res["background_fallback_recordings"] == 0
    # without a list the backgrounds are all stored windows, flagged or not
    assert ce.read_shards(world["shards"])["background"] == ce.read_shards(world["shards"])["stored"]
    assert "dropped_windows" not in cache[1]                           # no list, no drop counts


def test_background_windows_fall_back_when_every_window_is_flagged():
    stored = [(0, 0), (0, 1), (1, 0)]
    assert ce.background_windows(stored, [(0, 1)]) == ([(0, 0), (1, 0)], False)
    assert ce.background_windows(stored, []) == (stored, False)
    assert ce.background_windows(stored, stored) == (stored, True)
    assert ce.background_windows(stored, stored + [(5, 5)]) == (stored, True)


def test_rule_statistic_is_measured_against_the_given_background(tmp_path):
    spectro = tmp_path / "spectrograms"
    spectro.mkdir()
    spec = np.full((3, F, T), -40.0, np.float16)
    spec[1, 100] = -20.0                  # a band above 2 kHz, 20 dB up through the whole of window 1
    spec[1, 5] = 0.0                      # 861 Hz: under the rule's band, so it does not count
    spec[2, 100, 1000:1500] = -20.0       # the same band for a part of window 2
    np.save(spectro / "spec_00000.npy", spec)
    one, two, three = (0, 0), (0, 1), (0, 2)
    # over windows 0 and 1 the band's median is half way, -30 dB
    assert ce.rule_statistics(spectro, [one, two], [one, two]) == pytest.approx([0.0, 10.0], abs=1e-6)
    # against window 0 alone it stands 20 dB up; against itself it does not stand out at all
    assert ce.rule_statistics(spectro, [one], [two, three]) == pytest.approx([20.0, 20.0], abs=1e-6)
    assert ce.rule_statistics(spectro, [two], [two]) == pytest.approx([0.0], abs=1e-6)
    assert ce.rule_background(spec[:2])[100] == -30.0 and ce.rule_background(spec[:2]).dtype == np.float16
    silent = np.full((1, F, T), -100.0, np.float16)
    assert (ce.rule_background(silent) == -100.0).all()


def test_song_rule_is_applied_again_against_the_unflagged_background(world, tmp_path):
    """An announcement is quieter than the field recording after it, so prepare's background (all windows)
    lets steady field noise pass the song rule. With the drop list the noise windows go."""
    recs = {"RA": [SONG, SONG, SONG, SONG], "RB": [SONG, SONG], "RC": [SONG, SONG], "RD": [SONG], "RE": [SONG, QUIET]}
    shards = write_shards(tmp_path / "ba", recs=recs, failed={})
    path = shards / "spectrograms" / "spec_00000.npy"
    rng = np.random.default_rng(1)
    spec = rng.uniform(-41, -39, (11, F, T)).astype(np.float16)      # steady noise everywhere
    spec[[0, 4, 6, 7]] -= 40                                         # the announcements: 40 dB quieter
    spec[3, 60:80, 1000:1500] = -10.0                                # RA's last window holds a song
    spec[9, 60:80, 500:900] = -10.0                                  # and so does RE's first
    np.save(path, spec)
    rows = [(k, "train", i, "Aa aa", f"u{i}", 1, "20") for i, k in enumerate(recs)]
    selection = write_selection(tmp_path / "selection.csv", rows, source="bioacoustica")
    drops = write_drops(tmp_path / "drops.csv", [
        ("RA", 0, 1), ("RB", 0, 1),            # the announcement, then noise (and in RA one window with song)
        ("RC", 0, 1), ("RC", 5, 1),            # every stored window flagged
        ("RE", 5, 1)])                         # a flagged window that is not song: out of the background too
    out = tmp_path / "v3"
    res = build(world, out, name="bioacoustica", source="bioacoustica", selection=selection, train_cap=None,
                dev_limit=None, shards=shards, drop_windows=drops)
    used = {r["recording_id"]: r for r in read(out / "used.csv")}
    assert {k: (r["reason"], r["song_windows"], r["dropped_windows"], r["detail"]) for k, r in used.items()} == {
        "RA": (ce.USED, "1", "1", "rule_failed=2"),        # two noise windows go, the song stays
        "RB": (ce.NO_USABLE, "0", "1", "rule_failed=1"),   # nothing but noise after the announcement
        "RC": (ce.NO_USABLE, "0", "2", ""),
        "RD": (ce.USED, "1", "0", ""),                     # no flagged window: prepare's result stands
        "RE": (ce.USED, "1", "0", "")}                     # its song passes against its own window too
    assert res["rule_failed_windows"] == 3 and res["rule_failed_recordings"] == 2
    assert res["rule_failed_lost_every_window"] == 1 and res["background_fallback_recordings"] == 0
    assert res["recordings"] == 3 and res["windows"] == 3
    assert res["flagged_windows_out_of_backgrounds"] == 2 and res["recordings_with_a_flagged_window"] == 2
    index = read(out / "index.csv")
    assert [(r["recording_id"], r["shard"], r["idx"]) for r in index] == [("RA", "0", "3"), ("RD", "0", "8"),
                                                                           ("RE", "0", "9")]
    # RA's window is cached against the three windows that are not flagged
    want = cv.recording_arrays(shards / "spectrograms", [(0, 1), (0, 2), (0, 3)], [(0, 3)])
    for a, file in zip(want, ("spec.npy", "env.npy")):
        assert np.array_equal(np.load(out / file, mmap_mode="r")[0], a[0])
    sh = ce.read_shards(shards, ce.read_drops(drops))
    assert sh["fallback"] == ["RC"] and sh["background"]["RC"] == sh["stored"]["RC"] == [(0, 6), (0, 7)]
    assert sh["background"]["RE"] == [(0, 9)]
    # without the list every window prepare called song is cached
    plain = build(world, tmp_path / "plain", name="bioacoustica", source="bioacoustica", selection=selection,
                  train_cap=None, dev_limit=None, shards=shards)
    assert plain["recordings"] == 5 and plain["windows"] == 10


def test_drop_list_must_be_well_formed(world, tmp_path):
    with pytest.raises(SystemExit, match="lacks the columns"):
        ce.read_drops(write_drops(tmp_path / "a.csv", [("IN01", 0)], columns=("recording_id", "start_s")))
    for row in (("IN01", 0, "yes"), ("IN01", "", 1), ("IN01", "soon", 1)):
        with pytest.raises(SystemExit, match="malformed"):
            ce.read_drops(write_drops(tmp_path / "b.csv", [row]))
    drops = ce.read_drops(write_drops(tmp_path / "c.csv", [("IN01", "2.5", 1), ("IN01", 5, 0)]))
    assert drops == {("IN01", 2500): 1, ("IN01", 5000): 0} and ce.flagged_pairs(drops) == [("IN01", 2500)]
    with pytest.raises(SystemExit, match="listed twice"):
        ce.read_drops(write_drops(tmp_path / "e.csv", [("IN01", 5, 1), ("IN01", "5.0", 0)]))
    # a row with flag 0 that matches no stored window counts as unmatched too
    sh = ce.read_shards(world["shards"], ce.read_drops(write_drops(tmp_path / "f.csv", [("IN01", 60, 0), ("ZZ", 0, 0)])))
    assert sh["unmatched"] == 1
    # a cache built without the list is not rebuilt in place with it
    with pytest.raises(SystemExit):
        build(world, world["root"] / "inat" / "v3", drop_windows=write_drops(tmp_path / "d.csv", [("IN01", 0, 1)]))


def test_every_cached_row_equals_the_recompute_with_several_workers(world, tmp_path):
    # IN01's quiet window is flagged (its backgrounds change), and one of IN05's two song windows
    drops = write_drops(tmp_path / "drops.csv", [("IN01", 5, 1), ("IN05", 5, 1), ("IN05", 0, 0)])
    for name, kw in (("plain", {}), ("drop", {"drop_windows": drops})):
        out = tmp_path / name
        build(world, out, train_cap=None, dev_limit=None, workers=3, **kw)
        sh = ce.read_shards(world["shards"], ce.read_drops(drops) if kw else None)
        if kw:
            sh["song"], _ = ce.recheck_song(world["shards"], sh)
        index = read(out / "index.csv")
        spec, env = np.load(out / "spec.npy", mmap_mode="r"), np.load(out / "env.npy", mmap_mode="r")
        ids = list(dict.fromkeys(r["recording_id"] for r in index))
        assert len(ids) == 8 and len(index) == (10 if not kw else 9)
        for k in ids:
            rows = [int(r["row"]) for r in index if r["recording_id"] == k]
            assert [(int(r["shard"]), int(r["idx"])) for r in index if r["recording_id"] == k] == sh["song"][k]
            want_spec, want_env = cv.recording_arrays(world["shards"] / "spectrograms", sh["background"][k], sh["song"][k])
            assert np.array_equal(spec[rows], want_spec) and np.array_equal(env[rows], want_env), k
    assert sh["background"]["IN01"] == [(0, 0), (0, 2)] and sh["background"]["IN05"] == sh["stored"]["IN05"][:1]


def test_a_span_that_does_not_start_at_zero_from_the_flag_rows_to_the_cached_windows(world, tmp_path):
    """A tape whose chosen span starts 35 s in: speech_flag writes the drop list on the clock of clips.csv
    (from the span's start), and the cache leaves out the window that is 60 s into the tape. The same list on
    the tape's clock is refused."""
    rule = {"threshold": 0.1, "neighbour_threshold": 0.05}
    voiced = {"T1": {0, 5, 10, 15, 20, 25, 30, 60}, "T2": {0}}            # tape seconds with speech
    feats = {k: sf.with_near([{"start_s": t, "score": 0.5 if t in voiced[k] else 0.0, "loose": 0.0}
                              for t in range(0, n * 5, 5)]) for k, n in (("T1", 20), ("T2", 3))}
    spans = {r["recording_id"]: r for r in sf.span_rows(feats, rule, {"T1": 100.0, "T2": 15.0})}
    assert (spans["T1"]["span_start_s"], spans["T1"]["speech_windows_span"]) == (35, 1)   # no clean 60 s
    assert spans["T2"]["span_start_s"] == 0
    rows = sf.flag_rows(feats, rule, {k: r["span_start_s"] for k, r in spans.items()})
    assert [(r["start_s"], r["tape_start_s"]) for r in rows if r["flag"]] == [(25, 60), (0, 0)]

    def write(name, rows):
        with open(tmp_path / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sf.FLAG_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return tmp_path / name

    # the shards hold what prepare cut: 12 windows of T1 from the span's start, 3 of T2
    shards = write_shards(tmp_path / "ba", recs={"T1": [SONG] * 12, "T2": [SONG] * 3}, failed={})
    selection = write_selection(tmp_path / "selection.csv", [("T1", "train", 1, "Aa aa", "u1", 1, "20"),
                                                             ("T2", "train", 2, "Aa aa", "u2", 1, "")],
                                source="bioacoustica")
    args = dict(name="bioacoustica", source="bioacoustica", selection=selection, train_cap=None, dev_limit=None,
                shards=shards)
    res = build(world, tmp_path / "v3", drop_windows=write("speech_windows.csv", rows), **args)
    index = read(tmp_path / "v3" / "index.csv")
    assert [int(r["idx"]) for r in index if r["recording_id"] == "T1"] == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]
    assert [int(r["idx"]) for r in index if r["recording_id"] == "T2"] == [13, 14]
    assert res["dropped_windows"] == 2 and res["drop_rows_unmatched"] == 0 and res["windows"] == 13
    want = cv.recording_arrays(shards / "spectrograms", [(0, i) for i in range(12) if i != 5], [(0, 6)])
    assert np.array_equal(np.load(tmp_path / "v3" / "spec.npy", mmap_mode="r")[5], want[0][0])

    # the same rows on the tape's clock: T1's windows 60 to 90 s are not in clips.csv
    tape_clock = write("tape_clock.csv", [{**r, "start_s": r["tape_start_s"]} for r in rows])
    with pytest.raises(SystemExit, match="7 rows of .*another clock"):
        build(world, tmp_path / "wrong", drop_windows=tape_clock, **args)
    assert not (tape_clock.parent / "wrong" / "index.csv").exists()
    res = build(world, tmp_path / "wrong", drop_windows=tape_clock, allow_unmatched_drops=True, **args)
    assert res["drop_rows_unmatched"] == 7 and res["windows"] == 14           # T1's speech window stays: wrong


def test_a_recording_listed_twice_in_clips_stops(world, tmp_path):
    def clips(change):
        folder = tmp_path / f"c{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        rows = read(world["shards"] / "clips.csv")
        rows = change(rows)
        with open(folder / "clips.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return folder

    assert ce.read_shards(clips(lambda rows: rows))["stored"]["IN01"] == [(0, 0), (0, 1), (0, 2)]
    first = lambda rows: [r for r in rows if r["recording_id"] == "IN01"]   # noqa: E731
    with pytest.raises(SystemExit, match="IN01 is listed twice"):           # its rows again, after the others
        ce.read_shards(clips(lambda rows: rows + [{**r, "shard": 9} for r in first(rows)]))
    with pytest.raises(SystemExit, match="IN01 is listed twice"):
        ce.read_shards(clips(lambda rows: rows + first(rows)[:1]))
    with pytest.raises(SystemExit, match="IN01 is in the shards 0 and 9"):  # one recording, two shards
        ce.read_shards(clips(lambda rows: [{**rows[0], "shard": 0}, {**rows[1], "shard": 9}] + rows[3:]))
    with pytest.raises(SystemExit, match="IN01 repeats"):                   # the same start twice
        ce.read_shards(clips(lambda rows: [rows[0], {**rows[1], "start_s": rows[0]["start_s"]}] + rows[2:]))
    with pytest.raises(SystemExit, match="repeats"):                        # two rows for one stored window
        ce.read_shards(clips(lambda rows: [rows[0], {**rows[1], "index": rows[0]["index"]}] + rows[2:]))
    # the build stops on it too
    with pytest.raises(SystemExit, match="listed twice"):
        folder = clips(lambda rows: rows + first(rows))
        build(world, tmp_path / "out", shards=folder)


def test_the_cache_meets_the_contract(cache, world):
    out, res = cache
    index, records = read(out / "index.csv"), read(out / "records.csv")
    n = len(index)
    spec, env = np.load(out / "spec.npy", mmap_mode="r"), np.load(out / "env.npy", mmap_mode="r")
    assert spec.shape == (n, 2, 129, 430) and env.shape == (n, 8, 10000)
    assert spec.dtype == np.float16 and env.dtype == np.float16
    assert np.isfinite(spec).all() and np.isfinite(env).all()
    assert list(index[0]) == cv.INDEX_COLUMNS and list(records[0]) == ce.RECORD_COLUMNS
    # one records row per recording of the index, in index order: train by id, then dev by id
    order = list(dict.fromkeys(r["recording_id"] for r in index))
    assert [r["recording_id"] for r in records] == order == ["IN01", "IN04", "IN05", "IN06", "IN08", "IN10"]
    part = {r["recording_id"]: r["part"] for r in index}
    assert [(r["part"], part[r["recording_id"]]) for r in records] == [("train", "train")] * 4 + [("dev", "val")] * 2
    # song windows only, in clips order
    assert [(r["recording_id"], r["shard"], r["idx"]) for r in index if r["recording_id"] == "IN01"] == [
        ("IN01", "0", "0"), ("IN01", "0", "2")]
    assert [(r["shard"], r["idx"], r["pos"], r["n_win"]) for r in index if r["recording_id"] == "IN04"] == [
        ("0", "7", "0", "1")]
    assert n == 2 + 1 + 2 + 1 + 1 + 1
    assert {r["recording_id"]: (r["species"], r["unit"], r["source"], r["lossless"]) for r in records}["IN04"] == (
        "Aa aa", "u4", "inaturalist", "0")
    assert {r["recording_id"]: r["temperature_c"] for r in records} == {
        "IN01": "19", "IN04": "21.5", "IN05": "25.25", "IN06": "", "IN08": "", "IN10": ""}
    # the arrays are what cache_v3 computes from all of a recording's stored windows
    sh = ce.read_shards(world["shards"])
    s, e = cv.recording_arrays(world["shards"] / "spectrograms", sh["stored"]["IN01"], sh["song"]["IN01"])
    assert np.array_equal(spec[0:2], s) and np.array_equal(env[0:2], e)
    assert (np.asarray(env[:, 6:]) == 0).all()                       # bands the native rate cannot hold
    meta = json.loads((out / "meta.json").read_text())
    assert meta["norm"] == V3_NORM and meta["norm_own"] != V3_NORM   # v3's standardisation, its own kept aside
    assert meta["train_recordings"] == 4 and meta["val_recordings"] == 2
    # what the cache was built from: the source's selection rows and the options
    rows = ce.read_selection(world["selection"], "inaturalist", "temp_mean_c")
    assert meta["selection_sha256"] == ce._sha(ce.csv_text(list(rows[0]), rows)) and len(rows) == len(SELECTED)
    assert meta["options"] == {"temperature_column": "temp_mean_c", "temperature_lossless_only": False,
                               "drop_windows": None, "drop_windows_sha256": None, "allow_unmatched_drops": False}
    assert ce.SELECTION == ROOT / "experiments" / "expand_data" / "frozen" / "selection.csv"
    assert res["recordings"] == 6 and res["dev_recordings"] == 2 and res["windows"] == n
    assert res["with_temperature"] == 3 and res["lossless"] == 3
    assert ce.check(out, "inat", SPECIES, v3_meta=world["v3_meta"])["train_windows"] == 6


def test_temperature_is_opt_in_and_can_be_lossless_only(cache, world):
    out, _ = cache
    before = (out / "index.csv").read_bytes(), np.load(out / "spec.npy")
    build(world, out, temperature_lossless_only=True)                # same arrays, records rewritten
    assert {r["recording_id"]: r["temperature_c"] for r in read(out / "records.csv")} == {
        "IN01": "19", "IN04": "", "IN05": "25.25", "IN06": "", "IN08": "", "IN10": ""}
    build(world, out, temperature_column=None)
    assert all(r["temperature_c"] == "" for r in read(out / "records.csv"))
    assert (out / "index.csv").read_bytes() == before[0] and np.array_equal(np.load(out / "spec.npy"), before[1])
    build(world, out)                                                # back to the fixture's state
    assert {r["recording_id"]: r["temperature_c"] for r in read(out / "records.csv")}["IN04"] == "21.5"


def test_same_inputs_give_the_same_files(cache, world):
    out, _ = cache
    again = world["root"] / "again"
    build(world, again)
    for name in ("index.csv", "records.csv", "used.csv"):
        assert (again / name).read_bytes() == (out / name).read_bytes(), name
    assert np.array_equal(np.load(again / "spec.npy"), np.load(out / "spec.npy"))
    assert np.array_equal(np.load(again / "env.npy"), np.load(out / "env.npy"))
    # the order of the selection file's rows does not matter
    shuffled = write_selection(world["root"] / "shuffled.csv", SELECTED[::-1])
    build(world, world["root"] / "shuffled", selection=shuffled)
    for name in ("index.csv", "records.csv", "used.csv"):
        assert (world["root"] / "shuffled" / name).read_bytes() == (out / name).read_bytes(), name


def test_dev_rows_only_in_the_cache_named_inat(cache, world):
    with pytest.raises(SystemExit, match="dev rows"):
        build(world, world["root"] / "bio", name="bioacoustica")
    with pytest.raises(SystemExit, match="dev recordings"):          # the same folder under another name
        ce.check(cache[0], "bioacoustica", SPECIES, v3_meta=world["v3_meta"])
    train_only = write_selection(world["root"] / "train_only.csv", [s for s in SELECTED if s[1] == "train"])
    out = world["root"] / "bio"
    res = build(world, out, name="bioacoustica", selection=train_only, train_cap=None)
    assert res["dev_recordings"] == 0 and res["train_recordings"] == 5           # no cap: IN03 is in
    assert {r["part"] for r in read(out / "index.csv")} == {"train"}
    # a dev row slipped into such a cache's records is caught by the check
    rows = read(out / "records.csv")
    rows[0]["part"] = "dev"
    (out / "records.csv").write_text(ce.csv_text(ce.RECORD_COLUMNS, rows))
    with pytest.raises(SystemExit):
        ce.check(out, "bioacoustica", SPECIES, v3_meta=world["v3_meta"])
    for bad in ("v3", "eco", "Inat", "1x"):
        with pytest.raises(SystemExit, match="name"):
            build(world, world["root"] / "bad", name=bad, selection=train_only)


def test_check_catches_a_broken_cache(cache, world):
    out, _ = cache
    kw = dict(v3_meta=world["v3_meta"])
    good = (out / "records.csv").read_text()
    rows = read(out / "records.csv")
    try:
        for change in (lambda r: r[:-1],                                         # a recording without a row
                       lambda r: r + [r[0]],                                     # a row twice
                       lambda r: [{**r[0], "part": "dev"}] + r[1:],              # part disagrees with the index
                       lambda r: [{**r[0], "lossless": "yes"}] + r[1:],
                       lambda r: [{**r[0], "species": "Zz zz"}] + r[1:],
                       lambda r: [{**r[0], "temperature_c": "nan"}] + r[1:],
                       lambda r: [{**r[0], "temperature_c": "warm"}] + r[1:]):
            (out / "records.csv").write_text(ce.csv_text(ce.RECORD_COLUMNS, change(rows)))
            with pytest.raises(SystemExit):
                ce.check(out, "inat", SPECIES, **kw)
        (out / "records.csv").write_text(good.replace("temperature_c", "eco_part"))
        with pytest.raises(SystemExit):
            ce.check(out, "inat", SPECIES, **kw)
    finally:
        (out / "records.csv").write_text(good)
    with pytest.raises(SystemExit, match="spec.npy"):
        ce.check(out, "inat", SPECIES, spec_shape=(2, 129, 431), **kw)
    assert ce.check(out, "inat", SPECIES, **kw)["recordings"] == 6


def test_refusals(world):
    root = world["root"]

    def sel(name, selected=SELECTED, **kw):
        return write_selection(root / f"{name}.csv", selected, **kw)

    def refused(match, **kw):
        with pytest.raises(SystemExit, match=match):
            build(world, root / "refused", **kw)
        assert not (root / "refused" / "records.csv").exists()

    refused("repeated or malformed", selection=sel("twice", SELECTED + [SELECTED[0]]))
    refused("repeated or malformed", selection=sel("part", [("IN03", "val", 1, "Aa aa", "u", 1, "")]))
    refused("repeated or malformed", selection=sel("lossless", [("IN03", "train", 1, "Aa aa", "u", "wav", "")]))
    refused("repeated or malformed", selection=sel("unit", [("IN03", "train", 1, "Aa aa", "", 1, "")]))
    refused("priority", selection=sel("priority", [("IN03", "train", "first", "Aa aa", "u", 1, "")]))
    refused("temperature", selection=sel("temp", [("IN03", "train", 1, "Aa aa", "u", 1, "warm")]))
    # a temperature must be marked as parsed and lie within 0 to 50
    refused("temp_parsed is '0', not 1", selection=sel("unparsed", [("IN03", "train", 1, "Aa aa", "u", 1, "21", "0")]))
    refused("temp_parsed is '', not 1", selection=sel("blank", [("IN03", "train", 1, "Aa aa", "u", 1, "21", "")]))
    refused("outside", selection=sel("hot", [("IN03", "train", 1, "Aa aa", "u", 1, "50.5")]))
    refused("outside", selection=sel("cold", [("IN03", "train", 1, "Aa aa", "u", 1, "-0.5")]))
    refused("outside", selection=sel("lossy", [("IN03", "train", 1, "Aa aa", "u", 0, "68")]),
            temperature_lossless_only=True)
    edge = sel("edge", [("IN03", "train", 1, "Aa aa", "u", 1, "50"), ("IN05", "train", 1, "Bb bb", "u", 1, "0"),
                        ("IN01", "train", 2, "Aa aa", "v", 1, "", "0")])       # no temperature: nothing to mark
    assert [r["temperature"] for r in ce.read_selection(edge, "inaturalist", "temp_mean_c")] == ["50", "0", ""]
    # without a temperature column nothing of this is read
    assert len(ce.read_selection(sel("hot2", [("IN03", "train", 1, "Aa aa", "u", 1, "99", "0")]), "inaturalist")) == 1
    refused("class list", selection=sel("species", [("IN03", "train", 1, "Zz zz", "u", 1, "")]))
    refused("split file", held_ids={"IN05", "XC1"})
    refused("no row with source", source="xeno-canto")
    refused("lacks the columns", temperature_column="air_c")
    refused("no train recording", selection=sel("no_song", [("IN02", "train", 1, "Aa aa", "u", 1, "")]))
    # a selected recording that was never prepared stops the build unless it is allowed
    unprepared = sel("unprepared", SELECTED + [("IN99", "train", 9, "Cc cc", "u", 1, "")])
    refused("neither in clips.csv nor in prepare_failures.csv", selection=unprepared)
    out = root / "allowed"
    res = build(world, out, selection=unprepared, allow_unprepared=True)
    assert res["reasons"][ce.NOT_PREPARED] == 1
    assert {r["recording_id"]: r["reason"] for r in read(out / "used.csv")}["IN99"] == ce.NOT_PREPARED
    assert "IN99" not in {r["recording_id"] for r in read(out / "records.csv")}


def test_class_species_reads_train_rows_only(tmp_path):
    (tmp_path / "split.csv").write_text("recording_id,split,drop_reason\nX1,train,\nX2,val,\nX3,test,\nX4,train,\n")
    (tmp_path / "records.csv").write_text(
        "recording_id,species,temperature_c\nX1,Aa aa,20\nX2,Bb bb,21\nX3,Cc cc,22\nX4,Dd dd,23\nX5,Ee ee,24\n")
    assert ce.class_species(tmp_path / "records.csv", tmp_path / "split.csv") == {"Aa aa", "Dd dd"}
    assert ce.split_ids(tmp_path / "split.csv") == {"X1", "X2", "X3", "X4"}
