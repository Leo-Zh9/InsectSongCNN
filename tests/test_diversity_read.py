"""Synthetic checks for experiments/diversity/diversity_read.py: coverage figures, the stratified contrast, the logistic
fit, the label rule, draw probabilities and pass statistics, the noise pool, the ultrasound signature and the mixing
maths."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.diversity import diversity_read as dr  # noqa: E402


def row(species, recordist, sr=96000, date="2020-01-01", lat=1.0, lon=2.0):
    return {"species": species, "recordist": recordist, "native_sr": sr, "date": date, "lat": lat, "lon": lon}


# ---------- part 1 ----------

def test_inverse_simpson():
    assert dr.inv_simpson([5, 5]) == pytest.approx(2.0)
    assert dr.inv_simpson([10]) == pytest.approx(1.0)
    assert dr.inv_simpson([9, 1]) == pytest.approx(100 / 82)
    assert dr.inv_simpson([1] * 7) == pytest.approx(7.0)


def test_rate_class_splits_at_48_khz():
    assert [dr.rate_class(x) for x in (44100, 48000, "48000", 88200, 384000)] == ["low", "low", "low", "high", "high"]


def test_profile_counts_recordists_dates_sites_and_rates():
    rows = [row("a", "X", 44100, "2020-01-01", 1.001, 2.001), row("a", "X", 48000, "2020-01-01", 1.004, 2.004),
            row("a", "X", 96000, "2020-01-02", 1.02, 2.0), row("a", "Y", 96000, "", None, None),
            row("b", "Z")]
    p = dr.profile(rows)
    a = p["a"]
    assert (a["recordings"], a["recordists"]) == (4, 2)
    assert a["eff_recordists"] == pytest.approx(16 / 10)
    assert a["top_recordist_share"] == 0.75
    assert a["dates"] == 2                              # the empty date is not a date
    assert a["sites"] == 2 and a["with_coordinates"] == 3   # 1.001 and 1.004 round to one site; None is no site
    assert a["rates"] == {"44100": 1, "48000": 1, "96000": 2} and a["low_rate_share"] == 0.5
    assert p["b"]["eff_recordists"] == 1.0


def test_sides_split_at_the_median_inside_each_band():
    band = np.array([0, 0, 0, 0, 1, 1, 1])
    x = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 30.0])
    assert list(dr.sides(band, x)) == [0, 0, 1, 1, 0, 0, 1]     # a value at the median is not above it


def test_tertile_bands_cover_every_value_once():
    v = np.arange(1, 10, dtype=float)
    bands = dr.tertile_bands(v)
    got = [dr.tertile_of(x, bands) for x in v]
    assert got == sorted(got) and Counter(got) == {0: 3, 1: 3, 2: 3}


def test_band_contrast_is_recordist_balanced_and_skips_one_sided_bands():
    # band 0: above = recordist 0 (1, 1, 1, 0 -> 0.75) and recordist 1 (0 -> 0); rest = recordist 2 (1 -> 1)
    v = np.array([1, 1, 1, 0, 0, 1, 1, 1], float)
    uid = np.array([0, 0, 0, 0, 1, 2, 3, 3])
    band = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    side = np.array([1, 1, 1, 1, 1, 0, 1, 1])
    diffs, pooled = dr.band_contrast(v, uid, band, side, 2)
    assert diffs[0] == pytest.approx((0.75 + 0) / 2 - 1.0)
    assert np.isnan(diffs[1])                           # band 1 has no "rest" side
    assert pooled == pytest.approx(diffs[0])
    sp = np.array([0, 0, 0, 0, 1, 2, 3, 3])
    d2, _ = dr.band_contrast(v, uid, band, side, 2, sp=sp)
    assert d2[0] == pytest.approx((0.75 + 0) / 2 - 1.0)


def test_logit_fit_recovers_known_coefficients_and_takes_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 2))
    X = np.column_stack([np.ones(len(x)), x])
    true = np.array([0.3, 1.0, -0.5])
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-X @ true))).astype(float)
    assert dr.logit_fit(X, y) == pytest.approx(true, abs=0.06)
    # doubling a row's weight equals repeating the row
    w = np.ones(200)
    w[:50] = 2
    rep = np.concatenate([np.arange(200), np.arange(50)])
    assert dr.logit_fit(X[:200], y[:200], w=w) == pytest.approx(dr.logit_fit(X[rep], y[rep]), abs=1e-4)


def test_logit_fit_stays_finite_on_separated_data():
    X = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    b = dr.logit_fit(X, np.array([0, 0, 0, 1, 1, 1.0]))
    assert np.isfinite(b).all() and b[1] > 0


def test_label_needs_range_poveda_sign_and_second_network_sign():
    assert dr.label(0.2, [0.05, 0.4], 0.1, 0.3)["label"] == "finding"
    assert dr.label(0.2, [-0.05, 0.4], 0.1, 0.3)["failed"] == ["range includes zero"]
    assert dr.label(0.2, [0.05, 0.4], -0.1, 0.3)["failed"] == ["sign differs without Poveda"]
    assert dr.label(0.2, [0.05, 0.4], 0.1, -0.3)["failed"] == ["sign differs in the second network"]
    assert dr.label(-0.2, [-0.4, -0.05], -0.1, -0.3)["label"] == "finding"


def toy_val():
    species = np.array(["a"] * 6 + ["b"] * 5 + ["c"] * 4 + ["d"] * 6)
    units = np.array(["P1", "P1", "P2", "P2", "P3", "P3"] + ["P1"] * 5 + ["P2", "P3", "P2", "P3"]
                     + ["Jose Poveda"] * 3 + ["P4"] * 3)
    units = np.array([dr.recordist(u) for u in units])
    rate = np.array(["low", "high"] * 10 + ["low"])
    ok = np.array([1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0], float)
    return {"ids": [str(i) for i in range(21)], "species": species, "units": units, "rate": rate,
            "ok": {"species_s0": ok, "naming_s0": ok[::-1].copy()}}


def test_eligible_species_need_5_recordings_and_2_recordists():
    assert dr.eligible_species(toy_val()) == {"a", "d"}         # b has one recordist, c four recordings


def test_part1_runs_and_keeps_the_design_per_network():
    val = toy_val()
    prof = {"combined": dr.profile([row("a", f"T{i % 4}", 44100) for i in range(120)]
                                   + [row("b", "T0") for _ in range(30)] + [row("c", f"T{i % 2}") for i in range(8)]
                                   + [row("d", f"T{i % 3}", 44100 if i % 2 else 96000) for i in range(60)]),
            "fold1": dr.profile([row("a", "T0") for _ in range(40)] + [row("b", "T0") for _ in range(30)]
                                + [row("c", "T0") for _ in range(4)] + [row("d", f"T{i % 3}") for i in range(60)])}
    res, designs = dr.part1(val, prof, n_boot=20)
    d = designs["species_s0"]
    assert d["x_n"][0] == pytest.approx(np.log2(120)) and d["x_eff"][0] == pytest.approx(2.0)
    # species a's train set is all 44.1 kHz: a low-rate val recording is "common", a high-rate one is not
    assert list(d["common"][:2]) == [1.0, 0.0] and list(d["share"][:2]) == [1.0, 0.0]
    assert designs["naming_s0"]["x_eff"][0] == pytest.approx(0.0)
    assert res["populations"]["no_poveda"]["recordings"] == 18
    assert set(res["labels"]) == set(dr.CONTRAST_KEYS) | set(dr.LOGIT_KEYS)
    assert all(v["label"] in ("finding", "description") for v in res["labels"].values())


# ---------- part 2 ----------

SPECIES = ["a"] * 9 + ["b"] * 4 + ["c"]
PEOPLE = ["X"] * 8 + ["Y"] + ["X", "X", "Z", "W"] + ["X"]


def test_draw_probs_sum_to_one_and_match_the_trainers_modes():
    for _, a, b in dr.SCHEMES:
        assert dr.draw_probs(SPECIES, PEOPLE, a, b).sum() == pytest.approx(1.0)
    assert dr.draw_probs(SPECIES, PEOPLE, 1, 1) == pytest.approx(np.full(14, 1 / 14))
    w = np.array([9, 4, 1]) ** 0.5
    temp = dr.draw_probs(SPECIES, PEOPLE, 0.5, 1)
    assert temp[0] == pytest.approx(w[0] / w.sum() / 9) and temp[-1] == pytest.approx(w[2] / w.sum())


def test_hierarchical_draws_split_a_species_evenly_over_its_recordists():
    p = dr.draw_probs(SPECIES, PEOPLE, 0.0, 0.0)
    assert p[:8].sum() == pytest.approx(1 / 3 / 2) and p[8] == pytest.approx(1 / 3 / 2)     # X and Y halve species a
    assert p[8] / p[0] == pytest.approx(8.0)                    # Y's one recording is drawn 8 times as often
    mid = dr.draw_probs(SPECIES, PEOPLE, 0.0, 0.5)
    assert mid[8] / mid[0] == pytest.approx(8 ** 0.5)           # the tempered middle: sqrt of the count ratio
    assert p[9:11].sum() == pytest.approx(1 / 9) and p[11] == pytest.approx(1 / 9)


def test_recordist_mode_matches_group_batches():
    from model.flagship import GroupBatches
    recs = [f"r{i}" for i in range(14)]
    gb = GroupBatches({k: [0] for k in recs}, recs, dict(zip(recs, SPECIES)), 1, 1, "recordist", 0, 1, 0,
                      persons=dict(zip(recs, PEOPLE)))
    p = np.zeros(14)
    for cand, q in zip(gb.sp_recs, gb.sp_p):
        p[cand] = q / len(cand)
    assert dr.recordist_mode_probs(PEOPLE) == pytest.approx(p)
    gt = GroupBatches({k: [0] for k in recs}, recs, dict(zip(recs, SPECIES)), 1, 1, "tempered", 0, 1, 0)
    p = np.zeros(14)
    for cand, q in zip(gt.sp_recs, gt.sp_p):
        p[cand] = q / len(cand)
    assert dr.draw_probs(SPECIES, PEOPLE, 0.5, 1) == pytest.approx(p)


def test_pass_draws_follow_the_trainer():
    assert dr.pass_draws(71_891) == 2_247 * 8           # species_s0's run.json: pass_batches 2247
    assert dr.pass_draws(53_401) == 1_669 * 8           # naming_s0's run.json: pass_batches 1669
    assert dr.pass_draws(64) == 16 and dr.pass_draws(65) == 24


def test_sampling_stats_on_uniform_and_concentrated_draws():
    n = 100
    small = np.zeros(n, bool)
    small[:10] = True
    codes = np.arange(n) // 10
    u = dr.sampling_stats(np.full(n, 1 / n), 200, small, codes, codes, mc=20)
    assert u["relative_median"] == u["relative_max"] == 1.0 and u["expected_max"] == 2.0
    assert u["effective_recordings"] == pytest.approx(100.0)
    assert u["small_recordist_draw_share"] == pytest.approx(0.1)
    assert u["distinct_recordings"] == pytest.approx(100 * (1 - 0.99 ** 200), abs=0.06)
    assert u["recordists_per_batch"] == pytest.approx(10 * (1 - 0.9 ** 8), abs=1e-3)
    assert u["effective_recordists"] == pytest.approx(10.0)
    p = np.full(n, 0.5 / 90)
    p[:10] = 0.05                                        # the 10 small-recordist recordings take half the draws
    c = dr.sampling_stats(p, 200, small, codes, codes, mc=20)
    assert c["small_recordist_draw_share"] == pytest.approx(0.5) and c["relative_max"] == pytest.approx(5.0)
    assert c["expected_over_5"] == 10 and c["expected_over_10"] == 0
    assert c["small_recordist_expected_mean"] == pytest.approx(10.0)
    assert c["effective_recordings"] < u["effective_recordings"]
    with pytest.raises(ValueError):
        dr.sampling_stats(p * 2, 200, small, codes, codes, mc=2)


def test_within_species_effective_recordists():
    assert dr.within_species_eff(dr.draw_probs(SPECIES, PEOPLE, 1, 1), SPECIES, PEOPLE, {"a"}) == pytest.approx(81 / 65)
    assert dr.within_species_eff(dr.draw_probs(SPECIES, PEOPLE, 1, 0), SPECIES, PEOPLE, {"a"}) == pytest.approx(2.0)
    assert dr.within_species_eff(dr.draw_probs(SPECIES, PEOPLE, 0.5, 0), SPECIES, PEOPLE, {"b"}) == pytest.approx(3.0)


def test_part2_counts_small_recordists_per_species():
    rows = [dict(row(s, p), windows=8) for s, p in zip(SPECIES, PEOPLE)]
    out = dr.part2(rows, "toy")
    # under 5 recordings of that species: Y in a (1), X, Z, W in b (2, 1, 1), X in c (1); X in a has 8
    assert out["small_recordist_recordings"] == 6
    assert out["species_recordist_pairs"] == 6 and out["recordists"] == 4
    assert out["schemes"]["recording-uniform (stages 2, 3 now)"]["draws_per_pass"] == dr.pass_draws(14 * 8)


# ---------- part 3 ----------

RULE = {"stat": "excess_p99_db", "theta_db": 13.0, "silence_max": 0.5}


def write_clips(path, rows):
    cols = ["clip_id", "recording_id", "shard", "index", "start_s", "bg_index", "native_sr", "native_channels",
            "p5_db", "med_db", "p95_db", "digital_silence_frac", "excess_p99_db", "clip_frac"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, (rid, score, sil, sr) in enumerate(rows):
            w.writerow({"clip_id": f"{rid}_{i}", "recording_id": rid, "shard": 0, "index": i, "start_s": 0,
                        "bg_index": 0, "native_sr": sr, "native_channels": 1, "p5_db": 0, "med_db": 0, "p95_db": 0,
                        "digital_silence_frac": sil, "excess_p99_db": score, "clip_frac": 0})


def test_pool_windows_follow_the_song_rule_and_skip_other_recordings(tmp_path):
    rows = [("A", 20.0, 0.0, 96000), ("A", 12.99, 0.0, 96000), ("A", 5.0, 0.6, 96000), ("A", 30.0, 0.7, 96000),
            ("B", 10.5, 0.0, 44100), ("B", 13.0, 0.0, 44100), ("TEST", 9.0, 0.0, 44100), ("TEST", 40.0, 0.0, 44100)]
    write_clips(tmp_path / "clips.csv", rows)
    cand, song = dr.pool_windows(tmp_path / "clips.csv", {"A", "B"}, RULE)
    assert [(w["id"], w["score"]) for w in cand] == [("A", 12.99), ("B", 10.5)]     # silent windows are not noise
    assert {k: len(v) for k, v in song.items()} == {"A": 1, "B": 1}                 # 13.0 is song; TEST is never read
    # the same windows model.data.clip_windows calls low-song
    from model import data as md
    wins = md.clip_windows(tmp_path / "clips.csv")
    assert {(w["id"], w["index"]) for w in cand} == {(k, it[1]) for k in ("A", "B") for it in wins[k]["low_song"]}


def test_pool_summary_counts_recordists_rates_and_songless_recordings():
    cand = [{"id": "A", "score": 10.0, "native_sr": 44100}, {"id": "A", "score": 12.5, "native_sr": 44100},
            {"id": "B", "score": 11.0, "native_sr": 96000}, {"id": "C", "score": 3.0, "native_sr": 48000}]
    meta = {"A": {"recordist": "X", "species": "s1"}, "B": {"recordist": "Y", "species": "s1"},
            "C": {"recordist": "X", "species": "s2"}}
    s = dr.pool_summary(cand, {"A": [1]}, meta)
    assert (s["windows"], s["recordings"], s["recordists"]) == (4, 3, 2)
    assert s["effective_recordists"] == pytest.approx(16 / 10)
    assert s["windows_by_rate_class"] == {"low": 3, "high": 1} and s["recordists_by_rate_class"] == {"low": 1, "high": 1}
    assert s["recordings_without_song_window"] == 2 and s["windows_from_recordings_without_song_window"] == 2
    assert s["species_with_own_windows"] == 2 and s["species_with_own_windows_2_recordists"] == 1
    by = dr.pool_by_threshold(cand, {"A": [1]}, meta)
    assert [by[k]["windows"] for k in by] == [4, 3, 2, 2, 1]        # < 13, < 12, < 11, 9.5 to 12, < 9.5
    assert dr.pool_summary([], {}, meta)["windows"] == 0


def test_octave_present_by_native_rate():
    assert dr.octave_present(44_100) == (True, False, False)
    assert dr.octave_present(48_000) == (True, False, False)
    assert dr.octave_present(96_000) == (True, True, False)
    assert dr.octave_present(192_000) == (True, True, True)
    assert dr.octave_present(384_000) == (True, True, True)
    assert dr.octave_present(32_000) == (False, False, False)


def test_ultrasound_cut_follows_flagship_edges():
    from model import flagship as fl
    assert dr.ULTRA_CUT_P == fl.ULTRA_CUT_P
    for cut, chans in fl.ULTRA_EDGES.items():
        got = dr.signature_after_cut((True, True, True), cut)
        assert [5 + i for i, v in enumerate(got) if not v] == list(chans)


def test_signature_shares_before_and_after_the_cut():
    s = dr.signature_shares([384_000] * 3 + [44_100])
    assert s["before"] == {"all three live": 0.75, dr.SIG_44K: 0.25}
    a = s["after"]
    assert sum(a.values()) == pytest.approx(1.0)
    assert a["all three empty"] == pytest.approx(0.1)               # the 16 kHz cut, whatever the rate
    assert a[dr.SIG_44K] == pytest.approx(0.25 * 0.9 + 0.75 * 0.1)  # kept unless cut at 16; made by the 32 kHz cut
    assert a["like 96 kHz (64-128k empty)"] == pytest.approx(0.75 * 0.1)
    w = dr.signature_shares([384_000, 44_100], weights=[1, 3])
    assert w["before"][dr.SIG_44K] == pytest.approx(0.75)


def test_excess_p99_matches_prepare_data():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    import prepare_data as pd
    rng = np.random.default_rng(0)
    spec = rng.normal(-60, 5, size=(129, 400)).astype(np.float16)
    bg = np.median(spec.astype(np.float64), axis=1).astype(np.float16)
    band = dr.band_mask()
    assert band.sum() == 129 - 12 and not band[11] and band[12]     # bins from 2,067 Hz up
    assert dr.excess_p99(spec, bg, band) == pytest.approx(pd.excess_p99(spec, bg, band))


def test_db_sum_and_mix_gain():
    assert dr.db_sum(-20.0, -20.0) == pytest.approx(-20 + 10 * np.log10(2))
    assert dr.db_sum(0.0, -100.0) == pytest.approx(0.0, abs=1e-6)
    band = dr.band_mask()
    song, noise = np.full((129, 40), -30.0), np.full((129, 40), -55.0)
    g = dr.mix_gain_db(song, noise, band, 10.0)
    assert g == pytest.approx(15.0)                                 # noise lifted from 25 dB under to 10 dB under


def test_pool_time_means_groups_of_8_and_drops_the_tail():
    x = np.arange(20, dtype=float)[None]
    assert dr.pool_time(x).tolist() == [[3.5, 11.5]]


def test_mix_once_keeps_a_loud_song_and_buries_it_at_low_snr():
    rng = np.random.default_rng(1)
    band = dr.band_mask()

    def noise_db():
        return 10 * np.log10(rng.exponential(1e-6, size=(129, 3442)))

    bg = np.full(129, -60.0)
    song = noise_db()
    song[40, np.arange(3442) % 200 < 100] += 30.0                   # a chirped carrier 30 dB over the background
    clean = dr.excess_p99(song, bg, band)
    assert clean > 20
    hi, nbr_hi, err_mean, err_p95, _ = dr.mix_once(song, bg, noise_db(), band, 40.0)
    assert hi == pytest.approx(clean, abs=1.0) and nbr_hi < -20
    lo, nbr_lo, *_ = dr.mix_once(song, bg, noise_db(), band, -25.0)
    assert lo < 13.0 < hi and nbr_lo > nbr_hi + 60
    assert 0 <= err_mean <= err_p95


def test_prominence_reads_a_steady_carrier_and_not_a_smooth_background():
    rng = np.random.default_rng(2)
    band = dr.band_mask()
    flat = rng.normal(-60, 1, size=(129, 500))
    assert dr.prominence(flat, band) < 3
    tone = flat.copy()
    tone[30] += 15.0
    assert dr.prominence(tone, band) == pytest.approx(15.0, abs=1.5)
    low = flat.copy()
    low[5] += 30.0                                                  # under 2 kHz: outside the band
    assert dr.prominence(low, band) < 3


def test_pick_is_seeded_and_takes_one_window_per_recording():
    by = {f"r{i}": [(i, j) for j in range(3)] for i in range(10)}
    a = dr.pick(by, 4, np.random.default_rng(0))
    assert a == dr.pick(by, 4, np.random.default_rng(0)) and len({x[0] for x in a}) == 4


def test_load_train_refuses_an_eco_cache_row_outside_eco_train(tmp_path, monkeypatch):
    v3, eco = tmp_path / "v3", tmp_path / "eco"
    (eco / "v3").mkdir(parents=True)
    v3.mkdir()
    head = "row,recording_id,part,pos,shard,idx,n_win,native_sr\n"
    (v3 / "index.csv").write_text(head + "0,XC1,train,0,0,0,2,96000\n1,XC1,train,1,0,1,2,96000\n2,XC2,val,0,0,2,1,44100\n")
    (eco / "records.csv").write_text(
        "recording_id,species,recordist,date,lat,lon,eco_part,native_sr\n"
        "ECO1,a,Jose Poveda,2020-01-01,49.705500.2048,1.0,train,44100\nECO2,b,Q,2020-01-02,1.0,2.0,test,44100\n")
    (eco / "v3" / "index.csv").write_text(head + "0,ECO1,train,0,0,0,3,44100\n1,ECO2,val,0,0,1,1,44100\n")
    monkeypatch.setattr(dr, "V3", v3)
    monkeypatch.setattr(dr, "ECO", eco)
    monkeypatch.setattr(dr, "ECO_V3", eco / "v3")
    records = {"XC1": {"species": "a", "person": "P", "date": "2020-01-01", "lat": 1.0, "lon": 2.0}}
    fold, eco_rows = dr.load_train(records)
    assert [r["id"] for r in fold] == ["XC1"] and fold[0]["windows"] == 2        # the val row is not train
    assert [r["id"] for r in eco_rows] == ["ECO1"]                                # the ECO-test row is skipped
    assert eco_rows[0]["recordist"] == "Poveda" and eco_rows[0]["lat"] is None    # a malformed coordinate is missing
    (eco / "v3" / "index.csv").write_text(head + "0,ECO2,train,0,0,0,1,44100\n")
    with pytest.raises(SystemExit):
        dr.load_train(records)
