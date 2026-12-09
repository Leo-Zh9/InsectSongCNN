"""temp_labels on remark texts and synthetic data: the tier rules, the other label signals, the leave-own-recordist-out
residual, the within-species draw weights and the val contrasts."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import temp_labels as tl  # noqa: E402


def tier_of(text):
    return tl.tier(tl.signals(text))


def test_legacy_rules_match_the_words_only():
    assert tl.LEGACY["lamp"].search("light: 60 W bulb for heat") and tl.LEGACY["lamp"].search("in kooitje z.lamp")
    assert tl.LEGACY["caged"].search("2 males in a cage") and not tl.LEGACY["caged"].search("in kooitje")
    assert tl.LEGACY["unknown"].search("Time and temperature unknown") and not tl.LEGACY["unknown"].search("unknown specimen")


def test_heat_source_is_tier_c():
    for s in ("Filename: 1560.wav;  light: 60 W bulb for heat;  tape: Th-MR-XPro",
              "1m, roep, in kooitje onder lamp, 20°C, setting:4", "m,ind.1,roep, 10cm, in bak+lamp, 26°C",
              "Calling song, 25°C, m,roep, bakje m.lamp,straatgeluid", "1m, na opwarmen onder lamp, 40cm, 20,5°C",
              "m,roep, warmer door lamp, 21°C", "Individual: 1, mic att, lamp net uit",
              "m,ind.1,roep, ijsblok op kooitje, 18°C"):
        assert tier_of(s) == "C", s


def test_lamp_stated_absent_or_remote_is_tier_b():
    for s in ("1m, roep, in kooitje z.lamp, 17°C", "1m bakje z. lamp, avond", "m,roep, geen lamp, 20,5°C",
              "2m,roep niet onder lamp, 24,8°C", "light: 60 W bulb but sitting remote from it"):
        sig = tl.signals(s)
        assert "heat" not in sig and "lamp_absent" in sig and tl.tier(sig) == "B", s


def test_held_and_tagged_recordings_are_tier_b():
    for s in ("2 males in a cage", "in cages outside, with windshields, 30°C", "Individual: BO, in lab room, 26°C",
              "2 mannen, roep, in huiskamer(galm), 18°C", "Individual: CO, in studio PF, 31°C",
              "nocturnal song, original filename: E-pipiens-n20_capt-Bedoin-84_220814_2343_0448S1++",
              "nocturnal song, original file name: A-spinibrachius-n15\\_capt-Robledondo-ES-MD\\_2025-09-04",
              "collected as nymphs from mesophyte maquis. male calling"):
        assert tier_of(s) == "B", s
    assert tier_of("nocturnal song, original filename: A-domesticus-n25_Brivezac-19_220824_2210_0471S1+++") == "A"
    assert tier_of("Capturado sobre retama en bosque mixto") == "A"          # a word in the text is not the file tag
    assert tier_of("Highland heathland") == "A" and tier_of("") == "A" and tier_of(None) == "A"


def test_not_a_measurement_is_tier_d_and_wins():
    for s in ("Temperature unknown. High-pass filtered. me66", "2m, alterneren in kooitje, temp. wsch. 20°C",
              "Calling song, specimen AO, collected as nymf, >25°C", ">30°C", "23:00-03:00h, T=20 dropping to 15C.",
              "Weather: 14° C, wind 4 kn ne, fair sky, 1029 hPa", "Was approximately 22 degrees Celsius, no cloud cover."):
        assert tier_of(s) == "D", s
    assert tier_of("Individual: 1a, mic att, 27,5->28°C, setting:3->2,5") == "A"     # a drift arrow is not a bound
    assert tier_of("I recorded this grasshopper at around 6pm at 30°C") == "A"       # "around" belongs to the hour
    assert tier_of("in zon, ca 2m, 29.5°C") == "A"                                   # "ca" belongs to the distance
    assert tier_of("light: 60 W bulb for heat. Temperature unknown") == "D"


def test_sun_is_a_signal_and_a_tier_only_when_held():
    assert "sun" in tl.signals("light: sunshine") and tier_of("light: sunshine") == "A"
    assert "sun" not in tl.signals("light: sunny but in shadow") and "shade" in tl.signals("light: sunny but in shadow")
    assert "sun" not in tl.signals("roep, geen zon, 20°C") and "sun" in tl.signals("koor, zon+wind, 20°C")
    assert "sun" not in tl.signals("Sunset 1830. No clouds.")
    s = "diurnal song in the sun, original filename: R-azami-azami-ds24_capt-Aix-13_2023-06-17_10_49_16_M00011++"
    assert tl.signals(s) >= {"sun", "capt_tag", "held_in_sun"} and tier_of(s) == "C"
    assert "shade" in tl.signals("diurnal song, original filename: G-glabra-do28_Bassurels-48_2022-07-23")


def test_text_temperature():
    assert tl.text_temperatures("1m, roep, 20,5°C, setting:3") == [20.5]
    assert tl.text_temperatures("original filename: L-boscii-d27-capt-Lanslebourg-73_2024-08-24") == [27.0]
    assert tl.text_temperatures("original file name: R-baccettii-n16\\_Bruncu-Spina") == [16.0]
    assert tl.text_agrees("24,4°C", 24.6) is False and tl.text_agrees("26°C", 26.0) is True
    assert tl.text_agrees("no number here", 20.0) is None


def test_rounding_classes():
    assert [tl.rounding_class(v) for v in (20, 25.0, 21, 21.5, 21.3, 0)] == ["mult5", "mult5", "whole", "half",
                                                                           "decimal", "mult5"]


def row(unit, date, time, y, lat=45.0, lon=5.0, person=None, month="7", species="s"):
    return {"unit": unit, "person": person or unit, "date": date, "time": time, "hour": tl.hour(time), "y": y,
            "lat": lat, "lon": lon, "month": month, "species": species}


def test_hour_rule():
    assert tl.hour("21:30") == 21.5 and tl.hour("9h15") == 9.25 and tl.hour("") is None and tl.hour("?") is None


def test_session_flags():
    rows = [row("a", "d1", "10:00", 20), row("a", "d1", "12:00", 20), row("a", "d1", "14:00", 20),   # one value, 4 h
            row("a", "d2", "10:00", 20), row("a", "d2", "10:30", 21), row("a", "d2", "11:00", 20),   # varied, 1 h
            row("b", "d1", "10:00", 20), row("b", "d1", "11:00", 20),                                # two recordings
            row("c", "", "10:00", 20), row("c", "", "10:00", 20), row("c", "", "10:00", 20)]         # no date
    kind, long_ = tl.session_flags(rows)
    assert kind == ["one_value"] * 3 + ["varied"] * 3 + [None] * 5
    assert long_ == [True] * 3 + [False] * 8


def test_same_hour_pairs():
    rows = [row("a", "d1", "10:00", 20), row("a", "d1", "10:45", 22), row("a", "d1", "12:00", 30),
            row("a", "d1", "10:10", 20, lat=46.0), row("b", "d1", "10:00", 25), row("a", "d1", "", 9)]
    assert tl.same_hour_pairs(rows) == [(0, 1, 2)]


def test_plausibility_uses_other_recordists_only():
    ref = [row(f"r{i % 6}", "d", "12:00", 24.0 + (i % 3)) for i in range(36)]
    rows = [row("x", "d", "12:00", 25.0), row("x", "d", "12:00", 38.0), row("x", "d", "12:00", 41.0),
            row("x", "d", "23:00", 38.0),                        # night cell: no reference
            row("x", "d", "12:00", 38.0, lat=None), row("r0", "d", "12:00", 2.0)]
    out = tl.plausibility(rows, ref=ref)
    assert out[0][:2] == (False, False) and out[0][2] == 0.0
    assert out[1][:2] == (False, True) and out[1][2] == 13.0
    assert out[2][:2] == (True, True)
    assert out[3] == (False, False, None) and out[4] == (False, False, None)
    assert out[5][:2] == (True, True)                            # r0's own 6 labels leave 30 from 5 others
    few = [row(f"r{i % 2}", "d", "12:00", 24.0) for i in range(40)]
    assert tl.plausibility([rows[1]], ref=few)[0] == (False, False, None)     # 2 recordists: no reference
    assert tl.cell_key(row("a", "d", "12:00", 20, lat=-33.0, month="1")) == (7, -7, "day")
    assert tl.cell_key(row("a", "d", "", 20, month="")) is None


def test_loro_residual():
    y = [10, 12, 14, 20, 30, 31]
    sp = ["s"] * 5 + ["t"]
    un = ["a", "a", "b", "c", "d", "a"]
    r = tl.loro_residual(y, sp, un, min_other=3)
    assert np.allclose(r[:2], [10 - 64 / 3, 12 - 64 / 3])        # without a: 14, 20, 30
    assert np.allclose(r[2:5], [14 - 18, 20 - 16.5, 30 - 14])
    assert np.isnan(r[5])                                        # nobody else recorded t
    assert np.isnan(tl.loro_residual(y, sp, un, min_other=4)[:2]).all()


def test_bins_and_draw_weights():
    assert [tl.temp_bin(v) for v in (19.9, 20.0, 21.99, 22.0, 0.0)] == [18.0, 20.0, 20.0, 22.0, 0.0]
    bins = [20] * 8 + [22] * 2
    assert np.allclose(tl.bin_weights(bins, 1.0), 0.1)                           # power 1: uniform
    w0 = tl.bin_weights(bins, 0.0)
    assert np.allclose(w0[:8], 0.5 / 8) and np.allclose(w0[8:], 0.25) and np.isclose(w0.sum(), 1)
    w5 = tl.bin_weights(bins, 0.5)
    assert np.isclose(w5.sum(), 1) and w0[9] > w5[9] > 0.1 > w5[0] > w0[0]
    assert np.isclose(tl.ess(np.full(10, 0.1)), 10) and np.isclose(tl.ess(w0), 1 / (8 * (1 / 16) ** 2 + 2 * 0.25 ** 2))
    assert np.allclose(tl.bin_weights([20, 20, 20], 0.0), 1 / 3)                 # one bin: balancing does nothing


def test_species_sampling():
    y = [20.0] * 8 + [22.5, 23.0]
    units = ["a"] * 4 + ["b"] * 4 + ["c", "c"]
    sess = [("a", 1)] * 4 + [("b", 1), ("b", 2), ("b", 3), ("b", 4), ("c", 1), ("c", 1)]
    r = tl.species_sampling(y, units, sess)
    assert r["bins"] == {"20": 8, "22": 2} and r["occupied_bins"] == 2 and r["modal_share"] == 0.8
    assert r["bins_one_recordist"] == 1 and r["bins_one_session"] == 1 and r["bins_one_recording"] == 0
    assert np.isclose(r["uniform"]["ess_ratio"], 1) and np.isclose(r["uniform"]["max_ratio"], 1)
    assert np.isclose(r["balanced"]["max_ratio"], 2.5)                           # 0.25 against 0.1
    assert np.isclose(r["uniform"]["mass_one_recordist_bins"], 0.2)
    assert np.isclose(r["balanced"]["mass_one_recordist_bins"], 0.5)


def test_paired_within_and_class_contrast():
    v = np.array([1.0, 3.0, 2.0, 2.0, 9.0, 5.0])
    a = np.array([True, False, True, False, True, False])
    lab = np.array(["p", "p", "q", "q", "r", "s"])
    assert tl.paired_within(v, a, ~a, lab) == -1.0                               # p: -2, q: 0; r and s hold one class
    assert np.isnan(tl.paired_within(v, a, ~a, np.array(["p", "q", "r", "s", "t", "u"])))
    res = tl.class_contrast({"e": v}, a, ~a, lab, n=50)
    assert res["n_a"] == 3 and res["recordists_both"] == 2
    assert res["e a"]["value"] == 4.0 and res["e b"]["value"] == round(10 / 3, 3)
    assert res["e a - b within recordist"]["value"] == -1.0


def test_verdict_needs_all_three():
    cell = lambda v, lo, hi: {"value": v, "ci": [lo, hi]}  # noqa: E731
    res = {"all": {"x": cell(1.0, 0.2, 2.0), "y": cell(0.5, -1, 1)}, "without Poveda": {"x": cell(0.4, -1, 1)}}
    assert tl.verdict(res, "x", "y")["label"] == "finding"
    res["all"]["y"] = cell(-0.5, -1, 1)
    assert tl.verdict(res, "x", "y")["label"] == "description"
    res["all"]["y"], res["without Poveda"]["x"] = cell(0.5, -1, 1), cell(-0.1, -1, 1)
    assert tl.verdict(res, "x", "y")["label"] == "description"
    res["without Poveda"]["x"], res["all"]["x"] = cell(0.4, -1, 1), cell(1.0, -0.2, 2.0)
    assert tl.verdict(res, "x", "y")["label"] == "description"


def test_confidence_and_bins():
    logits = np.array([[0.0, 0.0], [np.log(3.0), 0.0]])
    assert np.allclose(tl.confidence(logits, np.zeros(2)), [0.5, 0.75])
    assert np.allclose(tl.confidence(logits, np.array([0.0, np.log(3.0)])), [0.75, 0.5])
    assert [tl.conf_bin(c) for c in (0.0, 0.29, 0.3, 0.5, 0.89, 0.9, 1.0)] == [0, 0, 1, 2, 3, 4, 4]


def test_sign_test():
    assert tl.sign_p(5, 5) == 1.0 and tl.sign_p(10, 0) == round(2 / 1024, 4) and tl.sign_p(0, 0) is None
