"""Build every figure, table and number in the paper from results already in the repository. CPU, a few seconds.

Inputs: paper/data/val_temperature.csv (export_predictions.py), the bootstrap scorecard
experiments/weather_labels/scores_TW23.json, the in-cell tracking read experiments/weather_labels/scores_all_seeds.json
and the spread read experiments/spread/spread.json. Point values recomputed from the CSV must match the scorecard,
so the CSV and the scorecard describe the same predictions.

Outputs: paper/figures/*.pdf, paper/generated/*.tex (tables and number macros) and paper/data/numbers.json.

    uv run --with matplotlib python -I paper/make_figures.py
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from model import metrics  # noqa: E402

FIG, GEN = HERE / "figures", HERE / "generated"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)
CARD = json.load(open(ROOT / "experiments/weather_labels/scores_TW23.json"))
SEEDS = json.load(open(ROOT / "experiments/weather_labels/scores_all_seeds.json"))
SPREAD = json.load(open(ROOT / "experiments/spread/spread.json"))
R15 = json.load(open(ROOT / "experiments/weather_labels/scores_TW_pairs.json"))
META = json.load(open(HERE / "data/baselines_meta.json"))
TEST = json.load(open(ROOT / "experiments/final_test/scores.json"))
TT, TL = TEST["all"]["temperature"], TEST["without the largest recordist"]["temperature"]
TB = {b["band"]: b for b in TEST["spread"]["bands"]}

MODELS = ["B1", "B2", "v3_s0", "TC23", "TW23"]
NAMES = {"B1": "Species mean", "B2": "Chirp-rate rule", "v3_s0": "Joint network",
         "TC23": "Control, no station labels", "TW23": "Network (TW23)"}
COLOR = {"TW23": "#257de0", "B2": "#f47230", "B1": "#00b894"}
MARK = {"TW23": "o", "B2": "s", "B1": "^"}
INK, INK2, GRID = "#1a1a1a", "#4d4d4d", "#e6e6e6"
BANDS = [(-50, 12, "<12"), (12, 16, "12-16"), (16, 20, "16-20"), (20, 24, "20-24"), (24, 28, "24-28"),
         (28, 32, "28-32"), (32, 99, "≥32")]
CRICKETS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
MIN_UNIT = 5          # recordings a recordist or species needs to get its own error in the spread

rows = []
for r in csv.DictReader(open(HERE / "data/val_temperature.csv")):
    d = {k: r[k] for k in ("recording_id", "species", "genus", "family", "recordist")}
    d["person"] = r["recordist"]
    d["y"] = float(r["y"])
    d["fallback"] = r["B2_fallback"] == "1"
    for m in MODELS:
        d[m] = float(r[m])
    rows.append(d)
LARGEST = "R01"


def check_against_card():
    t = CARD["all"]["temperature"]
    for m in MODELS:
        for key, got in (("pooled_mae", metrics.mae(rows, m)),
                         ("recordist_mae", metrics.balanced_mae(rows, m, "person")),
                         ("species_mae", metrics.balanced_mae(rows, m, "species")),
                         ("within_species_slope", metrics.within_species_slope(rows, m))):
            want = t[m][key]["value"]
            assert abs(got - want) < 2e-3, (m, key, got, want)


def unit_errors(sub, m, key):
    by = defaultdict(list)
    for r in sub:
        by[r[key]].append(abs(r[m] - r["y"]))
    return {k: float(np.mean(v)) for k, v in by.items() if len(v) >= MIN_UNIT}


def band_rows(sub, lo, hi):
    return [r for r in sub if lo <= r["y"] < hi]


def spread(sub, m):
    rec, spe = unit_errors(sub, m, "person"), unit_errors(sub, m, "species")
    bands = [(lab, float(np.mean([abs(r[m] - r["y"]) for r in b]))) for lo, hi, lab in BANDS
             if (b := band_rows(sub, lo, hi))]
    return {"recordist_best": min(rec.values()), "recordist_median": float(np.median(list(rec.values()))),
            "recordist_worst": max(rec.values()), "n_recordists": len(rec),
            "species_best": min(spe.values()), "species_median": float(np.median(list(spe.values()))),
            "species_worst": max(spe.values()), "n_species": len(spe),
            "band_best": min(bands, key=lambda t: t[1]), "band_worst": max(bands, key=lambda t: t[1])}


def num(x, nd=2, sign=False):
    s = f"{x + 0.0:{'+' if sign else ''}.{nd}f}"
    s = s.replace("-0." + "0" * nd, "0." + "0" * nd).replace("+0." + "0" * nd, "0." + "0" * nd)
    return s.replace("-", "$-$")


def ci(v, nd=2):
    return f"{num(v['value'], nd)} [{num(v['ci'][0], nd)}, {num(v['ci'][1], nd)}]"


def ci_pct(v):
    return f"{100 * v['value']:.1f}\\% [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]"


def signed_ci(v, nd=2):
    return f"{num(v['value'], nd, True)} [{num(v['ci'][0], nd, True)}, {num(v['ci'][1], nd, True)}]"


def main_table(numbers):
    t = CARD["all"]["temperature"]
    out = [r"\begin{tabular}{lcccccc}", r"\toprule",
           r" & \multicolumn{3}{c}{Mean absolute error (\textdegree C)} & \multicolumn{3}{c}{Per recordist, "
           r"\textdegree C ($n$=%d)} \\" % numbers["spread"]["TW23"]["n_recordists"],
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Method & Pooled & Recordist-balanced & Within-species slope & Best & Median & Worst \\", r"\midrule"]
    for m in MODELS:
        s = numbers["spread"][m]
        out.append(f"{NAMES[m]} & {ci(t[m]['pooled_mae'])} & {ci(t[m]['recordist_mae'])} & "
                   f"{ci(t[m]['within_species_slope'])} & {s['recordist_best']:.2f} & {s['recordist_median']:.2f} & "
                   f"{s['recordist_worst']:.2f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_main.tex").write_text("\n".join(out) + "\n")


def delta_table():
    d = CARD["all"]["temperature"]["delta"]
    out = [r"\begin{tabular}{lccc}", r"\toprule",
           r"TW23 minus & Pooled MAE & Recordist-balanced MAE & Within-species slope \\", r"\midrule"]
    for m in ["B2", "B1", "v3_s0", "TC23"]:
        v = d[f"TW23 - {m}"]
        out.append(f"{NAMES[m]} & {signed_ci(v['pooled_mae'])} & {signed_ci(v['recordist_mae'])} & "
                   f"{signed_ci(v['within_species_slope'])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_delta.tex").write_text("\n".join(out) + "\n")


def group_table(numbers):
    keys = [("all", "All validation"), ("without Poveda", "Without the largest recordist"),
            ("crickets", "Crickets"), ("tree crickets", "Tree crickets (\\textit{Oecanthus})"),
            ("katydids", "Katydids"), ("grasshoppers", "Grasshoppers")]
    subs = {"all": rows, "without Poveda": [r for r in rows if r["person"] != LARGEST],
            "crickets": [r for r in rows if r["family"] in CRICKETS],
            "tree crickets": [r for r in rows if r["genus"] == "Oecanthus"],
            "katydids": [r for r in rows if r["family"] == "Tettigoniidae"],
            "grasshoppers": [r for r in rows if r["family"] == "Acrididae"]}
    out = [r"\begin{tabular}{lrrcccc}", r"\toprule",
           r"Subset & Rec. & Recordists & Chirp-rate rule & Species mean & TW23 & TW23 minus rule \\", r"\midrule"]
    numbers["groups"] = {}
    for k, lab in keys:
        c = CARD[k]
        t = c["temperature"]
        sub = subs[k]
        assert len(sub) == c["n_recordings"], (k, len(sub), c["n_recordings"])
        cells = []
        for m in ("B2", "B1", "TW23"):
            rec = unit_errors(sub, m, "person")
            span = f" ({min(rec.values()):.1f}--{max(rec.values()):.1f})" if len(rec) >= 2 else ""
            cells.append(ci(t[m]["recordist_mae"]) + span)
        numbers["groups"][k] = {m: t[m]["recordist_mae"] for m in ("B2", "B1", "TW23")}
        cells.append(signed_ci(t["delta"]["TW23 - B2"]["recordist_mae"]))
        out.append(f"{lab} & {c['n_recordings']} & {c['n_recordists']} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_groups.tex").write_text("\n".join(out) + "\n")


def band_numbers(numbers):
    numbers["bands"] = []
    for lo, hi, lab in BANDS:
        b = band_rows(rows, lo, hi)
        e = {m: float(np.mean([abs(r[m] - r["y"]) for r in b])) for m in ("B1", "B2", "TW23")}
        numbers["bands"].append({"band": lab, "n": len(b), "recordists": len({r["person"] for r in b}), **e,
                                 "TW23_signed": float(np.mean([r["TW23"] - r["y"] for r in b]))})


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b8b8b8")
    ax.tick_params(colors=INK2, labelsize=8)


def fig_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True, sharey=True)
    y = np.array([r["y"] for r in rows])
    for ax, m in zip(axes, ("B2", "TW23")):
        p = np.array([r[m] for r in rows])
        ax.plot([5, 42], [5, 42], color=INK2, lw=0.8, ls="--", zorder=1)
        ax.scatter(y, p, s=9, color=COLOR[m], alpha=0.45, lw=0, marker=MARK[m], zorder=2)
        ax.set_title(f"{NAMES[m]}: pooled MAE {metrics.mae(rows, m):.2f} °C", fontsize=9, color=INK)
        ax.set_xlabel("Typed air temperature (°C)", fontsize=8.5, color=INK2)
        ax.set_xlim(5, 42)
        ax.set_ylim(5, 42)
        ax.set_aspect("equal")
        style(ax)
    axes[0].set_ylabel("Predicted (°C)", fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "scatter.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_bands(numbers):
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    x = np.arange(len(BANDS))
    for m in ("B1", "B2", "TW23"):
        v = [b[m] for b in numbers["bands"]]
        ax.plot(x, v, color=COLOR[m], lw=2, marker=MARK[m], ms=6, label=NAMES[m], mec="white", mew=1)
    ax.set_xticks(x, [f"{lab}\nn={b['n']}" for (_, _, lab), b in zip(BANDS, numbers["bands"])])
    ax.set_xlabel("Band of typed air temperature (°C) and number of recordings", fontsize=8.5, color=INK2)
    ax.set_ylabel("Mean absolute error (°C)", fontsize=8.5, color=INK2)
    ax.set_ylim(0, None)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "bands.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_recordists():
    a, b = unit_errors(rows, "B2", "person"), unit_errors(rows, "TW23", "person")
    n = defaultdict(int)
    for r in rows:
        n[r["person"]] += 1
    keys = sorted(a, key=lambda k: b[k])
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    for i, k in enumerate(keys):
        ax.plot([i, i], [a[k], b[k]], color="#b8b8b8", lw=1.2, zorder=1)
    for m, d in (("B2", a), ("TW23", b)):
        ax.scatter(range(len(keys)), [d[k] for k in keys], s=36, color=COLOR[m], marker=MARK[m], zorder=2,
                   edgecolor="white", lw=1, label=NAMES[m])
    ax.set_xticks(range(len(keys)), [f"{k}\n{n[k]}" for k in keys], fontsize=7)
    ax.set_xlabel("Validation recordist (code) and number of recordings, sorted by TW23 error", fontsize=8.5,
                  color=INK2)
    ax.set_ylabel("Mean absolute error (°C)", fontsize=8.5, color=INK2)
    ax.set_ylim(0, None)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "recordists.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def test_table():
    """The one read of fold-1 test (experiments/final_test/scores.json): temperature by method, naming, spread."""
    t, sp = TEST["all"]["temperature"], TEST["spread"]
    out = [r"\begin{tabular}{lcccc}", r"\toprule",
           r"Method & Recordist-balanced MAE & Pooled MAE & Within-species slope & Per recordist, 5+ recordings: best, median, worst \\",
           r"\midrule"]
    for m, name in (("B1", NAMES["B1"]), ("B2", NAMES["B2"]), ("TW23", NAMES["TW23"])):
        r = sp["temperature_per_recordist_5plus"][m]
        out.append(f"{name} & {ci(t[m]['recordist_mae'])} & {ci(t[m]['pooled_mae'])} & "
                   f"{ci(t[m]['within_species_slope'])} & {r['best']:.2f}, {r['median']:.2f}, {r['worst']:.2f} \\\\")
    for m in ("B2", "B1"):
        d = t["delta"][f"TW23 - {m}"]
        out.append(f"TW23 minus {NAMES[m].lower()} & {signed_ci(d['recordist_mae'])} & {signed_ci(d['pooled_mae'])} & "
                   f"{signed_ci(d['within_species_slope'])} & \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_test.tex").write_text("\n".join(out) + "\n")


def macros(numbers):
    t, d = CARD["all"]["temperature"], CARD["all"]["temperature"]["delta"]
    cell = SEEDS["in_cell"]
    a = SEEDS["all"]
    pair_keys = [k for k in a if k.count("+") == 1]
    off = cell["off Poveda"]
    s = numbers["spread"]
    m = {
        "nVal": CARD["all"]["n_recordings"], "nValSpecies": CARD["all"]["n_species"],
        "nValRecordists": CARD["all"]["n_recordists"], "nTrain": META["n_train"],
        "nLargest": sum(r["person"] == LARGEST for r in rows),
        "fallbackPct": f"{100 * META['B2_fallback_share']:.1f}",
        "twRec": f"{t['TW23']['recordist_mae']['value']:.2f}", "twPooled": f"{t['TW23']['pooled_mae']['value']:.2f}",
        "twSlope": f"{t['TW23']['within_species_slope']['value']:.2f}",
        "brRec": f"{t['B2']['recordist_mae']['value']:.2f}", "brPooled": f"{t['B2']['pooled_mae']['value']:.2f}",
        "brSlope": f"{t['B2']['within_species_slope']['value']:.2f}",
        "smRec": f"{t['B1']['recordist_mae']['value']:.2f}", "smPooled": f"{t['B1']['pooled_mae']['value']:.2f}",
        "dRecBR": signed_ci(d["TW23 - B2"]["recordist_mae"]), "dPooledBR": signed_ci(d["TW23 - B2"]["pooled_mae"]),
        "dRecSM": signed_ci(d["TW23 - B1"]["recordist_mae"]), "dSlopeBR": signed_ci(d["TW23 - B2"]["within_species_slope"]),
        "dRecTC": signed_ci(d["TW23 - TC23"]["recordist_mae"]), "dRecJoint": signed_ci(d["TW23 - v3_s0"]["recordist_mae"]),
        "twRecBest": f"{s['TW23']['recordist_best']:.2f}", "twRecWorst": f"{s['TW23']['recordist_worst']:.2f}",
        "brRecBest": f"{s['B2']['recordist_best']:.2f}", "brRecWorst": f"{s['B2']['recordist_worst']:.2f}",
        "twSpBest": f"{s['TW23']['species_best']:.2f}", "twSpWorst": f"{s['TW23']['species_worst']:.2f}",
        "brSpBest": f"{s['B2']['species_best']:.2f}", "brSpWorst": f"{s['B2']['species_worst']:.2f}",
        "nRecUnits": s["TW23"]["n_recordists"], "nSpUnits": s["TW23"]["n_species"],
        "twMedian": f"{SPREAD['temperature_TW23']['median_error']:.2f}",
        "twWorstOne": f"{SPREAD['temperature_TW23']['worst']:.1f}",
        "trainMean": f"{SPREAD['temperature_TW23']['error_guessing_train_mean']:.2f}",
        "cellSlope": f"{off['slope']['xd_TW2+xd_TW3']:+.3f}".replace("+", "$+$"),
        "cellLo": f"{off['ranges']['xd_TW2+xd_TW3']['ci_cell_draws'][0]:.2f}".replace("-", "$-$"),
        "cellHi": f"{off['ranges']['xd_TW2+xd_TW3']['ci_cell_draws'][1]:.2f}",
        "cellRec": off["recordings"], "cellCells": off["cells"], "cellRecordists": off["recordists"],
        "stationSlope": f"{off['station_hour_rows']['slope']['station']:.2f}",
        "stationRows": off["station_hour_rows"]["recordings"],
        "largestSlope": f"{cell['Poveda']['slope']['xd_TW2+xd_TW3']:.2f}",
        "nTrainRecordists": META["train_recordists"],
        "testN": TEST["all"]["n_recordings"], "testRecordists": TEST["all"]["n_recordists"],
        "testSpecies": TEST["all"]["n_species"], "testLargest": TEST["largest_recordist_recordings"],
        "testTW": f"{TEST['all']['temperature']['TW23']['recordist_mae']['value']:.2f}",
        "testBR": f"{TEST['all']['temperature']['B2']['recordist_mae']['value']:.2f}",
        "testSM": f"{TEST['all']['temperature']['B1']['recordist_mae']['value']:.2f}",
        "testTWPooled": f"{TEST['all']['temperature']['TW23']['pooled_mae']['value']:.2f}",
        "testBRPooled": f"{TEST['all']['temperature']['B2']['pooled_mae']['value']:.2f}",
        "testSlope": f"{TEST['all']['temperature']['TW23']['within_species_slope']['value']:.2f}",
        "testDRecBR": signed_ci(TEST["all"]["temperature"]["delta"]["TW23 - B2"]["recordist_mae"]),
        "testDPooledBR": signed_ci(TEST["all"]["temperature"]["delta"]["TW23 - B2"]["pooled_mae"]),
        "testDRecSM": signed_ci(TEST["all"]["temperature"]["delta"]["TW23 - B1"]["recordist_mae"]),
        "testDRecBRnoL": signed_ci(TEST["without the largest recordist"]["temperature"]["delta"]["TW23 - B2"]["recordist_mae"]),
        "testRecBest": f"{TEST['spread']['temperature_per_recordist_5plus']['TW23']['best']:.2f}",
        "testRecWorst": f"{TEST['spread']['temperature_per_recordist_5plus']['TW23']['worst']:.2f}",
        "testRecUnits": TEST["spread"]["temperature_per_recordist_5plus"]["TW23"]["units"],
        "testBRRecBest": f"{TEST['spread']['temperature_per_recordist_5plus']['B2']['best']:.2f}",
        "testBRRecWorst": f"{TEST['spread']['temperature_per_recordist_5plus']['B2']['worst']:.2f}",
        "testTop": ci_pct(TEST["all"]["naming"]["NZ4"]["top1"]),
        "testTopSp": ci_pct(TEST["all"]["naming"]["NZ4"]["species_top1"]),
        "testTopRec": ci_pct(TEST["all"]["naming"]["NZ4"]["recordist_top1"]),
        "testTopFive": ci_pct(TEST["all"]["naming"]["NZ4"]["top5"]),
        "testSpUnits": TEST["spread"]["naming_per_species_5plus"]["units"],
        # spread() in score_test.py stores min as "best" and max as "worst"; for accuracy that order flips
        "testSpLow": f"{100 * TEST['spread']['naming_per_species_5plus']['best']:.0f}",
        "testSpHigh": f"{100 * TEST['spread']['naming_per_species_5plus']['worst']:.0f}",
        "testSpMedian": f"{100 * TEST['spread']['naming_per_species_5plus']['median']:.0f}",
        "testTWnoL": f"{TL['TW23']['recordist_mae']['value']:.2f}", "testBRnoL": f"{TL['B2']['recordist_mae']['value']:.2f}",
        "testSlopeBR": f"{TT['B2']['within_species_slope']['value']:.2f}",
        "testSlopeCI": ci(TT["TW23"]["within_species_slope"]),
        "testSlopeNoL": ci(TL["TW23"]["within_species_slope"]),
        "testPartial": ci(TT["TW23"]["across_partial_knn"]),
        "testTopNoL": ci_pct(TEST["without the largest recordist"]["naming"]["NZ4"]["top1"]),
        "testTopSpNoL": ci_pct(TEST["without the largest recordist"]["naming"]["NZ4"]["species_top1"]),
        "testTWRecMedian": f"{TEST['spread']['temperature_per_recordist_5plus']['TW23']['median']:.2f}",
        "testBRRecMedian": f"{TEST['spread']['temperature_per_recordist_5plus']['B2']['median']:.2f}",
        "testTWSpBest": f"{TEST['spread']['temperature_per_species_5plus']['TW23']['best']:.2f}",
        "testTWSpWorst": f"{TEST['spread']['temperature_per_species_5plus']['TW23']['worst']:.2f}",
        "testBRSpBest": f"{TEST['spread']['temperature_per_species_5plus']['B2']['best']:.2f}",
        "testBRSpWorst": f"{TEST['spread']['temperature_per_species_5plus']['B2']['worst']:.2f}",
        "testMedianOne": f"{TEST['spread']['TW23_error_quantiles']['50']:.2f}",
        "testWorstOne": f"{TEST['spread']['TW23_error_quantiles']['100']:.1f}",
        "testDKaty": signed_ci(TEST["katydids"]["temperature"]["delta"]["TW23 - B2"]["recordist_mae"]),
        "testDCrick": signed_ci(TEST["crickets"]["temperature"]["delta"]["TW23 - B2"]["recordist_mae"]),
        "testDTree": signed_ci(TEST["tree crickets"]["temperature"]["delta"]["TW23 - B2"]["recordist_mae"]),
        "testDGrass": signed_ci(TEST["grasshoppers"]["temperature"]["delta"]["TW23 - B2"]["recordist_mae"]),
        "testHotTW": f"{TB['28-32']['TW23']:.2f}", "testHotBR": f"{TB['28-32']['B2']:.2f}",
        "testHotN": TB["28-32"]["recordings"] + TB[">=32"]["recordings"],
        "testHotterTW": f"{TB['>=32']['TW23']:.2f}", "testHotterBR": f"{TB['>=32']['B2']:.2f}",
        "testColdSigned": num(TB["12-16"]["TW23_signed"], sign=True),
        "testHotSigned": num(TB["28-32"]["TW23_signed"], 1, True),
        "testSpAtEightyFive": TEST["spread"]["naming_species_at_85_5plus"],
        "cellLoRec": num(off["ranges"]["xd_TW2+xd_TW3"]["ci_recordist_draws"][0]),
        "cellHiRec": num(off["ranges"]["xd_TW2+xd_TW3"]["ci_recordist_draws"][1]),
        "stationRowsTW": num(off["station_hour_rows"]["slope"]["xd_TW2+xd_TW3"]),
        "pairMean": f"{a['mean of the six pairs']['recordist_mae']['value']:.2f}",
        "pairWorst": f"{max(a[k]['recordist_mae']['value'] for k in pair_keys):.2f}",
        "allFour": f"{a['xd_TW0+xd_TW+xd_TW2+xd_TW3']['recordist_mae']['value']:.2f}",
        "dFourPairs": signed_ci(a["mean d|four pairs"]["recordist_mae"], 3),
        "dSeedZero": signed_ci(a["delta"]["xd_TW0 - v3_s0"]["recordist_mae"]),
        "dOwnPosterior": signed_ci(R15["subsets"]["all"]["posterior"]["mean_d"]["recordist_mae"]),
        "signedTW": num(float(np.mean([r["TW23"] - r["y"] for r in rows])), sign=True),
        "signedTC": num(float(np.mean([r["TC23"] - r["y"] for r in rows])), sign=True),
        "hotTW": f"{np.mean([abs(r['TW23'] - r['y']) for r in rows if r['y'] >= 28]):.2f}",
        "hotTC": f"{np.mean([abs(r['TC23'] - r['y']) for r in rows if r['y'] >= 28]):.2f}",
        "nHot": sum(r["y"] >= 28 for r in rows),
        "ndTrain": META["licences"]["train"].get("by-nc-nd/4.0", 0),
        "ndVal": META["licences"]["val"].get("by-nc-nd/4.0", 0),
        "bysaTrain": META["licences"]["train"].get("by-sa/4.0", 0),
        "ncsaTrain": META["licences"]["train"].get("by-nc-sa/4.0", 0),
        "ncsaVal": META["licences"]["val"].get("by-nc-sa/4.0", 0),
    }
    numbers["macros"] = m
    m = {k: f"{v:,}" if isinstance(v, int) else v for k, v in m.items()}
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    check_against_card()
    numbers = {"spread": {m: spread(rows, m) for m in MODELS}}
    main_table(numbers)
    delta_table()
    group_table(numbers)
    band_numbers(numbers)
    test_table()
    macros(numbers)
    fig_scatter()
    fig_bands(numbers)
    fig_recordists()
    json.dump(numbers, open(HERE / "data/numbers.json", "w"), indent=1)
    print("figures:", ", ".join(sorted(p.name for p in FIG.glob("*.pdf"))))
