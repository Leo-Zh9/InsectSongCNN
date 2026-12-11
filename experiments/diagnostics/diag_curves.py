"""Training curves of every finished run, side by side (diagnostics item 4b). CPU only, reads history.jsonl files.

    uv run --offline python -m experiments.diagnostics.diag_curves --device mps \
        --out experiments/diagnostics/curves.json

Rules and reasons: experiments/diagnostics/README.md (item 4b). Estimated runtime: under 5 seconds on CPU
(--device is accepted for a uniform command line and not used: nothing here touches a network).

Per run and pass: stage, pass, last learning rate, loss parts, train top-1, val top-1, val error. The val
columns were read after every pass for monitoring (EMA weights); temp_s0's val error runs through its untrained
naming head and is marked monitoring only; the ECOSoundSet runs have train columns only.
Facts computed in code, each with the numbers it rests on:
- noise floor: v3 and naming_s0 run the same computation in stage 1; their per-pass val top-1 gaps; differences
  under FLOOR are not read;
- naming_s0 across the draw switch and learning-rate restart (stage 1 last pass -> stage 2 pass 0);
- v3's val error through stages 2 and 3 (U-shape: stage-2 start, stage-2 peak, final);
- naming_s0's plateau: the first pass from which every later val top-1 stays within FLOOR of the final one.
"""
import argparse
import json
from pathlib import Path

from model import baselines

ROOT = Path(__file__).resolve().parents[2]
FLAGSHIP = ROOT / "data/.cache/flagship"
RUNS = {"v3": "v3_s0", "naming": "naming_s0", "temp": "temp_s0", "ctrl": "ctrl_s0", "warm": "warm_s0",
        "eco": "eco_s0", "eco_ctrl": "eco_ctrl_s0"}
MONITOR_ONLY = {"temp": ("val_mae", "val_species_mae", "val_top1")}
FLOOR = 0.03
COLUMNS = ("stage", "pass", "lr_last", "loss", "ce", "temp_l1", "temp_true_l1", "adj_l1", "train_top1", "val_top1",
           "val_mae")


def read_history(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    for r in rows:
        r.setdefault("stage", 3)               # the ECOSoundSet fine-tunes run stage 3 only and log no stage
    return rows


def at(rows, stage, pas, key):
    for r in rows:
        if r["stage"] == stage and r["pass"] == pas:
            return r.get(key)
    return None


def last_pass(rows, stage):
    return max(r["pass"] for r in rows if r["stage"] == stage)


def facts(h, floor=FLOOR):
    out = {"floor": floor}
    v3, nm = h.get("v3"), h.get("naming")
    if v3 and nm:
        gaps = [round(abs(at(v3, 1, p, "val_top1") - at(nm, 1, p, "val_top1")), 4)
                for p in range(last_pass(v3, 1) + 1)]
        out["noise_floor"] = {"stage1_gaps_v3_vs_naming": gaps, "max_gap": max(gaps), "floor_used": floor}
    if nm:
        p1 = last_pass(nm, 1)
        before, after = at(nm, 1, p1, "val_top1"), at(nm, 2, 0, "val_top1")
        change = after - before
        out["naming_at_switch"] = {"stage1_last": before, "stage2_pass0": after, "change": round(change, 4),
                                   "switch_and_restart_alone_cause_a_drop": change < -floor}
        final = nm[-1]["val_top1"]
        plateau = next(i for i in range(len(nm)) if all(abs(r["val_top1"] - final) < floor for r in nm[i:]))
        out["naming_plateau"] = {"final": final, "from": {"stage": nm[plateau]["stage"], "pass": nm[plateau]["pass"]},
                                 "final_train_top1": nm[-1]["train_top1"]}
    if v3:
        s2 = [r for r in v3 if r["stage"] == 2]
        peak = max(s2, key=lambda r: r["val_mae"])
        out["v3_val_mae"] = {"stage2_pass0": at(v3, 2, 0, "val_mae"), "stage2_peak": peak["val_mae"],
                             "stage2_peak_pass": peak["pass"], "final": v3[-1]["val_mae"],
                             "best_any_pass": min(r["val_mae"] for r in v3),
                             "u_shaped": at(v3, 2, 0, "val_mae") < peak["val_mae"] > v3[-1]["val_mae"],
                             "stage2_train_temp_l1": [r["temp_l1"] for r in s2]}
        p1 = last_pass(v3, 1)
        out["v3_naming_at_switch"] = {"stage1_peak": max(r["val_top1"] for r in v3 if r["stage"] == 1),
                                      "stage1_last": at(v3, 1, p1, "val_top1"),
                                      "stage2_last": at(v3, 2, last_pass(v3, 2), "val_top1"),
                                      "final": v3[-1]["val_top1"]}
    return out


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e-2 else f"{v:.3f}"
    return str(v)


def markdown(h):
    lines = []
    for name, rows in h.items():
        cols = [c for c in COLUMNS if any(c in r for r in rows)]
        note = " (val columns: monitoring only, untrained naming head)" if name in MONITOR_ONLY else ""
        lines += [f"### {name}{note}",
                  "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(FLAGSHIP))
    ap.add_argument("--device", default="cpu", help="not used; nothing here runs a network")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    baselines.check_lock("val")
    h = {}
    for name, folder in RUNS.items():
        path = Path(a.root) / folder / "history.jsonl"
        if path.exists():
            h[name] = read_history(path)
            print(f"{name}: {len(h[name])} passes", flush=True)
        else:
            print(f"{name}: no history.jsonl, skipped", flush=True)
    res = {"runs": {k: RUNS[k] for k in h}, "monitor_only": {k: list(v) for k, v in MONITOR_ONLY.items()},
           "history": h, "facts": facts(h), "markdown": markdown(h)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["facts"], indent=1))
    print(f"written {a.out}", flush=True)
    return res


if __name__ == "__main__":
    main()
