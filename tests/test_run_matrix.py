"""The run-matrix runner, driven by a fake trainer (no real data, no torch in the trainer)."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import evaluate as ev  # noqa: E402
from model import run_matrix as rm  # noqa: E402

FAKE = '''
import json, os, sys, time
from pathlib import Path
out, target, scenario = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
count = out / f"{target}.count"
k = int(count.read_text()) if count.exists() else 0
count.write_text(str(k + 1))
plan = scenario[target][k]
run = out / target
run.mkdir(parents=True, exist_ok=True)
open(out / f"{target}.pid", "a").write(f"{os.getpid()}\\n")
def epochs(n, pause=0.0):
    for e in range(n):
        time.sleep(pause)
        with open(run / "history.jsonl", "a") as f:
            f.write(json.dumps({"epoch": e, "train_s": 0.01, "val_s": 0.01, "val_species_mae": 3.0}) + "\\n")
if plan == "crash":
    sys.exit(3)
if plan == "hang":
    time.sleep(60)
if plan == "slow":
    epochs(100, 0.1)
if isinstance(plan, str):
    plan = {"status": plan}
epochs(plan.get("epochs", 2))
flags = plan.get("flags", {"best_epoch": 3, "val_swing": 0.02, "early_best": False})
with open(out / "manifest.jsonl", "a") as f:
    f.write(json.dumps({"run": target, "status": plan["status"], "epochs": 2, "best": 3.0,
                        "best_epoch": flags["best_epoch"], "flags": flags}) + "\\n")
'''


@pytest.fixture
def make(tmp_path):
    out = tmp_path / "runs"
    out.mkdir()
    fake = tmp_path / "fake_train.py"
    fake.write_text(FAKE)
    scen = tmp_path / "scenario.json"

    def build(scenario, specs, **kw):
        scen.write_text(json.dumps(scenario))
        opts = dict(command=lambda target, s, o: [sys.executable, str(fake), str(o), target, str(scen)],
                    samples={s["name"]: 1.0 for s in specs}, frozen=lambda: {"lists": "v1"},
                    train_running=lambda: False, chmod=lambda: None, shuffled_rows=None,
                    cap=20, poll_s=0.05, grace_s=1, boot_n=200)
        opts.update(kw)
        return rm.Runner(out, specs, **opts)
    return build, out


def toy(*names):
    return [rm.spec(n, "A") for n in names]


def status(out):
    return {k: v["status"] for k, v in rm.train.read_manifest(out).items()}


def ledger(out):
    return [json.loads(x) for x in (out / "attempts.jsonl").read_text().splitlines()]


# ---------- the matrix ----------

def test_matrix_is_evaluates_names_in_priority_order():
    names = [s["name"] for s in rm.matrix()]
    assert sorted(names) == sorted(n for f in ev.FILES for n in ev.expected_runs(f))
    assert names[:3] == ["exp1_fold1_A_s0", "exp1_fold1_A_s0_shuffled", "exp1_fold2_A_s0"]
    assert names[-3:] == ["exp1_fold1_B_s0", "exp2_draw0_B_s0", "exp3_acrididae_B_s0"]
    assert names[-6:-3] == ["exp1_fold1_C_s0", "exp2_draw0_C_s0", "exp3_acrididae_C_s0"]


def test_train_command():
    s = rm.spec("exp1_fold1", "A", control="bg")
    argv = rm.train_command("exp1_fold1_A_s0_bg_r1", s, Path("/scratch/runs"))
    assert argv[1].endswith("model/train.py")
    assert argv[2:] == ["--split", "exp1_fold1", "--model", "A", "--seed", "0", "--out", "/scratch/runs",
                        "--device", "mps", "--resume", "--control", "bg", "--rerun"]
    assert "--shuffle-labels" in rm.train_command("x", rm.spec("exp1_fold1", "A", shuffled=True), "o")


# ---------- outcomes ----------

def test_done_and_a_failed_run_gets_its_r1_at_once(make):
    build, out = make
    code, msg = build({"x1_A_s0": ["diverged"], "x1_A_s0_r1": ["done"], "x2_A_s0": ["unstable"],
                       "x2_A_s0_r1": ["done"], "x3_A_s0": ["done"]}, toy("x1", "x2", "x3")).run()
    assert code == 0 and msg.startswith("FINISHED")
    assert status(out) == {"x1_A_s0": "diverged", "x1_A_s0_r1": "done", "x2_A_s0": "unstable",
                           "x2_A_s0_r1": "done", "x3_A_s0": "done"}
    assert [e["run"] for e in ledger(out) if e["event"] == "start"] == \
        ["x1_A_s0", "x1_A_s0_r1", "x2_A_s0", "x2_A_s0_r1", "x3_A_s0"]


def test_a_crash_is_retried_once_then_stops(make):
    build, out = make
    code, msg = build({"x1_A_s0": ["crash", "done"]}, toy("x1")).run()
    assert code == 0 and status(out) == {"x1_A_s0": "done"}
    code, msg = build({"x2_A_s0": ["crash", "crash"]}, toy("x1", "x2")).run()
    assert code == 1 and msg == "STOPPED: x2_A_s0 failed twice (exit 3, no manifest line); see x2_A_s0.log"


def test_a_hung_run_is_killed_and_resumed(make):
    build, out = make
    code, msg = build({"x1_A_s0": ["hang", "done"]}, toy("x1"), watchdog_s=0.5).run()
    assert code == 0
    ends = [e for e in ledger(out) if e["event"] == "end"]
    assert ends[0]["outcome"] == "hang" and ends[1]["outcome"] == "line"
    hung = int((out / "x1_A_s0.pid").read_text().split()[0])         # the first attempt's trainer
    with pytest.raises(ProcessLookupError):
        os.kill(hung, 0)


def test_three_triggers_stop_until_leo_clears_them(make):
    build, out = make
    scen = {f"x{i}_A_s0": ["diverged"] for i in (1, 2, 3)} | {f"x{i}_A_s0_r1": ["done"] for i in (1, 2, 3)}
    code, msg = build(scen, toy("x1", "x2", "x3")).run()
    assert code == 1 and "3 runs diverged or unstable" in msg
    assert "x3_A_s0_r1" not in status(out)
    code, msg = build(scen, toy("x1", "x2", "x3"), cleared_triggers=3).run()
    assert code == 0 and status(out)["x3_A_s0_r1"] == "done"


def test_train_left_running_stops(make):
    build, out = make
    code, msg = build({"x1_A_s0": ["done"]}, toy("x1"), train_running=lambda: True).run()
    assert msg == "STOPPED: a model/train.py is still running"


# ---------- budget ----------

def test_budget_drops_late_b_runs_first_and_stops_otherwise(make):
    build, out = make
    specs = toy("x1") + [rm.spec("exp1_fold1", "B"), rm.spec("exp2_draw0", "B"), rm.spec("exp3_acrididae", "B")]
    big = {s["name"]: 1.0 for s in specs} | {"exp2_draw0_B_s0": 1e6, "exp3_acrididae_B_s0": 1e6}
    scen = {s["name"]: ["done"] for s in specs}
    code, msg = build(scen, specs, samples=big, budget_days=1).run()
    assert code == 0 and '"exp2_draw0_B_s0": "dropped"' in msg and '"exp3_acrididae_B_s0": "dropped"' in msg
    assert set(status(out)) == {"x1_A_s0", "exp1_fold1_B_s0"}
    code, msg = build(scen, toy("x9"), samples={"x9_A_s0": 1e6}, budget_days=1).run()
    assert code == 1 and "over the 1 d limit" in msg
    code, msg = build(scen | {"x9_A_s0": ["done"]}, toy("x9"), samples={"x9_A_s0": 1e6}, budget_days=6).run()
    assert code == 0                                                 # --budget-days raises the limit


def test_hard_limit_kills_the_run_and_stops(make):
    build, out = make
    code, msg = build({"x1_A_s0": ["slow"]}, toy("x1"), samples={"x1_A_s0": 1e-6}, budget_days=1.5 / 86400).run()
    assert code == 1 and msg.startswith("STOPPED: budget limit reached during x1_A_s0")
    end = [e for e in ledger(out) if e["event"] == "end"][0]
    assert end["outcome"] == "hard limit" and 1.4 < end["wall"] < 4


def test_a_killed_runner_keeps_its_time(make, tmp_path):
    build, out = make
    (tmp_path / "scenario.json").write_text(json.dumps({"x1_A_s0": ["slow", "done"]}))
    driver = tmp_path / "driver.py"
    driver.write_text(f'''
import sys, json
sys.path.insert(0, {str(ROOT)!r})
from model import run_matrix as rm
fake, out, scen = {str(tmp_path / "fake_train.py")!r}, {str(out)!r}, {str(tmp_path / "scenario.json")!r}
rm.Runner(out, [rm.spec("x1", "A")], command=lambda t, s, o: [sys.executable, fake, str(o), t, scen],
          samples={{"x1_A_s0": 1.0}}, frozen=lambda: {{"lists": "v1"}}, train_running=lambda: False,
          chmod=lambda: None, cap=20, poll_s=0.05).run()
''')
    (tmp_path / "fake_train.py").write_text(FAKE)
    runner = subprocess.Popen([sys.executable, str(driver)])
    hist = out / "x1_A_s0" / "history.jsonl"
    deadline = time.time() + 60
    while not (hist.exists() and len(hist.read_text().splitlines()) >= 10) and time.time() < deadline:
        time.sleep(0.1)
    runner.kill()
    runner.wait()
    os.killpg(int((out / "x1_A_s0.pid").read_text().split()[0]), signal.SIGKILL)   # the orphaned trainer
    r = build({"x1_A_s0": ["slow", "done"]}, toy("x1"))
    code, msg = r.run()
    assert code == 0
    died = [e for e in ledger(out) if e["event"] == "end" and e["outcome"] == "runner died"]
    assert len(died) == 1 and died[0]["attempt"] == 1 and died[0]["wall"] >= 0.9   # >= 10 epochs of 0.1 s
    assert r.elapsed() >= died[0]["wall"]


# ---------- launch guards ----------

def test_frozen_json_is_written_once_and_never_regenerated(make):
    build, out = make
    assert build({"x1_A_s0": ["done"]}, toy("x1")).run()[0] == 0
    first = (out / "frozen.json").read_text()
    code, msg = build({"x2_A_s0": ["done"]}, toy("x1", "x2"), frozen=lambda: {"lists": "edited"}).run()
    assert code == 1 and "changed since frozen.json" in msg and "x2_A_s0" not in status(out)
    assert (out / "frozen.json").read_text() == first
    (out / "frozen.json").unlink()
    code, msg = build({"x2_A_s0": ["done"]}, toy("x1", "x2")).run()
    assert code == 1 and "frozen.json is missing" in msg and not (out / "frozen.json").exists()


def test_a_second_runner_exits(make):
    build, out = make
    with open(out / "runner.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, msg = build({"x1_A_s0": ["done"]}, toy("x1")).run()
    assert msg == "STOPPED: another runner holds runner.lock" and not (out / "attempts.jsonl").exists()


# ---------- checks ----------

def test_first_run_check_reads_the_run_that_stands(make):
    build, out = make
    specs = [rm.spec("exp1_fold1", "A")] + toy("x2")
    bad = {"best_epoch": 4, "val_swing": 0.2, "early_best": False}
    code, msg = build({"exp1_fold1_A_s0": [{"status": "done", "flags": bad}], "x2_A_s0": ["done"]}, specs).run()
    assert code == 1 and msg.startswith("STOPPED: first-run check") and "x2_A_s0" not in status(out)
    code, msg = build({"x2_A_s0": ["done"]}, specs, first_run_cleared=True).run()
    assert code == 0


def test_first_run_check_uses_the_r1_not_the_failed_base(make):
    build, out = make
    specs = [rm.spec("exp1_fold1", "A")] + toy("x2")
    bad = {"best_epoch": 1, "val_swing": 0.5, "early_best": True}
    scen = {"exp1_fold1_A_s0": [{"status": "diverged", "flags": bad}], "exp1_fold1_A_s0_r1": ["done"],
            "x2_A_s0": ["done"]}
    assert build(scen, specs).run()[0] == 0
    scen["exp1_fold1_A_s0_r1"] = [{"status": "unstable", "flags": bad}]
    (out / "manifest.jsonl").unlink()
    (out / "attempts.jsonl").unlink()
    for p in out.glob("*.count"):
        p.unlink()
    (out / "checks.json").unlink()
    code, msg = build(scen, specs).run()
    assert code == 1 and msg.startswith("STOPPED: first-run check: exp1_fold1_A_s0_r1")


def val_rows(pred):
    ys = [10.0 + (i * 7) % 23 for i in range(60)]
    return [{"recording_id": f"r{i}", "y": y, "person": f"p{i % 12}", "species": "s", "group": f"g{i}",
             "B0": 18.0, "train_median": 19.0, "A_shuffled": pred(y)} for i, y in enumerate(ys)]


def test_shuffled_warning_direction():
    import numpy as np
    med = float(np.median([r["y"] for r in val_rows(lambda y: 0)]))
    warn, info = rm.shuffled_verdict(val_rows(lambda y: med), n=200)          # equal to the reference
    assert not warn and info["vs_val_median"]["value"] == pytest.approx(0.0)
    warn, info = rm.shuffled_verdict(val_rows(lambda y: y + 0.1), n=200)      # clearly better
    assert warn and info["vs_val_median"]["ci"][1] < 0
    assert set(info["beside"]) == {"B0", "train_median"}
    warn, _ = rm.shuffled_verdict(val_rows(lambda y: med + 5), n=200)         # clearly worse
    assert not warn


def test_shuffled_check_stops_the_runner_until_cleared(make):
    build, out = make
    specs = [rm.spec("exp1_fold1", "A", shuffled=True)] + toy("x2")
    scen = {"exp1_fold1_A_s0_shuffled": ["done"], "x2_A_s0": ["done"]}
    seen = []

    def rows(run_dir):
        seen.append(Path(run_dir).name)
        return val_rows(lambda y: y)
    code, msg = build(scen, specs, shuffled_rows=rows).run()
    assert code == 1 and "shuffled A reliably beats the val median" in msg and seen == ["exp1_fold1_A_s0_shuffled"]
    assert build(scen, specs, shuffled_rows=rows, shuffled_cleared=True).run()[0] == 0


def test_main_passes_the_clearing_flags_and_budget(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, out, **kw):
            seen.update(kw, out=out)

        def run(self):
            return 0, "FINISHED {}"
    monkeypatch.setattr(rm, "Runner", Fake)
    with pytest.raises(SystemExit) as e:
        rm.main(["--out", "/tmp/x", "--budget-days", "5.5", "--first-run-cleared", "--shuffled-cleared",
                 "--cleared-triggers", "4"])
    assert e.value.code == 0
    assert seen == {"out": "/tmp/x", "budget_days": 5.5, "first_run_cleared": True, "shuffled_cleared": True,
                    "cleared_triggers": 4}


def test_an_unexpected_error_kills_the_trainer_and_stops(make, capsys):
    build, out = make
    r = build({"x1_A_s0": ["slow"]}, toy("x1"))
    real, calls = r.elapsed, []

    def broken(*a):
        calls.append(1)
        if len(calls) > 3:
            raise RuntimeError("disk gone")
        return real(*a)
    r.elapsed = broken
    code, msg = r.run()
    assert code == 1 and msg == "STOPPED: error: RuntimeError('disk gone')"
    assert capsys.readouterr().out.strip().splitlines()[-1].endswith(msg)
    pid = int((out / "x1_A_s0.pid").read_text().split()[0])
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_torn_last_history_line_is_skipped(make):
    build, out = make
    r = build({}, toy("x1"))
    (out / "x1_A_s0").mkdir()
    (out / "x1_A_s0" / "history.jsonl").write_text('{"epoch": 0, "train_s": 1, "val_s": 1}\n{"epoch": 1, "tr')
    assert r.history("x1_A_s0") == [{"epoch": 0, "train_s": 1, "val_s": 1}]
    (out / "x1_A_s0" / "history.jsonl").write_text('{"epo\n{"epoch": 1, "train_s": 1, "val_s": 1}\n')
    with pytest.raises(json.JSONDecodeError):                        # only the last line may be torn
        r.history("x1_A_s0")


def test_a_check_cleared_by_flag_needs_no_flag_on_later_launches(make):
    build, out = make
    specs = [rm.spec("exp1_fold1", "A"), rm.spec("exp1_fold1", "A", shuffled=True)] + toy("x3")
    bad = {"best_epoch": 4, "val_swing": 0.2, "early_best": False}
    scen = {"exp1_fold1_A_s0": [{"status": "done", "flags": bad}], "exp1_fold1_A_s0_shuffled": ["done"],
            "x3_A_s0": ["done"]}
    better = lambda run_dir: val_rows(lambda y: y)                    # noqa: E731
    assert build(scen, specs[:1]).run()[0] == 1
    assert build(scen, specs[:2], first_run_cleared=True, shuffled_rows=better).run()[0] == 1
    assert build(scen, specs[:2], shuffled_cleared=True, shuffled_rows=better).run()[0] == 0
    assert build(scen, specs, shuffled_rows=better).run()[0] == 0     # no flags: both recorded
    assert json.loads((out / "checks.json").read_text()) == ["exp1_fold1_A_s0", "exp1_fold1_A_s0_shuffled"]
